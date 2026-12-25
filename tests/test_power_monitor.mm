#import <CoreFoundation/CoreFoundation.h>
#import <Foundation/Foundation.h>
#import <IOKit/pwr_mgt/IOPMLib.h>

#include "hm/logging.hpp"
#include "hm/power_monitor.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond)                                                                             \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond);              \
            ++g_failures;                                                                       \
        }                                                                                       \
    } while (0)

#define CHECK_EQ(a, b)                                                                          \
    do {                                                                                        \
        auto _va = (a);                                                                         \
        auto _vb = (b);                                                                         \
        if (!(_va == _vb)) {                                                                    \
            std::ostringstream _oss;                                                            \
            _oss << "FAIL [" << __FILE__ << ":" << __LINE__ << "]: " << #a << " == " << #b      \
                 << "\n  lhs: [" << _va << "]\n  rhs: [" << _vb << "]\n";                       \
            std::fprintf(stderr, "%s", _oss.str().c_str());                                     \
            ++g_failures;                                                                       \
        }                                                                                       \
    } while (0)

// Query macOS powerd for active PreventUserIdleSystemSleep assertions owned by this process
// with the HeavyMetal assertion name.
int count_hm_sleep_assertions_for_current_pid() {
    CFDictionaryRef by_pid = nullptr;
    const IOReturn ret = IOPMCopyAssertionsByProcess(&by_pid);
    if (ret != kIOReturnSuccess || by_pid == nullptr) {
        return -1;
    }

    int matches = 0;
    const int pid = static_cast<int>(::getpid());
    CFNumberRef pid_num = CFNumberCreate(kCFAllocatorDefault, kCFNumberIntType, &pid);
    if (pid_num != nullptr) {
        CFTypeRef arr_val = CFDictionaryGetValue(by_pid, pid_num);
        if (arr_val != nullptr && CFGetTypeID(arr_val) == CFArrayGetTypeID()) {
            CFArrayRef arr = static_cast<CFArrayRef>(arr_val);
            const CFIndex n = CFArrayGetCount(arr);
            for (CFIndex i = 0; i < n; ++i) {
                CFTypeRef item = CFArrayGetValueAtIndex(arr, i);
                if (!item || CFGetTypeID(item) != CFDictionaryGetTypeID()) continue;
                CFDictionaryRef dict = static_cast<CFDictionaryRef>(item);

                CFTypeRef name_val = CFDictionaryGetValue(dict, kIOPMAssertionNameKey);
                CFTypeRef type_val = CFDictionaryGetValue(dict, kIOPMAssertionTypeKey);
                if (!name_val || CFGetTypeID(name_val) != CFStringGetTypeID()) continue;
                if (!type_val || CFGetTypeID(type_val) != CFStringGetTypeID()) continue;

                const bool name_ok =
                    CFStringCompare(static_cast<CFStringRef>(name_val),
                                    CFSTR("HeavyMetal active inference"),
                                    0) == kCFCompareEqualTo;
                const bool type_ok =
                    CFStringCompare(static_cast<CFStringRef>(type_val),
                                    kIOPMAssertionTypePreventUserIdleSystemSleep,
                                    0) == kCFCompareEqualTo;
                if (name_ok && type_ok) {
                    ++matches;
                }
            }
        }
        CFRelease(pid_num);
    }

    CFRelease(by_pid);
    return matches;
}

void test_thermal_state_names() {
    CHECK_EQ(std::string(hm::thermal_state_name(hm::ThermalState::Nominal)), std::string("nominal"));
    CHECK_EQ(std::string(hm::thermal_state_name(hm::ThermalState::Fair)), std::string("fair"));
    CHECK_EQ(std::string(hm::thermal_state_name(hm::ThermalState::Serious)), std::string("serious"));
    CHECK_EQ(std::string(hm::thermal_state_name(hm::ThermalState::Critical)), std::string("critical"));
    CHECK_EQ(std::string(hm::thermal_state_name(static_cast<hm::ThermalState>(99))), std::string("unknown"));
}

void test_policy_matrix_defaults() {
    const hm::PowerPolicyConfig cfg{};

    // 1. AC + Nominal + normal power mode -> full performance, uncapped
    {
        hm::PowerSnapshot s{};
        s.on_battery = false;
        s.low_power_mode = false;
        s.thermal_state = hm::ThermalState::Nominal;
        const auto p = hm::PowerMonitor::compute_policy(s, cfg);
        CHECK_EQ(p.idle_timeout_sec, 300u);
        CHECK_EQ(p.max_slots_cap, 0u);
        CHECK(!p.prefer_eco_model);
        CHECK(!p.disable_speculative_mtp);
    }

    // 2. AC + Fair + normal power mode -> still uncapped
    {
        hm::PowerSnapshot s{};
        s.on_battery = false;
        s.low_power_mode = false;
        s.thermal_state = hm::ThermalState::Fair;
        const auto p = hm::PowerMonitor::compute_policy(s, cfg);
        CHECK_EQ(p.idle_timeout_sec, 300u);
        CHECK_EQ(p.max_slots_cap, 0u);
        CHECK(!p.prefer_eco_model);
        CHECK(!p.disable_speculative_mtp);
    }

    // 3. AC + Serious -> cap slots to thermal_serious_max_slots (2), keep MTP
    {
        hm::PowerSnapshot s{};
        s.on_battery = false;
        s.low_power_mode = false;
        s.thermal_state = hm::ThermalState::Serious;
        const auto p = hm::PowerMonitor::compute_policy(s, cfg);
        CHECK_EQ(p.idle_timeout_sec, 300u);
        CHECK_EQ(p.max_slots_cap, 2u);
        CHECK(!p.prefer_eco_model);
        CHECK(!p.disable_speculative_mtp);
    }

    // 4. AC + Critical -> cap slots to 1, disable speculative MTP
    {
        hm::PowerSnapshot s{};
        s.on_battery = false;
        s.low_power_mode = false;
        s.thermal_state = hm::ThermalState::Critical;
        const auto p = hm::PowerMonitor::compute_policy(s, cfg);
        CHECK_EQ(p.idle_timeout_sec, 300u);
        CHECK_EQ(p.max_slots_cap, 1u);
        CHECK(!p.prefer_eco_model);
        CHECK(p.disable_speculative_mtp);
    }

    // 5. AC + Low Power Mode + Nominal -> tighten idle timeout, cap slots, prefer eco, disable MTP
    {
        hm::PowerSnapshot s{};
        s.on_battery = false;
        s.low_power_mode = true;
        s.thermal_state = hm::ThermalState::Nominal;
        const auto p = hm::PowerMonitor::compute_policy(s, cfg);
        CHECK_EQ(p.idle_timeout_sec, 180u);
        CHECK_EQ(p.max_slots_cap, 2u);
        CHECK(p.prefer_eco_model);
        CHECK(p.disable_speculative_mtp);
    }

    // 6. AC + Low Power Mode + Critical -> strictest cap (1), disable MTP
    {
        hm::PowerSnapshot s{};
        s.on_battery = false;
        s.low_power_mode = true;
        s.thermal_state = hm::ThermalState::Critical;
        const auto p = hm::PowerMonitor::compute_policy(s, cfg);
        CHECK_EQ(p.idle_timeout_sec, 180u);
        CHECK_EQ(p.max_slots_cap, 1u);
        CHECK(p.prefer_eco_model);
        CHECK(p.disable_speculative_mtp);
    }

    // 7. Battery + Nominal + normal -> 60s idle, cap 2, prefer eco, MTP allowed
    {
        hm::PowerSnapshot s{};
        s.on_battery = true;
        s.has_battery = true;
        s.battery_percent = 75;
        s.low_power_mode = false;
        s.thermal_state = hm::ThermalState::Nominal;
        const auto p = hm::PowerMonitor::compute_policy(s, cfg);
        CHECK_EQ(p.idle_timeout_sec, 180u);
        CHECK_EQ(p.max_slots_cap, 2u);
        CHECK(p.prefer_eco_model);
        CHECK(!p.disable_speculative_mtp);
    }

    // 8. Battery + Fair + normal -> same as Battery + Nominal
    {
        hm::PowerSnapshot s{};
        s.on_battery = true;
        s.has_battery = true;
        s.battery_percent = 50;
        s.low_power_mode = false;
        s.thermal_state = hm::ThermalState::Fair;
        const auto p = hm::PowerMonitor::compute_policy(s, cfg);
        CHECK_EQ(p.idle_timeout_sec, 180u);
        CHECK_EQ(p.max_slots_cap, 2u);
        CHECK(p.prefer_eco_model);
        CHECK(!p.disable_speculative_mtp);
    }

    // 9. Battery + Serious + normal -> cap 2, prefer eco, MTP still enabled
    {
        hm::PowerSnapshot s{};
        s.on_battery = true;
        s.has_battery = true;
        s.battery_percent = 40;
        s.low_power_mode = false;
        s.thermal_state = hm::ThermalState::Serious;
        const auto p = hm::PowerMonitor::compute_policy(s, cfg);
        CHECK_EQ(p.idle_timeout_sec, 180u);
        CHECK_EQ(p.max_slots_cap, 2u);
        CHECK(p.prefer_eco_model);
        CHECK(!p.disable_speculative_mtp);
    }

    // 10. Battery + Critical + normal -> cap 1, prefer eco, MTP disabled
    {
        hm::PowerSnapshot s{};
        s.on_battery = true;
        s.has_battery = true;
        s.battery_percent = 25;
        s.low_power_mode = false;
        s.thermal_state = hm::ThermalState::Critical;
        const auto p = hm::PowerMonitor::compute_policy(s, cfg);
        CHECK_EQ(p.idle_timeout_sec, 180u);
        CHECK_EQ(p.max_slots_cap, 1u);
        CHECK(p.prefer_eco_model);
        CHECK(p.disable_speculative_mtp);
    }

    // 11. Battery + Nominal + Low Power Mode -> cap 2, prefer eco, MTP disabled
    {
        hm::PowerSnapshot s{};
        s.on_battery = true;
        s.has_battery = true;
        s.battery_percent = 15;
        s.low_power_mode = true;
        s.thermal_state = hm::ThermalState::Nominal;
        const auto p = hm::PowerMonitor::compute_policy(s, cfg);
        CHECK_EQ(p.idle_timeout_sec, 180u);
        CHECK_EQ(p.max_slots_cap, 2u);
        CHECK(p.prefer_eco_model);
        CHECK(p.disable_speculative_mtp);
    }

    // 12. Battery + Critical + Low Power Mode -> cap 1, prefer eco, MTP disabled
    {
        hm::PowerSnapshot s{};
        s.on_battery = true;
        s.has_battery = true;
        s.battery_percent = 10;
        s.low_power_mode = true;
        s.thermal_state = hm::ThermalState::Critical;
        const auto p = hm::PowerMonitor::compute_policy(s, cfg);
        CHECK_EQ(p.idle_timeout_sec, 180u);
        CHECK_EQ(p.max_slots_cap, 1u);
        CHECK(p.prefer_eco_model);
        CHECK(p.disable_speculative_mtp);
    }
}

void test_policy_custom_configs_and_edge_cases() {
    // Policy disabled acts as complete bypass.
    {
        hm::PowerPolicyConfig cfg{};
        cfg.enabled = false;
        cfg.ac_idle_timeout_sec = 420;
        hm::PowerSnapshot s{};
        s.on_battery = true;
        s.has_battery = true;
        s.battery_percent = 5;
        s.low_power_mode = true;
        s.thermal_state = hm::ThermalState::Critical;

        const auto p = hm::PowerMonitor::compute_policy(s, cfg);
        CHECK_EQ(p.idle_timeout_sec, 420u);
        CHECK_EQ(p.max_slots_cap, 0u);
        CHECK(!p.prefer_eco_model);
        CHECK(!p.disable_speculative_mtp);
    }

    // prefer_eco_model_on_battery = false suppresses eco preference even on battery + LPM.
    {
        hm::PowerPolicyConfig cfg{};
        cfg.prefer_eco_model_on_battery = false;
        hm::PowerSnapshot s{};
        s.on_battery = true;
        s.low_power_mode = true;
        const auto p = hm::PowerMonitor::compute_policy(s, cfg);
        CHECK(!p.prefer_eco_model);
        CHECK(p.disable_speculative_mtp);
    }

    // Strictest non-zero slot cap wins in both directions.
    {
        hm::PowerPolicyConfig cfg{};
        cfg.battery_max_slots = 4;
        cfg.thermal_serious_max_slots = 2;
        cfg.thermal_critical_max_slots = 1;

        hm::PowerSnapshot s{};
        s.on_battery = true;
        s.thermal_state = hm::ThermalState::Nominal;
        CHECK_EQ(hm::PowerMonitor::compute_policy(s, cfg).max_slots_cap, 4u);

        s.thermal_state = hm::ThermalState::Serious;
        CHECK_EQ(hm::PowerMonitor::compute_policy(s, cfg).max_slots_cap, 2u);

        cfg.battery_max_slots = 1;
        cfg.thermal_serious_max_slots = 3;
        CHECK_EQ(hm::PowerMonitor::compute_policy(s, cfg).max_slots_cap, 1u);
    }

    // Monotonicity when critical cap is 0 or larger than serious cap.
    {
        hm::PowerPolicyConfig cfg{};
        cfg.thermal_serious_max_slots = 2;
        cfg.thermal_critical_max_slots = 0;

        hm::PowerSnapshot s{};
        s.thermal_state = hm::ThermalState::Critical;
        CHECK_EQ(hm::PowerMonitor::compute_policy(s, cfg).max_slots_cap, 2u);

        cfg.thermal_critical_max_slots = 5;
        CHECK_EQ(hm::PowerMonitor::compute_policy(s, cfg).max_slots_cap, 2u);
    }

    // AC idle disabled (0) + battery idle (45) + Low Power Mode on AC.
    {
        hm::PowerPolicyConfig cfg{};
        cfg.ac_idle_timeout_sec = 0;
        cfg.battery_idle_timeout_sec = 45;
        cfg.battery_max_slots = 0;

        hm::PowerSnapshot s{};
        s.on_battery = false;
        s.low_power_mode = false;
        CHECK_EQ(hm::PowerMonitor::compute_policy(s, cfg).idle_timeout_sec, 0u);

        s.low_power_mode = true;
        const auto p_lpm = hm::PowerMonitor::compute_policy(s, cfg);
        CHECK_EQ(p_lpm.idle_timeout_sec, 45u);
        CHECK_EQ(p_lpm.max_slots_cap, 0u);
    }
}

void test_live_mac_snapshot() {
    hm::PowerMonitor pm;
    const hm::PowerSnapshot snap = pm.query_snapshot();
    const hm::EffectivePowerPolicy pol = pm.current_policy();

    CHECK(static_cast<uint8_t>(snap.thermal_state) <= static_cast<uint8_t>(hm::ThermalState::Critical));
    CHECK(std::strlen(hm::thermal_state_name(snap.thermal_state)) > 0);
    CHECK(!snap.sleep_assertion_active);

    if (snap.has_battery) {
        CHECK(snap.battery_percent >= 0 && snap.battery_percent <= 100);
    } else {
        CHECK_EQ(snap.battery_percent, -1);
        CHECK(!snap.on_battery);
    }

    CHECK(pol == hm::PowerMonitor::compute_policy(snap, pm.config()));

    std::printf(
        "  [live mac] has_battery=%d on_battery=%d battery=%d%% low_power=%d thermal=%s -> "
        "idle=%us max_slots_cap=%u eco=%d disable_mtp=%d\n",
        snap.has_battery ? 1 : 0,
        snap.on_battery ? 1 : 0,
        snap.battery_percent,
        snap.low_power_mode ? 1 : 0,
        hm::thermal_state_name(snap.thermal_state),
        pol.idle_timeout_sec,
        pol.max_slots_cap,
        pol.prefer_eco_model ? 1 : 0,
        pol.disable_speculative_mtp ? 1 : 0);
}

void test_sleep_assertion_refcount_and_os_verification() {
    const int baseline_os = count_hm_sleep_assertions_for_current_pid();
    CHECK(baseline_os >= 0);
    CHECK_EQ(baseline_os, 0);

    hm::PowerMonitor pm;
    CHECK_EQ(pm.active_work_count(), 0u);
    CHECK(!pm.is_sleep_assertion_active());

    // Nullptr guard is a safe no-op.
    {
        hm::PowerMonitor::ActiveWorkGuard null_guard(nullptr);
        CHECK(!null_guard);
        CHECK_EQ(pm.active_work_count(), 0u);
        CHECK(!pm.is_sleep_assertion_active());
    }

    // Nested guards: 0 -> 1 -> 2 -> move -> release -> 1 -> 0.
    {
        hm::PowerMonitor::ActiveWorkGuard g1(pm);
        CHECK(static_cast<bool>(g1));
        CHECK_EQ(pm.active_work_count(), 1u);
        CHECK(pm.is_sleep_assertion_active());
        CHECK(pm.query_snapshot().sleep_assertion_active);
        CHECK_EQ(count_hm_sleep_assertions_for_current_pid(), 1);

        {
            hm::PowerMonitor::ActiveWorkGuard g2(&pm);
            CHECK_EQ(pm.active_work_count(), 2u);
            CHECK(pm.is_sleep_assertion_active());
            // Still exactly ONE OS assertion even with refcount == 2.
            CHECK_EQ(count_hm_sleep_assertions_for_current_pid(), 1);

            // Move construction preserves ownership without double-counting.
            hm::PowerMonitor::ActiveWorkGuard g3(std::move(g2));
            CHECK(!g2);
            CHECK(static_cast<bool>(g3));
            CHECK_EQ(pm.active_work_count(), 2u);

            // Move assignment onto an empty guard.
            hm::PowerMonitor::ActiveWorkGuard g4(nullptr);
            g4 = std::move(g3);
            CHECK(!g3);
            CHECK(static_cast<bool>(g4));
            CHECK_EQ(pm.active_work_count(), 2u);

            // Early explicit release + idempotent second release.
            g4.release();
            CHECK(!g4);
            CHECK_EQ(pm.active_work_count(), 1u);
            CHECK(pm.is_sleep_assertion_active());
            CHECK_EQ(count_hm_sleep_assertions_for_current_pid(), 1);
            g4.release();
            CHECK_EQ(pm.active_work_count(), 1u);
        }

        CHECK_EQ(pm.active_work_count(), 1u);
        CHECK(pm.is_sleep_assertion_active());
        CHECK_EQ(count_hm_sleep_assertions_for_current_pid(), 1);
    }

    CHECK_EQ(pm.active_work_count(), 0u);
    CHECK(!pm.is_sleep_assertion_active());
    CHECK(!pm.query_snapshot().sleep_assertion_active);
    CHECK_EQ(count_hm_sleep_assertions_for_current_pid(), 0);

    // Underflow protection.
    pm.end_active_work();
    CHECK_EQ(pm.active_work_count(), 0u);
    CHECK(!pm.is_sleep_assertion_active());

    // Config toggle: prevent_sleep_while_active = false suppresses OS assertion.
    {
        hm::PowerPolicyConfig cfg{};
        cfg.prevent_sleep_while_active = false;
        pm.set_config(cfg);

        hm::PowerMonitor::ActiveWorkGuard g(pm);
        CHECK_EQ(pm.active_work_count(), 1u);
        CHECK(!pm.is_sleep_assertion_active());
        CHECK_EQ(count_hm_sleep_assertions_for_current_pid(), 0);

        // Enabling at runtime while work is active immediately acquires the OS assertion.
        cfg.prevent_sleep_while_active = true;
        pm.set_config(cfg);
        CHECK(pm.is_sleep_assertion_active());
        CHECK_EQ(count_hm_sleep_assertions_for_current_pid(), 1);

        // Disabling power policy releases the OS assertion immediately.
        cfg.enabled = false;
        pm.set_config(cfg);
        CHECK(!pm.is_sleep_assertion_active());
        CHECK_EQ(count_hm_sleep_assertions_for_current_pid(), 0);
    }

    // Destructor must release leaked/unbalanced assertion cleanly.
    {
        hm::PowerMonitor scoped_pm;
        scoped_pm.begin_active_work();
        CHECK(scoped_pm.is_sleep_assertion_active());
        CHECK_EQ(count_hm_sleep_assertions_for_current_pid(), 1);
    }
    CHECK_EQ(count_hm_sleep_assertions_for_current_pid(), 0);

    // Multithreaded stress test on reference counting.
    {
        hm::PowerMonitor mt_pm;
        constexpr int kThreads = 8;
        constexpr int kIters = 50;
        std::vector<std::thread> threads;
        threads.reserve(kThreads);
        for (int t = 0; t < kThreads; ++t) {
            threads.emplace_back([&mt_pm]() {
                for (int i = 0; i < kIters; ++i) {
                    hm::PowerMonitor::ActiveWorkGuard guard(mt_pm);
                    if (i % 7 == 0) {
                        std::this_thread::yield();
                    }
                }
            });
        }
        for (auto& th : threads) {
            th.join();
        }
        CHECK_EQ(mt_pm.active_work_count(), 0u);
        CHECK(!mt_pm.is_sleep_assertion_active());
        CHECK_EQ(count_hm_sleep_assertions_for_current_pid(), 0);
    }
}

void test_start_stop_lifecycle_and_no_hangs() {
    const auto t0 = std::chrono::steady_clock::now();

    hm::PowerMonitor pm;
    CHECK(!pm.is_running());

    // Repeated rapid start/stop cycles hammer CFRunLoop startup/stop synchronization.
    for (int i = 0; i < 5; ++i) {
        pm.start();
        CHECK(pm.is_running());
        // Idempotent second start().
        pm.start();
        CHECK(pm.is_running());
        pm.stop();
        CHECK(!pm.is_running());
        // Idempotent second stop().
        pm.stop();
        CHECK(!pm.is_running());
    }

    // Destructor auto-stops a running monitor without hanging.
    {
        hm::PowerMonitor auto_stop_pm;
        auto_stop_pm.set_sleep_callback_timeout_ms(1000);
        auto_stop_pm.set_on_will_sleep([]() {});
        auto_stop_pm.set_on_did_wake([]() {});
        auto_stop_pm.start();
        CHECK(auto_stop_pm.is_running());
    }

    const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                std::chrono::steady_clock::now() - t0)
                                .count();
    std::printf("  [lifecycle] 6 start/stop cycles completed in %lld ms\n",
                static_cast<long long>(elapsed_ms));
    CHECK(elapsed_ms < 5000);
}

void test_nsprocessinfo_observer_wiring() {
    hm::PowerMonitor pm;

    std::mutex mu;
    std::condition_variable cv;
    int callback_count = 0;
    hm::PowerSnapshot last_snap{};
    hm::EffectivePowerPolicy last_pol{};

    pm.set_on_state_change([&](const hm::PowerSnapshot& s, const hm::EffectivePowerPolicy& p) {
        std::lock_guard<std::mutex> lk(mu);
        ++callback_count;
        last_snap = s;
        last_pol = p;
        cv.notify_all();
    });

    pm.start();

    // Post synthetic NSProcessInfoThermalStateDidChangeNotification to verify observer wiring.
    @autoreleasepool {
        [[NSNotificationCenter defaultCenter]
            postNotificationName:NSProcessInfoThermalStateDidChangeNotification
                          object:[NSProcessInfo processInfo]];
    }

    {
        std::unique_lock<std::mutex> lk(mu);
        const bool got = cv.wait_for(lk, std::chrono::seconds(2), [&] { return callback_count >= 1; });
        CHECK(got);
        CHECK_EQ(callback_count, 1);
        CHECK(last_pol == hm::PowerMonitor::compute_policy(last_snap, pm.config()));
    }

    // Post synthetic NSProcessInfoPowerStateDidChangeNotification on macOS 12+.
    if (@available(macOS 12.0, *)) {
        @autoreleasepool {
            [[NSNotificationCenter defaultCenter]
                postNotificationName:NSProcessInfoPowerStateDidChangeNotification
                              object:[NSProcessInfo processInfo]];
        }
        std::unique_lock<std::mutex> lk(mu);
        const bool got = cv.wait_for(lk, std::chrono::seconds(2), [&] { return callback_count >= 2; });
        CHECK(got);
        CHECK_EQ(callback_count, 2);
    }

    // Stop monitor and verify observers were cleanly unregistered.
    pm.stop();
    const int count_at_stop = [&]() {
        std::lock_guard<std::mutex> lk(mu);
        return callback_count;
    }();

    @autoreleasepool {
        [[NSNotificationCenter defaultCenter]
            postNotificationName:NSProcessInfoThermalStateDidChangeNotification
                          object:[NSProcessInfo processInfo]];
        if (@available(macOS 12.0, *)) {
            [[NSNotificationCenter defaultCenter]
                postNotificationName:NSProcessInfoPowerStateDidChangeNotification
                              object:[NSProcessInfo processInfo]];
        }
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(50));

    {
        std::lock_guard<std::mutex> lk(mu);
        CHECK_EQ(callback_count, count_at_stop);
    }
}

int64_t elapsed_ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::steady_clock::now() - t0)
        .count();
}

// A sleep callback that outlives its budget must not delay the sleep acknowledgement, and
// stop()/destruction must wait for it instead of leaving a thread that uses freed state.
void test_slow_sleep_callback_is_joined() {
    constexpr auto kGiveUp = std::chrono::seconds(5);

    // stop() on a running monitor cancels and joins the timed-out callback.
    {
        std::atomic<int> entered{0};
        std::atomic<int> exited{0};
        std::atomic<bool> saw_cancel{false};
        hm::PowerMonitor pm;
        pm.set_sleep_callback_timeout_ms(50);
        pm.set_on_will_sleep([&] {
            ++entered;
            const auto t0 = std::chrono::steady_clock::now();
            while (!pm.is_sleep_cancelled() && std::chrono::steady_clock::now() - t0 < kGiveUp) {
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
            saw_cancel.store(pm.is_sleep_cancelled());
            // Outlive the cancellation: only a real join makes `exited` visible after stop().
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            ++exited;
        });
        pm.start();

        const auto t0 = std::chrono::steady_clock::now();
        pm.simulate_will_sleep();
        const auto ack_ms = elapsed_ms_since(t0);
        CHECK(ack_ms >= 50);
        CHECK(ack_ms < 2000);
        CHECK_EQ(exited.load(), 0);

        pm.stop();
        CHECK(!pm.is_running());
        CHECK_EQ(entered.load(), 1);
        CHECK_EQ(exited.load(), 1);
        CHECK(saw_cancel.load());
        CHECK(elapsed_ms_since(t0) < 4000);
    }

    // The destructor joins callbacks that never check for cancellation, even without start().
    {
        std::atomic<int> exited{0};
        {
            hm::PowerMonitor pm;
            pm.set_sleep_callback_timeout_ms(20);
            pm.set_on_will_sleep([&] {
                std::this_thread::sleep_for(std::chrono::milliseconds(200));
                ++exited;
            });
            pm.simulate_will_sleep();
            pm.simulate_will_sleep();
            CHECK_EQ(exited.load(), 0);
        }
        CHECK_EQ(exited.load(), 2);
    }

    // Waking up cancels a callback that is still running; the next sleep starts uncancelled.
    {
        std::mutex mu;
        std::condition_variable cv;
        int cancelled = 0;
        std::atomic<bool> quick{false};
        std::atomic<bool> quick_saw_cancel{true};
        hm::PowerMonitor pm;
        pm.set_sleep_callback_timeout_ms(30);
        pm.set_on_will_sleep([&] {
            if (quick.load()) {
                quick_saw_cancel.store(pm.is_sleep_cancelled());
                return;
            }
            const auto t0 = std::chrono::steady_clock::now();
            while (!pm.is_sleep_cancelled() && std::chrono::steady_clock::now() - t0 < kGiveUp) {
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
            std::lock_guard<std::mutex> lk(mu);
            if (pm.is_sleep_cancelled()) ++cancelled;
            cv.notify_all();
        });
        pm.simulate_will_sleep();
        pm.simulate_did_wake();
        {
            std::unique_lock<std::mutex> lk(mu);
            CHECK(cv.wait_for(lk, std::chrono::seconds(3), [&] { return cancelled == 1; }));
        }

        quick.store(true);
        pm.set_sleep_callback_timeout_ms(2000);
        pm.simulate_will_sleep();
        CHECK(!quick_saw_cancel.load());
    }

    // An exception in the callback is contained, with and without a timeout.
    {
        hm::PowerMonitor pm;
        std::atomic<int> calls{0};
        pm.set_on_will_sleep([&] {
            ++calls;
            throw std::runtime_error("expected test exception");
        });
        pm.set_sleep_callback_timeout_ms(1000);
        pm.simulate_will_sleep();
        pm.set_sleep_callback_timeout_ms(0);
        pm.simulate_will_sleep();
        CHECK_EQ(calls.load(), 2);
    }
}

// Notifications arrive on different threads, but callbacks must never overlap.
void test_state_notifications_are_serialized() {
    hm::PowerMonitor pm;
    std::atomic<int> inside{0};
    std::atomic<int> max_inside{0};
    std::atomic<int> calls{0};
    pm.set_on_state_change([&](const hm::PowerSnapshot&, const hm::EffectivePowerPolicy&) {
        const int now = ++inside;
        int seen = max_inside.load();
        while (now > seen && !max_inside.compare_exchange_weak(seen, now)) {}
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        --inside;
        ++calls;
    });
    pm.start();
    std::thread waker([&] {
        for (int i = 0; i < 20; ++i) pm.simulate_did_wake();
    });
    for (int i = 0; i < 20; ++i) {
        @autoreleasepool {
            [[NSNotificationCenter defaultCenter]
                postNotificationName:NSProcessInfoThermalStateDidChangeNotification
                              object:[NSProcessInfo processInfo]];
        }
    }
    waker.join();
    const auto t0 = std::chrono::steady_clock::now();
    while (calls.load() < 20 && elapsed_ms_since(t0) < 3000) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    pm.stop();
    CHECK(calls.load() >= 20);
    CHECK_EQ(max_inside.load(), 1);
}

} // namespace

int main() {
    // Keep test output clean (suppress info/debug noise unless warning/error).
    hm::LogConfig log_cfg;
    log_cfg.min_level = hm::LogLevel::Error;
    hm::Logger::instance().configure(log_cfg);

    std::printf("Running PowerMonitor unit & integration tests...\n");
    test_thermal_state_names();
    test_policy_matrix_defaults();
    test_policy_custom_configs_and_edge_cases();
    test_live_mac_snapshot();
    test_sleep_assertion_refcount_and_os_verification();
    test_start_stop_lifecycle_and_no_hangs();
    test_nsprocessinfo_observer_wiring();
    test_slow_sleep_callback_is_joined();
    test_state_notifications_are_serialized();

    if (g_failures == 0) {
        std::printf("ALL PowerMonitor TESTS PASSED.\n");
        return 0;
    }
    std::fprintf(stderr, "PowerMonitor TESTS FAILED: %d failure(s).\n", g_failures);
    return 1;
}
