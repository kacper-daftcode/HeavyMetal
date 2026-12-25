#import <CoreFoundation/CoreFoundation.h>
#import <Foundation/Foundation.h>
#import <IOKit/IOMessage.h>
#import <IOKit/ps/IOPSKeys.h>
#import <IOKit/ps/IOPowerSources.h>
#import <IOKit/pwr_mgt/IOPMLib.h>

#include "hm/logging.hpp"
#include "hm/power_monitor.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <list>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <utility>

namespace hm {
namespace {

ThermalState map_ns_thermal_state(NSProcessInfoThermalState state) noexcept {
    switch (state) {
        case NSProcessInfoThermalStateNominal:  return ThermalState::Nominal;
        case NSProcessInfoThermalStateFair:     return ThermalState::Fair;
        case NSProcessInfoThermalStateSerious:  return ThermalState::Serious;
        case NSProcessInfoThermalStateCritical: return ThermalState::Critical;
    }
    return ThermalState::Nominal;
}

bool cf_dict_get_int(CFDictionaryRef dict, CFStringRef key, int& out) noexcept {
    if (!dict || !key) return false;
    CFTypeRef val = CFDictionaryGetValue(dict, key);
    if (!val || CFGetTypeID(val) != CFNumberGetTypeID()) return false;
    return CFNumberGetValue(static_cast<CFNumberRef>(val), kCFNumberIntType, &out) != false;
}

bool cf_dict_get_bool(CFDictionaryRef dict, CFStringRef key, bool& out) noexcept {
    if (!dict || !key) return false;
    CFTypeRef val = CFDictionaryGetValue(dict, key);
    if (!val || CFGetTypeID(val) != CFBooleanGetTypeID()) return false;
    out = CFBooleanGetValue(static_cast<CFBooleanRef>(val)) != false;
    return true;
}

bool cf_dict_has_key(CFDictionaryRef dict, CFStringRef key) noexcept {
    return dict && key && CFDictionaryGetValue(dict, key) != nullptr;
}

bool cf_dict_string_equals(CFDictionaryRef dict, CFStringRef key, CFStringRef expected) noexcept {
    if (!dict || !key || !expected) return false;
    CFTypeRef val = CFDictionaryGetValue(dict, key);
    if (!val || CFGetTypeID(val) != CFStringGetTypeID()) return false;
    return CFStringCompare(static_cast<CFStringRef>(val), expected, 0) == kCFCompareEqualTo;
}

uint32_t apply_slot_cap(uint32_t current, uint32_t cap) noexcept {
    if (cap == 0) return current;
    if (current == 0) return cap;
    return std::min(current, cap);
}

PowerSnapshot query_os_power_snapshot(bool sleep_assertion_active) noexcept {
    PowerSnapshot snap{};
    snap.sleep_assertion_active = sleep_assertion_active;

    @autoreleasepool {
        NSProcessInfo* pi = [NSProcessInfo processInfo];
        snap.thermal_state = map_ns_thermal_state([pi thermalState]);
        if (@available(macOS 12.0, *)) {
            snap.low_power_mode = [pi isLowPowerModeEnabled] ? true : false;
        }
    }

    CFTypeRef ps_info = IOPSCopyPowerSourcesInfo();
    if (ps_info != nullptr) {
        CFStringRef providing = IOPSGetProvidingPowerSourceType(ps_info);
        if (providing != nullptr &&
            CFStringCompare(providing, CFSTR(kIOPMBatteryPowerKey), 0) == kCFCompareEqualTo) {
            snap.on_battery = true;
        }

        CFArrayRef ps_list = IOPSCopyPowerSourcesList(ps_info);
        if (ps_list != nullptr) {
            const CFIndex count = CFArrayGetCount(ps_list);
            for (CFIndex i = 0; i < count; ++i) {
                CFTypeRef ps = CFArrayGetValueAtIndex(ps_list, i);
                CFDictionaryRef desc = IOPSGetPowerSourceDescription(ps_info, ps);
                if (!desc) continue;

                // Focus on the system's internal battery rather than attached accessories/UPS.
                if (cf_dict_has_key(desc, CFSTR(kIOPSTypeKey)) &&
                    !cf_dict_string_equals(desc, CFSTR(kIOPSTypeKey), CFSTR(kIOPSInternalBatteryType))) {
                    continue;
                }

                bool is_present = true;
                if (cf_dict_get_bool(desc, CFSTR(kIOPSIsPresentKey), is_present) && !is_present) {
                    continue;
                }

                snap.has_battery = true;

                int cur_cap = 0;
                int max_cap = 0;
                if (cf_dict_get_int(desc, CFSTR(kIOPSCurrentCapacityKey), cur_cap) &&
                    cf_dict_get_int(desc, CFSTR(kIOPSMaxCapacityKey), max_cap) &&
                    max_cap > 0) {
                    const int pct = static_cast<int>(
                        std::lround((100.0 * static_cast<double>(cur_cap)) / static_cast<double>(max_cap)));
                    snap.battery_percent = std::clamp(pct, 0, 100);
                }

                if (cf_dict_string_equals(desc, CFSTR(kIOPSPowerSourceStateKey), CFSTR(kIOPSBatteryPowerValue))) {
                    snap.on_battery = true;
                } else if (cf_dict_string_equals(desc, CFSTR(kIOPSPowerSourceStateKey), CFSTR(kIOPSACPowerValue))) {
                    snap.on_battery = false;
                }
                break;
            }
            CFRelease(ps_list);
        }
        CFRelease(ps_info);
    }

    return snap;
}

// Identifies the sleep notification whose callback is running on this thread.
struct SleepCallbackContext {
    const void* owner = nullptr;
    uint64_t generation = 0;
};
thread_local SleepCallbackContext t_sleep_ctx;

} // namespace

struct PowerMonitor::Impl {
    // Lifecycle serialization (never acquired by callbacks or background threads).
    std::mutex lifecycle_mu;
    std::atomic<bool> running{false};
    std::atomic<bool> stop_requested{false};

    // Background CFRunLoop thread & IOKit power registration.
    std::mutex runloop_mu;
    std::condition_variable runloop_cv;
    bool runloop_ready = false;
    CFRunLoopRef run_loop = nullptr;
    CFRunLoopSourceRef stop_source = nullptr;
    std::thread runloop_thread;

    // IOKit handles owned exclusively by runloop_thread.
    io_connect_t root_port = 0;
    IONotificationPortRef notify_port = nullptr;
    io_object_t power_notifier = 0;

    // NSNotificationCenter observers & dedicated serial queue.
    NSOperationQueue* observer_queue = nil;
    id<NSObject> thermal_observer = nil;
    id<NSObject> power_observer = nil;
    std::shared_ptr<std::atomic<bool>> observer_alive;

    // Policy configuration.
    mutable std::mutex config_mu;
    PowerPolicyConfig cfg;

    // Reference-counted sleep assertion.
    mutable std::mutex assertion_mu;
    uint32_t active_count = 0;
    std::atomic<uint32_t> active_count_atomic{0};
    IOPMAssertionID assertion_id = kIOPMNullAssertionID;
    bool assertion_held = false;
    std::atomic<bool> sleep_assertion_active{false};

    // Held for a whole state notification (snapshot, policy and callback) so the IOKit and
    // Foundation threads cannot deliver policies out of order. Acquired before state_mu.
    std::mutex notify_mu;

    // Last observed snapshot for deduplication & transition logging.
    mutable std::mutex state_mu;
    PowerSnapshot last_snapshot{};
    bool has_last_snapshot = false;

    // User callbacks (copied under callback_mu, which is released before they are invoked).
    mutable std::mutex callback_mu;
    SleepCallback on_will_sleep;
    WakeCallback on_did_wake;
    StateChangeCallback on_state_change;

    // Timeout budget for on_will_sleep before calling IOAllowPowerChange.
    std::atomic<uint32_t> sleep_callback_timeout_ms{5000};

    // Bumped on wake and stop; a sleep callback launched under an older value is cancelled.
    std::atomic<uint64_t> sleep_generation{0};

    // Sleep callbacks run on owned threads that stop() joins, including those that timed out.
    struct SleepWaitState {
        std::mutex mu;
        std::condition_variable cv;
        bool done = false;
    };
    struct SleepWorker {
        std::thread thread;
        std::shared_ptr<SleepWaitState> state;
    };
    std::mutex sleep_workers_mu;
    std::list<SleepWorker> sleep_workers;

    explicit Impl(const PowerPolicyConfig& initial_cfg) : cfg(initial_cfg) {}

    ~Impl() {
        stop();
        force_release_assertion();
    }

    PowerPolicyConfig copy_config() const {
        std::lock_guard<std::mutex> lk(config_mu);
        return cfg;
    }

    PowerSnapshot snapshot() const noexcept {
        return query_os_power_snapshot(sleep_assertion_active.load(std::memory_order_acquire));
    }

    void sync_sleep_assertion_locked() {
        const PowerPolicyConfig cfg_copy = copy_config();
        const bool want = (active_count > 0) && cfg_copy.enabled && cfg_copy.prevent_sleep_while_active;

        if (want && !assertion_held) {
            IOPMAssertionID new_id = kIOPMNullAssertionID;
            const IOReturn ret = IOPMAssertionCreateWithName(
                kIOPMAssertionTypePreventUserIdleSystemSleep,
                kIOPMAssertionLevelOn,
                CFSTR("HeavyMetal active inference"),
                &new_id);
            if (ret == kIOReturnSuccess) {
                assertion_id = new_id;
                assertion_held = true;
                sleep_assertion_active.store(true, std::memory_order_release);
                log_debug("power", "Acquired IOPMAssertion PreventUserIdleSystemSleep");
            } else {
                log_warn("power",
                         "Failed to acquire IOPMAssertion PreventUserIdleSystemSleep (IOReturn=" +
                             std::to_string(static_cast<int>(ret)) + ")");
            }
        } else if (!want && assertion_held) {
            const IOReturn ret = IOPMAssertionRelease(assertion_id);
            if (ret != kIOReturnSuccess) {
                log_warn("power",
                         "IOPMAssertionRelease failed (IOReturn=" +
                             std::to_string(static_cast<int>(ret)) + ")");
            } else {
                log_debug("power", "Released IOPMAssertion PreventUserIdleSystemSleep");
            }
            assertion_id = kIOPMNullAssertionID;
            assertion_held = false;
            sleep_assertion_active.store(false, std::memory_order_release);
        }
    }

    void force_release_assertion() noexcept {
        try {
            std::lock_guard<std::mutex> lk(assertion_mu);
            active_count = 0;
            active_count_atomic.store(0, std::memory_order_release);
            if (assertion_held) {
                (void)IOPMAssertionRelease(assertion_id);
                assertion_id = kIOPMNullAssertionID;
                assertion_held = false;
                sleep_assertion_active.store(false, std::memory_order_release);
            }
        } catch (...) {
        }
    }

    void handle_state_notification(const char* source, bool force_callback) {
        std::lock_guard<std::mutex> nlk(notify_mu);
        if (stop_requested.load(std::memory_order_acquire)) return;

        const PowerSnapshot snap = snapshot();
        const PowerPolicyConfig cfg_copy = copy_config();
        const EffectivePowerPolicy policy = PowerMonitor::compute_policy(snap, cfg_copy);

        bool changed = false;
        bool major_changed = false;
        {
            std::lock_guard<std::mutex> lk(state_mu);
            if (!has_last_snapshot) {
                changed = true;
                major_changed = true;
            } else {
                changed = !(snap == last_snapshot);
                major_changed = (snap.on_battery != last_snapshot.on_battery) ||
                                (snap.low_power_mode != last_snapshot.low_power_mode) ||
                                (snap.thermal_state != last_snapshot.thermal_state);
            }
            last_snapshot = snap;
            has_last_snapshot = true;
        }

        if (!changed && !force_callback) {
            return;
        }

        if (major_changed) {
            std::ostringstream oss;
            oss << "Power state change (" << source << "): power="
                << (snap.on_battery ? "battery" : "ac");
            if (snap.has_battery && snap.battery_percent >= 0) {
                oss << " (" << snap.battery_percent << "%)";
            }
            oss << ", low_power_mode=" << (snap.low_power_mode ? "true" : "false")
                << ", thermal=" << thermal_state_name(snap.thermal_state)
                << " -> idle_timeout=" << policy.idle_timeout_sec << "s"
                << ", max_slots_cap=" << policy.max_slots_cap
                << ", eco=" << (policy.prefer_eco_model ? "true" : "false")
                << ", disable_mtp=" << (policy.disable_speculative_mtp ? "true" : "false");
            if (snap.thermal_state == ThermalState::Serious ||
                snap.thermal_state == ThermalState::Critical) {
                log_warn("power", oss.str());
            } else {
                log_info("power", oss.str());
            }
        } else {
            log_debug("power",
                      std::string("Power telemetry update (") + source + "): battery=" +
                          std::to_string(snap.battery_percent) + "%");
        }

        StateChangeCallback cb;
        {
            std::lock_guard<std::mutex> lk(callback_mu);
            cb = on_state_change;
        }
        if (cb) {
            try {
                cb(snap, policy);
            } catch (const std::exception& e) {
                log_error("power", std::string("on_state_change callback threw: ") + e.what());
            } catch (...) {
                log_error("power", "on_state_change callback threw unknown exception");
            }
        }
    }

    void run_sleep_callback(const SleepCallback& fn, uint64_t generation) noexcept {
        const SleepCallbackContext prev = t_sleep_ctx;
        t_sleep_ctx = SleepCallbackContext{this, generation};
        try {
            fn();
        } catch (const std::exception& e) {
            log_error_nothrow("on_will_sleep callback threw: ", e.what());
        } catch (...) {
            log_error_nothrow("on_will_sleep callback threw unknown exception", "");
        }
        t_sleep_ctx = prev;
    }

    static void log_error_nothrow(const char* what, const char* detail) noexcept {
        try {
            log_error("power", std::string(what) + detail);
        } catch (...) {
        }
    }

    void reap_finished_sleep_workers_locked() {
        for (auto it = sleep_workers.begin(); it != sleep_workers.end();) {
            bool done = false;
            {
                std::lock_guard<std::mutex> lk(it->state->mu);
                done = it->state->done;
            }
            if (done) {
                it->thread.join();
                it = sleep_workers.erase(it);
            } else {
                ++it;
            }
        }
    }

    void join_all_sleep_workers() {
        std::list<SleepWorker> pending;
        {
            std::lock_guard<std::mutex> lk(sleep_workers_mu);
            pending.swap(sleep_workers);
        }
        for (auto& w : pending) {
            if (w.thread.joinable()) w.thread.join();
        }
    }

    // Runs on_will_sleep within its timeout budget. Never throws, so the caller can always
    // acknowledge the sleep notification.
    void invoke_sleep_callback_safely() noexcept {
        try {
            const uint64_t generation = sleep_generation.load(std::memory_order_acquire);
            SleepCallback cb;
            {
                std::lock_guard<std::mutex> lk(callback_mu);
                cb = on_will_sleep;
            }
            if (!cb) return;

            const uint32_t timeout_ms = sleep_callback_timeout_ms.load(std::memory_order_acquire);
            if (timeout_ms == 0) {
                run_sleep_callback(cb, generation);
                return;
            }

            auto ws = std::make_shared<SleepWaitState>();
            {
                std::lock_guard<std::mutex> lk(sleep_workers_mu);
                reap_finished_sleep_workers_locked();
                // Insert the node first: once the thread starts, nothing may throw before it is owned.
                sleep_workers.push_back(SleepWorker{std::thread{}, ws});
                try {
                    sleep_workers.back().thread =
                        std::thread([this, fn = std::move(cb), ws, generation] {
                            run_sleep_callback(fn, generation);
                            {
                                std::lock_guard<std::mutex> wlk(ws->mu);
                                ws->done = true;
                            }
                            ws->cv.notify_all();
                        });
                } catch (...) {
                    sleep_workers.pop_back();
                    throw;
                }
            }

            const auto deadline =
                std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
            bool finished = false;
            {
                std::unique_lock<std::mutex> lk(ws->mu);
                while (!ws->done && !stop_requested.load(std::memory_order_acquire)) {
                    const auto now = std::chrono::steady_clock::now();
                    if (now >= deadline) break;
                    const auto remaining = deadline - now;
                    const auto slice = std::min(
                        remaining,
                        std::chrono::steady_clock::duration(std::chrono::milliseconds(50)));
                    ws->cv.wait_for(lk, slice, [&ws] { return ws->done; });
                }
                finished = ws->done;
            }

            if (finished) {
                std::lock_guard<std::mutex> lk(sleep_workers_mu);
                reap_finished_sleep_workers_locked();
            } else {
                // The worker stays in sleep_workers and is joined by a later sleep or by stop().
                log_warn("power",
                         "on_will_sleep callback exceeded " + std::to_string(timeout_ms) +
                             " ms budget (or monitor stopping); acknowledging system sleep");
            }
        } catch (const std::exception& e) {
            log_error_nothrow("Could not run on_will_sleep callback: ", e.what());
        } catch (...) {
            log_error_nothrow("Could not run on_will_sleep callback", "");
        }
    }

    void handle_will_sleep() noexcept {
        try {
            log_info("power", "macOS system will sleep — running sleep callback");
        } catch (...) {
        }
        invoke_sleep_callback_safely();
    }

    void handle_did_wake() {
        // Cancel a sleep callback that outlived its budget before anything else runs.
        sleep_generation.fetch_add(1, std::memory_order_acq_rel);
        log_info("power", "macOS system woke from sleep — running wake callback");
        WakeCallback cb;
        {
            std::lock_guard<std::mutex> lk(callback_mu);
            cb = on_did_wake;
        }
        if (cb) {
            try {
                cb();
            } catch (const std::exception& e) {
                log_error("power", std::string("on_did_wake callback threw: ") + e.what());
            } catch (...) {
                log_error("power", "on_did_wake callback threw unknown exception");
            }
        }
        // Re-check power/thermal state in case power adapter changed while asleep.
        handle_state_notification("wake", false);
    }

    void handle_iokit_power_message(uint32_t message_type, void* message_argument) {
        const intptr_t notification_id = reinterpret_cast<intptr_t>(message_argument);
        switch (message_type) {
            case kIOMessageCanSystemSleep:
                // Idle sleep prevention is managed via PreventUserIdleSystemSleep assertions.
                // Always allow idle sleep queries when no assertion is blocking sleep.
                IOAllowPowerChange(root_port, notification_id);
                break;

            case kIOMessageSystemWillSleep:
                handle_will_sleep();
                IOAllowPowerChange(root_port, notification_id);
                break;

            case kIOMessageSystemWillNotSleep:
                log_debug("power", "macOS system sleep cancelled (kIOMessageSystemWillNotSleep)");
                break;

            case kIOMessageSystemHasPoweredOn:
                handle_did_wake();
                break;

            default:
                break;
        }
    }

    static void stop_source_perform(void* /*info*/) {
        CFRunLoopStop(CFRunLoopGetCurrent());
    }

    static void iokit_power_callback(
        void* refcon,
        io_service_t /*service*/,
        uint32_t message_type,
        void* message_argument
    ) {
        auto* self = static_cast<Impl*>(refcon);
        if (!self) return;
        try {
            self->handle_iokit_power_message(message_type, message_argument);
        } catch (const std::exception& e) {
            log_error_nothrow("Power message handler threw: ", e.what());
        } catch (...) {
            log_error_nothrow("Power message handler threw unknown exception", "");
        }
    }

    static void iops_change_callback(void* context) {
        auto* self = static_cast<Impl*>(context);
        if (!self) return;
        try {
            self->handle_state_notification("power_source", false);
        } catch (const std::exception& e) {
            log_error_nothrow("Power source handler threw: ", e.what());
        } catch (...) {
            log_error_nothrow("Power source handler threw unknown exception", "");
        }
    }

    void runloop_main() {
        @autoreleasepool {
            CFRunLoopRef rl = CFRunLoopGetCurrent();
            CFRetain(rl);

            // Version-0 wakeup/stop source guarantees zero race between stop() and CFRunLoopRunInMode.
            CFRunLoopSourceContext stop_ctx{};
            stop_ctx.version = 0;
            stop_ctx.perform = &Impl::stop_source_perform;
            CFRunLoopSourceRef local_stop_src = CFRunLoopSourceCreate(kCFAllocatorDefault, 0, &stop_ctx);
            if (local_stop_src != nullptr) {
                CFRunLoopAddSource(rl, local_stop_src, kCFRunLoopDefaultMode);
            }

            // Register for macOS sleep/wake notifications from IOPMrootDomain.
            root_port = IORegisterForSystemPower(
                this,
                &notify_port,
                &Impl::iokit_power_callback,
                &power_notifier);
            if (root_port != 0 && notify_port != nullptr) {
                CFRunLoopAddSource(
                    rl,
                    IONotificationPortGetRunLoopSource(notify_port),
                    kCFRunLoopDefaultMode);
            } else {
                log_warn("power", "IORegisterForSystemPower failed; sleep/wake callbacks disabled");
                root_port = 0;
                if (notify_port != nullptr) {
                    IONotificationPortDestroy(notify_port);
                    notify_port = nullptr;
                }
                power_notifier = 0;
            }

            // Register for AC/Battery power source change notifications on the same run loop.
            CFRunLoopSourceRef ps_source =
                IOPSNotificationCreateRunLoopSource(&Impl::iops_change_callback, this);
            if (ps_source != nullptr) {
                CFRunLoopAddSource(rl, ps_source, kCFRunLoopDefaultMode);
            } else {
                log_debug("power", "IOPSNotificationCreateRunLoopSource returned null");
            }

            {
                std::lock_guard<std::mutex> lk(runloop_mu);
                run_loop = rl;
                stop_source = local_stop_src;
                runloop_ready = true;
            }
            runloop_cv.notify_all();

            while (!stop_requested.load(std::memory_order_acquire)) {
                CFRunLoopRunInMode(kCFRunLoopDefaultMode, 1.0e10, false);
            }

            // Clear shared pointers before invalidating/releasing CF sources.
            {
                std::lock_guard<std::mutex> lk(runloop_mu);
                run_loop = nullptr;
                stop_source = nullptr;
                runloop_ready = false;
            }

            if (ps_source != nullptr) {
                CFRunLoopRemoveSource(rl, ps_source, kCFRunLoopDefaultMode);
                CFRunLoopSourceInvalidate(ps_source);
                CFRelease(ps_source);
            }

            if (root_port != 0) {
                if (notify_port != nullptr) {
                    CFRunLoopRemoveSource(
                        rl,
                        IONotificationPortGetRunLoopSource(notify_port),
                        kCFRunLoopDefaultMode);
                }
                IODeregisterForSystemPower(&power_notifier);
                IOServiceClose(root_port);
                if (notify_port != nullptr) {
                    IONotificationPortDestroy(notify_port);
                    notify_port = nullptr;
                }
                root_port = 0;
                power_notifier = 0;
            }

            if (local_stop_src != nullptr) {
                CFRunLoopRemoveSource(rl, local_stop_src, kCFRunLoopDefaultMode);
                CFRunLoopSourceInvalidate(local_stop_src);
                CFRelease(local_stop_src);
            }

            CFRelease(rl);
        }
    }

    void start() {
        std::lock_guard<std::mutex> lk(lifecycle_mu);
        if (running.load(std::memory_order_acquire)) return;

        stop_requested.store(false, std::memory_order_release);

        // Record baseline snapshot so subsequent transitions compare against startup state.
        {
            const PowerSnapshot initial = snapshot();
            std::lock_guard<std::mutex> slk(state_mu);
            last_snapshot = initial;
            has_last_snapshot = true;
        }

        // Register NSProcessInfo thermal & Low Power Mode observers on a serial queue.
        observer_alive = std::make_shared<std::atomic<bool>>(true);
        @autoreleasepool {
            observer_queue = [[NSOperationQueue alloc] init];
            observer_queue.name = @"com.heavymetal.power_monitor";
            observer_queue.maxConcurrentOperationCount = 1;

            NSNotificationCenter* nc = [NSNotificationCenter defaultCenter];
            auto alive = observer_alive;
            Impl* raw_self = this;

            thermal_observer = [nc
                addObserverForName:NSProcessInfoThermalStateDidChangeNotification
                            object:nil
                             queue:observer_queue
                        usingBlock:^(NSNotification* _Nonnull /*note*/) {
                            if (!alive->load(std::memory_order_acquire)) return;
                            raw_self->handle_state_notification("thermal", true);
                        }];

            if (@available(macOS 12.0, *)) {
                power_observer = [nc
                    addObserverForName:NSProcessInfoPowerStateDidChangeNotification
                                object:nil
                                 queue:observer_queue
                            usingBlock:^(NSNotification* _Nonnull /*note*/) {
                                if (!alive->load(std::memory_order_acquire)) return;
                                raw_self->handle_state_notification("low_power_mode", true);
                            }];
            }
        }

        // Launch dedicated CFRunLoop thread for IOKit sleep/wake + power source events.
        {
            std::lock_guard<std::mutex> rlk(runloop_mu);
            runloop_ready = false;
        }
        runloop_thread = std::thread(&Impl::runloop_main, this);

        {
            std::unique_lock<std::mutex> rlk(runloop_mu);
            runloop_cv.wait(rlk, [this] { return runloop_ready; });
        }

        running.store(true, std::memory_order_release);
    }

    void stop() {
        std::lock_guard<std::mutex> lk(lifecycle_mu);
        if (!running.load(std::memory_order_acquire) && !runloop_thread.joinable()) {
            // simulate_will_sleep() can leave a worker behind without start().
            sleep_generation.fetch_add(1, std::memory_order_acq_rel);
            join_all_sleep_workers();
            return;
        }

        stop_requested.store(true, std::memory_order_release);
        sleep_generation.fetch_add(1, std::memory_order_acq_rel);
        if (observer_alive) {
            observer_alive->store(false, std::memory_order_release);
        }

        // Wake and stop the CFRunLoop thread deterministically via the persistent stop source.
        {
            std::lock_guard<std::mutex> rlk(runloop_mu);
            if (stop_source != nullptr) {
                CFRunLoopSourceSignal(stop_source);
            }
            if (run_loop != nullptr) {
                CFRunLoopWakeUp(run_loop);
                CFRunLoopStop(run_loop);
            }
        }

        // Unregister NSNotificationCenter observers and drain any in-flight block.
        @autoreleasepool {
            NSNotificationCenter* nc = [NSNotificationCenter defaultCenter];
            if (thermal_observer != nil) {
                [nc removeObserver:thermal_observer];
                thermal_observer = nil;
            }
            if (power_observer != nil) {
                [nc removeObserver:power_observer];
                power_observer = nil;
            }
            if (observer_queue != nil) {
                [observer_queue waitUntilAllOperationsAreFinished];
                observer_queue = nil;
            }
        }
        observer_alive.reset();

        if (runloop_thread.joinable()) {
            runloop_thread.join();
        }
        // The run loop has exited, so no new sleep worker can appear.
        join_all_sleep_workers();

        running.store(false, std::memory_order_release);
    }
};

// --- PowerMonitor::ActiveWorkGuard ---

PowerMonitor::ActiveWorkGuard::ActiveWorkGuard(PowerMonitor* monitor)
    : monitor_(monitor) {
    if (monitor_ != nullptr) {
        monitor_->begin_active_work();
    }
}

PowerMonitor::ActiveWorkGuard::ActiveWorkGuard(PowerMonitor& monitor)
    : ActiveWorkGuard(&monitor) {}

PowerMonitor::ActiveWorkGuard::~ActiveWorkGuard() noexcept {
    release();
}

PowerMonitor::ActiveWorkGuard::ActiveWorkGuard(ActiveWorkGuard&& other) noexcept
    : monitor_(other.monitor_) {
    other.monitor_ = nullptr;
}

PowerMonitor::ActiveWorkGuard& PowerMonitor::ActiveWorkGuard::operator=(ActiveWorkGuard&& other) noexcept {
    if (this != &other) {
        release();
        monitor_ = other.monitor_;
        other.monitor_ = nullptr;
    }
    return *this;
}

void PowerMonitor::ActiveWorkGuard::release() noexcept {
    if (monitor_ != nullptr) {
        PowerMonitor* m = monitor_;
        monitor_ = nullptr;
        try {
            m->end_active_work();
        } catch (...) {
        }
    }
}

// --- PowerMonitor ---

PowerMonitor::PowerMonitor(const PowerPolicyConfig& cfg)
    : impl_(std::make_unique<Impl>(cfg)) {}

PowerMonitor::~PowerMonitor() = default;

void PowerMonitor::start() {
    impl_->start();
}

void PowerMonitor::stop() {
    impl_->stop();
}

bool PowerMonitor::is_running() const noexcept {
    return impl_->running.load(std::memory_order_acquire);
}

void PowerMonitor::set_config(const PowerPolicyConfig& cfg) {
    {
        std::lock_guard<std::mutex> clk(impl_->config_mu);
        impl_->cfg = cfg;
    }
    {
        std::lock_guard<std::mutex> alk(impl_->assertion_mu);
        impl_->sync_sleep_assertion_locked();
    }
}

PowerPolicyConfig PowerMonitor::config() const {
    return impl_->copy_config();
}

PowerSnapshot PowerMonitor::query_snapshot() const {
    return impl_->snapshot();
}

EffectivePowerPolicy PowerMonitor::current_policy() const {
    return compute_policy(query_snapshot(), config());
}

EffectivePowerPolicy PowerMonitor::compute_policy(
    const PowerSnapshot& snap,
    const PowerPolicyConfig& cfg
) noexcept {
    EffectivePowerPolicy policy{};
    policy.idle_timeout_sec = cfg.ac_idle_timeout_sec;
    policy.max_slots_cap = 0;
    policy.prefer_eco_model = false;
    policy.disable_speculative_mtp = false;

    if (!cfg.enabled) {
        return policy;
    }

    // Idle unload timeout: tighten on battery, or under Low Power Mode on AC.
    if (snap.on_battery) {
        policy.idle_timeout_sec = cfg.battery_idle_timeout_sec;
    } else if (snap.low_power_mode && cfg.battery_idle_timeout_sec > 0) {
        policy.idle_timeout_sec = (cfg.ac_idle_timeout_sec == 0)
                                      ? cfg.battery_idle_timeout_sec
                                      : std::min(cfg.ac_idle_timeout_sec, cfg.battery_idle_timeout_sec);
    }

    // Concurrency slot cap: take the strictest non-zero cap across active constraints.
    if (snap.on_battery || snap.low_power_mode) {
        policy.max_slots_cap = apply_slot_cap(policy.max_slots_cap, cfg.battery_max_slots);
    }
    if (snap.thermal_state == ThermalState::Serious) {
        policy.max_slots_cap = apply_slot_cap(policy.max_slots_cap, cfg.thermal_serious_max_slots);
    } else if (snap.thermal_state == ThermalState::Critical) {
        policy.max_slots_cap = apply_slot_cap(policy.max_slots_cap, cfg.thermal_serious_max_slots);
        policy.max_slots_cap = apply_slot_cap(policy.max_slots_cap, cfg.thermal_critical_max_slots);
    }

    // Eco model preference on battery or Low Power Mode.
    policy.prefer_eco_model =
        cfg.prefer_eco_model_on_battery && (snap.on_battery || snap.low_power_mode);

    // Disable speculative MTP drafting under Critical thermal pressure or Low Power Mode.
    policy.disable_speculative_mtp =
        (snap.thermal_state == ThermalState::Critical) || snap.low_power_mode;

    return policy;
}

void PowerMonitor::set_on_will_sleep(SleepCallback fn) {
    std::lock_guard<std::mutex> lk(impl_->callback_mu);
    impl_->on_will_sleep = std::move(fn);
}

void PowerMonitor::set_on_did_wake(WakeCallback fn) {
    std::lock_guard<std::mutex> lk(impl_->callback_mu);
    impl_->on_did_wake = std::move(fn);
}

void PowerMonitor::set_on_state_change(StateChangeCallback fn) {
    std::lock_guard<std::mutex> lk(impl_->callback_mu);
    impl_->on_state_change = std::move(fn);
}

void PowerMonitor::begin_active_work() {
    std::lock_guard<std::mutex> lk(impl_->assertion_mu);
    ++impl_->active_count;
    impl_->active_count_atomic.store(impl_->active_count, std::memory_order_release);
    impl_->sync_sleep_assertion_locked();
}

void PowerMonitor::end_active_work() {
    std::lock_guard<std::mutex> lk(impl_->assertion_mu);
    if (impl_->active_count == 0) {
        log_warn("power", "end_active_work() called with active_work_count == 0; ignoring");
        return;
    }
    --impl_->active_count;
    impl_->active_count_atomic.store(impl_->active_count, std::memory_order_release);
    impl_->sync_sleep_assertion_locked();
}

uint32_t PowerMonitor::active_work_count() const noexcept {
    return impl_->active_count_atomic.load(std::memory_order_acquire);
}

bool PowerMonitor::is_sleep_assertion_active() const noexcept {
    return impl_->sleep_assertion_active.load(std::memory_order_acquire);
}

void PowerMonitor::set_sleep_callback_timeout_ms(uint32_t timeout_ms) noexcept {
    impl_->sleep_callback_timeout_ms.store(timeout_ms, std::memory_order_release);
}

bool PowerMonitor::is_sleep_cancelled() const noexcept {
    if (t_sleep_ctx.owner == impl_.get()) {
        return impl_->sleep_generation.load(std::memory_order_acquire) != t_sleep_ctx.generation;
    }
    return impl_->stop_requested.load(std::memory_order_acquire);
}

void PowerMonitor::simulate_will_sleep() {
    impl_->handle_will_sleep();
}

void PowerMonitor::simulate_did_wake() {
    impl_->handle_did_wake();
}

} // namespace hm
