#pragma once

#include <cstdint>
#include <functional>
#include <memory>

namespace hm {

enum class ThermalState : uint8_t {
    Nominal = 0,
    Fair = 1,
    Serious = 2,
    Critical = 3,
};

inline constexpr const char* thermal_state_name(ThermalState state) noexcept {
    switch (state) {
        case ThermalState::Nominal:  return "nominal";
        case ThermalState::Fair:     return "fair";
        case ThermalState::Serious:  return "serious";
        case ThermalState::Critical: return "critical";
    }
    return "unknown";
}

struct PowerSnapshot {
    bool on_battery = false;
    bool has_battery = false;
    int battery_percent = -1; // -1 if unknown / desktop
    bool low_power_mode = false;
    ThermalState thermal_state = ThermalState::Nominal;
    bool sleep_assertion_active = false;

    bool operator==(const PowerSnapshot&) const noexcept = default;
};

struct PowerPolicyConfig {
    bool enabled = true;
    bool prevent_sleep_while_active = true;
    bool unload_on_sleep = true;
    uint32_t ac_idle_timeout_sec = 300;
    uint32_t battery_idle_timeout_sec = 180;
    uint32_t battery_max_slots = 2;
    uint32_t thermal_serious_max_slots = 2;
    uint32_t thermal_critical_max_slots = 1;
    bool prefer_eco_model_on_battery = true;
};

struct EffectivePowerPolicy {
    uint32_t idle_timeout_sec = 300;
    uint32_t max_slots_cap = 0;           // 0 = uncapped
    bool prefer_eco_model = false;
    bool disable_speculative_mtp = false; // true under ThermalState::Critical or LowPowerMode

    bool operator==(const EffectivePowerPolicy&) const noexcept = default;
};

// Native macOS power, battery, thermal, and sleep/wake lifecycle monitor.
// PIMPL hides Objective-C / Foundation / IOKit / CoreFoundation types so pure
// C++ translation units can include this header cleanly.
class PowerMonitor {
public:
    using SleepCallback = std::function<void()>;
    using WakeCallback = std::function<void()>;
    using StateChangeCallback =
        std::function<void(const PowerSnapshot&, const EffectivePowerPolicy&)>;

    // RAII guard for reference-counted sleep prevention during active inference.
    class ActiveWorkGuard {
    public:
        explicit ActiveWorkGuard(PowerMonitor* monitor);
        explicit ActiveWorkGuard(PowerMonitor& monitor);
        ~ActiveWorkGuard() noexcept;

        ActiveWorkGuard(const ActiveWorkGuard&) = delete;
        ActiveWorkGuard& operator=(const ActiveWorkGuard&) = delete;

        ActiveWorkGuard(ActiveWorkGuard&& other) noexcept;
        ActiveWorkGuard& operator=(ActiveWorkGuard&& other) noexcept;

        void release() noexcept;
        explicit operator bool() const noexcept { return monitor_ != nullptr; }

    private:
        PowerMonitor* monitor_ = nullptr;
    };

    explicit PowerMonitor(const PowerPolicyConfig& cfg = {});
    ~PowerMonitor();

    PowerMonitor(const PowerMonitor&) = delete;
    PowerMonitor& operator=(const PowerMonitor&) = delete;

    // Start / stop background IOKit & NSProcessInfo observers.
    // Idempotent; destructor automatically calls stop() and releases any held sleep assertion.
    // stop() waits for a sleep callback that is still running, even one past its timeout, so
    // slow callbacks should poll is_sleep_cancelled(). Never call stop() from a callback.
    void start();
    void stop();
    bool is_running() const noexcept;

    // Thread-safe runtime configuration accessors.
    void set_config(const PowerPolicyConfig& cfg);
    PowerPolicyConfig config() const;

    // Query live macOS battery, AC/DC, Low Power Mode, thermal, and assertion state.
    PowerSnapshot query_snapshot() const;

    // Compute effective policy for the current live snapshot and configuration.
    EffectivePowerPolicy current_policy() const;

    // Pure deterministic policy computation from a snapshot + config.
    static EffectivePowerPolicy compute_policy(
        const PowerSnapshot& snap,
        const PowerPolicyConfig& cfg
    ) noexcept;

    // Lifecycle & state-change callbacks (safe to set before or after start()).
    // State changes are delivered one at a time, in the order they were observed.
    void set_on_will_sleep(SleepCallback fn);
    void set_on_did_wake(WakeCallback fn);
    void set_on_state_change(StateChangeCallback fn);

    // Reference-counted idle system sleep prevention (IOPMAssertion).
    // Transitions 0 -> 1 acquire PreventUserIdleSystemSleep when enabled;
    // transitions 1 -> 0 release it.
    void begin_active_work();
    void end_active_work();
    uint32_t active_work_count() const noexcept;
    bool is_sleep_assertion_active() const noexcept;

    // Maximum duration to wait for on_will_sleep before calling IOAllowPowerChange.
    // macOS enforces ~30s hard limit; defaults to 5000 ms for responsive lid-close.
    void set_sleep_callback_timeout_ms(uint32_t timeout_ms) noexcept;

    // For use inside on_will_sleep: true once the system has woken up or stop() was called
    // after this callback was launched, so its remaining work should be skipped.
    // On any other thread it only reports whether the monitor has been stopped.
    bool is_sleep_cancelled() const noexcept;

    // Run the same handling as the IOKit sleep / wake messages without a real power transition.
    // simulate_will_sleep() returns when the callback finishes or its timeout expires.
    void simulate_will_sleep();
    void simulate_did_wake();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace hm
