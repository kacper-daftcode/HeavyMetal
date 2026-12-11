#import <Foundation/Foundation.h>
#include <dispatch/dispatch.h>

#include "hm/auto_router.hpp"
#include "hm/bailing_server_backend.hpp"
#include "hm/hmq_format.hpp"
#include "hm/logging.hpp"
#include "hm/metal_context.hpp"
#include "hm/model_manager.hpp"
#include "hm/power_monitor.hpp"
#include "hm/server_backend.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <limits>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

namespace hm {

struct ModelManagerBackend::Impl {
    struct ManagedModel {
        std::string id;
        std::vector<std::string> aliases;
        std::string arch;
        bool is_bailing = false;
        bool supports_vision = true;
        ServerEngineConfig engine_cfg;
        uint32_t base_idle_timeout_sec = 300;
        uint64_t estimated_memory_bytes = 0;

        std::shared_ptr<InferenceBackend> backend;
        std::shared_ptr<LazyHeavyMetalHttpBackend> qwen;
        std::shared_ptr<LazyBailingHttpBackend> bailing;
        std::atomic<int64_t> last_used_ms{0};
    };

    void apply_power_policy(const PowerSnapshot& snap, const EffectivePowerPolicy& pol) {
        for (auto& m : models) {
            if (m->base_idle_timeout_sec == 0) continue; // explicitly pinned
            uint32_t eff = m->base_idle_timeout_sec;
            if ((snap.on_battery || snap.low_power_mode) && pol.idle_timeout_sec > 0) {
                eff = std::min(eff, pol.idle_timeout_sec);
            }
            if (m->qwen) m->qwen->set_idle_timeout_sec(eff);
            if (m->bailing) m->bailing->set_idle_timeout_sec(eff);
        }
    }

    std::vector<std::unique_ptr<ManagedModel>> models;
    std::unordered_map<std::string, size_t> alias_to_idx;
    size_t default_idx = 0;
    uint64_t max_loaded_memory_bytes = 0;
    uint32_t default_idle_timeout_sec = 300;
    std::chrono::steady_clock::time_point start_time;

    mutable std::mutex budget_mu;
    mutable std::mutex power_policy_mu;
    bool has_last_power_policy = false;
    bool last_on_battery = false;
    bool last_low_power_mode = false;
    ThermalState last_thermal_state = ThermalState::Nominal;
    EffectivePowerPolicy last_effective_policy{};
    std::atomic<bool> shutting_down{false};
    std::unique_ptr<PowerMonitor> power_monitor;

    dispatch_queue_t mp_queue = nullptr;
    dispatch_source_t mp_source = nullptr;

    std::vector<AutoRouterModelInfo> build_router_candidates() const {
        std::vector<AutoRouterModelInfo> out;
        for (const auto& m : models) {
            const bool loaded = m->backend->is_loaded();
            const uint32_t active_slots = loaded ? m->backend->get_metrics().active_slots : 0u;
            AutoRouterModelInfo primary;
            primary.id = m->id;
            primary.arch = m->arch;
            primary.is_lite = false;
            primary.supports_vision = m->supports_vision;
            primary.max_seq_len = m->engine_cfg.max_seq_len;
            primary.loaded = loaded;
            primary.active_slots = active_slots;
            primary.estimated_memory_bytes = m->estimated_memory_bytes;
            out.push_back(std::move(primary));

            for (const auto& alias : m->aliases) {
                AutoRouterModelInfo lite;
                lite.id = alias;
                lite.arch = m->arch;
                lite.is_lite = true;
                lite.supports_vision = m->supports_vision;
                lite.max_seq_len = m->engine_cfg.max_seq_len;
                lite.loaded = loaded;
                lite.active_slots = active_slots;
                lite.estimated_memory_bytes = m->estimated_memory_bytes;
                out.push_back(std::move(lite));
            }
        }
        return out;
    }

    int64_t now_ms() const noexcept {
        return std::chrono::duration_cast<std::chrono::milliseconds>(
                   std::chrono::steady_clock::now() - start_time)
            .count();
    }

    size_t resolve_index(const std::string& name) const {
        if (name.empty()) return default_idx;
        auto it = alias_to_idx.find(name);
        if (it != alias_to_idx.end()) return it->second;
        throw std::invalid_argument("Model not found: " + name);
    }

    void ensure_memory_budget_for(size_t target_idx) {
        if (max_loaded_memory_bytes == 0) return;
        std::lock_guard<std::mutex> lk(budget_mu);
        auto& target = *models[target_idx];
        if (target.backend->is_loaded()) return;

        for (;;) {
            uint64_t loaded_bytes = 0;
            size_t victim_idx = models.size();
            int64_t oldest_ms = std::numeric_limits<int64_t>::max();

            for (size_t i = 0; i < models.size(); ++i) {
                if (i == target_idx) continue;
                auto& m = *models[i];
                if (!m.backend->is_loaded()) continue;
                loaded_bytes += m.estimated_memory_bytes;
                auto ms = m.backend->get_metrics();
                if (ms.active_slots == 0 && ms.queued == 0) {
                    const int64_t lu = m.last_used_ms.load(std::memory_order_acquire);
                    if (lu < oldest_ms) {
                        oldest_ms = lu;
                        victim_idx = i;
                    }
                }
            }

            if (loaded_bytes + target.estimated_memory_bytes <= max_loaded_memory_bytes) {
                break;
            }
            if (victim_idx >= models.size()) {
                log_warn("model_manager",
                         "Loading '" + target.id + "' exceeds memory budget (" +
                             std::to_string((loaded_bytes + target.estimated_memory_bytes) / (1024ULL * 1024 * 1024)) +
                             " GiB > " + std::to_string(max_loaded_memory_bytes / (1024ULL * 1024 * 1024)) +
                             " GiB), but no idle models are available to evict");
                break;
            }
            auto& victim = *models[victim_idx];
            log_info("model_manager",
                     "Evicting idle model '" + victim.id + "' to stay within memory budget before waking '" +
                         target.id + "'");
            if (!victim.backend->unload_if_idle()) {
                break;
            }
        }
    }

    void handle_memory_pressure(unsigned long event_flags) {
        if (shutting_down.load(std::memory_order_acquire)) return;
        const bool is_critical = (event_flags & DISPATCH_MEMORYPRESSURE_CRITICAL) != 0;
        if (is_critical) {
            log_warn("memory_pressure", "macOS CRITICAL memory pressure detected — unloading all idle models");
            for (auto& m : models) {
                if (m->backend->is_loaded()) {
                    (void)m->backend->unload_if_idle();
                }
            }
        } else if ((event_flags & DISPATCH_MEMORYPRESSURE_WARN) != 0) {
            // Unload idle models that have been idle for >= 30s
            uint32_t unloaded = 0;
            for (auto& m : models) {
                if (!m->backend->is_loaded()) continue;
                auto idle = m->backend->idle_status();
                if (idle.idle_seconds >= 30.0 && m->backend->unload_if_idle()) {
                    ++unloaded;
                }
            }
            if (unloaded > 0) {
                log_warn("memory_pressure",
                         "macOS WARN memory pressure — unloaded " + std::to_string(unloaded) + " idle model(s)");
            }
        }
    }

    void start_memory_pressure_observer() {
        mp_queue = dispatch_queue_create("com.heavymetal.memory_pressure", DISPATCH_QUEUE_SERIAL);
        mp_source = dispatch_source_create(
            DISPATCH_SOURCE_TYPE_MEMORYPRESSURE,
            0,
            DISPATCH_MEMORYPRESSURE_WARN | DISPATCH_MEMORYPRESSURE_CRITICAL,
            mp_queue
        );
        Impl* raw_self = this;
        dispatch_source_set_event_handler(mp_source, ^{
            unsigned long flags = dispatch_source_get_data(raw_self->mp_source);
            raw_self->handle_memory_pressure(flags);
        });
        dispatch_resume(mp_source);
    }

    void stop_memory_pressure_observer() {
        if (mp_source) {
            dispatch_source_cancel(mp_source);
            // Synchronize with queue so no callback runs after Impl destruction
            if (mp_queue) {
                dispatch_sync(mp_queue, ^{});
            }
            mp_source = nullptr;
        }
        mp_queue = nullptr;
    }
};

ModelManagerBackend::ModelManagerBackend(const AppConfig& app_cfg)
    : impl_(std::make_unique<Impl>()) {
    if (app_cfg.models.empty()) {
        throw std::invalid_argument(
            "No models configured. Run 'hm init' or pass '--model <hmq_dir>'."
        );
    }

    impl_->start_time = std::chrono::steady_clock::now();
    impl_->default_idle_timeout_sec = app_cfg.idle_timeout_sec;

    const DeviceInfo dev = probe_metal_device();
    if (app_cfg.max_loaded_memory_bytes > 0) {
        impl_->max_loaded_memory_bytes = app_cfg.max_loaded_memory_bytes;
    } else if (dev.recommended_working_set_bytes > 0) {
        impl_->max_loaded_memory_bytes = static_cast<uint64_t>(
            static_cast<double>(dev.recommended_working_set_bytes) * 0.82);
    }

    bool found_default = false;
    for (size_t i = 0; i < app_cfg.models.size(); ++i) {
        const auto& mcfg = app_cfg.models[i];
        ServerEngineConfig sc = resolve_model_engine_config(app_cfg, mcfg, dev.recommended_working_set_bytes);

        const auto manifest_path = sc.model_dir / "manifest.json";
        if (!std::filesystem::exists(manifest_path)) {
            throw std::runtime_error(
                "Model '" + sc.model_id + "' missing manifest.json at: " + sc.model_dir.string()
            );
        }
        HmqManifest manifest = HmqManifest::load_from_file(manifest_path);

        auto managed = std::make_unique<Impl::ManagedModel>();
        managed->id = sc.model_id;
        managed->arch = manifest.model_type;
        managed->is_bailing = manifest.is_bailing();
        managed->supports_vision = !managed->is_bailing && (manifest.config.vision_depth > 0);
        managed->engine_cfg = sc;
        managed->base_idle_timeout_sec = sc.idle_timeout_sec;
        managed->estimated_memory_bytes = estimate_model_memory_bytes(sc);

        if (managed->is_bailing) {
            managed->bailing = std::make_shared<LazyBailingHttpBackend>(sc);
            managed->backend = managed->bailing;
        } else {
            managed->qwen = std::make_shared<LazyHeavyMetalHttpBackend>(sc);
            managed->backend = managed->qwen;
        }

        const size_t idx = impl_->models.size();
        const auto all_ids = managed->backend->model_ids();
        for (const auto& mid : all_ids) {
            if (mid != managed->id) managed->aliases.push_back(mid);
            if (impl_->alias_to_idx.count(mid)) {
                throw std::invalid_argument("Duplicate model ID registered: " + mid);
            }
            impl_->alias_to_idx.emplace(mid, idx);
        }
        if (mcfg.is_default && !found_default) {
            impl_->default_idx = idx;
            found_default = true;
        }

        std::ostringstream msg;
        msg << "Registered model '" << managed->id << "' (arch=" << managed->arch
            << ", est_mem=" << (managed->estimated_memory_bytes / (1024ULL * 1024 * 1024))
            << " GiB, start_idle=" << (sc.start_idle ? "true" : "false")
            << ", idle_timeout=" << sc.idle_timeout_sec << "s)";
        if (!managed->aliases.empty()) {
            msg << " aliases=[";
            for (size_t a = 0; a < managed->aliases.size(); ++a) {
                if (a > 0) msg << ",";
                msg << managed->aliases[a];
            }
            msg << "]";
        }
        log_info("model_manager", msg.str());
        impl_->models.push_back(std::move(managed));
    }

    impl_->start_memory_pressure_observer();

    // Start native macOS battery / thermal / sleep-wake lifecycle monitor
    impl_->power_monitor = std::make_unique<PowerMonitor>(app_cfg.power);
    if (app_cfg.power.enabled) {
        Impl* raw = impl_.get();
        impl_->power_monitor->set_on_will_sleep([raw]() {
            if (raw->shutting_down.load(std::memory_order_acquire)) return;
            if (!raw->power_monitor->config().unload_on_sleep) return;
            log_info("power", "macOS system sleep notification — unloading idle models & flushing L2 cache");
            for (auto& m : raw->models) {
                if (m->backend->is_loaded()) {
                    (void)m->backend->unload_if_idle();
                }
            }
        });
        impl_->power_monitor->set_on_did_wake([]() {
            log_info("power", "macOS system woke from sleep — HeavyMetal ready (auto-wake active)");
        });
        impl_->power_monitor->set_on_state_change([raw](const PowerSnapshot& snap, const EffectivePowerPolicy& pol) {
            if (raw->shutting_down.load(std::memory_order_acquire)) return;
            bool significant_change = false;
            {
                std::lock_guard<std::mutex> lk(raw->power_policy_mu);
                if (!raw->has_last_power_policy ||
                    raw->last_on_battery != snap.on_battery ||
                    raw->last_low_power_mode != snap.low_power_mode ||
                    raw->last_thermal_state != snap.thermal_state ||
                    raw->last_effective_policy != pol) {
                    raw->has_last_power_policy = true;
                    raw->last_on_battery = snap.on_battery;
                    raw->last_low_power_mode = snap.low_power_mode;
                    raw->last_thermal_state = snap.thermal_state;
                    raw->last_effective_policy = pol;
                    significant_change = true;
                }
            }
            if (!significant_change) {
                // Routine 1% battery level tick with no policy or power-source change — skip log/watchdog churn.
                return;
            }
            raw->apply_power_policy(snap, pol);
            std::ostringstream oss;
            oss << "Applied power policy: source=" << (snap.on_battery ? "battery" : "AC")
                << " (" << snap.battery_percent << "%)"
                << " low_power=" << (snap.low_power_mode ? "ON" : "OFF")
                << " thermal=" << thermal_state_name(snap.thermal_state)
                << " -> eco=" << (pol.prefer_eco_model ? "ON" : "OFF")
                << " idle_timeout=" << pol.idle_timeout_sec << "s";
            log_info("power", oss.str());
        });
        impl_->power_monitor->start();
        {
            const PowerSnapshot init_snap = impl_->power_monitor->query_snapshot();
            const EffectivePowerPolicy init_pol = impl_->power_monitor->current_policy();
            {
                std::lock_guard<std::mutex> lk(impl_->power_policy_mu);
                impl_->has_last_power_policy = true;
                impl_->last_on_battery = init_snap.on_battery;
                impl_->last_low_power_mode = init_snap.low_power_mode;
                impl_->last_thermal_state = init_snap.thermal_state;
                impl_->last_effective_policy = init_pol;
            }
            impl_->apply_power_policy(init_snap, init_pol);
        }
    }
}

ModelManagerBackend::~ModelManagerBackend() {
    shutdown();
}

std::string ModelManagerBackend::model_id() {
    return impl_->models[impl_->default_idx]->id;
}

std::vector<std::string> ModelManagerBackend::model_ids() {
    std::vector<std::string> out;
    for (const auto& m : impl_->models) {
        for (const auto& id : m->backend->model_ids()) {
            out.push_back(id);
        }
    }
    if (!out.empty()) {
        out.emplace_back("auto");
    }
    return out;
}

bool ModelManagerBackend::has_model(const std::string& id) {
    if (is_auto_model_name(id)) return !impl_->models.empty();
    return impl_->alias_to_idx.find(id) != impl_->alias_to_idx.end();
}

std::string ModelManagerBackend::resolve_model_for_request(
    const ChatCompletionRequest& req,
    std::string* out_reason
) {
    if (!is_auto_model_name(req.model)) {
        if (out_reason) out_reason->clear();
        return req.model;
    }
    bool on_battery = false;
    bool prefer_eco = false;
    if (impl_->power_monitor) {
        const PowerSnapshot snap = impl_->power_monitor->query_snapshot();
        const EffectivePowerPolicy pol = impl_->power_monitor->current_policy();
        on_battery = snap.on_battery;
        prefer_eco = pol.prefer_eco_model;
    } else {
        on_battery = detect_macos_on_battery();
    }
    const AutoRouterSignals sig = extract_router_signals(req, on_battery, prefer_eco);
    const RouteDecision dec = select_auto_model(sig, impl_->build_router_candidates());
    if (dec.model_id.empty()) {
        if (out_reason) *out_reason = "fallback_default";
        return model_id();
    }
    if (out_reason) *out_reason = dec.reason;
    log_info("auto_router", "Routed 'auto' -> '" + dec.model_id + "' (" + dec.reason + ")");
    return dec.model_id;
}

std::optional<PowerSnapshot> ModelManagerBackend::power_snapshot() const {
    if (!impl_->power_monitor) return std::nullopt;
    return impl_->power_monitor->query_snapshot();
}

std::optional<EffectivePowerPolicy> ModelManagerBackend::power_policy() const {
    if (!impl_->power_monitor) return std::nullopt;
    return impl_->power_monitor->current_policy();
}

JevScoreOutput ModelManagerBackend::score_decision_candidates(
    const std::string& model,
    const std::string& prefix,
    const std::string& suffix,
    const std::vector<std::string>& images,
    const std::vector<std::string>& candidate_labels,
    bool allow_local_file_images,
    std::atomic<bool>& client_disconnected
) {
    return score_decision_candidates_ex(
        model, prefix, suffix, images, candidate_labels,
        allow_local_file_images, client_disconnected, JevScoreOptions{});
}

JevScoreOutput ModelManagerBackend::score_decision_candidates_ex(
    const std::string& model,
    const std::string& prefix,
    const std::string& suffix,
    const std::vector<std::string>& images,
    const std::vector<std::string>& candidate_labels,
    bool allow_local_file_images,
    std::atomic<bool>& client_disconnected,
    const JevScoreOptions& opts
) {
    const size_t idx = impl_->resolve_index(model);
    auto& m = *impl_->models[idx];
    if (client_disconnected.load(std::memory_order_acquire) ||
        (opts.poll_disconnected && opts.poll_disconnected())) {
        client_disconnected.store(true, std::memory_order_release);
        throw std::runtime_error("Client disconnected during /v1/decide");
    }
    if (opts.no_wake && !m.backend->is_loaded()) {
        throw ModelSleepingError("Model '" + m.id + "' is currently unloaded (no_wake=true)");
    }
    PowerMonitor::ActiveWorkGuard work_guard(impl_->power_monitor.get());
    impl_->ensure_memory_budget_for(idx);
    if (!opts.no_touch_idle) {
        m.last_used_ms.store(impl_->now_ms(), std::memory_order_release);
    }
    JevScoreOutput out = m.backend->score_decision_candidates_ex(
        model, prefix, suffix, images, candidate_labels, allow_local_file_images, client_disconnected, opts);
    if (!opts.no_touch_idle) {
        m.last_used_ms.store(impl_->now_ms(), std::memory_order_release);
    }
    return out;
}

bool ModelManagerBackend::uses_bailing_tool_format() const noexcept {
    return impl_->models[impl_->default_idx]->is_bailing;
}

bool ModelManagerBackend::uses_bailing_tool_format_for_model(const std::string& model) const noexcept {
    if (model.empty()) return impl_->models[impl_->default_idx]->is_bailing;
    auto it = impl_->alias_to_idx.find(model);
    if (it == impl_->alias_to_idx.end()) return false;
    return impl_->models[it->second]->is_bailing;
}

MetricsSnapshot ModelManagerBackend::get_metrics() {
    MetricsSnapshot agg{};
    agg.uptime_sec = std::chrono::duration<double>(
                         std::chrono::steady_clock::now() - impl_->start_time)
                         .count();
    agg.gpu_allocated_bytes = query_gpu_allocated_bytes();

    double max_tok_s = 0.0;
    double max_prefill_tok_s = 0.0;
    double sum_hit_weighted = 0.0;
    uint64_t sum_prompt = 0;
    double max_mtp = 0.0;

    for (const auto& m : impl_->models) {
        MetricsSnapshot ms = m->backend->get_metrics();
        agg.active_slots += ms.active_slots;
        agg.queued += ms.queued;
        agg.l1_pages_used += ms.l1_pages_used;
        agg.l2_bytes += ms.l2_bytes;
        agg.total_requests += ms.total_requests;
        agg.total_prompt_tokens += ms.total_prompt_tokens;
        agg.total_completion_tokens += ms.total_completion_tokens;
        max_tok_s = std::max(max_tok_s, ms.tok_s);
        max_prefill_tok_s = std::max(max_prefill_tok_s, ms.prefill_tok_s);
        max_mtp = std::max(max_mtp, ms.mtp_accept_rate);
        if (ms.total_prompt_tokens > 0) {
            sum_hit_weighted += ms.prefix_cache_hit_rate * static_cast<double>(ms.total_prompt_tokens);
            sum_prompt += ms.total_prompt_tokens;
        }
    }
    agg.tok_s = max_tok_s;
    agg.prefill_tok_s = max_prefill_tok_s;
    agg.mtp_accept_rate = max_mtp;
    agg.prefix_cache_hit_rate = (sum_prompt > 0) ? (sum_hit_weighted / static_cast<double>(sum_prompt)) : 0.0;
    return agg;
}

WakeResult ModelManagerBackend::wake() {
    return wake_model(impl_->models[impl_->default_idx]->id);
}

WakeResult ModelManagerBackend::wake_model(const std::string& model) {
    const size_t idx = impl_->resolve_index(model);
    impl_->ensure_memory_budget_for(idx);
    auto& m = *impl_->models[idx];
    m.last_used_ms.store(impl_->now_ms(), std::memory_order_release);
    return m.backend->wake();
}

IdleStatus ModelManagerBackend::idle_status() const noexcept {
    IdleStatus out{};
    if (impl_->power_monitor) {
        out.idle_timeout_sec = impl_->power_monitor->current_policy().idle_timeout_sec;
    } else {
        out.idle_timeout_sec = impl_->default_idle_timeout_sec;
    }
    double min_idle = std::numeric_limits<double>::max();
    bool any_loaded = false;
    for (const auto& m : impl_->models) {
        if (m->backend->is_loaded()) {
            any_loaded = true;
            auto st = m->backend->idle_status();
            min_idle = std::min(min_idle, st.idle_seconds);
        }
    }
    out.idle_seconds = any_loaded ? min_idle : 0.0;
    return out;
}

bool ModelManagerBackend::unload_if_idle() {
    bool all_ok = true;
    for (auto& m : impl_->models) {
        if (m->backend->is_loaded()) {
            if (!m->backend->unload_if_idle()) {
                all_ok = false;
            }
        }
    }
    return all_ok;
}

bool ModelManagerBackend::unload_model_if_idle(const std::string& model) {
    const size_t idx = impl_->resolve_index(model);
    return impl_->models[idx]->backend->unload_if_idle();
}

bool ModelManagerBackend::is_loaded() const noexcept {
    for (const auto& m : impl_->models) {
        if (m->backend->is_loaded()) return true;
    }
    return false;
}

std::vector<ModelRuntimeStatus> ModelManagerBackend::model_statuses() {
    std::vector<ModelRuntimeStatus> out;
    out.reserve(impl_->models.size());
    for (const auto& m : impl_->models) {
        ModelRuntimeStatus st;
        st.id = m->id;
        st.aliases = m->aliases;
        st.arch = m->arch;
        st.loaded = m->backend->is_loaded();
        st.estimated_memory_bytes = m->estimated_memory_bytes;
        const auto idle = m->backend->idle_status();
        st.idle_timeout_sec = idle.idle_timeout_sec;
        st.idle_seconds = idle.idle_seconds;
        const auto ms = m->backend->get_metrics();
        st.active_slots = ms.active_slots;
        st.queued = ms.queued;
        st.tok_s = ms.tok_s;
        out.push_back(std::move(st));
    }
    return out;
}

void ModelManagerBackend::run_chat_completion(
    const ChatCompletionRequest& req,
    const StreamCallback& on_chunk,
    std::atomic<bool>& client_disconnected
) {
    ChatCompletionRequest routed = req;
    if (is_auto_model_name(routed.model)) {
        routed.model = resolve_model_for_request(routed);
    }
    const size_t idx = impl_->resolve_index(routed.model);
    auto& m = *impl_->models[idx];
    if (client_disconnected.load(std::memory_order_acquire) ||
        (routed.poll_disconnected && routed.poll_disconnected())) {
        client_disconnected.store(true, std::memory_order_release);
        return;
    }
    if (routed.no_wake && !m.backend->is_loaded()) {
        throw ModelSleepingError("Model '" + m.id + "' is currently unloaded (no_wake=true)");
    }
    PowerMonitor::ActiveWorkGuard work_guard(impl_->power_monitor.get());
    impl_->ensure_memory_budget_for(idx);
    if (!routed.no_touch_idle) {
        m.last_used_ms.store(impl_->now_ms(), std::memory_order_release);
    }
    m.backend->run_chat_completion(routed, on_chunk, client_disconnected);
    if (!routed.no_touch_idle) {
        m.last_used_ms.store(impl_->now_ms(), std::memory_order_release);
    }
}

void ModelManagerBackend::run_completion(
    const CompletionRequest& req,
    const StreamCallback& on_chunk,
    std::atomic<bool>& client_disconnected
) {
    PowerMonitor::ActiveWorkGuard work_guard(impl_->power_monitor.get());
    const size_t idx = impl_->resolve_index(req.model);
    impl_->ensure_memory_budget_for(idx);
    auto& m = *impl_->models[idx];
    m.last_used_ms.store(impl_->now_ms(), std::memory_order_release);
    m.backend->run_completion(req, on_chunk, client_disconnected);
    m.last_used_ms.store(impl_->now_ms(), std::memory_order_release);
}

void ModelManagerBackend::shutdown() {
    if (impl_->shutting_down.exchange(true, std::memory_order_acq_rel)) return;
    if (impl_->power_monitor) {
        impl_->power_monitor->stop();
    }
    impl_->stop_memory_pressure_observer();
    for (auto& m : impl_->models) {
        if (m->bailing) m->bailing->shutdown();
        if (m->qwen) m->qwen->shutdown();
    }
}

} // namespace hm
