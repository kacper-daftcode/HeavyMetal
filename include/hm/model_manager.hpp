#pragma once

#include "hm/config.hpp"
#include "hm/http_server.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace hm {

// Multi-model OpenAI InferenceBackend hosting 1..N heterogeneous HMQ models
// (Qwen4-35B-A3B + Lite and/or Edge0-8B-A1B BailingMoeV3) on a single HTTP port:
//   - Routes requests by `req.model` (with strict validation & per-model tool format)
//   - Enforces shared unified memory budget via LRU eviction of idle models
//   - Subscribes to macOS DISPATCH_SOURCE_TYPE_MEMORYPRESSURE to auto-unload idle models
//   - Exposes aggregate + per-model status and GPU memory telemetry on /health & /metrics
class ModelManagerBackend final : public InferenceBackend {
public:
    explicit ModelManagerBackend(const AppConfig& app_cfg);
    ~ModelManagerBackend() override;

    ModelManagerBackend(const ModelManagerBackend&) = delete;
    ModelManagerBackend& operator=(const ModelManagerBackend&) = delete;

    std::string model_id() override;
    std::vector<std::string> model_ids() override;
    bool has_model(const std::string& id) override;
    bool uses_bailing_tool_format() const noexcept override;
    bool uses_bailing_tool_format_for_model(const std::string& model) const noexcept override;
    bool uses_mistral5_format() const noexcept override;
    bool uses_mistral5_format_for_model(const std::string& model) override;
    std::string resolve_model_for_request(
        const ChatCompletionRequest& req,
        std::string* out_reason = nullptr
    ) override;
    std::optional<PowerSnapshot> power_snapshot() const override;
    std::optional<EffectivePowerPolicy> power_policy() const override;
    JevScoreOutput score_decision_candidates(
        const std::string& model,
        const std::string& prefix,
        const std::string& suffix,
        const std::vector<std::string>& images,
        const std::vector<std::string>& candidate_labels,
        bool allow_local_file_images,
        std::atomic<bool>& client_disconnected
    ) override;
    JevScoreOutput score_decision_candidates_ex(
        const std::string& model,
        const std::string& prefix,
        const std::string& suffix,
        const std::vector<std::string>& images,
        const std::vector<std::string>& candidate_labels,
        bool allow_local_file_images,
        std::atomic<bool>& client_disconnected,
        const JevScoreOptions& opts
    ) override;
    MetricsSnapshot get_metrics() override;

    WakeResult wake() override;
    WakeResult wake_model(const std::string& model) override;
    IdleStatus idle_status() const noexcept override;
    bool unload_if_idle() override;
    bool unload_model_if_idle(const std::string& model) override;
    bool is_loaded() const noexcept override;
    std::vector<ModelRuntimeStatus> model_statuses() override;

    void run_chat_completion(
        const ChatCompletionRequest& req,
        const StreamCallback& on_chunk,
        std::atomic<bool>& client_disconnected
    ) override;

    void run_completion(
        const CompletionRequest& req,
        const StreamCallback& on_chunk,
        std::atomic<bool>& client_disconnected
    ) override;

    void shutdown();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace hm
