#pragma once

#include "hm/bailing_tokenizer.hpp"
#include "hm/http_server.hpp"
#include "hm/loader.hpp"
#include "hm/metal_context.hpp"
#include "hm/prefix_cache.hpp"
#include "hm/scheduler.hpp"
#include "hm/server_backend.hpp"

#include <atomic>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace hm {

// Multi-slot (C=1..32) Apple M5 Max Metal 4.1 continuous-batching backend for Edge0-8B-A1B.
// Features:
//   - Unified 24-layer BailingMoeV3 forward across C=1..32 slots in ONE concurrent command buffer
//   - Paged 576-BF16/tok lossless compressed latent MLA KV pool (442,368 B = 27 x 16 KiB per 64-tok page)
//   - Per-slot 18-layer KDA recurrent states (19.5 MiB/slot) with batched conv1d + delta recurrence
//   - 2-tier L1 Unified RAM + L2 persistent NVMe PrefixCache with exact 19.5 MiB KDA state anchors
class BailingBatchEngine final : public BatchStepBackend {
public:
    BailingBatchEngine();
    ~BailingBatchEngine() override;

    BailingBatchEngine(const BailingBatchEngine&) = delete;
    BailingBatchEngine& operator=(const BailingBatchEngine&) = delete;

    void init(const ServerEngineConfig& cfg);
    void warmup();

    // BatchStepBackend interface
    size_t vocab_size() const noexcept override;
    uint32_t uncached_context_limit() const noexcept override { return config().uncached_context_limit(); }
    void reset_slot(uint32_t slot_id) override;
    void release_slot(uint32_t slot_id) override;
    PrefillChunkOutput prefill_slot(const PrefillChunkRequest& req) override;
    std::vector<DecodeVerifySlotOutput> decode_verify_batch(
        std::span<const DecodeVerifySlotInput> slots
    ) override;
    uint32_t max_single_slot_burst_k() const noexcept override;
    DecodeBurstResult decode_burst_single(const DecodeBurstInput& req) override;
    void commit_slot_verify(
        uint32_t slot_id,
        uint32_t new_seq_len,
        uint32_t num_drafted,
        uint32_t num_accepted
    ) override;
    void commit_slots_verify_batch(std::span<const CommitVerifySlotInput> commits) override;
    MtpDraftResult draft_mtp3(const DraftMtp3Request& req) override;
    bool restore_gdn_anchor(
        uint32_t slot_id,
        uint32_t seq_len,
        std::span<const uint32_t> kv_page_ids,
        const std::vector<uint8_t>& anchor_blob
    ) override;
    std::vector<uint8_t> capture_gdn_anchor(
        uint32_t slot_id,
        uint32_t seq_len
    ) override;

    const ServerEngineConfig& config() const noexcept;
    const BailingTokenizer& tokenizer() const noexcept;
    const HmqManifest& manifest() const noexcept;
    const MetalContext& metal_context() const noexcept;
    const HmqModelLoader& loader() const noexcept;
    PrefixCache* prefix_cache() noexcept;
    const PrefixCache* prefix_cache() const noexcept;
    void flush_cache();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// High-level OpenAI InferenceBackend bridging HttpServer <-> ContinuousBatchScheduler <-> BailingBatchEngine.
class BailingHttpBackend final : public InferenceBackend {
public:
    explicit BailingHttpBackend(const ServerEngineConfig& cfg);
    ~BailingHttpBackend() override;

    BailingHttpBackend(const BailingHttpBackend&) = delete;
    BailingHttpBackend& operator=(const BailingHttpBackend&) = delete;

    std::string model_id() override;
    std::vector<std::string> model_ids() override;
    bool uses_bailing_tool_format() const noexcept override { return true; }
    MetricsSnapshot get_metrics() override;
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

    void shutdown();

    BailingBatchEngine& engine() noexcept;
    ContinuousBatchScheduler& scheduler() noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Auto-unloading lazy wrapper around BailingHttpBackend (releases 100% of GPU RAM after idle_timeout_sec,
// reloads in ~0.1-0.2s on next request and restores conversations from L2 NVMe PrefixCache).
class LazyBailingHttpBackend final : public InferenceBackend {
public:
    explicit LazyBailingHttpBackend(const ServerEngineConfig& cfg);
    ~LazyBailingHttpBackend() override;

    LazyBailingHttpBackend(const LazyBailingHttpBackend&) = delete;
    LazyBailingHttpBackend& operator=(const LazyBailingHttpBackend&) = delete;

    std::string model_id() override;
    std::vector<std::string> model_ids() override;
    bool uses_bailing_tool_format() const noexcept override { return true; }
    MetricsSnapshot get_metrics() override;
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

    WakeResult wake() override;
    IdleStatus idle_status() const noexcept override;
    void set_idle_timeout_sec(uint32_t timeout_sec);
    bool unload_if_idle() override;
    // Unload when nothing is running and the backend has been idle for `required_idle_ms`.
    // Returns true if the engine is unloaded afterwards; `reason` is written to the log.
    bool unload_if_idle(const char* reason, int64_t required_idle_ms = 0);
    bool is_loaded() const noexcept override;
    void shutdown();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace hm
