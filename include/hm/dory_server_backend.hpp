#pragma once

#include "hm/bailing_tokenizer.hpp"
#include "hm/config.hpp"
#include "hm/dory_engine.hpp"
#include "hm/http_server.hpp"
#include "hm/loader.hpp"
#include "hm/metal_context.hpp"
#include "hm/prefix_cache.hpp"
#include "hm/scheduler.hpp"
#include "hm/server_backend.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace hm {

// Full server-side configuration for Engine 7 (NVIDIA Dory 2.0 4B).
// Composes ServerEngineConfig with Dory2-specific elastic recurrence & KV parameters
// without modifying ServerEngineConfig's ABI.
struct Dory2ServerConfig {
    ServerEngineConfig base;

    uint32_t num_loops = 2;                     // Default recurrent loops in [1, max_loops]
    uint32_t max_loops = 4;                     // Allocated recurrent loop capacity in [1, 4]
    Dory2KvMode kv_mode = Dory2KvMode::PerLoop; // PerLoop (default) | LastLoop
    DoryKvQuant kv_quant = DoryKvQuant::BF16;   // BF16 (default) | Q8_0_G64
    bool loop_draft = false;                    // Experimental self-speculative loop drafting toggle
    uint32_t draft_loops = 1;                   // Draft loop count in [1, 3]
    uint32_t loop_draft_k = 3;                  // Draft depth in [1, 3]
    bool effort_scales_loops = false;           // Opt-in policy: map reasoning_effort -> num_loops
    bool use_wy_prefill = true;                 // WY-NAX GDP prefill for M >= 16
    bool sparse_mlp_down = true;                // Lossless transposed BF16 sparse MLP down_proj (M <= 4)
    bool int8_prefill = false;                  // Per-group-64 INT8 NAX prefill (false = lossless BF16 NAX)

    // Production multi-slot server loop_draft tuning knobs (appended for ABI safety)
    uint32_t loop_draft_max_same_k_slots = 1u;      // Max simultaneous same-K decoders speculating (>= 1)
    uint32_t loop_draft_min_target_loops = 0u;      // 0 = auto ((max_loops >= 3) ? 3u : 2u); explicit 2..max_loops
    uint32_t loop_draft_hydrate_max_tokens = 2048u; // PrefixCache hit draft hydration cap

    Dory2ServerConfig() = default;
    explicit Dory2ServerConfig(const ServerEngineConfig& b) : base(b) {}
};

// Build a validated Dory2ServerConfig from resolved ServerEngineConfig + ModelEntryConfig.
Dory2ServerConfig make_dory2_server_config(
    const ServerEngineConfig& sc,
    const ModelEntryConfig& entry
);

// Multi-slot (C=1..16) Apple Silicon Metal 4.1 continuous-batching backend for Dory 2.0 4B.
// Features:
//   - Wraps Dory2Engine under a single execution owner (mutex + dedicated scheduler thread)
//   - Loop-homogeneous multi-slot M=1 decode batching across K in [1..max_loops]
//   - GPU-resident single-slot greedy decode burst (decode_burst_greedy)
//   - L1 GPU-paged 64-token Radix PrefixCache + exact GDP recurrent state anchors
//     isolated across (num_loops, kv_mode, kv_quant) via compute_dory2_root_hash()
class Dory2BatchEngine final : public BatchStepBackend {
public:
    Dory2BatchEngine();
    ~Dory2BatchEngine() override;

    Dory2BatchEngine(const Dory2BatchEngine&) = delete;
    Dory2BatchEngine& operator=(const Dory2BatchEngine&) = delete;

    void init(const Dory2ServerConfig& cfg);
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
    std::vector<MtpDraftResult> draft_mtp3_batch(std::span<const DraftMtp3Request> reqs) override;
    bool restore_gdn_anchor(
        uint32_t slot_id,
        uint32_t seq_len,
        std::span<const uint32_t> kv_page_ids,
        const std::vector<uint8_t>& anchor_blob
    ) override;
    bool restore_gdn_anchor(
        uint32_t slot_id,
        uint32_t seq_len,
        std::span<const uint32_t> kv_page_ids,
        const std::vector<uint8_t>& anchor_blob,
        uint8_t exec_variant
    ) override;
    std::vector<uint8_t> capture_gdn_anchor(
        uint32_t slot_id,
        uint32_t seq_len
    ) override;

    const ServerEngineConfig& config() const noexcept;
    const Dory2ServerConfig& dory_config() const noexcept;
    const Dory2Tokenizer& tokenizer() const noexcept;
    const HmqManifest& manifest() const noexcept;
    const MetalContext& metal_context() const noexcept;
    const HmqModelLoader& loader() const noexcept;
    PrefixCache* prefix_cache() noexcept;
    const PrefixCache* prefix_cache() const noexcept;
    void flush_cache();

    // Production loop_draft diagnostic accessors
    size_t draft_pages_in_use() const;
    size_t draft_pages_total() const;
    uint32_t slot_seq_len(uint32_t slot_id) const;
    uint64_t spec_commits_total() const noexcept;
    uint64_t spec_accepted_total() const noexcept;
    uint64_t spec_drafted_total() const noexcept;
    uint64_t spec_fallbacks_total() const noexcept;
    // Test-only hooks: exercise draft-only exception isolation (post-attach & during allocation/attach).
    void debug_detach_slot_draft_table_for_test(uint32_t slot_id);
    void debug_fail_next_draft_alloc_for_test(uint32_t slot_id);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// High-level OpenAI / Anthropic / Jev InferenceBackend bridging
// HttpServer <-> ContinuousBatchScheduler <-> Dory2BatchEngine.
class Dory2HttpBackend final : public InferenceBackend {
public:
    explicit Dory2HttpBackend(const Dory2ServerConfig& cfg);
    explicit Dory2HttpBackend(const ServerEngineConfig& cfg)
        : Dory2HttpBackend(Dory2ServerConfig(cfg)) {}
    ~Dory2HttpBackend() override;

    Dory2HttpBackend(const Dory2HttpBackend&) = delete;
    Dory2HttpBackend& operator=(const Dory2HttpBackend&) = delete;

    std::string model_id() override;
    std::vector<std::string> model_ids() override;
    bool uses_bailing_tool_format() const noexcept override { return false; }
    bool supports_medium_effort() const noexcept override { return true; }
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

    Dory2BatchEngine& engine() noexcept;
    ContinuousBatchScheduler& scheduler() noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

using Dory2ServerBackend = Dory2HttpBackend;

// Auto-unloading lazy wrapper around Dory2HttpBackend (releases 100% of GPU RAM after
// idle_timeout_sec and transparently reloads on the next incoming request).
class LazyDory2HttpBackend final : public InferenceBackend {
public:
    explicit LazyDory2HttpBackend(const Dory2ServerConfig& cfg);
    explicit LazyDory2HttpBackend(const ServerEngineConfig& cfg)
        : LazyDory2HttpBackend(Dory2ServerConfig(cfg)) {}
    ~LazyDory2HttpBackend() override;

    LazyDory2HttpBackend(const LazyDory2HttpBackend&) = delete;
    LazyDory2HttpBackend& operator=(const LazyDory2HttpBackend&) = delete;

    std::string model_id() override;
    std::vector<std::string> model_ids() override;
    bool uses_bailing_tool_format() const noexcept override { return false; }
    bool supports_medium_effort() const noexcept override { return true; }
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
    bool unload_if_idle(const char* reason, int64_t required_idle_ms = 0);
    bool is_loaded() const noexcept override;
    void shutdown();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace hm
