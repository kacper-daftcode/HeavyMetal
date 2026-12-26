#pragma once

#include "hm/config.hpp"
#include "hm/http_server.hpp"
#include "hm/loader.hpp"
#include "hm/metal_context.hpp"
#include "hm/nemochonk_engine.hpp"
#include "hm/pixtral_preprocess.hpp"
#include "hm/prefix_cache.hpp"
#include "hm/scheduler.hpp"
#include "hm/server_backend.hpp"
#include "hm/tekken_tokenizer.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace hm {

// Full server-side configuration for Engine 8 (Mistral 5 Nano / NemoChonk-Nano-95B-A7B).
// Composes ServerEngineConfig with NemoChonk-specific KV quantization, MTP depth,
// and Pixtral Vision parameters without modifying ServerEngineConfig's ABI.
struct NemoChonkServerConfig {
    ServerEngineConfig base;

    NemoChonkKvQuant kv_quant = NemoChonkKvQuant::Q8_0_G64; // BF16 | Q8_0_G64 (default) | TrellisKv4b
    bool auto_mtp_kv_quant = true;
    NemoChonkKvQuant mtp_kv_quant = NemoChonkKvQuant::Q8_0_G64;

    uint32_t mtp_k = 2;              // Speculative MTP draft depth in [0..3] (default 2)
    bool use_wy_prefill = true;      // Metal 4.1 WY-NAX GDP prefill (M >= 16)
    bool enable_sparse_w2 = true;    // Sparse AFFINE6_G64_T_INLINE w2 for DenseFFN/Shared (M <= 4)
    uint32_t dsa_topk_override = 0;  // 0 -> params.json dsa.topk (2048)
    bool preload_vision = false;     // false -> lazy-load vision.hmq on first image (saves 3.11 GiB!)

    NemoChonkServerConfig() = default;
    explicit NemoChonkServerConfig(const ServerEngineConfig& b) : base(b) {}
};

// Build a validated NemoChonkServerConfig from resolved ServerEngineConfig + ModelEntryConfig.
NemoChonkServerConfig make_nemochonk_server_config(
    const ServerEngineConfig& sc,
    const ModelEntryConfig& entry
);

// Multi-slot (C=1..16) Apple Silicon Metal 4.1 continuous-batching backend for NemoChonk-Nano-95B-A7B.
// Features:
//   - Wraps NemoChonkEngine under a single execution owner (dedicated scheduler worker thread)
//   - Continuous multi-slot batched decode (C=1..max_slots) in a single Metal command buffer
//   - Native autoregressive sequential MTP (K=0..3) using isolated private MTP KV pages
//   - Lazy-loaded 30-layer Pixtral Vision encoder with PrefixCache image embedding caching
//   - Transactional L1/L2 GPU-paged 64-token Radix PrefixCache + 32-layer GDP recurrent state anchors
//     isolated across (model_id, kv_quant, image_hashes) via compute_nemochonk_root_hash()
class NemoChonkBatchEngine final : public BatchStepBackend {
public:
    struct SlotMultimodalInput {
        std::vector<int32_t> token_ids;
        std::vector<VisionSpan> vision_spans;
        std::vector<bf16_t> vision_embeds; // flattened [total_img_tokens * 3072] BF16
        size_t total_img_tokens = 0;
        double vision_ms = 0.0;
        uint32_t cache_hits = 0;
        uint32_t cache_misses = 0;
    };

    NemoChonkBatchEngine();
    ~NemoChonkBatchEngine() override;

    NemoChonkBatchEngine(const NemoChonkBatchEngine&) = delete;
    NemoChonkBatchEngine& operator=(const NemoChonkBatchEngine&) = delete;

    void init(const NemoChonkServerConfig& cfg);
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

    // Multimodal Pixtral Vision preparation & per-request attachment
    SlotMultimodalInput prepare_multimodal(
        const std::vector<int32_t>& token_ids,
        const std::vector<ExtractedImage>& extracted_images,
        const std::vector<PixtralPreprocessedImage>& preprocessed_images
    );
    void attach_slot_multimodal(uint64_t request_id, SlotMultimodalInput input);
    void erase_pending_multimodal(uint64_t request_id);

    // Runtime & PrefixCache management
    const ServerEngineConfig& config() const noexcept;
    const NemoChonkServerConfig& nemochonk_config() const noexcept;
    const TekkenTokenizer& tokenizer() const noexcept;
    const HmqManifest& manifest() const noexcept;
    const MetalContext& metal_context() const noexcept;
    const HmqModelLoader& loader() const noexcept;
    NemoChonkEngine& raw_engine() noexcept;
    const NemoChonkEngine& raw_engine() const noexcept;
    const std::vector<std::string>& constraint_vocab_pieces() const noexcept;
    bool vision_loaded() const noexcept;
    bool has_vision_file() const noexcept;

    std::shared_ptr<PrefixCache> snapshot_prefix_cache() const;
    PrefixCache* prefix_cache();
    const PrefixCache* prefix_cache() const;
    void flush_cache();

    // Cleanly tear down and reinitialize the L1/L2 PrefixCache (caller must ensure all slots are idle!).
    void set_prefix_cache_config(const PrefixCacheConfig& pc_cfg);

    // Diagnostic accessors
    size_t mtp_pages_in_use() const;
    size_t mtp_pages_total() const;
    uint32_t slot_seq_len(uint32_t slot_id) const;
    uint64_t mtp_drafted_total() const noexcept;
    uint64_t mtp_accepted_total() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// High-level OpenAI / Anthropic / Jev InferenceBackend bridging
// HttpServer <-> ContinuousBatchScheduler <-> NemoChonkBatchEngine.
class NemoChonkHttpBackend final : public InferenceBackend {
public:
    explicit NemoChonkHttpBackend(const NemoChonkServerConfig& cfg);
    explicit NemoChonkHttpBackend(const ServerEngineConfig& cfg)
        : NemoChonkHttpBackend(NemoChonkServerConfig(cfg)) {}
    ~NemoChonkHttpBackend() override;

    NemoChonkHttpBackend(const NemoChonkHttpBackend&) = delete;
    NemoChonkHttpBackend& operator=(const NemoChonkHttpBackend&) = delete;

    std::string model_id() override;
    std::vector<std::string> model_ids() override;
    bool uses_bailing_tool_format() const noexcept override { return false; }
    bool uses_mistral5_format() const noexcept override { return true; }
    bool supports_medium_effort() const noexcept override { return false; }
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

    // Safely park scheduler worker, detach PrefixCache, flush/reinitialize L1/L2 PrefixCache,
    // and re-attach cleanly without race or lock-order inversion.
    void set_prefix_cache_config(const PrefixCacheConfig& pc_cfg);

    void shutdown();

    NemoChonkBatchEngine& engine() noexcept;
    ContinuousBatchScheduler& scheduler() noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

using NemoChonkServerBackend = NemoChonkHttpBackend;

// Auto-unloading lazy wrapper around NemoChonkHttpBackend (0.00 GiB idle GPU RAM when
// start_idle=true, releases 100% of GPU RAM after idle_timeout_sec, transparently wakes on request).
class LazyNemoChonkHttpBackend final : public InferenceBackend {
public:
    explicit LazyNemoChonkHttpBackend(const NemoChonkServerConfig& cfg);
    explicit LazyNemoChonkHttpBackend(const ServerEngineConfig& cfg)
        : LazyNemoChonkHttpBackend(NemoChonkServerConfig(cfg)) {}
    ~LazyNemoChonkHttpBackend() override;

    LazyNemoChonkHttpBackend(const LazyNemoChonkHttpBackend&) = delete;
    LazyNemoChonkHttpBackend& operator=(const LazyNemoChonkHttpBackend&) = delete;

    std::string model_id() override;
    std::vector<std::string> model_ids() override;
    bool uses_bailing_tool_format() const noexcept override { return false; }
    bool uses_mistral5_format() const noexcept override { return true; }
    bool supports_medium_effort() const noexcept override { return false; }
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
