#pragma once

#include "hm/http_server.hpp"
#include "hm/mtp3.hpp"
#include "hm/prefix_cache.hpp"
#include "hm/scheduler.hpp"
#include "hm/trellis_kv.hpp"
#include "hm/vision.hpp"

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace hm {

struct ServerEngineConfig {
    std::filesystem::path model_dir = "/Users/kacper/dev/models/Qwen4-35B-A3B-HeavyMetal-6b8b";
    std::filesystem::path metallib_path; // empty = default build metallib
    std::string model_id = "qwen4-35b-a3b";

    // Continuous Batching & MTP3
    uint32_t max_slots = 8;           // C in [1, 8]
    uint32_t max_seq_len = 32768;     // Max tokens per sequence (up to 1M with Trellis-KV)
    uint32_t kv_pool_pages = 2048;    // Physical 64-tok Trellis-KV pages in unified RAM (2048 = 128K tok = ~726 MiB)
    uint32_t prefill_chunk = 512;     // Engine GPU chunk cap (scheduler handles 4096/512 chunking)
    bool mtp3_enabled = true;            // Enable Qwen4 native MTP3 (K=3) speculative decoding
    bool fast_i8_prefill = false;        // false = lossless BF16 NAX; true = ~85 TOPS INT8 NAX
    bool load_ple = true;                // Pure CPU mmap PLE (0 GPU IOMMU wire-in)
    bool warmup = true;                  // 1-token startup warmup to pre-wire weights.hmq
    bool quantize_hc_affine8 = false;    // Optional 8-bit HC weights for M<=8 decode (off by default: preserves 0 KL!)
    bool mtp3_affine4_draft_head = true; // On-the-fly 4-bit draft-only lm_head for MTP3 M<=2 (0 target KL loss!)

    // 2-Tier Persistent Prefix Cache (L1 Unified RAM Radix + L2 NVMe F_NOCACHE)
    bool enable_prefix_cache = true;
    std::filesystem::path cache_dir;  // Empty -> ~/.cache/heavymetal/kv_l2
    uint64_t max_l2_bytes = 64ULL * 1024 * 1024 * 1024; // 64 GiB L2 NVMe budget
    uint32_t gdn_snapshot_budget = 64;
    uint32_t anchor_interval = 4096;

    // Lifecycle & idle RAM release
    uint32_t idle_timeout_sec = 300;   // Auto-unload GPU + model RAM after N idle seconds (0 = stay loaded)
    bool start_idle = false;           // If true, listen immediately with ~0 GPU RAM and load on first request

    // Vision Tower
    bool load_vision_on_start = false; // false = lazy-load on first image request
    std::filesystem::path vision_cache_dir;
};

// Full multi-slot (C=1..8) GPU implementation of BatchStepBackend for ContinuousBatchScheduler:
//   - Unified 40-layer Qwen4-35B-A3B forward across C=1..8 slots in ONE Metal 4.1 command buffer
//   - Real 4-bit L=12 Trellis-KV paged pool (11 layers) + paged QSA compressed indexer keys
//   - Zero-copy 4-ring bit-exact GDN + PLE + QSA speculative rollback (0 GPU copies) for MTP3 (K=3)
//   - Native 27-layer BF16 Qwen4MoeVision + 3D MRoPE + rope_delta continuation
//   - 2-Tier PrefixCache (L1 RAM Radix + L2 persistent NVMe) with exact GDN state anchors
class HeavyMetalBatchEngine final : public BatchStepBackend {
public:
    HeavyMetalBatchEngine();
    ~HeavyMetalBatchEngine() override;

    HeavyMetalBatchEngine(const HeavyMetalBatchEngine&) = delete;
    HeavyMetalBatchEngine& operator=(const HeavyMetalBatchEngine&) = delete;

    void init(const ServerEngineConfig& cfg);
    void warmup();

    // Attach multimodal Vision embeddings + 3D MRoPE for a slot BEFORE prefill starts
    struct SlotMultimodalInput {
        std::vector<int32_t> expanded_token_ids;
        MropePositions mrope;
        std::vector<bf16_t> vision_embeds; // [num_img_toks, 2048]
        std::vector<VisionSpan> vision_spans;
        double vision_ms = 0.0;
    };
    SlotMultimodalInput prepare_multimodal(
        const std::vector<int32_t>& prompt_ids,
        const std::vector<ExtractedImage>& images
    );
    void attach_slot_multimodal(uint64_t request_id, SlotMultimodalInput mm);
    void erase_pending_multimodal(uint64_t request_id);
    void bind_request_to_slot(uint32_t slot_id, uint64_t request_id);

    // BatchStepBackend interface
    size_t vocab_size() const noexcept override;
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
    std::vector<MtpDraftResult> draft_mtp3_batch(std::span<const DraftMtp3Request> reqs) override;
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

    // Accessors
    const ServerEngineConfig& config() const noexcept;
    const Qwen4Tokenizer& tokenizer() const noexcept;
    const HmqManifest& manifest() const noexcept;
    const MetalContext& metal_context() const noexcept;
    const HmqModelLoader& loader() const noexcept;
    PrefixCache* prefix_cache() noexcept;
    const PrefixCache* prefix_cache() const noexcept;
    TrellisKvPool* trellis_pool() noexcept;
    Mtp3Drafter* mtp_drafter() noexcept;
    VisionEncoder& vision_encoder();

    // Flush L2 NVMe prefix cache safely on shutdown
    void flush_cache();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// High-level OpenAI InferenceBackend bridging HttpServer <-> ContinuousBatchScheduler <-> HeavyMetalBatchEngine.
// Runs a dedicated GPU scheduler thread serving C=1..8 concurrent HTTP/SSE requests with priority preemption,
// chunked prefill, MTP3 speculative decoding, 2-tier L1/L2 prefix caching, and multimodal Vision!
class HeavyMetalHttpBackend final : public InferenceBackend {
public:
    explicit HeavyMetalHttpBackend(const ServerEngineConfig& cfg);
    ~HeavyMetalHttpBackend() override;

    HeavyMetalHttpBackend(const HeavyMetalHttpBackend&) = delete;
    HeavyMetalHttpBackend& operator=(const HeavyMetalHttpBackend&) = delete;

    std::string model_id() override;
    MetricsSnapshot get_metrics() override;
    void run_chat_completion(
        const ChatCompletionRequest& req,
        const StreamCallback& on_chunk,
        std::atomic<bool>& client_disconnected
    ) override;

    void shutdown();

    HeavyMetalBatchEngine& engine() noexcept;
    ContinuousBatchScheduler& scheduler() noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Auto-unloading wrapper around HeavyMetalHttpBackend:
//   - Keeps HTTP server listening on port 8080 while releasing 100% of GPU/KV/model RAM
//     after `cfg.idle_timeout_sec` seconds of inactivity (flushing L2 NVMe PrefixCache first).
//   - Transparently reloads on the next POST /v1/chat/completions in ~1-2s and restores
//     active conversations from persistent L2 NVMe PrefixCache.
//   - /health, /v1/models, and /metrics respond instantaneously without waking the GPU.
class LazyHeavyMetalHttpBackend final : public InferenceBackend {
public:
    explicit LazyHeavyMetalHttpBackend(const ServerEngineConfig& cfg);
    ~LazyHeavyMetalHttpBackend() override;

    LazyHeavyMetalHttpBackend(const LazyHeavyMetalHttpBackend&) = delete;
    LazyHeavyMetalHttpBackend& operator=(const LazyHeavyMetalHttpBackend&) = delete;

    std::string model_id() override;
    MetricsSnapshot get_metrics() override;
    void run_chat_completion(
        const ChatCompletionRequest& req,
        const StreamCallback& on_chunk,
        std::atomic<bool>& client_disconnected
    ) override;

    bool unload_if_idle() override;
    bool is_loaded() const noexcept override;
    void shutdown();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace hm
