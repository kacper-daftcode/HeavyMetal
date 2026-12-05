#pragma once

#include "hm/kernels.hpp"
#include "hm/loader.hpp"
#include "hm/metal_context.hpp"
#include "hm/prefix_cache.hpp"
#include "hm/qsa_ple.hpp"
#include "hm/sampler.hpp"
#include "hm/tokenizer.hpp"
#include "hm/trellis_kv.hpp"
#include "hm/vision.hpp"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace hm {

struct EngineOptions {
    std::filesystem::path model_dir;
    std::filesystem::path metallib_path; // empty = default build metallib
    uint32_t max_seq_len = 32768;        // max logical tokens per sequence (up to 1M with Trellis-KV)
    uint32_t prefill_chunk = 512;        // chunked prefill size
    bool use_trellis_kv = true;          // M3 default: 4-bit L=12 trellis-kv (set false for BF16 A/B)
    uint32_t kv_pool_pages = 0;          // 0 = auto max((max_seq_len + 63)/64, 256)
    bool fast_i8_prefill = false;        // true = ~85 TOPS INT8 dynamic prefill; false = lossless BF16
    bool load_ple = true;
    bool load_vision = false;            // false = lazy-load VisionEncoder on first multimodal call
    std::filesystem::path vision_cache_dir;

    // Optional 2-tier Prefix Cache (L1 Unified RAM Radix + L2 persistent NVMe)
    bool enable_prefix_cache = false;
    PrefixCacheConfig prefix_cache_cfg;
};

struct GenerateStats {
    uint32_t prompt_tokens = 0;
    uint32_t cached_prefix_tokens = 0;
    uint32_t generated_tokens = 0;
    double vision_ms = 0.0;
    double prefix_restore_ms = 0.0;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    double prefill_tok_per_sec() const noexcept {
        const uint32_t computed = (prompt_tokens > cached_prefix_tokens)
                                      ? (prompt_tokens - cached_prefix_tokens)
                                      : 0u;
        return prefill_ms > 0.0 ? (1000.0 * computed / prefill_ms) : 0.0;
    }
    double decode_tok_per_sec() const noexcept {
        return decode_ms > 0.0 ? (1000.0 * generated_tokens / decode_ms) : 0.0;
    }
};

// Prepared multimodal prompt (expanded <|image_pad|> tokens + 3D MRoPE + cached Vision embeddings).
struct PreparedMultimodalPrompt {
    std::vector<int32_t> token_ids;
    MropePositions mrope;
    std::vector<bf16_t> vision_embeds; // [total_vision_tokens, 2048] BF16
    std::vector<VisionSpan> vision_spans;
    double vision_encode_ms = 0.0;
    uint32_t vision_cache_hits = 0;
};

// Complete binary recurrent state snapshot for GDN anchors (M5) and continuous batching slots (M4):
// Header + ple_prev_tokens[2] + ple_conv_state + 30x GDN (conv_state + FP32 S) + 10x QSA idx tails.
struct RecurrentStateSnapshot {
    uint32_t seq_len = 0;
    int32_t rope_delta = 0;
    std::vector<uint8_t> blob;
};

// Complete 40-layer Qwen4-35B-A3B inference engine on Apple M5 Max Metal 4.1.
// Integrates:
//   - M0/M1: Zero-copy HMQ v1 (6b routed / 8b dense / BF16 micro+HC+GDN) + pure CPU mmap PLE
//   - M2: Full 40L trunk + sampler + logit extraction for exact v2 KL quality gate
//   - M3: 4-bit L=12 Trellis-KV paged pool (11 QSA layers = 10 trunk + 1 MTP) up to 1M context
//   - M4 hooks: 4-stream pre-mixer hidden extraction + state capture/restore + page-table control
//   - M5: Unified TrellisKvStorageAdapter + GDN anchor serialization + PrefixCache integration
//   - M6: 27L BF16 Qwen4MoeVision + SHA-256 Image Cache + 3D MRoPE + rope_delta continuation
class Qwen4Engine {
public:
    Qwen4Engine();
    ~Qwen4Engine();

    Qwen4Engine(const Qwen4Engine&) = delete;
    Qwen4Engine& operator=(const Qwen4Engine&) = delete;

    void init(const EngineOptions& opts);

    // One-time 1-token warmup so macOS IOAccelerator wires weights.hmq GPU page tables at startup.
    void warmup();

    // Reset all recurrent (GDN, PLE conv, PLE token history, QSA indexer tail) & KV positions to 0.
    // Also resets active page table to identity [0, 1, 2, ...] when using Trellis-KV.
    void reset_state();

    // Sequence position & multimodal 3D MRoPE delta
    uint32_t seq_len() const noexcept;
    int32_t rope_delta() const noexcept;
    void set_rope_delta(int32_t delta) noexcept;
    void rollback_seq_len(uint32_t new_seq_len);

    // Paged Trellis-KV page table management (logical_page -> physical pool page_id)
    void set_page_table(const std::vector<int32_t>& pages);
    void set_logical_page(uint32_t logical_page, int32_t phys_page_id);
    const std::vector<int32_t>& page_table() const noexcept;

    // Sync QSA compressed indexer blocks (idx_k_comp) between active sequence and paged pool
    // so PrefixCache L1/L2 NVMe restores are 100% exact even past 2048 tokens!
    void sync_idx_k_from_pages(std::span<const uint32_t> phys_page_ids);
    void save_idx_k_to_pages(uint32_t start_logical_page, std::span<const uint32_t> phys_page_ids);

    // Capture / restore complete recurrent state (PLE + 30L GDN + 10L QSA tails)
    RecurrentStateSnapshot capture_recurrent_state() const;
    void restore_recurrent_state(const RecurrentStateSnapshot& snap);
    void restore_recurrent_state(std::span<const uint8_t> blob);

    // Encode raw images (PNG/JPEG/WebP/HEIC), expand <|image_pad|> tokens, compute 3D MRoPE + VisionSpans
    PreparedMultimodalPrompt prepare_multimodal(
        const std::vector<int32_t>& prompt_ids,
        const std::vector<std::vector<uint8_t>>& image_bytes_list
    );

    // Run forward pass on `token_ids` (length M >= 1), advancing sequence state from `seq_len()`.
    //   out_logits_last    : optional [vocab_size] FP32 logits for the LAST token.
    //   out_logits_all     : optional [M * vocab_size] FP32 logits for ALL M tokens.
    //   out_hidden_last    : optional [2048] BF16 post-final-mixer hidden state for last token.
    //   rope_pos_3d        : optional [3, M] axis-major (T, H, W) int32 MRoPE coordinates.
    //   vision_embeds      : optional flattened [num_img_tokens, 2048] BF16 matching <|image_pad|> in token_ids.
    //   out_hidden_4stream : optional [M * 8192] BF16 post-layer-39 4-stream hidden states (BEFORE mixer, for MTP3!).
    void forward(
        const int32_t* token_ids,
        uint32_t M,
        float* out_logits_last = nullptr,
        float* out_logits_all = nullptr,
        bf16_t* out_hidden_last = nullptr,
        const int32_t* rope_pos_3d = nullptr,
        const bf16_t* vision_embeds = nullptr,
        bf16_t* out_hidden_4stream = nullptr
    );

    // High-level text generation with optional streaming callback and automatic PrefixCache reuse
    GenerateStats generate(
        const std::vector<int32_t>& prompt_ids,
        const SamplingParams& params,
        std::vector<int32_t>& out_generated_ids,
        const std::function<void(int32_t, std::string_view)>& on_token = nullptr
    );

    // High-level multimodal generation (text + 0..N raw images)
    GenerateStats generate_multimodal(
        const std::vector<int32_t>& prompt_ids,
        const std::vector<std::vector<uint8_t>>& image_bytes_list,
        const SamplingParams& params,
        std::vector<int32_t>& out_generated_ids,
        const std::function<void(int32_t, std::string_view)>& on_token = nullptr
    );

    const EngineOptions& options() const noexcept;
    const Qwen4Tokenizer& tokenizer() const noexcept;
    const HmqManifest& manifest() const noexcept;
    const MetalContext& metal_context() const noexcept;
    const HmqModelLoader& loader() const noexcept;
    KernelDispatcher& kernel_dispatcher() noexcept;
    QsaPleDispatcher& qsa_ple_dispatcher() noexcept;
    TrellisKvPool* trellis_pool() noexcept;
    const TrellisKvPool* trellis_pool() const noexcept;
    KvPageStorageAdapter* kv_storage_adapter() noexcept;
    PrefixCache* prefix_cache() noexcept;
    VisionEncoder& vision_encoder();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace hm
