#pragma once

#include "hm/engine.hpp"
#include "hm/loader.hpp"
#include "hm/metal_context.hpp"
#include "hm/mtp3.hpp"
#include "hm/nemochonk_kernels.hpp"
#include "hm/pixtral_preprocess.hpp"
#include "hm/sampler.hpp"
#include "hm/tekken_tokenizer.hpp"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace hm {

// ============================================================================
// HeavyMetal Engine 8 — Mistral 5 Nano (`NemoChonk-Nano-95B-A7B`) Runtime
// ============================================================================

using NemoChonkKvQuant = NcKvFormat;

inline std::string_view nemochonk_kv_quant_name(NemoChonkKvQuant q) noexcept {
    switch (q) {
        case NemoChonkKvQuant::BF16:        return "bf16";
        case NemoChonkKvQuant::Q8_0_G64:    return "q8_0_g64";
        case NemoChonkKvQuant::TrellisKv4b: return "trellis4b";
    }
    return "q8_0_g64";
}

inline bool parse_nemochonk_kv_quant(std::string_view s, NemoChonkKvQuant& out) noexcept {
    if (s == "bf16" || s == "BF16") {
        out = NemoChonkKvQuant::BF16;
        return true;
    }
    if (s == "q8_0" || s == "q8_0_g64" || s == "Q8_0" || s == "Q8_0_G64" || s == "q8") {
        out = NemoChonkKvQuant::Q8_0_G64;
        return true;
    }
    if (s == "trellis4b" || s == "trellis_kv_4b" || s == "trellis" || s == "tkv4b") {
        out = NemoChonkKvQuant::TrellisKv4b;
        return true;
    }
    return false;
}

// Runtime configuration for NemoChonkEngine (Engine 8).
struct NemoChonkEngineConfig {
    std::filesystem::path model_dir;
    std::filesystem::path metallib_path; // empty -> default build / embedded metallib

    NemoChonkKvQuant kv_quant = NemoChonkKvQuant::Q8_0_G64;
    bool auto_mtp_kv_quant = true;       // true: BF16 when kv_quant==BF16, Trellis4b when >131K Trellis, else Q8_0
    NemoChonkKvQuant mtp_kv_quant = NemoChonkKvQuant::Q8_0_G64;

    uint32_t max_seq = 32768;            // up to 1,048,576 (1M ctx with TrellisKv4b!)
    uint32_t max_slots = 1;              // 1..16 concurrent sequence slots
    uint32_t kv_pool_pages = 0;          // 0 -> auto max_slots * ceil((max_seq + 64) / 64)
    uint32_t prefill_chunk = 512;        // max tokens per single-CB prefill chunk [64..2048]

    bool use_wy_prefill = true;          // true = Metal 4.1 WY-NAX GDP prefill (M >= 16); false = seq FP32 oracle
    bool enable_sparse_w2 = true;        // true = Sparse AFFINE6_G64_T_INLINE w2 for DenseFFN/Shared (M <= 4)
    bool enable_mtp = true;              // allocate MTP KV/Indexer pools when checkpoint contains mtp_layers.0
    uint32_t mtp_draft_k = 3;            // default MTP speculative depth in [0..3]
    uint32_t dsa_topk_override = 0;      // 0 -> use params.json dsa.topk (2048); >0 -> force sparse testing
    bool preload_vision = false;         // false = lazy-load vision.hmq on first image (saves 3.11 GiB!)
    bool load_tokenizer = true;
};

// Normalized CHW image tensor ready for Pixtral 30L Vision encoder.
struct NemoChonkImageInput {
    std::vector<float> pixel_values_chw; // [3 * height * width] CLIP-normalized float32 CHW
    uint32_t height = 0;                 // multiple of 28 (patch_size * spatial_merge_size)
    uint32_t width = 0;                  // multiple of 28

    uint32_t merged_tokens() const noexcept {
        const uint32_t gh = height / kNcVisPatchSize;
        const uint32_t gw = width / kNcVisPatchSize;
        return (gh / kNcVisMergeSize) * (gw / kNcVisMergeSize);
    }

    static NemoChonkImageInput from_preprocessed(const PixtralPreprocessedImage& img) {
        NemoChonkImageInput out;
        out.pixel_values_chw = img.pixel_values_chw;
        out.height = static_cast<uint32_t>(img.grid.resized_height);
        out.width = static_cast<uint32_t>(img.grid.resized_width);
        return out;
    }
};

// Exact 64-byte binary header for serialized per-slot NemoChonk state anchors (PrefixCache L1/L2).
struct NemoChonkAnchorHeader {
    uint32_t magic;             // 'MNCA' = 0x41434E4Du
    uint32_t version;           // 1
    uint8_t kv_quant;           // NcKvFormat (0=BF16, 1=Q8_0_G64, 2=TrellisKv4b)
    uint8_t mtp_kv_quant;       // NcKvFormat
    uint8_t has_mtp;            // 0 or 1
    uint8_t reserved0;          // 0
    uint16_t page_size;         // kNcKvPageTokens (64)
    uint16_t num_gdp_layers;    // 32
    uint32_t seq_len;           // trunk logical sequence length
    uint32_t mtp_seq_len;       // MTP logical sequence length (materialized)
    uint64_t payload_bytes;     // exact GDP SSM + conv state bytes following header
    uint8_t content_blake3[32]; // raw 32-byte model provenance BLAKE3 digest
};
static_assert(sizeof(NemoChonkAnchorHeader) == 64);
inline constexpr uint32_t kNemoChonkAnchorMagic   = 0x41434E4Du;
inline constexpr uint32_t kNemoChonkAnchorVersion = 1u;

// Transactional in-memory snapshot of one slot's full recurrent & logical KV state.
struct NemoChonkSlotSnapshot {
    uint32_t slot_id = 0;
    uint32_t seq_len = 0;
    uint32_t mtp_seq_len = 0;
    uint32_t gdp_ring_idx = 0;
    NemoChonkKvQuant kv_quant = NemoChonkKvQuant::Q8_0_G64;
    NemoChonkKvQuant mtp_kv_quant = NemoChonkKvQuant::Q8_0_G64;
    bool has_mtp = false;
    uint64_t engine_instance_id = 0;
    uint64_t pool_generation = 0;
    uint64_t slot_epoch = 0;
    uint64_t snapshot_write_seq = 0;
    std::vector<uint32_t> page_table;
    std::vector<uint32_t> mtp_page_table;
    std::vector<uint64_t> page_epochs;
    std::vector<uint8_t> anchor_blob;
    // Pending MTP catch-up tokens + target hidden states preserved across snapshot/rollback
    std::vector<int32_t> pending_mtp_tokens;
    std::vector<bf16_t> pending_mtp_hidden;
};

// Optional debug / parity inspection hooks invoked with FP32 host copies after GPU sync.
struct NemoChonkParityHooks {
    bool enabled = false;
    bool capture_embed = false;
    bool capture_final_hidden = false;
    std::vector<uint32_t> block_checkpoints; // e.g. {0, 2, 3, 4, 19, 39}
    std::function<void(const std::string& tag, const float* data_f32, uint32_t rows, uint32_t cols)> on_tensor;
};

// Per-slot token input for continuous batched decode.
struct NemoChonkBatchSlotInput {
    uint32_t slot_id = 0;
    int32_t token_id = 0;
};

// Result of one MTP speculative draft + batched target verify cycle.
struct NemoChonkMtpStepResult {
    std::vector<int32_t> accepted_tokens; // 1 .. (draft_k + 1) newly committed tokens
    uint32_t num_drafted = 0;             // k proposed draft tokens
    uint32_t num_accepted = 0;            // accepted draft tokens in [0..k]
    bool hit_eos = false;                 // true if stop/EOS token encountered
    double draft_ms = 0.0;
    double verify_ms = 0.0;
};

// Extended generation statistics including MTP acceptance & Vision encoding timings.
struct NemoChonkGenerateResult {
    GenerateStats stats;
    uint32_t mtp_draft_k = 0;
    uint32_t mtp_drafted = 0;
    uint32_t mtp_accepted = 0;
    uint32_t mtp_cycles = 0;

    double mtp_acceptance_rate() const noexcept {
        return mtp_drafted > 0u ? (static_cast<double>(mtp_accepted) / static_cast<double>(mtp_drafted)) : 0.0;
    }
    double mtp_mean_accepted_per_cycle() const noexcept {
        return mtp_cycles > 0u ? (static_cast<double>(mtp_accepted) / static_cast<double>(mtp_cycles)) : 0.0;
    }
};

// Per-phase GPU profiling breakdown for M=1 decode roofline verification.
struct NemoChonkProfileBreakdown {
    double total_ms = 0.0;
    double gdp_proj_ms = 0.0;
    double gdp_recurrence_ms = 0.0;
    double dsa_proj_ms = 0.0;
    double dsa_attn_ms = 0.0;
    double dense_ffn_ms = 0.0;
    double moe_router_latent_ms = 0.0;
    double moe_mxfp4_ms = 0.0;
    double moe_mxfp4_w1_ms = 0.0;
    double moe_mxfp4_w2_ms = 0.0;
    double moe_mxfp4_mean_nnz = 0.0;
    double moe_shared_ms = 0.0;
    double moe_shared_w1_ms = 0.0;
    double moe_shared_w2_ms = 0.0;
    double moe_shared_mean_nnz = 0.0;
    double wide_norms_ms = 0.0;
    double lm_head_ms = 0.0;
};

// ============================================================================
// NemoChonkEngine — Native Apple M5 Max Metal 4.1 Engine 8 Runtime
//   - Loads any validated `nemochonk` HMQ checkpoint (`bf16` or calibrated `5b6b`)
//   - 40 fused wide-residual blocks: 32x head-major H=3 GDP + 8x DSA Sparse-MQA
//     (BF16 / Q8_0_G64 / 4-bit L=12 Trellis-KV) + 4x DenseFFN + 28x Shortcut Latent
//     OCP MXFP4 MoE (512 experts, top-10, 84% sparse w2) + 8x mixer-only
//   - Cross-block fused `wide_write_read_rmsnorm` + 0-ULP RHT-128 + dual-read shortcut
//   - Single-command-buffer hot forward passes (zero mid-layer CPU syncs!)
//   - Autoregressive Sequential MTP (`mtp_layers.0`, depth 1..3) with zero-copy
//     5-slot GDP/conv verify ring rollback & fused MTP KV catch-up
//   - Lazy-loaded 30-layer Pixtral Vision encoder (`vision.hmq`, lossless BF16)
//   - Multi-slot continuous batching, transactional PrefixCache anchors & Jev suffix scoring
// ============================================================================
class NemoChonkEngine {
public:
    NemoChonkEngine();
    ~NemoChonkEngine();

    NemoChonkEngine(const NemoChonkEngine&) = delete;
    NemoChonkEngine& operator=(const NemoChonkEngine&) = delete;

    // Load HMQ checkpoint, bind weights, allocate paged KV/Indexer & GDP ring pools.
    void load(const NemoChonkEngineConfig& cfg);
    void init(const NemoChonkEngineConfig& cfg) { load(cfg); }

    // One-time 1-token warmup to wire GPU page tables & warm Metal 4.1 PSOs; resets slot 0 cleanly.
    // Returns wake latency in milliseconds.
    double warmup();

    // Lazy Pixtral 30L Vision weight management (`vision.hmq`, 3.11 GiB lossless BF16).
    void ensure_vision_loaded();
    void unload_vision();
    bool vision_loaded() const noexcept;
    bool has_vision_file() const noexcept;

    // Runtime configuration & memory accounting accessors
    const NemoChonkEngineConfig& config() const noexcept;
    bool has_mtp() const noexcept;
    NemoChonkKvQuant effective_mtp_kv_quant() const noexcept;
    uint32_t kv_pages_per_slot() const noexcept;
    uint32_t kv_pool_pages() const noexcept;
    uint32_t mtp_pool_pages() const noexcept;
    size_t kv_page_byte_size() const noexcept;
    uint64_t pool_generation() const noexcept;
    uint64_t engine_instance_id() const noexcept;

    uint64_t gpu_weight_bytes() const noexcept;
    uint64_t gpu_vision_bytes() const noexcept;
    uint64_t gpu_state_bytes() const noexcept;
    uint64_t gpu_scratch_bytes() const noexcept;
    uint64_t gpu_total_bytes() const noexcept;

    void set_use_wy_prefill(bool enable) noexcept;
    void set_sparse_w2(bool enable) noexcept;
    void set_dsa_topk_override(uint32_t topk) noexcept;

    // Per-slot state & paged KV table management (for Server & PrefixCache integration)
    void reset_slot(uint32_t slot_id = 0);
    void reset_all_slots();
    uint32_t slot_seq_len(uint32_t slot_id = 0) const;
    uint32_t slot_mtp_seq_len(uint32_t slot_id = 0) const;

    void set_slot_page_table(uint32_t slot_id, const std::vector<uint32_t>& pages);
    void clear_slot_page_table(uint32_t slot_id);
    void replace_slot_page(uint32_t slot_id, size_t logical_page_idx, uint32_t new_page_id);
    const std::vector<uint32_t>& slot_page_table(uint32_t slot_id = 0) const;

    // Private per-slot MTP KV/Indexer page table (strictly isolated from trunk PrefixCache pages!)
    void set_slot_mtp_page_table(uint32_t slot_id, const std::vector<uint32_t>& pages);
    void clear_slot_mtp_page_table(uint32_t slot_id);
    const std::vector<uint32_t>& slot_mtp_page_table(uint32_t slot_id = 0) const;
    bool slot_mtp_synced(uint32_t slot_id = 0) const;
    void queue_pending_mtp_catchup(
        uint32_t slot_id,
        std::span<const int32_t> accepted_tokens,
        const bf16_t* accepted_target_hidden_bf16
    );
    void clear_pending_mtp_catchup(uint32_t slot_id);

    // Exact physical KV + Indexer (+ optional MTP) page serialization for L2 PrefixCache
    bool read_kv_page_bytes(uint32_t page_id, void* dst, size_t dst_bytes) const;
    bool write_kv_page_bytes(uint32_t page_id, const void* src, size_t src_bytes);

    // Transactional PrefixCache anchor save/restore & in-memory snapshot/rollback
    std::vector<uint8_t> capture_anchor(uint32_t slot_id = 0);
    void restore_anchor(uint32_t slot_id, std::span<const uint8_t> blob);
    void restore_anchor_with_page_table(
        uint32_t slot_id,
        std::span<const uint8_t> blob,
        const std::vector<uint32_t>& pages
    );
    NemoChonkSlotSnapshot snapshot_slot_state(uint32_t slot_id = 0);
    void rollback_slot_state(uint32_t slot_id, const NemoChonkSlotSnapshot& snap);

    // Standalone Pixtral 30L Vision encoder (lazy-loads vision.hmq on first call).
    // Returns one [N_merged * 3072] BF16 vector per input image.
    std::vector<std::vector<bf16_t>> encode_images(
        std::span<const NemoChonkImageInput> images,
        double* out_vision_ms = nullptr
    );

    // Chunked NAX Prefill on `slot_id`:
    //   - Handles text + optional Pixtral multimodal images (splicing vision embeddings into
    //     image_token_id=10 positions while leaving 12/13 as tok_embeddings!).
    //   - Populates DSA KV + Indexer K + GDP/conv states + (when enable_mtp) MTP KV/Indexer cache.
    //   - Outputs last-token FP32 logits, last-token BF16 post-norm hidden state (needed for MTP!),
    //     and optional all-token logits / hidden states / parity checkpoints.
    void prefill_slot(
        uint32_t slot_id,
        std::span<const int32_t> token_ids,
        std::span<const NemoChonkImageInput> images = {},
        float* out_logits_last_f32 = nullptr,
        bf16_t* out_last_hidden_bf16 = nullptr,
        int32_t* out_argmax_last = nullptr,
        float* out_logits_all_f32 = nullptr,
        bf16_t* out_all_hidden_bf16 = nullptr,
        const NemoChonkParityHooks* parity_hooks = nullptr,
        double* out_vision_ms = nullptr
    );

    // Server-ready chunked prefill accepting pre-encoded BF16 Pixtral vision embeddings and
    // incremental MTP KV continuation across multi-chunk cold prefills.
    void prefill_slot_with_embeds(
        uint32_t slot_id,
        std::span<const int32_t> token_ids,
        const bf16_t* pre_encoded_img_embeds,
        size_t total_img_tokens,
        size_t* img_cursor_io,
        bool update_mtp,
        const bf16_t* prev_chunk_last_hidden_bf16,
        float* out_logits_last_f32 = nullptr,
        bf16_t* out_last_hidden_bf16 = nullptr,
        int32_t* out_argmax_last = nullptr
    );

    // Standalone autoregressive MTP drafter for ContinuousBatchScheduler::draft_mtp3:
    // fuses pending MTP KV catch-up + root_token, drafts `draft_k` tokens (and optional
    // FilteredDistributions for exact sampled verification), and rolls back speculative MTP KV.
    void draft_mtp_tokens_slot(
        uint32_t slot_id,
        const bf16_t* last_target_hidden_bf16,
        int32_t root_token,
        uint32_t draft_k,
        bool greedy,
        const SamplingParams* params,
        std::mt19937_64* rng,
        const std::unordered_map<int32_t, int32_t>* seen_counts,
        std::vector<int32_t>& out_draft_tokens,
        std::vector<detail::FilteredDistribution>* out_draft_dists = nullptr
    );

    // Continuous batched decode (`C = 1..max_slots`) in ONE single Metal command buffer!
    //   - `slot_ids.size() == token_ids.size() == C`
    //   - `out_logits_f32`: optional `[C, vocab_size]` FP32
    //   - `out_last_hidden_bf16`: optional `[C, 3072]` BF16
    //   - `out_argmax_ids`: optional `[C]` int32 (uses fused AFFINE6 argmax when C==1 & !out_logits_f32!)
    void decode_batch(
        std::span<const uint32_t> slot_ids,
        std::span<const int32_t> token_ids,
        float* out_logits_f32 = nullptr,
        bf16_t* out_last_hidden_bf16 = nullptr,
        int32_t* out_argmax_ids = nullptr
    );

    // Convenience overload accepting NemoChonkBatchSlotInput pairs
    void decode_batch(
        std::span<const NemoChonkBatchSlotInput> inputs,
        float* out_logits_f32 = nullptr,
        bf16_t* out_last_hidden_bf16 = nullptr,
        int32_t* out_argmax_ids = nullptr
    );

    // Direct single-slot MTP forward (`mtp_layers.0`), advancing `slot.mtp_seq_len` by `token_ids.size()`.
    // Used internally for MTP prefill/drafting and exposed directly for golden parity verification!
    void forward_mtp_slot(
        uint32_t slot_id,
        std::span<const int32_t> token_ids,
        const bf16_t* target_hidden_bf16,
        bf16_t* out_mtp_hidden_bf16 = nullptr,
        float* out_logits_last_f32 = nullptr,
        int32_t* out_argmax_last = nullptr
    );

    // Greedy MTP speculative cycle (`draft_k in 1..3`):
    //   1. Autoregressively drafts `draft_k` tokens with `mtp_layers.0` (fusing any pending MTP KV catch-up!).
    //   2. Verifies `M = draft_k + 1` tokens `[root_token, d_0..d_{k-1}]` in ONE target forward pass
    //      writing intermediate GDP/conv states into the 5-slot ring buffer.
    //   3. Zero-copy commits exact post-accept GDP/conv ring + DSA KV + MTP state.
    //   4. Guarantees 100% token-for-token greedy equivalence with `draft_k == 0`!
    void decode_verify_slot_mtp(
        uint32_t slot_id,
        const bf16_t* last_target_hidden_bf16,
        int32_t root_token,
        uint32_t draft_k,
        std::vector<int32_t>& out_accepted_tokens,
        float* out_bonus_logits_f32 = nullptr,
        bf16_t* out_next_hidden_bf16 = nullptr,
        NemoChonkMtpStepResult* out_stats = nullptr,
        bool stop_on_eos = false,
        std::span<const int32_t> extra_stop_ids = {}
    );

    // Exact distribution-preserving sampled MTP speculative cycle (rejection + residual sampling).
    void decode_verify_slot_mtp_sampled(
        uint32_t slot_id,
        const bf16_t* last_target_hidden_bf16,
        int32_t root_token,
        uint32_t draft_k,
        const SamplingParams& params,
        std::mt19937_64& rng,
        const std::unordered_map<int32_t, int32_t>* seen_counts,
        std::vector<int32_t>& out_accepted_tokens,
        bf16_t* out_next_hidden_bf16 = nullptr,
        NemoChonkMtpStepResult* out_stats = nullptr,
        bool stop_on_eos = false
    );

    // Server-ready batched verify primitive: runs `tokens` (M <= 4) into the slot's 5-slot GDP/conv
    // verify ring without mutating committed `seq_len`/`gdp_ring_idx` unless `commit_state == true`.
    // Call `commit_verify_ring(slot_id, num_committed)` afterward to commit 1..M verified tokens!
    void verify_batch_tokens(
        uint32_t slot_id,
        std::span<const int32_t> tokens,
        float* out_logits_all_f32 = nullptr,
        bf16_t* out_hidden_all_bf16 = nullptr,
        int32_t* out_argmax_all = nullptr,
        bool commit_state = false
    );
    void commit_verify_ring(uint32_t slot_id, uint32_t num_committed_tokens);

    // Single-pass transactional suffix scoring hook for Jev `/v1/decide`:
    // Snapshots slot state, evaluates `suffix_tokens` in one forward pass, returns FP32 logits
    // `[suffix_tokens.size() * vocab_size]`, and atomically rolls back slot state.
    void score_suffix_logits(
        uint32_t slot_id,
        std::span<const int32_t> suffix_tokens,
        std::vector<float>& out_logits_f32
    );

    // High-level end-to-end generation supporting text + Vision + MTP (`mtp_draft_k = 0..3`).
    NemoChonkGenerateResult generate(
        std::span<const int32_t> prompt_ids,
        const SamplingParams& params,
        std::vector<int32_t>& out_generated_ids,
        uint32_t mtp_draft_k = 0,
        uint32_t slot_id = 0,
        std::span<const NemoChonkImageInput> images = {},
        const std::function<void(int32_t, std::string_view)>& on_token = nullptr
    );

    // Parity debug dumper for `tests/verify_nemochonk_vs_pytorch.py`:
    //   - Runs full prefill (if `prefill_split == 0`) or mixed prefill(`prefill_split`) +
    //     sequential M=1 decode(`tokens.size() - prefill_split`)
    //   - Dumps checkpoint streams `{0, 2, 3, 4, 19, 39}`, `embed`, `final_hidden`,
    //     per-position top-32 logits, full last-token logits, optional MTP hidden + top-32 logits,
    //     and optional Pixtral Vision embeddings to `dump_dir` with `manifest.json`.
    void dump_debug(
        std::span<const int32_t> tokens,
        const std::filesystem::path& dump_dir,
        uint32_t prefill_split = 0,
        bool dump_mtp = true,
        std::span<const NemoChonkImageInput> images = {},
        uint32_t slot_id = 0
    );

    // Per-phase GPU profiling helper for M=1 decode diagnostics.
    NemoChonkProfileBreakdown profile_decode_m1(uint32_t slot_id = 0, uint32_t iters = 10);

    // Subsystem accessors
    const TekkenTokenizer& tokenizer() const noexcept;
    bool has_tokenizer() const noexcept;
    const HmqManifest& manifest() const noexcept;
    const NemoChonkConfig& nemochonk_config() const noexcept;
    const MetalContext& metal_context() const noexcept;
    const HmqModelLoader& loader() const noexcept;
    const NemoChonkKernelDispatcher& kernel_dispatcher() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    mutable std::mutex vision_mu_;
};

} // namespace hm
