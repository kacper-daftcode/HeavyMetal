#pragma once

#include "hm/loader.hpp"
#include "hm/metal_context.hpp"
#include "hm/types.hpp"

#include <cstdint>

namespace hm {

// Scratch buffers for PLE gating + dilated causal conv1d (reusable across steps).
struct PleScratchBuffers {
    void* gated_val = nullptr;       // [M, 8192] bf16
    uint64_t gated_val_off = 0;
    void* gated_val_norm = nullptr;  // [M, 8192] bf16
    uint64_t gated_val_norm_off = 0;
};

// Partial 3D interleaved MRoPE configuration (Qwen4-35B-A3B defaults).
struct QsaRopeConfig {
    uint32_t rotary_dim = 64;
    double rope_theta = 10000000.0;
    uint32_t mrope_section[3] = {11, 11, 10};
};

// Per-layer persistent GPU cache buffers for one QSA full-attention layer (10 trunk + 1 MTP).
// Canonical layouts:
//   k_cache, v_cache : [max_seq_len, num_kv_heads (2), head_dim (256)] bf16
//   idx_k_comp       : [max_blocks, index_head_dim (128)] bf16   (max_blocks = max_seq_len / 4)
//   idx_tail_k       : [compress_ratio (4), index_head_dim (128)] bf16 (1024 B)
//   idx_tail_pos     : [compress_ratio (4), 3] int32             (48 B: (t, h, w) per tail slot)
struct QsaLayerCache {
    void* k_cache = nullptr;      uint64_t k_cache_off = 0;
    void* v_cache = nullptr;      uint64_t v_cache_off = 0;
    void* idx_k_comp = nullptr;   uint64_t idx_k_comp_off = 0;
    void* idx_tail_k = nullptr;   uint64_t idx_tail_k_off = 0;
    void* idx_tail_pos = nullptr; uint64_t idx_tail_pos_off = 0;
};

// Reusable per-forward-pass scratch buffers for QSA attention + indexer.
struct QsaScratchBuffers {
    void* q_buf = nullptr;         uint64_t q_off = 0;           // [M, 16, 256] bf16
    void* gate_buf = nullptr;      uint64_t gate_off = 0;        // [M, 16, 256] bf16
    void* q_idx_buf = nullptr;     uint64_t q_idx_off = 0;       // [M, 4, 128] bf16
    void* k_idx_raw_buf = nullptr; uint64_t k_idx_raw_off = 0;   // [M, 128] bf16
    void* topk_blocks = nullptr;   uint64_t topk_blocks_off = 0; // [M, 512] int32

    // Optional scratch for multi-TG 2-pass indexer scoring at M <= 8 on long context (>2048 blocks)
    void* idx_scores = nullptr;    uint64_t idx_scores_off = 0;  // [M, max_blocks] float

    // Optional scratch for Split-K decode attention (set max_splits = 0 to disable Split-K)
    void* splitk_o = nullptr;      uint64_t splitk_o_off = 0;    // [max_splits, M, 16, 256] float
    void* splitk_ml = nullptr;     uint64_t splitk_ml_off = 0;   // [max_splits, M, 16, 2] float (m, l)
    uint32_t max_splits = 0;

    // Keep compressed keys and the tail up to date, but omit the block list
    // when the consumer uses full attention or only synchronizes draft state.
    bool compress_only = false;
};

// Low-overhead encoder helpers for Engine 4 (Embeddings, PLE, QSA Indexer + Attention, Argmax)
// composing onto an active id<MTLComputeCommandEncoder> (opaque void* for pure C++ callers).
class QsaPleDispatcher {
public:
    explicit QsaPleDispatcher(const MetalContext& ctx);

    // 1a. Lookup token_ids [M] in embed_tokens [vocab_size, hidden] BF16 and repeat into
    //     4-stream hyper-connection h_streams [M, hc_count * hidden] BF16.
    void encode_embed_tokens_to_hc4(
        void* mtl_encoder_raw,
        void* token_ids_buf, uint64_t token_ids_off,
        const LoadedTensor& embed_tokens,
        void* h_streams_buf, uint64_t h_streams_off,
        uint32_t M,
        uint32_t hidden = 2048,
        uint32_t hc_count = 4,
        uint32_t vocab_size = 248320
    ) const;

    // 1b. Plain BF16 embedding lookup: token_ids [M] -> out [M, hidden] BF16 (MTP / vision merge).
    void encode_embed_tokens_bf16(
        void* mtl_encoder_raw,
        void* token_ids_buf, uint64_t token_ids_off,
        const LoadedTensor& embed_tokens,
        void* out_buf, uint64_t out_off,
        uint32_t M,
        uint32_t hidden = 2048,
        uint32_t vocab_size = 248320
    ) const;

    // 2. PLE n-gram hash + zero-copy BF16 gather directly from ple.bin [160003584, 128].
    //    token_history_buf: [2 + M] int32 (prev 2 tokens, initialized with eos_token_id, + M current tokens).
    //    out_ple_embed_buf: [M, 2048] bf16 (16 heads x 128 dims).
    void encode_ple_ngram_gather(
        void* mtl_encoder_raw,
        void* token_history_buf, uint64_t token_history_off,
        const LoadedTensor& layer_multipliers,        // i64 [3]
        const LoadedTensor& ngram_heads_vocab_sizes,  // i64 [16]
        const LoadedTensor& ngram_heads_offsets,      // i64 [16]
        const LoadedTensor& ple_table,                // bf16 [160003584, 128] in ple.bin
        void* out_ple_embed_buf, uint64_t out_ple_embed_off,
        uint32_t M,
        int32_t eos_token_id = 248044,
        uint32_t ngram_size = 3,
        uint32_t heads_per_ngram = 8,
        uint32_t head_dim = 128
    ) const;

    // 3. PLE gating (norm_key/norm_query/signed-sqrt/sigmoid*value/norm_conv) +
    //    causal dilated depthwise conv1d (k=4, d=3, SiLU, state_len=9) + in-place add to h_streams [M, 8192].
    //    Updates ple_conv_state [8192, 9] BF16 in-place (exact for decode & prefill).
    void encode_ple_gate_and_dilated_conv(
        void* mtl_encoder_raw,
        void* kv_proj_out_buf, uint64_t kv_proj_out_off,        // [M, 10240] bf16 (0..8191 key, 8192..10239 value)
        void* h_streams_buf, uint64_t h_streams_off,            // [M, 8192] bf16 (updated in-place!)
        const LoadedTensor& norm_key,                           // [8192] bf16
        const LoadedTensor& norm_query,                         // [8192] bf16
        const LoadedTensor& norm_conv,                          // [8192] bf16
        const LoadedTensor& conv_w,                             // [8192, 1, 4] bf16
        void* ple_conv_state_buf, uint64_t ple_conv_state_off,  // [8192, 9] bf16 (updated in-place!)
        const PleScratchBuffers& sc,
        uint32_t M,
        uint32_t hidden = 2048,
        uint32_t hc_count = 4,
        float eps = 1e-6f
    ) const;

    // 4. QSA fused Shared-X split + q/k/q_idx RMSNorm (1+w) + partial 3D MRoPE + KV cache write.
    //    qkv_idx_buf      : [M, 9856] bf16
    //    kv_positions_buf : [M] int32 (physical KV cache slots)
    //    rope_pos_3d_buf  : optional [3, M] int32 (nullptr -> 1D positions t=h=w=kv_positions[m])
    void encode_qsa_prep_qkv_rope(
        void* mtl_encoder_raw,
        void* qkv_idx_buf, uint64_t qkv_idx_off,
        const LoadedTensor& q_norm,      // [256] bf16
        const LoadedTensor& k_norm,      // [256] bf16
        const LoadedTensor& q_idx_norm,  // [128] bf16
        void* kv_positions_buf, uint64_t kv_positions_off,
        void* rope_pos_3d_buf, uint64_t rope_pos_3d_off, // nullable
        const QsaLayerCache& cache,
        const QsaScratchBuffers& sc,
        uint32_t M,
        const QsaRopeConfig& rope_cfg = {},
        float eps = 1e-6f,
        uint32_t num_q_heads = 16,
        uint32_t num_kv_heads = 2,
        uint32_t head_dim = 256,
        uint32_t index_n_heads = 4,
        uint32_t index_head_dim = 128
    ) const;

    // 5. QSA Indexer: 4-token key compression + group-start MRoPE + causal scoring + exact top-512 block selection.
    //    past_len        : number of cached tokens BEFORE these M tokens (total_kv_len = past_len + M).
    //    rope_pos_3d_buf : optional [3, M] int32 (nullptr -> 1D pos past_len + m).
    void encode_qsa_indexer_compress_and_score(
        void* mtl_encoder_raw,
        const LoadedTensor& k_idx_norm,  // [128] bf16
        void* rope_pos_3d_buf, uint64_t rope_pos_3d_off, // nullable
        const QsaLayerCache& cache,
        const QsaScratchBuffers& sc,
        uint32_t M,
        uint32_t past_len,
        const QsaRopeConfig& rope_cfg = {},
        float eps = 1e-6f,
        uint32_t index_n_heads = 4,
        uint32_t index_head_dim = 128,
        uint32_t compress_ratio = 4,
        uint32_t token_budget = 2048,
        bool force_two_pass_indexer = false,
        bool append_tail_block = false
    ) const;

    // 6. QSA GQA-8 sparse/full causal attention (BF16 KV, FP32 online softmax) + sigmoid(gate) -> [M, 4096] BF16.
    //    When complete_groups <= group_budget (kv_len <= 2051), uses direct causal 0..q_pos.
    //    When complete_groups > group_budget, uses topk_blocks[m, 0..511] + current unfinished tail.
    //    Uses Split-K automatically for low-M decode (M <= 4, max_kv_len > 256) when sc.max_splits > 1.
    void encode_qsa_attn_bf16_gated(
        void* mtl_encoder_raw,
        void* kv_positions_buf, uint64_t kv_positions_off, // [M] int32
        const QsaLayerCache& cache,
        const QsaScratchBuffers& sc,
        void* attn_out_buf, uint64_t attn_out_off,         // [M, num_q_heads * head_dim] bf16
        uint32_t M,
        uint32_t max_kv_len,
        bool use_topk = true,
        uint32_t num_q_heads = 16,
        uint32_t num_kv_heads = 2,
        uint32_t head_dim = 256,
        uint32_t compress_ratio = 4,
        uint32_t token_budget = 2048
    ) const;

    // 7. Fast GPU argmax over [M, vocab_size] FP32 logits -> [M] int32 token IDs (+ optional max values).
    void encode_argmax_f32(
        void* mtl_encoder_raw,
        void* logits_f32_buf, uint64_t logits_f32_off,
        void* out_ids_buf, uint64_t out_ids_off,
        void* out_vals_buf, uint64_t out_vals_off, // nullable
        uint32_t M,
        uint32_t vocab_size = 248320
    ) const;

    // 7b. Mapped GPU argmax over [M, active_vocab] FP32 logits -> original vocab IDs via vocab_map[best_i].
    void encode_argmax_mapped_f32(
        void* mtl_encoder_raw,
        void* logits_f32_buf, uint64_t logits_f32_off,
        void* vocab_map_buf, uint64_t vocab_map_off,
        void* out_ids_buf, uint64_t out_ids_off,
        void* out_vals_buf, uint64_t out_vals_off, // nullable
        uint32_t M,
        uint32_t active_vocab_size
    ) const;

    // 7c. Fill [M, full_vocab] with -INFINITY and scatter [M, active_vocab] via vocab_map (for Lite stochastic/penalized sampling).
    void encode_scatter_shortlist_logits_f32(
        void* mtl_encoder_raw,
        void* src_shortlist_buf, uint64_t src_shortlist_off,
        void* vocab_map_buf, uint64_t vocab_map_off,
        void* dst_full_buf, uint64_t dst_full_off,
        uint32_t M,
        uint32_t active_vocab_size,
        uint32_t full_vocab_size
    ) const;

    // 7d. Exact GPU Top-K extraction + optional fused softmax/top-p/categorical sampling (K <= 64).
    //     - do_sample == false: writes sorted raw top-K (out_ids, out_vals), out_keep[m], out_sampled_ids[m]=argmax.
    //     - do_sample == true : computes softmax(inv_temp) + top_p, samples via rand_u[m] -> out_sampled_ids[m],
    //                           and writes exact filtered probabilities into (out_ids, out_vals, out_keep[m]).
    struct RowSamplingParams {
        float inv_temp = 1.0f;
        float top_p = 1.0f;
        uint32_t top_k = 20;
        uint32_t _pad = 0;
    };

    void encode_topk_sample_f32(
        void* mtl_encoder_raw,
        void* logits_f32_buf, uint64_t logits_f32_off,
        void* vocab_map_buf, uint64_t vocab_map_off,       // nullable (direct vocab IDs when null)
        void* rand_u_buf, uint64_t rand_u_off,             // nullable when do_sample == false
        void* row_params_buf, uint64_t row_params_off,     // nullable (uniform params when null)
        void* out_ids_buf, uint64_t out_ids_off,           // [M, out_stride] int32
        void* out_vals_buf, uint64_t out_vals_off,         // [M, out_stride] float32
        void* out_keep_buf, uint64_t out_keep_off,         // [M] uint32
        void* out_sampled_ids_buf, uint64_t out_sampled_ids_off, // [M] int32
        uint32_t M,
        uint32_t vocab_size,
        uint32_t row_stride,
        uint32_t out_stride,
        uint32_t top_k,
        bool do_sample,
        float temperature = 1.0f,
        float top_p = 1.0f
    ) const;

private:
    const MetalContext& ctx_;

    // Eagerly cached MTLComputePipelineState handles (opaque void*, owned by ctx_)
    void* pso_embed_hc4_ = nullptr;
    void* pso_embed_bf16_ = nullptr;
    void* pso_ple_ngram_gather_ = nullptr;
    void* pso_ple_gate_bf16_ = nullptr;
    void* pso_ple_dilated_conv1d_add_ = nullptr;
    void* pso_qsa_prep_qkv_rope_ = nullptr;
    void* pso_qsa_indexer_compress_ = nullptr;
    void* pso_qsa_indexer_score_ = nullptr;
    void* pso_qsa_indexer_topk512_ = nullptr;
    void* pso_qsa_indexer_score_topk_fused_ = nullptr;
    void* pso_qsa_attn_bf16_gated_ = nullptr;
    void* pso_qsa_attn_bf16_splitk_ = nullptr;
    void* pso_qsa_attn_splitk_reduce_gated_ = nullptr;
    void* pso_argmax_f32_ = nullptr;
    void* pso_argmax_mapped_f32_ = nullptr;
    void* pso_fill_neg_inf_f32_ = nullptr;
    void* pso_scatter_shortlist_logits_f32_ = nullptr;
    void* pso_topk_sample_f32_ = nullptr;
};

} // namespace hm
