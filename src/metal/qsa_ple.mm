#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "hm/qsa_ple.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace hm {
namespace {

struct EmbedArgs {
    uint32_t M;
    uint32_t hidden;
    uint32_t hc_count;
    uint32_t vocab_size;
};
static_assert(sizeof(EmbedArgs) == 16);

struct PleGatherArgs {
    uint32_t M;
    int32_t eos_token_id;
    uint32_t ngram_size;
    uint32_t heads_per_ngram;
    uint32_t head_dim;
    uint32_t context_len;
};
static_assert(sizeof(PleGatherArgs) == 24);

struct PleGateArgs {
    uint32_t M;
    uint32_t hidden;
    uint32_t hc_count;
    uint32_t kv_stride;
    float eps;
    uint32_t _pad;
};
static_assert(sizeof(PleGateArgs) == 24);

struct PleConvArgs {
    uint32_t M;
    uint32_t channels;
    uint32_t kernel_sz;
    uint32_t dilation;
};
static_assert(sizeof(PleConvArgs) == 16);

struct QsaPrepArgs {
    uint32_t M;
    uint32_t qkv_stride;
    uint32_t num_q_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t index_n_heads;
    uint32_t index_head_dim;
    uint32_t rotary_dim;
    uint32_t has_3d_pos;
    uint32_t mrope_sec0;
    uint32_t mrope_sec1;
    uint32_t mrope_sec2;
    float eps;
    uint32_t _pad0;
    float inv_freq[32];
};
static_assert(sizeof(QsaPrepArgs) == 184);

struct QsaIdxCompressArgs {
    uint32_t M;
    uint32_t past_len;
    uint32_t index_head_dim;
    uint32_t compress_ratio;
    uint32_t rotary_dim;
    uint32_t has_3d_pos;
    uint32_t mrope_sec0;
    uint32_t mrope_sec1;
    uint32_t mrope_sec2;
    float eps;
    float inv_freq[32];
};
static_assert(sizeof(QsaIdxCompressArgs) == 168);

struct QsaIdxScoreArgs {
    uint32_t M;
    uint32_t past_len;
    uint32_t max_blocks;
    uint32_t index_n_heads;
    uint32_t index_head_dim;
    uint32_t compress_ratio;
    uint32_t group_budget;
    uint32_t append_tail;
};
static_assert(sizeof(QsaIdxScoreArgs) == 32);

struct QsaAttnArgs {
    uint32_t M;
    uint32_t num_q_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t compress_ratio;
    uint32_t group_budget;
    uint32_t use_topk;
    uint32_t num_splits;
    float scale;
    uint32_t _pad;
};
static_assert(sizeof(QsaAttnArgs) == 40);

struct ArgmaxArgs {
    uint32_t M;
    uint32_t vocab_size;
    uint32_t write_vals;
    uint32_t _pad;
};
static_assert(sizeof(ArgmaxArgs) == 16);

struct ScatterShortlistArgs {
    uint32_t M;
    uint32_t active_vocab;
    uint32_t full_vocab;
    uint32_t _pad;
};
static_assert(sizeof(ScatterShortlistArgs) == 16);

struct TopKSampleArgs {
    uint32_t M;
    uint32_t vocab_size;
    uint32_t row_stride;
    uint32_t out_stride;
    uint32_t top_k;
    uint32_t use_vocab_map;
    uint32_t do_sample;
    uint32_t per_row_params;
    float inv_temp;
    float top_p;
    uint32_t _pad0;
    uint32_t _pad1;
};
static_assert(sizeof(TopKSampleArgs) == 48);
static_assert(sizeof(QsaPleDispatcher::RowSamplingParams) == 16);

inline id<MTLComputePipelineState> bridge_pso(void* raw) {
    return (__bridge id<MTLComputePipelineState>)raw;
}

inline void fill_rope_inv_freq(float out[32], uint32_t rotary_dim, double rope_theta) {
    if (rotary_dim == 0u || (rotary_dim & 1u) != 0u || rotary_dim > 64u) {
        throw std::invalid_argument("QsaRopeConfig::rotary_dim must be even and in [2, 64]");
    }
    const uint32_t half = rotary_dim / 2u;
    for (uint32_t j = 0u; j < 32u; ++j) {
        if (j < half) {
            const double exponent = static_cast<double>(2u * j) / static_cast<double>(rotary_dim);
            out[j] = static_cast<float>(1.0 / std::pow(rope_theta, exponent));
        } else {
            out[j] = 0.0f;
        }
    }
}

} // namespace

QsaPleDispatcher::QsaPleDispatcher(const MetalContext& ctx)
    : ctx_(ctx),
      pso_embed_hc4_(ctx_.mtl_pipeline_raw("hm_embed_tokens_to_hc4")),
      pso_embed_bf16_(ctx_.mtl_pipeline_raw("hm_embed_tokens_bf16")),
      pso_ple_ngram_gather_(ctx_.mtl_pipeline_raw("hm_ple_ngram_gather")),
      pso_ple_gate_bf16_(ctx_.mtl_pipeline_raw("hm_ple_gate_bf16")),
      pso_ple_dilated_conv1d_add_(ctx_.mtl_pipeline_raw("hm_ple_dilated_conv1d_add")),
      pso_qsa_prep_qkv_rope_(ctx_.mtl_pipeline_raw("hm_qsa_prep_qkv_rope")),
      pso_qsa_indexer_compress_(ctx_.mtl_pipeline_raw("hm_qsa_indexer_compress")),
      pso_qsa_indexer_score_(ctx_.mtl_pipeline_raw("hm_qsa_indexer_score")),
      pso_qsa_indexer_topk512_(ctx_.mtl_pipeline_raw("hm_qsa_indexer_topk512")),
      pso_qsa_indexer_score_topk_fused_(ctx_.mtl_pipeline_raw("hm_qsa_indexer_score_topk_fused")),
      pso_qsa_attn_bf16_gated_(ctx_.mtl_pipeline_raw("hm_qsa_attn_bf16_gated")),
      pso_qsa_attn_bf16_splitk_(ctx_.mtl_pipeline_raw("hm_qsa_attn_bf16_splitk")),
      pso_qsa_attn_splitk_reduce_gated_(ctx_.mtl_pipeline_raw("hm_qsa_attn_splitk_reduce_gated")),
      pso_argmax_f32_(ctx_.mtl_pipeline_raw("hm_argmax_f32")),
      pso_argmax_mapped_f32_(ctx_.mtl_pipeline_raw("hm_argmax_mapped_f32")),
      pso_fill_neg_inf_f32_(ctx_.mtl_pipeline_raw("hm_fill_neg_inf_f32")),
      pso_scatter_shortlist_logits_f32_(ctx_.mtl_pipeline_raw("hm_scatter_shortlist_logits_f32")),
      pso_topk_sample_f32_(ctx_.mtl_pipeline_raw("hm_topk_sample_f32")) {}

void QsaPleDispatcher::encode_embed_tokens_to_hc4(
    void* mtl_encoder_raw,
    void* token_ids_buf, uint64_t token_ids_off,
    const LoadedTensor& embed_tokens,
    void* h_streams_buf, uint64_t h_streams_off,
    uint32_t M,
    uint32_t hidden,
    uint32_t hc_count,
    uint32_t vocab_size
) const {
    if (M == 0u || hidden == 0u) return;
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_encoder_raw;
    EmbedArgs args{M, hidden, hc_count, vocab_size};
    const uint32_t n_vec = (hidden + 7u) / 8u;

    [enc setComputePipelineState:bridge_pso(pso_embed_hc4_)];
    [enc setBuffer:(__bridge id<MTLBuffer>)token_ids_buf offset:token_ids_off atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)embed_tokens.mtl_buffer_raw offset:embed_tokens.data_offset atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)h_streams_buf offset:h_streams_off atIndex:2];
    [enc setBytes:&args length:sizeof(args) atIndex:3];
    [enc dispatchThreads:MTLSizeMake(n_vec, M, 1) threadsPerThreadgroup:MTLSizeMake(std::min(n_vec, 64u), 1, 1)];
}

void QsaPleDispatcher::encode_embed_tokens_bf16(
    void* mtl_encoder_raw,
    void* token_ids_buf, uint64_t token_ids_off,
    const LoadedTensor& embed_tokens,
    void* out_buf, uint64_t out_off,
    uint32_t M,
    uint32_t hidden,
    uint32_t vocab_size
) const {
    if (M == 0u || hidden == 0u) return;
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_encoder_raw;
    EmbedArgs args{M, hidden, 1u, vocab_size};
    const uint32_t n_vec = (hidden + 7u) / 8u;

    [enc setComputePipelineState:bridge_pso(pso_embed_bf16_)];
    [enc setBuffer:(__bridge id<MTLBuffer>)token_ids_buf offset:token_ids_off atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)embed_tokens.mtl_buffer_raw offset:embed_tokens.data_offset atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)out_buf offset:out_off atIndex:2];
    [enc setBytes:&args length:sizeof(args) atIndex:3];
    [enc dispatchThreads:MTLSizeMake(n_vec, M, 1) threadsPerThreadgroup:MTLSizeMake(std::min(n_vec, 64u), 1, 1)];
}

void QsaPleDispatcher::encode_ple_ngram_gather(
    void* mtl_encoder_raw,
    void* token_history_buf, uint64_t token_history_off,
    const LoadedTensor& layer_multipliers,
    const LoadedTensor& ngram_heads_vocab_sizes,
    const LoadedTensor& ngram_heads_offsets,
    const LoadedTensor& ple_table,
    void* out_ple_embed_buf, uint64_t out_ple_embed_off,
    uint32_t M,
    int32_t eos_token_id,
    uint32_t ngram_size,
    uint32_t heads_per_ngram,
    uint32_t head_dim
) const {
    if (M == 0u) return;
    if (ngram_size < 2u || (ngram_size - 1u) * heads_per_ngram > 64u) {
        throw std::invalid_argument("Unsupported PLE ngram_size / heads_per_ngram configuration");
    }
    if (!ple_table.mtl_buffer_raw) {
        throw std::invalid_argument(
            "encode_ple_ngram_gather: ple_table.mtl_buffer_raw is null (ple.bin is not GPU-mapped)");
    }
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_encoder_raw;
    PleGatherArgs args{M, eos_token_id, ngram_size, heads_per_ngram, head_dim, ngram_size - 1u};

    [enc setComputePipelineState:bridge_pso(pso_ple_ngram_gather_)];
    [enc setBuffer:(__bridge id<MTLBuffer>)token_history_buf offset:token_history_off atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)layer_multipliers.mtl_buffer_raw offset:layer_multipliers.data_offset atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)ngram_heads_vocab_sizes.mtl_buffer_raw offset:ngram_heads_vocab_sizes.data_offset atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)ngram_heads_offsets.mtl_buffer_raw offset:ngram_heads_offsets.data_offset atIndex:3];
    [enc setBuffer:(__bridge id<MTLBuffer>)ple_table.mtl_buffer_raw offset:ple_table.data_offset atIndex:4];
    [enc setBuffer:(__bridge id<MTLBuffer>)out_ple_embed_buf offset:out_ple_embed_off atIndex:5];
    [enc setBytes:&args length:sizeof(args) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void QsaPleDispatcher::encode_ple_gate_and_dilated_conv(
    void* mtl_encoder_raw,
    void* kv_proj_out_buf, uint64_t kv_proj_out_off,
    void* h_streams_buf, uint64_t h_streams_off,
    const LoadedTensor& norm_key,
    const LoadedTensor& norm_query,
    const LoadedTensor& norm_conv,
    const LoadedTensor& conv_w,
    void* ple_conv_state_buf, uint64_t ple_conv_state_off,
    const PleScratchBuffers& sc,
    uint32_t M,
    uint32_t hidden,
    uint32_t hc_count,
    float eps
) const {
    if (M == 0u) return;
    const uint32_t channels = hc_count * hidden;
    const uint32_t kv_stride = channels + hidden; // 8192 + 2048 = 10240
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_encoder_raw;

    // 1. PLE norm_key, norm_query, signed-sqrt gate, sigmoid*value, norm_conv
    PleGateArgs ga{M, hidden, hc_count, kv_stride, eps, 0u};
    [enc setComputePipelineState:bridge_pso(pso_ple_gate_bf16_)];
    [enc setBuffer:(__bridge id<MTLBuffer>)kv_proj_out_buf offset:kv_proj_out_off atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)h_streams_buf offset:h_streams_off atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)norm_key.mtl_buffer_raw offset:norm_key.data_offset atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)norm_query.mtl_buffer_raw offset:norm_query.data_offset atIndex:3];
    [enc setBuffer:(__bridge id<MTLBuffer>)norm_conv.mtl_buffer_raw offset:norm_conv.data_offset atIndex:4];
    [enc setBuffer:(__bridge id<MTLBuffer>)sc.gated_val offset:sc.gated_val_off atIndex:5];
    [enc setBuffer:(__bridge id<MTLBuffer>)sc.gated_val_norm offset:sc.gated_val_norm_off atIndex:6];
    [enc setBytes:&ga length:sizeof(ga) atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(hc_count, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    // Concurrent-safe barrier: dilated conv reads gated_val & gated_val_norm written above.
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    // 2. Causal dilated depthwise conv1d (k=4, d=3, state_len=9) + SiLU + residual add to h_streams
    PleConvArgs ca{M, channels, 4u, 3u};
    [enc setComputePipelineState:bridge_pso(pso_ple_dilated_conv1d_add_)];
    [enc setBuffer:(__bridge id<MTLBuffer>)sc.gated_val offset:sc.gated_val_off atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)sc.gated_val_norm offset:sc.gated_val_norm_off atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)conv_w.mtl_buffer_raw offset:conv_w.data_offset atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)ple_conv_state_buf offset:ple_conv_state_off atIndex:3];
    [enc setBuffer:(__bridge id<MTLBuffer>)h_streams_buf offset:h_streams_off atIndex:4];
    [enc setBytes:&ca length:sizeof(ca) atIndex:5];
    [enc dispatchThreads:MTLSizeMake(channels, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min(channels, 128u), 1, 1)];
}

void QsaPleDispatcher::encode_qsa_prep_qkv_rope(
    void* mtl_encoder_raw,
    void* qkv_idx_buf, uint64_t qkv_idx_off,
    const LoadedTensor& q_norm,
    const LoadedTensor& k_norm,
    const LoadedTensor& q_idx_norm,
    void* kv_positions_buf, uint64_t kv_positions_off,
    void* rope_pos_3d_buf, uint64_t rope_pos_3d_off,
    const QsaLayerCache& cache,
    const QsaScratchBuffers& sc,
    uint32_t M,
    const QsaRopeConfig& rope_cfg,
    float eps,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t head_dim,
    uint32_t index_n_heads,
    uint32_t index_head_dim
) const {
    if (M == 0u) return;
    const uint32_t qkv_stride =
        num_q_heads * head_dim * 2u + 2u * num_kv_heads * head_dim + (index_n_heads + 1u) * index_head_dim;

    QsaPrepArgs args{};
    args.M = M;
    args.qkv_stride = qkv_stride;
    args.num_q_heads = num_q_heads;
    args.num_kv_heads = num_kv_heads;
    args.head_dim = head_dim;
    args.index_n_heads = index_n_heads;
    args.index_head_dim = index_head_dim;
    args.rotary_dim = rope_cfg.rotary_dim;
    args.has_3d_pos = (rope_pos_3d_buf != nullptr) ? 1u : 0u;
    args.mrope_sec0 = rope_cfg.mrope_section[0];
    args.mrope_sec1 = rope_cfg.mrope_section[1];
    args.mrope_sec2 = rope_cfg.mrope_section[2];
    args.eps = eps;
    fill_rope_inv_freq(args.inv_freq, rope_cfg.rotary_dim, rope_cfg.rope_theta);

    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_encoder_raw;
    const uint32_t total_items = num_q_heads + num_kv_heads + index_n_heads + 1u; // 23

    [enc setComputePipelineState:bridge_pso(pso_qsa_prep_qkv_rope_)];
    [enc setBuffer:(__bridge id<MTLBuffer>)qkv_idx_buf offset:qkv_idx_off atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)q_norm.mtl_buffer_raw offset:q_norm.data_offset atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)k_norm.mtl_buffer_raw offset:k_norm.data_offset atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)q_idx_norm.mtl_buffer_raw offset:q_idx_norm.data_offset atIndex:3];
    [enc setBuffer:(__bridge id<MTLBuffer>)kv_positions_buf offset:kv_positions_off atIndex:4];
    [enc setBuffer:(__bridge id<MTLBuffer>)(rope_pos_3d_buf ? rope_pos_3d_buf : kv_positions_buf)
            offset:(rope_pos_3d_buf ? rope_pos_3d_off : 0) atIndex:5];
    [enc setBuffer:(__bridge id<MTLBuffer>)sc.q_buf offset:sc.q_off atIndex:6];
    [enc setBuffer:(__bridge id<MTLBuffer>)sc.gate_buf offset:sc.gate_off atIndex:7];
    [enc setBuffer:(__bridge id<MTLBuffer>)cache.k_cache offset:cache.k_cache_off atIndex:8];
    [enc setBuffer:(__bridge id<MTLBuffer>)cache.v_cache offset:cache.v_cache_off atIndex:9];
    [enc setBuffer:(__bridge id<MTLBuffer>)sc.q_idx_buf offset:sc.q_idx_off atIndex:10];
    [enc setBuffer:(__bridge id<MTLBuffer>)sc.k_idx_raw_buf offset:sc.k_idx_raw_off atIndex:11];
    [enc setBytes:&args length:sizeof(args) atIndex:12];
    [enc dispatchThreadgroups:MTLSizeMake(total_items, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void QsaPleDispatcher::encode_qsa_indexer_compress_and_score(
    void* mtl_encoder_raw,
    const LoadedTensor& k_idx_norm,
    void* rope_pos_3d_buf, uint64_t rope_pos_3d_off,
    const QsaLayerCache& cache,
    const QsaScratchBuffers& sc,
    uint32_t M,
    uint32_t past_len,
    const QsaRopeConfig& rope_cfg,
    float eps,
    uint32_t index_n_heads,
    uint32_t index_head_dim,
    uint32_t compress_ratio,
    uint32_t token_budget,
    bool force_two_pass_indexer,
    bool append_tail_block
) const {
    if (M == 0u) return;
    if (index_n_heads != 4u || index_head_dim == 0u || index_head_dim > 128u || (index_head_dim & 7u) != 0u) {
        throw std::invalid_argument("QSA indexer requires index_n_heads=4 and index_head_dim in {8..128} mult of 8");
    }
    if (compress_ratio == 0u || (token_budget % compress_ratio) != 0u) {
        throw std::invalid_argument("QSA token_budget must be divisible by compress_ratio");
    }
    const uint32_t group_budget = token_budget / compress_ratio;
    if (group_budget == 0u || group_budget > 512u) {
        throw std::invalid_argument("QSA group_budget must be in [1, 512]");
    }

    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_encoder_raw;

    const uint32_t past_blocks = past_len / compress_ratio;
    const uint32_t total_len = past_len + M;
    const uint32_t total_blocks = total_len / compress_ratio;
    const uint32_t new_blocks = total_blocks - past_blocks;

    // 1. Compress newly completed 4-token blocks (mean -> bf16 -> k_layernorm -> group-start MRoPE) + update tail
    QsaIdxCompressArgs cargs{};
    cargs.M = M;
    cargs.past_len = past_len;
    cargs.index_head_dim = index_head_dim;
    cargs.compress_ratio = compress_ratio;
    cargs.rotary_dim = rope_cfg.rotary_dim;
    cargs.has_3d_pos = (rope_pos_3d_buf != nullptr) ? 1u : 0u;
    cargs.mrope_sec0 = rope_cfg.mrope_section[0];
    cargs.mrope_sec1 = rope_cfg.mrope_section[1];
    cargs.mrope_sec2 = rope_cfg.mrope_section[2];
    cargs.eps = eps;
    fill_rope_inv_freq(cargs.inv_freq, rope_cfg.rotary_dim, rope_cfg.rope_theta);

    [enc setComputePipelineState:bridge_pso(pso_qsa_indexer_compress_)];
    [enc setBuffer:(__bridge id<MTLBuffer>)sc.k_idx_raw_buf offset:sc.k_idx_raw_off atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)k_idx_norm.mtl_buffer_raw offset:k_idx_norm.data_offset atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)(rope_pos_3d_buf ? rope_pos_3d_buf : sc.k_idx_raw_buf)
            offset:(rope_pos_3d_buf ? rope_pos_3d_off : 0) atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)cache.idx_k_comp offset:cache.idx_k_comp_off atIndex:3];
    [enc setBuffer:(__bridge id<MTLBuffer>)cache.idx_tail_k offset:cache.idx_tail_k_off atIndex:4];
    [enc setBuffer:(__bridge id<MTLBuffer>)cache.idx_tail_pos offset:cache.idx_tail_pos_off atIndex:5];
    [enc setBytes:&cargs length:sizeof(cargs) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(std::max(1u, new_blocks), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    if (sc.compress_only) return;

    // Concurrent-safe barrier: indexer scoring reads cache.idx_k_comp written by compress.
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    // 2. Score causal blocks & select top-K (512) blocks (+ optional unfinished tail block slot K)
    QsaIdxScoreArgs sargs{
        M, past_len, total_blocks, index_n_heads, index_head_dim, compress_ratio,
        group_budget, append_tail_block ? 1u : 0u
    };

    const bool use_two_pass = (sc.idx_scores != nullptr) && (total_blocks > group_budget) &&
                              (force_two_pass_indexer || (M <= 8u && total_blocks > 2048u));

    if (use_two_pass) {
        [enc setComputePipelineState:bridge_pso(pso_qsa_indexer_score_)];
        [enc setBuffer:(__bridge id<MTLBuffer>)sc.q_idx_buf offset:sc.q_idx_off atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)cache.idx_k_comp offset:cache.idx_k_comp_off atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)sc.idx_scores offset:sc.idx_scores_off atIndex:2];
        [enc setBytes:&sargs length:sizeof(sargs) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((total_blocks + 31u) / 32u, M, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        // Concurrent-safe barrier: topk512 reads sc.idx_scores written by score pass.
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        [enc setComputePipelineState:bridge_pso(pso_qsa_indexer_topk512_)];
        [enc setBuffer:(__bridge id<MTLBuffer>)sc.idx_scores offset:sc.idx_scores_off atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)sc.topk_blocks offset:sc.topk_blocks_off atIndex:1];
        [enc setBytes:&sargs length:sizeof(sargs) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else {
        [enc setComputePipelineState:bridge_pso(pso_qsa_indexer_score_topk_fused_)];
        [enc setBuffer:(__bridge id<MTLBuffer>)sc.q_idx_buf offset:sc.q_idx_off atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)cache.idx_k_comp offset:cache.idx_k_comp_off atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)sc.topk_blocks offset:sc.topk_blocks_off atIndex:2];
        [enc setBytes:&sargs length:sizeof(sargs) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
}

void QsaPleDispatcher::encode_qsa_attn_bf16_gated(
    void* mtl_encoder_raw,
    void* kv_positions_buf, uint64_t kv_positions_off,
    const QsaLayerCache& cache,
    const QsaScratchBuffers& sc,
    void* attn_out_buf, uint64_t attn_out_off,
    uint32_t M,
    uint32_t max_kv_len,
    bool use_topk,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t head_dim,
    uint32_t compress_ratio,
    uint32_t token_budget
) const {
    if (M == 0u) return;
    if (head_dim != 256u || compress_ratio != 4u || (num_q_heads % num_kv_heads) != 0u ||
        (num_q_heads / num_kv_heads) > 8u) {
        throw std::invalid_argument("QSA attention requires head_dim=256, compress_ratio=4, gqa_ratio in [1, 8]");
    }
    const uint32_t group_budget = token_budget / compress_ratio;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const bool has_topk = use_topk && (sc.topk_blocks != nullptr);

    uint32_t num_splits = 1u;
    if (M <= 4u && max_kv_len > 256u && sc.max_splits > 1u && sc.splitk_o && sc.splitk_ml) {
        const uint32_t eff_len = has_topk ? std::min(max_kv_len, token_budget + compress_ratio) : max_kv_len;
        const uint32_t est_units = eff_len / compress_ratio + 1u;
        const uint32_t target_splits = (M == 1u) ? 16u : ((M == 2u) ? 8u : 4u);
        num_splits = std::min({sc.max_splits, target_splits, std::max(1u, est_units / 8u)});
    }

    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_encoder_raw;
    id<MTLBuffer> bTopk = (__bridge id<MTLBuffer>)(has_topk ? sc.topk_blocks : kv_positions_buf);
    const uint64_t topk_off = has_topk ? sc.topk_blocks_off : 0;

    QsaAttnArgs args{
        M, num_q_heads, num_kv_heads, head_dim, compress_ratio, group_budget,
        has_topk ? 1u : 0u, num_splits, scale, 0u
    };

    if (num_splits <= 1u) {
        [enc setComputePipelineState:bridge_pso(pso_qsa_attn_bf16_gated_)];
        [enc setBuffer:(__bridge id<MTLBuffer>)sc.q_buf offset:sc.q_off atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)sc.gate_buf offset:sc.gate_off atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)cache.k_cache offset:cache.k_cache_off atIndex:2];
        [enc setBuffer:(__bridge id<MTLBuffer>)cache.v_cache offset:cache.v_cache_off atIndex:3];
        [enc setBuffer:bTopk offset:topk_off atIndex:4];
        [enc setBuffer:(__bridge id<MTLBuffer>)kv_positions_buf offset:kv_positions_off atIndex:5];
        [enc setBuffer:(__bridge id<MTLBuffer>)attn_out_buf offset:attn_out_off atIndex:6];
        [enc setBytes:&args length:sizeof(args) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(num_kv_heads, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else {
        [enc setComputePipelineState:bridge_pso(pso_qsa_attn_bf16_splitk_)];
        [enc setBuffer:(__bridge id<MTLBuffer>)sc.q_buf offset:sc.q_off atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)cache.k_cache offset:cache.k_cache_off atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)cache.v_cache offset:cache.v_cache_off atIndex:2];
        [enc setBuffer:bTopk offset:topk_off atIndex:3];
        [enc setBuffer:(__bridge id<MTLBuffer>)kv_positions_buf offset:kv_positions_off atIndex:4];
        [enc setBuffer:(__bridge id<MTLBuffer>)sc.splitk_o offset:sc.splitk_o_off atIndex:5];
        [enc setBuffer:(__bridge id<MTLBuffer>)sc.splitk_ml offset:sc.splitk_ml_off atIndex:6];
        [enc setBytes:&args length:sizeof(args) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(num_splits, num_kv_heads, M)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        // Concurrent-safe barrier: splitk reduce reads splitk_o & splitk_ml written by splitk pass.
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        [enc setComputePipelineState:bridge_pso(pso_qsa_attn_splitk_reduce_gated_)];
        [enc setBuffer:(__bridge id<MTLBuffer>)sc.splitk_o offset:sc.splitk_o_off atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)sc.splitk_ml offset:sc.splitk_ml_off atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)sc.gate_buf offset:sc.gate_off atIndex:2];
        [enc setBuffer:(__bridge id<MTLBuffer>)attn_out_buf offset:attn_out_off atIndex:3];
        [enc setBytes:&args length:sizeof(args) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(num_q_heads, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
}

void QsaPleDispatcher::encode_argmax_f32(
    void* mtl_encoder_raw,
    void* logits_f32_buf, uint64_t logits_f32_off,
    void* out_ids_buf, uint64_t out_ids_off,
    void* out_vals_buf, uint64_t out_vals_off,
    uint32_t M,
    uint32_t vocab_size
) const {
    if (M == 0u || vocab_size == 0u) return;
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_encoder_raw;
    ArgmaxArgs args{M, vocab_size, (out_vals_buf != nullptr) ? 1u : 0u, 0u};

    [enc setComputePipelineState:bridge_pso(pso_argmax_f32_)];
    [enc setBuffer:(__bridge id<MTLBuffer>)logits_f32_buf offset:logits_f32_off atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)out_ids_buf offset:out_ids_off atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)(out_vals_buf ? out_vals_buf : out_ids_buf)
            offset:(out_vals_buf ? out_vals_off : 0) atIndex:2];
    [enc setBytes:&args length:sizeof(args) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
}

void QsaPleDispatcher::encode_argmax_mapped_f32(
    void* mtl_encoder_raw,
    void* logits_f32_buf, uint64_t logits_f32_off,
    void* vocab_map_buf, uint64_t vocab_map_off,
    void* out_ids_buf, uint64_t out_ids_off,
    void* out_vals_buf, uint64_t out_vals_off,
    uint32_t M,
    uint32_t active_vocab_size
) const {
    if (M == 0u || active_vocab_size == 0u) return;
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_encoder_raw;
    ArgmaxArgs args{M, active_vocab_size, (out_vals_buf != nullptr) ? 1u : 0u, 0u};

    [enc setComputePipelineState:bridge_pso(pso_argmax_mapped_f32_)];
    [enc setBuffer:(__bridge id<MTLBuffer>)logits_f32_buf offset:logits_f32_off atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)vocab_map_buf offset:vocab_map_off atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)out_ids_buf offset:out_ids_off atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)(out_vals_buf ? out_vals_buf : out_ids_buf)
            offset:(out_vals_buf ? out_vals_off : 0) atIndex:3];
    [enc setBytes:&args length:sizeof(args) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
}

void QsaPleDispatcher::encode_scatter_shortlist_logits_f32(
    void* mtl_encoder_raw,
    void* src_shortlist_buf, uint64_t src_shortlist_off,
    void* vocab_map_buf, uint64_t vocab_map_off,
    void* dst_full_buf, uint64_t dst_full_off,
    uint32_t M,
    uint32_t active_vocab_size,
    uint32_t full_vocab_size
) const {
    if (M == 0u || active_vocab_size == 0u || full_vocab_size == 0u) return;
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_encoder_raw;

    const uint32_t total_elems = M * full_vocab_size;
    const uint32_t n_vec4 = (total_elems + 3u) / 4u;
    [enc setComputePipelineState:bridge_pso(pso_fill_neg_inf_f32_)];
    [enc setBuffer:(__bridge id<MTLBuffer>)dst_full_buf offset:dst_full_off atIndex:0];
    [enc setBytes:&total_elems length:sizeof(total_elems) atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake((n_vec4 + 255u) / 256u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    ScatterShortlistArgs sargs{M, active_vocab_size, full_vocab_size, 0u};
    [enc setComputePipelineState:bridge_pso(pso_scatter_shortlist_logits_f32_)];
    [enc setBuffer:(__bridge id<MTLBuffer>)src_shortlist_buf offset:src_shortlist_off atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)vocab_map_buf offset:vocab_map_off atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)dst_full_buf offset:dst_full_off atIndex:2];
    [enc setBytes:&sargs length:sizeof(sargs) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((active_vocab_size + 255u) / 256u, M, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void QsaPleDispatcher::encode_topk_sample_f32(
    void* mtl_encoder_raw,
    void* logits_f32_buf, uint64_t logits_f32_off,
    void* vocab_map_buf, uint64_t vocab_map_off,
    void* rand_u_buf, uint64_t rand_u_off,
    void* row_params_buf, uint64_t row_params_off,
    void* out_ids_buf, uint64_t out_ids_off,
    void* out_vals_buf, uint64_t out_vals_off,
    void* out_keep_buf, uint64_t out_keep_off,
    void* out_sampled_ids_buf, uint64_t out_sampled_ids_off,
    uint32_t M,
    uint32_t vocab_size,
    uint32_t row_stride,
    uint32_t out_stride,
    uint32_t top_k,
    bool do_sample,
    float temperature,
    float top_p
) const {
    if (M == 0u || vocab_size == 0u || out_stride == 0u) return;
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_encoder_raw;
    const float inv_temp = 1.0f / std::max(temperature, 1e-6f);
    TopKSampleArgs args{
        M,
        vocab_size,
        (row_stride >= vocab_size) ? row_stride : vocab_size,
        out_stride,
        top_k,
        (vocab_map_buf != nullptr) ? 1u : 0u,
        do_sample ? 1u : 0u,
        (row_params_buf != nullptr) ? 1u : 0u,
        inv_temp,
        top_p,
        0u,
        0u
    };

    id<MTLBuffer> bLogits = (__bridge id<MTLBuffer>)logits_f32_buf;
    id<MTLBuffer> bMap = (__bridge id<MTLBuffer>)(vocab_map_buf ? vocab_map_buf : out_ids_buf);
    id<MTLBuffer> bRand = (__bridge id<MTLBuffer>)(rand_u_buf ? rand_u_buf : out_vals_buf);
    id<MTLBuffer> bRowP = (__bridge id<MTLBuffer>)(row_params_buf ? row_params_buf : out_vals_buf);

    [enc setComputePipelineState:bridge_pso(pso_topk_sample_f32_)];
    [enc setBuffer:bLogits offset:logits_f32_off atIndex:0];
    [enc setBuffer:bMap offset:(vocab_map_buf ? vocab_map_off : 0) atIndex:1];
    [enc setBuffer:bRand offset:(rand_u_buf ? rand_u_off : 0) atIndex:2];
    [enc setBuffer:bRowP offset:(row_params_buf ? row_params_off : 0) atIndex:3];
    [enc setBuffer:(__bridge id<MTLBuffer>)out_ids_buf offset:out_ids_off atIndex:4];
    [enc setBuffer:(__bridge id<MTLBuffer>)out_vals_buf offset:out_vals_off atIndex:5];
    [enc setBuffer:(__bridge id<MTLBuffer>)out_keep_buf offset:out_keep_off atIndex:6];
    [enc setBuffer:(__bridge id<MTLBuffer>)out_sampled_ids_buf offset:out_sampled_ids_off atIndex:7];
    [enc setBytes:&args length:sizeof(args) atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
}

} // namespace hm
