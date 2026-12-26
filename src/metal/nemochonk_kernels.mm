#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "hm/nemochonk_kernels.hpp"
#include "hm/quant_spec.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <string>

namespace hm {
namespace {

// ============================================================================
// Exact Metal ABI Structs (must mirror src/kernels/engine8_nemochonk.metal verbatim)
// ============================================================================

struct NcEmbedArgs {
    uint32_t M;
    uint32_t hidden;
    uint32_t vocab_size;
    uint32_t pad0;
};

struct NcWideInitArgs {
    uint32_t M;
    uint32_t hidden;
    uint32_t num_streams;
    uint32_t pad0;
};

struct NcWideFusedArgs {
    uint32_t M;
    uint32_t hidden;
    uint32_t flags;
    float max_forget;
    float eps;
    uint32_t rht_seed1;
    uint32_t rht_seed2;
    uint32_t pad0;
};

struct NcNormArgs {
    uint32_t M;
    uint32_t dim;
    float eps;
    uint32_t rht_seed;
    uint32_t write_plain;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};

struct NcRht128Args {
    uint32_t M;
    uint32_t K;
    uint32_t seed;
    uint32_t pad0;
};

struct NcElemArgs {
    uint32_t M;
    uint32_t dim;
    float param0;
    uint32_t pad0;
};

struct NcLinearArgs {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t out_stride;
    uint32_t col_offset;
    uint32_t out_is_f32;
    uint32_t epi_mode;
    uint32_t num_splits;
};

struct NcArgmaxArgs {
    uint32_t M;
    uint32_t vocab_size;
    uint32_t num_tgs_x;
    uint32_t write_vals;
};

struct NcClampCompactArgs {
    uint32_t M;
    uint32_t K;
    uint32_t write_dense;
    float clamp_scale;
};

struct NcMoeRouterArgs {
    uint32_t M;
    uint32_t num_experts;
    uint32_t top_k;
    uint32_t bias_in_logit;
    float routed_scale;
    uint32_t zero_nnz;
    uint32_t pad0;
    uint32_t pad1;
};

struct NcMxfp4MoeArgs {
    uint32_t M;
    uint32_t num_experts;
    uint32_t top_k;
    uint32_t latent_dim;
    uint32_t expert_hidden;
    float clamp_scale;
    uint32_t write_dense_h;
    uint32_t out_is_f32;
};

struct NcMxfp4ReduceNormArgs {
    uint32_t M;
    uint32_t total_parts;
    uint32_t dim;
    float eps;
    uint32_t rht_seed;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};

struct NcMoeBucketArgs {
    uint32_t M;
    uint32_t num_experts;
    uint32_t top_k;
    uint32_t pad0;
};

struct NcGdpConvDecodeArgs {
    uint32_t num_slots;
    uint32_t M_per_slot;
    uint32_t ring_size;
    uint32_t use_slot_table;
    uint64_t slot_c_stride;
    uint32_t wqkv_stride;
    uint32_t conv_dim;
    uint32_t pad0;
    uint32_t pad1;
};

struct NcGdpStepArgs {
    uint32_t num_slots;
    uint32_t M_per_slot;
    uint32_t ring_size;
    uint32_t use_slot_table;
    uint64_t slot_s_stride;
    uint32_t decay_beta_stride;
    float l2_eps;
    float decay_lb;
    uint32_t has_decay_lb;
};

struct NcGdpPrefillArgs {
    uint32_t M;
    uint32_t num_chunks;
    uint32_t wqkv_stride;
    uint32_t decay_beta_stride;
    float l2_eps;
    float decay_lb;
    uint32_t has_decay_lb;
    uint32_t conv_dim;
};

struct NcGdpGatedNormArgs {
    uint32_t M;
    uint32_t gate_stride;
    uint32_t gate_col_offset;
    float eps;
    uint32_t rht_seed;
    uint32_t write_plain;
    uint32_t pad0;
    uint32_t pad1;
};

struct NcIdxKWriteArgs {
    uint32_t M;
    uint32_t in_stride;
    uint32_t kv_plane_idx;
    uint32_t num_kv_planes;
    uint32_t max_pages;
    uint32_t fixed_slot_id;
    uint32_t use_slot_table;
    uint32_t is_fp8;
    float norm_eps;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};

struct NcIdxScoreArgs {
    uint32_t M;
    uint32_t max_kv_len;
    uint32_t kv_plane_idx;
    uint32_t num_kv_planes;
    uint32_t max_pages;
    uint32_t fixed_slot_id;
    uint32_t use_slot_table;
    uint32_t is_fp8;
    float weights_scale;
    uint32_t q_stride;
    uint32_t w_stride;
    uint32_t pad0;
};

struct NcTopkArgs {
    uint32_t M;
    uint32_t kv_len;
    uint32_t topk;
    uint32_t pass_idx;
    uint32_t num_tgs_x;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};

struct NcDsaKvWriteArgs {
    uint32_t M;
    uint32_t k_stride;
    uint32_t v_stride;
    uint32_t kv_plane_idx;
    uint32_t num_kv_planes;
    uint32_t max_pages;
    uint32_t fixed_slot_id;
    uint32_t use_slot_table;
};

struct NcDsaAttnArgs {
    uint32_t M;
    uint32_t q_stride;
    uint32_t kv_plane_idx;
    uint32_t num_kv_planes;
    uint32_t max_pages;
    uint32_t num_splits;
    uint32_t fixed_slot_id;
    uint32_t use_slot_table;
    uint32_t kv_len;
    uint32_t use_sparse;
    uint32_t topk;
    uint32_t topk_stride;
    float attn_scale;
    uint32_t out_rht_seed;
    uint32_t pad0;
    uint32_t pad1;
};

struct NcDsaFlashArgs {
    uint32_t M;
    uint32_t past_len;
    uint32_t q_stride;
    uint32_t kv_plane_idx;
    uint32_t num_kv_planes;
    uint32_t max_pages;
    uint32_t slot_id;
    float attn_scale;
};

struct NcMtpConcatArgs {
    uint32_t M;
    uint32_t dim;
    float eps;
    uint32_t rht_seed;
    uint32_t write_plain;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};

struct NcPixtralIm2ColArgs {
    uint32_t H;
    uint32_t W;
    uint32_t gh;
    uint32_t gw;
    uint32_t patch_size;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};

struct NcPixtralRopeArgs {
    uint32_t S;
    uint32_t gh;
    uint32_t gw;
    uint32_t num_heads;
    uint32_t head_dim;
    float theta;
    uint32_t use_rc_tables;
    uint32_t pad0;
};

struct NcPixtralAttnArgs {
    uint32_t total_S;
    uint32_t num_heads;
    uint32_t head_dim;
    uint32_t num_segments;
    float scale;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};

struct NcPixtralMergerArgs {
    uint32_t gh;
    uint32_t gw;
    uint32_t D;
    uint32_t merge_size;
};

static_assert(sizeof(NcEmbedArgs) == 16);
static_assert(sizeof(NcWideInitArgs) == 16);
static_assert(sizeof(NcWideFusedArgs) == 32);
static_assert(sizeof(NcNormArgs) == 32);
static_assert(sizeof(NcRht128Args) == 16);
static_assert(sizeof(NcElemArgs) == 16);
static_assert(sizeof(NcLinearArgs) == 32);
static_assert(sizeof(NcArgmaxArgs) == 16);
static_assert(sizeof(NcClampCompactArgs) == 16);
static_assert(sizeof(NcMoeRouterArgs) == 32);
static_assert(sizeof(NcMxfp4MoeArgs) == 32);
static_assert(sizeof(NcMoeBucketArgs) == 16);
static_assert(sizeof(NcGdpConvDecodeArgs) == 40);
static_assert(sizeof(NcGdpStepArgs) == 40);
static_assert(sizeof(NcGdpPrefillArgs) == 32);
static_assert(sizeof(NcGdpGatedNormArgs) == 32);
static_assert(sizeof(NcIdxKWriteArgs) == 48);
static_assert(sizeof(NcIdxScoreArgs) == 48);
static_assert(sizeof(NcTopkArgs) == 32);
static_assert(sizeof(NcDsaKvWriteArgs) == 32);
static_assert(sizeof(NcDsaAttnArgs) == 64);
static_assert(sizeof(NcDsaFlashArgs) == 32);
static_assert(sizeof(NcMtpConcatArgs) == 32);
static_assert(sizeof(NcPixtralIm2ColArgs) == 32);
static_assert(sizeof(NcPixtralRopeArgs) == 32);
static_assert(sizeof(NcPixtralAttnArgs) == 32);
static_assert(sizeof(NcPixtralMergerArgs) == 16);

inline id<MTLComputePipelineState> as_pso(void* raw) noexcept {
    return (__bridge id<MTLComputePipelineState>)raw;
}

inline id<MTLBuffer> as_buf(void* raw) noexcept {
    return (__bridge id<MTLBuffer>)raw;
}

inline id<MTLComputeCommandEncoder> require_enc(void* raw, const char* fn) {
    if (raw == nullptr) {
        throw std::invalid_argument(std::string(fn) + ": null MTLComputeCommandEncoder");
    }
    return (__bridge id<MTLComputeCommandEncoder>)raw;
}

inline void require_valid(const NcBufferSlice& s, const char* label) {
    if (!s.valid()) {
        throw std::invalid_argument(std::string(label) + ": null MTLBuffer");
    }
}

inline void bind_slice_or_fallback(
    id<MTLComputeCommandEncoder> enc,
    const NcBufferSlice& s,
    const NcBufferSlice& fallback,
    NSUInteger index
) {
    const NcBufferSlice& chosen = s.valid() ? s : fallback;
    [enc setBuffer:as_buf(chosen.buf) offset:chosen.offset atIndex:index];
}

// Acklam inverse normal CDF + SplitMix64 (bit-exact with trellis_kv.mm & nemochonk_pytorch_ref.py)
double nc_acklam_norm_ppf(double p) noexcept {
    static constexpr double a[] = {
        -3.969683028665376e+01,  2.209460984245205e+02,
        -2.759285104469687e+02,  1.383577518672690e+02,
        -3.066479806614716e+01,  2.506628277459239e+00
    };
    static constexpr double b[] = {
        -5.447609879822406e+01,  1.615858368580409e+02,
        -1.556989798598866e+02,  6.680131188771972e+01,
        -1.328068155288572e+01
    };
    static constexpr double c[] = {
        -7.784894002430293e-03, -3.223964580411365e-01,
        -2.400758277161838e+00, -2.549732539343734e+00,
         4.374664141464968e+00,  2.938163982698783e+00
    };
    static constexpr double d[] = {
         7.784695709041462e-03,  3.224671290700398e-01,
         2.445134137142996e+00,  3.754408661907416e+00
    };
    constexpr double plow = 0.02425;
    constexpr double phigh = 1.0 - plow;
    if (p < plow) {
        const double q = std::sqrt(-2.0 * std::log(p));
        return (((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) /
               ((((d[0]*q + d[1])*q + d[2])*q + d[3])*q + 1.0);
    }
    if (p <= phigh) {
        const double q = p - 0.5;
        const double r = q * q;
        return (((((a[0]*r + a[1])*r + a[2])*r + a[3])*r + a[4])*r + a[5]) * q /
               (((((b[0]*r + b[1])*r + b[2])*r + b[3])*r + b[4])*r + 1.0);
    }
    const double q = std::sqrt(-2.0 * std::log(1.0 - p));
    return -(((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) /
            ((((d[0]*q + d[1])*q + d[2])*q + d[3])*q + 1.0);
}

uint64_t nc_splitmix64_next(uint64_t& state) noexcept {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

} // namespace

std::vector<uint16_t> nc_build_trellis_lut_fp16() {
    constexpr double kSigma = 1.10;
    std::vector<uint16_t> q(kNcTkvLutSize);
    for (uint32_t i = 0; i < kNcTkvLutSize; ++i) {
        const double p = (static_cast<double>(i) + 0.5) / static_cast<double>(kNcTkvLutSize);
        q[i] = float_to_fp16_rne(static_cast<float>(nc_acklam_norm_ppf(p) * kSigma));
    }
    std::vector<uint32_t> perm(kNcTkvLutSize);
    std::iota(perm.begin(), perm.end(), 0u);
    uint64_t rng = 0x5452454C4C49534BULL; // "TRELLISK"
    for (uint32_t i = kNcTkvLutSize - 1u; i > 0u; --i) {
        const uint32_t j = static_cast<uint32_t>(nc_splitmix64_next(rng) % (static_cast<uint64_t>(i) + 1u));
        std::swap(perm[i], perm[j]);
    }
    std::vector<uint16_t> lut(kNcTkvLutSize);
    for (uint32_t i = 0; i < kNcTkvLutSize; ++i) lut[i] = q[perm[i]];
    return lut;
}

NemoChonkKernelDispatcher::NemoChonkKernelDispatcher(const MetalContext& ctx) : ctx_(ctx) {
    pso_.embed_bf16                      = ctx_.mtl_pipeline_raw("nc_embed_bf16");
    pso_.wide_init                       = ctx_.mtl_pipeline_raw("nc_wide_init");
    pso_.wide_write_read_rmsnorm         = ctx_.mtl_pipeline_raw("nc_wide_write_read_rmsnorm");
    pso_.wide_readout_rmsnorm            = ctx_.mtl_pipeline_raw("nc_wide_readout_rmsnorm");
    pso_.rmsnorm                         = ctx_.mtl_pipeline_raw("nc_rmsnorm");
    pso_.layernorm                       = ctx_.mtl_pipeline_raw("nc_layernorm");
    pso_.rht128_transform                = ctx_.mtl_pipeline_raw("nc_rht128_transform");
    pso_.add_bf16                        = ctx_.mtl_pipeline_raw("nc_add_bf16");

    pso_.linear_bf16_gemv_m1             = ctx_.mtl_pipeline_raw("nc_linear_bf16_gemv_m1");
    pso_.linear_bf16_gemv_sk_m1          = ctx_.mtl_pipeline_raw("nc_linear_bf16_gemv_sk_m1");
    pso_.linear_bf16_gemv_m4             = ctx_.mtl_pipeline_raw("nc_linear_bf16_gemv_m4");
    pso_.linear_bf16_nax_m32             = ctx_.mtl_pipeline_raw("nc_linear_bf16_nax_m32");
    pso_.linear_bf16_nax_m64             = ctx_.mtl_pipeline_raw("nc_linear_bf16_nax_m64");

    pso_.linear_lm5_gemv_m1              = ctx_.mtl_pipeline_raw("nc_linear_lm5_gemv_m1");
    pso_.linear_lm5_gemv_nr1_m1          = ctx_.mtl_pipeline_raw("nc_linear_lm5_gemv_nr1_m1");
    pso_.linear_lm5_gemv_sk_m1           = ctx_.mtl_pipeline_raw("nc_linear_lm5_gemv_sk_m1");
    pso_.linear_lm5_gemv_m4              = ctx_.mtl_pipeline_raw("nc_linear_lm5_gemv_m4");
    pso_.linear_lm5_nax_m32              = ctx_.mtl_pipeline_raw("nc_linear_lm5_nax_m32");
    pso_.linear_lm5_nax_m64              = ctx_.mtl_pipeline_raw("nc_linear_lm5_nax_m64");

    pso_.linear_a6_gemv_m1               = ctx_.mtl_pipeline_raw("nc_linear_a6_gemv_m1");
    pso_.lm_head_a6_argmax_stage1_m1     = ctx_.mtl_pipeline_raw("nc_lm_head_a6_argmax_stage1_m1");
    pso_.lm_head_a6_argmax_stage1_m4     = ctx_.mtl_pipeline_raw("nc_lm_head_a6_argmax_stage1_m4");
    pso_.linear_a6_gemv_sk_m1            = ctx_.mtl_pipeline_raw("nc_linear_a6_gemv_sk_m1");
    pso_.linear_a6_gemv_m4               = ctx_.mtl_pipeline_raw("nc_linear_a6_gemv_m4");
    pso_.linear_a6_nax_m32               = ctx_.mtl_pipeline_raw("nc_linear_a6_nax_m32");
    pso_.linear_a6_nax_m64               = ctx_.mtl_pipeline_raw("nc_linear_a6_nax_m64");

    pso_.linear_a8_gemv_m1               = ctx_.mtl_pipeline_raw("nc_linear_a8_gemv_m1");
    pso_.linear_a8_gemv_m4               = ctx_.mtl_pipeline_raw("nc_linear_a8_gemv_m4");
    pso_.linear_a8_nax_m32               = ctx_.mtl_pipeline_raw("nc_linear_a8_nax_m32");

    pso_.linear_a4_gemv_m1               = ctx_.mtl_pipeline_raw("nc_linear_a4_gemv_m1");
    pso_.linear_a4_nax_m32               = ctx_.mtl_pipeline_raw("nc_linear_a4_nax_m32");

    pso_.clamped_relu2_mlp_bf16          = ctx_.mtl_pipeline_raw("nc_clamped_relu2_mlp_bf16");
    pso_.clamped_relu2_mlp_compact       = ctx_.mtl_pipeline_raw("nc_clamped_relu2_mlp_compact");
    pso_.linear_a6_inline_sparse_m1      = ctx_.mtl_pipeline_raw("nc_linear_a6_inline_sparse_m1");
    pso_.linear_a6_inline_sparse_m4_part = ctx_.mtl_pipeline_raw("nc_linear_a6_inline_sparse_m4_part");
    pso_.linear_a6_inline_sparse_m4_reduce = ctx_.mtl_pipeline_raw("nc_linear_a6_inline_sparse_m4_reduce");
    pso_.linear_a6_inline_sk_m4_part     = ctx_.mtl_pipeline_raw("nc_linear_a6_inline_sk_m4_part");
    pso_.linear_a6_inline_gemv_m4        = ctx_.mtl_pipeline_raw("nc_linear_a6_inline_gemv_m4");
    pso_.linear_a6_inline_nax_m32        = ctx_.mtl_pipeline_raw("nc_linear_a6_inline_nax_m32");
    pso_.linear_a6_inline_nax_m64        = ctx_.mtl_pipeline_raw("nc_linear_a6_inline_nax_m64");

    pso_.argmax_f32_stage1               = ctx_.mtl_pipeline_raw("nc_argmax_f32_stage1");
    pso_.argmax_f32_stage2               = ctx_.mtl_pipeline_raw("nc_argmax_f32_stage2");
    pso_.argmax_f32                      = ctx_.mtl_pipeline_raw("nc_argmax_f32");

    pso_.moe_router_topk_from_logits     = ctx_.mtl_pipeline_raw("nc_moe_router_topk_from_logits");
    pso_.mxfp4_w1_clamped_relu2_compact  = ctx_.mtl_pipeline_raw("nc_mxfp4_w1_clamped_relu2_compact");
    pso_.mxfp4_w2_t_sparse_part          = ctx_.mtl_pipeline_raw("nc_mxfp4_w2_t_sparse_part");
    pso_.mxfp4_w2_t_sparse_reduce        = ctx_.mtl_pipeline_raw("nc_mxfp4_w2_t_sparse_reduce");
    pso_.mxfp4_w2_t_reduce_rmsnorm       = ctx_.mtl_pipeline_raw("nc_mxfp4_w2_t_reduce_rmsnorm");
    pso_.mxfp4_w2_t_sparse_accum         = ctx_.mtl_pipeline_raw("nc_mxfp4_w2_t_sparse_accum");
    pso_.moe_bucket_sort                 = ctx_.mtl_pipeline_raw("nc_moe_bucket_sort");
    pso_.mxfp4_w1_grouped_nax            = ctx_.mtl_pipeline_raw("nc_mxfp4_w1_grouped_nax");
    pso_.mxfp4_w2_t_grouped_nax          = ctx_.mtl_pipeline_raw("nc_mxfp4_w2_t_grouped_nax");
    pso_.moe_scatter_accum               = ctx_.mtl_pipeline_raw("nc_moe_scatter_accum");
    pso_.mxfp4_linear_nax                = ctx_.mtl_pipeline_raw("nc_mxfp4_linear_nax");
    pso_.mxfp4_t_linear_nax              = ctx_.mtl_pipeline_raw("nc_mxfp4_t_linear_nax");

    pso_.gdp_conv1d_silu_decode          = ctx_.mtl_pipeline_raw("nc_gdp_conv1d_silu_decode");
    pso_.gdp_conv1d_silu_prefill         = ctx_.mtl_pipeline_raw("nc_gdp_conv1d_silu_prefill");
    pso_.gdp_decode_step                 = ctx_.mtl_pipeline_raw("nc_gdp_decode_step");
    pso_.gdp_prefill_seq                 = ctx_.mtl_pipeline_raw("nc_gdp_prefill_seq");
    pso_.gdp_wy_prep_gram                = ctx_.mtl_pipeline_raw("nc_gdp_wy_prep_gram");
    pso_.gdp_prefill_wy_nax              = ctx_.mtl_pipeline_raw("nc_gdp_prefill_wy_nax");
    pso_.gdp_gated_rmsnorm               = ctx_.mtl_pipeline_raw("nc_gdp_gated_rmsnorm");

    pso_.indexer_k_write                 = ctx_.mtl_pipeline_raw("nc_indexer_k_write");
    pso_.indexer_score_pages             = ctx_.mtl_pipeline_raw("nc_indexer_score_pages");
    pso_.indexer_topk_1tg                = ctx_.mtl_pipeline_raw("nc_indexer_topk_1tg");
    pso_.indexer_topk_init               = ctx_.mtl_pipeline_raw("nc_indexer_topk_init");
    pso_.indexer_topk_hist               = ctx_.mtl_pipeline_raw("nc_indexer_topk_hist");
    pso_.indexer_topk_scan               = ctx_.mtl_pipeline_raw("nc_indexer_topk_scan");
    pso_.indexer_topk_collect            = ctx_.mtl_pipeline_raw("nc_indexer_topk_collect");

    pso_.dsa_kv_write_bf16               = ctx_.mtl_pipeline_raw("nc_dsa_kv_write_bf16");
    pso_.dsa_kv_write_q8                 = ctx_.mtl_pipeline_raw("nc_dsa_kv_write_q8");
    pso_.dsa_kv_write_trellis4b_small    = ctx_.mtl_pipeline_raw("nc_dsa_kv_write_trellis4b_small");
    pso_.dsa_kv_write_trellis4b          = ctx_.mtl_pipeline_raw("nc_dsa_kv_write_trellis4b");
    pso_.dsa_sparse_mqa_decode_bf16      = ctx_.mtl_pipeline_raw("nc_dsa_sparse_mqa_decode_bf16");
    pso_.dsa_sparse_mqa_decode_q8        = ctx_.mtl_pipeline_raw("nc_dsa_sparse_mqa_decode_q8");
    pso_.dsa_sparse_mqa_decode_trellis4b = ctx_.mtl_pipeline_raw("nc_dsa_sparse_mqa_decode_trellis4b");
    pso_.dsa_splitkv_reduce              = ctx_.mtl_pipeline_raw("nc_dsa_splitkv_reduce");
    pso_.dsa_splitkv_reduce_trellis4b    = ctx_.mtl_pipeline_raw("nc_dsa_splitkv_reduce_trellis4b");
    pso_.dsa_flash_prefill_bf16          = ctx_.mtl_pipeline_raw("nc_dsa_flash_prefill_bf16");
    pso_.dsa_flash_prefill_q8            = ctx_.mtl_pipeline_raw("nc_dsa_flash_prefill_q8");

    pso_.mtp_concat_norm                 = ctx_.mtl_pipeline_raw("nc_mtp_concat_norm");
    pso_.pixtral_patch_im2col            = ctx_.mtl_pipeline_raw("nc_pixtral_patch_im2col");
    pso_.pixtral_rope2d                  = ctx_.mtl_pipeline_raw("nc_pixtral_rope2d");
    pso_.pixtral_attn                    = ctx_.mtl_pipeline_raw("nc_pixtral_attn");
    pso_.pixtral_swiglu                  = ctx_.mtl_pipeline_raw("nc_pixtral_swiglu");
    pso_.pixtral_patch_merger_gather     = ctx_.mtl_pipeline_raw("nc_pixtral_patch_merger_gather");
    pso_.pixtral_gelu_tanh               = ctx_.mtl_pipeline_raw("nc_pixtral_gelu_tanh");
}

// ============================================================================
// SECTION 1: Embedding, Wide-Residual, Norms & RHT-128
// ============================================================================

void NemoChonkKernelDispatcher::encode_embed(
    void* enc_raw, NcBufferSlice token_ids, NcBufferSlice embed_w,
    NcBufferSlice out_h, uint32_t M, uint32_t hidden, uint32_t vocab_size
) const {
    if (M == 0u) return;
    id<MTLComputeCommandEncoder> enc = require_enc(enc_raw, "encode_embed");
    require_valid(token_ids, "encode_embed.token_ids");
    require_valid(embed_w, "encode_embed.embed_w");
    require_valid(out_h, "encode_embed.out_h");
    NcEmbedArgs args{M, hidden, vocab_size, 0u};
    [enc setComputePipelineState:as_pso(pso_.embed_bf16)];
    [enc setBuffer:as_buf(token_ids.buf) offset:token_ids.offset atIndex:0];
    [enc setBuffer:as_buf(embed_w.buf)   offset:embed_w.offset   atIndex:1];
    [enc setBuffer:as_buf(out_h.buf)     offset:out_h.offset     atIndex:2];
    [enc setBytes:&args length:sizeof(args) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void NemoChonkKernelDispatcher::encode_wide_init(
    void* enc_raw, NcBufferSlice embed, NcBufferSlice streams,
    uint32_t M, uint32_t hidden, uint32_t num_streams
) const {
    if (M == 0u) return;
    id<MTLComputeCommandEncoder> enc = require_enc(enc_raw, "encode_wide_init");
    require_valid(embed, "encode_wide_init.embed");
    require_valid(streams, "encode_wide_init.streams");
    NcWideInitArgs args{M, hidden, num_streams, 0u};
    [enc setComputePipelineState:as_pso(pso_.wide_init)];
    [enc setBuffer:as_buf(embed.buf)   offset:embed.offset   atIndex:0];
    [enc setBuffer:as_buf(streams.buf) offset:streams.offset atIndex:1];
    [enc setBytes:&args length:sizeof(args) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void NemoChonkKernelDispatcher::encode_wide_write_read_rmsnorm(
    void* enc_raw, const NcWideFusedDesc& desc
) const {
    if (desc.M == 0u) return;
    id<MTLComputeCommandEncoder> enc = require_enc(enc_raw, "encode_wide_write_read_rmsnorm");
    require_valid(desc.streams, "wide_fused.streams");
    require_valid(desc.read_logit1, "wide_fused.read_logit1");
    require_valid(desc.norm_w1, "wide_fused.norm_w1");
    if ((desc.hidden & 7u) != 0u) {
        throw std::invalid_argument("encode_wide_write_read_rmsnorm: hidden must be a multiple of 8");
    }
    if ((desc.rht_seed1 != 0u || (desc.has_read2 && desc.rht_seed2 != 0u)) && (desc.hidden & 127u) != 0u) {
        throw std::invalid_argument("encode_wide_write_read_rmsnorm: RHT-128 requires hidden % 128 == 0");
    }
    if (desc.has_write) {
        require_valid(desc.update_in, "wide_fused.update_in");
        require_valid(desc.write_logit, "wide_fused.write_logit");
        require_valid(desc.retention_logit, "wide_fused.retention_logit");
    }
    if (desc.rht_seed1 != 0u) require_valid(desc.out1_rht, "wide_fused.out1_rht");
    if (desc.has_read2) {
        require_valid(desc.read_logit2, "wide_fused.read_logit2");
        require_valid(desc.norm_w2, "wide_fused.norm_w2");
        if (desc.rht_seed2 != 0u) require_valid(desc.out2_rht, "wide_fused.out2_rht");
    }

    uint32_t flags = 0u;
    if (desc.has_write) flags |= 1u;
    if (desc.has_write && desc.extra_update.valid()) flags |= 2u;
    if (desc.out1.valid()) flags |= 4u;
    if (desc.has_read2) flags |= 8u;
    if (desc.has_read2 && desc.out2.valid()) flags |= 16u;

    NcWideFusedArgs args{
        desc.M, desc.hidden, flags, desc.max_forget, desc.eps, desc.rht_seed1, desc.rht_seed2, 0u
    };
    [enc setComputePipelineState:as_pso(pso_.wide_write_read_rmsnorm)];
    [enc setBuffer:as_buf(desc.streams.buf) offset:desc.streams.offset atIndex:0];
    bind_slice_or_fallback(enc, desc.update_in,       desc.streams, 1);
    bind_slice_or_fallback(enc, desc.extra_update,    desc.streams, 2);
    bind_slice_or_fallback(enc, desc.write_logit,     desc.read_logit1, 3);
    bind_slice_or_fallback(enc, desc.retention_logit, desc.read_logit1, 4);
    [enc setBuffer:as_buf(desc.read_logit1.buf) offset:desc.read_logit1.offset atIndex:5];
    [enc setBuffer:as_buf(desc.norm_w1.buf)     offset:desc.norm_w1.offset     atIndex:6];
    bind_slice_or_fallback(enc, desc.out1,            desc.streams, 7);
    bind_slice_or_fallback(enc, desc.out1_rht,        desc.streams, 8);
    bind_slice_or_fallback(enc, desc.read_logit2,     desc.read_logit1, 9);
    bind_slice_or_fallback(enc, desc.norm_w2,         desc.norm_w1, 10);
    bind_slice_or_fallback(enc, desc.out2,            desc.streams, 11);
    bind_slice_or_fallback(enc, desc.out2_rht,        desc.streams, 12);
    [enc setBytes:&args length:sizeof(args) atIndex:13];
    [enc dispatchThreadgroups:MTLSizeMake(desc.M, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void NemoChonkKernelDispatcher::encode_wide_readout_rmsnorm(
    void* enc_raw, NcBufferSlice streams, NcBufferSlice read_logit,
    NcBufferSlice norm_w, NcBufferSlice out_y, NcBufferSlice out_rht,
    uint32_t M, uint32_t hidden, float eps, uint32_t rht_seed, bool write_plain
) const {
    if (M == 0u) return;
    id<MTLComputeCommandEncoder> enc = require_enc(enc_raw, "encode_wide_readout_rmsnorm");
    require_valid(streams, "wide_readout.streams");
    require_valid(read_logit, "wide_readout.read_logit");
    require_valid(norm_w, "wide_readout.norm_w");
    NcNormArgs args{M, hidden, eps, rht_seed, write_plain ? 1u : 0u, 0u, 0u, 0u};
    [enc setComputePipelineState:as_pso(pso_.wide_readout_rmsnorm)];
    [enc setBuffer:as_buf(streams.buf)    offset:streams.offset    atIndex:0];
    [enc setBuffer:as_buf(read_logit.buf) offset:read_logit.offset atIndex:1];
    [enc setBuffer:as_buf(norm_w.buf)     offset:norm_w.offset     atIndex:2];
    bind_slice_or_fallback(enc, out_y,   streams, 3);
    bind_slice_or_fallback(enc, out_rht, streams, 4);
    [enc setBytes:&args length:sizeof(args) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void NemoChonkKernelDispatcher::encode_rmsnorm(
    void* enc_raw, NcBufferSlice x, NcBufferSlice norm_w,
    NcBufferSlice y_out, NcBufferSlice y_rht,
    uint32_t M, uint32_t dim, float eps, uint32_t rht_seed, bool write_plain
) const {
    if (M == 0u) return;
    id<MTLComputeCommandEncoder> enc = require_enc(enc_raw, "encode_rmsnorm");
    require_valid(x, "rmsnorm.x");
    require_valid(norm_w, "rmsnorm.norm_w");
    NcNormArgs args{M, dim, eps, rht_seed, write_plain ? 1u : 0u, 0u, 0u, 0u};
    [enc setComputePipelineState:as_pso(pso_.rmsnorm)];
    [enc setBuffer:as_buf(x.buf)      offset:x.offset      atIndex:0];
    [enc setBuffer:as_buf(norm_w.buf) offset:norm_w.offset atIndex:1];
    bind_slice_or_fallback(enc, y_out, x, 2);
    bind_slice_or_fallback(enc, y_rht, x, 3);
    [enc setBytes:&args length:sizeof(args) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void NemoChonkKernelDispatcher::encode_layernorm(
    void* enc_raw, NcBufferSlice x, NcBufferSlice norm_w, NcBufferSlice norm_b,
    NcBufferSlice y_out, NcBufferSlice y_rht,
    uint32_t M, uint32_t dim, float eps, uint32_t rht_seed, bool write_plain
) const {
    if (M == 0u) return;
    id<MTLComputeCommandEncoder> enc = require_enc(enc_raw, "encode_layernorm");
    require_valid(x, "layernorm.x");
    require_valid(norm_w, "layernorm.norm_w");
    require_valid(norm_b, "layernorm.norm_b");
    NcNormArgs args{M, dim, eps, rht_seed, write_plain ? 1u : 0u, 0u, 0u, 0u};
    [enc setComputePipelineState:as_pso(pso_.layernorm)];
    [enc setBuffer:as_buf(x.buf)      offset:x.offset      atIndex:0];
    [enc setBuffer:as_buf(norm_w.buf) offset:norm_w.offset atIndex:1];
    [enc setBuffer:as_buf(norm_b.buf) offset:norm_b.offset atIndex:2];
    bind_slice_or_fallback(enc, y_out, x, 3);
    bind_slice_or_fallback(enc, y_rht, x, 4);
    [enc setBytes:&args length:sizeof(args) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void NemoChonkKernelDispatcher::encode_rht128(
    void* enc_raw, NcBufferSlice x, NcBufferSlice y, uint32_t M, uint32_t K, uint32_t seed
) const {
    if (M == 0u) return;
    if ((K & 127u) != 0u || K == 0u || seed == 0u) {
        throw std::invalid_argument("encode_rht128: requires K > 0, K % 128 == 0, and non-zero seed");
    }
    id<MTLComputeCommandEncoder> enc = require_enc(enc_raw, "encode_rht128");
    require_valid(x, "rht128.x");
    require_valid(y, "rht128.y");
    const uint32_t num_blocks = K >> 7u;
    const uint32_t tg_x = (num_blocks <= 2u) ? 32u : ((num_blocks <= 4u) ? 64u : 128u);
    const uint32_t blks_per_tg = tg_x >> 4u;
    const uint32_t grid_x = (num_blocks + blks_per_tg - 1u) / blks_per_tg;
    NcRht128Args args{M, K, seed, 0u};
    [enc setComputePipelineState:as_pso(pso_.rht128_transform)];
    [enc setBuffer:as_buf(x.buf) offset:x.offset atIndex:0];
    [enc setBuffer:as_buf(y.buf) offset:y.offset atIndex:1];
    [enc setBytes:&args length:sizeof(args) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(grid_x, M, 1) threadsPerThreadgroup:MTLSizeMake(tg_x, 1, 1)];
}

void NemoChonkKernelDispatcher::encode_add_bf16(
    void* enc_raw, NcBufferSlice a, NcBufferSlice b, NcBufferSlice dst, uint32_t M, uint32_t dim
) const {
    if (M == 0u || dim == 0u) return;
    id<MTLComputeCommandEncoder> enc = require_enc(enc_raw, "encode_add_bf16");
    NcElemArgs args{M, dim, 0.0f, 0u};
    const uint64_t total = uint64_t(M) * uint64_t(dim);
    const uint64_t work = ((dim & 7u) == 0u) ? (total >> 3u) : total;
    [enc setComputePipelineState:as_pso(pso_.add_bf16)];
    [enc setBuffer:as_buf(a.buf)   offset:a.offset   atIndex:0];
    [enc setBuffer:as_buf(b.buf)   offset:b.offset   atIndex:1];
    [enc setBuffer:as_buf(dst.buf) offset:dst.offset atIndex:2];
    [enc setBytes:&args length:sizeof(args) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((work + 255ULL) / 256ULL), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

// ============================================================================
// SECTION 2: Dense Linear Engine, ClampedReLU2 MLP, Sparse A6 Inline & Argmax
// ============================================================================

void NemoChonkKernelDispatcher::encode_linear(
    void* enc_raw, const NcLinearDesc& desc
) const {
    if (desc.M == 0u) return;
    id<MTLComputeCommandEncoder> enc = require_enc(enc_raw, "encode_linear");
    if (desc.weight == nullptr || desc.weight->entry == nullptr || desc.weight->entry->shape.size() != 2u) {
        throw std::invalid_argument("encode_linear: invalid 2D weight tensor");
    }
    require_valid(desc.x, "encode_linear.x");
    require_valid(desc.y, "encode_linear.y");
    const uint32_t N = static_cast<uint32_t>(desc.weight->entry->shape[0]);
    const uint32_t K = static_cast<uint32_t>(desc.weight->entry->shape[1]);
    const DType dt = desc.weight->entry->dtype;

    NcLinearArgs args{
        desc.M, N, K, desc.out_stride, desc.col_offset,
        desc.out_is_f32 ? 1u : 0u, static_cast<uint32_t>(desc.epilogue), 1u
    };
    const NcBufferSlice& epi_s = desc.epi_vec.valid() ? desc.epi_vec : desc.x;
    const NcBufferSlice& aux_s = desc.aux_in.valid() ? desc.aux_in : desc.y;

    switch (dt) {
        case DType::BF16: {
            if (desc.M <= 4u && N <= 512u && K >= 1024u) {
                [enc setComputePipelineState:as_pso(pso_.linear_bf16_gemv_sk_m1)];
                [enc setBuffer:as_buf(desc.x.buf) offset:desc.x.offset atIndex:0];
                [enc setBuffer:as_buf(desc.weight->mtl_buffer_raw) offset:desc.weight->data_offset atIndex:1];
                [enc setBuffer:as_buf(epi_s.buf) offset:epi_s.offset atIndex:2];
                [enc setBuffer:as_buf(aux_s.buf) offset:aux_s.offset atIndex:3];
                [enc setBuffer:as_buf(desc.y.buf) offset:desc.y.offset atIndex:4];
                [enc setBuffer:as_buf(desc.y.buf) offset:desc.y.offset atIndex:5];
                [enc setBytes:&args length:sizeof(args) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else if (desc.M == 1u) {
                [enc setComputePipelineState:as_pso(pso_.linear_bf16_gemv_m1)];
                [enc setBuffer:as_buf(desc.x.buf) offset:desc.x.offset atIndex:0];
                [enc setBuffer:as_buf(desc.weight->mtl_buffer_raw) offset:desc.weight->data_offset atIndex:1];
                [enc setBuffer:as_buf(epi_s.buf) offset:epi_s.offset atIndex:2];
                [enc setBuffer:as_buf(aux_s.buf) offset:aux_s.offset atIndex:3];
                [enc setBuffer:as_buf(desc.y.buf) offset:desc.y.offset atIndex:4];
                [enc setBuffer:as_buf(desc.y.buf) offset:desc.y.offset atIndex:5];
                [enc setBytes:&args length:sizeof(args) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake((N + 7u) / 8u, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else if (desc.M <= 4u) {
                [enc setComputePipelineState:as_pso(pso_.linear_bf16_gemv_m4)];
                [enc setBuffer:as_buf(desc.x.buf) offset:desc.x.offset atIndex:0];
                [enc setBuffer:as_buf(desc.weight->mtl_buffer_raw) offset:desc.weight->data_offset atIndex:1];
                [enc setBuffer:as_buf(epi_s.buf) offset:epi_s.offset atIndex:2];
                [enc setBuffer:as_buf(aux_s.buf) offset:aux_s.offset atIndex:3];
                [enc setBuffer:as_buf(desc.y.buf) offset:desc.y.offset atIndex:4];
                [enc setBuffer:as_buf(desc.y.buf) offset:desc.y.offset atIndex:5];
                [enc setBytes:&args length:sizeof(args) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake((N + 7u) / 8u, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                const bool use_m64 = (desc.M >= 48u);
                const uint32_t bm = use_m64 ? 64u : 32u;
                [enc setComputePipelineState:as_pso(use_m64 ? pso_.linear_bf16_nax_m64 : pso_.linear_bf16_nax_m32)];
                [enc setBuffer:as_buf(desc.x.buf) offset:desc.x.offset atIndex:0];
                [enc setBuffer:as_buf(desc.weight->mtl_buffer_raw) offset:desc.weight->data_offset atIndex:1];
                [enc setBuffer:as_buf(epi_s.buf) offset:epi_s.offset atIndex:2];
                [enc setBuffer:as_buf(aux_s.buf) offset:aux_s.offset atIndex:3];
                [enc setBuffer:as_buf(desc.y.buf) offset:desc.y.offset atIndex:4];
                [enc setBuffer:as_buf(desc.y.buf) offset:desc.y.offset atIndex:5];
                [enc setBytes:&args length:sizeof(args) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (desc.M + bm - 1u) / bm, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            return;
        }
        case DType::RHT128_LM5_G128: {
            if ((K & 127u) != 0u) throw std::invalid_argument("encode_linear: LM5 requires K % 128 == 0");
            if (desc.M <= 4u && N <= 768u && K >= 1024u) {
                [enc setComputePipelineState:as_pso(pso_.linear_lm5_gemv_sk_m1)];
                [enc setBuffer:as_buf(desc.x.buf) offset:desc.x.offset atIndex:0];
                [enc setBuffer:as_buf(desc.weight->mtl_buffer_raw) offset:desc.weight->data_offset atIndex:1];
                [enc setBuffer:as_buf(desc.weight->mtl_buffer_raw) offset:desc.weight->sb_offset atIndex:2];
                [enc setBuffer:as_buf(epi_s.buf) offset:epi_s.offset atIndex:3];
                [enc setBuffer:as_buf(aux_s.buf) offset:aux_s.offset atIndex:4];
                [enc setBuffer:as_buf(desc.y.buf) offset:desc.y.offset atIndex:5];
                [enc setBuffer:as_buf(desc.y.buf) offset:desc.y.offset atIndex:6];
                [enc setBytes:&args length:sizeof(args) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(96, 1, 1)];
            } else if (desc.M == 1u) {
                const bool use_nr1 = (N <= 4096u);
                [enc setComputePipelineState:as_pso(use_nr1 ? pso_.linear_lm5_gemv_nr1_m1 : pso_.linear_lm5_gemv_m1)];
                [enc setBuffer:as_buf(desc.x.buf) offset:desc.x.offset atIndex:0];
                [enc setBuffer:as_buf(desc.weight->mtl_buffer_raw) offset:desc.weight->data_offset atIndex:1];
                [enc setBuffer:as_buf(desc.weight->mtl_buffer_raw) offset:desc.weight->sb_offset atIndex:2];
                [enc setBuffer:as_buf(epi_s.buf) offset:epi_s.offset atIndex:3];
                [enc setBuffer:as_buf(aux_s.buf) offset:aux_s.offset atIndex:4];
                [enc setBuffer:as_buf(desc.y.buf) offset:desc.y.offset atIndex:5];
                [enc setBuffer:as_buf(desc.y.buf) offset:desc.y.offset atIndex:6];
                [enc setBytes:&args length:sizeof(args) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(use_nr1 ? ((N + 3u) / 4u) : ((N + 7u) / 8u), 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else if (desc.M <= 4u) {
                [enc setComputePipelineState:as_pso(pso_.linear_lm5_gemv_m4)];
                [enc setBuffer:as_buf(desc.x.buf) offset:desc.x.offset atIndex:0];
                [enc setBuffer:as_buf(desc.weight->mtl_buffer_raw) offset:desc.weight->data_offset atIndex:1];
                [enc setBuffer:as_buf(desc.weight->mtl_buffer_raw) offset:desc.weight->sb_offset atIndex:2];
                [enc setBuffer:as_buf(epi_s.buf) offset:epi_s.offset atIndex:3];
                [enc setBuffer:as_buf(aux_s.buf) offset:aux_s.offset atIndex:4];
                [enc setBuffer:as_buf(desc.y.buf) offset:desc.y.offset atIndex:5];
                [enc setBuffer:as_buf(desc.y.buf) offset:desc.y.offset atIndex:6];
                [enc setBytes:&args length:sizeof(args) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake((N + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                const bool use_m64 = (desc.M >= 48u);
                const uint32_t bm = use_m64 ? 64u : 32u;
                [enc setComputePipelineState:as_pso(use_m64 ? pso_.linear_lm5_nax_m64 : pso_.linear_lm5_nax_m32)];
                [enc setBuffer:as_buf(desc.x.buf) offset:desc.x.offset atIndex:0];
                [enc setBuffer:as_buf(desc.weight->mtl_buffer_raw) offset:desc.weight->data_offset atIndex:1];
                [enc setBuffer:as_buf(desc.weight->mtl_buffer_raw) offset:desc.weight->sb_offset atIndex:2];
                [enc setBuffer:as_buf(epi_s.buf) offset:epi_s.offset atIndex:3];
                [enc setBuffer:as_buf(aux_s.buf) offset:aux_s.offset atIndex:4];
                [enc setBuffer:as_buf(desc.y.buf) offset:desc.y.offset atIndex:5];
                [enc setBuffer:as_buf(desc.y.buf) offset:desc.y.offset atIndex:6];
                [enc setBytes:&args length:sizeof(args) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (desc.M + bm - 1u) / bm, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            return;
        }
        case DType::AFFINE6_G64: {
            if ((K & 63u) != 0u) throw std::invalid_argument("encode_linear: AFFINE6_G64 requires K % 64 == 0");
            if (desc.M <= 4u && N <= 512u && K >= 1024u) {
                [enc setComputePipelineState:as_pso(pso_.linear_a6_gemv_sk_m1)];
                [enc setBuffer:as_buf(desc.x.buf) offset:desc.x.offset atIndex:0];
                [enc setBuffer:as_buf(desc.weight->mtl_buffer_raw) offset:desc.weight->data_offset atIndex:1];
                [enc setBuffer:as_buf(desc.weight->mtl_buffer_raw) offset:desc.weight->sb_offset atIndex:2];
                [enc setBuffer:as_buf(epi_s.buf) offset:epi_s.offset atIndex:3];
                [enc setBuffer:as_buf(aux_s.buf) offset:aux_s.offset atIndex:4];
                [enc setBuffer:as_buf(desc.y.buf) offset:desc.y.offset atIndex:5];
                [enc setBuffer:as_buf(desc.y.buf) offset:desc.y.offset atIndex:6];
                [enc setBytes:&args length:sizeof(args) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(96, 1, 1)];
            } else if (desc.M == 1u) {
                [enc setComputePipelineState:as_pso(pso_.linear_a6_gemv_m1)];
                [enc setBuffer:as_buf(desc.x.buf) offset:desc.x.offset atIndex:0];
                [enc setBuffer:as_buf(desc.weight->mtl_buffer_raw) offset:desc.weight->data_offset atIndex:1];
                [enc setBuffer:as_buf(desc.weight->mtl_buffer_raw) offset:desc.weight->sb_offset atIndex:2];
                [enc setBuffer:as_buf(epi_s.buf) offset:epi_s.offset atIndex:3];
                [enc setBuffer:as_buf(aux_s.buf) offset:aux_s.offset atIndex:4];
                [enc setBuffer:as_buf(desc.y.buf) offset:desc.y.offset atIndex:5];
                [enc setBuffer:as_buf(desc.y.buf) offset:desc.y.offset atIndex:6];
                [enc setBytes:&args length:sizeof(args) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake((N + 3u) / 4u, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else if (desc.M <= 4u) {
                [enc setComputePipelineState:as_pso(pso_.linear_a6_gemv_m4)];
                [enc setBuffer:as_buf(desc.x.buf) offset:desc.x.offset atIndex:0];
                [enc setBuffer:as_buf(desc.weight->mtl_buffer_raw) offset:desc.weight->data_offset atIndex:1];
                [enc setBuffer:as_buf(desc.weight->mtl_buffer_raw) offset:desc.weight->sb_offset atIndex:2];
                [enc setBuffer:as_buf(epi_s.buf) offset:epi_s.offset atIndex:3];
                [enc setBuffer:as_buf(aux_s.buf) offset:aux_s.offset atIndex:4];
                [enc setBuffer:as_buf(desc.y.buf) offset:desc.y.offset atIndex:5];
                [enc setBuffer:as_buf(desc.y.buf) offset:desc.y.offset atIndex:6];
                [enc setBytes:&args length:sizeof(args) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake((N + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                const bool use_m64 = (desc.M >= 48u);
                const uint32_t bm = use_m64 ? 64u : 32u;
                [enc setComputePipelineState:as_pso(use_m64 ? pso_.linear_a6_nax_m64 : pso_.linear_a6_nax_m32)];
                [enc setBuffer:as_buf(desc.x.buf) offset:desc.x.offset atIndex:0];
                [enc setBuffer:as_buf(desc.weight->mtl_buffer_raw) offset:desc.weight->data_offset atIndex:1];
                [enc setBuffer:as_buf(desc.weight->mtl_buffer_raw) offset:desc.weight->sb_offset atIndex:2];
                [enc setBuffer:as_buf(epi_s.buf) offset:epi_s.offset atIndex:3];
                [enc setBuffer:as_buf(aux_s.buf) offset:aux_s.offset atIndex:4];
                [enc setBuffer:as_buf(desc.y.buf) offset:desc.y.offset atIndex:5];
                [enc setBuffer:as_buf(desc.y.buf) offset:desc.y.offset atIndex:6];
                [enc setBytes:&args length:sizeof(args) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (desc.M + bm - 1u) / bm, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            return;
        }
        case DType::AFFINE8_G64: {
            if ((K & 63u) != 0u) throw std::invalid_argument("encode_linear: AFFINE8_G64 requires K % 64 == 0");
            if (desc.M == 1u) {
                [enc setComputePipelineState:as_pso(pso_.linear_a8_gemv_m1)];
            } else if (desc.M <= 4u) {
                [enc setComputePipelineState:as_pso(pso_.linear_a8_gemv_m4)];
            } else {
                [enc setComputePipelineState:as_pso(pso_.linear_a8_nax_m32)];
            }
            [enc setBuffer:as_buf(desc.x.buf) offset:desc.x.offset atIndex:0];
            [enc setBuffer:as_buf(desc.weight->mtl_buffer_raw) offset:desc.weight->data_offset atIndex:1];
            [enc setBuffer:as_buf(desc.weight->mtl_buffer_raw) offset:desc.weight->sb_offset atIndex:2];
            [enc setBuffer:as_buf(epi_s.buf) offset:epi_s.offset atIndex:3];
            [enc setBuffer:as_buf(aux_s.buf) offset:aux_s.offset atIndex:4];
            [enc setBuffer:as_buf(desc.y.buf) offset:desc.y.offset atIndex:5];
            [enc setBuffer:as_buf(desc.y.buf) offset:desc.y.offset atIndex:6];
            [enc setBytes:&args length:sizeof(args) atIndex:7];
            if (desc.M <= 4u) {
                [enc dispatchThreadgroups:MTLSizeMake((N + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (desc.M + 31u) / 32u, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            return;
        }
        case DType::AFFINE4_G64: {
            if ((K & 63u) != 0u) throw std::invalid_argument("encode_linear: AFFINE4_G64 requires K % 64 == 0");
            const bool use_m1 = (desc.M == 1u);
            [enc setComputePipelineState:as_pso(use_m1 ? pso_.linear_a4_gemv_m1 : pso_.linear_a4_nax_m32)];
            [enc setBuffer:as_buf(desc.x.buf) offset:desc.x.offset atIndex:0];
            [enc setBuffer:as_buf(desc.weight->mtl_buffer_raw) offset:desc.weight->data_offset atIndex:1];
            [enc setBuffer:as_buf(desc.weight->mtl_buffer_raw) offset:desc.weight->sb_offset atIndex:2];
            [enc setBuffer:as_buf(epi_s.buf) offset:epi_s.offset atIndex:3];
            [enc setBuffer:as_buf(aux_s.buf) offset:aux_s.offset atIndex:4];
            [enc setBuffer:as_buf(desc.y.buf) offset:desc.y.offset atIndex:5];
            [enc setBuffer:as_buf(desc.y.buf) offset:desc.y.offset atIndex:6];
            [enc setBytes:&args length:sizeof(args) atIndex:7];
            if (use_m1) {
                [enc dispatchThreadgroups:MTLSizeMake((N + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (desc.M + 31u) / 32u, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            return;
        }
        case DType::AFFINE6_G64_T_INLINE: {
            if ((N & 255u) != 0u || (K & 63u) != 0u) {
                throw std::invalid_argument("encode_linear: AFFINE6_G64_T_INLINE requires N % 256 == 0 and K % 64 == 0");
            }
            if (desc.M <= 4u) {
                [enc setComputePipelineState:as_pso(pso_.linear_a6_inline_gemv_m4)];
                [enc setBuffer:as_buf(desc.x.buf) offset:desc.x.offset atIndex:0];
                [enc setBuffer:as_buf(desc.weight->mtl_buffer_raw) offset:desc.weight->data_offset atIndex:1];
                [enc setBuffer:as_buf(epi_s.buf) offset:epi_s.offset atIndex:2];
                [enc setBuffer:as_buf(aux_s.buf) offset:aux_s.offset atIndex:3];
                [enc setBuffer:as_buf(desc.y.buf) offset:desc.y.offset atIndex:4];
                [enc setBuffer:as_buf(desc.y.buf) offset:desc.y.offset atIndex:5];
                [enc setBytes:&args length:sizeof(args) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(N / 64u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                const bool use_m64 = (desc.M >= 48u);
                const uint32_t bm = use_m64 ? 64u : 32u;
                [enc setComputePipelineState:as_pso(use_m64 ? pso_.linear_a6_inline_nax_m64 : pso_.linear_a6_inline_nax_m32)];
                [enc setBuffer:as_buf(desc.x.buf) offset:desc.x.offset atIndex:0];
                [enc setBuffer:as_buf(desc.weight->mtl_buffer_raw) offset:desc.weight->data_offset atIndex:1];
                [enc setBuffer:as_buf(epi_s.buf) offset:epi_s.offset atIndex:2];
                [enc setBuffer:as_buf(aux_s.buf) offset:aux_s.offset atIndex:3];
                [enc setBuffer:as_buf(desc.y.buf) offset:desc.y.offset atIndex:4];
                [enc setBuffer:as_buf(desc.y.buf) offset:desc.y.offset atIndex:5];
                [enc setBytes:&args length:sizeof(args) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(N / 64u, (desc.M + bm - 1u) / bm, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            return;
        }
        case DType::MXFP4_G32:
        case DType::MXFP4_G32_T: {
            if ((K & 63u) != 0u || (dt == DType::MXFP4_G32_T && (N & 31u) != 0u)) {
                throw std::invalid_argument("encode_linear: MXFP4 NAX requires K % 64 == 0 (and N % 32 == 0 for MXFP4_G32_T)");
            }
            [enc setComputePipelineState:as_pso(dt == DType::MXFP4_G32 ? pso_.mxfp4_linear_nax : pso_.mxfp4_t_linear_nax)];
            [enc setBuffer:as_buf(desc.x.buf) offset:desc.x.offset atIndex:0];
            [enc setBuffer:as_buf(desc.weight->mtl_buffer_raw) offset:desc.weight->data_offset atIndex:1];
            [enc setBuffer:as_buf(desc.weight->mtl_buffer_raw) offset:desc.weight->sb_offset atIndex:2];
            [enc setBuffer:as_buf(epi_s.buf) offset:epi_s.offset atIndex:3];
            [enc setBuffer:as_buf(aux_s.buf) offset:aux_s.offset atIndex:4];
            [enc setBuffer:as_buf(desc.y.buf) offset:desc.y.offset atIndex:5];
            [enc setBuffer:as_buf(desc.y.buf) offset:desc.y.offset atIndex:6];
            [enc setBytes:&args length:sizeof(args) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (desc.M + 31u) / 32u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }
        default:
            throw std::invalid_argument("encode_linear: unsupported dtype " + std::string(dtype_name(dt)));
    }
}

void NemoChonkKernelDispatcher::encode_clamped_relu2_mlp(
    void* enc_raw, NcBufferSlice x, NcBufferSlice y, uint32_t M, uint32_t dim, float clamp_scale
) const {
    if (M == 0u || dim == 0u) return;
    id<MTLComputeCommandEncoder> enc = require_enc(enc_raw, "encode_clamped_relu2_mlp");
    NcElemArgs args{M, dim, clamp_scale, 0u};
    const uint64_t total = uint64_t(M) * uint64_t(dim);
    const uint64_t work = ((dim & 7u) == 0u) ? (total >> 3u) : total;
    [enc setComputePipelineState:as_pso(pso_.clamped_relu2_mlp_bf16)];
    [enc setBuffer:as_buf(x.buf) offset:x.offset atIndex:0];
    [enc setBuffer:as_buf(y.buf) offset:y.offset atIndex:1];
    [enc setBytes:&args length:sizeof(args) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((work + 255ULL) / 256ULL), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void NemoChonkKernelDispatcher::encode_clamped_relu2_mlp_compact(
    void* enc_raw, NcBufferSlice x, NcBufferSlice dense_out,
    NcBufferSlice active_idx, NcBufferSlice active_val, NcBufferSlice nnz_out,
    uint32_t M, uint32_t K, bool write_dense, float clamp_scale
) const {
    if (M == 0u || M > 4u || (K & 7u) != 0u) {
        throw std::invalid_argument("encode_clamped_relu2_mlp_compact: requires 1 <= M <= 4 and K % 8 == 0");
    }
    id<MTLComputeCommandEncoder> enc = require_enc(enc_raw, "encode_clamped_relu2_mlp_compact");
    NcClampCompactArgs args{M, K, write_dense ? 1u : 0u, clamp_scale};
    [enc setComputePipelineState:as_pso(pso_.clamped_relu2_mlp_compact)];
    [enc setBuffer:as_buf(x.buf) offset:x.offset atIndex:0];
    bind_slice_or_fallback(enc, dense_out, x, 1);
    [enc setBuffer:as_buf(active_idx.buf) offset:active_idx.offset atIndex:2];
    [enc setBuffer:as_buf(active_val.buf) offset:active_val.offset atIndex:3];
    [enc setBuffer:as_buf(active_val.buf) offset:active_val.offset atIndex:4];
    [enc setBuffer:as_buf(nnz_out.buf)    offset:nnz_out.offset    atIndex:5];
    [enc setBytes:&args length:sizeof(args) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
}

void NemoChonkKernelDispatcher::encode_linear_a6_inline_sparse(
    void* enc_raw, const NcSparseA6InlineDesc& desc
) const {
    if (desc.M == 0u) return;
    if (desc.M > 4u || desc.weight == nullptr || desc.weight->entry == nullptr ||
        desc.weight->entry->dtype != DType::AFFINE6_G64_T_INLINE) {
        throw std::invalid_argument("encode_linear_a6_inline_sparse: requires 1 <= M <= 4 and AFFINE6_G64_T_INLINE weight");
    }
    id<MTLComputeCommandEncoder> enc = require_enc(enc_raw, "encode_linear_a6_inline_sparse");
    const uint32_t N = static_cast<uint32_t>(desc.weight->entry->shape[0]);
    const uint32_t K = static_cast<uint32_t>(desc.weight->entry->shape[1]);
    const uint32_t splits = std::max(1u, desc.num_splits);
    NcLinearArgs args{
        desc.M, N, K, desc.out_stride, desc.col_offset,
        desc.out_is_f32 ? 1u : 0u, static_cast<uint32_t>(desc.epilogue), splits
    };
    const NcBufferSlice& epi_s = desc.epi_vec.valid() ? desc.epi_vec : desc.y;
    const NcBufferSlice& aux_s = desc.aux_in.valid() ? desc.aux_in : desc.y;

    if (desc.M == 1u) {
        [enc setComputePipelineState:as_pso(pso_.linear_a6_inline_sparse_m1)];
        [enc setBuffer:as_buf(desc.active_idx.buf) offset:desc.active_idx.offset atIndex:0];
        [enc setBuffer:as_buf(desc.active_val.buf) offset:desc.active_val.offset atIndex:1];
        [enc setBuffer:as_buf(desc.nnz_buf.buf)    offset:desc.nnz_buf.offset    atIndex:2];
        [enc setBuffer:as_buf(desc.weight->mtl_buffer_raw) offset:desc.weight->data_offset atIndex:3];
        [enc setBuffer:as_buf(epi_s.buf) offset:epi_s.offset atIndex:4];
        [enc setBuffer:as_buf(aux_s.buf) offset:aux_s.offset atIndex:5];
        [enc setBuffer:as_buf(desc.y.buf) offset:desc.y.offset atIndex:6];
        [enc setBuffer:as_buf(desc.y.buf) offset:desc.y.offset atIndex:7];
        [enc setBytes:&args length:sizeof(args) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(N / 128u, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
    } else {
        require_valid(desc.partials_f32, "sparse_a6_inline.partials_f32");
        [enc setComputePipelineState:as_pso(pso_.linear_a6_inline_sparse_m4_part)];
        [enc setBuffer:as_buf(desc.active_idx.buf)   offset:desc.active_idx.offset   atIndex:0];
        [enc setBuffer:as_buf(desc.active_val.buf)   offset:desc.active_val.offset   atIndex:1];
        [enc setBuffer:as_buf(desc.nnz_buf.buf)      offset:desc.nnz_buf.offset      atIndex:2];
        [enc setBuffer:as_buf(desc.weight->mtl_buffer_raw) offset:desc.weight->data_offset atIndex:3];
        [enc setBuffer:as_buf(desc.partials_f32.buf) offset:desc.partials_f32.offset atIndex:4];
        [enc setBytes:&args length:sizeof(args) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(N / 64u, splits, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        [enc setComputePipelineState:as_pso(pso_.linear_a6_inline_sparse_m4_reduce)];
        [enc setBuffer:as_buf(desc.partials_f32.buf) offset:desc.partials_f32.offset atIndex:0];
        [enc setBuffer:as_buf(epi_s.buf) offset:epi_s.offset atIndex:1];
        [enc setBuffer:as_buf(aux_s.buf) offset:aux_s.offset atIndex:2];
        [enc setBuffer:as_buf(desc.y.buf) offset:desc.y.offset atIndex:3];
        [enc setBuffer:as_buf(desc.y.buf) offset:desc.y.offset atIndex:4];
        [enc setBytes:&args length:sizeof(args) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((N + 255u) / 256u, desc.M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
}

void NemoChonkKernelDispatcher::encode_linear_a6_inline_sk_part(
    void* enc_raw, const NcLinearDesc& desc, NcBufferSlice partials_f32, uint32_t num_splits
) const {
    if (desc.M == 0u) return;
    if (desc.M > 4u || desc.weight == nullptr || desc.weight->entry == nullptr ||
        desc.weight->entry->dtype != DType::AFFINE6_G64_T_INLINE) {
        throw std::invalid_argument("encode_linear_a6_inline_sk_part: requires 1 <= M <= 4 and AFFINE6_G64_T_INLINE weight");
    }
    id<MTLComputeCommandEncoder> enc = require_enc(enc_raw, "encode_linear_a6_inline_sk_part");
    require_valid(desc.x, "a6_inline_sk.x");
    require_valid(partials_f32, "a6_inline_sk.partials_f32");
    const uint32_t N = static_cast<uint32_t>(desc.weight->entry->shape[0]);
    const uint32_t K = static_cast<uint32_t>(desc.weight->entry->shape[1]);
    const uint32_t splits = std::max(1u, num_splits);
    NcLinearArgs args{
        desc.M, N, K, desc.out_stride, desc.col_offset,
        desc.out_is_f32 ? 1u : 0u, static_cast<uint32_t>(desc.epilogue), splits
    };
    [enc setComputePipelineState:as_pso(pso_.linear_a6_inline_sk_m4_part)];
    [enc setBuffer:as_buf(desc.x.buf) offset:desc.x.offset atIndex:0];
    [enc setBuffer:as_buf(desc.weight->mtl_buffer_raw) offset:desc.weight->data_offset atIndex:1];
    [enc setBuffer:as_buf(partials_f32.buf) offset:partials_f32.offset atIndex:2];
    [enc setBytes:&args length:sizeof(args) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(N / 256u, splits, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void NemoChonkKernelDispatcher::encode_linear_a6_inline_sk_reduce(
    void* enc_raw, const NcLinearDesc& desc, NcBufferSlice partials_f32, uint32_t num_splits
) const {
    if (desc.M == 0u) return;
    id<MTLComputeCommandEncoder> enc = require_enc(enc_raw, "encode_linear_a6_inline_sk_reduce");
    require_valid(desc.y, "a6_inline_sk.y");
    require_valid(partials_f32, "a6_inline_sk.partials_f32");
    const uint32_t N = static_cast<uint32_t>(desc.weight->entry->shape[0]);
    const uint32_t K = static_cast<uint32_t>(desc.weight->entry->shape[1]);
    const uint32_t splits = std::max(1u, num_splits);
    NcLinearArgs args{
        desc.M, N, K, desc.out_stride, desc.col_offset,
        desc.out_is_f32 ? 1u : 0u, static_cast<uint32_t>(desc.epilogue), splits
    };
    const NcBufferSlice& epi_s = desc.epi_vec.valid() ? desc.epi_vec : desc.y;
    const NcBufferSlice& aux_s = desc.aux_in.valid() ? desc.aux_in : desc.y;

    [enc setComputePipelineState:as_pso(pso_.linear_a6_inline_sparse_m4_reduce)];
    [enc setBuffer:as_buf(partials_f32.buf) offset:partials_f32.offset atIndex:0];
    [enc setBuffer:as_buf(epi_s.buf) offset:epi_s.offset atIndex:1];
    [enc setBuffer:as_buf(aux_s.buf) offset:aux_s.offset atIndex:2];
    [enc setBuffer:as_buf(desc.y.buf) offset:desc.y.offset atIndex:3];
    [enc setBuffer:as_buf(desc.y.buf) offset:desc.y.offset atIndex:4];
    [enc setBytes:&args length:sizeof(args) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake((N + 255u) / 256u, desc.M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void NemoChonkKernelDispatcher::encode_linear_a6_inline_sk(
    void* enc_raw, const NcLinearDesc& desc, NcBufferSlice partials_f32, uint32_t num_splits
) const {
    if (desc.M == 0u) return;
    id<MTLComputeCommandEncoder> enc = require_enc(enc_raw, "encode_linear_a6_inline_sk");
    encode_linear_a6_inline_sk_part(enc_raw, desc, partials_f32, num_splits);
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    encode_linear_a6_inline_sk_reduce(enc_raw, desc, partials_f32, num_splits);
}

void NemoChonkKernelDispatcher::encode_lm_head_a6_argmax_m1(
    void* enc_raw, NcBufferSlice x, const LoadedTensor& lm_head_w,
    NcBufferSlice partials, NcBufferSlice out_id, NcBufferSlice out_val
) const {
    id<MTLComputeCommandEncoder> enc = require_enc(enc_raw, "encode_lm_head_a6_argmax_m1");
    const uint32_t N = static_cast<uint32_t>(lm_head_w.entry->shape[0]);
    const uint32_t K = static_cast<uint32_t>(lm_head_w.entry->shape[1]);
    const uint32_t num_tgs = (N + 63u) / 64u;
    NcLinearArgs largs{1u, N, K, N, 0u, 1u, 0u, 1u};
    [enc setComputePipelineState:as_pso(pso_.lm_head_a6_argmax_stage1_m1)];
    [enc setBuffer:as_buf(x.buf) offset:x.offset atIndex:0];
    [enc setBuffer:as_buf(lm_head_w.mtl_buffer_raw) offset:lm_head_w.data_offset atIndex:1];
    [enc setBuffer:as_buf(lm_head_w.mtl_buffer_raw) offset:lm_head_w.sb_offset atIndex:2];
    [enc setBuffer:as_buf(partials.buf) offset:partials.offset atIndex:3];
    [enc setBytes:&largs length:sizeof(largs) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(num_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    NcArgmaxArgs aargs{1u, N, num_tgs, out_val.valid() ? 1u : 0u};
    [enc setComputePipelineState:as_pso(pso_.argmax_f32_stage2)];
    [enc setBuffer:as_buf(partials.buf) offset:partials.offset atIndex:0];
    [enc setBuffer:as_buf(out_id.buf)   offset:out_id.offset   atIndex:1];
    bind_slice_or_fallback(enc, out_val, out_id, 2);
    [enc setBytes:&aargs length:sizeof(aargs) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void NemoChonkKernelDispatcher::encode_lm_head_a6_argmax_m4(
    void* enc_raw, NcBufferSlice x, const LoadedTensor& lm_head_w,
    NcBufferSlice partials, NcBufferSlice out_ids, NcBufferSlice out_vals, uint32_t M
) const {
    if (M == 0u) return;
    if (M == 1u) {
        encode_lm_head_a6_argmax_m1(enc_raw, x, lm_head_w, partials, out_ids, out_vals);
        return;
    }
    if (M > 4u) throw std::invalid_argument("encode_lm_head_a6_argmax_m4: M must be in [1, 4]");
    id<MTLComputeCommandEncoder> enc = require_enc(enc_raw, "encode_lm_head_a6_argmax_m4");
    const uint32_t N = static_cast<uint32_t>(lm_head_w.entry->shape[0]);
    const uint32_t K = static_cast<uint32_t>(lm_head_w.entry->shape[1]);
    const uint32_t num_tgs = (N + 63u) / 64u;
    NcLinearArgs largs{M, N, K, N, 0u, 1u, 0u, 1u};
    [enc setComputePipelineState:as_pso(pso_.lm_head_a6_argmax_stage1_m4)];
    [enc setBuffer:as_buf(x.buf) offset:x.offset atIndex:0];
    [enc setBuffer:as_buf(lm_head_w.mtl_buffer_raw) offset:lm_head_w.data_offset atIndex:1];
    [enc setBuffer:as_buf(lm_head_w.mtl_buffer_raw) offset:lm_head_w.sb_offset atIndex:2];
    [enc setBuffer:as_buf(partials.buf) offset:partials.offset atIndex:3];
    [enc setBytes:&largs length:sizeof(largs) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(num_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    NcArgmaxArgs aargs{M, N, num_tgs, out_vals.valid() ? 1u : 0u};
    [enc setComputePipelineState:as_pso(pso_.argmax_f32_stage2)];
    [enc setBuffer:as_buf(partials.buf) offset:partials.offset atIndex:0];
    [enc setBuffer:as_buf(out_ids.buf)  offset:out_ids.offset  atIndex:1];
    bind_slice_or_fallback(enc, out_vals, out_ids, 2);
    [enc setBytes:&aargs length:sizeof(aargs) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void NemoChonkKernelDispatcher::encode_argmax_f32(
    void* enc_raw, NcBufferSlice logits_f32, NcBufferSlice out_ids,
    NcBufferSlice out_vals, NcBufferSlice partials_scratch,
    uint32_t M, uint32_t vocab_size
) const {
    if (M == 0u || vocab_size == 0u) return;
    id<MTLComputeCommandEncoder> enc = require_enc(enc_raw, "encode_argmax_f32");
    if (partials_scratch.valid() && M <= 8u && vocab_size >= 4096u) {
        const uint32_t num_tgs_x = 128u;
        NcArgmaxArgs aargs{M, vocab_size, num_tgs_x, out_vals.valid() ? 1u : 0u};
        [enc setComputePipelineState:as_pso(pso_.argmax_f32_stage1)];
        [enc setBuffer:as_buf(logits_f32.buf)       offset:logits_f32.offset       atIndex:0];
        [enc setBuffer:as_buf(partials_scratch.buf) offset:partials_scratch.offset atIndex:1];
        [enc setBytes:&aargs length:sizeof(aargs) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(num_tgs_x, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        [enc setComputePipelineState:as_pso(pso_.argmax_f32_stage2)];
        [enc setBuffer:as_buf(partials_scratch.buf) offset:partials_scratch.offset atIndex:0];
        [enc setBuffer:as_buf(out_ids.buf)          offset:out_ids.offset          atIndex:1];
        bind_slice_or_fallback(enc, out_vals, out_ids, 2);
        [enc setBytes:&aargs length:sizeof(aargs) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else {
        NcArgmaxArgs aargs{M, vocab_size, 1u, out_vals.valid() ? 1u : 0u};
        [enc setComputePipelineState:as_pso(pso_.argmax_f32)];
        [enc setBuffer:as_buf(logits_f32.buf) offset:logits_f32.offset atIndex:0];
        [enc setBuffer:as_buf(out_ids.buf)    offset:out_ids.offset    atIndex:1];
        bind_slice_or_fallback(enc, out_vals, out_ids, 2);
        [enc setBytes:&aargs length:sizeof(aargs) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
    }
}

// ============================================================================
// SECTION 3: Shortcut Latent MXFP4 MoE
// ============================================================================

void NemoChonkKernelDispatcher::encode_moe_router_topk_from_logits(
    void* enc_raw, NcBufferSlice logits_f32, NcBufferSlice router_biases,
    NcBufferSlice topk_ids, NcBufferSlice topk_weights, NcBufferSlice nnz_to_zero,
    uint32_t M, uint32_t num_experts, uint32_t top_k, float routed_scale, bool bias_in_logit
) const {
    if (M == 0u) return;
    id<MTLComputeCommandEncoder> enc = require_enc(enc_raw, "encode_moe_router_topk_from_logits");
    NcMoeRouterArgs args{
        M, num_experts, top_k, bias_in_logit ? 1u : 0u, routed_scale,
        nnz_to_zero.valid() ? 1u : 0u, 0u, 0u
    };
    [enc setComputePipelineState:as_pso(pso_.moe_router_topk_from_logits)];
    [enc setBuffer:as_buf(logits_f32.buf)    offset:logits_f32.offset    atIndex:0];
    [enc setBuffer:as_buf(router_biases.buf) offset:router_biases.offset atIndex:1];
    [enc setBuffer:as_buf(topk_ids.buf)      offset:topk_ids.offset      atIndex:2];
    [enc setBuffer:as_buf(topk_weights.buf)  offset:topk_weights.offset  atIndex:3];
    bind_slice_or_fallback(enc, nnz_to_zero, topk_ids, 4);
    [enc setBytes:&args length:sizeof(args) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void NemoChonkKernelDispatcher::encode_moe_router_topk(
    void* enc_raw, NcBufferSlice shortcut_in, const LoadedTensor& gate_w,
    NcBufferSlice router_biases, NcBufferSlice logits_scratch,
    NcBufferSlice topk_ids, NcBufferSlice topk_weights, NcBufferSlice nnz_to_zero,
    uint32_t M, uint32_t num_experts, uint32_t top_k, float routed_scale, bool bias_in_logit
) const {
    if (M == 0u) return;
    id<MTLComputeCommandEncoder> enc = require_enc(enc_raw, "encode_moe_router_topk");
    NcLinearDesc ld{};
    ld.x = shortcut_in;
    ld.weight = &gate_w;
    ld.y = logits_scratch;
    ld.M = M;
    ld.out_is_f32 = true;
    encode_linear(enc_raw, ld);
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    encode_moe_router_topk_from_logits(
        enc_raw, logits_scratch, router_biases, topk_ids, topk_weights,
        nnz_to_zero, M, num_experts, top_k, routed_scale, bias_in_logit);
}

void NemoChonkKernelDispatcher::encode_mxfp4_moe(
    void* enc_raw, const NcMxfp4MoeDesc& desc
) const {
    if (desc.M == 0u) return;
    id<MTLComputeCommandEncoder> enc = require_enc(enc_raw, "encode_mxfp4_moe");
    require_valid(desc.latent_in, "mxfp4_moe.latent_in");
    require_valid(desc.w1_q, "mxfp4_moe.w1_q");
    require_valid(desc.w1_s, "mxfp4_moe.w1_s");
    require_valid(desc.w2_q, "mxfp4_moe.w2_q");
    require_valid(desc.w2_s, "mxfp4_moe.w2_s");
    require_valid(desc.topk_ids, "mxfp4_moe.topk_ids");
    require_valid(desc.topk_weights, "mxfp4_moe.topk_weights");
    require_valid(desc.latent_out, "mxfp4_moe.latent_out");

    const bool use_decode_sparse = desc.force_decode_sparse || (!desc.force_grouped_nax && desc.M <= 4u);
    NcMxfp4MoeArgs args{
        desc.M, desc.num_experts, desc.top_k, desc.latent_dim, desc.expert_hidden,
        desc.clamp_scale, desc.dense_h_debug.valid() ? 1u : 0u, desc.out_is_f32 ? 1u : 0u
    };

    if (use_decode_sparse) {
        require_valid(desc.nz_idx, "mxfp4_moe.nz_idx");
        require_valid(desc.nz_val, "mxfp4_moe.nz_val");
        require_valid(desc.nnz_buf, "mxfp4_moe.nnz_buf");

        // Stage 1: High-occupancy MXFP4_G32 w1 GEMV + moe.py clamped_relu2(16.0) + non-zero compaction (640 TGs for M=1!)
        [enc setComputePipelineState:as_pso(pso_.mxfp4_w1_clamped_relu2_compact)];
        [enc setBuffer:as_buf(desc.latent_in.buf) offset:desc.latent_in.offset atIndex:0];
        [enc setBuffer:as_buf(desc.w1_q.buf)      offset:desc.w1_q.offset      atIndex:1];
        [enc setBuffer:as_buf(desc.w1_s.buf)      offset:desc.w1_s.offset      atIndex:2];
        [enc setBuffer:as_buf(desc.topk_ids.buf)  offset:desc.topk_ids.offset  atIndex:3];
        [enc setBuffer:as_buf(desc.nz_idx.buf)    offset:desc.nz_idx.offset    atIndex:4];
        [enc setBuffer:as_buf(desc.nz_val.buf)    offset:desc.nz_val.offset    atIndex:5];
        [enc setBuffer:as_buf(desc.nnz_buf.buf)   offset:desc.nnz_buf.offset   atIndex:6];
        bind_slice_or_fallback(enc, desc.dense_h_debug, desc.latent_in, 7);
        [enc setBytes:&args length:sizeof(args) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake((desc.expert_hidden + 63u) / 64u, desc.top_k, desc.M)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // Stage 2: High-MLP 4-Way Interleaved Bitmask-Grouped Sparse MXFP4_G32_T w2 accumulate!
        if (desc.decode_partials.valid() && (desc.latent_dim & 63u) == 0u) {
            const uint32_t total_slots = desc.M * desc.top_k;
            const uint32_t n_kgrp = (desc.expert_hidden + 31u) >> 5u;
            const bool can_split4 = (desc.expert_hidden >= 1024u && (desc.expert_hidden & 127u) == 0u &&
                                     desc.latent_dim <= 768u);
            const bool use_caller_splits = (desc.w2_num_splits >= 1u);
            const uint32_t num_splits = use_caller_splits ? desc.w2_num_splits : (can_split4 ? 4u : 1u);
            const uint64_t mask_bytes_aligned =
                ((uint64_t(total_slots) * uint64_t(n_kgrp) * 4ULL) + 255ULL) & ~255ULL;
            const NcBufferSlice part_slice = (!use_caller_splits && can_split4)
                ? NcBufferSlice{desc.nz_idx.buf, desc.nz_idx.offset + mask_bytes_aligned}
                : desc.decode_partials;
            NcMxfp4MoeArgs w2_args = args;
            w2_args.out_is_f32 = (args.out_is_f32 & 1u) | (num_splits << 8u);

            [enc setComputePipelineState:as_pso(pso_.mxfp4_w2_t_sparse_part)];
            [enc setBuffer:as_buf(desc.nz_idx.buf)       offset:desc.nz_idx.offset       atIndex:0];
            [enc setBuffer:as_buf(desc.nz_val.buf)       offset:desc.nz_val.offset       atIndex:1];
            [enc setBuffer:as_buf(desc.nnz_buf.buf)      offset:desc.nnz_buf.offset      atIndex:2];
            [enc setBuffer:as_buf(desc.w2_q.buf)         offset:desc.w2_q.offset         atIndex:3];
            [enc setBuffer:as_buf(desc.w2_s.buf)         offset:desc.w2_s.offset         atIndex:4];
            [enc setBuffer:as_buf(desc.topk_ids.buf)     offset:desc.topk_ids.offset     atIndex:5];
            [enc setBuffer:as_buf(desc.topk_weights.buf) offset:desc.topk_weights.offset atIndex:6];
            [enc setBuffer:as_buf(part_slice.buf)        offset:part_slice.offset        atIndex:7];
            [enc setBytes:&w2_args length:sizeof(w2_args) atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake((desc.latent_dim + 255u) / 256u, num_splits, total_slots)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            [enc setComputePipelineState:as_pso(pso_.mxfp4_w2_t_sparse_reduce)];
            [enc setBuffer:as_buf(part_slice.buf)      offset:part_slice.offset      atIndex:0];
            [enc setBuffer:as_buf(desc.latent_out.buf) offset:desc.latent_out.offset atIndex:1];
            [enc setBuffer:as_buf(desc.latent_out.buf) offset:desc.latent_out.offset atIndex:2];
            [enc setBytes:&w2_args length:sizeof(w2_args) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(desc.M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            [enc setComputePipelineState:as_pso(pso_.mxfp4_w2_t_sparse_accum)];
            [enc setBuffer:as_buf(desc.nz_idx.buf)       offset:desc.nz_idx.offset       atIndex:0];
            [enc setBuffer:as_buf(desc.nz_val.buf)       offset:desc.nz_val.offset       atIndex:1];
            [enc setBuffer:as_buf(desc.nnz_buf.buf)      offset:desc.nnz_buf.offset      atIndex:2];
            [enc setBuffer:as_buf(desc.w2_q.buf)         offset:desc.w2_q.offset         atIndex:3];
            [enc setBuffer:as_buf(desc.w2_s.buf)         offset:desc.w2_s.offset         atIndex:4];
            [enc setBuffer:as_buf(desc.topk_ids.buf)     offset:desc.topk_ids.offset     atIndex:5];
            [enc setBuffer:as_buf(desc.topk_weights.buf) offset:desc.topk_weights.offset atIndex:6];
            [enc setBuffer:as_buf(desc.latent_out.buf)   offset:desc.latent_out.offset   atIndex:7];
            [enc setBuffer:as_buf(desc.latent_out.buf)   offset:desc.latent_out.offset   atIndex:8];
            [enc setBytes:&args length:sizeof(args) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake((desc.latent_dim + 63u) / 64u, desc.M, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    } else {
        // Prefill Grouped NAX Path (zero CPU sync, zero atomics on output!)
        require_valid(desc.sorted_tok_ids, "mxfp4_moe.sorted_tok_ids");
        require_valid(desc.sorted_weights, "mxfp4_moe.sorted_weights");
        require_valid(desc.inv_slot_map, "mxfp4_moe.inv_slot_map");
        require_valid(desc.tile_meta, "mxfp4_moe.tile_meta");
        require_valid(desc.total_tiles, "mxfp4_moe.total_tiles");
        require_valid(desc.h_sorted, "mxfp4_moe.h_sorted");
        require_valid(desc.y_sorted, "mxfp4_moe.y_sorted");

        const uint32_t max_tiles = nc_moe_max_tiles(desc.M, desc.top_k, desc.num_experts);
        NcMoeBucketArgs bargs{desc.M, desc.num_experts, desc.top_k, 0u};

        // 1. 1-TG GPU bucket sort + tile map + inverse map
        [enc setComputePipelineState:as_pso(pso_.moe_bucket_sort)];
        [enc setBuffer:as_buf(desc.topk_ids.buf)       offset:desc.topk_ids.offset       atIndex:0];
        [enc setBuffer:as_buf(desc.topk_weights.buf)   offset:desc.topk_weights.offset   atIndex:1];
        [enc setBuffer:as_buf(desc.sorted_tok_ids.buf) offset:desc.sorted_tok_ids.offset atIndex:2];
        [enc setBuffer:as_buf(desc.sorted_weights.buf) offset:desc.sorted_weights.offset atIndex:3];
        [enc setBuffer:as_buf(desc.inv_slot_map.buf)   offset:desc.inv_slot_map.offset   atIndex:4];
        [enc setBuffer:as_buf(desc.tile_meta.buf)      offset:desc.tile_meta.offset      atIndex:5];
        [enc setBuffer:as_buf(desc.total_tiles.buf)    offset:desc.total_tiles.offset    atIndex:6];
        [enc setBytes:&bargs length:sizeof(bargs) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];

        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // 2. Grouped MXFP4_G32 w1 NAX + moe.py clamped_relu2(16.0)
        [enc setComputePipelineState:as_pso(pso_.mxfp4_w1_grouped_nax)];
        [enc setBuffer:as_buf(desc.latent_in.buf)      offset:desc.latent_in.offset      atIndex:0];
        [enc setBuffer:as_buf(desc.w1_q.buf)           offset:desc.w1_q.offset           atIndex:1];
        [enc setBuffer:as_buf(desc.w1_s.buf)           offset:desc.w1_s.offset           atIndex:2];
        [enc setBuffer:as_buf(desc.sorted_tok_ids.buf) offset:desc.sorted_tok_ids.offset atIndex:3];
        [enc setBuffer:as_buf(desc.tile_meta.buf)      offset:desc.tile_meta.offset      atIndex:4];
        [enc setBuffer:as_buf(desc.total_tiles.buf)    offset:desc.total_tiles.offset    atIndex:5];
        [enc setBuffer:as_buf(desc.h_sorted.buf)       offset:desc.h_sorted.offset       atIndex:6];
        [enc setBytes:&args length:sizeof(args) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake((desc.expert_hidden + 63u) / 64u, max_tiles, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // 3. Grouped MXFP4_G32_T w2 NAX (with dynamic zero-tile skipping!)
        [enc setComputePipelineState:as_pso(pso_.mxfp4_w2_t_grouped_nax)];
        [enc setBuffer:as_buf(desc.h_sorted.buf)       offset:desc.h_sorted.offset       atIndex:0];
        [enc setBuffer:as_buf(desc.w2_q.buf)           offset:desc.w2_q.offset           atIndex:1];
        [enc setBuffer:as_buf(desc.w2_s.buf)           offset:desc.w2_s.offset           atIndex:2];
        [enc setBuffer:as_buf(desc.sorted_weights.buf) offset:desc.sorted_weights.offset atIndex:3];
        [enc setBuffer:as_buf(desc.tile_meta.buf)      offset:desc.tile_meta.offset      atIndex:4];
        [enc setBuffer:as_buf(desc.total_tiles.buf)    offset:desc.total_tiles.offset    atIndex:5];
        [enc setBuffer:as_buf(desc.y_sorted.buf)       offset:desc.y_sorted.offset       atIndex:6];
        [enc setBytes:&args length:sizeof(args) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake((desc.latent_dim + 63u) / 64u, max_tiles, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // 4. Deterministic zero-atomic gather-sum across top_k slots -> latent_out
        [enc setComputePipelineState:as_pso(pso_.moe_scatter_accum)];
        [enc setBuffer:as_buf(desc.y_sorted.buf)     offset:desc.y_sorted.offset     atIndex:0];
        [enc setBuffer:as_buf(desc.inv_slot_map.buf) offset:desc.inv_slot_map.offset atIndex:1];
        [enc setBuffer:as_buf(desc.latent_out.buf)   offset:desc.latent_out.offset   atIndex:2];
        [enc setBuffer:as_buf(desc.latent_out.buf)   offset:desc.latent_out.offset   atIndex:3];
        [enc setBytes:&args length:sizeof(args) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(desc.M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
}

void NemoChonkKernelDispatcher::encode_mxfp4_moe_decode_w1(
    void* enc_raw, const NcMxfp4MoeDesc& desc
) const {
    if (desc.M == 0u) return;
    id<MTLComputeCommandEncoder> enc = require_enc(enc_raw, "encode_mxfp4_moe_decode_w1");
    NcMxfp4MoeArgs args{
        desc.M, desc.num_experts, desc.top_k, desc.latent_dim, desc.expert_hidden,
        desc.clamp_scale, desc.dense_h_debug.valid() ? 1u : 0u, desc.out_is_f32 ? 1u : 0u
    };
    [enc setComputePipelineState:as_pso(pso_.mxfp4_w1_clamped_relu2_compact)];
    [enc setBuffer:as_buf(desc.latent_in.buf) offset:desc.latent_in.offset atIndex:0];
    [enc setBuffer:as_buf(desc.w1_q.buf)      offset:desc.w1_q.offset      atIndex:1];
    [enc setBuffer:as_buf(desc.w1_s.buf)      offset:desc.w1_s.offset      atIndex:2];
    [enc setBuffer:as_buf(desc.topk_ids.buf)  offset:desc.topk_ids.offset  atIndex:3];
    [enc setBuffer:as_buf(desc.nz_idx.buf)    offset:desc.nz_idx.offset    atIndex:4];
    [enc setBuffer:as_buf(desc.nz_val.buf)    offset:desc.nz_val.offset    atIndex:5];
    [enc setBuffer:as_buf(desc.nnz_buf.buf)   offset:desc.nnz_buf.offset   atIndex:6];
    bind_slice_or_fallback(enc, desc.dense_h_debug, desc.latent_in, 7);
    [enc setBytes:&args length:sizeof(args) atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake((desc.expert_hidden + 63u) / 64u, desc.top_k, desc.M)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void NemoChonkKernelDispatcher::encode_mxfp4_moe_decode_w2_part(
    void* enc_raw, const NcMxfp4MoeDesc& desc
) const {
    if (desc.M == 0u) return;
    id<MTLComputeCommandEncoder> enc = require_enc(enc_raw, "encode_mxfp4_moe_decode_w2_part");
    const uint32_t total_slots = desc.M * desc.top_k;
    const uint32_t num_splits = std::max(1u, desc.w2_num_splits);
    NcMxfp4MoeArgs w2_args{
        desc.M, desc.num_experts, desc.top_k, desc.latent_dim, desc.expert_hidden,
        desc.clamp_scale, 0u, (desc.out_is_f32 ? 1u : 0u) | (num_splits << 8u)
    };
    [enc setComputePipelineState:as_pso(pso_.mxfp4_w2_t_sparse_part)];
    [enc setBuffer:as_buf(desc.nz_idx.buf)          offset:desc.nz_idx.offset          atIndex:0];
    [enc setBuffer:as_buf(desc.nz_val.buf)          offset:desc.nz_val.offset          atIndex:1];
    [enc setBuffer:as_buf(desc.nnz_buf.buf)         offset:desc.nnz_buf.offset         atIndex:2];
    [enc setBuffer:as_buf(desc.w2_q.buf)            offset:desc.w2_q.offset            atIndex:3];
    [enc setBuffer:as_buf(desc.w2_s.buf)            offset:desc.w2_s.offset            atIndex:4];
    [enc setBuffer:as_buf(desc.topk_ids.buf)        offset:desc.topk_ids.offset        atIndex:5];
    [enc setBuffer:as_buf(desc.topk_weights.buf)    offset:desc.topk_weights.offset    atIndex:6];
    [enc setBuffer:as_buf(desc.decode_partials.buf) offset:desc.decode_partials.offset atIndex:7];
    [enc setBytes:&w2_args length:sizeof(w2_args) atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake((desc.latent_dim + 255u) / 256u, num_splits, total_slots)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void NemoChonkKernelDispatcher::encode_mxfp4_moe_decode_reduce_norm(
    void* enc_raw, const NcMxfp4MoeDesc& desc,
    NcBufferSlice norm_w, NcBufferSlice out_y, float eps, uint32_t rht_seed
) const {
    if (desc.M == 0u) return;
    id<MTLComputeCommandEncoder> enc = require_enc(enc_raw, "encode_mxfp4_moe_decode_reduce_norm");
    const uint32_t num_splits = std::max(1u, desc.w2_num_splits);
    NcMxfp4ReduceNormArgs args{
        desc.M, desc.top_k * num_splits, desc.latent_dim, eps, rht_seed, 0u, 0u, 0u
    };
    [enc setComputePipelineState:as_pso(pso_.mxfp4_w2_t_reduce_rmsnorm)];
    [enc setBuffer:as_buf(desc.decode_partials.buf) offset:desc.decode_partials.offset atIndex:0];
    [enc setBuffer:as_buf(norm_w.buf)               offset:norm_w.offset               atIndex:1];
    [enc setBuffer:as_buf(out_y.buf)                offset:out_y.offset                atIndex:2];
    [enc setBytes:&args length:sizeof(args) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(desc.M, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

// ============================================================================
// SECTION 4: Head-Major H=3 Householder GDP
// ============================================================================

void NemoChonkKernelDispatcher::encode_gdp_conv1d_silu_decode(
    void* enc_raw, const NcGdpDesc& desc
) const {
    if (desc.num_slots == 0u || desc.M_per_slot == 0u) return;
    id<MTLComputeCommandEncoder> enc = require_enc(enc_raw, "encode_gdp_conv1d_silu_decode");
    NcGdpConvDecodeArgs args{
        desc.num_slots, desc.M_per_slot, desc.ring_size, desc.slot_ids.valid() ? 1u : 0u,
        desc.slot_c_stride_elems, desc.wqkv_stride, kNcGdpConvDim, 0u, 0u
    };
    [enc setComputePipelineState:as_pso(pso_.gdp_conv1d_silu_decode)];
    [enc setBuffer:as_buf(desc.wqkv_gate.buf)        offset:desc.wqkv_gate.offset        atIndex:0];
    [enc setBuffer:as_buf(desc.conv_w.buf)           offset:desc.conv_w.offset           atIndex:1];
    [enc setBuffer:as_buf(desc.conv_in.buf)          offset:desc.conv_in.offset          atIndex:2];
    [enc setBuffer:as_buf(desc.conv_out.buf)         offset:desc.conv_out.offset         atIndex:3];
    [enc setBuffer:as_buf(desc.conv_act_scratch.buf) offset:desc.conv_act_scratch.offset atIndex:4];
    bind_slice_or_fallback(enc, desc.slot_ids,  desc.wqkv_gate, 5);
    bind_slice_or_fallback(enc, desc.cur_rings, desc.wqkv_gate, 6);
    [enc setBytes:&args length:sizeof(args) atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake((kNcGdpConvDim + 127u) / 128u, desc.num_slots, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void NemoChonkKernelDispatcher::encode_gdp_conv1d_silu_prefill(
    void* enc_raw, const NcGdpDesc& desc
) const {
    const uint32_t M = desc.M_per_slot;
    if (M == 0u) return;
    id<MTLComputeCommandEncoder> enc = require_enc(enc_raw, "encode_gdp_conv1d_silu_prefill");
    NcGdpPrefillArgs args{
        M, (M + 15u) / 16u, desc.wqkv_stride, desc.decay_beta_stride,
        desc.l2_eps, desc.decay_lb, desc.has_decay_lb ? 1u : 0u, kNcGdpConvDim
    };
    [enc setComputePipelineState:as_pso(pso_.gdp_conv1d_silu_prefill)];
    [enc setBuffer:as_buf(desc.wqkv_gate.buf)        offset:desc.wqkv_gate.offset        atIndex:0];
    [enc setBuffer:as_buf(desc.conv_w.buf)           offset:desc.conv_w.offset           atIndex:1];
    [enc setBuffer:as_buf(desc.conv_in.buf)          offset:desc.conv_in.offset          atIndex:2];
    [enc setBuffer:as_buf(desc.conv_out.buf)         offset:desc.conv_out.offset         atIndex:3];
    [enc setBuffer:as_buf(desc.conv_act_scratch.buf) offset:desc.conv_act_scratch.offset atIndex:4];
    [enc setBytes:&args length:sizeof(args) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake((kNcGdpConvDim + 127u) / 128u, (M + 63u) / 64u, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void NemoChonkKernelDispatcher::encode_gdp_decode_step(
    void* enc_raw, const NcGdpDesc& desc
) const {
    if (desc.num_slots == 0u || desc.M_per_slot == 0u) return;
    id<MTLComputeCommandEncoder> enc = require_enc(enc_raw, "encode_gdp_decode_step");
    NcGdpStepArgs args{
        desc.num_slots, desc.M_per_slot, desc.ring_size, desc.slot_ids.valid() ? 1u : 0u,
        desc.slot_s_stride_elems, desc.decay_beta_stride, desc.l2_eps, desc.decay_lb,
        desc.has_decay_lb ? 1u : 0u
    };
    [enc setComputePipelineState:as_pso(pso_.gdp_decode_step)];
    [enc setBuffer:as_buf(desc.conv_act_scratch.buf) offset:desc.conv_act_scratch.offset atIndex:0];
    [enc setBuffer:as_buf(desc.decay_beta.buf)       offset:desc.decay_beta.offset       atIndex:1];
    [enc setBuffer:as_buf(desc.a_log.buf)            offset:desc.a_log.offset            atIndex:2];
    [enc setBuffer:as_buf(desc.dt_bias.buf)          offset:desc.dt_bias.offset          atIndex:3];
    [enc setBuffer:as_buf(desc.s_in.buf)             offset:desc.s_in.offset             atIndex:4];
    [enc setBuffer:as_buf(desc.s_out.buf)            offset:desc.s_out.offset            atIndex:5];
    bind_slice_or_fallback(enc, desc.slot_ids,  desc.conv_act_scratch, 6);
    bind_slice_or_fallback(enc, desc.cur_rings, desc.conv_act_scratch, 7);
    [enc setBuffer:as_buf(desc.o_scratch.buf)        offset:desc.o_scratch.offset        atIndex:8];
    [enc setBytes:&args length:sizeof(args) atIndex:9];
    [enc dispatchThreadgroups:MTLSizeMake(kNcGdpNumHeads, 2, desc.num_slots)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void NemoChonkKernelDispatcher::encode_gdp_prefill_seq(
    void* enc_raw, const NcGdpDesc& desc
) const {
    const uint32_t M = desc.M_per_slot;
    if (M == 0u) return;
    id<MTLComputeCommandEncoder> enc = require_enc(enc_raw, "encode_gdp_prefill_seq");
    NcGdpPrefillArgs args{
        M, (M + 15u) / 16u, desc.wqkv_stride, desc.decay_beta_stride,
        desc.l2_eps, desc.decay_lb, desc.has_decay_lb ? 1u : 0u, kNcGdpConvDim
    };
    [enc setComputePipelineState:as_pso(pso_.gdp_prefill_seq)];
    [enc setBuffer:as_buf(desc.conv_act_scratch.buf) offset:desc.conv_act_scratch.offset atIndex:0];
    [enc setBuffer:as_buf(desc.decay_beta.buf)       offset:desc.decay_beta.offset       atIndex:1];
    [enc setBuffer:as_buf(desc.a_log.buf)            offset:desc.a_log.offset            atIndex:2];
    [enc setBuffer:as_buf(desc.dt_bias.buf)          offset:desc.dt_bias.offset          atIndex:3];
    [enc setBuffer:as_buf(desc.s_in.buf)             offset:desc.s_in.offset             atIndex:4];
    [enc setBuffer:as_buf(desc.s_out.buf)            offset:desc.s_out.offset            atIndex:5];
    [enc setBuffer:as_buf(desc.o_scratch.buf)        offset:desc.o_scratch.offset        atIndex:6];
    [enc setBytes:&args length:sizeof(args) atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(kNcGdpNumHeads, 2, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void NemoChonkKernelDispatcher::encode_gdp_prefill_wy_nax(
    void* enc_raw, const NcGdpDesc& desc
) const {
    const uint32_t M = desc.M_per_slot;
    if (M == 0u) return;
    id<MTLComputeCommandEncoder> enc = require_enc(enc_raw, "encode_gdp_prefill_wy_nax");
    require_valid(desc.wy_scratch, "gdp_wy_nax.wy_scratch");

    const uint32_t nc = (M + 15u) / 16u;
    const uint64_t q_b  = align_up(uint64_t(nc) * 24ULL * 16ULL * 128ULL * 2ULL, 256ULL);
    const uint64_t k_b  = align_up(uint64_t(nc) * 24ULL * 48ULL * 128ULL * 2ULL, 256ULL);
    const uint64_t kk_b = align_up(uint64_t(nc) * 24ULL * 48ULL * 48ULL  * 4ULL, 256ULL);

    const uint64_t q_off  = desc.wy_scratch.offset;
    const uint64_t k_off  = q_off + q_b;
    const uint64_t kk_off = k_off + k_b;
    const uint64_t qk_off = kk_off + kk_b;

    NcGdpPrefillArgs args{
        M, nc, desc.wqkv_stride, desc.decay_beta_stride,
        desc.l2_eps, desc.decay_lb, desc.has_decay_lb ? 1u : 0u, kNcGdpConvDim
    };

    [enc setComputePipelineState:as_pso(pso_.gdp_wy_prep_gram)];
    [enc setBuffer:as_buf(desc.conv_act_scratch.buf) offset:desc.conv_act_scratch.offset atIndex:0];
    [enc setBuffer:as_buf(desc.wy_scratch.buf)       offset:q_off                        atIndex:1];
    [enc setBuffer:as_buf(desc.wy_scratch.buf)       offset:k_off                        atIndex:2];
    [enc setBuffer:as_buf(desc.wy_scratch.buf)       offset:kk_off                       atIndex:3];
    [enc setBuffer:as_buf(desc.wy_scratch.buf)       offset:qk_off                       atIndex:4];
    [enc setBytes:&args length:sizeof(args) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(nc, kNcGdpNumHeads, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    [enc setComputePipelineState:as_pso(pso_.gdp_prefill_wy_nax)];
    [enc setBuffer:as_buf(desc.conv_act_scratch.buf) offset:desc.conv_act_scratch.offset atIndex:0];
    [enc setBuffer:as_buf(desc.decay_beta.buf)       offset:desc.decay_beta.offset       atIndex:1];
    [enc setBuffer:as_buf(desc.a_log.buf)            offset:desc.a_log.offset            atIndex:2];
    [enc setBuffer:as_buf(desc.dt_bias.buf)          offset:desc.dt_bias.offset          atIndex:3];
    [enc setBuffer:as_buf(desc.wy_scratch.buf)       offset:q_off                        atIndex:4];
    [enc setBuffer:as_buf(desc.wy_scratch.buf)       offset:k_off                        atIndex:5];
    [enc setBuffer:as_buf(desc.wy_scratch.buf)       offset:kk_off                       atIndex:6];
    [enc setBuffer:as_buf(desc.wy_scratch.buf)       offset:qk_off                       atIndex:7];
    [enc setBuffer:as_buf(desc.s_in.buf)             offset:desc.s_in.offset             atIndex:8];
    [enc setBuffer:as_buf(desc.s_out.buf)            offset:desc.s_out.offset            atIndex:9];
    [enc setBuffer:as_buf(desc.o_scratch.buf)        offset:desc.o_scratch.offset        atIndex:10];
    [enc setBytes:&args length:sizeof(args) atIndex:11];
    [enc dispatchThreadgroups:MTLSizeMake(kNcGdpNumHeads, 2, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void NemoChonkKernelDispatcher::encode_gdp_gated_rmsnorm(
    void* enc_raw, NcBufferSlice o_in, NcBufferSlice gate_in,
    NcBufferSlice norm_w, NcBufferSlice out_y, NcBufferSlice out_rht,
    uint32_t M, uint32_t gate_stride, uint32_t gate_col_offset,
    float eps, uint32_t rht_seed, bool write_plain
) const {
    if (M == 0u) return;
    id<MTLComputeCommandEncoder> enc = require_enc(enc_raw, "encode_gdp_gated_rmsnorm");
    NcGdpGatedNormArgs args{
        M, gate_stride, gate_col_offset, eps, rht_seed, write_plain ? 1u : 0u, 0u, 0u
    };
    [enc setComputePipelineState:as_pso(pso_.gdp_gated_rmsnorm)];
    [enc setBuffer:as_buf(o_in.buf)    offset:o_in.offset    atIndex:0];
    [enc setBuffer:as_buf(gate_in.buf) offset:gate_in.offset atIndex:1];
    [enc setBuffer:as_buf(norm_w.buf)  offset:norm_w.offset  atIndex:2];
    bind_slice_or_fallback(enc, out_y,   o_in, 3);
    bind_slice_or_fallback(enc, out_rht, o_in, 4);
    [enc setBytes:&args length:sizeof(args) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(12, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

void NemoChonkKernelDispatcher::encode_gdp(
    void* enc_raw, const NcGdpDesc& desc
) const {
    if (desc.num_slots == 0u || desc.M_per_slot == 0u) return;
    id<MTLComputeCommandEncoder> enc = require_enc(enc_raw, "encode_gdp");
    const uint32_t M_total = desc.num_slots * desc.M_per_slot;
    const bool prefill = desc.force_prefill_path || (desc.num_slots == 1u && desc.ring_size == 0u && desc.M_per_slot >= 5u);

    if (!prefill) {
        encode_gdp_conv1d_silu_decode(enc_raw, desc);
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        encode_gdp_decode_step(enc_raw, desc);
    } else {
        encode_gdp_conv1d_silu_prefill(enc_raw, desc);
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        if (desc.use_wy_prefill && desc.M_per_slot >= 16u && desc.wy_scratch.valid()) {
            encode_gdp_prefill_wy_nax(enc_raw, desc);
        } else {
            encode_gdp_prefill_seq(enc_raw, desc);
        }
    }
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    encode_gdp_gated_rmsnorm(
        enc_raw, desc.o_scratch, desc.wqkv_gate, desc.o_norm_w, desc.out_y, desc.out_rht,
        M_total, desc.wqkv_stride, desc.gate_col_offset, desc.rms_eps,
        desc.out_rht_seed, desc.write_plain_out);
}

// ============================================================================
// SECTION 5: DSA Lightning Indexer + Sparse-MQA
// ============================================================================

void NemoChonkKernelDispatcher::encode_indexer_k_write(
    void* enc_raw, const NcIndexerDesc& idx,
    NcBufferSlice k_raw, NcBufferSlice k_norm_w, NcBufferSlice k_norm_b,
    uint32_t M, uint32_t in_stride, float norm_eps
) const {
    if (M == 0u) return;
    id<MTLComputeCommandEncoder> enc = require_enc(enc_raw, "encode_indexer_k_write");
    NcIdxKWriteArgs args{
        M, in_stride, idx.kv_plane_idx, idx.num_kv_planes, idx.max_pages,
        idx.fixed_slot_id, idx.slot_table.valid() ? 1u : 0u,
        (idx.idx_format == NcIdxFormat::FP8_UE8M0) ? 1u : 0u,
        norm_eps, 0u, 0u, 0u
    };
    [enc setComputePipelineState:as_pso(pso_.indexer_k_write)];
    [enc setBuffer:as_buf(k_raw.buf)          offset:k_raw.offset          atIndex:0];
    [enc setBuffer:as_buf(k_norm_w.buf)       offset:k_norm_w.offset       atIndex:1];
    [enc setBuffer:as_buf(k_norm_b.buf)       offset:k_norm_b.offset       atIndex:2];
    [enc setBuffer:as_buf(idx.pos_table.buf)  offset:idx.pos_table.offset  atIndex:3];
    bind_slice_or_fallback(enc, idx.slot_table, idx.pos_table, 4);
    [enc setBuffer:as_buf(idx.page_table.buf) offset:idx.page_table.offset atIndex:5];
    [enc setBuffer:as_buf(idx.idx_k_pool.buf) offset:idx.idx_k_pool.offset atIndex:6];
    [enc setBytes:&args length:sizeof(args) atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

void NemoChonkKernelDispatcher::encode_indexer_score_topk(
    void* enc_raw, const NcIndexerDesc& idx,
    NcBufferSlice q_idx, NcBufferSlice w_idx,
    NcBufferSlice scores_scratch, NcBufferSlice topk_indices,
    NcBufferSlice state_scratch, NcBufferSlice hist_scratch,
    uint32_t M, uint32_t max_kv_len, uint32_t topk,
    uint32_t q_stride, uint32_t w_stride, float weights_scale, bool force_multitg_topk
) const {
    if (M == 0u || max_kv_len == 0u) return;
    id<MTLComputeCommandEncoder> enc = require_enc(enc_raw, "encode_indexer_score_topk");

    // 1. Score all paged indexer K tokens
    NcIdxScoreArgs sargs{
        M, max_kv_len, idx.kv_plane_idx, idx.num_kv_planes, idx.max_pages,
        idx.fixed_slot_id, idx.slot_table.valid() ? 1u : 0u,
        (idx.idx_format == NcIdxFormat::FP8_UE8M0) ? 1u : 0u,
        weights_scale, q_stride, w_stride, 0u
    };
    [enc setComputePipelineState:as_pso(pso_.indexer_score_pages)];
    [enc setBuffer:as_buf(q_idx.buf)          offset:q_idx.offset          atIndex:0];
    [enc setBuffer:as_buf(w_idx.buf)          offset:w_idx.offset          atIndex:1];
    [enc setBuffer:as_buf(idx.idx_k_pool.buf) offset:idx.idx_k_pool.offset atIndex:2];
    [enc setBuffer:as_buf(idx.pos_table.buf)  offset:idx.pos_table.offset  atIndex:3];
    bind_slice_or_fallback(enc, idx.slot_table, idx.pos_table, 4);
    [enc setBuffer:as_buf(idx.page_table.buf) offset:idx.page_table.offset atIndex:5];
    [enc setBuffer:as_buf(scores_scratch.buf) offset:scores_scratch.offset atIndex:6];
    [enc setBytes:&sargs length:sizeof(sargs) atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake((max_kv_len + 63u) / 64u, M, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    // 2. Exact O(N) Radix Top-K
    const bool use_multitg = force_multitg_topk || (max_kv_len > 16384u && state_scratch.valid() && hist_scratch.valid());
    if (!use_multitg) {
        NcTopkArgs targs{M, max_kv_len, topk, 0u, 1u, 0u, 0u, 0u};
        [enc setComputePipelineState:as_pso(pso_.indexer_topk_1tg)];
        [enc setBuffer:as_buf(scores_scratch.buf) offset:scores_scratch.offset atIndex:0];
        [enc setBuffer:as_buf(idx.pos_table.buf)  offset:idx.pos_table.offset  atIndex:1];
        [enc setBuffer:as_buf(topk_indices.buf)   offset:topk_indices.offset   atIndex:2];
        [enc setBytes:&targs length:sizeof(targs) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else {
        require_valid(state_scratch, "indexer_topk.state_scratch");
        require_valid(hist_scratch, "indexer_topk.hist_scratch");
        const uint32_t num_tgs_x = std::min(128u, std::max(1u, (max_kv_len + 2047u) / 2048u));
        NcTopkArgs targs{M, max_kv_len, topk, 0u, num_tgs_x, 0u, 0u, 0u};

        [enc setComputePipelineState:as_pso(pso_.indexer_topk_init)];
        [enc setBuffer:as_buf(idx.pos_table.buf) offset:idx.pos_table.offset atIndex:0];
        [enc setBuffer:as_buf(state_scratch.buf) offset:state_scratch.offset atIndex:1];
        [enc setBuffer:as_buf(hist_scratch.buf)  offset:hist_scratch.offset  atIndex:2];
        [enc setBytes:&targs length:sizeof(targs) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        for (uint32_t p = 0u; p < 3u; ++p) {
            targs.pass_idx = p;
            [enc setComputePipelineState:as_pso(pso_.indexer_topk_hist)];
            [enc setBuffer:as_buf(scores_scratch.buf) offset:scores_scratch.offset atIndex:0];
            [enc setBuffer:as_buf(state_scratch.buf)  offset:state_scratch.offset  atIndex:1];
            [enc setBuffer:as_buf(hist_scratch.buf)   offset:hist_scratch.offset   atIndex:2];
            [enc setBytes:&targs length:sizeof(targs) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(num_tgs_x, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            [enc setComputePipelineState:as_pso(pso_.indexer_topk_scan)];
            [enc setBuffer:as_buf(state_scratch.buf) offset:state_scratch.offset atIndex:0];
            [enc setBuffer:as_buf(hist_scratch.buf)  offset:hist_scratch.offset  atIndex:1];
            [enc setBytes:&targs length:sizeof(targs) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }

        [enc setComputePipelineState:as_pso(pso_.indexer_topk_collect)];
        [enc setBuffer:as_buf(scores_scratch.buf) offset:scores_scratch.offset atIndex:0];
        [enc setBuffer:as_buf(state_scratch.buf)  offset:state_scratch.offset  atIndex:1];
        [enc setBuffer:as_buf(topk_indices.buf)   offset:topk_indices.offset   atIndex:2];
        [enc setBytes:&targs length:sizeof(targs) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(num_tgs_x, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
}

void NemoChonkKernelDispatcher::encode_dsa_kv_write(
    void* enc_raw, const NcDsaKvPoolDesc& kv,
    NcBufferSlice k_in, NcBufferSlice v_in,
    NcBufferSlice pos_table, NcBufferSlice slot_table,
    uint32_t M, uint32_t k_stride, uint32_t v_stride, uint32_t fixed_slot_id
) const {
    if (M == 0u) return;
    id<MTLComputeCommandEncoder> enc = require_enc(enc_raw, "encode_dsa_kv_write");
    NcDsaKvWriteArgs args{
        M, k_stride, v_stride, kv.kv_plane_idx, kv.num_kv_planes, kv.max_pages,
        fixed_slot_id, slot_table.valid() ? 1u : 0u
    };
    if (kv.kv_format == NcKvFormat::BF16) {
        [enc setComputePipelineState:as_pso(pso_.dsa_kv_write_bf16)];
        [enc setBuffer:as_buf(k_in.buf)          offset:k_in.offset          atIndex:0];
        [enc setBuffer:as_buf(v_in.buf)          offset:v_in.offset          atIndex:1];
        [enc setBuffer:as_buf(pos_table.buf)     offset:pos_table.offset     atIndex:2];
        bind_slice_or_fallback(enc, slot_table, pos_table, 3);
        [enc setBuffer:as_buf(kv.page_table.buf) offset:kv.page_table.offset atIndex:4];
        [enc setBuffer:as_buf(kv.kv_pool.buf)    offset:kv.kv_pool.offset    atIndex:5];
        [enc setBytes:&args length:sizeof(args) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    } else if (kv.kv_format == NcKvFormat::Q8_0_G64) {
        [enc setComputePipelineState:as_pso(pso_.dsa_kv_write_q8)];
        [enc setBuffer:as_buf(k_in.buf)          offset:k_in.offset          atIndex:0];
        [enc setBuffer:as_buf(v_in.buf)          offset:v_in.offset          atIndex:1];
        [enc setBuffer:as_buf(pos_table.buf)     offset:pos_table.offset     atIndex:2];
        bind_slice_or_fallback(enc, slot_table, pos_table, 3);
        [enc setBuffer:as_buf(kv.page_table.buf) offset:kv.page_table.offset atIndex:4];
        [enc setBuffer:as_buf(kv.kv_pool.buf)    offset:kv.kv_pool.offset    atIndex:5];
        [enc setBytes:&args length:sizeof(args) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else {
        require_valid(kv.trellis_lut, "dsa_kv_write.trellis_lut");
        const bool small_m = (M <= 16u);
        [enc setComputePipelineState:as_pso(small_m ? pso_.dsa_kv_write_trellis4b_small : pso_.dsa_kv_write_trellis4b)];
        [enc setBuffer:as_buf(k_in.buf)           offset:k_in.offset           atIndex:0];
        [enc setBuffer:as_buf(v_in.buf)           offset:v_in.offset           atIndex:1];
        [enc setBuffer:as_buf(kv.trellis_lut.buf) offset:kv.trellis_lut.offset atIndex:2];
        [enc setBuffer:as_buf(pos_table.buf)      offset:pos_table.offset      atIndex:3];
        bind_slice_or_fallback(enc, slot_table, pos_table, 4);
        [enc setBuffer:as_buf(kv.page_table.buf)  offset:kv.page_table.offset  atIndex:5];
        [enc setBuffer:as_buf(kv.kv_pool.buf)     offset:kv.kv_pool.offset     atIndex:6];
        [enc setBytes:&args length:sizeof(args) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(2, M, 1) threadsPerThreadgroup:MTLSizeMake(small_m ? 512 : 128, 1, 1)];
    }
}

void NemoChonkKernelDispatcher::encode_dsa_attn(
    void* enc_raw, const NcDsaAttnDesc& desc
) const {
    if (desc.M == 0u) return;
    id<MTLComputeCommandEncoder> enc = require_enc(enc_raw, "encode_dsa_attn");

    // Fast Metal 4.1 NAX Flash-Attention Prefill when dense causal, M >= 16, BF16/Q8, no RHT fusion, single slot
    const bool use_flash = (!desc.force_splitkv && !desc.use_sparse && desc.M >= 16u &&
                            !desc.slot_table.valid() && desc.out_rht_seed == 0u &&
                            desc.kv.kv_format != NcKvFormat::TrellisKv4b);
    if (use_flash) {
        NcDsaFlashArgs fargs{
            desc.M, desc.past_len, desc.q_stride, desc.kv.kv_plane_idx, desc.kv.num_kv_planes,
            desc.kv.max_pages, desc.fixed_slot_id, desc.attn_scale
        };
        [enc setComputePipelineState:as_pso(desc.kv.kv_format == NcKvFormat::Q8_0_G64
            ? pso_.dsa_flash_prefill_q8 : pso_.dsa_flash_prefill_bf16)];
        [enc setBuffer:as_buf(desc.q_in.buf)          offset:desc.q_in.offset          atIndex:0];
        [enc setBuffer:as_buf(desc.kv.kv_pool.buf)    offset:desc.kv.kv_pool.offset    atIndex:1];
        [enc setBuffer:as_buf(desc.kv.page_table.buf) offset:desc.kv.page_table.offset atIndex:2];
        [enc setBuffer:as_buf(desc.attn_out.buf)      offset:desc.attn_out.offset      atIndex:3];
        [enc setBytes:&fargs length:sizeof(fargs) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((desc.M + 15u) / 16u, kNcDsaNumQHeads, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }

    // Split-KV Decode / Sparse / Trellis-KV 4b Attention
    const uint32_t work_items = desc.use_sparse ? desc.topk : desc.kv_len;
    uint32_t splits = desc.num_splits;
    if (splits == 0u) {
        if (!desc.partial_o.valid() || !desc.partial_ml.valid() || work_items <= 128u) {
            splits = 1u;
        } else {
            const uint32_t target_tgs = 32u;
            splits = std::max(1u, std::min(32u, (target_tgs + desc.M - 1u) / desc.M));
            splits = std::min(splits, std::max(1u, work_items / 32u));
        }
    }

    NcDsaAttnArgs args{
        desc.M, desc.q_stride, desc.kv.kv_plane_idx, desc.kv.num_kv_planes, desc.kv.max_pages,
        splits, desc.fixed_slot_id, desc.slot_table.valid() ? 1u : 0u,
        desc.kv_len, desc.use_sparse ? 1u : 0u, desc.topk, desc.topk_stride,
        desc.attn_scale, desc.out_rht_seed, 0u, 0u
    };

    if (desc.kv.kv_format == NcKvFormat::TrellisKv4b) {
        require_valid(desc.kv.trellis_lut, "dsa_attn.trellis_lut");
        [enc setComputePipelineState:as_pso(pso_.dsa_sparse_mqa_decode_trellis4b)];
        [enc setBuffer:as_buf(desc.q_in.buf)           offset:desc.q_in.offset           atIndex:0];
        [enc setBuffer:as_buf(desc.kv.kv_pool.buf)     offset:desc.kv.kv_pool.offset     atIndex:1];
        [enc setBuffer:as_buf(desc.kv.trellis_lut.buf) offset:desc.kv.trellis_lut.offset atIndex:2];
        [enc setBuffer:as_buf(desc.pos_table.buf)      offset:desc.pos_table.offset      atIndex:3];
        bind_slice_or_fallback(enc, desc.slot_table,   desc.pos_table, 4);
        [enc setBuffer:as_buf(desc.kv.page_table.buf)  offset:desc.kv.page_table.offset  atIndex:5];
        bind_slice_or_fallback(enc, desc.topk_indices, desc.pos_table, 6);
        bind_slice_or_fallback(enc, desc.partial_o,    desc.attn_out,  7);
        bind_slice_or_fallback(enc, desc.partial_ml,   desc.attn_out,  8);
        [enc setBuffer:as_buf(desc.attn_out.buf)       offset:desc.attn_out.offset       atIndex:9];
        [enc setBytes:&args length:sizeof(args) atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake(splits, desc.M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else {
        [enc setComputePipelineState:as_pso(desc.kv.kv_format == NcKvFormat::Q8_0_G64
            ? pso_.dsa_sparse_mqa_decode_q8 : pso_.dsa_sparse_mqa_decode_bf16)];
        [enc setBuffer:as_buf(desc.q_in.buf)          offset:desc.q_in.offset          atIndex:0];
        [enc setBuffer:as_buf(desc.kv.kv_pool.buf)    offset:desc.kv.kv_pool.offset    atIndex:1];
        [enc setBuffer:as_buf(desc.pos_table.buf)     offset:desc.pos_table.offset     atIndex:2];
        bind_slice_or_fallback(enc, desc.slot_table,   desc.pos_table, 3);
        [enc setBuffer:as_buf(desc.kv.page_table.buf) offset:desc.kv.page_table.offset atIndex:4];
        bind_slice_or_fallback(enc, desc.topk_indices, desc.pos_table, 5);
        bind_slice_or_fallback(enc, desc.partial_o,    desc.attn_out,  6);
        bind_slice_or_fallback(enc, desc.partial_ml,   desc.attn_out,  7);
        [enc setBuffer:as_buf(desc.attn_out.buf)      offset:desc.attn_out.offset      atIndex:8];
        [enc setBytes:&args length:sizeof(args) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(splits, desc.M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    if (splits > 1u) {
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [enc setComputePipelineState:as_pso(desc.kv.kv_format == NcKvFormat::TrellisKv4b
            ? pso_.dsa_splitkv_reduce_trellis4b : pso_.dsa_splitkv_reduce)];
        [enc setBuffer:as_buf(desc.partial_o.buf)  offset:desc.partial_o.offset  atIndex:0];
        [enc setBuffer:as_buf(desc.partial_ml.buf) offset:desc.partial_ml.offset atIndex:1];
        [enc setBuffer:as_buf(desc.attn_out.buf)   offset:desc.attn_out.offset   atIndex:2];
        [enc setBytes:&args length:sizeof(args) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(kNcDsaNumQHeads, desc.M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
}

// ============================================================================
// SECTION 6: MTP & Pixtral 30L Vision
// ============================================================================

void NemoChonkKernelDispatcher::encode_mtp_concat_norm(
    void* enc_raw, NcBufferSlice e_in, NcBufferSlice h_in,
    NcBufferSlice norm_e_w, NcBufferSlice norm_h_w,
    NcBufferSlice out_cat, NcBufferSlice out_rht,
    uint32_t M, uint32_t dim, float eps, uint32_t rht_seed, bool write_plain
) const {
    if (M == 0u) return;
    id<MTLComputeCommandEncoder> enc = require_enc(enc_raw, "encode_mtp_concat_norm");
    NcMtpConcatArgs args{M, dim, eps, rht_seed, write_plain ? 1u : 0u, 0u, 0u, 0u};
    [enc setComputePipelineState:as_pso(pso_.mtp_concat_norm)];
    [enc setBuffer:as_buf(e_in.buf)     offset:e_in.offset     atIndex:0];
    [enc setBuffer:as_buf(h_in.buf)     offset:h_in.offset     atIndex:1];
    [enc setBuffer:as_buf(norm_e_w.buf) offset:norm_e_w.offset atIndex:2];
    [enc setBuffer:as_buf(norm_h_w.buf) offset:norm_h_w.offset atIndex:3];
    bind_slice_or_fallback(enc, out_cat, e_in, 4);
    bind_slice_or_fallback(enc, out_rht, e_in, 5);
    [enc setBytes:&args length:sizeof(args) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(2, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void NemoChonkKernelDispatcher::encode_pixtral_patch_im2col(
    void* enc_raw, NcBufferSlice img_chw, NcBufferSlice patches_out,
    uint32_t H, uint32_t W, uint32_t patch_size
) const {
    if (H == 0u || W == 0u || patch_size == 0u) return;
    id<MTLComputeCommandEncoder> enc = require_enc(enc_raw, "encode_pixtral_patch_im2col");
    const uint32_t gh = H / patch_size, gw = W / patch_size;
    NcPixtralIm2ColArgs args{H, W, gh, gw, patch_size, 0u, 0u, 0u};
    [enc setComputePipelineState:as_pso(pso_.pixtral_patch_im2col)];
    [enc setBuffer:as_buf(img_chw.buf)     offset:img_chw.offset     atIndex:0];
    [enc setBuffer:as_buf(patches_out.buf) offset:patches_out.offset atIndex:1];
    [enc setBytes:&args length:sizeof(args) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(gh * gw, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void NemoChonkKernelDispatcher::encode_pixtral_rope2d(
    void* enc_raw, NcBufferSlice q_in, NcBufferSlice k_in, NcBufferSlice v_in,
    NcBufferSlice rows_tbl, NcBufferSlice cols_tbl,
    NcBufferSlice q_out, NcBufferSlice k_out, NcBufferSlice v_out,
    uint32_t S, uint32_t gh, uint32_t gw, uint32_t num_heads, uint32_t head_dim, float theta,
    uint32_t in_stride
) const {
    if (S == 0u) return;
    id<MTLComputeCommandEncoder> enc = require_enc(enc_raw, "encode_pixtral_rope2d");
    const bool use_rc = rows_tbl.valid() && cols_tbl.valid();
    NcPixtralRopeArgs args{S, gh, gw, num_heads, head_dim, theta, use_rc ? 1u : 0u, in_stride};
    const uint32_t total_pairs = num_heads * (head_dim >> 1u);
    [enc setComputePipelineState:as_pso(pso_.pixtral_rope2d)];
    [enc setBuffer:as_buf(q_in.buf)  offset:q_in.offset  atIndex:0];
    [enc setBuffer:as_buf(k_in.buf)  offset:k_in.offset  atIndex:1];
    [enc setBuffer:as_buf(v_in.buf)  offset:v_in.offset  atIndex:2];
    bind_slice_or_fallback(enc, rows_tbl, q_in, 3);
    bind_slice_or_fallback(enc, cols_tbl, q_in, 4);
    [enc setBuffer:as_buf(q_out.buf) offset:q_out.offset atIndex:5];
    [enc setBuffer:as_buf(k_out.buf) offset:k_out.offset atIndex:6];
    [enc setBuffer:as_buf(v_out.buf) offset:v_out.offset atIndex:7];
    [enc setBytes:&args length:sizeof(args) atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake((total_pairs + 127u) / 128u, S, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void NemoChonkKernelDispatcher::encode_pixtral_attn(
    void* enc_raw, NcBufferSlice q, NcBufferSlice k, NcBufferSlice v,
    NcBufferSlice cu_seqlens, NcBufferSlice out,
    uint32_t total_S, uint32_t max_seg_len, uint32_t num_segments,
    uint32_t num_heads, uint32_t head_dim, float scale
) const {
    if (total_S == 0u || num_segments == 0u) return;
    id<MTLComputeCommandEncoder> enc = require_enc(enc_raw, "encode_pixtral_attn");
    NcPixtralAttnArgs args{total_S, num_heads, head_dim, num_segments, scale, 0u, 0u, 0u};
    [enc setComputePipelineState:as_pso(pso_.pixtral_attn)];
    [enc setBuffer:as_buf(q.buf)          offset:q.offset          atIndex:0];
    [enc setBuffer:as_buf(k.buf)          offset:k.offset          atIndex:1];
    [enc setBuffer:as_buf(v.buf)          offset:v.offset          atIndex:2];
    [enc setBuffer:as_buf(cu_seqlens.buf) offset:cu_seqlens.offset atIndex:3];
    [enc setBuffer:as_buf(out.buf)        offset:out.offset        atIndex:4];
    [enc setBytes:&args length:sizeof(args) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake((max_seg_len + 31u) / 32u, num_heads, num_segments)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void NemoChonkKernelDispatcher::encode_pixtral_swiglu(
    void* enc_raw, NcBufferSlice gate, NcBufferSlice up,
    NcBufferSlice out, uint32_t S, uint32_t dim, uint32_t in_stride
) const {
    if (S == 0u || dim == 0u) return;
    id<MTLComputeCommandEncoder> enc = require_enc(enc_raw, "encode_pixtral_swiglu");
    NcElemArgs args{S, dim, 0.0f, in_stride};
    const uint32_t stride = (in_stride != 0u) ? in_stride : dim;
    const uint64_t total = uint64_t(S) * uint64_t(dim);
    const uint64_t work = ((dim & 7u) == 0u && (stride & 7u) == 0u) ? (total >> 3u) : total;
    [enc setComputePipelineState:as_pso(pso_.pixtral_swiglu)];
    [enc setBuffer:as_buf(gate.buf) offset:gate.offset atIndex:0];
    [enc setBuffer:as_buf(up.buf)   offset:up.offset   atIndex:1];
    [enc setBuffer:as_buf(out.buf)  offset:out.offset  atIndex:2];
    [enc setBytes:&args length:sizeof(args) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((work + 255ULL) / 256ULL), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void NemoChonkKernelDispatcher::encode_pixtral_patch_merger_gather(
    void* enc_raw, NcBufferSlice feats, NcBufferSlice merged_out,
    uint32_t gh, uint32_t gw, uint32_t D, uint32_t merge_size
) const {
    if (gh == 0u || gw == 0u || D == 0u) return;
    id<MTLComputeCommandEncoder> enc = require_enc(enc_raw, "encode_pixtral_patch_merger_gather");
    const uint32_t n_merged = (gh / merge_size) * (gw / merge_size);
    NcPixtralMergerArgs args{gh, gw, D, merge_size};
    [enc setComputePipelineState:as_pso(pso_.pixtral_patch_merger_gather)];
    [enc setBuffer:as_buf(feats.buf)      offset:feats.offset      atIndex:0];
    [enc setBuffer:as_buf(merged_out.buf) offset:merged_out.offset atIndex:1];
    [enc setBytes:&args length:sizeof(args) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake((D + 127u) / 128u, n_merged, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void NemoChonkKernelDispatcher::encode_pixtral_gelu_tanh(
    void* enc_raw, NcBufferSlice x, NcBufferSlice y, uint32_t S, uint32_t dim
) const {
    if (S == 0u || dim == 0u) return;
    id<MTLComputeCommandEncoder> enc = require_enc(enc_raw, "encode_pixtral_gelu_tanh");
    NcElemArgs args{S, dim, 0.0f, 0u};
    const uint64_t total = uint64_t(S) * uint64_t(dim);
    const uint64_t work = ((dim & 7u) == 0u) ? (total >> 3u) : total;
    [enc setComputePipelineState:as_pso(pso_.pixtral_gelu_tanh)];
    [enc setBuffer:as_buf(x.buf) offset:x.offset atIndex:0];
    [enc setBuffer:as_buf(y.buf) offset:y.offset atIndex:1];
    [enc setBytes:&args length:sizeof(args) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((work + 255ULL) / 256ULL), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

} // namespace hm
