#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "hm/bailing_kernels.hpp"

#include <algorithm>
#include <stdexcept>

namespace hm {
namespace {

struct BailingEmbedArgs { uint32_t M, hidden, vocab_size, pad; };
struct BailingNormArgs { uint32_t M, hidden, do_add; float eps; };
struct BailingNormLoraArgs { uint32_t M, hidden; float lora_scale, eps; };
struct BailingLoraAArgs { uint32_t M, R_total, K, pad; };
struct BailingAffine4LoraArgs {
    uint32_t M, N, K, out_is_f32;
    uint32_t lora_num_slots, lora_slot_rows;
    float lora_scale;
    uint32_t pad;
};
struct BailingDequantArgs { uint32_t N, K, total_groups, pad; };
struct DenseArgs { uint32_t M, N, K, out_is_f32; };
struct Bf16GemmArgs { uint32_t M, N, K, out_is_f32; };
struct SwigluArgs { uint32_t M, inter, p0, p1; };
struct KdaConvArgs { uint32_t M, conv_dim, in_stride, pad; };
struct KdaStepArgs {
    uint32_t M, num_heads, head_dim, conv_dim;
    uint32_t qkvfgb_stride, slot_stride;
    float lower_bound, eps;
};
struct KdaFusedStepArgs {
    uint32_t num_slots, qkvfgb_stride, conv_slot_stride, s_slot_stride;
    float lower_bound, eps, lora_scale;
    uint32_t pad1;
};
struct KdaOutGateArgs {
    uint32_t M, num_heads, qkvfgb_stride;
    float eps, lora_scale;
    uint32_t pad0, pad1, pad2;
};
struct MlaPrepArgs {
    uint32_t M, mla_layer_idx, num_mla_layers, max_pages;
    float rope_theta, eps;
    uint32_t pad0, pad1;
};
struct MlaQAbsorbArgs { uint32_t M, num_heads; float rope_theta; uint32_t pad; };
struct MlaDecodeArgs {
    uint32_t num_slots, mla_layer_idx, num_mla_layers, max_pages;
    uint32_t num_splits;
    float attn_scale;
    uint32_t pad0, pad1;
};
struct MlaPrefillArgs {
    uint32_t M, past_len, mla_layer_idx, num_mla_layers;
    uint32_t max_pages, slot_id;
    float attn_scale;
    uint32_t pad;
};
struct MlaExpandKvArgs {
    uint32_t M, mla_layer_idx, num_mla_layers, max_pages, slot_id;
    float rope_theta;
    uint32_t pad0, pad1;
};
struct MlaFlashStdArgs {
    uint32_t M, past_len, mla_layer_idx, num_mla_layers, max_pages, slot_id;
    float attn_scale, rope_theta;
};
struct MlaOutProjArgs { uint32_t M, num_heads, pad0, pad1; };
struct BailingMoeRouteArgs {
    uint32_t M, num_experts, top_k, n_group;
    uint32_t topk_group, nax_thresh, hidden, inter;
    float scaling_factor;
    uint32_t nax_bm;
};
struct BailingMoeFusedRouteArgs {
    uint32_t hidden, inter, num_experts;
    float scaling_factor;
};
struct BailingMoeExpertArgs { uint32_t M, hidden, inter, num_experts; };
struct BailingGatherArgs { uint32_t M, hidden, top_k, pad; };
struct BailingGatherNormArgs { uint32_t M, hidden, top_k; float eps; };
struct ArgmaxArgs { uint32_t M, vocab_size, write_vals, pad; };
struct BailingLmHeadArgmaxArgs { uint32_t N, K, num_pairs, write_vals; };

static_assert(sizeof(BailingEmbedArgs) == 16);
static_assert(sizeof(BailingNormArgs) == 16);
static_assert(sizeof(BailingLoraAArgs) == 16);
struct BailingGreedyAdvanceArgs {
    uint32_t step_idx;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};

static_assert(sizeof(BailingAffine4LoraArgs) == 32);
static_assert(sizeof(BailingDequantArgs) == 16);
static_assert(sizeof(KdaConvArgs) == 16);
static_assert(sizeof(KdaStepArgs) == 32);
static_assert(sizeof(KdaOutGateArgs) == 32);
static_assert(sizeof(MlaPrepArgs) == 32);
static_assert(sizeof(MlaQAbsorbArgs) == 16);
static_assert(sizeof(MlaDecodeArgs) == 32);
static_assert(sizeof(MlaPrefillArgs) == 32);
static_assert(sizeof(MlaOutProjArgs) == 16);
static_assert(sizeof(BailingMoeRouteArgs) == 40);
static_assert(sizeof(BailingMoeExpertArgs) == 16);
static_assert(sizeof(BailingGatherArgs) == 16);
static_assert(sizeof(BailingGreedyAdvanceArgs) == 16);
static_assert(sizeof(MlaExpandKvArgs) == 32);
static_assert(sizeof(MlaFlashStdArgs) == 32);
static_assert(sizeof(BailingMoeFusedRouteArgs) == 16);
static_assert(sizeof(BailingLmHeadArgmaxArgs) == 16);

inline id<MTLComputePipelineState> as_pso(void* raw) noexcept {
    return (__bridge id<MTLComputePipelineState>)raw;
}

inline id<MTLBuffer> as_buf(void* raw) noexcept {
    return (__bridge id<MTLBuffer>)raw;
}

} // namespace

BailingKernelDispatcher::BailingKernelDispatcher(const MetalContext& ctx) : ctx_(ctx) {
    pso_.embed_affine4          = ctx_.mtl_pipeline_raw("hm_bailing_embed_affine4");
    pso_.residual_add_rmsnorm   = ctx_.mtl_pipeline_raw("hm_bailing_residual_add_rmsnorm_bf16");
    pso_.residual_add_lora_rmsnorm = ctx_.mtl_pipeline_raw("hm_bailing_residual_add_lora_rmsnorm_bf16");
    pso_.lora_a_gemv            = ctx_.mtl_pipeline_raw("hm_bailing_lora_a_gemv");
    pso_.lora_a_gemm            = ctx_.mtl_pipeline_raw("hm_bailing_lora_a_gemm");
    pso_.lora_a_nax_m64         = ctx_.mtl_pipeline_raw("hm_bailing_lora_a_nax_m64");
    pso_.a4_lora_gemv_m1        = ctx_.mtl_pipeline_raw("hm_bailing_affine4_lora_gemv_m1");
    pso_.a4_lora_gemv_m1_nr2    = ctx_.mtl_pipeline_raw("hm_bailing_affine4_lora_gemv_m1_nr2");
    pso_.a4_lora_gemv_m4        = ctx_.mtl_pipeline_raw("hm_bailing_affine4_lora_gemv_m4");
    pso_.a4_lora_gemv_m8        = ctx_.mtl_pipeline_raw("hm_bailing_affine4_lora_gemv_m8");
    pso_.dequant_a4_bf16        = ctx_.mtl_pipeline_raw("hm_bailing_dequant_affine4_to_bf16");
    pso_.a4_nax_bf16_m16        = ctx_.mtl_pipeline_raw("hm_bailing_affine4_nax_bf16_m16");
    pso_.a4_nax_bf16_m16_lora   = ctx_.mtl_pipeline_raw("hm_bailing_affine4_nax_bf16_m16_lora");
    pso_.a4_nax_bf16_m64        = ctx_.mtl_pipeline_raw("hm_bailing_affine4_nax_bf16_m64");
    pso_.a4_nax_bf16_m64_lora   = ctx_.mtl_pipeline_raw("hm_bailing_affine4_nax_bf16_m64_lora");
    pso_.nax_bf16_dynamic       = ctx_.mtl_pipeline_raw("hm_nax_bf16_dynamic");
    pso_.nax_bf16_dynamic_lora  = ctx_.mtl_pipeline_raw("hm_bailing_nax_bf16_dynamic_lora");
    pso_.lora_b_add             = ctx_.mtl_pipeline_raw("hm_bailing_lora_b_add");

    pso_.bf16_gemv_m1           = ctx_.mtl_pipeline_raw("hm_bf16_gemv_m1");
    pso_.bf16_gemv_m4           = ctx_.mtl_pipeline_raw("hm_bf16_gemv_m4");
    pso_.bf16_gemv_m8           = ctx_.mtl_pipeline_raw("hm_bailing_bf16_gemv_m8");
    pso_.bf16_nax_m16           = ctx_.mtl_pipeline_raw("hm_bf16_nax_m16");
    pso_.bf16_nax_m64           = ctx_.mtl_pipeline_raw("hm_bf16_nax_m64");
    pso_.swiglu_split           = ctx_.mtl_pipeline_raw("hm_swiglu_split_bf16");
    pso_.quant_act_i8_g64       = ctx_.mtl_pipeline_raw("hm_quantize_act_i8_g64");

    pso_.kda_conv1d             = ctx_.mtl_pipeline_raw("hm_kda_conv1d_silu");
    pso_.kda_conv1d_tiled       = ctx_.mtl_pipeline_raw("hm_kda_conv1d_silu_tiled");
    pso_.kda_conv1d_spec        = ctx_.mtl_pipeline_raw("hm_kda_conv1d_silu_spec");
    pso_.kda_conv1d_spec_batched = ctx_.mtl_pipeline_raw("hm_kda_conv1d_silu_spec_batched");
    pso_.kda_conv1d_batched     = ctx_.mtl_pipeline_raw("hm_kda_conv1d_silu_batched");
    pso_.kda_recurrent          = ctx_.mtl_pipeline_raw("hm_kda_delta_recurrent");
    pso_.kda_recurrent_spec     = ctx_.mtl_pipeline_raw("hm_kda_delta_recurrent_spec");
    pso_.kda_recurrent_spec_batched = ctx_.mtl_pipeline_raw("hm_kda_delta_recurrent_spec_batched");
    pso_.kda_recurrent_batched  = ctx_.mtl_pipeline_raw("hm_kda_delta_recurrent_batched");
    pso_.kda_conv_delta_fused   = ctx_.mtl_pipeline_raw("hm_kda_conv_delta_fused");
    pso_.kda_conv_delta_fused_batched = ctx_.mtl_pipeline_raw("hm_kda_conv_delta_fused_batched");
    pso_.kda_conv_delta_norm_gate_fused = ctx_.mtl_pipeline_raw("hm_kda_conv_delta_norm_gate_fused");
    pso_.kda_conv_delta_norm_gate_fused_batched = ctx_.mtl_pipeline_raw("hm_kda_conv_delta_norm_gate_fused_batched");
    pso_.kda_wy_prefill         = ctx_.mtl_pipeline_raw("hm_kda_wy_prefill");
    pso_.kda_wy_stage1_nax      = ctx_.mtl_pipeline_raw("hm_kda_wy_stage1_nax");
    pso_.kda_wy_stage2_nax      = ctx_.mtl_pipeline_raw("hm_kda_wy_stage2_nax");
    pso_.kda_wy_stage1_nax_bt32 = ctx_.mtl_pipeline_raw("hm_kda_wy_stage1_nax_bt32");
    pso_.kda_wy_stage2_nax_bt32 = ctx_.mtl_pipeline_raw("hm_kda_wy_stage2_nax_bt32");
    pso_.kda_norm_gate          = ctx_.mtl_pipeline_raw("hm_kda_rmsnorm_sigmoid_gate");

    pso_.mla_prep_kv_q          = ctx_.mtl_pipeline_raw("hm_mla_prep_kv_q");
    pso_.mla_q_rope_absorb_gemv = ctx_.mtl_pipeline_raw("hm_mla_q_rope_absorb_gemv");
    pso_.mla_q_rope_only        = ctx_.mtl_pipeline_raw("hm_mla_q_rope_only");
    pso_.mla_q_absorb_nax       = ctx_.mtl_pipeline_raw("hm_mla_q_absorb_nax");
    pso_.mla_decode_short       = ctx_.mtl_pipeline_raw("hm_mla_latent_decode_short");
    pso_.mla_decode_short_out_gate     = ctx_.mtl_pipeline_raw("hm_mla_latent_decode_short_out_gate");
    pso_.mla_decode_short_out_gate_8sg = ctx_.mtl_pipeline_raw("hm_mla_latent_decode_short_out_gate_8sg");
    pso_.mla_decode_splitk      = ctx_.mtl_pipeline_raw("hm_mla_latent_decode_splitk");
    pso_.mla_splitk_reduce      = ctx_.mtl_pipeline_raw("hm_mla_latent_splitk_reduce");
    pso_.mla_decode_splitk_nax  = ctx_.mtl_pipeline_raw("hm_mla_latent_decode_splitk_nax");
    pso_.mla_splitk_reduce_nax  = ctx_.mtl_pipeline_raw("hm_mla_latent_splitk_reduce_nax");
    pso_.mla_splitk_reduce_out_gate_nax    = ctx_.mtl_pipeline_raw("hm_mla_latent_splitk_reduce_out_gate_nax");
    pso_.mla_splitk_reduce_out_gate_nax_d2 = ctx_.mtl_pipeline_raw("hm_mla_latent_splitk_reduce_out_gate_nax_d2");
    pso_.mla_pack_kv_contig     = ctx_.mtl_pipeline_raw("hm_mla_pack_kv_contig");
    pso_.mla_prefill_nax_contig = ctx_.mtl_pipeline_raw("hm_mla_latent_prefill_nax_contig");
    pso_.mla_prefill_nax_paged_bm16     = ctx_.mtl_pipeline_raw("hm_mla_latent_prefill_nax_paged_bm16");
    pso_.mla_prefill_splitk_reduce_nax  = ctx_.mtl_pipeline_raw("hm_mla_latent_prefill_splitk_reduce_nax");
    pso_.mla_prefill            = ctx_.mtl_pipeline_raw("hm_mla_latent_prefill");
    pso_.mla_expand_kv_nax      = ctx_.mtl_pipeline_raw("hm_mla_expand_kv_nax");
    pso_.mla_flash_prefill_nax_std = ctx_.mtl_pipeline_raw("hm_mla_flash_prefill_nax_std");
    pso_.mla_prep_kv_q_q8       = ctx_.mtl_pipeline_raw("hm_mla_prep_kv_q_q8");
    pso_.mla_decode_short_out_gate_q8     = ctx_.mtl_pipeline_raw("hm_mla_latent_decode_short_out_gate_q8");
    pso_.mla_decode_short_out_gate_8sg_q8 = ctx_.mtl_pipeline_raw("hm_mla_latent_decode_short_out_gate_8sg_q8");
    pso_.mla_decode_splitk_nax_q8         = ctx_.mtl_pipeline_raw("hm_mla_latent_decode_splitk_nax_q8");
    pso_.mla_prefill_nax_paged_bm16_q8    = ctx_.mtl_pipeline_raw("hm_mla_latent_prefill_nax_paged_bm16_q8");
    pso_.mla_prefill_splitk_reduce_out_gate_nax = ctx_.mtl_pipeline_raw("hm_mla_latent_prefill_splitk_reduce_out_gate_nax");
    pso_.mla_pack_kv_contig_q8            = ctx_.mtl_pipeline_raw("hm_mla_pack_kv_contig_q8");
    pso_.mla_q8_unpack_ckv_kpe_window     = ctx_.mtl_pipeline_raw("hm_mla_q8_unpack_ckv_kpe_window");
    pso_.mla_decompress_kv_std_window_nax = ctx_.mtl_pipeline_raw("hm_mla_decompress_kv_std_window_nax");
    pso_.mla_q_rope_std_prep              = ctx_.mtl_pipeline_raw("hm_mla_q_rope_std_prep");
    pso_.mla_flash_prefill_std_win_nax    = ctx_.mtl_pipeline_raw("hm_mla_flash_prefill_std_win_nax");
    pso_.mla_out_proj_gate_gemv = ctx_.mtl_pipeline_raw("hm_mla_out_proj_gate_gemv");
    pso_.mla_out_proj_gate_nax  = ctx_.mtl_pipeline_raw("hm_mla_out_proj_gate_nax");

    pso_.moe_route_m1_1sg       = ctx_.mtl_pipeline_raw("hm_bailing_moe_route_m1_1sg");
    pso_.moe_route_dedup_sort   = ctx_.mtl_pipeline_raw("hm_bailing_moe_group_topk_dedup_sort");
    pso_.moe_route_parallel     = ctx_.mtl_pipeline_raw("hm_bailing_moe_group_topk_parallel");
    pso_.moe_dedup_scatter      = ctx_.mtl_pipeline_raw("hm_bailing_moe_dedup_scatter");
    pso_.moe_dedup_scatter_split = ctx_.mtl_pipeline_raw("hm_bailing_moe_dedup_scatter_split");
    pso_.shared_gu_silu_gemv    = ctx_.mtl_pipeline_raw("hm_bailing_shared_gu_silu_gemv");
    pso_.moe_gu_direct9_m1      = ctx_.mtl_pipeline_raw("hm_bailing_moe_gu_direct9_m1");
    pso_.moe_dn_sum_direct9_m1  = ctx_.mtl_pipeline_raw("hm_bailing_moe_dn_sum_direct9_m1");
    pso_.moe_gate_gemv_m1_sk3   = ctx_.mtl_pipeline_raw("hm_bailing_moe_gate_gemv_m1_sk3");
    pso_.moe_gu_direct9_route_m1 = ctx_.mtl_pipeline_raw("hm_bailing_moe_gu_direct9_route_m1");
    pso_.moe_dn_split9_f32_m1   = ctx_.mtl_pipeline_raw("hm_bailing_moe_dn_split9_f32_m1");
    pso_.moe_gather9_res_rmsnorm_m1 = ctx_.mtl_pipeline_raw("hm_bailing_moe_gather9_res_rmsnorm_m1");
    pso_.moe_gather9_only_m1    = ctx_.mtl_pipeline_raw("hm_bailing_moe_gather9_only_m1");
    pso_.moe_gu_gemv            = ctx_.mtl_pipeline_raw("hm_bailing_moe_gate_up_silu_gemv");
    pso_.moe_dn_gemv            = ctx_.mtl_pipeline_raw("hm_bailing_moe_down_gemv");
    pso_.moe_gu_nax_bf16_m16    = ctx_.mtl_pipeline_raw("hm_bailing_moe_gate_up_silu_nax_bf16_m16");
    pso_.moe_gu_nax_bf16_m32    = ctx_.mtl_pipeline_raw("hm_bailing_moe_gate_up_silu_nax_bf16_m32");
    pso_.moe_gu_nax_bf16_m64    = ctx_.mtl_pipeline_raw("hm_bailing_moe_gate_up_silu_nax_bf16_m64");
    pso_.moe_gu_split_nax_bf16_m32 = ctx_.mtl_pipeline_raw("hm_bailing_moe_gate_up_split_nax_bf16_m32");
    pso_.moe_gu_split_nax_bf16_m64 = ctx_.mtl_pipeline_raw("hm_bailing_moe_gate_up_split_nax_bf16_m64");
    pso_.moe_swiglu_merge_bf16  = ctx_.mtl_pipeline_raw("hm_bailing_moe_swiglu_merge_bf16");
    pso_.moe_dn_nax_bf16_m16    = ctx_.mtl_pipeline_raw("hm_bailing_moe_down_nax_bf16_m16");
    pso_.moe_dn_nax_bf16_m32    = ctx_.mtl_pipeline_raw("hm_bailing_moe_down_nax_bf16_m32");
    pso_.moe_dn_nax_bf16_m64    = ctx_.mtl_pipeline_raw("hm_bailing_moe_down_nax_bf16_m64");
    pso_.moe_dn_nax_bf16_adapt32 = ctx_.mtl_pipeline_raw("hm_bailing_moe_down_nax_bf16_adapt32");
    pso_.moe_dn_nax_bf16_adapt64 = ctx_.mtl_pipeline_raw("hm_bailing_moe_down_nax_bf16_adapt64");
    pso_.moe_gather_add_shared  = ctx_.mtl_pipeline_raw("hm_bailing_moe_gather_add_shared");
    pso_.moe_gather_residual_rmsnorm = ctx_.mtl_pipeline_raw("hm_bailing_moe_gather_residual_rmsnorm");
    pso_.argmax_f32             = ctx_.mtl_pipeline_raw("hm_argmax_f32");
    pso_.lm_head_argmax_m1      = ctx_.mtl_pipeline_raw("hm_bailing_lm_head_argmax_m1");
    pso_.argmax_reduce_pairs    = ctx_.mtl_pipeline_raw("hm_bailing_argmax_reduce_pairs");
    pso_.topk64_softmax_f32     = ctx_.mtl_pipeline_raw("hm_bailing_topk64_softmax_f32");
    pso_.burst_sample_f32       = ctx_.mtl_pipeline_raw("hm_bailing_burst_sample_f32");
    pso_.argmax_burst_reduce    = ctx_.mtl_pipeline_raw("hm_bailing_argmax_burst_reduce");
    pso_.lm_head_f32_tgmax_m1   = ctx_.mtl_pipeline_raw("hm_bailing_lm_head_f32_tgmax_m1");
    pso_.burst_sample_tgmax_f32 = ctx_.mtl_pipeline_raw("hm_bailing_burst_sample_tgmax_f32");
    pso_.advance_greedy_step    = ctx_.mtl_pipeline_raw("hm_bailing_advance_greedy_step");
}

void BailingKernelDispatcher::encode_embed_affine4(
    void* mtl_encoder_raw,
    void* token_ids_buf, uint64_t token_ids_off,
    const LoadedTensor& embed_w,
    void* out_buf, uint64_t out_off,
    uint32_t M
) const {
    if (M == 0u) return;
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_encoder_raw;
    const uint32_t vocab_size = static_cast<uint32_t>(embed_w.entry->shape[0]);
    const uint32_t hidden = static_cast<uint32_t>(embed_w.entry->shape[1]);
    BailingEmbedArgs args{M, hidden, vocab_size, 0u};

    [enc setComputePipelineState:as_pso(pso_.embed_affine4)];
    [enc setBuffer:as_buf(token_ids_buf) offset:token_ids_off atIndex:0];
    [enc setBuffer:as_buf(embed_w.mtl_buffer_raw) offset:embed_w.data_offset atIndex:1];
    [enc setBuffer:as_buf(embed_w.mtl_buffer_raw) offset:embed_w.sb_offset atIndex:2];
    [enc setBuffer:as_buf(out_buf) offset:out_off atIndex:3];
    [enc setBytes:&args length:sizeof(args) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void BailingKernelDispatcher::encode_residual_add_rmsnorm(
    void* mtl_encoder_raw,
    void* h_buf, uint64_t h_off,
    void* blk_buf, uint64_t blk_off,
    const LoadedTensor& norm_w,
    void* y_buf, uint64_t y_off,
    uint32_t M,
    uint32_t hidden,
    bool do_add,
    float eps
) const {
    if (M == 0u) return;
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_encoder_raw;
    BailingNormArgs args{M, hidden, do_add ? 1u : 0u, eps};

    [enc setComputePipelineState:as_pso(pso_.residual_add_rmsnorm)];
    [enc setBuffer:as_buf(h_buf) offset:h_off atIndex:0];
    [enc setBuffer:as_buf(blk_buf ? blk_buf : h_buf) offset:(blk_buf ? blk_off : h_off) atIndex:1];
    [enc setBuffer:as_buf(norm_w.mtl_buffer_raw) offset:norm_w.data_offset atIndex:2];
    [enc setBuffer:as_buf(y_buf) offset:y_off atIndex:3];
    [enc setBytes:&args length:sizeof(args) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void BailingKernelDispatcher::encode_lora_a(
    void* mtl_encoder_raw,
    void* x_buf, uint64_t x_off,
    const BailingLoraAdapter& lora,
    void* lora_h_buf, uint64_t lora_h_off,
    uint32_t M
) const {
    if (M == 0u || lora.num_slots == 0u || !lora.lora_A) return;
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_encoder_raw;
    const uint32_t R_total = lora.num_slots * 16u;
    const uint32_t K = static_cast<uint32_t>(lora.lora_A->entry->shape[1]);
    BailingLoraAArgs la{M, R_total, K, 0u};
    if (M <= 8u) {
        [enc setComputePipelineState:as_pso(pso_.lora_a_gemv)];
        [enc setBuffer:as_buf(x_buf) offset:x_off atIndex:0];
        [enc setBuffer:as_buf(lora.lora_A->mtl_buffer_raw) offset:lora.lora_A->data_offset atIndex:1];
        [enc setBuffer:as_buf(lora_h_buf) offset:lora_h_off atIndex:2];
        [enc setBytes:&la length:sizeof(la) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((R_total + 3u) >> 2u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        [enc setComputePipelineState:as_pso(pso_.lora_a_nax_m64)];
        [enc setBuffer:as_buf(x_buf) offset:x_off atIndex:0];
        [enc setBuffer:as_buf(lora.lora_A->mtl_buffer_raw) offset:lora.lora_A->data_offset atIndex:1];
        [enc setBuffer:as_buf(lora_h_buf) offset:lora_h_off atIndex:2];
        [enc setBytes:&la length:sizeof(la) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((R_total + 15u) >> 4u, (M + 63u) >> 6u, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
}

void BailingKernelDispatcher::encode_residual_add_lora_rmsnorm(
    void* mtl_encoder_raw,
    void* h_buf, uint64_t h_off,
    void* blk_buf, uint64_t blk_off,
    const BailingLoraAdapter& lora,
    void* lora_h_buf, uint64_t lora_h_off,
    const LoadedTensor& norm_w,
    void* y_buf, uint64_t y_off,
    uint32_t M,
    uint32_t hidden,
    float eps
) const {
    if (M == 0u) return;
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_encoder_raw;
    BailingNormLoraArgs args{M, hidden, lora.scale, eps};
    [enc setComputePipelineState:as_pso(pso_.residual_add_lora_rmsnorm)];
    [enc setBuffer:as_buf(h_buf) offset:h_off atIndex:0];
    [enc setBuffer:as_buf(blk_buf) offset:blk_off atIndex:1];
    [enc setBuffer:as_buf(lora_h_buf) offset:lora_h_off atIndex:2];
    [enc setBuffer:as_buf(lora.lora_B->mtl_buffer_raw) offset:lora.lora_B->data_offset atIndex:3];
    [enc setBuffer:as_buf(norm_w.mtl_buffer_raw) offset:norm_w.data_offset atIndex:4];
    [enc setBuffer:as_buf(y_buf) offset:y_off atIndex:5];
    [enc setBytes:&args length:sizeof(args) atIndex:6];
    const uint32_t tpg = (M <= 8u && (hidden & 63u) == 0u && hidden <= 2048u) ? (hidden >> 1u) : 128u;
    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(tpg, 1, 1)];
}

void BailingKernelDispatcher::encode_affine4_lora_linear(
    void* mtl_encoder_raw,
    void* x_buf, uint64_t x_off,
    const LoadedTensor& weight,
    const BailingLoraAdapter* lora,
    void* lora_h_buf, uint64_t lora_h_off,
    void* w_bf16_scratch, uint64_t w_bf16_off,
    void* y_bf16_buf, uint64_t y_bf16_off,
    void* y_f32_buf, uint64_t y_f32_off,
    uint32_t M,
    bool out_is_f32,
    bool lora_a_precomputed
) const {
    if (M == 0u) return;
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_encoder_raw;
    const uint32_t N = static_cast<uint32_t>(weight.entry->shape[0]);
    const uint32_t K = static_cast<uint32_t>(weight.entry->shape[1]);

    const bool has_lora = (lora != nullptr && lora->num_slots > 0u &&
                           lora->lora_A != nullptr && lora->lora_B != nullptr);
    const uint32_t R_total = has_lora ? (lora->num_slots * 16u) : 0u;

    id<MTLBuffer> y_bf = as_buf(y_bf16_buf ? y_bf16_buf : y_f32_buf);
    uint64_t y_bf_o = y_bf16_buf ? y_bf16_off : y_f32_off;
    id<MTLBuffer> y_f32 = as_buf(y_f32_buf ? y_f32_buf : y_bf16_buf);
    uint64_t y_f32_o = y_f32_buf ? y_f32_off : y_bf16_off;

    // ------------------------------------------------------------------------
    // Path 1: Decode / Small-Batch M <= 8
    //   - M == 1             : 32-lane uint2 factored GEMV (592 GB/s lm_head, 511 GB/s qkvfgb, 436 GB/s o_proj!)
    //   - 2 <= M <= 8, N>=3072: Zero-scratch 64 TFLOPS BF16 NAX_m16 (+ fused LoRA-B epilogue -> 2.7x faster at C=8!)
    //   - 2 <= M <= 8, N<3072 : 32-lane uint2 unpack-once GEMV (full 40-core saturation!)
    // ------------------------------------------------------------------------
    if (M <= 8u) {
        if (has_lora && !lora_a_precomputed) {
            BailingLoraAArgs la{M, R_total, K, 0u};
            [enc setComputePipelineState:as_pso(pso_.lora_a_gemv)];
            [enc setBuffer:as_buf(x_buf) offset:x_off atIndex:0];
            [enc setBuffer:as_buf(lora->lora_A->mtl_buffer_raw) offset:lora->lora_A->data_offset atIndex:1];
            [enc setBuffer:as_buf(lora_h_buf) offset:lora_h_off atIndex:2];
            [enc setBytes:&la length:sizeof(la) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((R_total + 3u) >> 2u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }

        BailingAffine4LoraArgs args{
            M, N, K, out_is_f32 ? 1u : 0u,
            has_lora ? lora->num_slots : 0u,
            has_lora ? lora->slot_rows : 0u,
            has_lora ? lora->scale : 0.0f,
            0u
        };

        if (M >= 2u && N >= 3072u) {
            if (has_lora) {
                [enc setComputePipelineState:as_pso(pso_.a4_nax_bf16_m16_lora)];
                [enc setBuffer:as_buf(x_buf) offset:x_off atIndex:0];
                [enc setBuffer:as_buf(weight.mtl_buffer_raw) offset:weight.data_offset atIndex:1];
                [enc setBuffer:as_buf(weight.mtl_buffer_raw) offset:weight.sb_offset atIndex:2];
                [enc setBuffer:as_buf(lora_h_buf) offset:lora_h_off atIndex:3];
                [enc setBuffer:as_buf(lora->lora_B->mtl_buffer_raw) offset:lora->lora_B->data_offset atIndex:4];
                [enc setBuffer:y_bf offset:y_bf_o atIndex:5];
                [enc setBuffer:y_f32 offset:y_f32_o atIndex:6];
                [enc setBytes:&args length:sizeof(args) atIndex:7];
            } else {
                [enc setComputePipelineState:as_pso(pso_.a4_nax_bf16_m16)];
                [enc setBuffer:as_buf(x_buf) offset:x_off atIndex:0];
                [enc setBuffer:as_buf(weight.mtl_buffer_raw) offset:weight.data_offset atIndex:1];
                [enc setBuffer:as_buf(weight.mtl_buffer_raw) offset:weight.sb_offset atIndex:2];
                [enc setBuffer:y_bf offset:y_bf_o atIndex:3];
                [enc setBuffer:y_f32 offset:y_f32_o atIndex:4];
                [enc setBytes:&args length:sizeof(args) atIndex:5];
            }
            [enc dispatchThreadgroups:MTLSizeMake((N + 63u) >> 6u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }

        const bool use_m1_nr2 = (M == 1u && N >= 1536u);
        void* pso = (M == 1u) ? (use_m1_nr2 ? pso_.a4_lora_gemv_m1 : pso_.a4_lora_gemv_m1_nr2)
                  : (M <= 4u) ? pso_.a4_lora_gemv_m4
                              : pso_.a4_lora_gemv_m8;
        const uint32_t rows_per_tg = (M == 1u) ? (use_m1_nr2 ? 8u : 4u)
                                   : (M <= 4u) ? 8u
                                               : 4u;
        [enc setComputePipelineState:as_pso(pso)];
        [enc setBuffer:as_buf(x_buf) offset:x_off atIndex:0];
        [enc setBuffer:as_buf(weight.mtl_buffer_raw) offset:weight.data_offset atIndex:1];
        [enc setBuffer:as_buf(weight.mtl_buffer_raw) offset:weight.sb_offset atIndex:2];
        [enc setBuffer:as_buf(has_lora ? lora_h_buf : x_buf) offset:(has_lora ? lora_h_off : 0) atIndex:3];
        [enc setBuffer:as_buf(has_lora ? lora->lora_B->mtl_buffer_raw : weight.mtl_buffer_raw)
                offset:(has_lora ? lora->lora_B->data_offset : 0) atIndex:4];
        [enc setBuffer:y_bf offset:y_bf_o atIndex:5];
        [enc setBuffer:y_f32 offset:y_f32_o atIndex:6];
        [enc setBytes:&args length:sizeof(args) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake((N + rows_per_tg - 1u) / rows_per_tg, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }

    // ------------------------------------------------------------------------
    // Path 2: Prefill / Batch M >= 9 -> Wave 3 Fused BF16 NAX + NAX LoRA-B Epilogue!
    //   - 9 <= M < 48 : Zero-scratch a4_nax_bf16_m16{_lora} (also covers C=16..32!)
    //   - 48 <= M <= 256 (with LoRA) or insufficient BF16 scratch:
    //       Zero-scratch pipelined a4_nax_bf16_m64{_lora} (ZERO w_bf16 & ZERO lora_b_add!)
    //   - M > 256 with LoRA & w_bf16_scratch:
    //       Wave 1: dequant_a4_bf16 || lora_a_nax_m64 -> Wave 2: nax_bf16_dynamic_lora (64 TF peak, ZERO lora_b_add!)
    //   - M >= 48 without LoRA & w_bf16_scratch:
    //       dequant_a4_bf16 -> hm_nax_bf16_dynamic (64.3 TF peak!)
    // ------------------------------------------------------------------------
    BailingAffine4LoraArgs fargs{
        M, N, K, out_is_f32 ? 1u : 0u,
        has_lora ? lora->num_slots : 0u,
        has_lora ? lora->slot_rows : 0u,
        has_lora ? lora->scale : 0.0f,
        0u
    };

    if (M < 48u) {
        if (has_lora && !lora_a_precomputed) {
            BailingLoraAArgs la{M, R_total, K, 0u};
            [enc setComputePipelineState:as_pso(pso_.lora_a_nax_m64)];
            [enc setBuffer:as_buf(x_buf) offset:x_off atIndex:0];
            [enc setBuffer:as_buf(lora->lora_A->mtl_buffer_raw) offset:lora->lora_A->data_offset atIndex:1];
            [enc setBuffer:as_buf(lora_h_buf) offset:lora_h_off atIndex:2];
            [enc setBytes:&la length:sizeof(la) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((R_total + 15u) >> 4u, (M + 63u) >> 6u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
        if (has_lora) {
            [enc setComputePipelineState:as_pso(pso_.a4_nax_bf16_m16_lora)];
            [enc setBuffer:as_buf(x_buf) offset:x_off atIndex:0];
            [enc setBuffer:as_buf(weight.mtl_buffer_raw) offset:weight.data_offset atIndex:1];
            [enc setBuffer:as_buf(weight.mtl_buffer_raw) offset:weight.sb_offset atIndex:2];
            [enc setBuffer:as_buf(lora_h_buf) offset:lora_h_off atIndex:3];
            [enc setBuffer:as_buf(lora->lora_B->mtl_buffer_raw) offset:lora->lora_B->data_offset atIndex:4];
            [enc setBuffer:y_bf offset:y_bf_o atIndex:5];
            [enc setBuffer:y_f32 offset:y_f32_o atIndex:6];
            [enc setBytes:&fargs length:sizeof(fargs) atIndex:7];
        } else {
            [enc setComputePipelineState:as_pso(pso_.a4_nax_bf16_m16)];
            [enc setBuffer:as_buf(x_buf) offset:x_off atIndex:0];
            [enc setBuffer:as_buf(weight.mtl_buffer_raw) offset:weight.data_offset atIndex:1];
            [enc setBuffer:as_buf(weight.mtl_buffer_raw) offset:weight.sb_offset atIndex:2];
            [enc setBuffer:y_bf offset:y_bf_o atIndex:3];
            [enc setBuffer:y_f32 offset:y_f32_o atIndex:4];
            [enc setBytes:&fargs length:sizeof(fargs) atIndex:5];
        }
        [enc dispatchThreadgroups:MTLSizeMake((N + 63u) >> 6u, (M + 15u) >> 4u, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }

    // The full LM head can be much larger than the per-layer dequantization
    // buffer. Use on-chip unpacking whenever the entire matrix won't fit.
    const uint64_t scratch_bytes = [as_buf(w_bf16_scratch) length];
    const bool use_zero_scratch_m64 = (has_lora && M <= 256u) ||
        w_bf16_off > scratch_bytes ||
        uint64_t(N) * K > (scratch_bytes - w_bf16_off) / sizeof(uint16_t);
    if (use_zero_scratch_m64) {
        if (has_lora && !lora_a_precomputed) {
            BailingLoraAArgs la{M, R_total, K, 0u};
            [enc setComputePipelineState:as_pso(pso_.lora_a_nax_m64)];
            [enc setBuffer:as_buf(x_buf) offset:x_off atIndex:0];
            [enc setBuffer:as_buf(lora->lora_A->mtl_buffer_raw) offset:lora->lora_A->data_offset atIndex:1];
            [enc setBuffer:as_buf(lora_h_buf) offset:lora_h_off atIndex:2];
            [enc setBytes:&la length:sizeof(la) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((R_total + 15u) >> 4u, (M + 63u) >> 6u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
        if (has_lora) {
            [enc setComputePipelineState:as_pso(pso_.a4_nax_bf16_m64_lora)];
            [enc setBuffer:as_buf(x_buf) offset:x_off atIndex:0];
            [enc setBuffer:as_buf(weight.mtl_buffer_raw) offset:weight.data_offset atIndex:1];
            [enc setBuffer:as_buf(weight.mtl_buffer_raw) offset:weight.sb_offset atIndex:2];
            [enc setBuffer:as_buf(lora_h_buf) offset:lora_h_off atIndex:3];
            [enc setBuffer:as_buf(lora->lora_B->mtl_buffer_raw) offset:lora->lora_B->data_offset atIndex:4];
            [enc setBuffer:y_bf offset:y_bf_o atIndex:5];
            [enc setBuffer:y_f32 offset:y_f32_o atIndex:6];
            [enc setBytes:&fargs length:sizeof(fargs) atIndex:7];
        } else {
            [enc setComputePipelineState:as_pso(pso_.a4_nax_bf16_m64)];
            [enc setBuffer:as_buf(x_buf) offset:x_off atIndex:0];
            [enc setBuffer:as_buf(weight.mtl_buffer_raw) offset:weight.data_offset atIndex:1];
            [enc setBuffer:as_buf(weight.mtl_buffer_raw) offset:weight.sb_offset atIndex:2];
            [enc setBuffer:y_bf offset:y_bf_o atIndex:3];
            [enc setBuffer:y_f32 offset:y_f32_o atIndex:4];
            [enc setBytes:&fargs length:sizeof(fargs) atIndex:5];
        }
        [enc dispatchThreadgroups:MTLSizeMake((N + 63u) >> 6u, (M + 63u) >> 6u, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }

    // Large-M (M > 256 with LoRA, or M >= 48 without LoRA): dequant || lora_a_nax_m64 -> dynamic-K NAX (+ fused LoRA-B!)
    const uint32_t total_groups = N * (K >> 6u);
    BailingDequantArgs dq{N, K, total_groups, 0u};
    [enc setComputePipelineState:as_pso(pso_.dequant_a4_bf16)];
    [enc setBuffer:as_buf(weight.mtl_buffer_raw) offset:weight.data_offset atIndex:0];
    [enc setBuffer:as_buf(weight.mtl_buffer_raw) offset:weight.sb_offset atIndex:1];
    [enc setBuffer:as_buf(w_bf16_scratch) offset:w_bf16_off atIndex:2];
    [enc setBytes:&dq length:sizeof(dq) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((total_groups + 31u) >> 5u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    if (has_lora && !lora_a_precomputed) {
        BailingLoraAArgs la{M, R_total, K, 0u};
        [enc setComputePipelineState:as_pso(pso_.lora_a_nax_m64)];
        [enc setBuffer:as_buf(x_buf) offset:x_off atIndex:0];
        [enc setBuffer:as_buf(lora->lora_A->mtl_buffer_raw) offset:lora->lora_A->data_offset atIndex:1];
        [enc setBuffer:as_buf(lora_h_buf) offset:lora_h_off atIndex:2];
        [enc setBytes:&la length:sizeof(la) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((R_total + 15u) >> 4u, (M + 63u) >> 6u, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    if (has_lora) {
        [enc setComputePipelineState:as_pso(pso_.nax_bf16_dynamic_lora)];
        [enc setBuffer:as_buf(x_buf) offset:x_off atIndex:0];
        [enc setBuffer:as_buf(w_bf16_scratch) offset:w_bf16_off atIndex:1];
        [enc setBuffer:as_buf(lora_h_buf) offset:lora_h_off atIndex:2];
        [enc setBuffer:as_buf(lora->lora_B->mtl_buffer_raw) offset:lora->lora_B->data_offset atIndex:3];
        [enc setBuffer:y_bf offset:y_bf_o atIndex:4];
        [enc setBuffer:y_f32 offset:y_f32_o atIndex:5];
        [enc setBytes:&fargs length:sizeof(fargs) atIndex:6];
    } else {
        DenseArgs da{M, N, K, out_is_f32 ? 1u : 0u};
        [enc setComputePipelineState:as_pso(pso_.nax_bf16_dynamic)];
        [enc setBuffer:as_buf(x_buf) offset:x_off atIndex:0];
        [enc setBuffer:as_buf(w_bf16_scratch) offset:w_bf16_off atIndex:1];
        [enc setBuffer:y_bf offset:y_bf_o atIndex:2];
        [enc setBuffer:y_f32 offset:y_f32_o atIndex:3];
        [enc setBytes:&da length:sizeof(da) atIndex:4];
    }
    [enc dispatchThreadgroups:MTLSizeMake((N + 63u) >> 6u, (M + 63u) >> 6u, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void BailingKernelDispatcher::encode_bf16_linear(
    void* mtl_encoder_raw,
    void* x_buf, uint64_t x_off,
    const LoadedTensor& weight,
    void* y_bf16_buf, uint64_t y_bf16_off,
    void* y_f32_buf, uint64_t y_f32_off,
    uint32_t M,
    bool out_is_f32
) const {
    if (M == 0u) return;
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_encoder_raw;
    const uint32_t N = static_cast<uint32_t>(weight.entry->shape[0]);
    const uint32_t K = static_cast<uint32_t>(weight.entry->shape[1]);
    Bf16GemmArgs args{M, N, K, out_is_f32 ? 1u : 0u};

    id<MTLBuffer> y_bf = as_buf(y_bf16_buf ? y_bf16_buf : y_f32_buf);
    uint64_t y_bf_o = y_bf16_buf ? y_bf16_off : y_f32_off;
    id<MTLBuffer> y_f32 = as_buf(y_f32_buf ? y_f32_buf : y_bf16_buf);
    uint64_t y_f32_o = y_f32_buf ? y_f32_off : y_bf16_off;

    if (M <= 8u) {
        void* pso = (M == 1u) ? pso_.bf16_gemv_m1
                  : (M <= 4u) ? pso_.bf16_gemv_m4
                              : pso_.bf16_gemv_m8;
        [enc setComputePipelineState:as_pso(pso)];
        [enc setBuffer:as_buf(x_buf) offset:x_off atIndex:0];
        [enc setBuffer:as_buf(weight.mtl_buffer_raw) offset:weight.data_offset atIndex:1];
        [enc setBuffer:y_bf offset:y_bf_o atIndex:2];
        [enc setBuffer:y_f32 offset:y_f32_o atIndex:3];
        [enc setBytes:&args length:sizeof(args) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((N + 3u) >> 2u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else if (M <= 32u) {
        [enc setComputePipelineState:as_pso(pso_.bf16_nax_m16)];
        [enc setBuffer:as_buf(x_buf) offset:x_off atIndex:0];
        [enc setBuffer:as_buf(weight.mtl_buffer_raw) offset:weight.data_offset atIndex:1];
        [enc setBuffer:y_bf offset:y_bf_o atIndex:2];
        [enc setBuffer:y_f32 offset:y_f32_o atIndex:3];
        [enc setBytes:&args length:sizeof(args) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((N + 63u) >> 6u, (M + 15u) >> 4u, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        [enc setComputePipelineState:as_pso(pso_.bf16_nax_m64)];
        [enc setBuffer:as_buf(x_buf) offset:x_off atIndex:0];
        [enc setBuffer:as_buf(weight.mtl_buffer_raw) offset:weight.data_offset atIndex:1];
        [enc setBuffer:y_bf offset:y_bf_o atIndex:2];
        [enc setBuffer:y_f32 offset:y_f32_o atIndex:3];
        [enc setBytes:&args length:sizeof(args) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((N + 63u) >> 6u, (M + 63u) >> 6u, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
}

void BailingKernelDispatcher::encode_swiglu_split(
    void* mtl_encoder_raw,
    void* gate_up_buf, uint64_t gate_up_off,
    void* out_buf, uint64_t out_off,
    uint32_t M,
    uint32_t inter
) const {
    if (M == 0u) return;
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_encoder_raw;
    SwigluArgs args{M, inter, 0u, 0u};
    [enc setComputePipelineState:as_pso(pso_.swiglu_split)];
    [enc setBuffer:as_buf(gate_up_buf) offset:gate_up_off atIndex:0];
    [enc setBuffer:as_buf(out_buf) offset:out_off atIndex:1];
    [enc setBytes:&args length:sizeof(args) atIndex:2];
    [enc dispatchThreads:MTLSizeMake(inter, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void BailingKernelDispatcher::encode_kda_conv1d_silu(
    void* mtl_encoder_raw,
    void* qkvfgb_buf, uint64_t qkvfgb_off,
    const LoadedTensor& conv_w,
    void* conv_state_buf, uint64_t conv_state_off,
    void* qkv_out_buf, uint64_t qkv_out_off,
    uint32_t M,
    uint32_t conv_dim,
    uint32_t in_stride,
    void* conv_out_buf, uint64_t conv_out_off
) const {
    if (M == 0u) return;
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_encoder_raw;
    KdaConvArgs args{M, conv_dim, in_stride, 0u};
    const bool use_tiled = (conv_out_buf != nullptr &&
                            (conv_out_buf != conv_state_buf || conv_out_off != conv_state_off));
    if (use_tiled) {
        [enc setComputePipelineState:as_pso(pso_.kda_conv1d_tiled)];
        [enc setBuffer:as_buf(qkvfgb_buf) offset:qkvfgb_off atIndex:0];
        [enc setBuffer:as_buf(conv_w.mtl_buffer_raw) offset:conv_w.data_offset atIndex:1];
        [enc setBuffer:as_buf(conv_state_buf) offset:conv_state_off atIndex:2];
        [enc setBuffer:as_buf(conv_out_buf) offset:conv_out_off atIndex:3];
        [enc setBuffer:as_buf(qkv_out_buf) offset:qkv_out_off atIndex:4];
        [enc setBytes:&args length:sizeof(args) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((conv_dim + 127u) >> 7u, (M + 63u) >> 6u, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }
    [enc setComputePipelineState:as_pso(pso_.kda_conv1d)];
    [enc setBuffer:as_buf(qkvfgb_buf) offset:qkvfgb_off atIndex:0];
    [enc setBuffer:as_buf(conv_w.mtl_buffer_raw) offset:conv_w.data_offset atIndex:1];
    [enc setBuffer:as_buf(conv_state_buf) offset:conv_state_off atIndex:2];
    [enc setBuffer:as_buf(qkv_out_buf) offset:qkv_out_off atIndex:3];
    [enc setBytes:&args length:sizeof(args) atIndex:4];
    [enc dispatchThreads:MTLSizeMake(conv_dim, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void BailingKernelDispatcher::encode_kda_conv1d_silu_batched(
    void* mtl_encoder_raw,
    void* qkvfgb_buf, uint64_t qkvfgb_off,
    const LoadedTensor& conv_w,
    void* conv_state_pool_buf, uint64_t conv_state_layer_off,
    void* slot_ids_buf, uint64_t slot_ids_off,
    void* qkv_out_buf, uint64_t qkv_out_off,
    uint32_t num_slots,
    uint32_t slot_stride_elems,
    uint32_t conv_dim,
    uint32_t in_stride
) const {
    if (num_slots == 0u) return;
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_encoder_raw;
    KdaConvArgs args{num_slots, conv_dim, in_stride, slot_stride_elems};
    [enc setComputePipelineState:as_pso(pso_.kda_conv1d_batched)];
    [enc setBuffer:as_buf(qkvfgb_buf) offset:qkvfgb_off atIndex:0];
    [enc setBuffer:as_buf(conv_w.mtl_buffer_raw) offset:conv_w.data_offset atIndex:1];
    [enc setBuffer:as_buf(conv_state_pool_buf) offset:conv_state_layer_off atIndex:2];
    [enc setBuffer:as_buf(slot_ids_buf) offset:slot_ids_off atIndex:3];
    [enc setBuffer:as_buf(qkv_out_buf) offset:qkv_out_off atIndex:4];
    [enc setBytes:&args length:sizeof(args) atIndex:5];
    [enc dispatchThreads:MTLSizeMake(conv_dim, num_slots, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void BailingKernelDispatcher::encode_kda_delta(
    void* mtl_encoder_raw,
    void* qkv_conv_buf, uint64_t qkv_conv_off,
    void* qkvfgb_buf, uint64_t qkvfgb_off,
    const LoadedTensor& a_log,
    const LoadedTensor& dt_bias,
    void* s_state_buf, uint64_t s_state_off,
    void* core_out_buf, uint64_t core_out_off,
    uint32_t M,
    bool use_wy_prefill,
    float lower_bound,
    float eps,
    void* wy_scratch_buf, uint64_t wy_scratch_off
) const {
    if (M == 0u) return;
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_encoder_raw;
    KdaStepArgs args{M, 16u, 128u, 6144u, 10256u, 0u, lower_bound, eps};
    const bool use_wy = (use_wy_prefill && M >= 16u);
    if (use_wy && wy_scratch_buf != nullptr) {
        // Wave 3 Track B: Overflow-Proof 2-Stage BT=32 BF16 NAX WY-KDA (1.60-1.76x faster than BT=16!)
        // Scratch layout inside wy_scratch_buf: 16,384 * M + 40,960 * num_chunks bytes (fits inside sc.moe_slot_out for all M >= 6!)
        const uint64_t num_chunks = (uint64_t(M) + 31u) >> 5u;
        const uint64_t mat_bytes = uint64_t(M) * 2048u * 2u; // [M, 2048] BF16
        const uint64_t w_off    = wy_scratch_off + 0u;
        const uint64_t u_off    = wy_scratch_off + mat_bytes;
        const uint64_t kdec_off = wy_scratch_off + 2u * mat_bytes;
        const uint64_t qdec_off = wy_scratch_off + 3u * mat_bytes;
        const uint64_t el_off   = wy_scratch_off + 4u * mat_bytes;
        const uint64_t aqk_off  = el_off + num_chunks * 16u * 128u * sizeof(float);

        [enc setComputePipelineState:as_pso(pso_.kda_wy_stage1_nax_bt32)];
        [enc setBuffer:as_buf(qkv_conv_buf) offset:qkv_conv_off atIndex:0];
        [enc setBuffer:as_buf(qkvfgb_buf) offset:qkvfgb_off atIndex:1];
        [enc setBuffer:as_buf(a_log.mtl_buffer_raw) offset:a_log.data_offset atIndex:2];
        [enc setBuffer:as_buf(dt_bias.mtl_buffer_raw) offset:dt_bias.data_offset atIndex:3];
        [enc setBuffer:as_buf(wy_scratch_buf) offset:w_off atIndex:4];
        [enc setBuffer:as_buf(wy_scratch_buf) offset:u_off atIndex:5];
        [enc setBuffer:as_buf(wy_scratch_buf) offset:kdec_off atIndex:6];
        [enc setBuffer:as_buf(wy_scratch_buf) offset:qdec_off atIndex:7];
        [enc setBuffer:as_buf(wy_scratch_buf) offset:el_off atIndex:8];
        [enc setBuffer:as_buf(wy_scratch_buf) offset:aqk_off atIndex:9];
        [enc setBytes:&args length:sizeof(args) atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake(num_chunks, 16, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        [enc setComputePipelineState:as_pso(pso_.kda_wy_stage2_nax_bt32)];
        [enc setBuffer:as_buf(wy_scratch_buf) offset:w_off atIndex:0];
        [enc setBuffer:as_buf(wy_scratch_buf) offset:u_off atIndex:1];
        [enc setBuffer:as_buf(wy_scratch_buf) offset:kdec_off atIndex:2];
        [enc setBuffer:as_buf(wy_scratch_buf) offset:qdec_off atIndex:3];
        [enc setBuffer:as_buf(wy_scratch_buf) offset:el_off atIndex:4];
        [enc setBuffer:as_buf(wy_scratch_buf) offset:aqk_off atIndex:5];
        [enc setBuffer:as_buf(s_state_buf) offset:s_state_off atIndex:6];
        [enc setBuffer:as_buf(core_out_buf) offset:core_out_off atIndex:7];
        [enc setBytes:&args length:sizeof(args) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(4, 16, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }
    [enc setComputePipelineState:as_pso(use_wy ? pso_.kda_wy_prefill : pso_.kda_recurrent)];
    [enc setBuffer:as_buf(qkv_conv_buf) offset:qkv_conv_off atIndex:0];
    [enc setBuffer:as_buf(qkvfgb_buf) offset:qkvfgb_off atIndex:1];
    [enc setBuffer:as_buf(a_log.mtl_buffer_raw) offset:a_log.data_offset atIndex:2];
    [enc setBuffer:as_buf(dt_bias.mtl_buffer_raw) offset:dt_bias.data_offset atIndex:3];
    [enc setBuffer:as_buf(s_state_buf) offset:s_state_off atIndex:4];
    [enc setBuffer:as_buf(core_out_buf) offset:core_out_off atIndex:5];
    [enc setBytes:&args length:sizeof(args) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(4, 16, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void BailingKernelDispatcher::encode_kda_conv1d_silu_spec(
    void* mtl_encoder_raw,
    void* qkvfgb_buf, uint64_t qkvfgb_off,
    const LoadedTensor& conv_w,
    void* conv_in_buf, uint64_t conv_in_off,
    void* conv_out_buf, uint64_t conv_out_off,
    void* conv_snaps_buf, uint64_t conv_snaps_layer_off,
    void* qkv_out_buf, uint64_t qkv_out_off,
    uint32_t M,
    uint32_t snap_slot_stride_elems,
    uint32_t conv_dim,
    uint32_t in_stride
) const {
    if (M == 0u) return;
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_encoder_raw;
    KdaConvArgs args{M, conv_dim, in_stride, snap_slot_stride_elems};
    [enc setComputePipelineState:as_pso(pso_.kda_conv1d_spec)];
    [enc setBuffer:as_buf(qkvfgb_buf) offset:qkvfgb_off atIndex:0];
    [enc setBuffer:as_buf(conv_w.mtl_buffer_raw) offset:conv_w.data_offset atIndex:1];
    [enc setBuffer:as_buf(conv_in_buf) offset:conv_in_off atIndex:2];
    [enc setBuffer:as_buf(conv_out_buf) offset:conv_out_off atIndex:3];
    [enc setBuffer:as_buf(conv_snaps_buf) offset:conv_snaps_layer_off atIndex:4];
    [enc setBuffer:as_buf(qkv_out_buf) offset:qkv_out_off atIndex:5];
    [enc setBytes:&args length:sizeof(args) atIndex:6];
    [enc dispatchThreads:MTLSizeMake(conv_dim, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void BailingKernelDispatcher::encode_kda_delta_spec(
    void* mtl_encoder_raw,
    void* qkv_conv_buf, uint64_t qkv_conv_off,
    void* qkvfgb_buf, uint64_t qkvfgb_off,
    const LoadedTensor& a_log,
    const LoadedTensor& dt_bias,
    void* s_state_buf, uint64_t s_state_off,
    void* s_snaps_buf, uint64_t s_snaps_layer_off,
    void* core_out_buf, uint64_t core_out_off,
    uint32_t M,
    uint32_t snap_slot_stride_elems,
    float lower_bound,
    float eps
) const {
    if (M == 0u) return;
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_encoder_raw;
    KdaStepArgs args{M, 16u, 128u, 6144u, 10256u, snap_slot_stride_elems, lower_bound, eps};
    [enc setComputePipelineState:as_pso(pso_.kda_recurrent_spec)];
    [enc setBuffer:as_buf(qkv_conv_buf) offset:qkv_conv_off atIndex:0];
    [enc setBuffer:as_buf(qkvfgb_buf) offset:qkvfgb_off atIndex:1];
    [enc setBuffer:as_buf(a_log.mtl_buffer_raw) offset:a_log.data_offset atIndex:2];
    [enc setBuffer:as_buf(dt_bias.mtl_buffer_raw) offset:dt_bias.data_offset atIndex:3];
    [enc setBuffer:as_buf(s_state_buf) offset:s_state_off atIndex:4];
    [enc setBuffer:as_buf(s_snaps_buf) offset:s_snaps_layer_off atIndex:5];
    [enc setBuffer:as_buf(core_out_buf) offset:core_out_off atIndex:6];
    [enc setBytes:&args length:sizeof(args) atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(4, 16, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void BailingKernelDispatcher::encode_kda_conv1d_silu_spec_batched(
    void* mtl_encoder_raw,
    void* qkvfgb_buf, uint64_t qkvfgb_off,
    const LoadedTensor& conv_w,
    void* conv_bank0_buf, uint64_t conv_bank0_layer_off,
    void* conv_bank1_buf, uint64_t conv_bank1_layer_off,
    void* conv_snaps_buf, uint64_t conv_snaps_layer_off,
    void* slot_descs_buf, uint64_t slot_descs_off,
    void* qkv_out_buf, uint64_t qkv_out_off,
    uint32_t num_slots,
    uint32_t slot_stride_elems,
    uint32_t conv_dim,
    uint32_t in_stride
) const {
    if (num_slots == 0u) return;
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_encoder_raw;
    KdaConvArgs args{num_slots, conv_dim, in_stride, slot_stride_elems};
    [enc setComputePipelineState:as_pso(pso_.kda_conv1d_spec_batched)];
    [enc setBuffer:as_buf(qkvfgb_buf) offset:qkvfgb_off atIndex:0];
    [enc setBuffer:as_buf(conv_w.mtl_buffer_raw) offset:conv_w.data_offset atIndex:1];
    [enc setBuffer:as_buf(conv_bank0_buf) offset:conv_bank0_layer_off atIndex:2];
    [enc setBuffer:as_buf(conv_bank1_buf) offset:conv_bank1_layer_off atIndex:3];
    [enc setBuffer:as_buf(conv_snaps_buf) offset:conv_snaps_layer_off atIndex:4];
    [enc setBuffer:as_buf(slot_descs_buf) offset:slot_descs_off atIndex:5];
    [enc setBuffer:as_buf(qkv_out_buf) offset:qkv_out_off atIndex:6];
    [enc setBytes:&args length:sizeof(args) atIndex:7];
    [enc dispatchThreads:MTLSizeMake(conv_dim, num_slots, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void BailingKernelDispatcher::encode_kda_delta_spec_batched(
    void* mtl_encoder_raw,
    void* qkv_conv_buf, uint64_t qkv_conv_off,
    void* qkvfgb_buf, uint64_t qkvfgb_off,
    const LoadedTensor& a_log,
    const LoadedTensor& dt_bias,
    void* s_pool_buf, uint64_t s_layer_off,
    void* s_snaps_buf, uint64_t s_snaps_layer_off,
    void* slot_descs_buf, uint64_t slot_descs_off,
    void* core_out_buf, uint64_t core_out_off,
    uint32_t num_slots,
    uint32_t slot_stride_elems,
    float lower_bound,
    float eps
) const {
    if (num_slots == 0u) return;
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_encoder_raw;
    KdaStepArgs args{num_slots, 16u, 128u, 6144u, 10256u, slot_stride_elems, lower_bound, eps};
    [enc setComputePipelineState:as_pso(pso_.kda_recurrent_spec_batched)];
    [enc setBuffer:as_buf(qkv_conv_buf) offset:qkv_conv_off atIndex:0];
    [enc setBuffer:as_buf(qkvfgb_buf) offset:qkvfgb_off atIndex:1];
    [enc setBuffer:as_buf(a_log.mtl_buffer_raw) offset:a_log.data_offset atIndex:2];
    [enc setBuffer:as_buf(dt_bias.mtl_buffer_raw) offset:dt_bias.data_offset atIndex:3];
    [enc setBuffer:as_buf(s_pool_buf) offset:s_layer_off atIndex:4];
    [enc setBuffer:as_buf(s_snaps_buf) offset:s_snaps_layer_off atIndex:5];
    [enc setBuffer:as_buf(slot_descs_buf) offset:slot_descs_off atIndex:6];
    [enc setBuffer:as_buf(core_out_buf) offset:core_out_off atIndex:7];
    [enc setBytes:&args length:sizeof(args) atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake(4, 16, num_slots) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void BailingKernelDispatcher::encode_kda_delta_batched(
    void* mtl_encoder_raw,
    void* qkv_conv_buf, uint64_t qkv_conv_off,
    void* qkvfgb_buf, uint64_t qkvfgb_off,
    const LoadedTensor& a_log,
    const LoadedTensor& dt_bias,
    void* s_pool_buf, uint64_t s_layer_off,
    void* slot_ids_buf, uint64_t slot_ids_off,
    void* core_out_buf, uint64_t core_out_off,
    uint32_t num_slots,
    uint32_t slot_stride_elems,
    float lower_bound,
    float eps
) const {
    if (num_slots == 0u) return;
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_encoder_raw;
    KdaStepArgs args{num_slots, 16u, 128u, 6144u, 10256u, slot_stride_elems, lower_bound, eps};
    [enc setComputePipelineState:as_pso(pso_.kda_recurrent_batched)];
    [enc setBuffer:as_buf(qkv_conv_buf) offset:qkv_conv_off atIndex:0];
    [enc setBuffer:as_buf(qkvfgb_buf) offset:qkvfgb_off atIndex:1];
    [enc setBuffer:as_buf(a_log.mtl_buffer_raw) offset:a_log.data_offset atIndex:2];
    [enc setBuffer:as_buf(dt_bias.mtl_buffer_raw) offset:dt_bias.data_offset atIndex:3];
    [enc setBuffer:as_buf(s_pool_buf) offset:s_layer_off atIndex:4];
    [enc setBuffer:as_buf(slot_ids_buf) offset:slot_ids_off atIndex:5];
    [enc setBuffer:as_buf(core_out_buf) offset:core_out_off atIndex:6];
    [enc setBytes:&args length:sizeof(args) atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(4, 16, num_slots) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void BailingKernelDispatcher::encode_kda_conv_delta_fused(
    void* mtl_encoder_raw,
    void* qkvfgb_buf, uint64_t qkvfgb_off,
    const LoadedTensor& conv_w,
    void* conv_in_buf, uint64_t conv_in_off,
    void* conv_out_buf, uint64_t conv_out_off,
    const LoadedTensor& a_log,
    const LoadedTensor& dt_bias,
    void* s_state_buf, uint64_t s_state_off,
    void* core_out_buf, uint64_t core_out_off,
    float lower_bound,
    float eps,
    const BailingLoraAdapter* qkvfgb_lora,
    void* lora_h_buf,
    uint64_t lora_h_off
) const {
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_encoder_raw;
    const bool has_lora = (qkvfgb_lora != nullptr && qkvfgb_lora->lora_B != nullptr && lora_h_buf != nullptr);
    KdaFusedStepArgs args{1u, 10256u, 0u, 0u, lower_bound, eps, has_lora ? qkvfgb_lora->scale : 0.0f, 0u};
    [enc setComputePipelineState:as_pso(pso_.kda_conv_delta_fused)];
    [enc setBuffer:as_buf(qkvfgb_buf) offset:qkvfgb_off atIndex:0];
    [enc setBuffer:as_buf(conv_w.mtl_buffer_raw) offset:conv_w.data_offset atIndex:1];
    [enc setBuffer:as_buf(conv_in_buf) offset:conv_in_off atIndex:2];
    [enc setBuffer:as_buf(conv_out_buf) offset:conv_out_off atIndex:3];
    [enc setBuffer:as_buf(a_log.mtl_buffer_raw) offset:a_log.data_offset atIndex:4];
    [enc setBuffer:as_buf(dt_bias.mtl_buffer_raw) offset:dt_bias.data_offset atIndex:5];
    [enc setBuffer:as_buf(s_state_buf) offset:s_state_off atIndex:6];
    [enc setBuffer:as_buf(core_out_buf) offset:core_out_off atIndex:7];
    [enc setBuffer:as_buf(has_lora ? lora_h_buf : core_out_buf)
            offset:(has_lora ? lora_h_off : core_out_off) atIndex:8];
    [enc setBuffer:as_buf(has_lora ? qkvfgb_lora->lora_B->mtl_buffer_raw : conv_w.mtl_buffer_raw)
            offset:(has_lora ? qkvfgb_lora->lora_B->data_offset : conv_w.data_offset) atIndex:9];
    [enc setBytes:&args length:sizeof(args) atIndex:10];
    [enc dispatchThreadgroups:MTLSizeMake(4, 16, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void BailingKernelDispatcher::encode_kda_conv_delta_fused_batched(
    void* mtl_encoder_raw,
    void* qkvfgb_buf, uint64_t qkvfgb_off,
    const LoadedTensor& conv_w,
    void* conv_bank0_buf, uint64_t conv_bank0_layer_off,
    void* conv_bank1_buf, uint64_t conv_bank1_layer_off,
    const LoadedTensor& a_log,
    const LoadedTensor& dt_bias,
    void* s_pool_buf, uint64_t s_layer_off,
    void* packed_slot_ids_buf, uint64_t packed_slot_ids_off,
    void* core_out_buf, uint64_t core_out_off,
    uint32_t num_slots,
    uint32_t conv_slot_stride_elems,
    uint32_t s_slot_stride_elems,
    float lower_bound,
    float eps,
    const BailingLoraAdapter* qkvfgb_lora,
    void* lora_h_buf,
    uint64_t lora_h_off
) const {
    if (num_slots == 0u) return;
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_encoder_raw;
    const bool has_lora = (qkvfgb_lora != nullptr && qkvfgb_lora->lora_B != nullptr && lora_h_buf != nullptr);
    KdaFusedStepArgs args{
        num_slots, 10256u, conv_slot_stride_elems, s_slot_stride_elems,
        lower_bound, eps, has_lora ? qkvfgb_lora->scale : 0.0f, 0u
    };
    [enc setComputePipelineState:as_pso(pso_.kda_conv_delta_fused_batched)];
    [enc setBuffer:as_buf(qkvfgb_buf) offset:qkvfgb_off atIndex:0];
    [enc setBuffer:as_buf(conv_w.mtl_buffer_raw) offset:conv_w.data_offset atIndex:1];
    [enc setBuffer:as_buf(conv_bank0_buf) offset:conv_bank0_layer_off atIndex:2];
    [enc setBuffer:as_buf(conv_bank1_buf) offset:conv_bank1_layer_off atIndex:3];
    [enc setBuffer:as_buf(a_log.mtl_buffer_raw) offset:a_log.data_offset atIndex:4];
    [enc setBuffer:as_buf(dt_bias.mtl_buffer_raw) offset:dt_bias.data_offset atIndex:5];
    [enc setBuffer:as_buf(s_pool_buf) offset:s_layer_off atIndex:6];
    [enc setBuffer:as_buf(packed_slot_ids_buf) offset:packed_slot_ids_off atIndex:7];
    [enc setBuffer:as_buf(core_out_buf) offset:core_out_off atIndex:8];
    [enc setBuffer:as_buf(has_lora ? lora_h_buf : core_out_buf)
            offset:(has_lora ? lora_h_off : core_out_off) atIndex:9];
    [enc setBuffer:as_buf(has_lora ? qkvfgb_lora->lora_B->mtl_buffer_raw : conv_w.mtl_buffer_raw)
            offset:(has_lora ? qkvfgb_lora->lora_B->data_offset : conv_w.data_offset) atIndex:10];
    [enc setBytes:&args length:sizeof(args) atIndex:11];
    [enc dispatchThreadgroups:MTLSizeMake(4, 16, num_slots) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void BailingKernelDispatcher::encode_kda_conv_delta_norm_gate_fused(
    void* mtl_encoder_raw,
    void* qkvfgb_buf, uint64_t qkvfgb_off,
    const LoadedTensor& conv_w,
    void* conv_in_buf, uint64_t conv_in_off,
    void* conv_out_buf, uint64_t conv_out_off,
    const LoadedTensor& a_log,
    const LoadedTensor& dt_bias,
    const LoadedTensor& o_norm_w,
    void* s_state_buf, uint64_t s_state_off,
    void* attn_out_in_buf, uint64_t attn_out_in_off,
    float lower_bound,
    float eps,
    const BailingLoraAdapter* qkvfgb_lora,
    void* lora_h_buf,
    uint64_t lora_h_off
) const {
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_encoder_raw;
    const bool has_lora = (qkvfgb_lora != nullptr && qkvfgb_lora->lora_B != nullptr && lora_h_buf != nullptr);
    KdaFusedStepArgs args{1u, 10256u, 0u, 0u, lower_bound, eps, has_lora ? qkvfgb_lora->scale : 0.0f, 0u};
    [enc setComputePipelineState:as_pso(pso_.kda_conv_delta_norm_gate_fused)];
    [enc setBuffer:as_buf(qkvfgb_buf) offset:qkvfgb_off atIndex:0];
    [enc setBuffer:as_buf(conv_w.mtl_buffer_raw) offset:conv_w.data_offset atIndex:1];
    [enc setBuffer:as_buf(conv_in_buf) offset:conv_in_off atIndex:2];
    [enc setBuffer:as_buf(conv_out_buf) offset:conv_out_off atIndex:3];
    [enc setBuffer:as_buf(a_log.mtl_buffer_raw) offset:a_log.data_offset atIndex:4];
    [enc setBuffer:as_buf(dt_bias.mtl_buffer_raw) offset:dt_bias.data_offset atIndex:5];
    [enc setBuffer:as_buf(o_norm_w.mtl_buffer_raw) offset:o_norm_w.data_offset atIndex:6];
    [enc setBuffer:as_buf(s_state_buf) offset:s_state_off atIndex:7];
    [enc setBuffer:as_buf(attn_out_in_buf) offset:attn_out_in_off atIndex:8];
    [enc setBuffer:as_buf(has_lora ? lora_h_buf : attn_out_in_buf)
            offset:(has_lora ? lora_h_off : attn_out_in_off) atIndex:9];
    [enc setBuffer:as_buf(has_lora ? qkvfgb_lora->lora_B->mtl_buffer_raw : conv_w.mtl_buffer_raw)
            offset:(has_lora ? qkvfgb_lora->lora_B->data_offset : conv_w.data_offset) atIndex:10];
    [enc setBytes:&args length:sizeof(args) atIndex:11];
    [enc dispatchThreadgroups:MTLSizeMake(16, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
}

void BailingKernelDispatcher::encode_kda_conv_delta_norm_gate_fused_batched(
    void* mtl_encoder_raw,
    void* qkvfgb_buf, uint64_t qkvfgb_off,
    const LoadedTensor& conv_w,
    void* conv_bank0_buf, uint64_t conv_bank0_layer_off,
    void* conv_bank1_buf, uint64_t conv_bank1_layer_off,
    const LoadedTensor& a_log,
    const LoadedTensor& dt_bias,
    const LoadedTensor& o_norm_w,
    void* s_pool_buf, uint64_t s_layer_off,
    void* packed_slot_ids_buf, uint64_t packed_slot_ids_off,
    void* attn_out_in_buf, uint64_t attn_out_in_off,
    uint32_t num_slots,
    uint32_t conv_slot_stride_elems,
    uint32_t s_slot_stride_elems,
    float lower_bound,
    float eps,
    const BailingLoraAdapter* qkvfgb_lora,
    void* lora_h_buf,
    uint64_t lora_h_off
) const {
    if (num_slots == 0u) return;
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_encoder_raw;
    const bool has_lora = (qkvfgb_lora != nullptr && qkvfgb_lora->lora_B != nullptr && lora_h_buf != nullptr);
    KdaFusedStepArgs args{
        num_slots, 10256u, conv_slot_stride_elems, s_slot_stride_elems,
        lower_bound, eps, has_lora ? qkvfgb_lora->scale : 0.0f, 0u
    };
    [enc setComputePipelineState:as_pso(pso_.kda_conv_delta_norm_gate_fused_batched)];
    [enc setBuffer:as_buf(qkvfgb_buf) offset:qkvfgb_off atIndex:0];
    [enc setBuffer:as_buf(conv_w.mtl_buffer_raw) offset:conv_w.data_offset atIndex:1];
    [enc setBuffer:as_buf(conv_bank0_buf) offset:conv_bank0_layer_off atIndex:2];
    [enc setBuffer:as_buf(conv_bank1_buf) offset:conv_bank1_layer_off atIndex:3];
    [enc setBuffer:as_buf(a_log.mtl_buffer_raw) offset:a_log.data_offset atIndex:4];
    [enc setBuffer:as_buf(dt_bias.mtl_buffer_raw) offset:dt_bias.data_offset atIndex:5];
    [enc setBuffer:as_buf(o_norm_w.mtl_buffer_raw) offset:o_norm_w.data_offset atIndex:6];
    [enc setBuffer:as_buf(s_pool_buf) offset:s_layer_off atIndex:7];
    [enc setBuffer:as_buf(packed_slot_ids_buf) offset:packed_slot_ids_off atIndex:8];
    [enc setBuffer:as_buf(attn_out_in_buf) offset:attn_out_in_off atIndex:9];
    [enc setBuffer:as_buf(has_lora ? lora_h_buf : attn_out_in_buf)
            offset:(has_lora ? lora_h_off : attn_out_in_off) atIndex:10];
    [enc setBuffer:as_buf(has_lora ? qkvfgb_lora->lora_B->mtl_buffer_raw : conv_w.mtl_buffer_raw)
            offset:(has_lora ? qkvfgb_lora->lora_B->data_offset : conv_w.data_offset) atIndex:11];
    [enc setBytes:&args length:sizeof(args) atIndex:12];
    [enc dispatchThreadgroups:MTLSizeMake(16, num_slots, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void BailingKernelDispatcher::encode_kda_rmsnorm_sigmoid_gate(
    void* mtl_encoder_raw,
    void* core_out_buf, uint64_t core_out_off,
    void* qkvfgb_buf, uint64_t qkvfgb_off,
    const LoadedTensor& o_norm_w,
    void* out_buf, uint64_t out_off,
    uint32_t M,
    float eps,
    const BailingLoraAdapter* qkvfgb_lora,
    void* lora_h_buf,
    uint64_t lora_h_off
) const {
    if (M == 0u) return;
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_encoder_raw;
    const bool has_lora = (qkvfgb_lora != nullptr && qkvfgb_lora->lora_B != nullptr && lora_h_buf != nullptr);
    KdaOutGateArgs args{M, 16u, 10256u, eps, has_lora ? qkvfgb_lora->scale : 0.0f, 0u, 0u, 0u};
    [enc setComputePipelineState:as_pso(pso_.kda_norm_gate)];
    [enc setBuffer:as_buf(core_out_buf) offset:core_out_off atIndex:0];
    [enc setBuffer:as_buf(qkvfgb_buf) offset:qkvfgb_off atIndex:1];
    [enc setBuffer:as_buf(o_norm_w.mtl_buffer_raw) offset:o_norm_w.data_offset atIndex:2];
    [enc setBuffer:as_buf(out_buf) offset:out_off atIndex:3];
    [enc setBuffer:as_buf(has_lora ? lora_h_buf : out_buf)
            offset:(has_lora ? lora_h_off : out_off) atIndex:4];
    [enc setBuffer:as_buf(has_lora ? qkvfgb_lora->lora_B->mtl_buffer_raw : o_norm_w.mtl_buffer_raw)
            offset:(has_lora ? qkvfgb_lora->lora_B->data_offset : o_norm_w.data_offset) atIndex:5];
    [enc setBytes:&args length:sizeof(args) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(16, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void BailingKernelDispatcher::encode_mla_prep_kv_q(
    void* mtl_encoder_raw,
    void* qkv_a_buf, uint64_t qkv_a_off,
    const LoadedTensor& qa_norm_w,
    const LoadedTensor& kva_norm_w,
    void* positions_buf, uint64_t positions_off,
    void* slot_ids_buf, uint64_t slot_ids_off,
    void* page_tables_buf, uint64_t page_tables_off,
    void* q_a_norm_buf, uint64_t q_a_norm_off,
    void* kv_pool_buf, uint64_t kv_pool_off,
    uint32_t M,
    uint32_t mla_layer_idx,
    uint32_t num_mla_layers,
    uint32_t max_pages,
    float rope_theta,
    float eps,
    const LoadedTensor* qb_lora_a,
    void* lora_h_buf,
    uint64_t lora_h_off
) const {
    if (M == 0u) return;
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_encoder_raw;
    const bool do_lora_a = (qb_lora_a != nullptr && lora_h_buf != nullptr);
    MlaPrepArgs args{M, mla_layer_idx, num_mla_layers, max_pages, rope_theta, eps, do_lora_a ? 1u : 0u, 0u};
    [enc setComputePipelineState:as_pso(pso_.mla_prep_kv_q)];
    [enc setBuffer:as_buf(qkv_a_buf) offset:qkv_a_off atIndex:0];
    [enc setBuffer:as_buf(qa_norm_w.mtl_buffer_raw) offset:qa_norm_w.data_offset atIndex:1];
    [enc setBuffer:as_buf(kva_norm_w.mtl_buffer_raw) offset:kva_norm_w.data_offset atIndex:2];
    [enc setBuffer:as_buf(positions_buf) offset:positions_off atIndex:3];
    [enc setBuffer:as_buf(slot_ids_buf) offset:slot_ids_off atIndex:4];
    [enc setBuffer:as_buf(page_tables_buf) offset:page_tables_off atIndex:5];
    [enc setBuffer:as_buf(q_a_norm_buf) offset:q_a_norm_off atIndex:6];
    [enc setBuffer:as_buf(kv_pool_buf) offset:kv_pool_off atIndex:7];
    [enc setBuffer:as_buf(do_lora_a ? qb_lora_a->mtl_buffer_raw : qa_norm_w.mtl_buffer_raw)
            offset:(do_lora_a ? qb_lora_a->data_offset : qa_norm_w.data_offset) atIndex:8];
    [enc setBuffer:as_buf(do_lora_a ? lora_h_buf : q_a_norm_buf)
            offset:(do_lora_a ? lora_h_off : q_a_norm_off) atIndex:9];
    [enc setBytes:&args length:sizeof(args) atIndex:10];
    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void BailingKernelDispatcher::encode_mla_q_rope_absorb(
    void* mtl_encoder_raw,
    void* q_b_buf, uint64_t q_b_off,
    const LoadedTensor& w_uk_t,
    void* positions_buf, uint64_t positions_off,
    void* q_latent_buf, uint64_t q_latent_off,
    uint32_t M,
    float rope_theta
) const {
    if (M == 0u) return;
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_encoder_raw;
    MlaQAbsorbArgs args{M, 16u, rope_theta, 0u};
    if (M <= 8u) {
        [enc setComputePipelineState:as_pso(pso_.mla_q_rope_absorb_gemv)];
        [enc setBuffer:as_buf(q_b_buf) offset:q_b_off atIndex:0];
        [enc setBuffer:as_buf(w_uk_t.mtl_buffer_raw) offset:w_uk_t.data_offset atIndex:1];
        [enc setBuffer:as_buf(positions_buf) offset:positions_off atIndex:2];
        [enc setBuffer:as_buf(q_latent_buf) offset:q_latent_off atIndex:3];
        [enc setBytes:&args length:sizeof(args) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(128, 16, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        // Run NAX Q-absorption and Q-RoPE CONCURRENTLY (disjoint output columns 0..511 vs 512..575!)
        [enc setComputePipelineState:as_pso(pso_.mla_q_absorb_nax)];
        [enc setBuffer:as_buf(q_b_buf) offset:q_b_off atIndex:0];
        [enc setBuffer:as_buf(w_uk_t.mtl_buffer_raw) offset:w_uk_t.data_offset atIndex:1];
        [enc setBuffer:as_buf(q_latent_buf) offset:q_latent_off atIndex:2];
        [enc setBytes:&args length:sizeof(args) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(8, (M + 63u) >> 6u, 16)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:as_pso(pso_.mla_q_rope_only)];
        [enc setBuffer:as_buf(q_b_buf) offset:q_b_off atIndex:0];
        [enc setBuffer:as_buf(positions_buf) offset:positions_off atIndex:1];
        [enc setBuffer:as_buf(q_latent_buf) offset:q_latent_off atIndex:2];
        [enc setBytes:&args length:sizeof(args) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(16, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }
}

void BailingKernelDispatcher::encode_mla_latent_decode(
    void* mtl_encoder_raw,
    void* q_latent_buf, uint64_t q_latent_off,
    void* kv_pool_buf, uint64_t kv_pool_off,
    void* seq_lens_buf, uint64_t seq_lens_off,
    void* slot_ids_buf, uint64_t slot_ids_off,
    void* page_tables_buf, uint64_t page_tables_off,
    void* partial_o_buf, uint64_t partial_o_off,
    void* partial_ml_buf, uint64_t partial_ml_off,
    void* o_latent_buf, uint64_t o_latent_off,
    uint32_t num_slots,
    uint32_t max_seq_len_in_batch,
    uint32_t mla_layer_idx,
    uint32_t num_mla_layers,
    uint32_t max_pages,
    float attn_scale,
    uint32_t max_splits_cap
) const {
    if (num_slots == 0u) return;
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_encoder_raw;

    // Fast 1-TG-per-head single-pass kernel for short contexts (<= 256):
    if (max_seq_len_in_batch <= 256u) {
        MlaDecodeArgs args{
            num_slots, mla_layer_idx, num_mla_layers, max_pages,
            1u, attn_scale, 0u, 0u
        };
        [enc setComputePipelineState:as_pso(pso_.mla_decode_short)];
        [enc setBuffer:as_buf(q_latent_buf) offset:q_latent_off atIndex:0];
        [enc setBuffer:as_buf(kv_pool_buf) offset:kv_pool_off atIndex:1];
        [enc setBuffer:as_buf(seq_lens_buf) offset:seq_lens_off atIndex:2];
        [enc setBuffer:as_buf(slot_ids_buf) offset:slot_ids_off atIndex:3];
        [enc setBuffer:as_buf(page_tables_buf) offset:page_tables_off atIndex:4];
        [enc setBuffer:as_buf(o_latent_buf) offset:o_latent_off atIndex:5];
        [enc setBytes:&args length:sizeof(args) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(16, num_slots, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }

    // Wave 4 Track 4A: 16-Head Shared-KV BF16 NAX Split-K (1x KV read, 6,240 B TG-SRAM = 4 TGs/core!)
    const uint32_t num_pages = std::max<uint32_t>(1u, (max_seq_len_in_batch + 63u) >> 6u);
    const uint32_t cap_per_c = std::clamp<uint32_t>(160u / num_slots, 2u, std::max<uint32_t>(2u, max_splits_cap));
    uint32_t target_sp = cap_per_c;
    if (max_seq_len_in_batch <= 4096u) {
        target_sp = std::min<uint32_t>(cap_per_c, std::clamp<uint32_t>(64u / num_slots, 2u, 32u));
    } else if (max_seq_len_in_batch < 16384u) {
        target_sp = std::min<uint32_t>(cap_per_c, 64u);
    }
    const uint32_t num_splits = std::max<uint32_t>(2u, std::min<uint32_t>(num_pages, target_sp));

    MlaDecodeArgs args{
        num_slots, mla_layer_idx, num_mla_layers, max_pages,
        num_splits, attn_scale, 0u, 0u
    };
    [enc setComputePipelineState:as_pso(pso_.mla_decode_splitk_nax)];
    [enc setBuffer:as_buf(q_latent_buf) offset:q_latent_off atIndex:0];
    [enc setBuffer:as_buf(kv_pool_buf) offset:kv_pool_off atIndex:1];
    [enc setBuffer:as_buf(seq_lens_buf) offset:seq_lens_off atIndex:2];
    [enc setBuffer:as_buf(slot_ids_buf) offset:slot_ids_off atIndex:3];
    [enc setBuffer:as_buf(page_tables_buf) offset:page_tables_off atIndex:4];
    [enc setBuffer:as_buf(partial_o_buf) offset:partial_o_off atIndex:5];
    [enc setBuffer:as_buf(partial_ml_buf) offset:partial_ml_off atIndex:6];
    [enc setBuffer:as_buf(o_latent_buf) offset:o_latent_off atIndex:7];
    [enc setBytes:&args length:sizeof(args) atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake(num_splits, 1, num_slots)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    if (num_splits > 1u) {
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [enc setComputePipelineState:as_pso(pso_.mla_splitk_reduce_nax)];
        [enc setBuffer:as_buf(partial_o_buf) offset:partial_o_off atIndex:0];
        [enc setBuffer:as_buf(partial_ml_buf) offset:partial_ml_off atIndex:1];
        [enc setBuffer:as_buf(o_latent_buf) offset:o_latent_off atIndex:2];
        [enc setBytes:&args length:sizeof(args) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(32, num_slots, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
}

void BailingKernelDispatcher::encode_mla_latent_decode_nax_out_gate(
    void* mtl_encoder_raw,
    void* q_latent_buf, uint64_t q_latent_off,
    void* kv_pool_buf, uint64_t kv_pool_off,
    void* seq_lens_buf, uint64_t seq_lens_off,
    void* slot_ids_buf, uint64_t slot_ids_off,
    void* page_tables_buf, uint64_t page_tables_off,
    void* partial_o_buf, uint64_t partial_o_off,
    void* partial_ml_buf, uint64_t partial_ml_off,
    const LoadedTensor& w_uv,
    void* g_gate_buf, uint64_t g_gate_off,
    void* o_gated_buf, uint64_t o_gated_off,
    uint32_t num_slots,
    uint32_t max_seq_len_in_batch,
    uint32_t mla_layer_idx,
    uint32_t num_mla_layers,
    uint32_t max_pages,
    float attn_scale,
    uint32_t max_splits_cap
) const {
    if (num_slots == 0u) return;
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_encoder_raw;

    const uint32_t num_pages = std::max<uint32_t>(2u, (max_seq_len_in_batch + 63u) >> 6u);
    const uint32_t cap_per_c = std::clamp<uint32_t>(160u / num_slots, 2u, std::max<uint32_t>(2u, max_splits_cap));
    uint32_t target_sp = cap_per_c;
    if (max_seq_len_in_batch <= 4096u) {
        target_sp = std::min<uint32_t>(cap_per_c, std::clamp<uint32_t>(64u / num_slots, 2u, 32u));
    } else if (max_seq_len_in_batch < 16384u) {
        target_sp = std::min<uint32_t>(cap_per_c, 64u);
    }
    const uint32_t num_splits = std::max<uint32_t>(2u, std::min<uint32_t>(num_pages, target_sp));

    MlaDecodeArgs args{
        num_slots, mla_layer_idx, num_mla_layers, max_pages,
        num_splits, attn_scale, 0u, 0u
    };
    [enc setComputePipelineState:as_pso(pso_.mla_decode_splitk_nax)];
    [enc setBuffer:as_buf(q_latent_buf) offset:q_latent_off atIndex:0];
    [enc setBuffer:as_buf(kv_pool_buf) offset:kv_pool_off atIndex:1];
    [enc setBuffer:as_buf(seq_lens_buf) offset:seq_lens_off atIndex:2];
    [enc setBuffer:as_buf(slot_ids_buf) offset:slot_ids_off atIndex:3];
    [enc setBuffer:as_buf(page_tables_buf) offset:page_tables_off atIndex:4];
    [enc setBuffer:as_buf(partial_o_buf) offset:partial_o_off atIndex:5];
    [enc setBuffer:as_buf(partial_ml_buf) offset:partial_ml_off atIndex:6];
    [enc setBuffer:as_buf(o_gated_buf) offset:o_gated_off atIndex:7]; // unused when num_splits >= 2
    [enc setBytes:&args length:sizeof(args) atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake(num_splits, 1, num_slots)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    const bool use_d2 = (num_slots == 1u);
    [enc setComputePipelineState:as_pso(use_d2 ? pso_.mla_splitk_reduce_out_gate_nax_d2
                                               : pso_.mla_splitk_reduce_out_gate_nax)];
    [enc setBuffer:as_buf(partial_o_buf) offset:partial_o_off atIndex:0];
    [enc setBuffer:as_buf(partial_ml_buf) offset:partial_ml_off atIndex:1];
    [enc setBuffer:as_buf(w_uv.mtl_buffer_raw) offset:w_uv.data_offset atIndex:2];
    [enc setBuffer:as_buf(g_gate_buf) offset:g_gate_off atIndex:3];
    [enc setBuffer:as_buf(o_gated_buf) offset:o_gated_off atIndex:4];
    [enc setBytes:&args length:sizeof(args) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(use_d2 ? 32 : 16, num_slots, 1)
        threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
}

void BailingKernelDispatcher::encode_mla_latent_prefill_nax(
    void* mtl_encoder_raw,
    void* q_latent_buf, uint64_t q_latent_off,
    void* kv_pool_buf, uint64_t kv_pool_off,
    void* page_tables_buf, uint64_t page_tables_off,
    void* o_latent_buf, uint64_t o_latent_off,
    void* kv_scratch_buf, uint64_t kv_scratch_off,
    void* partial_o_buf, uint64_t partial_o_off, size_t partial_o_bytes,
    void* partial_ml_buf, uint64_t partial_ml_off,
    uint32_t M,
    uint32_t past_len,
    uint32_t slot_id,
    uint32_t mla_layer_idx,
    uint32_t num_mla_layers,
    uint32_t max_pages,
    float attn_scale
) const {
    if (M == 0u) return;
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_encoder_raw;

    struct MlaPrefillW4ArgsHost {
        uint32_t M, past_len, mla_layer_idx, num_mla_layers;
        uint32_t max_pages, slot_id;
        float attn_scale;
        uint32_t num_splits, kv_win_start, kv_win_len, win_mode, pad0;
    };

    const uint32_t total_kv = past_len + M;
    constexpr uint32_t kWinCap = 16384u; // 18.0 MiB in kv_scratch_buf (sc_w_bf16 = 30.05 MiB)

    // Default fallback slices inside kv_scratch_buf (above 18.0 MiB kv_contig) if caller didn't pass dedicated partial_o
    void* po_buf = partial_o_buf ? partial_o_buf : kv_scratch_buf;
    uint64_t po_off = partial_o_buf ? partial_o_off : (kv_scratch_off + 19ull * 1024ull * 1024ull);
    size_t po_bytes = partial_o_buf ? partial_o_bytes : (10ull * 1024ull * 1024ull);
    void* pml_buf = partial_ml_buf ? partial_ml_buf : kv_scratch_buf;
    uint64_t pml_off = partial_ml_buf ? partial_ml_off : (kv_scratch_off + 29ull * 1024ull * 1024ull + 512ull * 1024ull);

    // Path 1: Speculative Verify / Tiny Prefill (M <= 15) -> Zero-pack Split-K Paged BM=16 NAX (up to 23x faster!)
    if (M <= 15u) {
        const uint32_t num_pages = std::max<uint32_t>(1u, (total_kv + 63u) >> 6u);
        const uint32_t max_sp_mem = std::max<uint32_t>(1u, static_cast<uint32_t>(po_bytes / (size_t(M) * 32768u)));
        const uint32_t target_sp = std::clamp<uint32_t>(100u / M, 1u, 32u);
        const uint32_t num_splits = std::max<uint32_t>(1u, std::min<uint32_t>({num_pages, max_sp_mem, target_sp}));

        MlaPrefillW4ArgsHost args{
            M, past_len, mla_layer_idx, num_mla_layers,
            max_pages, slot_id, attn_scale, num_splits, 0u, 0u, 0u, 0u
        };
        [enc setComputePipelineState:as_pso(pso_.mla_prefill_nax_paged_bm16)];
        [enc setBuffer:as_buf(q_latent_buf) offset:q_latent_off atIndex:0];
        [enc setBuffer:as_buf(kv_pool_buf) offset:kv_pool_off atIndex:1];
        [enc setBuffer:as_buf(page_tables_buf) offset:page_tables_off atIndex:2];
        [enc setBuffer:as_buf(o_latent_buf) offset:o_latent_off atIndex:3];
        [enc setBuffer:as_buf(po_buf) offset:po_off atIndex:4];
        [enc setBuffer:as_buf(pml_buf) offset:pml_off atIndex:5];
        [enc setBytes:&args length:sizeof(args) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(M, num_splits, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        if (num_splits > 1u) {
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [enc setComputePipelineState:as_pso(pso_.mla_prefill_splitk_reduce_nax)];
            [enc setBuffer:as_buf(po_buf) offset:po_off atIndex:0];
            [enc setBuffer:as_buf(pml_buf) offset:pml_off atIndex:1];
            [enc setBuffer:as_buf(o_latent_buf) offset:o_latent_off atIndex:2];
            [enc setBytes:&args length:sizeof(args) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(32, M, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        return;
    }

    // Path 2: Single-Window Contiguous BF16 NAX FlashMLA (total_kv <= 16,384 -> 54-56 TFLOPS!)
    if (total_kv <= kWinCap) {
        const uint32_t nqt = (M + 1u) >> 1u;
        uint32_t num_splits = 1u;
        if (M < 128u) {
            const uint32_t num_blocks = std::max<uint32_t>(1u, (total_kv + 255u) >> 8u);
            const uint32_t max_sp_mem = std::max<uint32_t>(1u, static_cast<uint32_t>(po_bytes / (size_t(M) * 32768u)));
            const uint32_t target_sp = std::clamp<uint32_t>(160u / std::max<uint32_t>(nqt, 1u), 1u, 8u);
            num_splits = std::max<uint32_t>(1u, std::min<uint32_t>({num_blocks, max_sp_mem, target_sp}));
        }

        MlaPrefillW4ArgsHost args{
            M, past_len, mla_layer_idx, num_mla_layers,
            max_pages, slot_id, attn_scale, num_splits, 0u, total_kv, 0u, 0u
        };
        [enc setComputePipelineState:as_pso(pso_.mla_pack_kv_contig)];
        [enc setBuffer:as_buf(kv_pool_buf) offset:kv_pool_off atIndex:0];
        [enc setBuffer:as_buf(page_tables_buf) offset:page_tables_off atIndex:1];
        [enc setBuffer:as_buf(kv_scratch_buf) offset:kv_scratch_off atIndex:2];
        [enc setBytes:&args length:sizeof(args) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((total_kv + 63u) >> 6u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        [enc setComputePipelineState:as_pso(pso_.mla_prefill_nax_contig)];
        [enc setBuffer:as_buf(q_latent_buf) offset:q_latent_off atIndex:0];
        [enc setBuffer:as_buf(kv_scratch_buf) offset:kv_scratch_off atIndex:1];
        [enc setBuffer:as_buf(o_latent_buf) offset:o_latent_off atIndex:2];
        [enc setBuffer:as_buf(po_buf) offset:po_off atIndex:3];
        [enc setBuffer:as_buf(pml_buf) offset:pml_off atIndex:4];
        [enc setBytes:&args length:sizeof(args) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(nqt, num_splits, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        if (num_splits > 1u) {
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [enc setComputePipelineState:as_pso(pso_.mla_prefill_splitk_reduce_nax)];
            [enc setBuffer:as_buf(po_buf) offset:po_off atIndex:0];
            [enc setBuffer:as_buf(pml_buf) offset:pml_off atIndex:1];
            [enc setBuffer:as_buf(o_latent_buf) offset:o_latent_off atIndex:2];
            [enc setBytes:&args length:sizeof(args) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(32, M, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        return;
    }

    // Path 3: Infinite-Context L2-Resident Windowed Online Merge (total_kv > 16,384, ZERO extra VRAM!)
    const uint32_t m_sub_cap = std::max<uint32_t>(2u, static_cast<uint32_t>(po_bytes / 32768u) & ~1u);
    for (uint32_t m_off = 0u; m_off < M; m_off += m_sub_cap) {
        const uint32_t m_sub = std::min<uint32_t>(m_sub_cap, M - m_off);
        const uint32_t past_sub = past_len + m_off;
        const uint32_t total_kv_sub = past_sub + m_sub;
        const uint64_t q_sub_off = q_latent_off + uint64_t(m_off) * 9216ull * sizeof(uint16_t);
        const uint64_t o_sub_off = o_latent_off + uint64_t(m_off) * 8192ull * sizeof(uint16_t);
        const uint32_t nqt = (m_sub + 1u) >> 1u;

        for (uint32_t ws = 0u; ws < total_kv_sub; ws += kWinCap) {
            const uint32_t wl = std::min<uint32_t>(kWinCap, total_kv_sub - ws);
            const uint32_t win_mode = (total_kv_sub <= kWinCap)
                                          ? 0u
                                          : ((ws == 0u) ? 1u : ((ws + wl >= total_kv_sub) ? 3u : 2u));

            MlaPrefillW4ArgsHost args{
                m_sub, past_sub, mla_layer_idx, num_mla_layers,
                max_pages, slot_id, attn_scale, 1u, ws, wl, win_mode, 0u
            };
            [enc setComputePipelineState:as_pso(pso_.mla_pack_kv_contig)];
            [enc setBuffer:as_buf(kv_pool_buf) offset:kv_pool_off atIndex:0];
            [enc setBuffer:as_buf(page_tables_buf) offset:page_tables_off atIndex:1];
            [enc setBuffer:as_buf(kv_scratch_buf) offset:kv_scratch_off atIndex:2];
            [enc setBytes:&args length:sizeof(args) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((wl + 63u) >> 6u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            [enc setComputePipelineState:as_pso(pso_.mla_prefill_nax_contig)];
            [enc setBuffer:as_buf(q_latent_buf) offset:q_sub_off atIndex:0];
            [enc setBuffer:as_buf(kv_scratch_buf) offset:kv_scratch_off atIndex:1];
            [enc setBuffer:as_buf(o_latent_buf) offset:o_sub_off atIndex:2];
            [enc setBuffer:as_buf(po_buf) offset:po_off atIndex:3];
            [enc setBuffer:as_buf(pml_buf) offset:pml_off atIndex:4];
            [enc setBytes:&args length:sizeof(args) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(nqt, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            if (ws + wl < total_kv_sub || m_off + m_sub < M) {
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
        }
    }
}

void BailingKernelDispatcher::encode_mla_latent_prefill(
    void* mtl_encoder_raw,
    void* q_latent_buf, uint64_t q_latent_off,
    void* kv_pool_buf, uint64_t kv_pool_off,
    void* page_tables_buf, uint64_t page_tables_off,
    void* o_latent_buf, uint64_t o_latent_off,
    uint32_t M,
    uint32_t past_len,
    uint32_t slot_id,
    uint32_t mla_layer_idx,
    uint32_t num_mla_layers,
    uint32_t max_pages,
    float attn_scale
) const {
    if (M == 0u) return;
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_encoder_raw;
    MlaPrefillArgs args{M, past_len, mla_layer_idx, num_mla_layers, max_pages, slot_id, attn_scale, 0u};
    [enc setComputePipelineState:as_pso(pso_.mla_prefill)];
    [enc setBuffer:as_buf(q_latent_buf) offset:q_latent_off atIndex:0];
    [enc setBuffer:as_buf(kv_pool_buf) offset:kv_pool_off atIndex:1];
    [enc setBuffer:as_buf(page_tables_buf) offset:page_tables_off atIndex:2];
    [enc setBuffer:as_buf(o_latent_buf) offset:o_latent_off atIndex:3];
    [enc setBytes:&args length:sizeof(args) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(16, (M + 15u) >> 4u, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void BailingKernelDispatcher::encode_mla_out_proj_gate(
    void* mtl_encoder_raw,
    void* o_latent_buf, uint64_t o_latent_off,
    const LoadedTensor& w_uv,
    void* g_gate_buf, uint64_t g_gate_off,
    void* o_gated_buf, uint64_t o_gated_off,
    uint32_t M
) const {
    if (M == 0u) return;
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_encoder_raw;
    MlaOutProjArgs args{M, 16u, 0u, 0u};
    if (M <= 8u) {
        [enc setComputePipelineState:as_pso(pso_.mla_out_proj_gate_gemv)];
        [enc setBuffer:as_buf(o_latent_buf) offset:o_latent_off atIndex:0];
        [enc setBuffer:as_buf(w_uv.mtl_buffer_raw) offset:w_uv.data_offset atIndex:1];
        [enc setBuffer:as_buf(g_gate_buf) offset:g_gate_off atIndex:2];
        [enc setBuffer:as_buf(o_gated_buf) offset:o_gated_off atIndex:3];
        [enc setBytes:&args length:sizeof(args) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(32, 16, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        [enc setComputePipelineState:as_pso(pso_.mla_out_proj_gate_nax)];
        [enc setBuffer:as_buf(o_latent_buf) offset:o_latent_off atIndex:0];
        [enc setBuffer:as_buf(w_uv.mtl_buffer_raw) offset:w_uv.data_offset atIndex:1];
        [enc setBuffer:as_buf(g_gate_buf) offset:g_gate_off atIndex:2];
        [enc setBuffer:as_buf(o_gated_buf) offset:o_gated_off atIndex:3];
        [enc setBytes:&args length:sizeof(args) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(2, (M + 63u) >> 6u, 16)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
}

void BailingKernelDispatcher::encode_mla_latent_decode_short_out_gate(
    void* mtl_encoder_raw,
    void* q_latent_buf, uint64_t q_latent_off,
    void* kv_pool_buf, uint64_t kv_pool_off,
    void* seq_lens_buf, uint64_t seq_lens_off,
    void* slot_ids_buf, uint64_t slot_ids_off,
    void* page_tables_buf, uint64_t page_tables_off,
    const LoadedTensor& w_uv,
    void* g_gate_buf, uint64_t g_gate_off,
    void* o_gated_buf, uint64_t o_gated_off,
    uint32_t num_slots,
    uint32_t mla_layer_idx,
    uint32_t num_mla_layers,
    uint32_t max_pages,
    float attn_scale
) const {
    if (num_slots == 0u) return;
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_encoder_raw;
    MlaDecodeArgs args{
        num_slots, mla_layer_idx, num_mla_layers, max_pages,
        1u, attn_scale, 0u, 0u
    };
    const bool use_16sg = (num_slots <= 4u);
    [enc setComputePipelineState:as_pso(use_16sg ? pso_.mla_decode_short_out_gate
                                                 : pso_.mla_decode_short_out_gate_8sg)];
    [enc setBuffer:as_buf(q_latent_buf) offset:q_latent_off atIndex:0];
    [enc setBuffer:as_buf(kv_pool_buf) offset:kv_pool_off atIndex:1];
    [enc setBuffer:as_buf(seq_lens_buf) offset:seq_lens_off atIndex:2];
    [enc setBuffer:as_buf(slot_ids_buf) offset:slot_ids_off atIndex:3];
    [enc setBuffer:as_buf(page_tables_buf) offset:page_tables_off atIndex:4];
    [enc setBuffer:as_buf(w_uv.mtl_buffer_raw) offset:w_uv.data_offset atIndex:5];
    [enc setBuffer:as_buf(g_gate_buf) offset:g_gate_off atIndex:6];
    [enc setBuffer:as_buf(o_gated_buf) offset:o_gated_off atIndex:7];
    [enc setBytes:&args length:sizeof(args) atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake(16, num_slots, 1)
        threadsPerThreadgroup:MTLSizeMake(use_16sg ? 512u : 256u, 1, 1)];
}

void BailingKernelDispatcher::encode_mla_prep_kv_q_q8(
    void* mtl_encoder_raw,
    void* qkv_a_buf, uint64_t qkv_a_off,
    const LoadedTensor& qa_norm_w,
    const LoadedTensor& kva_norm_w,
    void* positions_buf, uint64_t positions_off,
    void* slot_ids_buf, uint64_t slot_ids_off,
    void* page_tables_buf, uint64_t page_tables_off,
    void* q_a_norm_buf, uint64_t q_a_norm_off,
    void* kv_pool_q8_buf, uint64_t kv_pool_q8_off,
    uint32_t M,
    uint32_t mla_layer_idx,
    uint32_t num_mla_layers,
    uint32_t max_pages,
    float rope_theta,
    float eps,
    const LoadedTensor* qb_lora_a,
    void* lora_h_buf,
    uint64_t lora_h_off
) const {
    if (M == 0u) return;
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_encoder_raw;
    const bool do_lora_a = (qb_lora_a != nullptr && lora_h_buf != nullptr);
    MlaPrepArgs args{M, mla_layer_idx, num_mla_layers, max_pages, rope_theta, eps, do_lora_a ? 1u : 0u, 0u};
    [enc setComputePipelineState:as_pso(pso_.mla_prep_kv_q_q8)];
    [enc setBuffer:as_buf(qkv_a_buf) offset:qkv_a_off atIndex:0];
    [enc setBuffer:as_buf(qa_norm_w.mtl_buffer_raw) offset:qa_norm_w.data_offset atIndex:1];
    [enc setBuffer:as_buf(kva_norm_w.mtl_buffer_raw) offset:kva_norm_w.data_offset atIndex:2];
    [enc setBuffer:as_buf(positions_buf) offset:positions_off atIndex:3];
    [enc setBuffer:as_buf(slot_ids_buf) offset:slot_ids_off atIndex:4];
    [enc setBuffer:as_buf(page_tables_buf) offset:page_tables_off atIndex:5];
    [enc setBuffer:as_buf(q_a_norm_buf) offset:q_a_norm_off atIndex:6];
    [enc setBuffer:as_buf(kv_pool_q8_buf) offset:kv_pool_q8_off atIndex:7];
    [enc setBuffer:as_buf(do_lora_a ? qb_lora_a->mtl_buffer_raw : qa_norm_w.mtl_buffer_raw)
            offset:(do_lora_a ? qb_lora_a->data_offset : qa_norm_w.data_offset) atIndex:8];
    [enc setBuffer:as_buf(do_lora_a ? lora_h_buf : q_a_norm_buf)
            offset:(do_lora_a ? lora_h_off : q_a_norm_off) atIndex:9];
    [enc setBytes:&args length:sizeof(args) atIndex:10];
    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void BailingKernelDispatcher::encode_mla_latent_decode_short_out_gate_q8(
    void* mtl_encoder_raw,
    void* q_latent_buf, uint64_t q_latent_off,
    void* kv_pool_q8_buf, uint64_t kv_pool_q8_off,
    void* seq_lens_buf, uint64_t seq_lens_off,
    void* slot_ids_buf, uint64_t slot_ids_off,
    void* page_tables_buf, uint64_t page_tables_off,
    const LoadedTensor& w_uv,
    void* g_gate_buf, uint64_t g_gate_off,
    void* o_gated_buf, uint64_t o_gated_off,
    uint32_t num_slots,
    uint32_t mla_layer_idx,
    uint32_t num_mla_layers,
    uint32_t max_pages,
    float attn_scale
) const {
    if (num_slots == 0u) return;
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_encoder_raw;
    MlaDecodeArgs args{num_slots, mla_layer_idx, num_mla_layers, max_pages, 1u, attn_scale, 0u, 0u};
    const bool use_16sg = (num_slots <= 4u);
    [enc setComputePipelineState:as_pso(use_16sg ? pso_.mla_decode_short_out_gate_q8
                                                 : pso_.mla_decode_short_out_gate_8sg_q8)];
    [enc setBuffer:as_buf(q_latent_buf) offset:q_latent_off atIndex:0];
    [enc setBuffer:as_buf(kv_pool_q8_buf) offset:kv_pool_q8_off atIndex:1];
    [enc setBuffer:as_buf(seq_lens_buf) offset:seq_lens_off atIndex:2];
    [enc setBuffer:as_buf(slot_ids_buf) offset:slot_ids_off atIndex:3];
    [enc setBuffer:as_buf(page_tables_buf) offset:page_tables_off atIndex:4];
    [enc setBuffer:as_buf(w_uv.mtl_buffer_raw) offset:w_uv.data_offset atIndex:5];
    [enc setBuffer:as_buf(g_gate_buf) offset:g_gate_off atIndex:6];
    [enc setBuffer:as_buf(o_gated_buf) offset:o_gated_off atIndex:7];
    [enc setBytes:&args length:sizeof(args) atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake(16, num_slots, 1)
        threadsPerThreadgroup:MTLSizeMake(use_16sg ? 512u : 256u, 1, 1)];
}

void BailingKernelDispatcher::encode_mla_latent_decode_nax_out_gate_q8(
    void* mtl_encoder_raw,
    void* q_latent_buf, uint64_t q_latent_off,
    void* kv_pool_q8_buf, uint64_t kv_pool_q8_off,
    void* seq_lens_buf, uint64_t seq_lens_off,
    void* slot_ids_buf, uint64_t slot_ids_off,
    void* page_tables_buf, uint64_t page_tables_off,
    void* partial_o_buf, uint64_t partial_o_off,
    void* partial_ml_buf, uint64_t partial_ml_off,
    const LoadedTensor& w_uv,
    void* g_gate_buf, uint64_t g_gate_off,
    void* o_gated_buf, uint64_t o_gated_off,
    uint32_t num_slots,
    uint32_t max_seq_len_in_batch,
    uint32_t mla_layer_idx,
    uint32_t num_mla_layers,
    uint32_t max_pages,
    float attn_scale,
    uint32_t max_splits_cap
) const {
    if (num_slots == 0u) return;
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_encoder_raw;

    // M5 Max 40-core resonance peak: sp = min(num_pages, 160 / C) for >= 16K ctx!
    const uint32_t num_pages = std::max<uint32_t>(2u, (max_seq_len_in_batch + 63u) >> 6u);
    const uint32_t cap_per_c = std::clamp<uint32_t>(160u / num_slots, 2u, std::max<uint32_t>(2u, max_splits_cap));
    uint32_t target_sp = cap_per_c;
    if (max_seq_len_in_batch <= 4096u) {
        target_sp = std::min<uint32_t>(cap_per_c, std::clamp<uint32_t>(64u / num_slots, 2u, 32u));
    } else if (max_seq_len_in_batch < 16384u) {
        target_sp = std::min<uint32_t>(cap_per_c, std::clamp<uint32_t>(120u / num_slots, 2u, 80u));
    }
    const uint32_t num_splits = std::max<uint32_t>(2u, std::min<uint32_t>(num_pages, target_sp));

    MlaDecodeArgs args{
        num_slots, mla_layer_idx, num_mla_layers, max_pages,
        num_splits, attn_scale, 0u, 0u
    };
    [enc setComputePipelineState:as_pso(pso_.mla_decode_splitk_nax_q8)];
    [enc setBuffer:as_buf(q_latent_buf) offset:q_latent_off atIndex:0];
    [enc setBuffer:as_buf(kv_pool_q8_buf) offset:kv_pool_q8_off atIndex:1];
    [enc setBuffer:as_buf(seq_lens_buf) offset:seq_lens_off atIndex:2];
    [enc setBuffer:as_buf(slot_ids_buf) offset:slot_ids_off atIndex:3];
    [enc setBuffer:as_buf(page_tables_buf) offset:page_tables_off atIndex:4];
    [enc setBuffer:as_buf(partial_o_buf) offset:partial_o_off atIndex:5];
    [enc setBuffer:as_buf(partial_ml_buf) offset:partial_ml_off atIndex:6];
    [enc setBuffer:as_buf(o_gated_buf) offset:o_gated_off atIndex:7]; // unused when num_splits >= 2
    [enc setBytes:&args length:sizeof(args) atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake(num_splits, 1, num_slots)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    const bool use_d2 = (num_slots == 1u);
    [enc setComputePipelineState:as_pso(use_d2 ? pso_.mla_splitk_reduce_out_gate_nax_d2
                                               : pso_.mla_splitk_reduce_out_gate_nax)];
    [enc setBuffer:as_buf(partial_o_buf) offset:partial_o_off atIndex:0];
    [enc setBuffer:as_buf(partial_ml_buf) offset:partial_ml_off atIndex:1];
    [enc setBuffer:as_buf(w_uv.mtl_buffer_raw) offset:w_uv.data_offset atIndex:2];
    [enc setBuffer:as_buf(g_gate_buf) offset:g_gate_off atIndex:3];
    [enc setBuffer:as_buf(o_gated_buf) offset:o_gated_off atIndex:4];
    [enc setBytes:&args length:sizeof(args) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(use_d2 ? 32 : 16, num_slots, 1)
        threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
}

void BailingKernelDispatcher::encode_mla_spec_verify_out_gate_q8(
    void* mtl_encoder_raw,
    void* q_latent_buf, uint64_t q_latent_off,
    void* kv_pool_q8_buf, uint64_t kv_pool_q8_off,
    void* page_tables_buf, uint64_t page_tables_off,
    void* o_latent_scratch_buf, uint64_t o_latent_scratch_off,
    void* partial_o_buf, uint64_t partial_o_off, size_t partial_o_bytes,
    void* partial_ml_buf, uint64_t partial_ml_off,
    const LoadedTensor& w_uv,
    void* g_gate_buf, uint64_t g_gate_off,
    void* o_gated_buf, uint64_t o_gated_off,
    uint32_t M,
    uint32_t past_len,
    uint32_t slot_id,
    uint32_t mla_layer_idx,
    uint32_t num_mla_layers,
    uint32_t max_pages,
    float attn_scale
) const {
    if (M == 0u) return;
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_encoder_raw;
    struct MlaPrefillW4ArgsHost {
        uint32_t M, past_len, mla_layer_idx, num_mla_layers;
        uint32_t max_pages, slot_id;
        float attn_scale;
        uint32_t num_splits, kv_win_start, kv_win_len, win_mode, pad0;
    };
    const uint32_t total_kv = past_len + M;
    const uint32_t num_pages = std::max<uint32_t>(1u, (total_kv + 63u) >> 6u);
    const uint32_t max_sp_mem = std::max<uint32_t>(1u, static_cast<uint32_t>(partial_o_bytes / (size_t(M) * 32768u)));
    const uint32_t target_sp = std::clamp<uint32_t>(160u / M, 1u, 32u);
    const uint32_t num_splits = std::max<uint32_t>(1u, std::min<uint32_t>({num_pages, max_sp_mem, target_sp}));

    MlaPrefillW4ArgsHost args{
        M, past_len, mla_layer_idx, num_mla_layers,
        max_pages, slot_id, attn_scale, num_splits, 0u, 0u, 0u, 0u
    };
    [enc setComputePipelineState:as_pso(pso_.mla_prefill_nax_paged_bm16_q8)];
    [enc setBuffer:as_buf(q_latent_buf) offset:q_latent_off atIndex:0];
    [enc setBuffer:as_buf(kv_pool_q8_buf) offset:kv_pool_q8_off atIndex:1];
    [enc setBuffer:as_buf(page_tables_buf) offset:page_tables_off atIndex:2];
    [enc setBuffer:as_buf(o_latent_scratch_buf) offset:o_latent_scratch_off atIndex:3];
    [enc setBuffer:as_buf(partial_o_buf) offset:partial_o_off atIndex:4];
    [enc setBuffer:as_buf(partial_ml_buf) offset:partial_ml_off atIndex:5];
    [enc setBytes:&args length:sizeof(args) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(M, num_splits, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    if (num_splits > 1u) {
        [enc setComputePipelineState:as_pso(pso_.mla_prefill_splitk_reduce_out_gate_nax)];
        [enc setBuffer:as_buf(partial_o_buf) offset:partial_o_off atIndex:0];
        [enc setBuffer:as_buf(partial_ml_buf) offset:partial_ml_off atIndex:1];
        [enc setBuffer:as_buf(w_uv.mtl_buffer_raw) offset:w_uv.data_offset atIndex:2];
        [enc setBuffer:as_buf(g_gate_buf) offset:g_gate_off atIndex:3];
        [enc setBuffer:as_buf(o_gated_buf) offset:o_gated_off atIndex:4];
        [enc setBytes:&args length:sizeof(args) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(16, M, 1)
            threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
    } else {
        encode_mla_out_proj_gate(
            mtl_encoder_raw, o_latent_scratch_buf, o_latent_scratch_off,
            w_uv, g_gate_buf, g_gate_off, o_gated_buf, o_gated_off, M);
    }
}

void BailingKernelDispatcher::encode_mla_latent_prefill_nax_q8(
    void* mtl_encoder_raw,
    void* q_latent_buf, uint64_t q_latent_off,
    void* kv_pool_q8_buf, uint64_t kv_pool_q8_off,
    void* page_tables_buf, uint64_t page_tables_off,
    void* o_latent_buf, uint64_t o_latent_off,
    void* kv_scratch_buf, uint64_t kv_scratch_off,
    void* partial_o_buf, uint64_t partial_o_off, size_t partial_o_bytes,
    void* partial_ml_buf, uint64_t partial_ml_off,
    uint32_t M,
    uint32_t past_len,
    uint32_t slot_id,
    uint32_t mla_layer_idx,
    uint32_t num_mla_layers,
    uint32_t max_pages,
    float attn_scale
) const {
    if (M == 0u) return;
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_encoder_raw;
    struct MlaPrefillW4ArgsHost {
        uint32_t M, past_len, mla_layer_idx, num_mla_layers;
        uint32_t max_pages, slot_id;
        float attn_scale;
        uint32_t num_splits, kv_win_start, kv_win_len, win_mode, pad0;
    };

    const uint32_t total_kv = past_len + M;
    constexpr uint32_t kWinCap = 16384u;

    void* po_buf = partial_o_buf ? partial_o_buf : kv_scratch_buf;
    uint64_t po_off = partial_o_buf ? partial_o_off : (kv_scratch_off + 19ull * 1024ull * 1024ull);
    size_t po_bytes = partial_o_buf ? partial_o_bytes : (10ull * 1024ull * 1024ull);
    void* pml_buf = partial_ml_buf ? partial_ml_buf : kv_scratch_buf;
    uint64_t pml_off = partial_ml_buf ? partial_ml_off : (kv_scratch_off + 20ull * 1024ull * 1024ull);

    if (M <= 15u) {
        const uint32_t num_pages = std::max<uint32_t>(1u, (total_kv + 63u) >> 6u);
        const uint32_t max_sp_mem = std::max<uint32_t>(1u, static_cast<uint32_t>(po_bytes / (size_t(M) * 32768u)));
        const uint32_t target_sp = std::clamp<uint32_t>(160u / M, 1u, 32u);
        const uint32_t num_splits = std::max<uint32_t>(1u, std::min<uint32_t>({num_pages, max_sp_mem, target_sp}));

        MlaPrefillW4ArgsHost args{
            M, past_len, mla_layer_idx, num_mla_layers,
            max_pages, slot_id, attn_scale, num_splits, 0u, 0u, 0u, 0u
        };
        [enc setComputePipelineState:as_pso(pso_.mla_prefill_nax_paged_bm16_q8)];
        [enc setBuffer:as_buf(q_latent_buf) offset:q_latent_off atIndex:0];
        [enc setBuffer:as_buf(kv_pool_q8_buf) offset:kv_pool_q8_off atIndex:1];
        [enc setBuffer:as_buf(page_tables_buf) offset:page_tables_off atIndex:2];
        [enc setBuffer:as_buf(o_latent_buf) offset:o_latent_off atIndex:3];
        [enc setBuffer:as_buf(po_buf) offset:po_off atIndex:4];
        [enc setBuffer:as_buf(pml_buf) offset:pml_off atIndex:5];
        [enc setBytes:&args length:sizeof(args) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(M, num_splits, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        if (num_splits > 1u) {
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [enc setComputePipelineState:as_pso(pso_.mla_prefill_splitk_reduce_nax)];
            [enc setBuffer:as_buf(po_buf) offset:po_off atIndex:0];
            [enc setBuffer:as_buf(pml_buf) offset:pml_off atIndex:1];
            [enc setBuffer:as_buf(o_latent_buf) offset:o_latent_off atIndex:2];
            [enc setBytes:&args length:sizeof(args) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(32, M, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        return;
    }

    if (total_kv <= kWinCap) {
        const uint32_t nqt = (M + 1u) >> 1u;
        uint32_t num_splits = 1u;
        if (M < 128u) {
            const uint32_t num_blocks = std::max<uint32_t>(1u, (total_kv + 255u) >> 8u);
            const uint32_t max_sp_mem = std::max<uint32_t>(1u, static_cast<uint32_t>(po_bytes / (size_t(M) * 32768u)));
            const uint32_t target_sp = std::clamp<uint32_t>(160u / std::max<uint32_t>(nqt, 1u), 1u, 8u);
            num_splits = std::max<uint32_t>(1u, std::min<uint32_t>({num_blocks, max_sp_mem, target_sp}));
        }

        MlaPrefillW4ArgsHost args{
            M, past_len, mla_layer_idx, num_mla_layers,
            max_pages, slot_id, attn_scale, num_splits, 0u, total_kv, 0u, 0u
        };
        [enc setComputePipelineState:as_pso(pso_.mla_pack_kv_contig_q8)];
        [enc setBuffer:as_buf(kv_pool_q8_buf) offset:kv_pool_q8_off atIndex:0];
        [enc setBuffer:as_buf(page_tables_buf) offset:page_tables_off atIndex:1];
        [enc setBuffer:as_buf(kv_scratch_buf) offset:kv_scratch_off atIndex:2];
        [enc setBytes:&args length:sizeof(args) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((total_kv + 63u) >> 6u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        [enc setComputePipelineState:as_pso(pso_.mla_prefill_nax_contig)];
        [enc setBuffer:as_buf(q_latent_buf) offset:q_latent_off atIndex:0];
        [enc setBuffer:as_buf(kv_scratch_buf) offset:kv_scratch_off atIndex:1];
        [enc setBuffer:as_buf(o_latent_buf) offset:o_latent_off atIndex:2];
        [enc setBuffer:as_buf(po_buf) offset:po_off atIndex:3];
        [enc setBuffer:as_buf(pml_buf) offset:pml_off atIndex:4];
        [enc setBytes:&args length:sizeof(args) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(nqt, num_splits, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        if (num_splits > 1u) {
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [enc setComputePipelineState:as_pso(pso_.mla_prefill_splitk_reduce_nax)];
            [enc setBuffer:as_buf(po_buf) offset:po_off atIndex:0];
            [enc setBuffer:as_buf(pml_buf) offset:pml_off atIndex:1];
            [enc setBuffer:as_buf(o_latent_buf) offset:o_latent_off atIndex:2];
            [enc setBytes:&args length:sizeof(args) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(32, M, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        return;
    }

    const uint32_t m_sub_cap = std::max<uint32_t>(2u, static_cast<uint32_t>(po_bytes / 32768u) & ~1u);
    for (uint32_t m_off = 0u; m_off < M; m_off += m_sub_cap) {
        const uint32_t m_sub = std::min<uint32_t>(m_sub_cap, M - m_off);
        const uint32_t past_sub = past_len + m_off;
        const uint32_t total_kv_sub = past_sub + m_sub;
        const uint64_t q_sub_off = q_latent_off + uint64_t(m_off) * 9216ull * sizeof(uint16_t);
        const uint64_t o_sub_off = o_latent_off + uint64_t(m_off) * 8192ull * sizeof(uint16_t);
        const uint32_t nqt = (m_sub + 1u) >> 1u;

        for (uint32_t ws = 0u; ws < total_kv_sub; ws += kWinCap) {
            const uint32_t wl = std::min<uint32_t>(kWinCap, total_kv_sub - ws);
            const uint32_t win_mode = (total_kv_sub <= kWinCap)
                                          ? 0u
                                          : ((ws == 0u) ? 1u : ((ws + wl >= total_kv_sub) ? 3u : 2u));

            MlaPrefillW4ArgsHost args{
                m_sub, past_sub, mla_layer_idx, num_mla_layers,
                max_pages, slot_id, attn_scale, 1u, ws, wl, win_mode, 0u
            };
            [enc setComputePipelineState:as_pso(pso_.mla_pack_kv_contig_q8)];
            [enc setBuffer:as_buf(kv_pool_q8_buf) offset:kv_pool_q8_off atIndex:0];
            [enc setBuffer:as_buf(page_tables_buf) offset:page_tables_off atIndex:1];
            [enc setBuffer:as_buf(kv_scratch_buf) offset:kv_scratch_off atIndex:2];
            [enc setBytes:&args length:sizeof(args) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((wl + 63u) >> 6u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            [enc setComputePipelineState:as_pso(pso_.mla_prefill_nax_contig)];
            [enc setBuffer:as_buf(q_latent_buf) offset:q_sub_off atIndex:0];
            [enc setBuffer:as_buf(kv_scratch_buf) offset:kv_scratch_off atIndex:1];
            [enc setBuffer:as_buf(o_latent_buf) offset:o_sub_off atIndex:2];
            [enc setBuffer:as_buf(po_buf) offset:po_off atIndex:3];
            [enc setBuffer:as_buf(pml_buf) offset:pml_off atIndex:4];
            [enc setBytes:&args length:sizeof(args) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(nqt, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            if (ws + wl < total_kv_sub || m_off + m_sub < M) {
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
        }
    }
}

void BailingKernelDispatcher::encode_mla_flash_prefill_std_win_q8(
    void* mtl_encoder_raw,
    void* kv_pool_q8_buf, uint64_t kv_pool_q8_off,
    void* page_tables_buf, uint64_t page_tables_off,
    const LoadedTensor& w_uk_t,
    const LoadedTensor& w_uv,
    void* q_b_buf, uint64_t q_b_off,
    void* positions_buf, uint64_t positions_off,
    void* g_gate_buf, uint64_t g_gate_off,
    void* q_std_scratch_buf, uint64_t q_std_scratch_off,
    void* kv_std_scratch_buf, uint64_t kv_std_scratch_off,
    void* partial_o_buf, uint64_t partial_o_off,
    void* o_gated_buf, uint64_t o_gated_off,
    uint32_t M,
    uint32_t past_len,
    uint32_t slot_id,
    uint32_t mla_layer_idx,
    uint32_t num_mla_layers,
    uint32_t max_pages,
    float attn_scale,
    float rope_theta
) const {
    if (M == 0u) return;
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_encoder_raw;
    struct MlaStdWinArgsHost {
        uint32_t M, past_len, mla_layer_idx, num_mla_layers;
        uint32_t max_pages, slot_id;
        float attn_scale, rope_theta;
        uint32_t kv_win_start, kv_win_len, win_mode, pad0;
    };

    // Zero-extra-VRAM scratch slices inside kv_std_scratch_buf (sc_w_bf16 = 30.05 MiB):
    const uint64_t k_win_off   = kv_std_scratch_off;                              // 12.00 MiB [16, 2048, 192] BF16
    const uint64_t v_win_off   = kv_std_scratch_off + 12ull * 1024ull * 1024ull;  //  8.00 MiB [16, 2048, 128] BF16
    const uint64_t ckv_off     = kv_std_scratch_off + 20ull * 1024ull * 1024ull;  //  2.00 MiB [2048, 512] BF16
    const uint64_t kpe_off     = kv_std_scratch_off + 22ull * 1024ull * 1024ull;  //  0.25 MiB [2048, 64] BF16
    const uint64_t pml_off     = kv_std_scratch_off + 24ull * 1024ull * 1024ull;  //  0.25 MiB [M, 16] float2

    constexpr uint32_t kWinCap = 2048u;
    const uint32_t total_kv = past_len + M;

    for (uint32_t ws = 0u; ws < total_kv; ws += kWinCap) {
        const uint32_t wl = std::min<uint32_t>(kWinCap, total_kv - ws);
        const uint32_t win_mode = (total_kv <= kWinCap)
                                      ? 0u
                                      : ((ws == 0u) ? 1u : ((ws + wl >= total_kv) ? 3u : 2u));

        MlaStdWinArgsHost args{
            M, past_len, mla_layer_idx, num_mla_layers,
            max_pages, slot_id, attn_scale, rope_theta,
            ws, wl, win_mode, 0u
        };

        // 1. On ws == 0, overlap Q_std RoPE prep CONCURRENTLY with window 0 Q8 unpack (disjoint buffers!)
        if (ws == 0u) {
            [enc setComputePipelineState:as_pso(pso_.mla_q_rope_std_prep)];
            [enc setBuffer:as_buf(q_b_buf) offset:q_b_off atIndex:0];
            [enc setBuffer:as_buf(positions_buf) offset:positions_off atIndex:1];
            [enc setBuffer:as_buf(q_std_scratch_buf) offset:q_std_scratch_off atIndex:2];
            [enc setBytes:&args length:sizeof(args) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((M + 7u) >> 3u, 16, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        [enc setComputePipelineState:as_pso(pso_.mla_q8_unpack_ckv_kpe_window)];
        [enc setBuffer:as_buf(kv_pool_q8_buf) offset:kv_pool_q8_off atIndex:0];
        [enc setBuffer:as_buf(page_tables_buf) offset:page_tables_off atIndex:1];
        [enc setBuffer:as_buf(kv_std_scratch_buf) offset:ckv_off atIndex:2];
        [enc setBuffer:as_buf(kv_std_scratch_buf) offset:kpe_off atIndex:3];
        [enc setBytes:&args length:sizeof(args) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((wl + 63u) >> 6u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // 2. 61.9 TFLOPS BF16 NAX KV decompression -> K_win [16, wl, 192] & V_win [16, wl, 128]
        [enc setComputePipelineState:as_pso(pso_.mla_decompress_kv_std_window_nax)];
        [enc setBuffer:as_buf(kv_std_scratch_buf) offset:ckv_off atIndex:0];
        [enc setBuffer:as_buf(kv_std_scratch_buf) offset:kpe_off atIndex:1];
        [enc setBuffer:as_buf(w_uk_t.mtl_buffer_raw) offset:w_uk_t.data_offset atIndex:2];
        [enc setBuffer:as_buf(w_uv.mtl_buffer_raw) offset:w_uv.data_offset atIndex:3];
        [enc setBuffer:as_buf(kv_std_scratch_buf) offset:k_win_off atIndex:4];
        [enc setBuffer:as_buf(kv_std_scratch_buf) offset:v_win_off atIndex:5];
        [enc setBytes:&args length:sizeof(args) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(4, (wl + 63u) >> 6u, 16)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // 3. 50 TFLOPS Windowed Standard BF16 NAX FlashMLA (online merge + fused sigmoid(g_gate) on final window!)
        [enc setComputePipelineState:as_pso(pso_.mla_flash_prefill_std_win_nax)];
        [enc setBuffer:as_buf(q_std_scratch_buf) offset:q_std_scratch_off atIndex:0];
        [enc setBuffer:as_buf(kv_std_scratch_buf) offset:k_win_off atIndex:1];
        [enc setBuffer:as_buf(kv_std_scratch_buf) offset:v_win_off atIndex:2];
        [enc setBuffer:as_buf(g_gate_buf) offset:g_gate_off atIndex:3];
        [enc setBuffer:as_buf(partial_o_buf) offset:partial_o_off atIndex:4];
        [enc setBuffer:as_buf(kv_std_scratch_buf) offset:pml_off atIndex:5];
        [enc setBuffer:as_buf(o_gated_buf) offset:o_gated_off atIndex:6];
        [enc setBytes:&args length:sizeof(args) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake((M + 31u) >> 5u, 16, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        if (ws + wl < total_kv) {
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
    }
}

void BailingKernelDispatcher::encode_mla_flash_prefill_std(
    void* mtl_encoder_raw,
    void* kv_pool_buf, uint64_t kv_pool_off,
    void* page_tables_buf, uint64_t page_tables_off,
    const LoadedTensor& w_uk_t,
    const LoadedTensor& w_uv,
    void* q_b_buf, uint64_t q_b_off,
    void* positions_buf, uint64_t positions_off,
    void* g_gate_buf, uint64_t g_gate_off,
    void* scratch_q_lat_buf, uint64_t scratch_q_lat_off,
    void* scratch_o_lat_buf, uint64_t scratch_o_lat_off,
    void* o_gated_buf, uint64_t o_gated_off,
    uint32_t M,
    uint32_t slot_id,
    uint32_t mla_layer_idx,
    uint32_t num_mla_layers,
    uint32_t max_pages,
    float attn_scale,
    float rope_theta
) const {
    if (M == 0u) return;
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_encoder_raw;

    const uint64_t k_nope_off = scratch_q_lat_off;
    const uint64_t q_pe_off   = scratch_q_lat_off + uint64_t(M) * 4096u;
    const uint64_t k_pe_off   = scratch_q_lat_off + uint64_t(M) * 6144u;
    const uint64_t v_out_off  = scratch_o_lat_off;

    MlaExpandKvArgs ea{M, mla_layer_idx, num_mla_layers, max_pages, slot_id, rope_theta, 0u, 0u};
    [enc setComputePipelineState:as_pso(pso_.mla_expand_kv_nax)];
    [enc setBuffer:as_buf(kv_pool_buf) offset:kv_pool_off atIndex:0];
    [enc setBuffer:as_buf(page_tables_buf) offset:page_tables_off atIndex:1];
    [enc setBuffer:as_buf(w_uk_t.mtl_buffer_raw) offset:w_uk_t.data_offset atIndex:2];
    [enc setBuffer:as_buf(w_uv.mtl_buffer_raw) offset:w_uv.data_offset atIndex:3];
    [enc setBuffer:as_buf(q_b_buf) offset:q_b_off atIndex:4];
    [enc setBuffer:as_buf(positions_buf) offset:positions_off atIndex:5];
    [enc setBuffer:as_buf(scratch_q_lat_buf) offset:k_nope_off atIndex:6];
    [enc setBuffer:as_buf(scratch_o_lat_buf) offset:v_out_off atIndex:7];
    [enc setBuffer:as_buf(scratch_q_lat_buf) offset:k_pe_off atIndex:8];
    [enc setBuffer:as_buf(scratch_q_lat_buf) offset:q_pe_off atIndex:9];
    [enc setBytes:&ea length:sizeof(ea) atIndex:10];
    [enc dispatchThreadgroups:MTLSizeMake(4, (M + 63u) >> 6u, 16)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    MlaFlashStdArgs fa{M, 0u, mla_layer_idx, num_mla_layers, max_pages, slot_id, attn_scale, rope_theta};
    [enc setComputePipelineState:as_pso(pso_.mla_flash_prefill_nax_std)];
    [enc setBuffer:as_buf(q_b_buf) offset:q_b_off atIndex:0];
    [enc setBuffer:as_buf(scratch_q_lat_buf) offset:q_pe_off atIndex:1];
    [enc setBuffer:as_buf(scratch_q_lat_buf) offset:k_nope_off atIndex:2];
    [enc setBuffer:as_buf(scratch_q_lat_buf) offset:k_pe_off atIndex:3];
    [enc setBuffer:as_buf(scratch_o_lat_buf) offset:v_out_off atIndex:4];
    [enc setBuffer:as_buf(g_gate_buf) offset:g_gate_off atIndex:5];
    [enc setBuffer:as_buf(o_gated_buf) offset:o_gated_off atIndex:6];
    [enc setBytes:&fa length:sizeof(fa) atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake((M + 31u) >> 5u, 16, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void BailingKernelDispatcher::encode_moe_with_shared_concurrent(
    void* mtl_encoder_raw,
    void* x_buf, uint64_t x_off,
    const LoadedTensor& shared_gu,
    const LoadedTensor& shared_down,
    const LoadedTensor& w_gate,
    const LoadedTensor& expert_bias,
    const LoadedTensor& experts_gu,
    const LoadedTensor& experts_down,
    void* y_out_buf, uint64_t y_out_off,
    const BailingScratchBuffers& sc,
    uint32_t M,
    uint32_t hidden,
    uint32_t inter,
    uint32_t num_experts,
    uint32_t top_k,
    uint32_t n_group,
    uint32_t topk_group,
    float scaling_factor,
    uint32_t nax_thresh,
    void* h_residual_buf,
    uint64_t h_residual_off,
    const LoadedTensor* next_norm_w,
    void* next_norm_out_buf,
    uint64_t next_norm_out_off,
    float rms_eps
) const {
    if (M == 0u) return;
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_encoder_raw;
    BailingMoeExpertArgs ea{M, hidden, inter, num_experts};

    // ------------------------------------------------------------------------
    // Wave 3 Track C: 4-Wave Zero-Atomic Direct-9 MoE M == 1 Path (0.829 -> 0.712 ms!)
    // ------------------------------------------------------------------------
    if (M == 1u && top_k == 8u && hidden == 1536u && inter == 512u && num_experts == 128u) {
        // Wave 1: 128-TG Split-K=3 router gate_w GEMV
        Bf16GemmArgs ga{1u, num_experts, hidden, 1u};
        [enc setComputePipelineState:as_pso(pso_.moe_gate_gemv_m1_sk3)];
        [enc setBuffer:as_buf(x_buf) offset:x_off atIndex:0];
        [enc setBuffer:as_buf(w_gate.mtl_buffer_raw) offset:w_gate.data_offset atIndex:1];
        [enc setBuffer:as_buf(sc.router_logits) offset:0 atIndex:2];
        [enc setBytes:&ga length:sizeof(ga) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(num_experts, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(96, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // Wave 2: Fused SG32 router + 9-expert Gate+Up+SiLU GEMV (TG(0,0,0) writes topk_ids & topk_weights!)
        BailingMoeFusedRouteArgs fra{hidden, inter, num_experts, scaling_factor};
        [enc setComputePipelineState:as_pso(pso_.moe_gu_direct9_route_m1)];
        [enc setBuffer:as_buf(x_buf) offset:x_off atIndex:0];
        [enc setBuffer:as_buf(experts_gu.mtl_buffer_raw) offset:experts_gu.data_offset atIndex:1];
        [enc setBuffer:as_buf(experts_gu.mtl_buffer_raw) offset:experts_gu.sb_offset atIndex:2];
        [enc setBuffer:as_buf(shared_gu.mtl_buffer_raw) offset:shared_gu.data_offset atIndex:3];
        [enc setBuffer:as_buf(shared_gu.mtl_buffer_raw) offset:shared_gu.sb_offset atIndex:4];
        [enc setBuffer:as_buf(sc.router_logits) offset:0 atIndex:5];
        [enc setBuffer:as_buf(expert_bias.mtl_buffer_raw) offset:expert_bias.data_offset atIndex:6];
        [enc setBuffer:as_buf(sc.topk_ids) offset:0 atIndex:7];
        [enc setBuffer:as_buf(sc.topk_weights) offset:0 atIndex:8];
        [enc setBuffer:as_buf(sc.moe_mid) offset:0 atIndex:9];
        [enc setBuffer:as_buf(sc.sh_mid) offset:0 atIndex:10];
        [enc setBytes:&fra length:sizeof(fra) atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake(inter >> 2u, 1, 9)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // Wave 3: Split-9 contiguous Down GEMV -> FP32 [9, 1536] in sc.moe_slot_out
        BailingMoeExpertArgs dn_ea{top_k, hidden, inter, num_experts};
        [enc setComputePipelineState:as_pso(pso_.moe_dn_split9_f32_m1)];
        [enc setBuffer:as_buf(sc.moe_mid) offset:0 atIndex:0];
        [enc setBuffer:as_buf(sc.sh_mid) offset:0 atIndex:1];
        [enc setBuffer:as_buf(experts_down.mtl_buffer_raw) offset:experts_down.data_offset atIndex:2];
        [enc setBuffer:as_buf(experts_down.mtl_buffer_raw) offset:experts_down.sb_offset atIndex:3];
        [enc setBuffer:as_buf(shared_down.mtl_buffer_raw) offset:shared_down.data_offset atIndex:4];
        [enc setBuffer:as_buf(shared_down.mtl_buffer_raw) offset:shared_down.sb_offset atIndex:5];
        [enc setBuffer:as_buf(sc.topk_ids) offset:0 atIndex:6];
        [enc setBuffer:as_buf(sc.topk_weights) offset:0 atIndex:7];
        [enc setBuffer:as_buf(sc.moe_slot_out) offset:0 atIndex:8];
        [enc setBytes:&dn_ea length:sizeof(dn_ea) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(hidden >> 3u, 1, 9)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // Wave 4: 768-thread Gather9 + In-Place ResidualAdd + Next RMSNorm (or Gather9-only)
        if (next_norm_w != nullptr && h_residual_buf != nullptr && next_norm_out_buf != nullptr) {
            BailingNormArgs na{1u, hidden, 1u, rms_eps};
            [enc setComputePipelineState:as_pso(pso_.moe_gather9_res_rmsnorm_m1)];
            [enc setBuffer:as_buf(sc.moe_slot_out) offset:0 atIndex:0];
            [enc setBuffer:as_buf(h_residual_buf) offset:h_residual_off atIndex:1];
            [enc setBuffer:as_buf(next_norm_w->mtl_buffer_raw) offset:next_norm_w->data_offset atIndex:2];
            [enc setBuffer:as_buf(next_norm_out_buf) offset:next_norm_out_off atIndex:3];
            [enc setBytes:&na length:sizeof(na) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(768, 1, 1)];
        } else {
            [enc setComputePipelineState:as_pso(pso_.moe_gather9_only_m1)];
            [enc setBuffer:as_buf(sc.moe_slot_out) offset:0 atIndex:0];
            [enc setBuffer:as_buf(y_out_buf) offset:y_out_off atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(768, 1, 1)];
        }
        return;
    }

    if (M == 1u && top_k == 8u) {
        // Generic M == 1 fallback
        encode_bf16_linear(mtl_encoder_raw, x_buf, x_off, w_gate, nullptr, 0, sc.router_logits, 0, 1u, true);
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        BailingMoeRouteArgs ra{
            1u, num_experts, top_k, n_group, topk_group,
            nax_thresh, hidden, inter, scaling_factor, 16u
        };
        [enc setComputePipelineState:as_pso(pso_.moe_route_m1_1sg)];
        [enc setBuffer:as_buf(sc.router_logits) offset:0 atIndex:0];
        [enc setBuffer:as_buf(expert_bias.mtl_buffer_raw) offset:expert_bias.data_offset atIndex:1];
        [enc setBuffer:as_buf(sc.topk_ids) offset:0 atIndex:2];
        [enc setBuffer:as_buf(sc.topk_weights) offset:0 atIndex:3];
        [enc setBytes:&ra length:sizeof(ra) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        [enc setComputePipelineState:as_pso(pso_.shared_gu_silu_gemv)];
        [enc setBuffer:as_buf(x_buf) offset:x_off atIndex:0];
        [enc setBuffer:as_buf(shared_gu.mtl_buffer_raw) offset:shared_gu.data_offset atIndex:1];
        [enc setBuffer:as_buf(shared_gu.mtl_buffer_raw) offset:shared_gu.sb_offset atIndex:2];
        [enc setBuffer:as_buf(sc.sh_mid) offset:0 atIndex:3];
        [enc setBytes:&ea length:sizeof(ea) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((inter + 3u) >> 2u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        [enc setComputePipelineState:as_pso(pso_.moe_gu_direct9_m1)];
        [enc setBuffer:as_buf(x_buf) offset:x_off atIndex:0];
        [enc setBuffer:as_buf(experts_gu.mtl_buffer_raw) offset:experts_gu.data_offset atIndex:1];
        [enc setBuffer:as_buf(experts_gu.mtl_buffer_raw) offset:experts_gu.sb_offset atIndex:2];
        [enc setBuffer:as_buf(shared_gu.mtl_buffer_raw) offset:shared_gu.data_offset atIndex:3];
        [enc setBuffer:as_buf(shared_gu.mtl_buffer_raw) offset:shared_gu.sb_offset atIndex:4];
        [enc setBuffer:as_buf(sc.topk_ids) offset:0 atIndex:5];
        [enc setBuffer:as_buf(sc.moe_mid) offset:0 atIndex:6];
        [enc setBuffer:as_buf(sc.sh_mid) offset:0 atIndex:7];
        [enc setBytes:&ea length:sizeof(ea) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake((inter + 3u) >> 2u, 1, top_k)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        BailingMoeExpertArgs dn_ea{top_k, hidden, inter, num_experts};
        [enc setComputePipelineState:as_pso(pso_.moe_dn_sum_direct9_m1)];
        [enc setBuffer:as_buf(sc.moe_mid) offset:0 atIndex:0];
        [enc setBuffer:as_buf(sc.sh_mid) offset:0 atIndex:1];
        [enc setBuffer:as_buf(experts_down.mtl_buffer_raw) offset:experts_down.data_offset atIndex:2];
        [enc setBuffer:as_buf(experts_down.mtl_buffer_raw) offset:experts_down.sb_offset atIndex:3];
        [enc setBuffer:as_buf(shared_down.mtl_buffer_raw) offset:shared_down.data_offset atIndex:4];
        [enc setBuffer:as_buf(shared_down.mtl_buffer_raw) offset:shared_down.sb_offset atIndex:5];
        [enc setBuffer:as_buf(sc.topk_ids) offset:0 atIndex:6];
        [enc setBuffer:as_buf(sc.topk_weights) offset:0 atIndex:7];
        [enc setBuffer:as_buf(y_out_buf) offset:y_out_off atIndex:8];
        [enc setBytes:&dn_ea length:sizeof(dn_ea) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake((hidden + 3u) >> 2u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        if (next_norm_w != nullptr && h_residual_buf != nullptr && next_norm_out_buf != nullptr) {
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            encode_residual_add_rmsnorm(
                mtl_encoder_raw, h_residual_buf, h_residual_off, y_out_buf, y_out_off,
                *next_norm_w, next_norm_out_buf, next_norm_out_off, 1u, hidden, true, rms_eps);
        }
        return;
    }

    const bool may_use_nax = (M * top_k > nax_thresh);
    const bool use_split_moe_w3 = (M >= 48u && top_k == 8u && may_use_nax && sc.w_bf16 != nullptr);
    const uint32_t nax_bm = use_split_moe_w3
                                ? ((M >= 1024u) ? 64u : 32u)
                                : ((M >= 1024u) ? 64u : (M >= 256u) ? 32u : 16u);
    const bool decode_fast = (M <= 8u);

    // ------------------------------------------------------------------------
    // Wave 3 Track B: 8 KiB 4-TGs/core Split-GU + Direct-tA Adaptive-DN Prefill (M >= 48)
    // ------------------------------------------------------------------------
    if (use_split_moe_w3) {
        // Wave 1 (CONCURRENT): Router logits [M, 128] || shared Gate+Up BF16 NAX -> sh_gu
        encode_bf16_linear(mtl_encoder_raw, x_buf, x_off, w_gate, nullptr, 0, sc.router_logits, 0, M, true);
        encode_affine4_lora_linear(
            mtl_encoder_raw, x_buf, x_off, shared_gu, nullptr,
            nullptr, 0, sc.w_bf16, 0, sc.sh_gu, 0, nullptr, 0, M, false);
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // Wave 2a (CONCURRENT): Shared SwiGLU || Parallel Router || Dequant shared_down -> sc.w_bf16
        encode_swiglu_split(mtl_encoder_raw, sc.sh_gu, 0, sc.sh_mid, 0, M, inter);

        BailingMoeRouteArgs ra{
            M, num_experts, top_k, n_group, topk_group,
            nax_thresh, hidden, inter, scaling_factor, nax_bm
        };
        [enc setComputePipelineState:as_pso(pso_.moe_route_parallel)];
        [enc setBuffer:as_buf(sc.router_logits) offset:0 atIndex:0];
        [enc setBuffer:as_buf(expert_bias.mtl_buffer_raw) offset:expert_bias.data_offset atIndex:1];
        [enc setBuffer:as_buf(sc.topk_ids) offset:0 atIndex:2];
        [enc setBuffer:as_buf(sc.topk_weights) offset:0 atIndex:3];
        [enc setBytes:&ra length:sizeof(ra) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((M + 3u) >> 2u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        const uint32_t sd_groups = hidden * (inter >> 6u);
        BailingDequantArgs sd_dq{hidden, inter, sd_groups, 0u};
        [enc setComputePipelineState:as_pso(pso_.dequant_a4_bf16)];
        [enc setBuffer:as_buf(shared_down.mtl_buffer_raw) offset:shared_down.data_offset atIndex:0];
        [enc setBuffer:as_buf(shared_down.mtl_buffer_raw) offset:shared_down.sb_offset atIndex:1];
        [enc setBuffer:as_buf(sc.w_bf16) offset:0 atIndex:2];
        [enc setBytes:&sd_dq length:sizeof(sd_dq) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((sd_groups + 31u) >> 5u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // Wave 2b (CONCURRENT): 1-TG dedup_scatter_split || shared_down BF16 NAX -> sc.sh_out
        [enc setComputePipelineState:as_pso(pso_.moe_dedup_scatter_split)];
        [enc setBuffer:as_buf(sc.topk_ids) offset:0 atIndex:0];
        [enc setBuffer:as_buf(sc.topk_weights) offset:0 atIndex:1];
        [enc setBuffer:as_buf(sc.expert_offsets) offset:0 atIndex:2];
        [enc setBuffer:as_buf(sc.sorted_tok_slot) offset:0 atIndex:3];
        [enc setBuffer:as_buf(sc.sorted_weights) offset:0 atIndex:4];
        [enc setBuffer:as_buf(sc.active_gemv_ids) offset:0 atIndex:5];
        [enc setBuffer:as_buf(sc.active_nax_ids) offset:0 atIndex:6];
        [enc setBuffer:as_buf(sc.indirect_args) offset:0 atIndex:7];
        [enc setBytes:&ra length:sizeof(ra) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        DenseArgs sd_da{M, hidden, inter, 0u};
        [enc setComputePipelineState:as_pso(pso_.nax_bf16_dynamic)];
        [enc setBuffer:as_buf(sc.sh_mid) offset:0 atIndex:0];
        [enc setBuffer:as_buf(sc.w_bf16) offset:0 atIndex:1];
        [enc setBuffer:as_buf(sc.sh_out) offset:0 atIndex:2];
        [enc setBuffer:as_buf(sc.sh_out) offset:0 atIndex:3];
        [enc setBytes:&sd_da length:sizeof(sd_da) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((hidden + 63u) >> 6u, (M + 63u) >> 6u, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // Wave 3a: 8 KiB Split-GU BF16 NAX (z=0 Gate -> sc.moe_mid, z=1 Up -> sc.moe_slot_out)
        void* gu_split_pso = (nax_bm == 64u) ? pso_.moe_gu_split_nax_bf16_m64
                                             : pso_.moe_gu_split_nax_bf16_m32;
        [enc setComputePipelineState:as_pso(gu_split_pso)];
        [enc setBuffer:as_buf(x_buf) offset:x_off atIndex:0];
        [enc setBuffer:as_buf(experts_gu.mtl_buffer_raw) offset:experts_gu.data_offset atIndex:1];
        [enc setBuffer:as_buf(experts_gu.mtl_buffer_raw) offset:experts_gu.sb_offset atIndex:2];
        [enc setBuffer:as_buf(sc.expert_offsets) offset:0 atIndex:3];
        [enc setBuffer:as_buf(sc.sorted_tok_slot) offset:0 atIndex:4];
        [enc setBuffer:as_buf(sc.active_nax_ids) offset:0 atIndex:5];
        [enc setBuffer:as_buf(sc.moe_mid) offset:0 atIndex:6];
        [enc setBuffer:as_buf(sc.moe_slot_out) offset:0 atIndex:7];
        [enc setBytes:&ea length:sizeof(ea) atIndex:8];
        [enc dispatchThreadgroupsWithIndirectBuffer:as_buf(sc.indirect_args)
                               indirectBufferOffset:6u * sizeof(uint32_t)
                              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // Wave 3b: Vectorized uint4 In-Place SwiGLU Merge
        const uint32_t tot_u4 = (M * 8u * inter) >> 3u;
        [enc setComputePipelineState:as_pso(pso_.moe_swiglu_merge_bf16)];
        [enc setBuffer:as_buf(sc.moe_mid) offset:0 atIndex:0];
        [enc setBuffer:as_buf(sc.moe_slot_out) offset:0 atIndex:1];
        [enc setBytes:&ea length:sizeof(ea) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(tot_u4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // Wave 3c: Sparse GEMV experts overwrite their slices cleanly in sc.moe_mid
        [enc setComputePipelineState:as_pso(pso_.moe_gu_gemv)];
        [enc setBuffer:as_buf(x_buf) offset:x_off atIndex:0];
        [enc setBuffer:as_buf(experts_gu.mtl_buffer_raw) offset:experts_gu.data_offset atIndex:1];
        [enc setBuffer:as_buf(experts_gu.mtl_buffer_raw) offset:experts_gu.sb_offset atIndex:2];
        [enc setBuffer:as_buf(sc.expert_offsets) offset:0 atIndex:3];
        [enc setBuffer:as_buf(sc.sorted_tok_slot) offset:0 atIndex:4];
        [enc setBuffer:as_buf(sc.active_gemv_ids) offset:0 atIndex:5];
        [enc setBuffer:as_buf(sc.moe_mid) offset:0 atIndex:6];
        [enc setBytes:&ea length:sizeof(ea) atIndex:7];
        [enc dispatchThreadgroupsWithIndirectBuffer:as_buf(sc.indirect_args)
                               indirectBufferOffset:0
                              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // Wave 4 (CONCURRENT): Down GEMV || 8 KiB Direct-tA Adaptive BF16 NAX Down -> sc.moe_slot_out
        [enc setComputePipelineState:as_pso(pso_.moe_dn_gemv)];
        [enc setBuffer:as_buf(sc.moe_mid) offset:0 atIndex:0];
        [enc setBuffer:as_buf(experts_down.mtl_buffer_raw) offset:experts_down.data_offset atIndex:1];
        [enc setBuffer:as_buf(experts_down.mtl_buffer_raw) offset:experts_down.sb_offset atIndex:2];
        [enc setBuffer:as_buf(sc.expert_offsets) offset:0 atIndex:3];
        [enc setBuffer:as_buf(sc.sorted_tok_slot) offset:0 atIndex:4];
        [enc setBuffer:as_buf(sc.sorted_weights) offset:0 atIndex:5];
        [enc setBuffer:as_buf(sc.active_gemv_ids) offset:0 atIndex:6];
        [enc setBuffer:as_buf(sc.moe_slot_out) offset:0 atIndex:7];
        [enc setBytes:&ea length:sizeof(ea) atIndex:8];
        [enc dispatchThreadgroupsWithIndirectBuffer:as_buf(sc.indirect_args)
                               indirectBufferOffset:3u * sizeof(uint32_t)
                              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        void* dn_ad_pso = (nax_bm == 64u) ? pso_.moe_dn_nax_bf16_adapt64
                                          : pso_.moe_dn_nax_bf16_adapt32;
        [enc setComputePipelineState:as_pso(dn_ad_pso)];
        [enc setBuffer:as_buf(sc.moe_mid) offset:0 atIndex:0];
        [enc setBuffer:as_buf(experts_down.mtl_buffer_raw) offset:experts_down.data_offset atIndex:1];
        [enc setBuffer:as_buf(experts_down.mtl_buffer_raw) offset:experts_down.sb_offset atIndex:2];
        [enc setBuffer:as_buf(sc.expert_offsets) offset:0 atIndex:3];
        [enc setBuffer:as_buf(sc.sorted_tok_slot) offset:0 atIndex:4];
        [enc setBuffer:as_buf(sc.sorted_weights) offset:0 atIndex:5];
        [enc setBuffer:as_buf(sc.active_nax_ids) offset:0 atIndex:6];
        [enc setBuffer:as_buf(sc.moe_slot_out) offset:0 atIndex:7];
        [enc setBytes:&ea length:sizeof(ea) atIndex:8];
        [enc dispatchThreadgroupsWithIndirectBuffer:as_buf(sc.indirect_args)
                               indirectBufferOffset:9u * sizeof(uint32_t)
                              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // Wave 5: FUSED Gather + AddShared + In-Place ResidualAdd + Next-Layer RMSNorm
        if (next_norm_w != nullptr && h_residual_buf != nullptr && next_norm_out_buf != nullptr) {
            BailingGatherNormArgs gna{M, hidden, top_k, rms_eps};
            [enc setComputePipelineState:as_pso(pso_.moe_gather_residual_rmsnorm)];
            [enc setBuffer:as_buf(sc.moe_slot_out) offset:0 atIndex:0];
            [enc setBuffer:as_buf(sc.sh_out) offset:0 atIndex:1];
            [enc setBuffer:as_buf(h_residual_buf) offset:h_residual_off atIndex:2];
            [enc setBuffer:as_buf(next_norm_w->mtl_buffer_raw) offset:next_norm_w->data_offset atIndex:3];
            [enc setBuffer:as_buf(next_norm_out_buf) offset:next_norm_out_off atIndex:4];
            [enc setBytes:&gna length:sizeof(gna) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            BailingGatherArgs ga{M, hidden, top_k, 0u};
            [enc setComputePipelineState:as_pso(pso_.moe_gather_add_shared)];
            [enc setBuffer:as_buf(sc.moe_slot_out) offset:0 atIndex:0];
            [enc setBuffer:as_buf(sc.sh_out) offset:0 atIndex:1];
            [enc setBuffer:as_buf(y_out_buf) offset:y_out_off atIndex:2];
            [enc setBytes:&ga length:sizeof(ga) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(hidden >> 3u, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        return;
    }

    // ------------------------------------------------------------------------
    // Wave 1 (CONCURRENT):
    //   - Router logits [M, 128] FP32
    //   - Decode (M<=8): FUSED shared Gate+Up+SiLU -> sh_mid (0 sh_gu roundtrip!)
    //   - Prefill (M>8): shared Gate+Up BF16 NAX -> sh_gu (ZERO INT8 quant pass!)
    // ------------------------------------------------------------------------
    encode_bf16_linear(mtl_encoder_raw, x_buf, x_off, w_gate, nullptr, 0, sc.router_logits, 0, M, true);

    if (decode_fast) {
        [enc setComputePipelineState:as_pso(pso_.shared_gu_silu_gemv)];
        [enc setBuffer:as_buf(x_buf) offset:x_off atIndex:0];
        [enc setBuffer:as_buf(shared_gu.mtl_buffer_raw) offset:shared_gu.data_offset atIndex:1];
        [enc setBuffer:as_buf(shared_gu.mtl_buffer_raw) offset:shared_gu.sb_offset atIndex:2];
        [enc setBuffer:as_buf(sc.sh_mid) offset:0 atIndex:3];
        [enc setBytes:&ea length:sizeof(ea) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((inter + 3u) >> 2u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        encode_affine4_lora_linear(
            mtl_encoder_raw, x_buf, x_off, shared_gu, nullptr,
            nullptr, 0, sc.w_bf16, 0, sc.sh_gu, 0, nullptr, 0, M, false);
    }

    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    // ------------------------------------------------------------------------
    // Wave 2 (CONCURRENT):
    //   - Decode (M<=8): Bailing router+dedup (1 TG) || shared_down (48 TGs @ 530 GB/s!)
    //   - Prefill (M>8): Shared SwiGLU || Bailing parallel router -> dedup scatter
    // ------------------------------------------------------------------------
    if (decode_fast) {
        encode_affine4_lora_linear(
            mtl_encoder_raw, sc.sh_mid, 0, shared_down, nullptr,
            nullptr, 0, sc.w_bf16, 0, sc.sh_out, 0, nullptr, 0, M, false);
    } else {
        encode_swiglu_split(mtl_encoder_raw, sc.sh_gu, 0, sc.sh_mid, 0, M, inter);
    }

    BailingMoeRouteArgs ra{
        M, num_experts, top_k, n_group, topk_group,
        nax_thresh, hidden, inter, scaling_factor, nax_bm
    };
    if (M <= 16u) {
        [enc setComputePipelineState:as_pso(pso_.moe_route_dedup_sort)];
        [enc setBuffer:as_buf(sc.router_logits) offset:0 atIndex:0];
        [enc setBuffer:as_buf(expert_bias.mtl_buffer_raw) offset:expert_bias.data_offset atIndex:1];
        [enc setBuffer:as_buf(sc.topk_ids) offset:0 atIndex:2];
        [enc setBuffer:as_buf(sc.topk_weights) offset:0 atIndex:3];
        [enc setBuffer:as_buf(sc.expert_offsets) offset:0 atIndex:4];
        [enc setBuffer:as_buf(sc.sorted_tok_slot) offset:0 atIndex:5];
        [enc setBuffer:as_buf(sc.sorted_weights) offset:0 atIndex:6];
        [enc setBuffer:as_buf(sc.active_gemv_ids) offset:0 atIndex:7];
        [enc setBuffer:as_buf(sc.active_nax_ids) offset:0 atIndex:8];
        [enc setBuffer:as_buf(sc.indirect_args) offset:0 atIndex:9];
        [enc setBytes:&ra length:sizeof(ra) atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        [enc setComputePipelineState:as_pso(pso_.moe_route_parallel)];
        [enc setBuffer:as_buf(sc.router_logits) offset:0 atIndex:0];
        [enc setBuffer:as_buf(expert_bias.mtl_buffer_raw) offset:expert_bias.data_offset atIndex:1];
        [enc setBuffer:as_buf(sc.topk_ids) offset:0 atIndex:2];
        [enc setBuffer:as_buf(sc.topk_weights) offset:0 atIndex:3];
        [enc setBytes:&ra length:sizeof(ra) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((M + 3u) >> 2u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        [enc setComputePipelineState:as_pso(pso_.moe_dedup_scatter)];
        [enc setBuffer:as_buf(sc.topk_ids) offset:0 atIndex:0];
        [enc setBuffer:as_buf(sc.topk_weights) offset:0 atIndex:1];
        [enc setBuffer:as_buf(sc.expert_offsets) offset:0 atIndex:2];
        [enc setBuffer:as_buf(sc.sorted_tok_slot) offset:0 atIndex:3];
        [enc setBuffer:as_buf(sc.sorted_weights) offset:0 atIndex:4];
        [enc setBuffer:as_buf(sc.active_gemv_ids) offset:0 atIndex:5];
        [enc setBuffer:as_buf(sc.active_nax_ids) offset:0 atIndex:6];
        [enc setBuffer:as_buf(sc.indirect_args) offset:0 atIndex:7];
        [enc setBytes:&ra length:sizeof(ra) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    // ------------------------------------------------------------------------
    // Wave 3 (CONCURRENT):
    //   - Routed MoE gate_up_silu GEMV (16-lane uint4 NR=2 @ 530 GB/s!)
    //   - Routed MoE gate_up_silu INT8 NAX (if may_use_nax)
    //   - Prefill only: shared_down (already finished in Wave 2 for decode!)
    // ------------------------------------------------------------------------
    [enc setComputePipelineState:as_pso(pso_.moe_gu_gemv)];
    [enc setBuffer:as_buf(x_buf) offset:x_off atIndex:0];
    [enc setBuffer:as_buf(experts_gu.mtl_buffer_raw) offset:experts_gu.data_offset atIndex:1];
    [enc setBuffer:as_buf(experts_gu.mtl_buffer_raw) offset:experts_gu.sb_offset atIndex:2];
    [enc setBuffer:as_buf(sc.expert_offsets) offset:0 atIndex:3];
    [enc setBuffer:as_buf(sc.sorted_tok_slot) offset:0 atIndex:4];
    [enc setBuffer:as_buf(sc.active_gemv_ids) offset:0 atIndex:5];
    [enc setBuffer:as_buf(sc.moe_mid) offset:0 atIndex:6];
    [enc setBytes:&ea length:sizeof(ea) atIndex:7];
    [enc dispatchThreadgroupsWithIndirectBuffer:as_buf(sc.indirect_args)
                           indirectBufferOffset:0
                          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    if (may_use_nax) {
        void* gu_pso = (nax_bm == 64u) ? pso_.moe_gu_nax_bf16_m64
                     : (nax_bm == 32u) ? pso_.moe_gu_nax_bf16_m32
                                       : pso_.moe_gu_nax_bf16_m16;
        [enc setComputePipelineState:as_pso(gu_pso)];
        [enc setBuffer:as_buf(x_buf) offset:x_off atIndex:0];
        [enc setBuffer:as_buf(experts_gu.mtl_buffer_raw) offset:experts_gu.data_offset atIndex:1];
        [enc setBuffer:as_buf(experts_gu.mtl_buffer_raw) offset:experts_gu.sb_offset atIndex:2];
        [enc setBuffer:as_buf(sc.expert_offsets) offset:0 atIndex:3];
        [enc setBuffer:as_buf(sc.sorted_tok_slot) offset:0 atIndex:4];
        [enc setBuffer:as_buf(sc.active_nax_ids) offset:0 atIndex:5];
        [enc setBuffer:as_buf(sc.moe_mid) offset:0 atIndex:6];
        [enc setBytes:&ea length:sizeof(ea) atIndex:7];
        [enc dispatchThreadgroupsWithIndirectBuffer:as_buf(sc.indirect_args)
                               indirectBufferOffset:6u * sizeof(uint32_t)
                              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    if (!decode_fast) {
        encode_affine4_lora_linear(
            mtl_encoder_raw, sc.sh_mid, 0, shared_down, nullptr,
            nullptr, 0, sc.w_bf16, 0, sc.sh_out, 0, nullptr, 0, M, false);
    }

    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    // ------------------------------------------------------------------------
    // Wave 4 (CONCURRENT):
    //   - Routed MoE down GEMV (16-lane uint4 NR=4 @ 530 GB/s, zero K-loop!)
    //   - Routed MoE down INT8 NAX (if may_use_nax)
    // ------------------------------------------------------------------------
    [enc setComputePipelineState:as_pso(pso_.moe_dn_gemv)];
    [enc setBuffer:as_buf(sc.moe_mid) offset:0 atIndex:0];
    [enc setBuffer:as_buf(experts_down.mtl_buffer_raw) offset:experts_down.data_offset atIndex:1];
    [enc setBuffer:as_buf(experts_down.mtl_buffer_raw) offset:experts_down.sb_offset atIndex:2];
    [enc setBuffer:as_buf(sc.expert_offsets) offset:0 atIndex:3];
    [enc setBuffer:as_buf(sc.sorted_tok_slot) offset:0 atIndex:4];
    [enc setBuffer:as_buf(sc.sorted_weights) offset:0 atIndex:5];
    [enc setBuffer:as_buf(sc.active_gemv_ids) offset:0 atIndex:6];
    [enc setBuffer:as_buf(sc.moe_slot_out) offset:0 atIndex:7];
    [enc setBytes:&ea length:sizeof(ea) atIndex:8];
    [enc dispatchThreadgroupsWithIndirectBuffer:as_buf(sc.indirect_args)
                           indirectBufferOffset:3u * sizeof(uint32_t)
                          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    if (may_use_nax) {
        void* dn_pso = (nax_bm == 64u) ? pso_.moe_dn_nax_bf16_m64
                     : (nax_bm == 32u) ? pso_.moe_dn_nax_bf16_m32
                                       : pso_.moe_dn_nax_bf16_m16;
        [enc setComputePipelineState:as_pso(dn_pso)];
        [enc setBuffer:as_buf(sc.moe_mid) offset:0 atIndex:0];
        [enc setBuffer:as_buf(experts_down.mtl_buffer_raw) offset:experts_down.data_offset atIndex:1];
        [enc setBuffer:as_buf(experts_down.mtl_buffer_raw) offset:experts_down.sb_offset atIndex:2];
        [enc setBuffer:as_buf(sc.expert_offsets) offset:0 atIndex:3];
        [enc setBuffer:as_buf(sc.sorted_tok_slot) offset:0 atIndex:4];
        [enc setBuffer:as_buf(sc.sorted_weights) offset:0 atIndex:5];
        [enc setBuffer:as_buf(sc.active_nax_ids) offset:0 atIndex:6];
        [enc setBuffer:as_buf(sc.moe_slot_out) offset:0 atIndex:7];
        [enc setBytes:&ea length:sizeof(ea) atIndex:8];
        [enc dispatchThreadgroupsWithIndirectBuffer:as_buf(sc.indirect_args)
                               indirectBufferOffset:9u * sizeof(uint32_t)
                              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    // ------------------------------------------------------------------------
    // Wave 5: FUSED Gather + AddShared + In-Place ResidualAdd + Next-Layer RMSNorm!
    //         (or standalone Gather + AddShared when next_norm_w == nullptr)
    // ------------------------------------------------------------------------
    if (next_norm_w != nullptr && h_residual_buf != nullptr && next_norm_out_buf != nullptr) {
        BailingGatherNormArgs gna{M, hidden, top_k, rms_eps};
        [enc setComputePipelineState:as_pso(pso_.moe_gather_residual_rmsnorm)];
        [enc setBuffer:as_buf(sc.moe_slot_out) offset:0 atIndex:0];
        [enc setBuffer:as_buf(sc.sh_out) offset:0 atIndex:1];
        [enc setBuffer:as_buf(h_residual_buf) offset:h_residual_off atIndex:2];
        [enc setBuffer:as_buf(next_norm_w->mtl_buffer_raw) offset:next_norm_w->data_offset atIndex:3];
        [enc setBuffer:as_buf(next_norm_out_buf) offset:next_norm_out_off atIndex:4];
        [enc setBytes:&gna length:sizeof(gna) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        BailingGatherArgs ga{M, hidden, top_k, 0u};
        [enc setComputePipelineState:as_pso(pso_.moe_gather_add_shared)];
        [enc setBuffer:as_buf(sc.moe_slot_out) offset:0 atIndex:0];
        [enc setBuffer:as_buf(sc.sh_out) offset:0 atIndex:1];
        [enc setBuffer:as_buf(y_out_buf) offset:y_out_off atIndex:2];
        [enc setBytes:&ga length:sizeof(ga) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(hidden >> 3u, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
}

void BailingKernelDispatcher::encode_argmax_f32(
    void* mtl_encoder_raw,
    void* logits_buf, uint64_t logits_off,
    void* out_ids_buf, uint64_t out_ids_off,
    void* out_vals_buf, uint64_t out_vals_off,
    uint32_t M,
    uint32_t vocab_size
) const {
    if (M == 0u || vocab_size == 0u) return;
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_encoder_raw;
    ArgmaxArgs args{M, vocab_size, (out_vals_buf != nullptr) ? 1u : 0u, 0u};
    [enc setComputePipelineState:as_pso(pso_.argmax_f32)];
    [enc setBuffer:as_buf(logits_buf) offset:logits_off atIndex:0];
    [enc setBuffer:as_buf(out_ids_buf) offset:out_ids_off atIndex:1];
    [enc setBuffer:as_buf(out_vals_buf ? out_vals_buf : out_ids_buf)
            offset:(out_vals_buf ? out_vals_off : 0) atIndex:2];
    [enc setBytes:&args length:sizeof(args) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
}

void BailingKernelDispatcher::encode_lm_head_argmax_m1(
    void* mtl_encoder_raw,
    void* x_buf, uint64_t x_off,
    const LoadedTensor& lm_head_w,
    void* pairs_scratch_buf, uint64_t pairs_scratch_off,
    void* out_ids_buf, uint64_t out_ids_off,
    void* out_vals_buf, uint64_t out_vals_off
) const {
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_encoder_raw;
    const uint32_t N = static_cast<uint32_t>(lm_head_w.entry->shape[0]);
    const uint32_t K = static_cast<uint32_t>(lm_head_w.entry->shape[1]);
    const uint32_t num_pairs = (N + 15u) >> 4u;
    BailingLmHeadArgmaxArgs args{N, K, num_pairs, (out_vals_buf != nullptr) ? 1u : 0u};

    [enc setComputePipelineState:as_pso(pso_.lm_head_argmax_m1)];
    [enc setBuffer:as_buf(x_buf) offset:x_off atIndex:0];
    [enc setBuffer:as_buf(lm_head_w.mtl_buffer_raw) offset:lm_head_w.data_offset atIndex:1];
    [enc setBuffer:as_buf(lm_head_w.mtl_buffer_raw) offset:lm_head_w.sb_offset atIndex:2];
    [enc setBuffer:as_buf(pairs_scratch_buf) offset:pairs_scratch_off atIndex:3];
    [enc setBytes:&args length:sizeof(args) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(num_pairs, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    [enc setComputePipelineState:as_pso(pso_.argmax_reduce_pairs)];
    [enc setBuffer:as_buf(pairs_scratch_buf) offset:pairs_scratch_off atIndex:0];
    [enc setBuffer:as_buf(out_ids_buf) offset:out_ids_off atIndex:1];
    [enc setBuffer:as_buf(out_vals_buf ? out_vals_buf : out_ids_buf)
            offset:(out_vals_buf ? out_vals_off : 0) atIndex:2];
    [enc setBytes:&args length:sizeof(args) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
}

void BailingKernelDispatcher::encode_topk64_softmax_f32(
    void* mtl_encoder_raw,
    void* logits_buf, uint64_t logits_off,
    void* row_inv_temps_buf, uint64_t row_inv_temps_off,
    void* out_ids_buf, uint64_t out_ids_off,
    void* out_vals_buf, uint64_t out_vals_off,
    void* out_counts_buf, uint64_t out_counts_off,
    void* out_exp_sums_buf, uint64_t out_exp_sums_off,
    void* out_argmax_buf, uint64_t out_argmax_off,
    uint32_t M,
    uint32_t vocab_size,
    uint32_t out_stride,
    uint32_t top_k_cap
) const {
    if (M == 0u || vocab_size == 0u) return;
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_encoder_raw;
    struct TopKSoftmaxArgs { uint32_t M, vocab_size, out_stride, top_k_cap; };
    TopKSoftmaxArgs args{M, vocab_size, out_stride, top_k_cap};
    [enc setComputePipelineState:as_pso(pso_.topk64_softmax_f32)];
    [enc setBuffer:as_buf(logits_buf) offset:logits_off atIndex:0];
    [enc setBuffer:as_buf(row_inv_temps_buf) offset:row_inv_temps_off atIndex:1];
    [enc setBuffer:as_buf(out_ids_buf) offset:out_ids_off atIndex:2];
    [enc setBuffer:as_buf(out_vals_buf) offset:out_vals_off atIndex:3];
    [enc setBuffer:as_buf(out_counts_buf) offset:out_counts_off atIndex:4];
    [enc setBuffer:as_buf(out_exp_sums_buf) offset:out_exp_sums_off atIndex:5];
    [enc setBuffer:as_buf(out_argmax_buf) offset:out_argmax_off atIndex:6];
    [enc setBytes:&args length:sizeof(args) atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
}

void BailingKernelDispatcher::encode_lm_head_burst_sample_m1(
    void* mtl_encoder_raw,
    void* x_buf, uint64_t x_off,
    const LoadedTensor& lm_head_w,
    void* logits_buf, uint64_t logits_off,
    void* scratch_buf, uint64_t scratch_off,
    void* tok_ids_buf, uint64_t tok_ids_off,
    void* pos_buf, uint64_t pos_off,
    void* seq_lens_buf, uint64_t seq_lens_off,
    void* burst_out_tokens_buf, uint64_t burst_out_tokens_off,
    void* burst_flags_buf, uint64_t burst_flags_off,
    uint32_t step_idx,
    uint32_t base_pos,
    uint32_t base_seq_len,
    float inv_temp,
    uint32_t top_k,
    float top_p,
    uint64_t rng_seed
) const {
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_encoder_raw;
    const uint32_t N = static_cast<uint32_t>(lm_head_w.entry->shape[0]);
    const uint32_t K = static_cast<uint32_t>(lm_head_w.entry->shape[1]);
    const uint32_t num_pairs = (N + 15u) >> 4u;
    BailingLmHeadArgmaxArgs lm_args{N, K, num_pairs, 0u};
    struct BailingBurstSampleArgsHost {
        uint32_t V, step_idx, base_pos, base_seq_len;
        float inv_temp;
        uint32_t top_k;
        float top_p;
        uint32_t seed_lo, seed_hi, pad0;
    };
    BailingBurstSampleArgsHost bargs{
        N, step_idx, base_pos, base_seq_len,
        inv_temp, top_k, top_p,
        static_cast<uint32_t>(rng_seed & 0xFFFFFFFFull),
        static_cast<uint32_t>(rng_seed >> 32u),
        0u
    };

    if (inv_temp <= 0.0f) {
        [enc setComputePipelineState:as_pso(pso_.lm_head_argmax_m1)];
        [enc setBuffer:as_buf(x_buf) offset:x_off atIndex:0];
        [enc setBuffer:as_buf(lm_head_w.mtl_buffer_raw) offset:lm_head_w.data_offset atIndex:1];
        [enc setBuffer:as_buf(lm_head_w.mtl_buffer_raw) offset:lm_head_w.sb_offset atIndex:2];
        [enc setBuffer:as_buf(scratch_buf) offset:scratch_off atIndex:3];
        [enc setBytes:&lm_args length:sizeof(lm_args) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(num_pairs, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        [enc setComputePipelineState:as_pso(pso_.argmax_burst_reduce)];
        [enc setBuffer:as_buf(scratch_buf) offset:scratch_off atIndex:0];
        [enc setBuffer:as_buf(tok_ids_buf) offset:tok_ids_off atIndex:1];
        [enc setBuffer:as_buf(pos_buf) offset:pos_off atIndex:2];
        [enc setBuffer:as_buf(seq_lens_buf) offset:seq_lens_off atIndex:3];
        [enc setBuffer:as_buf(burst_out_tokens_buf) offset:burst_out_tokens_off atIndex:4];
        [enc setBuffer:as_buf(burst_flags_buf) offset:burst_flags_off atIndex:5];
        [enc setBytes:&bargs length:sizeof(bargs) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
    } else {
        [enc setComputePipelineState:as_pso(pso_.lm_head_f32_tgmax_m1)];
        [enc setBuffer:as_buf(x_buf) offset:x_off atIndex:0];
        [enc setBuffer:as_buf(lm_head_w.mtl_buffer_raw) offset:lm_head_w.data_offset atIndex:1];
        [enc setBuffer:as_buf(lm_head_w.mtl_buffer_raw) offset:lm_head_w.sb_offset atIndex:2];
        [enc setBuffer:as_buf(logits_buf) offset:logits_off atIndex:3];
        [enc setBuffer:as_buf(scratch_buf) offset:scratch_off atIndex:4];
        [enc setBytes:&lm_args length:sizeof(lm_args) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(num_pairs, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        [enc setComputePipelineState:as_pso(pso_.burst_sample_tgmax_f32)];
        [enc setBuffer:as_buf(logits_buf) offset:logits_off atIndex:0];
        [enc setBuffer:as_buf(scratch_buf) offset:scratch_off atIndex:1];
        [enc setBuffer:as_buf(tok_ids_buf) offset:tok_ids_off atIndex:2];
        [enc setBuffer:as_buf(pos_buf) offset:pos_off atIndex:3];
        [enc setBuffer:as_buf(seq_lens_buf) offset:seq_lens_off atIndex:4];
        [enc setBuffer:as_buf(burst_out_tokens_buf) offset:burst_out_tokens_off atIndex:5];
        [enc setBuffer:as_buf(burst_flags_buf) offset:burst_flags_off atIndex:6];
        [enc setBytes:&bargs length:sizeof(bargs) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
    }
}

void BailingKernelDispatcher::encode_burst_sample_f32(
    void* mtl_encoder_raw,
    void* logits_buf, uint64_t logits_off,
    void* tok_ids_buf, uint64_t tok_ids_off,
    void* pos_buf, uint64_t pos_off,
    void* seq_lens_buf, uint64_t seq_lens_off,
    void* burst_out_tokens_buf, uint64_t burst_out_tokens_off,
    void* burst_flags_buf, uint64_t burst_flags_off,
    uint32_t vocab_size,
    uint32_t step_idx,
    uint32_t base_pos,
    uint32_t base_seq_len,
    float inv_temp,
    uint32_t top_k,
    float top_p,
    uint64_t rng_seed
) const {
    if (vocab_size == 0u) return;
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_encoder_raw;
    struct BailingBurstSampleArgsHost {
        uint32_t V, step_idx, base_pos, base_seq_len;
        float inv_temp;
        uint32_t top_k;
        float top_p;
        uint32_t seed_lo, seed_hi, pad0;
    };
    BailingBurstSampleArgsHost bargs{
        vocab_size, step_idx, base_pos, base_seq_len,
        inv_temp, top_k, top_p,
        static_cast<uint32_t>(rng_seed & 0xFFFFFFFFull),
        static_cast<uint32_t>(rng_seed >> 32u),
        0u
    };
    [enc setComputePipelineState:as_pso(pso_.burst_sample_f32)];
    [enc setBuffer:as_buf(logits_buf) offset:logits_off atIndex:0];
    [enc setBuffer:as_buf(tok_ids_buf) offset:tok_ids_off atIndex:1];
    [enc setBuffer:as_buf(pos_buf) offset:pos_off atIndex:2];
    [enc setBuffer:as_buf(seq_lens_buf) offset:seq_lens_off atIndex:3];
    [enc setBuffer:as_buf(burst_out_tokens_buf) offset:burst_out_tokens_off atIndex:4];
    [enc setBuffer:as_buf(burst_flags_buf) offset:burst_flags_off atIndex:5];
    [enc setBytes:&bargs length:sizeof(bargs) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
}

void BailingKernelDispatcher::encode_advance_greedy_step(
    void* mtl_encoder_raw,
    void* argmax_id_buf, uint64_t argmax_id_off,
    void* tok_ids_buf, uint64_t tok_ids_off,
    void* pos_buf, uint64_t pos_off,
    void* seqlen_buf, uint64_t seqlen_off,
    void* out_tokens_buf, uint64_t out_tokens_off,
    uint32_t step_idx
) const {
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_encoder_raw;
    BailingGreedyAdvanceArgs args{step_idx, 0u, 0u, 0u};
    [enc setComputePipelineState:as_pso(pso_.advance_greedy_step)];
    [enc setBuffer:as_buf(argmax_id_buf) offset:argmax_id_off atIndex:0];
    [enc setBuffer:as_buf(tok_ids_buf) offset:tok_ids_off atIndex:1];
    [enc setBuffer:as_buf(pos_buf) offset:pos_off atIndex:2];
    [enc setBuffer:as_buf(seqlen_buf) offset:seqlen_off atIndex:3];
    [enc setBuffer:as_buf(out_tokens_buf) offset:out_tokens_off atIndex:4];
    [enc setBytes:&args length:sizeof(args) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
}

} // namespace hm
