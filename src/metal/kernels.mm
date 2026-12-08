#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "hm/kernels.hpp"

#include <algorithm>
#include <stdexcept>

namespace hm {
namespace {

struct DenseArgs { uint32_t M, N, K, out_is_f32; };
struct DenseStridedArgs { uint32_t M, N, K, out_is_f32, out_stride, col_offset, max_src_rows, _pad; };
struct DenseProgLiteArgs { uint32_t M, N, K, out_is_f32, y_stride; float s_mult, b_shift; uint32_t col_offset; };
struct ProgLiteDequantArgs { uint32_t num_groups; float s_mult, b_shift; };
struct MoeRouterArgs { uint32_t M, hidden, num_experts, has_shared_gate; };
struct MoeSortArgs { uint32_t M, num_experts, top_k, nax_thresh, hidden, inter, nax_bm, _p1; };
struct MoeExpertArgs { uint32_t hidden, inter, num_experts, nax_thresh; };
struct Rht64Args { uint32_t num_rows, K, seed, _pad; };
struct MoeGatherArgs { uint32_t M, hidden, top_k, add_shared; };
struct RmsNormArgs { uint32_t M, total_dim, group_size; float eps; uint32_t add_one; };
struct Bf16GemmArgs { uint32_t M, N, K, out_is_f32; };
struct HcArgs { uint32_t M, hidden, hc_count, hc_lowrank; };
struct HcDownInjectArgs { uint32_t M, N, K, hc_count, hc_lowrank, has_inject, _p0, _p1; };
struct HcUpMixArgs { uint32_t M, hidden, K, hc_count; };
struct QuantBf16Args { uint32_t N, K, _p0, _p1; };
struct HcInjectRmsNormArgs { uint32_t M, hidden, hc_count; float eps; };
struct GdnConvArgs { uint32_t M, conv_dim, src_stride, kernel_sz; };
struct GdnStepArgs { uint32_t M, num_k_heads, num_v_heads, head_dim, conv_dim, ab_stride; float eps; uint32_t _pad; };
struct GdnNormGateArgs { uint32_t M, num_v_heads, head_dim, z_stride, z_offset; float eps; uint32_t use_silu, _pad; };

static_assert(sizeof(DenseArgs) == 16);
static_assert(sizeof(DenseStridedArgs) == 32);
static_assert(sizeof(DenseProgLiteArgs) == 32);
static_assert(sizeof(ProgLiteDequantArgs) == 12);
static_assert(sizeof(MoeSortArgs) == 32);
static_assert(sizeof(HcDownInjectArgs) == 32);
static_assert(sizeof(HcUpMixArgs) == 16);
static_assert(sizeof(QuantBf16Args) == 16);
static_assert(sizeof(HcInjectRmsNormArgs) == 16);

inline id<MTLComputePipelineState> as_pso(void* raw) noexcept {
    return (__bridge id<MTLComputePipelineState>)raw;
}

} // namespace

KernelDispatcher::KernelDispatcher(const MetalContext& ctx) : ctx_(ctx) {
    pso_.affine8_gemv_m1            = ctx_.mtl_pipeline_raw("hm_affine8_gemv_m1");
    pso_.affine8_gemv_m4            = ctx_.mtl_pipeline_raw("hm_affine8_gemv_m4");
    pso_.affine8_gemv_m8            = ctx_.mtl_pipeline_raw("hm_affine8_gemv_m8");
    pso_.affine8_nax_bf16_m16       = ctx_.mtl_pipeline_raw("hm_affine8_nax_bf16_m16");
    pso_.affine8_nax_i8_m64         = ctx_.mtl_pipeline_raw("hm_affine8_nax_i8_m64");
    pso_.quantize_rows_sym_i8       = ctx_.mtl_pipeline_raw("hm_quantize_rows_sym_i8");
    pso_.dequant_affine8_to_row_i8  = ctx_.mtl_pipeline_raw("hm_dequant_affine8_to_row_i8");
    pso_.nax_i8_dynamic             = ctx_.mtl_pipeline_raw("hm_nax_i8_dynamic");
    pso_.dequant_affine8_g64_fast   = ctx_.mtl_pipeline_raw("hm_dequant_affine8_g64_fast");
    pso_.nax_bf16_dynamic           = ctx_.mtl_pipeline_raw("hm_nax_bf16_dynamic");
    pso_.quantize_act_i8_g64        = ctx_.mtl_pipeline_raw("hm_quantize_act_i8_g64");
    pso_.requant_affine8_to_affine4_g64 = ctx_.mtl_pipeline_raw("hm_requant_affine8_to_affine4_g64");
    pso_.requant_affine8_to_affine4_g64_indexed = ctx_.mtl_pipeline_raw("hm_requant_affine8_to_affine4_g64_indexed");
    pso_.affine4_gemv_m1            = ctx_.mtl_pipeline_raw("hm_affine4_gemv_m1");
    pso_.affine4_gemv_m4            = ctx_.mtl_pipeline_raw("hm_affine4_gemv_m4");
    pso_.affine4_gemv_m8            = ctx_.mtl_pipeline_raw("hm_affine4_gemv_m8");
    pso_.affine8_indexed_gemv_f32   = ctx_.mtl_pipeline_raw("hm_affine8_indexed_gemv_f32");

    // HMQ v2 Progressive Dense PSOs (Full W_base+W_delta & Lite W_base-only)
    pso_.dequant_affine8_prog_g64_fast              = ctx_.mtl_pipeline_raw("hm_dequant_affine8_prog_g64_fast");
    pso_.dequant_affine4_prog_g64_fast              = ctx_.mtl_pipeline_raw("hm_dequant_affine4_prog_g64_fast");
    pso_.affine8_prog_gemv_m1                       = ctx_.mtl_pipeline_raw("hm_affine8_prog_gemv_m1");
    pso_.affine8_prog_gemv_m4                       = ctx_.mtl_pipeline_raw("hm_affine8_prog_gemv_m4");
    pso_.affine8_prog_gemv_m8                       = ctx_.mtl_pipeline_raw("hm_affine8_prog_gemv_m8");
    pso_.affine8_prog_nax_bf16_m16                  = ctx_.mtl_pipeline_raw("hm_affine8_prog_nax_bf16_m16");
    pso_.affine8_prog_nax_i8_m64                    = ctx_.mtl_pipeline_raw("hm_affine8_prog_nax_i8_m64");
    pso_.affine8_prog_indexed_gemv_f32              = ctx_.mtl_pipeline_raw("hm_affine8_prog_indexed_gemv_f32");
    pso_.requant_affine8_prog_to_affine4_g64_indexed = ctx_.mtl_pipeline_raw("hm_requant_affine8_prog_to_affine4_g64_indexed");
    pso_.affine4_prog_gemv_m1                       = ctx_.mtl_pipeline_raw("hm_affine4_prog_gemv_m1");
    pso_.affine4_prog_gemv_m4                       = ctx_.mtl_pipeline_raw("hm_affine4_prog_gemv_m4");
    pso_.affine4_prog_gemv_m8                       = ctx_.mtl_pipeline_raw("hm_affine4_prog_gemv_m8");
    pso_.affine4_prog_indexed_gemv_f32              = ctx_.mtl_pipeline_raw("hm_affine4_prog_indexed_gemv_f32");

    pso_.moe_router_logits          = ctx_.mtl_pipeline_raw("hm_moe_router_logits");
    pso_.moe_topk8_dedup_sort       = ctx_.mtl_pipeline_raw("hm_moe_topk8_dedup_sort");
    pso_.moe_topk_softmax_parallel  = ctx_.mtl_pipeline_raw("hm_moe_topk_softmax_parallel");
    pso_.moe_dedup_scatter_from_topk = ctx_.mtl_pipeline_raw("hm_moe_dedup_scatter_from_topk");
    pso_.moe_gu_a6_gemv             = ctx_.mtl_pipeline_raw("hm_moe_gate_up_silu_affine6_gemv");
    pso_.moe_gu_a8_gemv             = ctx_.mtl_pipeline_raw("hm_moe_gate_up_silu_affine8_gemv");
    pso_.moe_gu_a6_nax_preq         = ctx_.mtl_pipeline_raw("hm_moe_gate_up_silu_affine6_nax_i8_preq");
    pso_.moe_gu_a8_nax_preq         = ctx_.mtl_pipeline_raw("hm_moe_gate_up_silu_affine8_nax_i8_preq");
    pso_.moe_gu_a6_nax_preq_m16     = ctx_.mtl_pipeline_raw("hm_moe_gate_up_silu_affine6_nax_i8_preq_m16");
    pso_.moe_gu_a8_nax_preq_m16     = ctx_.mtl_pipeline_raw("hm_moe_gate_up_silu_affine8_nax_i8_preq_m16");
    pso_.moe_dn_a6_gemv             = ctx_.mtl_pipeline_raw("hm_moe_down_affine6_gemv");
    pso_.moe_dn_a8_gemv             = ctx_.mtl_pipeline_raw("hm_moe_down_affine8_gemv");
    pso_.moe_dn_a6_nax              = ctx_.mtl_pipeline_raw("hm_moe_down_affine6_nax_i8");
    pso_.moe_dn_a8_nax              = ctx_.mtl_pipeline_raw("hm_moe_down_affine8_nax_i8");
    pso_.moe_dn_a6_nax_m16          = ctx_.mtl_pipeline_raw("hm_moe_down_affine6_nax_i8_m16");
    pso_.moe_dn_a8_nax_m16          = ctx_.mtl_pipeline_raw("hm_moe_down_affine8_nax_i8_m16");
    // HMQ v2 Progressive MoE PSOs (Full 6b prog + Lite 4b base-only)
    pso_.moe_gu_a6_prog_gemv        = ctx_.mtl_pipeline_raw("hm_moe_gate_up_silu_affine6_prog_gemv");
    pso_.moe_gu_a6_prog_nax_preq    = ctx_.mtl_pipeline_raw("hm_moe_gate_up_silu_affine6_prog_nax_i8_preq");
    pso_.moe_gu_a6_prog_nax_preq_m16 = ctx_.mtl_pipeline_raw("hm_moe_gate_up_silu_affine6_prog_nax_i8_preq_m16");
    pso_.moe_dn_a6_prog_gemv        = ctx_.mtl_pipeline_raw("hm_moe_down_affine6_prog_gemv");
    pso_.moe_dn_a6_prog_nax         = ctx_.mtl_pipeline_raw("hm_moe_down_affine6_prog_nax_i8");
    pso_.moe_dn_a6_prog_nax_m16     = ctx_.mtl_pipeline_raw("hm_moe_down_affine6_prog_nax_i8_m16");
    pso_.moe_gu_a4_prog_gemv        = ctx_.mtl_pipeline_raw("hm_moe_gate_up_silu_affine4_prog_gemv");
    pso_.moe_gu_a4_prog_nax_preq    = ctx_.mtl_pipeline_raw("hm_moe_gate_up_silu_affine4_prog_nax_i8_preq");
    pso_.moe_gu_a4_prog_nax_preq_m16 = ctx_.mtl_pipeline_raw("hm_moe_gate_up_silu_affine4_prog_nax_i8_preq_m16");
    pso_.moe_dn_a4_prog_gemv        = ctx_.mtl_pipeline_raw("hm_moe_down_affine4_prog_gemv");
    pso_.moe_dn_a4_prog_nax         = ctx_.mtl_pipeline_raw("hm_moe_down_affine4_prog_nax_i8");
    pso_.moe_dn_a4_prog_nax_m16     = ctx_.mtl_pipeline_raw("hm_moe_down_affine4_prog_nax_i8_m16");
    // Low-RAM 1D RHT-64 + 3-bit / 2-bit Lloyd-Max MoE PSOs
    pso_.rht64_bf16                 = ctx_.mtl_pipeline_raw("hm_rht64_bf16");
    pso_.moe_gu_lm3_gemv            = ctx_.mtl_pipeline_raw("hm_moe_gate_up_silu_lm3_gemv");
    pso_.moe_gu_lm3_nax_preq        = ctx_.mtl_pipeline_raw("hm_moe_gate_up_silu_lm3_nax_i8_preq");
    pso_.moe_gu_lm3_nax_preq_m16    = ctx_.mtl_pipeline_raw("hm_moe_gate_up_silu_lm3_nax_i8_preq_m16");
    pso_.moe_gu_lm2_gemv            = ctx_.mtl_pipeline_raw("hm_moe_gate_up_silu_lm2_gemv");
    pso_.moe_gu_lm2_nax_preq        = ctx_.mtl_pipeline_raw("hm_moe_gate_up_silu_lm2_nax_i8_preq");
    pso_.moe_gu_lm2_nax_preq_m16    = ctx_.mtl_pipeline_raw("hm_moe_gate_up_silu_lm2_nax_i8_preq_m16");
    pso_.moe_dn_lm3_gemv            = ctx_.mtl_pipeline_raw("hm_moe_down_lm3_gemv");
    pso_.moe_dn_lm3_nax             = ctx_.mtl_pipeline_raw("hm_moe_down_lm3_nax_i8");
    pso_.moe_dn_lm3_nax_m16         = ctx_.mtl_pipeline_raw("hm_moe_down_lm3_nax_i8_m16");
    pso_.moe_dn_lm2_gemv            = ctx_.mtl_pipeline_raw("hm_moe_down_lm2_gemv");
    pso_.moe_dn_lm2_nax             = ctx_.mtl_pipeline_raw("hm_moe_down_lm2_nax_i8");
    pso_.moe_dn_lm2_nax_m16         = ctx_.mtl_pipeline_raw("hm_moe_down_lm2_nax_i8_m16");
    pso_.moe_gather_add_shared      = ctx_.mtl_pipeline_raw("hm_moe_gather_add_shared");

    pso_.bf16_gemv_m1               = ctx_.mtl_pipeline_raw("hm_bf16_gemv_m1");
    pso_.bf16_gemv_m4               = ctx_.mtl_pipeline_raw("hm_bf16_gemv_m4");
    pso_.bf16_nax_m16               = ctx_.mtl_pipeline_raw("hm_bf16_nax_m16");
    pso_.bf16_nax_m64               = ctx_.mtl_pipeline_raw("hm_bf16_nax_m64");
    pso_.rmsnorm_bf16               = ctx_.mtl_pipeline_raw("hm_rmsnorm_bf16");
    pso_.hc_post_down_inject        = ctx_.mtl_pipeline_raw("hm_hc_post_down_inject");
    pso_.hc_mix_streams             = ctx_.mtl_pipeline_raw("hm_hc_mix_streams");
    pso_.hc_inject_residual         = ctx_.mtl_pipeline_raw("hm_hc_inject_residual");
    pso_.hc_down_inject_fused_m1    = ctx_.mtl_pipeline_raw("hm_hc_down_inject_fused_m1");
    pso_.hc_down_inject_fused_m4    = ctx_.mtl_pipeline_raw("hm_hc_down_inject_fused_m4");
    pso_.hc_down_inject_fused_m8    = ctx_.mtl_pipeline_raw("hm_hc_down_inject_fused_m8");
    pso_.hc_down_inject_fused_nax_m16 = ctx_.mtl_pipeline_raw("hm_hc_down_inject_fused_nax_m16");
    pso_.hc_down_inject_fused_nax_m64 = ctx_.mtl_pipeline_raw("hm_hc_down_inject_fused_nax_m64");
    pso_.hc_up_mix_fused_m1         = ctx_.mtl_pipeline_raw("hm_hc_up_mix_fused_m1");
    pso_.hc_up_mix_fused_m4         = ctx_.mtl_pipeline_raw("hm_hc_up_mix_fused_m4");
    pso_.hc_up_mix_fused_m8         = ctx_.mtl_pipeline_raw("hm_hc_up_mix_fused_m8");
    pso_.hc_up_mix_fused_nax_m16    = ctx_.mtl_pipeline_raw("hm_hc_up_mix_fused_nax_m16");
    pso_.hc_up_mix_fused_nax_m64    = ctx_.mtl_pipeline_raw("hm_hc_up_mix_fused_nax_m64");
    pso_.quantize_bf16_to_affine8_g64 = ctx_.mtl_pipeline_raw("hm_quantize_bf16_to_affine8_g64");
    pso_.hc_down_inject_a8_fused_m1 = ctx_.mtl_pipeline_raw("hm_hc_down_inject_a8_fused_m1");
    pso_.hc_down_inject_a8_fused_m4 = ctx_.mtl_pipeline_raw("hm_hc_down_inject_a8_fused_m4");
    pso_.hc_down_inject_a8_fused_m8 = ctx_.mtl_pipeline_raw("hm_hc_down_inject_a8_fused_m8");
    pso_.hc_up_mix_a8_fused_m1      = ctx_.mtl_pipeline_raw("hm_hc_up_mix_a8_fused_m1");
    pso_.hc_up_mix_a8_fused_m4      = ctx_.mtl_pipeline_raw("hm_hc_up_mix_a8_fused_m4");
    pso_.hc_up_mix_a8_fused_m8      = ctx_.mtl_pipeline_raw("hm_hc_up_mix_a8_fused_m8");
    pso_.hc_inject_and_rmsnorm_bf16 = ctx_.mtl_pipeline_raw("hm_hc_inject_and_rmsnorm_bf16");
    pso_.swiglu_split_bf16          = ctx_.mtl_pipeline_raw("hm_swiglu_split_bf16");
    pso_.gdn_conv1d_silu            = ctx_.mtl_pipeline_raw("hm_gdn_conv1d_silu");
    pso_.gdn_delta_recurrent        = ctx_.mtl_pipeline_raw("hm_gdn_delta_recurrent");
    pso_.gdn_delta_wy_prefill       = ctx_.mtl_pipeline_raw("hm_gdn_delta_wy_prefill");
    pso_.gdn_rmsnorm_gated          = ctx_.mtl_pipeline_raw("hm_gdn_rmsnorm_gated");
}

void KernelDispatcher::encode_affine8_linear(
    void* mtl_encoder_raw,
    void* x_buf, uint64_t x_off,
    const LoadedTensor& weight,
    void* y_bf16_buf, uint64_t y_bf16_off,
    void* y_f32_buf, uint64_t y_f32_off,
    uint32_t M,
    bool out_is_f32,
    const PrefillScratchBuffers* scratch,
    bool fast_i8_prefill,
    ModelProfile profile
) const {
    if (M == 0u) return;
    const bool is_prog = (weight.entry->dtype == DType::AFFINE8_PROG_G64);
    if ((!is_prog && weight.entry->dtype != DType::AFFINE8_G64) || weight.entry->shape.size() != 2) {
        throw std::runtime_error("encode_affine8_linear requires 2D AFFINE8_G64/AFFINE8_PROG_G64 tensor: " + weight.entry->name);
    }
    const uint32_t N = static_cast<uint32_t>(weight.entry->shape[0]);
    const uint32_t K = static_cast<uint32_t>(weight.entry->shape[1]);

    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_encoder_raw;
    id<MTLBuffer> bX = (__bridge id<MTLBuffer>)x_buf;
    id<MTLBuffer> bW = (__bridge id<MTLBuffer>)weight.mtl_buffer_raw;
    id<MTLBuffer> bYbf = (__bridge id<MTLBuffer>)(y_bf16_buf ? y_bf16_buf : y_f32_buf);
    id<MTLBuffer> bYf = (__bridge id<MTLBuffer>)(y_f32_buf ? y_f32_buf : y_bf16_buf);
    const uint64_t yb_off = y_bf16_buf ? y_bf16_off : 0;
    const uint64_t yf_off = y_f32_buf ? y_f32_off : 0;
    DenseArgs args{M, N, K, out_is_f32 ? 1u : 0u};

    if (is_prog) {
        if (profile == ModelProfile::Lite) {
            // HMQ v2 Lite: read ONLY W_base (4-bit MSB) + W_sb (ZERO W_delta reads! 2x less weight bandwidth!)
            if (M <= 8u) {
                void* p = (M == 1u) ? pso_.affine4_prog_gemv_m1
                        : (M <= 4u) ? pso_.affine4_prog_gemv_m4
                                    : pso_.affine4_prog_gemv_m8;
                DenseProgLiteArgs la{M, N, K, out_is_f32 ? 1u : 0u, 0u, 16.0f, 7.5f, 0u};
                [enc setComputePipelineState:as_pso(p)];
                [enc setBuffer:bX offset:x_off atIndex:0];
                [enc setBuffer:bW offset:weight.data_offset atIndex:1];
                [enc setBuffer:bW offset:weight.sb_offset atIndex:2];
                [enc setBuffer:bYbf offset:yb_off atIndex:3];
                [enc setBuffer:bYf offset:yf_off atIndex:4];
                [enc setBytes:&la length:sizeof(la) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((N + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                return;
            }
            if (!scratch || M < 32u) {
                [enc setComputePipelineState:as_pso(pso_.affine4_prog_gemv_m8)];
                [enc setBuffer:bW offset:weight.data_offset atIndex:1];
                [enc setBuffer:bW offset:weight.sb_offset atIndex:2];
                for (uint32_t m0 = 0u; m0 < M; m0 += 8u) {
                    const uint32_t mc = std::min<uint32_t>(8u, M - m0);
                    DenseProgLiteArgs la{mc, N, K, out_is_f32 ? 1u : 0u, 0u, 16.0f, 7.5f, 0u};
                    const uint64_t sx_off = x_off + uint64_t(m0) * uint64_t(K) * 2ull;
                    const uint64_t syb_off = y_bf16_buf ? (yb_off + uint64_t(m0) * uint64_t(N) * 2ull) : 0ull;
                    const uint64_t syf_off = y_f32_buf ? (yf_off + uint64_t(m0) * uint64_t(N) * 4ull) : 0ull;
                    [enc setBuffer:bX offset:sx_off atIndex:0];
                    [enc setBuffer:bYbf offset:syb_off atIndex:3];
                    [enc setBuffer:bYf offset:syf_off atIndex:4];
                    [enc setBytes:&la length:sizeof(la) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake((N + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
                return;
            }
            // M >= 32 Lite prefill: 4-bit base-only dequant -> BF16 -> NAX (~2x less weight traffic!)
            id<MTLBuffer> bWbf = (__bridge id<MTLBuffer>)scratch->w_bf16;
            const uint32_t ng = N * (K / 64u);
            const NSUInteger deq_threads = ((static_cast<NSUInteger>(ng) * 4u + 255u) / 256u) * 256u;
            ProgLiteDequantArgs da{ng, 16.0f, 7.5f};
            [enc setComputePipelineState:as_pso(pso_.dequant_affine4_prog_g64_fast)];
            [enc setBuffer:bW offset:weight.data_offset atIndex:0];
            [enc setBuffer:bW offset:weight.sb_offset atIndex:1];
            [enc setBuffer:bWbf offset:0 atIndex:2];
            [enc setBytes:&da length:sizeof(da) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(deq_threads, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [enc setComputePipelineState:as_pso(pso_.nax_bf16_dynamic)];
            [enc setBuffer:bX offset:x_off atIndex:0];
            [enc setBuffer:bWbf offset:0 atIndex:1];
            [enc setBuffer:bYbf offset:yb_off atIndex:2];
            [enc setBuffer:bYf offset:yf_off atIndex:3];
            [enc setBytes:&args length:sizeof(args) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (M + 63u) / 64u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }

        // HMQ v2 Full: 0-ULP bit-exact W_base + W_delta + W_sb
        id<MTLBuffer> bWd = (__bridge id<MTLBuffer>)weight.delta_mtl_buffer_raw;
        if (!bWd) {
            throw std::runtime_error("encode_affine8_linear missing W_delta buffer for progressive tensor: " + weight.entry->name);
        }
        if (M <= 8u) {
            void* p = (M == 1u) ? pso_.affine8_prog_gemv_m1
                    : (M <= 4u) ? pso_.affine8_prog_gemv_m4
                                : pso_.affine8_prog_gemv_m8;
            [enc setComputePipelineState:as_pso(p)];
            [enc setBuffer:bX offset:x_off atIndex:0];
            [enc setBuffer:bW offset:weight.data_offset atIndex:1];
            [enc setBuffer:bWd offset:weight.delta_offset atIndex:2];
            [enc setBuffer:bW offset:weight.sb_offset atIndex:3];
            [enc setBuffer:bYbf offset:yb_off atIndex:4];
            [enc setBuffer:bYf offset:yf_off atIndex:5];
            [enc setBytes:&args length:sizeof(args) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((N + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }
        if (scratch && M <= 31u && !fast_i8_prefill && (K % 64u) == 0u) {
            [enc setComputePipelineState:as_pso(pso_.affine8_prog_nax_bf16_m16)];
            [enc setBuffer:bX offset:x_off atIndex:0];
            [enc setBuffer:bW offset:weight.data_offset atIndex:1];
            [enc setBuffer:bWd offset:weight.delta_offset atIndex:2];
            [enc setBuffer:bW offset:weight.sb_offset atIndex:3];
            [enc setBuffer:bYbf offset:yb_off atIndex:4];
            [enc setBuffer:bYf offset:yf_off atIndex:5];
            [enc setBytes:&args length:sizeof(args) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (M + 15u) / 16u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }
        if (!scratch || M < 32u) {
            [enc setComputePipelineState:as_pso(pso_.affine8_prog_gemv_m8)];
            [enc setBuffer:bW offset:weight.data_offset atIndex:1];
            [enc setBuffer:bWd offset:weight.delta_offset atIndex:2];
            [enc setBuffer:bW offset:weight.sb_offset atIndex:3];
            for (uint32_t m0 = 0u; m0 < M; m0 += 8u) {
                const uint32_t mc = std::min<uint32_t>(8u, M - m0);
                DenseArgs sargs{mc, N, K, out_is_f32 ? 1u : 0u};
                const uint64_t sx_off = x_off + uint64_t(m0) * uint64_t(K) * 2ull;
                const uint64_t syb_off = y_bf16_buf ? (yb_off + uint64_t(m0) * uint64_t(N) * 2ull) : 0ull;
                const uint64_t syf_off = y_f32_buf ? (yf_off + uint64_t(m0) * uint64_t(N) * 4ull) : 0ull;
                [enc setBuffer:bX offset:sx_off atIndex:0];
                [enc setBuffer:bYbf offset:syb_off atIndex:4];
                [enc setBuffer:bYf offset:syf_off atIndex:5];
                [enc setBytes:&sargs length:sizeof(sargs) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake((N + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            return;
        }
        if (fast_i8_prefill && scratch->x_i8 && scratch->s_a && scratch->sum_a && (K % 64u) == 0u) {
            id<MTLBuffer> bXi8 = (__bridge id<MTLBuffer>)scratch->x_i8;
            id<MTLBuffer> bSa = (__bridge id<MTLBuffer>)scratch->s_a;
            id<MTLBuffer> bSumA = (__bridge id<MTLBuffer>)scratch->sum_a;
            DenseArgs qargs{M, 0u, K, 0u};

            [enc setComputePipelineState:as_pso(pso_.quantize_act_i8_g64)];
            [enc setBuffer:bX offset:x_off atIndex:0];
            [enc setBuffer:bXi8 offset:0 atIndex:1];
            [enc setBuffer:bSa offset:0 atIndex:2];
            [enc setBuffer:bSumA offset:0 atIndex:3];
            [enc setBytes:&qargs length:sizeof(qargs) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(K >> 6u, M, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            [enc setComputePipelineState:as_pso(pso_.affine8_prog_nax_i8_m64)];
            [enc setBuffer:bXi8 offset:0 atIndex:0];
            [enc setBuffer:bSa offset:0 atIndex:1];
            [enc setBuffer:bSumA offset:0 atIndex:2];
            [enc setBuffer:bW offset:weight.data_offset atIndex:3];
            [enc setBuffer:bWd offset:weight.delta_offset atIndex:4];
            [enc setBuffer:bW offset:weight.sb_offset atIndex:5];
            [enc setBuffer:bYbf offset:yb_off atIndex:6];
            [enc setBuffer:bYf offset:yf_off atIndex:7];
            [enc setBytes:&args length:sizeof(args) atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (M + 63u) / 64u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }
        id<MTLBuffer> bWbf = (__bridge id<MTLBuffer>)scratch->w_bf16;
        const uint32_t ng = N * (K / 64u);
        const NSUInteger deq_threads = ((static_cast<NSUInteger>(ng) * 4u + 255u) / 256u) * 256u;
        [enc setComputePipelineState:as_pso(pso_.dequant_affine8_prog_g64_fast)];
        [enc setBuffer:bW offset:weight.data_offset atIndex:0];
        [enc setBuffer:bWd offset:weight.delta_offset atIndex:1];
        [enc setBuffer:bW offset:weight.sb_offset atIndex:2];
        [enc setBuffer:bWbf offset:0 atIndex:3];
        [enc setBytes:&ng length:sizeof(ng) atIndex:4];
        [enc dispatchThreads:MTLSizeMake(deq_threads, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [enc setComputePipelineState:as_pso(pso_.nax_bf16_dynamic)];
        [enc setBuffer:bX offset:x_off atIndex:0];
        [enc setBuffer:bWbf offset:0 atIndex:1];
        [enc setBuffer:bYbf offset:yb_off atIndex:2];
        [enc setBuffer:bYf offset:yf_off atIndex:3];
        [enc setBytes:&args length:sizeof(args) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (M + 63u) / 64u, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }

    if (M <= 8u) {
        void* p = (M == 1u) ? pso_.affine8_gemv_m1
                : (M <= 4u) ? pso_.affine8_gemv_m4
                            : pso_.affine8_gemv_m8;
        const uint32_t tg_x = (N + 7u) / 8u;
        [enc setComputePipelineState:as_pso(p)];
        [enc setBuffer:bX offset:x_off atIndex:0];
        [enc setBuffer:bW offset:weight.data_offset atIndex:1];
        [enc setBuffer:bW offset:weight.sb_offset atIndex:2];
        [enc setBuffer:bYbf offset:yb_off atIndex:3];
        [enc setBuffer:bYf offset:yf_off atIndex:4];
        [enc setBytes:&args length:sizeof(args) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(tg_x, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }

    if (scratch && M <= 31u && !fast_i8_prefill && (K % 64u) == 0u) {
        // Zero-scratch lossless BF16 x uint8 NAX (BM=16, BN=64, BK=64) for mid-batch M=9..31
        [enc setComputePipelineState:as_pso(pso_.affine8_nax_bf16_m16)];
        [enc setBuffer:bX offset:x_off atIndex:0];
        [enc setBuffer:bW offset:weight.data_offset atIndex:1];
        [enc setBuffer:bW offset:weight.sb_offset atIndex:2];
        [enc setBuffer:bYbf offset:yb_off atIndex:3];
        [enc setBuffer:bYf offset:yf_off atIndex:4];
        [enc setBytes:&args length:sizeof(args) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (M + 15u) / 16u, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }

    if (!scratch || M < 32u) {
        // Large-N matrix without dequant scratch (e.g. lm_head [248320, 2048] at M > 31),
        // or M in [9, 31] fallback when fast_i8_prefill is enabled or K % 64 != 0.
        [enc setComputePipelineState:as_pso(pso_.affine8_gemv_m8)];
        [enc setBuffer:bW offset:weight.data_offset atIndex:1];
        [enc setBuffer:bW offset:weight.sb_offset atIndex:2];
        for (uint32_t m0 = 0u; m0 < M; m0 += 8u) {
            const uint32_t mc = std::min<uint32_t>(8u, M - m0);
            DenseArgs sargs{mc, N, K, out_is_f32 ? 1u : 0u};
            const uint64_t sx_off = x_off + uint64_t(m0) * uint64_t(K) * 2ull;
            const uint64_t syb_off = y_bf16_buf ? (yb_off + uint64_t(m0) * uint64_t(N) * 2ull) : 0ull;
            const uint64_t syf_off = y_f32_buf ? (yf_off + uint64_t(m0) * uint64_t(N) * 4ull) : 0ull;
            [enc setBuffer:bX offset:sx_off atIndex:0];
            [enc setBuffer:bYbf offset:syb_off atIndex:3];
            [enc setBuffer:bYf offset:syf_off atIndex:4];
            [enc setBytes:&sargs length:sizeof(sargs) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((N + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        return;
    }

    if (fast_i8_prefill && scratch->x_i8 && scratch->s_a) {
        if (scratch->sum_a != nullptr && (K % 64u) == 0u) {
            // Lossless per-group-64 INT8 NAX (BM=64, BN=64, BK=64) directly reading AFFINE8_G64 weights
            id<MTLBuffer> bXi8 = (__bridge id<MTLBuffer>)scratch->x_i8;
            id<MTLBuffer> bSa = (__bridge id<MTLBuffer>)scratch->s_a;
            id<MTLBuffer> bSumA = (__bridge id<MTLBuffer>)scratch->sum_a;
            DenseArgs qargs{M, 0u, K, 0u};

            [enc setComputePipelineState:as_pso(pso_.quantize_act_i8_g64)];
            [enc setBuffer:bX offset:x_off atIndex:0];
            [enc setBuffer:bXi8 offset:0 atIndex:1];
            [enc setBuffer:bSa offset:0 atIndex:2];
            [enc setBuffer:bSumA offset:0 atIndex:3];
            [enc setBytes:&qargs length:sizeof(qargs) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(K >> 6u, M, 1)
                threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            [enc setComputePipelineState:as_pso(pso_.affine8_nax_i8_m64)];
            [enc setBuffer:bXi8 offset:0 atIndex:0];
            [enc setBuffer:bSa offset:0 atIndex:1];
            [enc setBuffer:bSumA offset:0 atIndex:2];
            [enc setBuffer:bW offset:weight.data_offset atIndex:3];
            [enc setBuffer:bW offset:weight.sb_offset atIndex:4];
            [enc setBuffer:bYbf offset:yb_off atIndex:5];
            [enc setBuffer:bYf offset:yf_off atIndex:6];
            [enc setBytes:&args length:sizeof(args) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (M + 63u) / 64u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }
        if (scratch->w_i8 && scratch->s_w) {
            id<MTLBuffer> bXi8 = (__bridge id<MTLBuffer>)scratch->x_i8;
            id<MTLBuffer> bWi8 = (__bridge id<MTLBuffer>)scratch->w_i8;
            id<MTLBuffer> bSa = (__bridge id<MTLBuffer>)scratch->s_a;
            id<MTLBuffer> bSw = (__bridge id<MTLBuffer>)scratch->s_w;

            [enc setComputePipelineState:as_pso(pso_.quantize_rows_sym_i8)];
            [enc setBuffer:bX offset:x_off atIndex:0];
            [enc setBuffer:bXi8 offset:0 atIndex:1];
            [enc setBuffer:bSa offset:0 atIndex:2];
            [enc setBytes:&args length:sizeof(args) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:as_pso(pso_.dequant_affine8_to_row_i8)];
            [enc setBuffer:bW offset:weight.data_offset atIndex:0];
            [enc setBuffer:bW offset:weight.sb_offset atIndex:1];
            [enc setBuffer:bWi8 offset:0 atIndex:2];
            [enc setBuffer:bSw offset:0 atIndex:3];
            [enc setBytes:&args length:sizeof(args) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            [enc setComputePipelineState:as_pso(pso_.nax_i8_dynamic)];
            [enc setBuffer:bXi8 offset:0 atIndex:0];
            [enc setBuffer:bWi8 offset:0 atIndex:1];
            [enc setBuffer:bSa offset:0 atIndex:2];
            [enc setBuffer:bSw offset:0 atIndex:3];
            [enc setBuffer:bYbf offset:yb_off atIndex:4];
            [enc setBuffer:bYf offset:yf_off atIndex:5];
            [enc setBytes:&args length:sizeof(args) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (M + 63u) / 64u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }
    }

    // Lossless full-K dynamic_extent BF16 NAX (~58+ TFLOPS) with coalesced 4-thread/group dequant
    id<MTLBuffer> bWbf = (__bridge id<MTLBuffer>)scratch->w_bf16;
    const uint32_t ng = N * (K / 64u);
    const NSUInteger deq_threads = ((static_cast<NSUInteger>(ng) * 4u + 255u) / 256u) * 256u;
    [enc setComputePipelineState:as_pso(pso_.dequant_affine8_g64_fast)];
    [enc setBuffer:bW offset:weight.data_offset atIndex:0];
    [enc setBuffer:bW offset:weight.sb_offset atIndex:1];
    [enc setBuffer:bWbf offset:0 atIndex:2];
    [enc setBytes:&ng length:sizeof(ng) atIndex:3];
    [enc dispatchThreads:MTLSizeMake(deq_threads, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    [enc setComputePipelineState:as_pso(pso_.nax_bf16_dynamic)];
    [enc setBuffer:bX offset:x_off atIndex:0];
    [enc setBuffer:bWbf offset:0 atIndex:1];
    [enc setBuffer:bYbf offset:yb_off atIndex:2];
    [enc setBuffer:bYf offset:yf_off atIndex:3];
    [enc setBytes:&args length:sizeof(args) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (M + 63u) / 64u, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void KernelDispatcher::encode_requant_affine8_to_affine4(
    void* mtl_encoder_raw,
    const LoadedTensor& src_a8,
    const QuantizedAffine4Matrix& dst_a4
) const {
    const bool is_prog = (src_a8.entry && src_a8.entry->dtype == DType::AFFINE8_PROG_G64);
    if (!src_a8.entry || (!is_prog && src_a8.entry->dtype != DType::AFFINE8_G64) || src_a8.entry->shape.size() != 2) {
        throw std::runtime_error("encode_requant_affine8_to_affine4 requires 2D AFFINE8_G64/AFFINE8_PROG_G64 tensor");
    }
    const uint32_t N = static_cast<uint32_t>(src_a8.entry->shape[0]);
    const uint32_t K = static_cast<uint32_t>(src_a8.entry->shape[1]);
    if (N == 0u || K == 0u) return;
    if ((K & 63u) != 0u) {
        throw std::runtime_error("encode_requant_affine8_to_affine4 requires K multiple of 64: " + src_a8.entry->name);
    }
    if (!dst_a4.w_q4_buf || !dst_a4.w_sb_buf) {
        throw std::runtime_error("encode_requant_affine8_to_affine4 requires non-null dst buffers");
    }
    if ((dst_a4.N != 0u && dst_a4.N != N) || (dst_a4.K != 0u && dst_a4.K != K)) {
        throw std::runtime_error("encode_requant_affine8_to_affine4 shape mismatch");
    }

    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_encoder_raw;
    id<MTLBuffer> bSrc = (__bridge id<MTLBuffer>)src_a8.mtl_buffer_raw;
    id<MTLBuffer> bDstQ4 = (__bridge id<MTLBuffer>)dst_a4.w_q4_buf;
    id<MTLBuffer> bDstSb = (__bridge id<MTLBuffer>)dst_a4.w_sb_buf;

    const uint64_t n_grp_total = uint64_t(N) * uint64_t(K >> 6u);
    const NSUInteger tg_x = static_cast<NSUInteger>((n_grp_total + 31ull) / 32ull);

    if (is_prog) {
        id<MTLBuffer> bSrcD = (__bridge id<MTLBuffer>)src_a8.delta_mtl_buffer_raw;
        if (!bSrcD) throw std::runtime_error("encode_requant_affine8_to_affine4 missing W_delta for progressive tensor");
        // out_is_f32=1 signals identity src_row = out_row (no row_ids dereference)
        DenseStridedArgs args{0u, N, K, 1u, 0u, 0u, N, 0u};
        [enc setComputePipelineState:as_pso(pso_.requant_affine8_prog_to_affine4_g64_indexed)];
        [enc setBuffer:bSrc offset:src_a8.data_offset atIndex:0];
        [enc setBuffer:bSrcD offset:src_a8.delta_offset atIndex:1];
        [enc setBuffer:bSrc offset:src_a8.sb_offset atIndex:2];
        [enc setBuffer:bSrc offset:0 atIndex:3];
        [enc setBuffer:bDstQ4 offset:dst_a4.w_q4_off atIndex:4];
        [enc setBuffer:bDstSb offset:dst_a4.w_sb_off atIndex:5];
        [enc setBytes:&args length:sizeof(args) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(tg_x, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }

    DenseArgs args{0u, N, K, 0u};
    [enc setComputePipelineState:as_pso(pso_.requant_affine8_to_affine4_g64)];
    [enc setBuffer:bSrc offset:src_a8.data_offset atIndex:0];
    [enc setBuffer:bSrc offset:src_a8.sb_offset atIndex:1];
    [enc setBuffer:bDstQ4 offset:dst_a4.w_q4_off atIndex:2];
    [enc setBuffer:bDstSb offset:dst_a4.w_sb_off atIndex:3];
    [enc setBytes:&args length:sizeof(args) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(tg_x, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void KernelDispatcher::encode_requant_affine8_to_affine4_indexed(
    void* mtl_encoder_raw,
    const LoadedTensor& src_a8,
    void* row_ids_buf, uint64_t row_ids_off,
    const QuantizedAffine4Matrix& dst_a4
) const {
    const bool is_prog = (src_a8.entry && src_a8.entry->dtype == DType::AFFINE8_PROG_G64);
    if (!src_a8.entry || (!is_prog && src_a8.entry->dtype != DType::AFFINE8_G64) || src_a8.entry->shape.size() != 2) {
        throw std::runtime_error("encode_requant_affine8_to_affine4_indexed requires 2D AFFINE8_G64/AFFINE8_PROG_G64 tensor");
    }
    const uint32_t max_src_rows = static_cast<uint32_t>(src_a8.entry->shape[0]);
    const uint32_t K = static_cast<uint32_t>(src_a8.entry->shape[1]);
    const uint32_t N = dst_a4.N;
    if (N == 0u || K == 0u) return;
    if ((K & 63u) != 0u || (dst_a4.K != 0u && dst_a4.K != K)) {
        throw std::runtime_error("encode_requant_affine8_to_affine4_indexed K mismatch");
    }
    if (!row_ids_buf || !dst_a4.w_q4_buf || !dst_a4.w_sb_buf) {
        throw std::runtime_error("encode_requant_affine8_to_affine4_indexed requires non-null buffers");
    }

    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_encoder_raw;
    id<MTLBuffer> bSrc = (__bridge id<MTLBuffer>)src_a8.mtl_buffer_raw;
    id<MTLBuffer> bRowIds = (__bridge id<MTLBuffer>)row_ids_buf;
    id<MTLBuffer> bDstQ4 = (__bridge id<MTLBuffer>)dst_a4.w_q4_buf;
    id<MTLBuffer> bDstSb = (__bridge id<MTLBuffer>)dst_a4.w_sb_buf;

    DenseStridedArgs args{0u, N, K, 0u, 0u, 0u, max_src_rows, 0u};
    const uint64_t n_grp_total = uint64_t(N) * uint64_t(K >> 6u);
    const NSUInteger tg_x = static_cast<NSUInteger>((n_grp_total + 31ull) / 32ull);

    if (is_prog) {
        id<MTLBuffer> bSrcD = (__bridge id<MTLBuffer>)src_a8.delta_mtl_buffer_raw;
        if (!bSrcD) throw std::runtime_error("encode_requant_affine8_to_affine4_indexed missing W_delta for progressive tensor");
        [enc setComputePipelineState:as_pso(pso_.requant_affine8_prog_to_affine4_g64_indexed)];
        [enc setBuffer:bSrc offset:src_a8.data_offset atIndex:0];
        [enc setBuffer:bSrcD offset:src_a8.delta_offset atIndex:1];
        [enc setBuffer:bSrc offset:src_a8.sb_offset atIndex:2];
        [enc setBuffer:bRowIds offset:row_ids_off atIndex:3];
        [enc setBuffer:bDstQ4 offset:dst_a4.w_q4_off atIndex:4];
        [enc setBuffer:bDstSb offset:dst_a4.w_sb_off atIndex:5];
        [enc setBytes:&args length:sizeof(args) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(tg_x, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }

    [enc setComputePipelineState:as_pso(pso_.requant_affine8_to_affine4_g64_indexed)];
    [enc setBuffer:bSrc offset:src_a8.data_offset atIndex:0];
    [enc setBuffer:bSrc offset:src_a8.sb_offset atIndex:1];
    [enc setBuffer:bRowIds offset:row_ids_off atIndex:2];
    [enc setBuffer:bDstQ4 offset:dst_a4.w_q4_off atIndex:3];
    [enc setBuffer:bDstSb offset:dst_a4.w_sb_off atIndex:4];
    [enc setBytes:&args length:sizeof(args) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(tg_x, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void KernelDispatcher::encode_affine4_linear(
    void* mtl_encoder_raw,
    void* x_buf, uint64_t x_off,
    const QuantizedAffine4Matrix& w_a4,
    void* y_bf16_buf, uint64_t y_bf16_off,
    void* y_f32_buf, uint64_t y_f32_off,
    uint32_t M,
    bool out_is_f32,
    uint32_t out_stride,
    uint32_t col_offset
) const {
    if (M == 0u || w_a4.N == 0u || w_a4.K == 0u) return;
    if ((w_a4.K & 63u) != 0u || !w_a4.w_q4_buf || !w_a4.w_sb_buf) {
        throw std::runtime_error("encode_affine4_linear requires valid AFFINE4_G64 matrix with K multiple of 64");
    }
    const uint32_t N = w_a4.N;
    const uint32_t K = w_a4.K;
    const uint32_t eff_stride = (out_stride != 0u) ? out_stride : N;

    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_encoder_raw;
    id<MTLBuffer> bX = (__bridge id<MTLBuffer>)x_buf;
    id<MTLBuffer> bWq4 = (__bridge id<MTLBuffer>)w_a4.w_q4_buf;
    id<MTLBuffer> bWsb = (__bridge id<MTLBuffer>)w_a4.w_sb_buf;
    id<MTLBuffer> bYbf = (__bridge id<MTLBuffer>)(y_bf16_buf ? y_bf16_buf : y_f32_buf);
    id<MTLBuffer> bYf = (__bridge id<MTLBuffer>)(y_f32_buf ? y_f32_buf : y_bf16_buf);
    const uint64_t yb_off = y_bf16_buf ? y_bf16_off : 0ull;
    const uint64_t yf_off = y_f32_buf ? y_f32_off : 0ull;

    if (M <= 8u) {
        void* p = (M == 1u) ? pso_.affine4_gemv_m1
                : (M <= 4u) ? pso_.affine4_gemv_m4
                            : pso_.affine4_gemv_m8;
        const uint32_t tg_x = (M <= 4u) ? ((N + 7u) / 8u) : ((N + 3u) / 4u);
        DenseStridedArgs args{M, N, K, out_is_f32 ? 1u : 0u, eff_stride, col_offset, 0u, 0u};
        [enc setComputePipelineState:as_pso(p)];
        [enc setBuffer:bX offset:x_off atIndex:0];
        [enc setBuffer:bWq4 offset:w_a4.w_q4_off atIndex:1];
        [enc setBuffer:bWsb offset:w_a4.w_sb_off atIndex:2];
        [enc setBuffer:bYbf offset:yb_off atIndex:3];
        [enc setBuffer:bYf offset:yf_off atIndex:4];
        [enc setBytes:&args length:sizeof(args) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(tg_x, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }

    [enc setComputePipelineState:as_pso(pso_.affine4_gemv_m8)];
    [enc setBuffer:bWq4 offset:w_a4.w_q4_off atIndex:1];
    [enc setBuffer:bWsb offset:w_a4.w_sb_off atIndex:2];
    for (uint32_t m0 = 0u; m0 < M; m0 += 8u) {
        const uint32_t mc = std::min<uint32_t>(8u, M - m0);
        DenseStridedArgs sargs{mc, N, K, out_is_f32 ? 1u : 0u, eff_stride, col_offset, 0u, 0u};
        const uint64_t sx_off = x_off + uint64_t(m0) * uint64_t(K) * 2ull;
        const uint64_t syb_off = y_bf16_buf ? (yb_off + uint64_t(m0) * uint64_t(eff_stride) * 2ull) : 0ull;
        const uint64_t syf_off = y_f32_buf ? (yf_off + uint64_t(m0) * uint64_t(eff_stride) * 4ull) : 0ull;
        [enc setBuffer:bX offset:sx_off atIndex:0];
        [enc setBuffer:bYbf offset:syb_off atIndex:3];
        [enc setBuffer:bYf offset:syf_off atIndex:4];
        [enc setBytes:&sargs length:sizeof(sargs) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((N + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
}

void KernelDispatcher::encode_affine8_indexed_gemv_f32(
    void* mtl_encoder_raw,
    void* x_buf, uint64_t x_off,
    const LoadedTensor& src_a8,
    void* row_ids_buf, uint64_t row_ids_off,
    void* y_f32_buf, uint64_t y_f32_off,
    uint32_t M,
    uint32_t num_rows,
    uint32_t out_stride,
    uint32_t col_offset,
    ModelProfile profile
) const {
    if (M == 0u || num_rows == 0u) return;
    const bool is_prog = (src_a8.entry && src_a8.entry->dtype == DType::AFFINE8_PROG_G64);
    if (!src_a8.entry || (!is_prog && src_a8.entry->dtype != DType::AFFINE8_G64) || src_a8.entry->shape.size() != 2) {
        throw std::runtime_error("encode_affine8_indexed_gemv_f32 requires 2D AFFINE8_G64/AFFINE8_PROG_G64 tensor");
    }
    const uint32_t max_src_rows = static_cast<uint32_t>(src_a8.entry->shape[0]);
    const uint32_t K = static_cast<uint32_t>(src_a8.entry->shape[1]);
    const uint32_t eff_stride = (out_stride != 0u) ? out_stride : (col_offset + num_rows);

    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_encoder_raw;
    id<MTLBuffer> bX = (__bridge id<MTLBuffer>)x_buf;
    id<MTLBuffer> bW = (__bridge id<MTLBuffer>)src_a8.mtl_buffer_raw;
    id<MTLBuffer> bRowIds = (__bridge id<MTLBuffer>)row_ids_buf;
    id<MTLBuffer> bYf = (__bridge id<MTLBuffer>)y_f32_buf;
    const uint32_t tg_x = (num_rows + 3u) / 4u;

    if (is_prog && profile == ModelProfile::Lite) {
        [enc setComputePipelineState:as_pso(pso_.affine4_prog_indexed_gemv_f32)];
        [enc setBuffer:bW offset:src_a8.data_offset atIndex:1];
        [enc setBuffer:bW offset:src_a8.sb_offset atIndex:2];
        [enc setBuffer:bRowIds offset:row_ids_off atIndex:3];
        for (uint32_t m0 = 0u; m0 < M; m0 += 8u) {
            const uint32_t mc = std::min<uint32_t>(8u, M - m0);
            DenseProgLiteArgs la{mc, num_rows, K, 1u, eff_stride, 16.0f, 7.5f, col_offset};
            const uint64_t sx_off = x_off + uint64_t(m0) * uint64_t(K) * 2ull;
            const uint64_t sy_off = y_f32_off + uint64_t(m0) * uint64_t(eff_stride) * 4ull;
            [enc setBuffer:bX offset:sx_off atIndex:0];
            [enc setBuffer:bYf offset:sy_off atIndex:4];
            [enc setBytes:&la length:sizeof(la) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(tg_x, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        return;
    }

    if (is_prog) {
        id<MTLBuffer> bWd = (__bridge id<MTLBuffer>)src_a8.delta_mtl_buffer_raw;
        if (!bWd) throw std::runtime_error("encode_affine8_indexed_gemv_f32 missing W_delta for progressive tensor");
        [enc setComputePipelineState:as_pso(pso_.affine8_prog_indexed_gemv_f32)];
        [enc setBuffer:bW offset:src_a8.data_offset atIndex:1];
        [enc setBuffer:bWd offset:src_a8.delta_offset atIndex:2];
        [enc setBuffer:bW offset:src_a8.sb_offset atIndex:3];
        [enc setBuffer:bRowIds offset:row_ids_off atIndex:4];
        for (uint32_t m0 = 0u; m0 < M; m0 += 8u) {
            const uint32_t mc = std::min<uint32_t>(8u, M - m0);
            DenseStridedArgs args{mc, num_rows, K, 1u, eff_stride, col_offset, max_src_rows, 0u};
            const uint64_t sx_off = x_off + uint64_t(m0) * uint64_t(K) * 2ull;
            const uint64_t sy_off = y_f32_off + uint64_t(m0) * uint64_t(eff_stride) * 4ull;
            [enc setBuffer:bX offset:sx_off atIndex:0];
            [enc setBuffer:bYf offset:sy_off atIndex:5];
            [enc setBytes:&args length:sizeof(args) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(tg_x, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        return;
    }

    [enc setComputePipelineState:as_pso(pso_.affine8_indexed_gemv_f32)];
    [enc setBuffer:bW offset:src_a8.data_offset atIndex:1];
    [enc setBuffer:bW offset:src_a8.sb_offset atIndex:2];
    [enc setBuffer:bRowIds offset:row_ids_off atIndex:3];

    for (uint32_t m0 = 0u; m0 < M; m0 += 8u) {
        const uint32_t mc = std::min<uint32_t>(8u, M - m0);
        DenseStridedArgs args{mc, num_rows, K, 1u, eff_stride, col_offset, max_src_rows, 0u};
        const uint64_t sx_off = x_off + uint64_t(m0) * uint64_t(K) * 2ull;
        const uint64_t sy_off = y_f32_off + uint64_t(m0) * uint64_t(eff_stride) * 4ull;
        [enc setBuffer:bX offset:sx_off atIndex:0];
        [enc setBuffer:bYf offset:sy_off atIndex:4];
        [enc setBytes:&args length:sizeof(args) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(tg_x, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
}

void KernelDispatcher::encode_moe_block(
    void* mtl_encoder_raw,
    void* x_buf, uint64_t x_off,
    const LoadedTensor& w_gate,
    const LoadedTensor& w_shared_gate,
    const LoadedTensor& w_gate_up,
    const LoadedTensor& w_down,
    void* shared_out_buf, uint64_t shared_out_off,
    void* y_out_buf, uint64_t y_out_off,
    const MoeScratchBuffers& sc,
    uint32_t M,
    uint32_t hidden,
    uint32_t inter,
    uint32_t num_experts,
    uint32_t nax_thresh,
    uint32_t top_k,
    ModelProfile profile
) const {
    if (M == 0u) return;
    const uint32_t eff_topk = std::clamp<uint32_t>(top_k, 1u, 8u);
    const DType gu_dt = w_gate_up.entry->dtype;
    const DType dn_dt = w_down.entry->dtype;
    const bool gu_is_lm3 = (gu_dt == DType::RHT_LM3_G64);
    const bool gu_is_lm2 = (gu_dt == DType::RHT_LM2_G64);
    const bool gu_is_rht = gu_is_lm3 || gu_is_lm2;
    const bool dn_is_lm3 = (dn_dt == DType::RHT_LM3_G64);
    const bool dn_is_lm2 = (dn_dt == DType::RHT_LM2_G64);
    const bool dn_is_rht = dn_is_lm3 || dn_is_lm2;
    const bool is_prog6 = (gu_dt == DType::AFFINE6_PROG_G64);
    const bool is_lite_moe = is_prog6 && (profile == ModelProfile::Lite);
    const bool is_full_prog6 = is_prog6 && !is_lite_moe;
    const bool is_6b = (gu_dt == DType::AFFINE6_G64);
    const bool has_shared = (shared_out_buf != nullptr);
    const bool use_nax = (M >= nax_thresh);
    const bool use_nax_m16 = use_nax && (M <= 16u);

    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_encoder_raw;
    id<MTLBuffer> bX = (__bridge id<MTLBuffer>)x_buf;
    id<MTLBuffer> bW = (__bridge id<MTLBuffer>)w_gate_up.mtl_buffer_raw;
    id<MTLBuffer> bWguDelta = is_full_prog6 ? (__bridge id<MTLBuffer>)w_gate_up.delta_mtl_buffer_raw : nil;
    id<MTLBuffer> bWgate = (__bridge id<MTLBuffer>)w_gate.mtl_buffer_raw;
    id<MTLBuffer> bWsg = (__bridge id<MTLBuffer>)w_shared_gate.mtl_buffer_raw;
    id<MTLBuffer> bWdn = (__bridge id<MTLBuffer>)w_down.mtl_buffer_raw;
    id<MTLBuffer> bWdnDelta = is_full_prog6 ? (__bridge id<MTLBuffer>)w_down.delta_mtl_buffer_raw : nil;

    id<MTLBuffer> bLogits = (__bridge id<MTLBuffer>)sc.router_logits;
    id<MTLBuffer> bTopkIds = (__bridge id<MTLBuffer>)sc.topk_ids;
    id<MTLBuffer> bTopkW = (__bridge id<MTLBuffer>)sc.topk_weights;
    id<MTLBuffer> bSgOut = (__bridge id<MTLBuffer>)sc.shared_gate_out;
    id<MTLBuffer> bOffsets = (__bridge id<MTLBuffer>)sc.expert_offsets;
    id<MTLBuffer> bSortedSlot = (__bridge id<MTLBuffer>)sc.sorted_tok_slot;
    id<MTLBuffer> bSortedW = (__bridge id<MTLBuffer>)sc.sorted_weights;
    id<MTLBuffer> bActGemv = (__bridge id<MTLBuffer>)sc.active_gemv_ids;
    id<MTLBuffer> bActNax = (__bridge id<MTLBuffer>)sc.active_nax_ids;
    id<MTLBuffer> bIndirect = (__bridge id<MTLBuffer>)sc.indirect_args;
    id<MTLBuffer> bMid = (__bridge id<MTLBuffer>)sc.mid_out;
    id<MTLBuffer> bSlotOut = (__bridge id<MTLBuffer>)sc.slot_out;
    id<MTLBuffer> bY = (__bridge id<MTLBuffer>)y_out_buf;

    // 1. Multi-TG router logits + shared_expert_gate
    MoeRouterArgs ra{M, hidden, num_experts, has_shared ? 1u : 0u};
    [enc setComputePipelineState:as_pso(pso_.moe_router_logits)];
    [enc setBuffer:bX offset:x_off atIndex:0];
    [enc setBuffer:bWgate offset:w_gate.data_offset atIndex:1];
    [enc setBuffer:bWsg offset:w_shared_gate.data_offset atIndex:2];
    [enc setBuffer:bLogits offset:0 atIndex:3];
    [enc setBuffer:bSgOut offset:0 atIndex:4];
    [enc setBytes:&ra length:sizeof(ra) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake((num_experts + 15u) / 16u, M, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    // 2. Softmax + top-k + dedup counting sort + indirect dispatch args
    MoeSortArgs sa{M, num_experts, eff_topk, nax_thresh, hidden, inter, use_nax_m16 ? 16u : 64u, 0u};
    if (M > 32u) {
        [enc setComputePipelineState:as_pso(pso_.moe_topk_softmax_parallel)];
        [enc setBuffer:bLogits offset:0 atIndex:0];
        [enc setBuffer:bTopkIds offset:0 atIndex:1];
        [enc setBuffer:bTopkW offset:0 atIndex:2];
        [enc setBytes:&sa length:sizeof(sa) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((M + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        [enc setComputePipelineState:as_pso(pso_.moe_dedup_scatter_from_topk)];
        [enc setBuffer:bTopkIds offset:0 atIndex:0];
        [enc setBuffer:bTopkW offset:0 atIndex:1];
        [enc setBuffer:bOffsets offset:0 atIndex:2];
        [enc setBuffer:bSortedSlot offset:0 atIndex:3];
        [enc setBuffer:bSortedW offset:0 atIndex:4];
        [enc setBuffer:bActGemv offset:0 atIndex:5];
        [enc setBuffer:bActNax offset:0 atIndex:6];
        [enc setBuffer:bIndirect offset:0 atIndex:7];
        [enc setBytes:&sa length:sizeof(sa) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else {
        [enc setComputePipelineState:as_pso(pso_.moe_topk8_dedup_sort)];
        [enc setBuffer:bLogits offset:0 atIndex:0];
        [enc setBuffer:bTopkIds offset:0 atIndex:1];
        [enc setBuffer:bTopkW offset:0 atIndex:2];
        [enc setBuffer:bOffsets offset:0 atIndex:3];
        [enc setBuffer:bSortedSlot offset:0 atIndex:4];
        [enc setBuffer:bSortedW offset:0 atIndex:5];
        [enc setBuffer:bActGemv offset:0 atIndex:6];
        [enc setBuffer:bActNax offset:0 atIndex:7];
        [enc setBuffer:bIndirect offset:0 atIndex:8];
        [enc setBytes:&sa length:sizeof(sa) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    uint64_t x_sa_off = 0, x_suma_off = 0, x_rot_off = 0;
    if (use_nax) {
        const uint64_t x_i8_bytes = uint64_t(M) * uint64_t(hidden);
        const uint64_t sa_bytes = uint64_t(M) * uint64_t(hidden >> 6u) * 4ull;
        x_sa_off = (x_i8_bytes + 15ull) & ~15ull;
        x_suma_off = x_sa_off + ((sa_bytes + 15ull) & ~15ull);
        x_rot_off = x_suma_off + ((sa_bytes + 15ull) & ~15ull);
    }
    if (gu_is_rht) {
        Rht64Args rht_a{M, hidden, w_gate_up.entry->rht_seed, 0u};
        [enc setComputePipelineState:as_pso(pso_.rht64_bf16)];
        [enc setBuffer:bX offset:x_off atIndex:0];
        [enc setBuffer:bSlotOut offset:x_rot_off atIndex:1];
        [enc setBytes:&rht_a length:sizeof(rht_a) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(hidden >> 6u, M, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        if (use_nax) {
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
    }
    if (use_nax) {
        DenseArgs qa{M, 0u, hidden, 0u};
        [enc setComputePipelineState:as_pso(pso_.quantize_act_i8_g64)];
        [enc setBuffer:(gu_is_rht ? bSlotOut : bX) offset:(gu_is_rht ? x_rot_off : x_off) atIndex:0];
        [enc setBuffer:bSlotOut offset:0 atIndex:1];
        [enc setBuffer:bSlotOut offset:x_sa_off atIndex:2];
        [enc setBuffer:bSlotOut offset:x_suma_off atIndex:3];
        [enc setBytes:&qa length:sizeof(qa) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(hidden >> 6u, M, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    }

    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    // 3. Fused gate+up+SiLU (GEMV || pre-quantized NAX via zero-idle indirect dispatch; disjoint experts)
    MoeExpertArgs ea{hidden, inter, num_experts, nax_thresh};
    void* p_gu_gemv = gu_is_lm3     ? pso_.moe_gu_lm3_gemv
                    : gu_is_lm2     ? pso_.moe_gu_lm2_gemv
                    : is_lite_moe   ? pso_.moe_gu_a4_prog_gemv
                    : is_full_prog6 ? pso_.moe_gu_a6_prog_gemv
                    : (is_6b ? pso_.moe_gu_a6_gemv : pso_.moe_gu_a8_gemv);
    [enc setComputePipelineState:as_pso(p_gu_gemv)];
    [enc setBuffer:(gu_is_rht ? bSlotOut : bX) offset:(gu_is_rht ? x_rot_off : x_off) atIndex:0];
    [enc setBuffer:bW offset:w_gate_up.data_offset atIndex:1];
    [enc setBuffer:bW offset:w_gate_up.sb_offset atIndex:2];
    [enc setBuffer:bOffsets offset:0 atIndex:3];
    [enc setBuffer:bSortedSlot offset:0 atIndex:4];
    [enc setBuffer:bActGemv offset:0 atIndex:5];
    [enc setBuffer:bMid offset:0 atIndex:6];
    [enc setBytes:&ea length:sizeof(ea) atIndex:7];
    if (is_full_prog6) {
        [enc setBuffer:bWguDelta offset:w_gate_up.delta_offset atIndex:8];
    }
    [enc dispatchThreadgroupsWithIndirectBuffer:bIndirect indirectBufferOffset:0
                          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    if (use_nax) {
        void* p_gu_nax = use_nax_m16
            ? (gu_is_lm3     ? pso_.moe_gu_lm3_nax_preq_m16
             : gu_is_lm2     ? pso_.moe_gu_lm2_nax_preq_m16
             : is_lite_moe   ? pso_.moe_gu_a4_prog_nax_preq_m16
             : is_full_prog6 ? pso_.moe_gu_a6_prog_nax_preq_m16
             : (is_6b ? pso_.moe_gu_a6_nax_preq_m16 : pso_.moe_gu_a8_nax_preq_m16))
            : (gu_is_lm3     ? pso_.moe_gu_lm3_nax_preq
             : gu_is_lm2     ? pso_.moe_gu_lm2_nax_preq
             : is_lite_moe   ? pso_.moe_gu_a4_prog_nax_preq
             : is_full_prog6 ? pso_.moe_gu_a6_prog_nax_preq
             : (is_6b ? pso_.moe_gu_a6_nax_preq     : pso_.moe_gu_a8_nax_preq));
        [enc setComputePipelineState:as_pso(p_gu_nax)];
        [enc setBuffer:bSlotOut offset:0 atIndex:0];
        [enc setBuffer:bActNax offset:0 atIndex:5];
        [enc setBuffer:bSlotOut offset:x_sa_off atIndex:7];
        [enc setBuffer:bSlotOut offset:x_suma_off atIndex:8];
        [enc setBytes:&ea length:sizeof(ea) atIndex:9];
        if (is_full_prog6) {
            [enc setBuffer:bWguDelta offset:w_gate_up.delta_offset atIndex:10];
        }
        [enc dispatchThreadgroupsWithIndirectBuffer:bIndirect indirectBufferOffset:6 * 4
                              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    if (dn_is_rht) {
        const uint32_t mid_rows = M * eff_topk;
        Rht64Args rht_dn{mid_rows, inter, w_down.entry->rht_seed, 0u};
        [enc setComputePipelineState:as_pso(pso_.rht64_bf16)];
        [enc setBuffer:bMid offset:0 atIndex:0];
        [enc setBuffer:bMid offset:0 atIndex:1];
        [enc setBytes:&rht_dn length:sizeof(rht_dn) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(inter >> 6u, mid_rows, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }

    // 4. Expert down_proj * routing_weight (GEMV || NAX; disjoint active experts & slots)
    void* p_dn_gemv = dn_is_lm3     ? pso_.moe_dn_lm3_gemv
                    : dn_is_lm2     ? pso_.moe_dn_lm2_gemv
                    : is_lite_moe   ? pso_.moe_dn_a4_prog_gemv
                    : is_full_prog6 ? pso_.moe_dn_a6_prog_gemv
                    : (is_6b ? pso_.moe_dn_a6_gemv : pso_.moe_dn_a8_gemv);
    [enc setComputePipelineState:as_pso(p_dn_gemv)];
    [enc setBuffer:bMid offset:0 atIndex:0];
    [enc setBuffer:bWdn offset:w_down.data_offset atIndex:1];
    [enc setBuffer:bWdn offset:w_down.sb_offset atIndex:2];
    [enc setBuffer:bOffsets offset:0 atIndex:3];
    [enc setBuffer:bSortedSlot offset:0 atIndex:4];
    [enc setBuffer:bSortedW offset:0 atIndex:5];
    [enc setBuffer:bActGemv offset:0 atIndex:6];
    [enc setBuffer:bSlotOut offset:0 atIndex:7];
    [enc setBytes:&ea length:sizeof(ea) atIndex:8];
    if (is_full_prog6) {
        [enc setBuffer:bWdnDelta offset:w_down.delta_offset atIndex:9];
    }
    [enc dispatchThreadgroupsWithIndirectBuffer:bIndirect indirectBufferOffset:3 * 4
                          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    if (use_nax) {
        void* p_dn_nax = use_nax_m16
            ? (dn_is_lm3     ? pso_.moe_dn_lm3_nax_m16
             : dn_is_lm2     ? pso_.moe_dn_lm2_nax_m16
             : is_lite_moe   ? pso_.moe_dn_a4_prog_nax_m16
             : is_full_prog6 ? pso_.moe_dn_a6_prog_nax_m16
             : (is_6b ? pso_.moe_dn_a6_nax_m16 : pso_.moe_dn_a8_nax_m16))
            : (dn_is_lm3     ? pso_.moe_dn_lm3_nax
             : dn_is_lm2     ? pso_.moe_dn_lm2_nax
             : is_lite_moe   ? pso_.moe_dn_a4_prog_nax
             : is_full_prog6 ? pso_.moe_dn_a6_prog_nax
             : (is_6b ? pso_.moe_dn_a6_nax     : pso_.moe_dn_a8_nax));
        [enc setComputePipelineState:as_pso(p_dn_nax)];
        [enc setBuffer:bActNax offset:0 atIndex:6];
        if (is_full_prog6) {
            [enc setBuffer:bWdnDelta offset:w_down.delta_offset atIndex:9];
        }
        [enc dispatchThreadgroupsWithIndirectBuffer:bIndirect indirectBufferOffset:9 * 4
                              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    // 5. Vectorized uint4 deterministic gather (8 BF16/thread) + shared expert add
    MoeGatherArgs ga{M, hidden, eff_topk, has_shared ? 1u : 0u};
    id<MTLBuffer> bShOut = (__bridge id<MTLBuffer>)(has_shared ? shared_out_buf : y_out_buf);
    const uint32_t gather_vecs = (hidden + 7u) >> 3u;
    const uint32_t gather_tg = std::min<uint32_t>(64u, std::max<uint32_t>(1u, gather_vecs));
    [enc setComputePipelineState:as_pso(pso_.moe_gather_add_shared)];
    [enc setBuffer:bSlotOut offset:0 atIndex:0];
    [enc setBuffer:bShOut offset:(has_shared ? shared_out_off : 0) atIndex:1];
    [enc setBuffer:bSgOut offset:0 atIndex:2];
    [enc setBuffer:bY offset:y_out_off atIndex:3];
    [enc setBytes:&ga length:sizeof(ga) atIndex:4];
    [enc dispatchThreads:MTLSizeMake(gather_vecs, M, 1) threadsPerThreadgroup:MTLSizeMake(gather_tg, 1, 1)];
}

void KernelDispatcher::encode_moe_with_shared_concurrent(
    void* mtl_encoder_raw,
    void* x_buf, uint64_t x_off,
    const WeightView& shared_gate_up,
    const WeightView& shared_down,
    void* sh_gu_buf, uint64_t sh_gu_off,
    void* sh_mid_buf, uint64_t sh_mid_off,
    void* sh_out_buf, uint64_t sh_out_off,
    const WeightView& w_gate,
    const WeightView& w_shared_gate,
    const WeightView& w_experts_gu,
    const WeightView& w_experts_dn,
    void* y_buf, uint64_t y_off,
    const MoeScratchBuffers& moe_sc,
    const PrefillScratchBuffers* prefill_sc,
    bool fast_i8_prefill,
    uint32_t M,
    uint32_t hidden,
    uint32_t inter,
    uint32_t num_experts,
    uint32_t top_k,
    uint32_t nax_thresh,
    ModelProfile profile
) const {
    if (M == 0u) return;
    const uint32_t eff_topk = std::clamp<uint32_t>(top_k, 1u, 8u);
    const DType gu_dt = w_experts_gu.entry->dtype;
    const DType dn_dt = w_experts_dn.entry->dtype;
    const bool gu_is_lm3 = (gu_dt == DType::RHT_LM3_G64);
    const bool gu_is_lm2 = (gu_dt == DType::RHT_LM2_G64);
    const bool gu_is_rht = gu_is_lm3 || gu_is_lm2;
    const bool dn_is_lm3 = (dn_dt == DType::RHT_LM3_G64);
    const bool dn_is_lm2 = (dn_dt == DType::RHT_LM2_G64);
    const bool dn_is_rht = dn_is_lm3 || dn_is_lm2;
    const bool is_prog6 = (gu_dt == DType::AFFINE6_PROG_G64);
    const bool is_lite_moe = is_prog6 && (profile == ModelProfile::Lite);
    const bool is_full_prog6 = is_prog6 && !is_lite_moe;
    const bool is_6b = (gu_dt == DType::AFFINE6_G64);
    const bool has_shared = (sh_out_buf != nullptr && shared_gate_up.entry != nullptr && shared_down.entry != nullptr);
    const bool use_nax = (M >= nax_thresh);
    const bool use_nax_m16 = use_nax && (M <= 16u);

    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_encoder_raw;
    id<MTLBuffer> bX = (__bridge id<MTLBuffer>)x_buf;
    id<MTLBuffer> bW = (__bridge id<MTLBuffer>)w_experts_gu.mtl_buffer_raw;
    id<MTLBuffer> bWguDelta = is_full_prog6 ? (__bridge id<MTLBuffer>)w_experts_gu.delta_mtl_buffer_raw : nil;
    id<MTLBuffer> bWgate = (__bridge id<MTLBuffer>)w_gate.mtl_buffer_raw;
    id<MTLBuffer> bWsg = (__bridge id<MTLBuffer>)(w_shared_gate.mtl_buffer_raw ? w_shared_gate.mtl_buffer_raw : w_gate.mtl_buffer_raw);
    id<MTLBuffer> bWdn = (__bridge id<MTLBuffer>)w_experts_dn.mtl_buffer_raw;
    id<MTLBuffer> bWdnDelta = is_full_prog6 ? (__bridge id<MTLBuffer>)w_experts_dn.delta_mtl_buffer_raw : nil;

    id<MTLBuffer> bLogits = (__bridge id<MTLBuffer>)moe_sc.router_logits;
    id<MTLBuffer> bTopkIds = (__bridge id<MTLBuffer>)moe_sc.topk_ids;
    id<MTLBuffer> bTopkW = (__bridge id<MTLBuffer>)moe_sc.topk_weights;
    id<MTLBuffer> bSgOut = (__bridge id<MTLBuffer>)moe_sc.shared_gate_out;
    id<MTLBuffer> bOffsets = (__bridge id<MTLBuffer>)moe_sc.expert_offsets;
    id<MTLBuffer> bSortedSlot = (__bridge id<MTLBuffer>)moe_sc.sorted_tok_slot;
    id<MTLBuffer> bSortedW = (__bridge id<MTLBuffer>)moe_sc.sorted_weights;
    id<MTLBuffer> bActGemv = (__bridge id<MTLBuffer>)moe_sc.active_gemv_ids;
    id<MTLBuffer> bActNax = (__bridge id<MTLBuffer>)moe_sc.active_nax_ids;
    id<MTLBuffer> bIndirect = (__bridge id<MTLBuffer>)moe_sc.indirect_args;
    id<MTLBuffer> bMid = (__bridge id<MTLBuffer>)moe_sc.mid_out;
    id<MTLBuffer> bSlotOut = (__bridge id<MTLBuffer>)moe_sc.slot_out;
    id<MTLBuffer> bY = (__bridge id<MTLBuffer>)y_buf;

    auto encode_shared_linear = [&](void* in_buf, uint64_t in_off,
                                    const WeightView& w,
                                    void* out_buf, uint64_t out_off) {
        if (w.entry->dtype == DType::BF16) {
            encode_bf16_linear(mtl_encoder_raw, in_buf, in_off, w,
                               out_buf, out_off, nullptr, 0, M, false);
        } else {
            encode_affine8_linear(mtl_encoder_raw, in_buf, in_off, w,
                                  out_buf, out_off, nullptr, 0, M, false,
                                  prefill_sc, fast_i8_prefill, profile);
        }
    };

    // Wave 1 (concurrent): hm_moe_router_logits || shared_gate_up
    MoeRouterArgs ra{M, hidden, num_experts, has_shared ? 1u : 0u};
    [enc setComputePipelineState:as_pso(pso_.moe_router_logits)];
    [enc setBuffer:bX offset:x_off atIndex:0];
    [enc setBuffer:bWgate offset:w_gate.data_offset atIndex:1];
    [enc setBuffer:bWsg offset:(w_shared_gate.mtl_buffer_raw ? w_shared_gate.data_offset : 0) atIndex:2];
    [enc setBuffer:bLogits offset:0 atIndex:3];
    [enc setBuffer:bSgOut offset:0 atIndex:4];
    [enc setBytes:&ra length:sizeof(ra) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake((num_experts + 15u) / 16u, M, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    if (has_shared) {
        encode_shared_linear(x_buf, x_off, shared_gate_up, sh_gu_buf, sh_gu_off);
    }

    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    // Wave 2 (concurrent): swiglu || router top-k sort (|| act quant)
    if (has_shared) {
        encode_swiglu_split(mtl_encoder_raw, sh_gu_buf, sh_gu_off, sh_mid_buf, sh_mid_off, M, inter);
    }

    MoeSortArgs sa{M, num_experts, eff_topk, nax_thresh, hidden, inter, use_nax_m16 ? 16u : 64u, 0u};
    if (M > 32u) {
        [enc setComputePipelineState:as_pso(pso_.moe_topk_softmax_parallel)];
        [enc setBuffer:bLogits offset:0 atIndex:0];
        [enc setBuffer:bTopkIds offset:0 atIndex:1];
        [enc setBuffer:bTopkW offset:0 atIndex:2];
        [enc setBytes:&sa length:sizeof(sa) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((M + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        [enc setComputePipelineState:as_pso(pso_.moe_dedup_scatter_from_topk)];
        [enc setBuffer:bTopkIds offset:0 atIndex:0];
        [enc setBuffer:bTopkW offset:0 atIndex:1];
        [enc setBuffer:bOffsets offset:0 atIndex:2];
        [enc setBuffer:bSortedSlot offset:0 atIndex:3];
        [enc setBuffer:bSortedW offset:0 atIndex:4];
        [enc setBuffer:bActGemv offset:0 atIndex:5];
        [enc setBuffer:bActNax offset:0 atIndex:6];
        [enc setBuffer:bIndirect offset:0 atIndex:7];
        [enc setBytes:&sa length:sizeof(sa) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else {
        [enc setComputePipelineState:as_pso(pso_.moe_topk8_dedup_sort)];
        [enc setBuffer:bLogits offset:0 atIndex:0];
        [enc setBuffer:bTopkIds offset:0 atIndex:1];
        [enc setBuffer:bTopkW offset:0 atIndex:2];
        [enc setBuffer:bOffsets offset:0 atIndex:3];
        [enc setBuffer:bSortedSlot offset:0 atIndex:4];
        [enc setBuffer:bSortedW offset:0 atIndex:5];
        [enc setBuffer:bActGemv offset:0 atIndex:6];
        [enc setBuffer:bActNax offset:0 atIndex:7];
        [enc setBuffer:bIndirect offset:0 atIndex:8];
        [enc setBytes:&sa length:sizeof(sa) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    uint64_t x_sa_off = 0, x_suma_off = 0, x_rot_off = 0;
    if (use_nax) {
        const uint64_t x_i8_bytes = uint64_t(M) * uint64_t(hidden);
        const uint64_t sa_bytes = uint64_t(M) * uint64_t(hidden >> 6u) * 4ull;
        x_sa_off = (x_i8_bytes + 15ull) & ~15ull;
        x_suma_off = x_sa_off + ((sa_bytes + 15ull) & ~15ull);
        x_rot_off = x_suma_off + ((sa_bytes + 15ull) & ~15ull);
    }
    if (gu_is_rht) {
        Rht64Args rht_a{M, hidden, w_experts_gu.entry->rht_seed, 0u};
        [enc setComputePipelineState:as_pso(pso_.rht64_bf16)];
        [enc setBuffer:bX offset:x_off atIndex:0];
        [enc setBuffer:bSlotOut offset:x_rot_off atIndex:1];
        [enc setBytes:&rht_a length:sizeof(rht_a) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(hidden >> 6u, M, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        if (use_nax) {
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
    }
    if (use_nax) {
        DenseArgs qa{M, 0u, hidden, 0u};
        [enc setComputePipelineState:as_pso(pso_.quantize_act_i8_g64)];
        [enc setBuffer:(gu_is_rht ? bSlotOut : bX) offset:(gu_is_rht ? x_rot_off : x_off) atIndex:0];
        [enc setBuffer:bSlotOut offset:0 atIndex:1];
        [enc setBuffer:bSlotOut offset:x_sa_off atIndex:2];
        [enc setBuffer:bSlotOut offset:x_suma_off atIndex:3];
        [enc setBytes:&qa length:sizeof(qa) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(hidden >> 6u, M, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    }

    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    // Wave 3 (concurrent): shared_down || moe_gate_up_gemv (|| moe_gate_up_nax)
    if (has_shared) {
        encode_shared_linear(sh_mid_buf, sh_mid_off, shared_down, sh_out_buf, sh_out_off);
    }

    MoeExpertArgs ea{hidden, inter, num_experts, nax_thresh};
    void* p_gu_gemv = gu_is_lm3     ? pso_.moe_gu_lm3_gemv
                    : gu_is_lm2     ? pso_.moe_gu_lm2_gemv
                    : is_lite_moe   ? pso_.moe_gu_a4_prog_gemv
                    : is_full_prog6 ? pso_.moe_gu_a6_prog_gemv
                    : (is_6b ? pso_.moe_gu_a6_gemv : pso_.moe_gu_a8_gemv);
    [enc setComputePipelineState:as_pso(p_gu_gemv)];
    [enc setBuffer:(gu_is_rht ? bSlotOut : bX) offset:(gu_is_rht ? x_rot_off : x_off) atIndex:0];
    [enc setBuffer:bW offset:w_experts_gu.data_offset atIndex:1];
    [enc setBuffer:bW offset:w_experts_gu.sb_offset atIndex:2];
    [enc setBuffer:bOffsets offset:0 atIndex:3];
    [enc setBuffer:bSortedSlot offset:0 atIndex:4];
    [enc setBuffer:bActGemv offset:0 atIndex:5];
    [enc setBuffer:bMid offset:0 atIndex:6];
    [enc setBytes:&ea length:sizeof(ea) atIndex:7];
    if (is_full_prog6) {
        [enc setBuffer:bWguDelta offset:w_experts_gu.delta_offset atIndex:8];
    }
    [enc dispatchThreadgroupsWithIndirectBuffer:bIndirect indirectBufferOffset:0
                          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    if (use_nax) {
        void* p_gu_nax = use_nax_m16
            ? (gu_is_lm3     ? pso_.moe_gu_lm3_nax_preq_m16
             : gu_is_lm2     ? pso_.moe_gu_lm2_nax_preq_m16
             : is_lite_moe   ? pso_.moe_gu_a4_prog_nax_preq_m16
             : is_full_prog6 ? pso_.moe_gu_a6_prog_nax_preq_m16
             : (is_6b ? pso_.moe_gu_a6_nax_preq_m16 : pso_.moe_gu_a8_nax_preq_m16))
            : (gu_is_lm3     ? pso_.moe_gu_lm3_nax_preq
             : gu_is_lm2     ? pso_.moe_gu_lm2_nax_preq
             : is_lite_moe   ? pso_.moe_gu_a4_prog_nax_preq
             : is_full_prog6 ? pso_.moe_gu_a6_prog_nax_preq
             : (is_6b ? pso_.moe_gu_a6_nax_preq     : pso_.moe_gu_a8_nax_preq));
        [enc setComputePipelineState:as_pso(p_gu_nax)];
        [enc setBuffer:bSlotOut offset:0 atIndex:0];
        [enc setBuffer:bActNax offset:0 atIndex:5];
        [enc setBuffer:bSlotOut offset:x_sa_off atIndex:7];
        [enc setBuffer:bSlotOut offset:x_suma_off atIndex:8];
        [enc setBytes:&ea length:sizeof(ea) atIndex:9];
        if (is_full_prog6) {
            [enc setBuffer:bWguDelta offset:w_experts_gu.delta_offset atIndex:10];
        }
        [enc dispatchThreadgroupsWithIndirectBuffer:bIndirect indirectBufferOffset:6 * 4
                              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    if (dn_is_rht) {
        const uint32_t mid_rows = M * eff_topk;
        Rht64Args rht_dn{mid_rows, inter, w_experts_dn.entry->rht_seed, 0u};
        [enc setComputePipelineState:as_pso(pso_.rht64_bf16)];
        [enc setBuffer:bMid offset:0 atIndex:0];
        [enc setBuffer:bMid offset:0 atIndex:1];
        [enc setBytes:&rht_dn length:sizeof(rht_dn) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(inter >> 6u, mid_rows, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }

    // Wave 4 (concurrent): moe_down_gemv (|| moe_down_nax) — disjoint active experts & output slots
    void* p_dn_gemv = dn_is_lm3     ? pso_.moe_dn_lm3_gemv
                    : dn_is_lm2     ? pso_.moe_dn_lm2_gemv
                    : is_lite_moe   ? pso_.moe_dn_a4_prog_gemv
                    : is_full_prog6 ? pso_.moe_dn_a6_prog_gemv
                    : (is_6b ? pso_.moe_dn_a6_gemv : pso_.moe_dn_a8_gemv);
    [enc setComputePipelineState:as_pso(p_dn_gemv)];
    [enc setBuffer:bMid offset:0 atIndex:0];
    [enc setBuffer:bWdn offset:w_experts_dn.data_offset atIndex:1];
    [enc setBuffer:bWdn offset:w_experts_dn.sb_offset atIndex:2];
    [enc setBuffer:bOffsets offset:0 atIndex:3];
    [enc setBuffer:bSortedSlot offset:0 atIndex:4];
    [enc setBuffer:bSortedW offset:0 atIndex:5];
    [enc setBuffer:bActGemv offset:0 atIndex:6];
    [enc setBuffer:bSlotOut offset:0 atIndex:7];
    [enc setBytes:&ea length:sizeof(ea) atIndex:8];
    if (is_full_prog6) {
        [enc setBuffer:bWdnDelta offset:w_experts_dn.delta_offset atIndex:9];
    }
    [enc dispatchThreadgroupsWithIndirectBuffer:bIndirect indirectBufferOffset:3 * 4
                          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    if (use_nax) {
        void* p_dn_nax = use_nax_m16
            ? (dn_is_lm3     ? pso_.moe_dn_lm3_nax_m16
             : dn_is_lm2     ? pso_.moe_dn_lm2_nax_m16
             : is_lite_moe   ? pso_.moe_dn_a4_prog_nax_m16
             : is_full_prog6 ? pso_.moe_dn_a6_prog_nax_m16
             : (is_6b ? pso_.moe_dn_a6_nax_m16 : pso_.moe_dn_a8_nax_m16))
            : (dn_is_lm3     ? pso_.moe_dn_lm3_nax
             : dn_is_lm2     ? pso_.moe_dn_lm2_nax
             : is_lite_moe   ? pso_.moe_dn_a4_prog_nax
             : is_full_prog6 ? pso_.moe_dn_a6_prog_nax
             : (is_6b ? pso_.moe_dn_a6_nax     : pso_.moe_dn_a8_nax));
        [enc setComputePipelineState:as_pso(p_dn_nax)];
        [enc setBuffer:bActNax offset:0 atIndex:6];
        if (is_full_prog6) {
            [enc setBuffer:bWdnDelta offset:w_experts_dn.delta_offset atIndex:9];
        }
        [enc dispatchThreadgroupsWithIndirectBuffer:bIndirect indirectBufferOffset:9 * 4
                              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    // Wave 5: Vectorized uint4 deterministic gather + shared_gate * shared_out -> y
    MoeGatherArgs ga{M, hidden, eff_topk, has_shared ? 1u : 0u};
    id<MTLBuffer> bShOut = (__bridge id<MTLBuffer>)(has_shared ? sh_out_buf : y_buf);
    const uint32_t gather_vecs = (hidden + 7u) >> 3u;
    const uint32_t gather_tg = std::min<uint32_t>(64u, std::max<uint32_t>(1u, gather_vecs));
    [enc setComputePipelineState:as_pso(pso_.moe_gather_add_shared)];
    [enc setBuffer:bSlotOut offset:0 atIndex:0];
    [enc setBuffer:bShOut offset:(has_shared ? sh_out_off : 0) atIndex:1];
    [enc setBuffer:bSgOut offset:0 atIndex:2];
    [enc setBuffer:bY offset:y_off atIndex:3];
    [enc setBytes:&ga length:sizeof(ga) atIndex:4];
    [enc dispatchThreads:MTLSizeMake(gather_vecs, M, 1) threadsPerThreadgroup:MTLSizeMake(gather_tg, 1, 1)];
}

void KernelDispatcher::encode_bf16_linear(
    void* mtl_encoder_raw,
    void* x_buf, uint64_t x_off,
    const LoadedTensor& weight,
    void* y_bf16_buf, uint64_t y_bf16_off,
    void* y_f32_buf, uint64_t y_f32_off,
    uint32_t M,
    bool out_is_f32
) const {
    if (M == 0u) return;
    const uint32_t N = static_cast<uint32_t>(weight.entry->shape[0]);
    const uint32_t K = static_cast<uint32_t>(weight.entry->shape[1]);
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_encoder_raw;
    id<MTLBuffer> bX = (__bridge id<MTLBuffer>)x_buf;
    id<MTLBuffer> bW = (__bridge id<MTLBuffer>)weight.mtl_buffer_raw;
    id<MTLBuffer> bYbf = (__bridge id<MTLBuffer>)(y_bf16_buf ? y_bf16_buf : y_f32_buf);
    id<MTLBuffer> bYf = (__bridge id<MTLBuffer>)(y_f32_buf ? y_f32_buf : y_bf16_buf);
    Bf16GemmArgs args{M, N, K, out_is_f32 ? 1u : 0u};

    if (M <= 4u) {
        [enc setComputePipelineState:as_pso((M == 1u) ? pso_.bf16_gemv_m1 : pso_.bf16_gemv_m4)];
        [enc setBuffer:bX offset:x_off atIndex:0];
        [enc setBuffer:bW offset:weight.data_offset atIndex:1];
        [enc setBuffer:bYbf offset:(y_bf16_buf ? y_bf16_off : 0) atIndex:2];
        [enc setBuffer:bYf offset:(y_f32_buf ? y_f32_off : 0) atIndex:3];
        [enc setBytes:&args length:sizeof(args) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((N + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        const bool m16 = (M <= 32u);
        const uint32_t bm = m16 ? 16u : 64u;
        [enc setComputePipelineState:as_pso(m16 ? pso_.bf16_nax_m16 : pso_.bf16_nax_m64)];
        [enc setBuffer:bX offset:x_off atIndex:0];
        [enc setBuffer:bW offset:weight.data_offset atIndex:1];
        [enc setBuffer:bYbf offset:(y_bf16_buf ? y_bf16_off : 0) atIndex:2];
        [enc setBuffer:bYf offset:(y_f32_buf ? y_f32_off : 0) atIndex:3];
        [enc setBytes:&args length:sizeof(args) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (M + bm - 1u) / bm, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
}

void KernelDispatcher::encode_rmsnorm(
    void* mtl_encoder_raw,
    void* x_buf, uint64_t x_off,
    const LoadedTensor& norm_w,
    void* y_buf, uint64_t y_off,
    uint32_t M,
    uint32_t total_dim,
    uint32_t group_size,
    float eps,
    bool add_one
) const {
    if (M == 0u || total_dim == 0u || group_size == 0u) return;
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_encoder_raw;
    RmsNormArgs args{M, total_dim, group_size, eps, add_one ? 1u : 0u};
    [enc setComputePipelineState:as_pso(pso_.rmsnorm_bf16)];
    [enc setBuffer:(__bridge id<MTLBuffer>)x_buf offset:x_off atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)norm_w.mtl_buffer_raw offset:norm_w.data_offset atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)y_buf offset:y_off atIndex:2];
    [enc setBytes:&args length:sizeof(args) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(total_dim / group_size, M, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void KernelDispatcher::encode_hc_post_down_inject(
    void* mtl_encoder_raw,
    void* down_inject_buf, uint64_t di_off,
    void* down_act_buf, uint64_t da_off,
    void* inject_w_buf, uint64_t iw_off,
    uint32_t M,
    bool has_inject,
    uint32_t hidden,
    uint32_t hc_count,
    uint32_t hc_lowrank
) const {
    if (M == 0u || hc_count == 0u) return;
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_encoder_raw;
    HcArgs hca{M, hidden, hc_count, hc_lowrank};
    uint32_t hi = has_inject ? 1u : 0u;
    [enc setComputePipelineState:as_pso(pso_.hc_post_down_inject)];
    [enc setBuffer:(__bridge id<MTLBuffer>)down_inject_buf offset:di_off atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)down_act_buf offset:da_off atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)(inject_w_buf ? inject_w_buf : down_act_buf)
            offset:(inject_w_buf ? iw_off : 0) atIndex:2];
    [enc setBytes:&hca length:sizeof(hca) atIndex:3];
    [enc setBytes:&hi length:sizeof(hi) atIndex:4];
    [enc dispatchThreads:MTLSizeMake(hc_lowrank + (has_inject ? hc_count : 0u), M, 1)
        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
}

void KernelDispatcher::encode_hc_mix_streams(
    void* mtl_encoder_raw,
    void* up_logits_buf, uint64_t up_off,
    void* h_norm_buf, uint64_t hn_off,
    void* mixed_out_buf, uint64_t out_off,
    uint32_t M,
    uint32_t hidden,
    uint32_t hc_count
) const {
    if (M == 0u || hidden == 0u || hc_count == 0u) return;
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_encoder_raw;
    HcArgs hca{M, hidden, hc_count, 256u};
    [enc setComputePipelineState:as_pso(pso_.hc_mix_streams)];
    [enc setBuffer:(__bridge id<MTLBuffer>)up_logits_buf offset:up_off atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)h_norm_buf offset:hn_off atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)mixed_out_buf offset:out_off atIndex:2];
    [enc setBytes:&hca length:sizeof(hca) atIndex:3];
    [enc dispatchThreads:MTLSizeMake(hidden, M, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
}

void KernelDispatcher::encode_hc_inject_residual(
    void* mtl_encoder_raw,
    void* h_streams_buf, uint64_t h_off,
    void* block_out_buf, uint64_t blk_off,
    void* inject_w_buf, uint64_t iw_off,
    uint32_t M,
    uint32_t hidden,
    uint32_t hc_count
) const {
    if (M == 0u || hidden == 0u || hc_count == 0u) return;
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_encoder_raw;
    HcArgs hca{M, hidden, hc_count, 256u};
    [enc setComputePipelineState:as_pso(pso_.hc_inject_residual)];
    [enc setBuffer:(__bridge id<MTLBuffer>)h_streams_buf offset:h_off atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)block_out_buf offset:blk_off atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)inject_w_buf offset:iw_off atIndex:2];
    [enc setBytes:&hca length:sizeof(hca) atIndex:3];
    [enc dispatchThreads:MTLSizeMake(hidden, M, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
}

void KernelDispatcher::encode_hc_down_inject_fused(
    void* mtl_encoder_raw,
    void* h_norm_buf, uint64_t hn_off,
    const LoadedTensor& mix_down_inject,
    void* down_act_buf, uint64_t da_off,
    void* inject_w_buf, uint64_t iw_off,
    uint32_t M,
    bool has_inject,
    uint32_t /*hidden*/,
    uint32_t hc_count,
    uint32_t hc_lowrank
) const {
    if (M == 0u || hc_count == 0u) return;
    if (mix_down_inject.entry->dtype != DType::BF16 || mix_down_inject.entry->shape.size() != 2) {
        throw std::runtime_error("encode_hc_down_inject_fused requires 2D BF16 tensor: " + mix_down_inject.entry->name);
    }
    const uint32_t N = static_cast<uint32_t>(mix_down_inject.entry->shape[0]);
    const uint32_t K = static_cast<uint32_t>(mix_down_inject.entry->shape[1]);

    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_encoder_raw;
    id<MTLBuffer> bX = (__bridge id<MTLBuffer>)h_norm_buf;
    id<MTLBuffer> bW = (__bridge id<MTLBuffer>)mix_down_inject.mtl_buffer_raw;
    id<MTLBuffer> bDa = (__bridge id<MTLBuffer>)down_act_buf;
    id<MTLBuffer> bIw = (__bridge id<MTLBuffer>)(inject_w_buf ? inject_w_buf : down_act_buf);
    const uint64_t iw_bind_off = inject_w_buf ? iw_off : 0ull;

    HcDownInjectArgs args{M, N, K, hc_count, hc_lowrank, has_inject ? 1u : 0u, 0u, 0u};

    if (M <= 8u) {
        void* p = (M == 1u) ? pso_.hc_down_inject_fused_m1
                : (M <= 4u) ? pso_.hc_down_inject_fused_m4
                            : pso_.hc_down_inject_fused_m8;
        [enc setComputePipelineState:as_pso(p)];
        [enc setBuffer:bX offset:hn_off atIndex:0];
        [enc setBuffer:bW offset:mix_down_inject.data_offset atIndex:1];
        [enc setBuffer:bDa offset:da_off atIndex:2];
        [enc setBuffer:bIw offset:iw_bind_off atIndex:3];
        [enc setBytes:&args length:sizeof(args) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else if (M <= 24u) {
        // Chunked 260-TG split-K GEMV beats NAX (only 5-17 TGs for N=260, K=8192) by >3x at M=9..24!
        [enc setComputePipelineState:as_pso(pso_.hc_down_inject_fused_m8)];
        [enc setBuffer:bW offset:mix_down_inject.data_offset atIndex:1];
        for (uint32_t m0 = 0u; m0 < M; m0 += 8u) {
            const uint32_t mc = std::min<uint32_t>(8u, M - m0);
            HcDownInjectArgs sargs{mc, N, K, hc_count, hc_lowrank, has_inject ? 1u : 0u, 0u, 0u};
            const uint64_t shn_off = hn_off + uint64_t(m0) * uint64_t(K) * 2ull;
            const uint64_t sda_off = da_off + uint64_t(m0) * uint64_t(hc_lowrank) * 2ull;
            const uint64_t siw_off = inject_w_buf ? (iw_off + uint64_t(m0) * uint64_t(hc_count) * 4ull) : 0ull;
            [enc setBuffer:bX offset:shn_off atIndex:0];
            [enc setBuffer:bDa offset:sda_off atIndex:2];
            [enc setBuffer:bIw offset:siw_off atIndex:3];
            [enc setBytes:&sargs length:sizeof(sargs) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    } else {
        const bool m16 = (M <= 32u);
        const uint32_t bm = m16 ? 16u : 64u;
        const uint32_t bn = m16 ? 16u : 32u;
        [enc setComputePipelineState:as_pso(m16 ? pso_.hc_down_inject_fused_nax_m16 : pso_.hc_down_inject_fused_nax_m64)];
        [enc setBuffer:bX offset:hn_off atIndex:0];
        [enc setBuffer:bW offset:mix_down_inject.data_offset atIndex:1];
        [enc setBuffer:bDa offset:da_off atIndex:2];
        [enc setBuffer:bIw offset:iw_bind_off atIndex:3];
        [enc setBytes:&args length:sizeof(args) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((N + bn - 1u) / bn, (M + bm - 1u) / bm, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
}

void KernelDispatcher::encode_hc_up_mix_fused(
    void* mtl_encoder_raw,
    void* down_act_buf, uint64_t da_off,
    const LoadedTensor& mix_up,
    void* h_norm_buf, uint64_t hn_off,
    void* mixed_out_buf, uint64_t out_off,
    uint32_t M,
    uint32_t hidden,
    uint32_t hc_count,
    uint32_t /*hc_lowrank*/
) const {
    if (M == 0u || hidden == 0u || hc_count == 0u) return;
    if (mix_up.entry->dtype != DType::BF16 || mix_up.entry->shape.size() != 2) {
        throw std::runtime_error("encode_hc_up_mix_fused requires 2D BF16 tensor: " + mix_up.entry->name);
    }
    const uint32_t K = static_cast<uint32_t>(mix_up.entry->shape[1]);

    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_encoder_raw;
    id<MTLBuffer> bDa = (__bridge id<MTLBuffer>)down_act_buf;
    id<MTLBuffer> bW = (__bridge id<MTLBuffer>)mix_up.mtl_buffer_raw;
    id<MTLBuffer> bHn = (__bridge id<MTLBuffer>)h_norm_buf;
    id<MTLBuffer> bOut = (__bridge id<MTLBuffer>)mixed_out_buf;

    HcUpMixArgs args{M, hidden, K, hc_count};

    if (M <= 4u) {
        void* p = (M == 1u) ? pso_.hc_up_mix_fused_m1
                            : pso_.hc_up_mix_fused_m4;
        [enc setComputePipelineState:as_pso(p)];
        [enc setBuffer:bDa offset:da_off atIndex:0];
        [enc setBuffer:bW offset:mix_up.data_offset atIndex:1];
        [enc setBuffer:bHn offset:hn_off atIndex:2];
        [enc setBuffer:bOut offset:out_off atIndex:3];
        [enc setBytes:&args length:sizeof(args) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((hidden + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        const bool m16 = (M <= 32u);
        const uint32_t bm = m16 ? 16u : 64u;
        const uint32_t bn = m16 ? 32u : 64u;
        [enc setComputePipelineState:as_pso(m16 ? pso_.hc_up_mix_fused_nax_m16 : pso_.hc_up_mix_fused_nax_m64)];
        [enc setBuffer:bDa offset:da_off atIndex:0];
        [enc setBuffer:bW offset:mix_up.data_offset atIndex:1];
        [enc setBuffer:bHn offset:hn_off atIndex:2];
        [enc setBuffer:bOut offset:out_off atIndex:3];
        [enc setBytes:&args length:sizeof(args) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((hidden + bn - 1u) / bn, (M + bm - 1u) / bm, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
}

void KernelDispatcher::encode_quantize_bf16_to_affine8(
    void* mtl_encoder_raw,
    const LoadedTensor& src_bf16,
    const QuantizedAffine8Matrix& dst_a8
) const {
    if (!src_bf16.entry || src_bf16.entry->dtype != DType::BF16 || src_bf16.entry->shape.size() != 2) {
        throw std::runtime_error("encode_quantize_bf16_to_affine8 requires 2D BF16 tensor");
    }
    const uint32_t N = static_cast<uint32_t>(src_bf16.entry->shape[0]);
    const uint32_t K = static_cast<uint32_t>(src_bf16.entry->shape[1]);
    if (N == 0u || K == 0u) return;
    if ((K & 63u) != 0u) {
        throw std::runtime_error("encode_quantize_bf16_to_affine8 requires K multiple of 64: " + src_bf16.entry->name);
    }
    if (!dst_a8.w_q_buf || !dst_a8.w_sb_buf) {
        throw std::runtime_error("encode_quantize_bf16_to_affine8 requires non-null dst buffers");
    }
    if ((dst_a8.N != 0u && dst_a8.N != N) || (dst_a8.K != 0u && dst_a8.K != K)) {
        throw std::runtime_error("encode_quantize_bf16_to_affine8 shape mismatch");
    }

    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_encoder_raw;
    id<MTLBuffer> bSrc = (__bridge id<MTLBuffer>)src_bf16.mtl_buffer_raw;
    id<MTLBuffer> bDstQ = (__bridge id<MTLBuffer>)dst_a8.w_q_buf;
    id<MTLBuffer> bDstSb = (__bridge id<MTLBuffer>)dst_a8.w_sb_buf;

    QuantBf16Args args{N, K, 0u, 0u};
    const uint64_t n_grp_total = uint64_t(N) * uint64_t(K >> 6u);
    const NSUInteger tg_x = static_cast<NSUInteger>((n_grp_total + 31ull) / 32ull);

    [enc setComputePipelineState:as_pso(pso_.quantize_bf16_to_affine8_g64)];
    [enc setBuffer:bSrc offset:src_bf16.data_offset atIndex:0];
    [enc setBuffer:bDstQ offset:dst_a8.w_q_off atIndex:1];
    [enc setBuffer:bDstSb offset:dst_a8.w_sb_off atIndex:2];
    [enc setBytes:&args length:sizeof(args) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(tg_x, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void KernelDispatcher::encode_hc_down_inject_fused_a8(
    void* mtl_encoder_raw,
    void* h_norm_buf, uint64_t hn_off,
    const QuantizedAffine8Matrix& mix_down_inject_a8,
    void* down_act_buf, uint64_t da_off,
    void* inject_w_buf, uint64_t iw_off,
    uint32_t M,
    bool has_inject,
    uint32_t hidden,
    uint32_t hc_count,
    uint32_t hc_lowrank
) const {
    if (M == 0u || hc_count == 0u) return;
    const uint32_t N = (mix_down_inject_a8.N != 0u)
        ? mix_down_inject_a8.N
        : (hc_lowrank + (has_inject ? hc_count : 0u));
    const uint32_t K = (mix_down_inject_a8.K != 0u)
        ? mix_down_inject_a8.K
        : (hc_count * hidden);
    if (N == 0u || K == 0u) return;
    if ((K & 63u) != 0u || !mix_down_inject_a8.w_q_buf || !mix_down_inject_a8.w_sb_buf) {
        throw std::runtime_error("encode_hc_down_inject_fused_a8 requires valid AFFINE8_G64 matrix with K multiple of 64");
    }

    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_encoder_raw;
    id<MTLBuffer> bX = (__bridge id<MTLBuffer>)h_norm_buf;
    id<MTLBuffer> bWq = (__bridge id<MTLBuffer>)mix_down_inject_a8.w_q_buf;
    id<MTLBuffer> bWsb = (__bridge id<MTLBuffer>)mix_down_inject_a8.w_sb_buf;
    id<MTLBuffer> bDa = (__bridge id<MTLBuffer>)down_act_buf;
    id<MTLBuffer> bIw = (__bridge id<MTLBuffer>)(inject_w_buf ? inject_w_buf : down_act_buf);
    const uint64_t iw_bind_off = inject_w_buf ? iw_off : 0ull;

    if (M <= 8u) {
        void* p = (M == 1u) ? pso_.hc_down_inject_a8_fused_m1
                : (M <= 4u) ? pso_.hc_down_inject_a8_fused_m4
                            : pso_.hc_down_inject_a8_fused_m8;
        HcDownInjectArgs args{M, N, K, hc_count, hc_lowrank, has_inject ? 1u : 0u, 0u, 0u};
        [enc setComputePipelineState:as_pso(p)];
        [enc setBuffer:bX offset:hn_off atIndex:0];
        [enc setBuffer:bWq offset:mix_down_inject_a8.w_q_off atIndex:1];
        [enc setBuffer:bWsb offset:mix_down_inject_a8.w_sb_off atIndex:2];
        [enc setBuffer:bDa offset:da_off atIndex:3];
        [enc setBuffer:bIw offset:iw_bind_off atIndex:4];
        [enc setBytes:&args length:sizeof(args) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }

    // 1-row/TG 4-way split-K in waves of 8 (supports M=9..24+ cleanly at 260 TGs/wave)
    [enc setComputePipelineState:as_pso(pso_.hc_down_inject_a8_fused_m8)];
    [enc setBuffer:bWq offset:mix_down_inject_a8.w_q_off atIndex:1];
    [enc setBuffer:bWsb offset:mix_down_inject_a8.w_sb_off atIndex:2];
    for (uint32_t m0 = 0u; m0 < M; m0 += 8u) {
        const uint32_t mc = std::min<uint32_t>(8u, M - m0);
        HcDownInjectArgs sargs{mc, N, K, hc_count, hc_lowrank, has_inject ? 1u : 0u, 0u, 0u};
        const uint64_t shn_off = hn_off + uint64_t(m0) * uint64_t(K) * 2ull;
        const uint64_t sda_off = da_off + uint64_t(m0) * uint64_t(hc_lowrank) * 2ull;
        const uint64_t siw_off = inject_w_buf ? (iw_off + uint64_t(m0) * uint64_t(hc_count) * 4ull) : 0ull;
        [enc setBuffer:bX offset:shn_off atIndex:0];
        [enc setBuffer:bDa offset:sda_off atIndex:3];
        [enc setBuffer:bIw offset:siw_off atIndex:4];
        [enc setBytes:&sargs length:sizeof(sargs) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
}

void KernelDispatcher::encode_hc_up_mix_fused_a8(
    void* mtl_encoder_raw,
    void* down_act_buf, uint64_t da_off,
    const QuantizedAffine8Matrix& mix_up_a8,
    void* h_norm_buf, uint64_t hn_off,
    void* mixed_out_buf, uint64_t out_off,
    uint32_t M,
    uint32_t hidden,
    uint32_t hc_count,
    uint32_t hc_lowrank
) const {
    if (M == 0u || hidden == 0u || hc_count == 0u) return;
    const uint32_t K = (mix_up_a8.K != 0u) ? mix_up_a8.K : hc_lowrank;
    if (K == 0u) return;
    if ((K & 63u) != 0u || !mix_up_a8.w_q_buf || !mix_up_a8.w_sb_buf) {
        throw std::runtime_error("encode_hc_up_mix_fused_a8 requires valid AFFINE8_G64 matrix with K multiple of 64");
    }

    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_encoder_raw;
    id<MTLBuffer> bDa = (__bridge id<MTLBuffer>)down_act_buf;
    id<MTLBuffer> bWq = (__bridge id<MTLBuffer>)mix_up_a8.w_q_buf;
    id<MTLBuffer> bWsb = (__bridge id<MTLBuffer>)mix_up_a8.w_sb_buf;
    id<MTLBuffer> bHn = (__bridge id<MTLBuffer>)h_norm_buf;
    id<MTLBuffer> bOut = (__bridge id<MTLBuffer>)mixed_out_buf;

    if (M <= 8u) {
        void* p = (M == 1u) ? pso_.hc_up_mix_a8_fused_m1
                : (M <= 4u) ? pso_.hc_up_mix_a8_fused_m4
                            : pso_.hc_up_mix_a8_fused_m8;
        HcUpMixArgs args{M, hidden, K, hc_count};
        [enc setComputePipelineState:as_pso(p)];
        [enc setBuffer:bDa offset:da_off atIndex:0];
        [enc setBuffer:bWq offset:mix_up_a8.w_q_off atIndex:1];
        [enc setBuffer:bWsb offset:mix_up_a8.w_sb_off atIndex:2];
        [enc setBuffer:bHn offset:hn_off atIndex:3];
        [enc setBuffer:bOut offset:out_off atIndex:4];
        [enc setBytes:&args length:sizeof(args) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((hidden + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }

    [enc setComputePipelineState:as_pso(pso_.hc_up_mix_a8_fused_m8)];
    [enc setBuffer:bWq offset:mix_up_a8.w_q_off atIndex:1];
    [enc setBuffer:bWsb offset:mix_up_a8.w_sb_off atIndex:2];
    for (uint32_t m0 = 0u; m0 < M; m0 += 8u) {
        const uint32_t mc = std::min<uint32_t>(8u, M - m0);
        HcUpMixArgs sargs{mc, hidden, K, hc_count};
        const uint64_t sda_off = da_off + uint64_t(m0) * uint64_t(K) * 2ull;
        const uint64_t shn_off = hn_off + uint64_t(m0) * uint64_t(hc_count) * uint64_t(hidden) * 2ull;
        const uint64_t sout_off = out_off + uint64_t(m0) * uint64_t(hidden) * 2ull;
        [enc setBuffer:bDa offset:sda_off atIndex:0];
        [enc setBuffer:bHn offset:shn_off atIndex:3];
        [enc setBuffer:bOut offset:sout_off atIndex:4];
        [enc setBytes:&sargs length:sizeof(sargs) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((hidden + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
}

void KernelDispatcher::encode_hc_inject_and_rmsnorm(
    void* mtl_encoder_raw,
    void* h_streams_buf, uint64_t hs_off,
    void* block_out_buf, uint64_t bo_off,
    void* inject_w_buf, uint64_t iw_off,
    const LoadedTensor& next_norm_w,
    void* h_norm_buf, uint64_t hn_off,
    uint32_t M,
    float eps,
    uint32_t hidden,
    uint32_t hc_count
) const {
    if (M == 0u || hidden == 0u || hc_count == 0u) return;
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_encoder_raw;
    HcInjectRmsNormArgs args{M, hidden, hc_count, eps};
    [enc setComputePipelineState:as_pso(pso_.hc_inject_and_rmsnorm_bf16)];
    [enc setBuffer:(__bridge id<MTLBuffer>)h_streams_buf offset:hs_off atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)block_out_buf offset:bo_off atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)inject_w_buf offset:iw_off atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)next_norm_w.mtl_buffer_raw offset:next_norm_w.data_offset atIndex:3];
    [enc setBuffer:(__bridge id<MTLBuffer>)h_norm_buf offset:hn_off atIndex:4];
    [enc setBytes:&args length:sizeof(args) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(hc_count, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void KernelDispatcher::encode_swiglu_split(
    void* mtl_encoder_raw,
    void* gate_up_buf, uint64_t gate_up_off,
    void* out_buf, uint64_t out_off,
    uint32_t M,
    uint32_t inter
) const {
    if (M == 0u || inter == 0u) return;
    struct SwigluArgs { uint32_t M, inter, _p0, _p1; };
    SwigluArgs args{M, inter, 0u, 0u};
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_encoder_raw;
    [enc setComputePipelineState:as_pso(pso_.swiglu_split_bf16)];
    [enc setBuffer:(__bridge id<MTLBuffer>)gate_up_buf offset:gate_up_off atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)out_buf offset:out_off atIndex:1];
    [enc setBytes:&args length:sizeof(args) atIndex:2];
    [enc dispatchThreads:MTLSizeMake(inter, M, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
}

void KernelDispatcher::encode_gdn_core(
    void* mtl_encoder_raw,
    void* qkvz_buf, uint64_t qkvz_off,
    void* ab_buf, uint64_t ab_off,
    const LoadedTensor& conv_w,
    const LoadedTensor& a_log,
    const LoadedTensor& dt_bias,
    const LoadedTensor& norm_w,
    void* conv_state_buf, uint64_t conv_state_off,
    void* s_state_buf, uint64_t s_state_off,
    void* qkv_conv_scratch, uint64_t qkv_conv_off,
    void* core_out_scratch, uint64_t core_out_off,
    void* y_out_buf, uint64_t y_out_off,
    uint32_t M,
    float eps
) const {
    if (M == 0u) return;
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_encoder_raw;
    constexpr uint32_t CONV_DIM = 8192u, QKVZ_DIM = 12288u, NK = 16u, NV = 32u, HD = 128u;

    GdnConvArgs ca{M, CONV_DIM, QKVZ_DIM, 4u};
    [enc setComputePipelineState:as_pso(pso_.gdn_conv1d_silu)];
    [enc setBuffer:(__bridge id<MTLBuffer>)qkvz_buf offset:qkvz_off atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)conv_w.mtl_buffer_raw offset:conv_w.data_offset atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)conv_state_buf offset:conv_state_off atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)qkv_conv_scratch offset:qkv_conv_off atIndex:3];
    [enc setBytes:&ca length:sizeof(ca) atIndex:4];
    [enc dispatchThreads:MTLSizeMake(CONV_DIM, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    GdnStepArgs sa{M, NK, NV, HD, CONV_DIM, 64u, eps, 0u};
    [enc setComputePipelineState:as_pso((M >= 32u) ? pso_.gdn_delta_wy_prefill : pso_.gdn_delta_recurrent)];
    [enc setBuffer:(__bridge id<MTLBuffer>)qkv_conv_scratch offset:qkv_conv_off atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)ab_buf offset:ab_off atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)a_log.mtl_buffer_raw offset:a_log.data_offset atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)dt_bias.mtl_buffer_raw offset:dt_bias.data_offset atIndex:3];
    [enc setBuffer:(__bridge id<MTLBuffer>)s_state_buf offset:s_state_off atIndex:4];
    [enc setBuffer:(__bridge id<MTLBuffer>)core_out_scratch offset:core_out_off atIndex:5];
    [enc setBytes:&sa length:sizeof(sa) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(4, NV, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    GdnNormGateArgs nga{M, NV, HD, QKVZ_DIM, CONV_DIM, eps, 0u, 0u};
    [enc setComputePipelineState:as_pso(pso_.gdn_rmsnorm_gated)];
    [enc setBuffer:(__bridge id<MTLBuffer>)core_out_scratch offset:core_out_off atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)qkvz_buf offset:qkvz_off atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)norm_w.mtl_buffer_raw offset:norm_w.data_offset atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)y_out_buf offset:y_out_off atIndex:3];
    [enc setBytes:&nga length:sizeof(nga) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(NV, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

void KernelDispatcher::encode_gdn_delta_wy_prefill(
    void* mtl_encoder_raw,
    void* qkv_conv_buf, uint64_t qkv_conv_off,
    void* ab_buf, uint64_t ab_off,
    const LoadedTensor& a_log,
    const LoadedTensor& dt_bias,
    void* s_state_buf, uint64_t s_state_off,
    void* core_out_buf, uint64_t core_out_off,
    uint32_t M,
    float eps,
    uint32_t num_k_heads,
    uint32_t num_v_heads,
    uint32_t head_dim,
    uint32_t conv_dim,
    uint32_t ab_stride
) const {
    if (M == 0u) return;
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_encoder_raw;
    GdnStepArgs sa{M, num_k_heads, num_v_heads, head_dim, conv_dim, ab_stride, eps, 0u};
    [enc setComputePipelineState:as_pso(pso_.gdn_delta_wy_prefill)];
    [enc setBuffer:(__bridge id<MTLBuffer>)qkv_conv_buf offset:qkv_conv_off atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)ab_buf offset:ab_off atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)a_log.mtl_buffer_raw offset:a_log.data_offset atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)dt_bias.mtl_buffer_raw offset:dt_bias.data_offset atIndex:3];
    [enc setBuffer:(__bridge id<MTLBuffer>)s_state_buf offset:s_state_off atIndex:4];
    [enc setBuffer:(__bridge id<MTLBuffer>)core_out_buf offset:core_out_off atIndex:5];
    [enc setBytes:&sa length:sizeof(sa) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(4, num_v_heads, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

} // namespace hm
