#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "hm/kernels.hpp"

#include <stdexcept>

namespace hm {
namespace {

struct DenseArgs { uint32_t M, N, K, out_is_f32; };
struct MoeRouterArgs { uint32_t M, hidden, num_experts, has_shared_gate; };
struct MoeSortArgs { uint32_t M, num_experts, top_k, nax_thresh, hidden, inter, _p0, _p1; };
struct MoeExpertArgs { uint32_t hidden, inter, num_experts, nax_thresh; };
struct MoeGatherArgs { uint32_t M, hidden, top_k, add_shared; };
struct RmsNormArgs { uint32_t M, total_dim, group_size; float eps; uint32_t add_one; };
struct Bf16GemmArgs { uint32_t M, N, K, out_is_f32; };
struct HcArgs { uint32_t M, hidden, hc_count, hc_lowrank; };
struct GdnConvArgs { uint32_t M, conv_dim, src_stride, kernel_sz; };
struct GdnStepArgs { uint32_t M, num_k_heads, num_v_heads, head_dim, conv_dim, ab_stride; float eps; uint32_t _pad; };
struct GdnNormGateArgs { uint32_t M, num_v_heads, head_dim, z_stride, z_offset; float eps; uint32_t use_silu, _pad; };

inline id<MTLComputePipelineState> pso(const MetalContext& ctx, const char* name) {
    return (__bridge id<MTLComputePipelineState>)ctx.mtl_pipeline_raw(name);
}

} // namespace

KernelDispatcher::KernelDispatcher(const MetalContext& ctx) : ctx_(ctx) {}

void KernelDispatcher::encode_affine8_linear(
    void* mtl_encoder_raw,
    void* x_buf, uint64_t x_off,
    const LoadedTensor& weight,
    void* y_bf16_buf, uint64_t y_bf16_off,
    void* y_f32_buf, uint64_t y_f32_off,
    uint32_t M,
    bool out_is_f32,
    const PrefillScratchBuffers* scratch,
    bool fast_i8_prefill
) const {
    if (weight.entry->dtype != DType::AFFINE8_G64 || weight.entry->shape.size() != 2) {
        throw std::runtime_error("encode_affine8_linear requires 2D AFFINE8_G64 tensor: " + weight.entry->name);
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

    if (M <= 8u) {
        const char* kname = (M == 1u) ? "hm_affine8_gemv_m1"
                          : (M <= 4u) ? "hm_affine8_gemv_m4"
                                      : "hm_affine8_gemv_m8";
        [enc setComputePipelineState:pso(ctx_, kname)];
        [enc setBuffer:bX offset:x_off atIndex:0];
        [enc setBuffer:bW offset:weight.data_offset atIndex:1];
        [enc setBuffer:bW offset:weight.sb_offset atIndex:2];
        [enc setBuffer:bYbf offset:yb_off atIndex:3];
        [enc setBuffer:bYf offset:yf_off atIndex:4];
        [enc setBytes:&args length:sizeof(args) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((N + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }

    if (!scratch) {
        // Large-N matrix without dequant scratch (e.g. lm_head [248320, 2048] at M > 8):
        // slice in 8-token coalesced GEMV waves (540 GB/s, 12x faster than 32-barrier NAX loop!)
        [enc setComputePipelineState:pso(ctx_, "hm_affine8_gemv_m8")];
        for (uint32_t m0 = 0u; m0 < M; m0 += 8u) {
            const uint32_t mc = std::min<uint32_t>(8u, M - m0);
            DenseArgs sargs{mc, N, K, out_is_f32 ? 1u : 0u};
            const uint64_t sx_off = x_off + uint64_t(m0) * uint64_t(K) * 2ull;
            const uint64_t syb_off = y_bf16_buf ? (yb_off + uint64_t(m0) * uint64_t(N) * 2ull) : 0ull;
            const uint64_t syf_off = y_f32_buf ? (yf_off + uint64_t(m0) * uint64_t(N) * 4ull) : 0ull;
            [enc setBuffer:bX offset:sx_off atIndex:0];
            [enc setBuffer:bW offset:weight.data_offset atIndex:1];
            [enc setBuffer:bW offset:weight.sb_offset atIndex:2];
            [enc setBuffer:bYbf offset:syb_off atIndex:3];
            [enc setBuffer:bYf offset:syf_off atIndex:4];
            [enc setBytes:&sargs length:sizeof(sargs) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((N + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        return;
    }

    if (M < 16u) {
        // M in [9, 15]: two 8-token GEMV waves avoid dequant scratch overhead while staying at 540 GB/s
        [enc setComputePipelineState:pso(ctx_, "hm_affine8_gemv_m8")];
        for (uint32_t m0 = 0u; m0 < M; m0 += 8u) {
            const uint32_t mc = std::min<uint32_t>(8u, M - m0);
            DenseArgs sargs{mc, N, K, out_is_f32 ? 1u : 0u};
            const uint64_t sx_off = x_off + uint64_t(m0) * uint64_t(K) * 2ull;
            const uint64_t syb_off = y_bf16_buf ? (yb_off + uint64_t(m0) * uint64_t(N) * 2ull) : 0ull;
            const uint64_t syf_off = y_f32_buf ? (yf_off + uint64_t(m0) * uint64_t(N) * 4ull) : 0ull;
            [enc setBuffer:bX offset:sx_off atIndex:0];
            [enc setBuffer:bW offset:weight.data_offset atIndex:1];
            [enc setBuffer:bW offset:weight.sb_offset atIndex:2];
            [enc setBuffer:bYbf offset:syb_off atIndex:3];
            [enc setBuffer:bYf offset:syf_off atIndex:4];
            [enc setBytes:&sargs length:sizeof(sargs) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((N + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        return;
    }

    if (fast_i8_prefill && scratch->x_i8 && scratch->w_i8 && scratch->s_a && scratch->s_w) {
        id<MTLBuffer> bXi8 = (__bridge id<MTLBuffer>)scratch->x_i8;
        id<MTLBuffer> bWi8 = (__bridge id<MTLBuffer>)scratch->w_i8;
        id<MTLBuffer> bSa = (__bridge id<MTLBuffer>)scratch->s_a;
        id<MTLBuffer> bSw = (__bridge id<MTLBuffer>)scratch->s_w;

        [enc setComputePipelineState:pso(ctx_, "hm_quantize_rows_sym_i8")];
        [enc setBuffer:bX offset:x_off atIndex:0];
        [enc setBuffer:bXi8 offset:0 atIndex:1];
        [enc setBuffer:bSa offset:0 atIndex:2];
        [enc setBytes:&args length:sizeof(args) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:pso(ctx_, "hm_dequant_affine8_to_row_i8")];
        [enc setBuffer:bW offset:weight.data_offset atIndex:0];
        [enc setBuffer:bW offset:weight.sb_offset atIndex:1];
        [enc setBuffer:bWi8 offset:0 atIndex:2];
        [enc setBuffer:bSw offset:0 atIndex:3];
        [enc setBytes:&args length:sizeof(args) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:pso(ctx_, "hm_nax_i8_dynamic")];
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

    // Lossless full-K dynamic_extent BF16 NAX (~58+ TFLOPS)
    id<MTLBuffer> bWbf = (__bridge id<MTLBuffer>)scratch->w_bf16;
    const uint32_t ng = N * (K / 64u);
    [enc setComputePipelineState:pso(ctx_, "hm_dequant_affine8_g64")];
    [enc setBuffer:bW offset:weight.data_offset atIndex:0];
    [enc setBuffer:bW offset:weight.sb_offset atIndex:1];
    [enc setBuffer:bWbf offset:0 atIndex:2];
    [enc setBytes:&ng length:sizeof(ng) atIndex:3];
    [enc dispatchThreads:MTLSizeMake(((ng + 255u) / 256u) * 256u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    [enc setComputePipelineState:pso(ctx_, "hm_nax_bf16_dynamic")];
    [enc setBuffer:bX offset:x_off atIndex:0];
    [enc setBuffer:bWbf offset:0 atIndex:1];
    [enc setBuffer:bYbf offset:yb_off atIndex:2];
    [enc setBuffer:bYf offset:yf_off atIndex:3];
    [enc setBytes:&args length:sizeof(args) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (M + 63u) / 64u, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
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
    uint32_t nax_thresh
) const {
    const bool is_6b = (w_gate_up.entry->dtype == DType::AFFINE6_G64);
    const bool has_shared = (shared_out_buf != nullptr);

    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_encoder_raw;
    id<MTLBuffer> bX = (__bridge id<MTLBuffer>)x_buf;
    id<MTLBuffer> bW = (__bridge id<MTLBuffer>)w_gate_up.mtl_buffer_raw;
    id<MTLBuffer> bWgate = (__bridge id<MTLBuffer>)w_gate.mtl_buffer_raw;
    id<MTLBuffer> bWsg = (__bridge id<MTLBuffer>)w_shared_gate.mtl_buffer_raw;
    id<MTLBuffer> bWdn = (__bridge id<MTLBuffer>)w_down.mtl_buffer_raw;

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
    [enc setComputePipelineState:pso(ctx_, "hm_moe_router_logits")];
    [enc setBuffer:bX offset:x_off atIndex:0];
    [enc setBuffer:bWgate offset:w_gate.data_offset atIndex:1];
    [enc setBuffer:bWsg offset:w_shared_gate.data_offset atIndex:2];
    [enc setBuffer:bLogits offset:0 atIndex:3];
    [enc setBuffer:bSgOut offset:0 atIndex:4];
    [enc setBytes:&ra length:sizeof(ra) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake((num_experts + 15u) / 16u, M, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    // 2. Fused softmax + top-8 + dedup counting sort + indirect dispatch args
    MoeSortArgs sa{M, num_experts, 8u, nax_thresh, hidden, inter, 0u, 0u};
    [enc setComputePipelineState:pso(ctx_, "hm_moe_topk8_dedup_sort")];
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

    // 3. Fused gate+up+SiLU (GEMV + NAX via zero-idle indirect dispatch)
    MoeExpertArgs ea{hidden, inter, num_experts, nax_thresh};
    [enc setComputePipelineState:pso(ctx_, is_6b ? "hm_moe_gate_up_silu_affine6_gemv" : "hm_moe_gate_up_silu_affine8_gemv")];
    [enc setBuffer:bX offset:x_off atIndex:0];
    [enc setBuffer:bW offset:w_gate_up.data_offset atIndex:1];
    [enc setBuffer:bW offset:w_gate_up.sb_offset atIndex:2];
    [enc setBuffer:bOffsets offset:0 atIndex:3];
    [enc setBuffer:bSortedSlot offset:0 atIndex:4];
    [enc setBuffer:bActGemv offset:0 atIndex:5];
    [enc setBuffer:bMid offset:0 atIndex:6];
    [enc setBytes:&ea length:sizeof(ea) atIndex:7];
    [enc dispatchThreadgroupsWithIndirectBuffer:bIndirect indirectBufferOffset:0
                          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    if (M >= nax_thresh) {
        [enc setComputePipelineState:pso(ctx_, is_6b ? "hm_moe_gate_up_silu_affine6_nax_i8" : "hm_moe_gate_up_silu_affine8_nax_i8")];
        [enc setBuffer:bActNax offset:0 atIndex:5];
        [enc dispatchThreadgroupsWithIndirectBuffer:bIndirect indirectBufferOffset:6 * 4
                              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    // 4. Expert down_proj * routing_weight
    [enc setComputePipelineState:pso(ctx_, is_6b ? "hm_moe_down_affine6_gemv" : "hm_moe_down_affine8_gemv")];
    [enc setBuffer:bMid offset:0 atIndex:0];
    [enc setBuffer:bWdn offset:w_down.data_offset atIndex:1];
    [enc setBuffer:bWdn offset:w_down.sb_offset atIndex:2];
    [enc setBuffer:bOffsets offset:0 atIndex:3];
    [enc setBuffer:bSortedSlot offset:0 atIndex:4];
    [enc setBuffer:bSortedW offset:0 atIndex:5];
    [enc setBuffer:bActGemv offset:0 atIndex:6];
    [enc setBuffer:bSlotOut offset:0 atIndex:7];
    [enc setBytes:&ea length:sizeof(ea) atIndex:8];
    [enc dispatchThreadgroupsWithIndirectBuffer:bIndirect indirectBufferOffset:3 * 4
                          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    if (M >= nax_thresh) {
        [enc setComputePipelineState:pso(ctx_, is_6b ? "hm_moe_down_affine6_nax_i8" : "hm_moe_down_affine8_nax_i8")];
        [enc setBuffer:bActNax offset:0 atIndex:6];
        [enc dispatchThreadgroupsWithIndirectBuffer:bIndirect indirectBufferOffset:9 * 4
                              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    // 5. Deterministic gather + shared expert add
    MoeGatherArgs ga{M, hidden, 8u, has_shared ? 1u : 0u};
    id<MTLBuffer> bShOut = (__bridge id<MTLBuffer>)(has_shared ? shared_out_buf : y_out_buf);
    [enc setComputePipelineState:pso(ctx_, "hm_moe_gather_add_shared")];
    [enc setBuffer:bSlotOut offset:0 atIndex:0];
    [enc setBuffer:bShOut offset:(has_shared ? shared_out_off : 0) atIndex:1];
    [enc setBuffer:bSgOut offset:0 atIndex:2];
    [enc setBuffer:bY offset:y_out_off atIndex:3];
    [enc setBytes:&ga length:sizeof(ga) atIndex:4];
    [enc dispatchThreads:MTLSizeMake(hidden, M, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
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
    const uint32_t N = static_cast<uint32_t>(weight.entry->shape[0]);
    const uint32_t K = static_cast<uint32_t>(weight.entry->shape[1]);
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_encoder_raw;
    id<MTLBuffer> bX = (__bridge id<MTLBuffer>)x_buf;
    id<MTLBuffer> bW = (__bridge id<MTLBuffer>)weight.mtl_buffer_raw;
    id<MTLBuffer> bYbf = (__bridge id<MTLBuffer>)(y_bf16_buf ? y_bf16_buf : y_f32_buf);
    id<MTLBuffer> bYf = (__bridge id<MTLBuffer>)(y_f32_buf ? y_f32_buf : y_bf16_buf);
    Bf16GemmArgs args{M, N, K, out_is_f32 ? 1u : 0u};

    if (M <= 4u) {
        [enc setComputePipelineState:pso(ctx_, (M == 1u) ? "hm_bf16_gemv_m1" : "hm_bf16_gemv_m4")];
        [enc setBuffer:bX offset:x_off atIndex:0];
        [enc setBuffer:bW offset:weight.data_offset atIndex:1];
        [enc setBuffer:bYbf offset:(y_bf16_buf ? y_bf16_off : 0) atIndex:2];
        [enc setBuffer:bYf offset:(y_f32_buf ? y_f32_off : 0) atIndex:3];
        [enc setBytes:&args length:sizeof(args) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((N + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        const bool m16 = (M <= 32u);
        const uint32_t bm = m16 ? 16u : 64u;
        [enc setComputePipelineState:pso(ctx_, m16 ? "hm_bf16_nax_m16" : "hm_bf16_nax_m64")];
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
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_encoder_raw;
    RmsNormArgs args{M, total_dim, group_size, eps, add_one ? 1u : 0u};
    [enc setComputePipelineState:pso(ctx_, "hm_rmsnorm_bf16")];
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
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_encoder_raw;
    HcArgs hca{M, hidden, hc_count, hc_lowrank};
    uint32_t hi = has_inject ? 1u : 0u;
    [enc setComputePipelineState:pso(ctx_, "hm_hc_post_down_inject")];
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
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_encoder_raw;
    HcArgs hca{M, hidden, hc_count, 256u};
    [enc setComputePipelineState:pso(ctx_, "hm_hc_mix_streams")];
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
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_encoder_raw;
    HcArgs hca{M, hidden, hc_count, 256u};
    [enc setComputePipelineState:pso(ctx_, "hm_hc_inject_residual")];
    [enc setBuffer:(__bridge id<MTLBuffer>)h_streams_buf offset:h_off atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)block_out_buf offset:blk_off atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)inject_w_buf offset:iw_off atIndex:2];
    [enc setBytes:&hca length:sizeof(hca) atIndex:3];
    [enc dispatchThreads:MTLSizeMake(hidden, M, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
}

void KernelDispatcher::encode_swiglu_split(
    void* mtl_encoder_raw,
    void* gate_up_buf, uint64_t gate_up_off,
    void* out_buf, uint64_t out_off,
    uint32_t M,
    uint32_t inter
) const {
    struct SwigluArgs { uint32_t M, inter, _p0, _p1; };
    SwigluArgs args{M, inter, 0u, 0u};
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_encoder_raw;
    [enc setComputePipelineState:pso(ctx_, "hm_swiglu_split_bf16")];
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
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_encoder_raw;
    constexpr uint32_t CONV_DIM = 8192u, QKVZ_DIM = 12288u, NK = 16u, NV = 32u, HD = 128u;

    GdnConvArgs ca{M, CONV_DIM, QKVZ_DIM, 4u};
    [enc setComputePipelineState:pso(ctx_, "hm_gdn_conv1d_silu")];
    [enc setBuffer:(__bridge id<MTLBuffer>)qkvz_buf offset:qkvz_off atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)conv_w.mtl_buffer_raw offset:conv_w.data_offset atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)conv_state_buf offset:conv_state_off atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)qkv_conv_scratch offset:qkv_conv_off atIndex:3];
    [enc setBytes:&ca length:sizeof(ca) atIndex:4];
    [enc dispatchThreads:MTLSizeMake(CONV_DIM, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    GdnStepArgs sa{M, NK, NV, HD, CONV_DIM, 64u, eps, 0u};
    [enc setComputePipelineState:pso(ctx_, "hm_gdn_delta_recurrent")];
    [enc setBuffer:(__bridge id<MTLBuffer>)qkv_conv_scratch offset:qkv_conv_off atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)ab_buf offset:ab_off atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)a_log.mtl_buffer_raw offset:a_log.data_offset atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)dt_bias.mtl_buffer_raw offset:dt_bias.data_offset atIndex:3];
    [enc setBuffer:(__bridge id<MTLBuffer>)s_state_buf offset:s_state_off atIndex:4];
    [enc setBuffer:(__bridge id<MTLBuffer>)core_out_scratch offset:core_out_off atIndex:5];
    [enc setBytes:&sa length:sizeof(sa) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(4, NV, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    GdnNormGateArgs nga{M, NV, HD, QKVZ_DIM, CONV_DIM, eps, 0u, 0u};
    [enc setComputePipelineState:pso(ctx_, "hm_gdn_rmsnorm_gated")];
    [enc setBuffer:(__bridge id<MTLBuffer>)core_out_scratch offset:core_out_off atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)qkvz_buf offset:qkvz_off atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)norm_w.mtl_buffer_raw offset:norm_w.data_offset atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)y_out_buf offset:y_out_off atIndex:3];
    [enc setBytes:&nga length:sizeof(nga) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(NV, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

} // namespace hm
