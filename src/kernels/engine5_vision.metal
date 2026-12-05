#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "common.metal"

using namespace metal;
using namespace mpp::tensor_ops;

// ============================================================================
// Engine 5: Qwen4MoeVision 27-Layer BF16 Vision Tower (Metal 4.1 NAX)
//
// Kernels:
//   1. hm_vit_layernorm_bf16         : Exact FP32 LayerNorm (eps=1e-6) -> BF16
//   2. hm_vit_bf16_linear_bias_nax   : Metal 4.1 NAX 64x64 dynamic-K BF16 GEMM
//                                      + fused bias + optional GELU (tanh/exact)
//                                      + optional residual add
//   3. hm_vit_add_pos_embed          : Bilinear 4-tap learned pos_embed + add
//   4. hm_vit_qkv_rope               : QKV split [S,3,H,D] + FP32 2D axial RoPE
//                                      -> [H, S, D] BF16
//   5. hm_vit_full_attn              : NAX Flash-style bidirectional attention
//                                      per cu_seqlens segment (16 heads, D=72)
//   6. hm_vit_spatial_merge          : 2x2 spatial token merge [S,D] -> [S/4,4D]
// ============================================================================

// Fast, accurate FP32 erf(x) (Abramowitz & Stegun 7.1.26, max abs err < 1.5e-7)
inline float hm_vit_erf(float x) {
    float ax = fabs(x);
    if (ax >= 6.0f) return (x < 0.0f) ? -1.0f : 1.0f;
    float t = 1.0f / fma(0.3275911f, ax, 1.0f);
    float poly = fma(1.061405429f, t, -1.453152027f);
    poly = fma(poly, t, 1.421413741f);
    poly = fma(poly, t, -0.284496736f);
    poly = fma(poly, t, 0.254829592f);
    float y = 1.0f - poly * t * exp(-ax * ax);
    return (x < 0.0f) ? -y : y;
}

// PyTorch F.gelu(x, approximate="tanh"):
// 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
inline float hm_vit_gelu_tanh(float x) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    float inner = kSqrt2OverPi * fma(0.044715f, x * x * x, x);
    float t = tanh(clamp(inner, -15.0f, 15.0f));
    return 0.5f * x * (1.0f + t);
}

// PyTorch nn.GELU() (exact): 0.5 * x * (1 + erf(x / sqrt(2)))
inline float hm_vit_gelu_exact(float x) {
    constexpr float kInvSqrt2 = 0.7071067811865475f;
    return 0.5f * x * (1.0f + hm_vit_erf(x * kInvSqrt2));
}

// ----------------------------------------------------------------------------
// 1. Exact FP32 LayerNorm: (x - mean) * rsqrt(var + eps) * w + b -> BF16
//    Grid: (S, 1, 1), TG: (128, 1, 1) (4 simdgroups)
// ----------------------------------------------------------------------------
struct VitLayerNormArgs {
    uint S;
    uint D;
    float eps;
    uint _pad;
};

template <typename InputT>
inline void vit_layernorm_impl(
    const device InputT* X,
    const device bfloat* W,
    const device bfloat* B,
    device bfloat* Y,
    constant VitLayerNormArgs& a,
    threadgroup float* sg_buf,
    uint tgid,
    uint tid,
    uint sgid,
    uint lane
) {
    const uint s = tgid;
    if (s >= a.S) return;

    const uint D = a.D;
    const device InputT* x_row = X + size_t(s) * size_t(D);
    device bfloat* y_row = Y + size_t(s) * size_t(D);

    if (D <= 2048u) {
        // Register-cached single-read path (for D=1152: 9 floats/thread)
        float regs[16];
        uint count = 0u;
        float sum = 0.0f;
        for (uint i = tid; i < D; i += 128u) {
            float v = float(x_row[i]);
            regs[count++] = v;
            sum += v;
        }

        float sg_s = simd_sum(sum);
        if (lane == 0u) sg_buf[sgid] = sg_s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float mean = (sg_buf[0] + sg_buf[1] + sg_buf[2] + sg_buf[3]) / float(D);

        float var_sum = 0.0f;
        for (uint c = 0u; c < count; ++c) {
            float diff = regs[c] - mean;
            var_sum = fma(diff, diff, var_sum);
        }

        float sg_v = simd_sum(var_sum);
        if (lane == 0u) sg_buf[4u + sgid] = sg_v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_std = rsqrt((sg_buf[4] + sg_buf[5] + sg_buf[6] + sg_buf[7]) / float(D) + a.eps);

        for (uint c = 0u, i = tid; c < count; ++c, i += 128u) {
            float norm = (regs[c] - mean) * inv_std;
            y_row[i] = bfloat(fma(norm, float(W[i]), float(B[i])));
        }
    } else {
        // General fallback for arbitrary large D (e.g. 4608)
        float sum = 0.0f;
        for (uint i = tid; i < D; i += 128u) sum += float(x_row[i]);
        float sg_s = simd_sum(sum);
        if (lane == 0u) sg_buf[sgid] = sg_s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float mean = (sg_buf[0] + sg_buf[1] + sg_buf[2] + sg_buf[3]) / float(D);

        float var_sum = 0.0f;
        for (uint i = tid; i < D; i += 128u) {
            float diff = float(x_row[i]) - mean;
            var_sum = fma(diff, diff, var_sum);
        }
        float sg_v = simd_sum(var_sum);
        if (lane == 0u) sg_buf[4u + sgid] = sg_v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_std = rsqrt((sg_buf[4] + sg_buf[5] + sg_buf[6] + sg_buf[7]) / float(D) + a.eps);

        for (uint i = tid; i < D; i += 128u) {
            float norm = (float(x_row[i]) - mean) * inv_std;
            y_row[i] = bfloat(fma(norm, float(W[i]), float(B[i])));
        }
    }
}

kernel void hm_vit_layernorm_bf16(
    const device bfloat* X [[buffer(0)]],
    const device bfloat* W [[buffer(1)]],
    const device bfloat* B [[buffer(2)]],
    device bfloat* Y [[buffer(3)]],
    constant VitLayerNormArgs& a [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sg_buf[8];
    vit_layernorm_impl<bfloat>(X, W, B, Y, a, sg_buf, tgid, tid, sgid, lane);
}

// High-precision FP32 residual stream input -> exact FP32 LayerNorm -> BF16 output
kernel void hm_vit_layernorm_f32_to_bf16(
    const device float* X [[buffer(0)]],
    const device bfloat* W [[buffer(1)]],
    const device bfloat* B [[buffer(2)]],
    device bfloat* Y [[buffer(3)]],
    constant VitLayerNormArgs& a [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sg_buf[8];
    vit_layernorm_impl<float>(X, W, B, Y, a, sg_buf, tgid, tid, sgid, lane);
}

// ----------------------------------------------------------------------------
// 2. Metal 4.1 NAX BF16 x BF16 -> FP32 + fused bias + optional GELU + residual
//    Y[M, N] = act(X[M, K] @ W[N, K]^T + Bias[N]) + (has_residual ? Residual[M, N] : 0)
//    Grid: ((N + 63) / 64, (M + 63) / 64, 1), TG: (128, 1, 1) (4 simdgroups)
// ----------------------------------------------------------------------------
struct VitLinearArgs {
    uint M;
    uint N;
    uint K;
    uint act_type;     // 0=none, 1=gelu_pytorch_tanh, 2=gelu_exact
    uint has_bias;     // 0 or 1
    uint has_residual; // 0 or 1
    uint _pad0;
    uint _pad1;
};

template <typename OutT>
inline void vit_bf16_linear_bias_nax_impl(
    device bfloat* X,
    device bfloat* W,
    const device bfloat* Bias,
    const device OutT* Residual,
    device OutT* Y,
    constant VitLinearArgs& a,
    threadgroup float* bias_smem,
    uint2 tgid,
    uint tid
) {
    constexpr int BM = 64;
    constexpr int BN = 64;
    const int M = int(a.M);
    const int N = int(a.N);
    const int K = int(a.K);
    const int m0 = int(tgid.y) * BM;
    const int n0 = int(tgid.x) * BN;

    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA(X, dextents<int32_t, 2>(K, M));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tB(W, dextents<int32_t, 2>(K, N));

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, static_cast<int>(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto mA = tA.slice(0, m0);
    auto mB = tB.slice(0, n0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    op.run(mA, mB, acc);

    if (a.has_bias != 0u) {
        if (tid < 64u) {
            const int n = n0 + int(tid);
            bias_smem[tid] = (n < N) ? float(Bias[n]) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            const int ln = int(idx[0]);
            const int lm = int(idx[1]);
            const int n = n0 + ln;
            const int m = m0 + lm;
            if (m < M && n < N) {
                float v = acc[i];
                if (a.has_bias != 0u) {
                    v += bias_smem[ln];
                }
                if (a.act_type == 1u) {
                    v = hm_vit_gelu_tanh(v);
                } else if (a.act_type == 2u) {
                    v = hm_vit_gelu_exact(v);
                }
                const size_t out_idx = size_t(m) * size_t(N) + size_t(n);
                if (a.has_residual != 0u) {
                    v = float(Residual[out_idx]) + v;
                }
                Y[out_idx] = OutT(v);
            }
        }
    }
}

kernel void hm_vit_bf16_linear_bias_nax(
    device bfloat* X [[buffer(0)]],
    device bfloat* W [[buffer(1)]],
    const device bfloat* Bias [[buffer(2)]],
    const device bfloat* Residual [[buffer(3)]],
    device bfloat* Y [[buffer(4)]],
    constant VitLinearArgs& a [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float bias_smem[64];
    vit_bf16_linear_bias_nax_impl<bfloat>(X, W, Bias, Residual, Y, a, bias_smem, tgid, tid);
}

// High-precision FP32 residual stream variant (eliminates 54x BF16 residual rounding across 27L)
kernel void hm_vit_bf16_linear_bias_nax_f32out(
    device bfloat* X [[buffer(0)]],
    device bfloat* W [[buffer(1)]],
    const device bfloat* Bias [[buffer(2)]],
    const device float* Residual [[buffer(3)]],
    device float* Y [[buffer(4)]],
    constant VitLinearArgs& a [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float bias_smem[64];
    vit_bf16_linear_bias_nax_impl<float>(X, W, Bias, Residual, Y, a, bias_smem, tgid, tid);
}

// ----------------------------------------------------------------------------
// 3. Bilinear 4-tap learned position embedding addition
//    H[s, d] += sum_{k=0..3} PosEmbed[idx[s][k], d] * w[s][k]
//    Grid: ((D + 127) / 128, S, 1), TG: (128, 1, 1)
// ----------------------------------------------------------------------------
struct VitPosEmbedArgs {
    uint S;
    uint D;
    uint _p0;
    uint _p1;
};

template <typename HiddenT>
inline void vit_add_pos_embed_impl(
    device HiddenT* H,
    const device bfloat* PosEmbed,
    const device uint4* InterpIndices,
    const device float4* InterpWeights,
    constant VitPosEmbedArgs& a,
    uint2 gid
) {
    const uint d = gid.x;
    const uint s = gid.y;
    if (d >= a.D || s >= a.S) return;

    const uint4 idx = InterpIndices[s];
    const float4 w = InterpWeights[s];
    const size_t D = size_t(a.D);

    float pe = float(PosEmbed[size_t(idx.x) * D + d]) * w.x;
    pe = fma(float(PosEmbed[size_t(idx.y) * D + d]), w.y, pe);
    pe = fma(float(PosEmbed[size_t(idx.z) * D + d]), w.z, pe);
    pe = fma(float(PosEmbed[size_t(idx.w) * D + d]), w.w, pe);

    const size_t h_idx = size_t(s) * D + d;
    H[h_idx] = HiddenT(float(H[h_idx]) + pe);
}

kernel void hm_vit_add_pos_embed(
    device bfloat* H [[buffer(0)]],
    const device bfloat* PosEmbed [[buffer(1)]],
    const device uint4* InterpIndices [[buffer(2)]],
    const device float4* InterpWeights [[buffer(3)]],
    constant VitPosEmbedArgs& a [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    vit_add_pos_embed_impl<bfloat>(H, PosEmbed, InterpIndices, InterpWeights, a, gid);
}

kernel void hm_vit_add_pos_embed_f32(
    device float* H [[buffer(0)]],
    const device bfloat* PosEmbed [[buffer(1)]],
    const device uint4* InterpIndices [[buffer(2)]],
    const device float4* InterpWeights [[buffer(3)]],
    constant VitPosEmbedArgs& a [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    vit_add_pos_embed_impl<float>(H, PosEmbed, InterpIndices, InterpWeights, a, gid);
}

// ----------------------------------------------------------------------------
// 4. QKV Split + FP32 2D Axial Vision RoPE -> [num_heads, S, head_dim] BF16
//    QKV input is [S, 3, num_heads, head_dim] (matching Qwen4MoeVisionAttention)
//    Cos, Sin are [S, head_dim] float32 (recomposed [h_freqs, w_freqs, h_freqs, w_freqs])
//    Grid: ((num_heads * (head_dim / 2) + 127) / 128, S, 1), TG: (128, 1, 1)
// ----------------------------------------------------------------------------
struct VitQkvRopeArgs {
    uint S;
    uint num_heads;
    uint head_dim;
    uint _pad;
};

kernel void hm_vit_qkv_rope(
    const device bfloat* QKV [[buffer(0)]],
    const device float* Cos [[buffer(1)]],
    const device float* Sin [[buffer(2)]],
    device bfloat* Q [[buffer(3)]],
    device bfloat* K [[buffer(4)]],
    device bfloat* V [[buffer(5)]],
    constant VitQkvRopeArgs& a [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint half_dim = a.head_dim >> 1u;
    const uint total_pairs = a.num_heads * half_dim;
    const uint pair_idx = gid.x;
    const uint s = gid.y;
    if (pair_idx >= total_pairs || s >= a.S) return;

    const uint h = pair_idx / half_dim;
    const uint d = pair_idx - h * half_dim;
    const uint hidden = a.num_heads * a.head_dim;

    const size_t qkv_base = size_t(s) * size_t(3u * hidden) + size_t(h) * size_t(a.head_dim);
    const size_t q_in = qkv_base;
    const size_t k_in = qkv_base + hidden;
    const size_t v_in = qkv_base + 2u * hidden;

    const float q0 = float(QKV[q_in + d]);
    const float q1 = float(QKV[q_in + d + half_dim]);
    const float k0 = float(QKV[k_in + d]);
    const float k1 = float(QKV[k_in + d + half_dim]);

    const size_t cs_base = size_t(s) * size_t(a.head_dim);
    const float c0 = Cos[cs_base + d];
    const float s0 = Sin[cs_base + d];
    const float c1 = Cos[cs_base + d + half_dim];
    const float s1 = Sin[cs_base + d + half_dim];

    // rotate_half(x) = (-x_hi, x_lo) -> x_rot = x * cos + rotate_half(x) * sin
    const float rq0 = fma(q0, c0, -q1 * s0);
    const float rq1 = fma(q1, c1,  q0 * s1);
    const float rk0 = fma(k0, c0, -k1 * s0);
    const float rk1 = fma(k1, c1,  k0 * s1);

    const size_t out_base = (size_t(h) * size_t(a.S) + size_t(s)) * size_t(a.head_dim);
    Q[out_base + d]            = bfloat(rq0);
    Q[out_base + d + half_dim] = bfloat(rq1);
    K[out_base + d]            = bfloat(rk0);
    K[out_base + d + half_dim] = bfloat(rk1);
    V[out_base + d]            = QKV[v_in + d];
    V[out_base + d + half_dim] = QKV[v_in + d + half_dim];
}

// ----------------------------------------------------------------------------
// 5. Metal 4.1 NAX Flash-Style Bidirectional Vision Attention
//    Supports variable-length multi-image segments via cu_seqlens (is_causal=false).
//    Specialized for Qwen4MoeVision: head_dim = 72 (9 x 8), 16 heads, scale = 1/sqrt(72).
//    Uses hardware NAX for BOTH Q @ K^T (32x64) and P @ V (32x72) with register-resident
//    FP32 O accumulator and exact FP32 online softmax!
//    Grid: (max_q_blocks, num_heads, num_segments), TG: (128, 1, 1) (4 simdgroups)
// ----------------------------------------------------------------------------
struct VitAttnArgs {
    uint total_S;
    uint num_heads;
    uint head_dim;
    uint num_segments;
    float scale;
    uint _p0;
    uint _p1;
    uint _p2;
};

// Disjoint-lifetime TG-SRAM union: 16,384 B exact (down from 24,960 B -> 2x occupancy on M5 Max!)
//   Phase 1 (QK^T + softmax read): S[32 * 128] float          (16,384 B)
//   Phase 2 (PV + O rescale):      P[32 * 128] bfloat (8,192 B) + row_scale[32] float (128 B)
//   Phase 3 (final normalize):     row_l[32] float            (128 B)
struct VitAttnPVSmem {
    bfloat P[32 * 128];
    float row_scale[32];
};

union VitAttnSmem {
    float S[32 * 128];
    VitAttnPVSmem pv;
    float row_l[32];
};

kernel void hm_vit_full_attn(
    device bfloat* Q [[buffer(0)]],
    device bfloat* K [[buffer(1)]],
    device bfloat* V [[buffer(2)]],
    const device uint* CuSeqlens [[buffer(3)]],
    device bfloat* Out [[buffer(4)]],
    constant VitAttnArgs& a [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    (void)tid;
    constexpr int BQ = 32;
    constexpr int BK = 128;
    constexpr int HD = 72;
    constexpr float kLog2E = 1.4426950408889634f;

    const uint seg_idx = tgid.z;
    const uint head = tgid.y;
    if (seg_idx >= a.num_segments || head >= a.num_heads) return;

    const uint seg_start = CuSeqlens[seg_idx];
    const uint seg_end = CuSeqlens[seg_idx + 1u];
    const int seg_len = int(seg_end - seg_start);
    const int q0 = int(tgid.x) * BQ;
    if (q0 >= seg_len) return;

    const size_t head_base = (size_t(head) * size_t(a.total_S) + size_t(seg_start)) * size_t(HD);
    device bfloat* Q_seg = Q + head_base;
    device bfloat* K_seg = K + head_base;
    device bfloat* V_seg = V + head_base;

    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tQ(Q_seg, dextents<int32_t, 2>(HD, seg_len));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tK(K_seg, dextents<int32_t, 2>(HD, seg_len));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tV(V_seg, dextents<int32_t, 2>(HD, seg_len));

    // 16.0 KiB aliased TG-SRAM + register-resident row_m/row_l & O_acc
    threadgroup VitAttnSmem smem;
    threadgroup float* S_smem = smem.S;
    threadgroup bfloat* P_smem = smem.pv.P;

    float row_m_reg[8];
    float row_l_reg[8];
    #pragma unroll
    for (int rr = 0; rr < 8; ++rr) {
        row_m_reg[rr] = -INFINITY;
        row_l_reg[rr] = 0.0f;
    }

    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tS(S_smem, dextents<int32_t, 2>(BK, BQ));
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tP(P_smem, dextents<int32_t, 2>(BK, BQ));

    constexpr auto desc_qk = matmul2d_descriptor(
        BQ, BK, static_cast<int>(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc_qk, execution_simdgroups<4>> op_qk;

    constexpr auto desc_pv = matmul2d_descriptor(
        BQ, HD, BK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_pv, execution_simdgroups<4>> op_pv;

    auto mQ = tQ.slice(0, q0);
    auto mV0 = tV.slice(0, 0);
    auto O_acc = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(mV0), float>();
    #pragma unroll
    for (uint16_t i = 0; i < O_acc.get_capacity(); ++i) {
        if (O_acc.is_valid_element(i)) O_acc[i] = 0.0f;
    }

    const float scale_log2e = a.scale * kLog2E;

    for (int k0 = 0; k0 < seg_len; k0 += BK) {
        // 1. Hardware NAX: S_smem[32, 128] = Q_tile[32, 72] @ K_tile[128, 72]^T
        auto mK = tK.slice(0, k0);
        op_qk.run(mQ, mK, tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2a. Exact FP32 online softmax (reads ONLY S_smem into registers, zero writes to smem!)
        //     4 simdgroups, 8 rows / simdgroup, 4 cols / lane
        const int col0 = k0 + int(lane);
        const int col1 = col0 + 32;
        const int col2 = col0 + 64;
        const int col3 = col0 + 96;
        const bool v0 = (col0 < seg_len);
        const bool v1 = (col1 < seg_len);
        const bool v2 = (col2 < seg_len);
        const bool v3 = (col3 < seg_len);

        bfloat p_reg[8][4];
        float alpha_reg[8];
        #pragma unroll
        for (int rr = 0; rr < 8; ++rr) {
            const int r = int(sgid) * 8 + rr;
            const int base = r * BK;
            const float s0 = v0 ? (S_smem[base + int(lane)]      * scale_log2e) : -INFINITY;
            const float s1 = v1 ? (S_smem[base + int(lane) + 32] * scale_log2e) : -INFINITY;
            const float s2 = v2 ? (S_smem[base + int(lane) + 64] * scale_log2e) : -INFINITY;
            const float s3 = v3 ? (S_smem[base + int(lane) + 96] * scale_log2e) : -INFINITY;

            const float m_tile = simd_max(fmax(fmax(s0, s1), fmax(s2, s3)));
            const float m_old = row_m_reg[rr];
            const float m_new = fmax(m_old, m_tile);
            const float alpha = (m_old == -INFINITY) ? 0.0f : exp2(m_old - m_new);

            const float p0 = v0 ? exp2(s0 - m_new) : 0.0f;
            const float p1 = v1 ? exp2(s1 - m_new) : 0.0f;
            const float p2 = v2 ? exp2(s2 - m_new) : 0.0f;
            const float p3 = v3 ? exp2(s3 - m_new) : 0.0f;
            const float l_tile = simd_sum((p0 + p1) + (p2 + p3));

            p_reg[rr][0] = bfloat(p0);
            p_reg[rr][1] = bfloat(p1);
            p_reg[rr][2] = bfloat(p2);
            p_reg[rr][3] = bfloat(p3);
            alpha_reg[rr] = alpha;
            row_m_reg[rr] = m_new;
            row_l_reg[rr] = fma(row_l_reg[rr], alpha, l_tile);
        }
        // All simdgroups have finished reading S_smem; safe to overwrite aliased P_smem + row_scale
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2b. Materialize P_smem [0..8191 B] and row_scale [8192..8319 B]
        #pragma unroll
        for (int rr = 0; rr < 8; ++rr) {
            const int r = int(sgid) * 8 + rr;
            const int base = r * BK;
            P_smem[base + int(lane)]      = p_reg[rr][0];
            P_smem[base + int(lane) + 32] = p_reg[rr][1];
            P_smem[base + int(lane) + 64] = p_reg[rr][2];
            P_smem[base + int(lane) + 96] = p_reg[rr][3];
            if (lane == 0u) {
                smem.pv.row_scale[r] = alpha_reg[rr];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Rescale register-resident O_acc and accumulate P_tile @ V_tile via NAX
        if (k0 > 0) {
            #pragma unroll
            for (uint16_t i = 0; i < O_acc.get_capacity(); ++i) {
                if (O_acc.is_valid_element(i)) {
                    auto idx = O_acc.get_multidimensional_index(i);
                    O_acc[i] *= smem.pv.row_scale[uint(idx[1])];
                }
            }
        }

        auto mV = tV.slice(0, k0);
        op_pv.run(tP, mV, O_acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 4. Publish final row_l into aliased TG-SRAM, normalize and write Out[seg_start + q, head * 72 + d]
    if (lane == 0u) {
        #pragma unroll
        for (int rr = 0; rr < 8; ++rr) {
            smem.row_l[int(sgid) * 8 + rr] = row_l_reg[rr];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const size_t hidden = size_t(a.num_heads) * size_t(HD);
    #pragma unroll
    for (uint16_t i = 0; i < O_acc.get_capacity(); ++i) {
        if (O_acc.is_valid_element(i)) {
            auto idx = O_acc.get_multidimensional_index(i);
            const int d = int(idx[0]);
            const int q_local = int(idx[1]);
            const int q_seg = q0 + q_local;
            if (q_seg < seg_len && d < HD) {
                const float inv_l = 1.0f / smem.row_l[q_local];
                const size_t out_idx = size_t(seg_start + uint(q_seg)) * hidden + size_t(head) * size_t(HD) + size_t(d);
                Out[out_idx] = bfloat(O_acc[i] * inv_l);
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 6. Spatial Merge: packs `merge_unit` (=4) consecutive normalized tokens
//    from X[num_merged * merge_unit, D] into Y[num_merged, merge_unit * D] BF16.
//    Grid: ((merged_dim / 8 + 127) / 128, num_merged, 1) when D%8==0, else scalar
// ----------------------------------------------------------------------------
struct VitMergeArgs {
    uint num_merged;
    uint D;
    uint merge_unit;
    uint _pad;
};

kernel void hm_vit_spatial_merge(
    const device bfloat* X [[buffer(0)]],
    device bfloat* Y [[buffer(1)]],
    constant VitMergeArgs& a [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint m = gid.y;
    const uint merged_dim = a.merge_unit * a.D;
    if (m >= a.num_merged) return;

    if ((merged_dim & 7u) == 0u) {
        const uint vec_dim = merged_dim >> 3u;
        const uint v = gid.x;
        if (v >= vec_dim) return;
        const device uint4* src4 = (const device uint4*)(X + size_t(m) * size_t(merged_dim));
        device uint4* dst4 = (device uint4*)(Y + size_t(m) * size_t(merged_dim));
        dst4[v] = src4[v];
    } else {
        const uint c = gid.x;
        if (c >= merged_dim) return;
        const size_t idx = size_t(m) * size_t(merged_dim) + size_t(c);
        Y[idx] = X[idx];
    }
}
