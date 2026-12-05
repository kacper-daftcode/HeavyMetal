#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "common.metal"

using namespace metal;
using namespace mpp::tensor_ops;

// ============================================================================
// Engine 3: Exact BF16 Micro-Linears (199 layers), 4-Stream Hyper-Connection,
//           Qwen4 RMSNorm, and Gated DeltaNet (GDN) Linear Attention
// ============================================================================

inline float hm_e3_silu(float x) { return x / (1.0f + exp(-x)); }
inline float hm_e3_sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }
inline float hm_e3_softplus(float x) {
    return (x > 20.0f) ? x : log(1.0f + exp(x));
}

// ----------------------------------------------------------------------------
// 1. Qwen4MoeTextRMSNorm (supports group_size, e.g. hc_norm: 4 groups x 2048)
//    Formula: out = (x * rsqrt(mean(x^2) + eps)) * ((add_one ? 1.0f : 0.0f) + w)
//    Grid: (num_groups, M, 1), TG: (128, 1, 1) (4 simdgroups per group)
// ----------------------------------------------------------------------------
struct RmsNormArgs {
    uint M;
    uint total_dim;   // e.g. 8192 for hc_norm, 2048 for standard
    uint group_size;  // e.g. 2048 for hc_norm, 256 for q/k_norm
    float eps;
    uint add_one;     // 1 for Qwen4MoeTextRMSNorm (1.0 + weight), 0 otherwise
};

kernel void hm_rmsnorm_bf16(
    const device bfloat* X [[buffer(0)]],
    const device bfloat* W [[buffer(1)]],
    device bfloat* Y [[buffer(2)]],
    constant RmsNormArgs& a [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint g = tgid.x;
    const uint m = tgid.y;
    const uint num_groups = a.total_dim / a.group_size;
    if (g >= num_groups || m >= a.M) return;

    const uint g_off = g * a.group_size;
    const device bfloat* x_ptr = X + size_t(m) * size_t(a.total_dim) + g_off;
    const device bfloat* w_ptr = W + g_off;
    device bfloat* y_ptr = Y + size_t(m) * size_t(a.total_dim) + g_off;

    float sum_sq = 0.0f;
    // Coalesced float accumulation (8 bfloat per uint4 if aligned, else scalar)
    if ((a.group_size & 7u) == 0u) {
        const uint n_vec = a.group_size >> 3u;
        const device uint4* x4 = (const device uint4*)x_ptr;
        for (uint i = tid; i < n_vec; i += 128u) {
            uint4 v = x4[i];
            bfloat2 b0 = as_type<bfloat2>(v.x), b1 = as_type<bfloat2>(v.y);
            bfloat2 b2 = as_type<bfloat2>(v.z), b3 = as_type<bfloat2>(v.w);
            float f0 = float(b0.x), f1 = float(b0.y);
            float f2 = float(b1.x), f3 = float(b1.y);
            float f4 = float(b2.x), f5 = float(b2.y);
            float f6 = float(b3.x), f7 = float(b3.y);
            sum_sq = fma(f0, f0, fma(f1, f1, sum_sq));
            sum_sq = fma(f2, f2, fma(f3, f3, sum_sq));
            sum_sq = fma(f4, f4, fma(f5, f5, sum_sq));
            sum_sq = fma(f6, f6, fma(f7, f7, sum_sq));
        }
    } else {
        for (uint i = tid; i < a.group_size; i += 128u) {
            float f = float(x_ptr[i]);
            sum_sq = fma(f, f, sum_sq);
        }
    }

    threadgroup float sg_sums[4];
    float sg_s = simd_sum(sum_sq);
    if (lane == 0u) sg_sums[sgid] = sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total_sq = sg_sums[0] + sg_sums[1] + sg_sums[2] + sg_sums[3];
    float inv_rms = rsqrt(total_sq / float(a.group_size) + a.eps);
    float bias = (a.add_one != 0u) ? 1.0f : 0.0f;

    for (uint i = tid; i < a.group_size; i += 128u) {
        float val = float(x_ptr[i]) * inv_rms * (bias + float(w_ptr[i]));
        y_ptr[i] = bfloat(val);
    }
}

// ----------------------------------------------------------------------------
// 2. Exact BF16 Micro-Linear GEMV (M = 1..4) & Metal 4.1 NAX (M >= 5)
//    Covers all 199 BF16 micro-linears: input_mix_down_inject [260, 8192],
//    input_mix_weight_up [8192, 256], in_proj_ab [64, 2048], etc.
// ----------------------------------------------------------------------------
struct Bf16GemmArgs {
    uint M;
    uint N;
    uint K;
    uint out_is_f32;
};

template <uint M_MAX>
inline void bf16_gemv_impl(
    const device bfloat* X,
    const device bfloat* W,
    device bfloat* Y_bf16,
    device float* Y_f32,
    constant Bf16GemmArgs& a,
    uint tgid,
    uint sgid,
    uint lane
) {
    const uint row = tgid * 4u + sgid;
    if (row >= a.N) return;

    const uint K = a.K;
    const device uint4* w4 = (const device uint4*)(W + size_t(row) * size_t(K));
    const uint k_vec = K >> 3u; // 8 bfloat per uint4

    float acc[M_MAX];
    #pragma unroll
    for (uint m = 0u; m < M_MAX; ++m) acc[m] = 0.0f;

    for (uint kv = lane; kv < k_vec; kv += 32u) {
        const uint4 wv = w4[kv];
        const bfloat2 w0 = as_type<bfloat2>(wv.x);
        const bfloat2 w1 = as_type<bfloat2>(wv.y);
        const bfloat2 w2 = as_type<bfloat2>(wv.z);
        const bfloat2 w3 = as_type<bfloat2>(wv.w);

        #pragma unroll
        for (uint m = 0u; m < M_MAX; ++m) {
            if (m < a.M) {
                const device uint4* x4 = (const device uint4*)(X + size_t(m) * size_t(K));
                const uint4 xv = x4[kv];
                const bfloat2 x0 = as_type<bfloat2>(xv.x);
                const bfloat2 x1 = as_type<bfloat2>(xv.y);
                const bfloat2 x2 = as_type<bfloat2>(xv.z);
                const bfloat2 x3 = as_type<bfloat2>(xv.w);
                float s = fma(float(x0.x), float(w0.x), fma(float(x0.y), float(w0.y), 0.0f));
                s = fma(float(x1.x), float(w1.x), fma(float(x1.y), float(w1.y), s));
                s = fma(float(x2.x), float(w2.x), fma(float(x2.y), float(w2.y), s));
                s = fma(float(x3.x), float(w3.x), fma(float(x3.y), float(w3.y), s));
                acc[m] += s;
            }
        }
    }

    #pragma unroll
    for (uint m = 0u; m < M_MAX; ++m) {
        if (m < a.M) {
            float sum = simd_sum(acc[m]);
            if (lane == 0u) {
                const size_t idx = size_t(m) * size_t(a.N) + size_t(row);
                if (a.out_is_f32 != 0u) Y_f32[idx] = sum;
                else Y_bf16[idx] = bfloat(sum);
            }
        }
    }
}

kernel void hm_bf16_gemv_m1(
    const device bfloat* X [[buffer(0)]],
    const device bfloat* W [[buffer(1)]],
    device bfloat* Y_bf16 [[buffer(2)]],
    device float* Y_f32 [[buffer(3)]],
    constant Bf16GemmArgs& a [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    bf16_gemv_impl<1u>(X, W, Y_bf16, Y_f32, a, tgid, sgid, lane);
}

kernel void hm_bf16_gemv_m4(
    const device bfloat* X [[buffer(0)]],
    const device bfloat* W [[buffer(1)]],
    device bfloat* Y_bf16 [[buffer(2)]],
    device float* Y_f32 [[buffer(3)]],
    constant Bf16GemmArgs& a [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    bf16_gemv_impl<4u>(X, W, Y_bf16, Y_f32, a, tgid, sgid, lane);
}

// Metal 4.1 NAX BF16 x BF16 -> f32/bf16 (BM=16, BN=64 for small M; BM=64, BN=64 for prefill)
template <int BM, int BN>
inline void bf16_nax_impl(
    device bfloat* X,
    device bfloat* W,
    device bfloat* Y_bf16,
    device float* Y_f32,
    constant Bf16GemmArgs& a,
    uint2 tgid
) {
    const int M = int(a.M), N = int(a.N), K = int(a.K);
    const int m0 = int(tgid.y) * BM;
    const int n0 = int(tgid.x) * BN;

    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA(X, dextents<int32_t, 2>(K, M));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tB(W, dextents<int32_t, 2>(K, N));

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, static_cast<int>(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto mA = tA.slice(0, m0);
    auto mB = tB.slice(0, n0);

    if (a.out_is_f32 != 0u) {
        tensor<device float, dextents<int32_t, 2>, tensor_inline> tC(Y_f32, dextents<int32_t, 2>(N, M));
        auto mC = tC.slice(n0, m0);
        op.run(mA, mB, mC);
    } else {
        auto acc = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
        op.run(mA, mB, acc);
        #pragma unroll
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) {
                auto idx = acc.get_multidimensional_index(i);
                const int n = n0 + int(idx[0]);
                const int m = m0 + int(idx[1]);
                if (m < M && n < N) {
                    Y_bf16[size_t(m) * size_t(N) + size_t(n)] = bfloat(acc[i]);
                }
            }
        }
    }
}

kernel void hm_bf16_nax_m16(
    device bfloat* X [[buffer(0)]],
    device bfloat* W [[buffer(1)]],
    device bfloat* Y_bf16 [[buffer(2)]],
    device float* Y_f32 [[buffer(3)]],
    constant Bf16GemmArgs& a [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    bf16_nax_impl<16, 64>(X, W, Y_bf16, Y_f32, a, tgid);
}

kernel void hm_bf16_nax_m64(
    device bfloat* X [[buffer(0)]],
    device bfloat* W [[buffer(1)]],
    device bfloat* Y_bf16 [[buffer(2)]],
    device float* Y_f32 [[buffer(3)]],
    constant Bf16GemmArgs& a [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    bf16_nax_impl<64, 64>(X, W, Y_bf16, Y_f32, a, tgid);
}

// ----------------------------------------------------------------------------
// 3. 4-Stream Hyper-Connection Fused Elementwise Ops (Qwen4MoeTextGatedResidual)
// ----------------------------------------------------------------------------
struct HcArgs {
    uint M;
    uint hidden;     // 2048
    uint hc_count;   // 4
    uint hc_lowrank; // 256
};

// Transforms fused [M, 260] output of input_mix_down_inject:
//   down_act[m, 0..255] = silu(down_inject[m, 0..255] / hc_count)
//   inject_w[m, 0..3]   = 2.0 * sigmoid(down_inject[m, 256..259] / hc_count)
kernel void hm_hc_post_down_inject(
    const device bfloat* down_inject [[buffer(0)]], // [M, 260] (or [M, 256] when no inject)
    device bfloat* down_act [[buffer(1)]],          // [M, 256]
    device float* inject_w [[buffer(2)]],           // [M, 4]
    constant HcArgs& a [[buffer(3)]],
    constant uint& has_inject [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint c = gid.x;
    const uint m = gid.y;
    const uint stride = a.hc_lowrank + (has_inject != 0u ? a.hc_count : 0u);
    if (m >= a.M || c >= stride) return;

    const float inv_hc = 1.0f / float(a.hc_count);
    const float v = float(down_inject[size_t(m) * size_t(stride) + c]) * inv_hc;
    if (c < a.hc_lowrank) {
        down_act[size_t(m) * size_t(a.hc_lowrank) + c] = bfloat(hm_e3_silu(v));
    } else if (has_inject != 0u) {
        inject_w[size_t(m) * size_t(a.hc_count) + (c - a.hc_lowrank)] = 2.0f * hm_e3_sigmoid(v);
    }
}

// Combines up_logits [M, 4*2048] and h_norm [M, 4*2048] -> mixed_input [M, 2048]:
//   mixed[m, d] = mean_{s=0..3}( sigmoid(up[m, s*2048 + d]) * h_norm[m, s*2048 + d] )
kernel void hm_hc_mix_streams(
    const device bfloat* up_logits [[buffer(0)]],
    const device bfloat* h_norm [[buffer(1)]],
    device bfloat* mixed_out [[buffer(2)]],
    constant HcArgs& a [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint d = gid.x;
    const uint m = gid.y;
    if (d >= a.hidden || m >= a.M) return;

    const size_t base = size_t(m) * size_t(a.hc_count * a.hidden) + d;
    float sum = 0.0f;
    for (uint s = 0u; s < a.hc_count; ++s) {
        const size_t idx = base + size_t(s) * size_t(a.hidden);
        float w = hm_e3_sigmoid(float(up_logits[idx]));
        sum = fma(w, float(h_norm[idx]), sum);
    }
    mixed_out[size_t(m) * size_t(a.hidden) + d] = bfloat(sum / float(a.hc_count));
}

// Injects block output y [M, 2048] back into all 4 streams of h [M, 4*2048] in place:
//   h[m, s*2048 + d] += y[m, d] * inject_w[m, s]
kernel void hm_hc_inject_residual(
    device bfloat* h_streams [[buffer(0)]],
    const device bfloat* block_out [[buffer(1)]],
    const device float* inject_w [[buffer(2)]],
    constant HcArgs& a [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint d = gid.x;
    const uint m = gid.y;
    if (d >= a.hidden || m >= a.M) return;

    const float y = float(block_out[size_t(m) * size_t(a.hidden) + d]);
    const size_t base = size_t(m) * size_t(a.hc_count * a.hidden) + d;
    for (uint s = 0u; s < a.hc_count; ++s) {
        const float iw = inject_w[size_t(m) * size_t(a.hc_count) + s];
        const size_t idx = base + size_t(s) * size_t(a.hidden);
        h_streams[idx] = bfloat(fma(y, iw, float(h_streams[idx])));
    }
}

// ----------------------------------------------------------------------------
// 4. Gated DeltaNet (GDN) Linear Attention (30 layers in Qwen4-35B-A3B)
//    - Key heads: 16 x 128 = 2048, Value heads: 32 x 128 = 4096, conv_dim = 8192
//    - State per layer: conv_state [8192, 3] BF16 + S [32, 128, 128] FP32 (2 MiB)
// ----------------------------------------------------------------------------
struct GdnConvArgs {
    uint M;          // sequence steps in this batch/chunk (1, 4, or prefill len)
    uint conv_dim;   // 8192
    uint src_stride; // 12288 (reads directly from Shared-X in_proj_qkvz!) or 8192
    uint kernel_sz;  // 4
};

// Causal depthwise Conv1d (k=4) + SiLU + in-place update of conv_state [conv_dim, 3]
// Grid: (conv_dim, 1, 1) threads — processes t = 0..M-1 per channel in registers!
kernel void hm_gdn_conv1d_silu(
    const device bfloat* qkvz_in [[buffer(0)]],   // [M, src_stride]
    const device bfloat* conv_w [[buffer(1)]],    // [conv_dim, 4]
    device bfloat* conv_state [[buffer(2)]],      // [conv_dim, 3] (updated in-place!)
    device bfloat* qkv_out [[buffer(3)]],         // [M, conv_dim]
    constant GdnConvArgs& a [[buffer(4)]],
    uint c [[thread_position_in_grid]]
) {
    if (c >= a.conv_dim) return;

    const device bfloat* cw = conv_w + size_t(c) * 4u;
    const float w0 = float(cw[0]);
    const float w1 = float(cw[1]);
    const float w2 = float(cw[2]);
    const float w3 = float(cw[3]);

    device bfloat* st = conv_state + size_t(c) * 3u;
    float s0 = float(st[0]);
    float s1 = float(st[1]);
    float s2 = float(st[2]);

    for (uint t = 0u; t < a.M; ++t) {
        const float x = float(qkvz_in[size_t(t) * size_t(a.src_stride) + c]);
        const float acc = fma(w0, s0, fma(w1, s1, fma(w2, s2, w3 * x)));
        qkv_out[size_t(t) * size_t(a.conv_dim) + c] = bfloat(hm_e3_silu(acc));
        s0 = s1;
        s1 = s2;
        s2 = x;
    }

    st[0] = bfloat(s0);
    st[1] = bfloat(s1);
    st[2] = bfloat(s2);
}

struct GdnStepArgs {
    uint M;             // steps to advance (1, 4 for MTP3, or chunk len)
    uint num_k_heads;   // 16
    uint num_v_heads;   // 32
    uint head_dim;      // 128
    uint conv_dim;      // 8192
    uint ab_stride;     // 64 (Shared-X in_proj_ab: 0..31 = a, 32..63 = b)
    float eps;          // 1e-6
    uint _pad;
};

// Register-resident Gated DeltaNet recurrence across M steps with SINGLE state load/store!
// Grid: (4, num_v_heads = 32, 1), TG: (128, 1, 1) (4 simdgroups x 32 lanes)
// Each TG owns 1 value head `hv` and 32 columns `v = tgid.x * 32 + lane`.
// Each simdgroup owns 32 rows `k = sgid * 32 + 0..31` in private registers `float s_reg[32]`.
// Zero DRAM re-reads of state S across M=4 MTP3 steps!
kernel void hm_gdn_delta_recurrent(
    const device bfloat* qkv_conv [[buffer(0)]],  // [M, 8192] (Q:0..2047, K:2048..4095, V:4096..8191)
    const device bfloat* ab_in [[buffer(1)]],     // [M, 64]   (a:0..31, b:32..63)
    const device bfloat* A_log [[buffer(2)]],     // [32]
    const device bfloat* dt_bias [[buffer(3)]],   // [32]
    device float* S_state [[buffer(4)]],          // [32, 128, 128] FP32 (in-place updated!)
    device bfloat* core_out [[buffer(5)]],        // [M, 4096]
    constant GdnStepArgs& a [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint v_block = tgid.x; // 0..3
    const uint hv = tgid.y;      // 0..31
    if (v_block >= 4u || hv >= a.num_v_heads) return;

    const uint hk = hv / (a.num_v_heads / a.num_k_heads); // hv >> 1
    const uint v_col = v_block * 32u + lane;              // 0..127
    const uint k_base = sgid * 32u;                       // 0, 32, 64, 96

    device float* s_head = S_state + size_t(hv) * (128u * 128u);

    // Load 32 state rows for this lane's column v_col ONCE into registers
    float s_reg[32];
    #pragma unroll
    for (uint i = 0u; i < 32u; ++i) {
        s_reg[i] = s_head[(k_base + i) * 128u + v_col];
    }

    const float neg_exp_A = -exp(float(A_log[hv]));
    const float dt_b = float(dt_bias[hv]);
    const float inv_sqrt_d = rsqrt(float(a.head_dim)); // rsqrt(128.0)

    threadgroup float q_smem[128];
    threadgroup float k_smem[128];
    threadgroup float sg_q_norm[4];
    threadgroup float sg_k_norm[4];
    threadgroup float red_kv[4][32];
    threadgroup float red_out[4][32];

    const uint q_off_base = hk * 128u;
    const uint k_off_base = a.num_k_heads * 128u + hk * 128u; // 2048 + hk*128
    const uint v_off_base = a.num_k_heads * 256u + hv * 128u; // 4096 + hv*128

    for (uint t = 0u; t < a.M; ++t) {
        const device bfloat* qkv_t = qkv_conv + size_t(t) * size_t(a.conv_dim);

        // 1. Cooperative L2-norm of Q[128] and K[128] in FP32 (128 threads = 1 elem/thread)
        const float qv = float(qkv_t[q_off_base + tid]);
        const float kv = float(qkv_t[k_off_base + tid]);
        float q_sq = simd_sum(qv * qv);
        float k_sq = simd_sum(kv * kv);
        if (lane == 0u) {
            sg_q_norm[sgid] = q_sq;
            sg_k_norm[sgid] = k_sq;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float q_inv = rsqrt(sg_q_norm[0] + sg_q_norm[1] + sg_q_norm[2] + sg_q_norm[3] + a.eps) * inv_sqrt_d;
        float k_inv = rsqrt(sg_k_norm[0] + sg_k_norm[1] + sg_k_norm[2] + sg_k_norm[3] + a.eps);

        q_smem[tid] = qv * q_inv;
        k_smem[tid] = kv * k_inv;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Scalar decay & beta for this head & step
        const device bfloat* ab_t = ab_in + size_t(t) * size_t(a.ab_stride);
        const float a_val = float(ab_t[hv]);
        const float b_val = float(ab_t[a.num_v_heads + hv]);
        const float g_val = neg_exp_A * hm_e3_softplus(a_val + dt_b);
        const float decay = exp(g_val);
        const float beta  = hm_e3_sigmoid(b_val);

        // 3. Decay state & compute partial kv_mem = sum_k(S[k, v] * k[k])
        float kv_part = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 32u; ++i) {
            s_reg[i] *= decay;
            kv_part = fma(s_reg[i], k_smem[k_base + i], kv_part);
        }
        red_kv[sgid][lane] = kv_part;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float kv_mem = red_kv[0][lane] + red_kv[1][lane] + red_kv[2][lane] + red_kv[3][lane];
        const float v_val = float(qkv_t[v_off_base + v_col]);
        const float delta = (v_val - kv_mem) * beta;

        // 4. Rank-1 state update S += k * delta^T & compute partial out = sum_k(S[k, v] * q[k])
        float out_part = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 32u; ++i) {
            s_reg[i] = fma(k_smem[k_base + i], delta, s_reg[i]);
            out_part = fma(s_reg[i], q_smem[k_base + i], out_part);
        }
        red_out[sgid][lane] = out_part;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sgid == 0u) {
            const float out_v = red_out[0][lane] + red_out[1][lane] + red_out[2][lane] + red_out[3][lane];
            core_out[size_t(t) * (a.num_v_heads * 128u) + size_t(hv) * 128u + v_col] = bfloat(out_v);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store updated state ONCE back to Unified RAM
    #pragma unroll
    for (uint i = 0u; i < 32u; ++i) {
        s_head[(k_base + i) * 128u + v_col] = s_reg[i];
    }
}

// ----------------------------------------------------------------------------
// 5. Qwen4MoeTextRMSNormGated (output_gate_type = "sigmoid" in Qwen4-35B-A3B!)
//    Matches modeling_qwen4_moe.py exactly:
//      normed = (x.float() * rsqrt(mean(x^2) + eps)).to(bf16)
//      out = (w * normed * sigmoid(z.float())).to(bf16)
//    Reads z directly from Shared-X in_proj_qkvz (z_offset = 8192, z_stride = 12288)!
//    Grid: (num_v_heads = 32, M, 1), TG: (32, 1, 1) (1 simdgroup per head, 4 elems/lane)
// ----------------------------------------------------------------------------
struct GdnNormGateArgs {
    uint M;
    uint num_v_heads; // 32
    uint head_dim;    // 128
    uint z_stride;    // 12288 (Shared-X) or 4096
    uint z_offset;    // 8192 (Shared-X) or 0
    float eps;        // 1e-6
    uint use_silu;    // 0 -> sigmoid (Qwen4-35B-A3B), 1 -> silu
    uint _pad;
};

kernel void hm_gdn_rmsnorm_gated(
    const device bfloat* core_out [[buffer(0)]], // [M, 4096]
    const device bfloat* qkvz_in [[buffer(1)]],  // [M, z_stride]
    const device bfloat* norm_w [[buffer(2)]],   // [128]
    device bfloat* Y [[buffer(3)]],              // [M, 4096]
    constant GdnNormGateArgs& a [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint hv = tgid.x;
    const uint m = tgid.y;
    if (hv >= a.num_v_heads || m >= a.M) return;

    const size_t head_off = size_t(m) * size_t(a.num_v_heads * a.head_dim) + size_t(hv) * size_t(a.head_dim);
    const device bfloat* x_ptr = core_out + head_off;
    const device bfloat* z_ptr = qkvz_in + size_t(m) * size_t(a.z_stride) + a.z_offset + size_t(hv) * size_t(a.head_dim);
    device bfloat* y_ptr = Y + head_off;

    // 32 lanes x 4 elements = 128 head_dim
    float xv[4];
    float sq = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        uint d = lane + i * 32u;
        float v = float(x_ptr[d]);
        xv[i] = v;
        sq = fma(v, v, sq);
    }
    float inv_rms = rsqrt(simd_sum(sq) / float(a.head_dim) + a.eps);

    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        uint d = lane + i * 32u;
        // Exact PyTorch cast order: (w * normed.to(bf16)) * act(z.float()) -> bf16
        float normed_bf = float(bfloat(xv[i] * inv_rms));
        float wv = float(norm_w[d]);
        float zv = float(z_ptr[d]);
        float gate = (a.use_silu != 0u) ? hm_e3_silu(zv) : hm_e3_sigmoid(zv);
        y_ptr[d] = bfloat(float(bfloat(wv * normed_bf)) * gate);
    }
}

// ----------------------------------------------------------------------------
// 6. SwiGLU split activation for Shared Expert: [M, 2*inter] -> [M, inter]
//    out[m, r] = silu(in[m, r]) * in[m, inter + r]
// ----------------------------------------------------------------------------
struct SwigluArgs { uint M; uint inter; uint _p0; uint _p1; };

kernel void hm_swiglu_split_bf16(
    const device bfloat* gate_up [[buffer(0)]],
    device bfloat* out [[buffer(1)]],
    constant SwigluArgs& a [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint r = gid.x;
    const uint m = gid.y;
    if (r >= a.inter || m >= a.M) return;
    const size_t in_base = size_t(m) * size_t(2u * a.inter);
    const float g = float(gate_up[in_base + r]);
    const float u = float(gate_up[in_base + a.inter + r]);
    out[size_t(m) * size_t(a.inter) + r] = bfloat(hm_e3_silu(g) * u);
}
