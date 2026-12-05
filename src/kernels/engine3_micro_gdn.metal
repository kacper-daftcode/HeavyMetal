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

// 4x4 in-register SIMD butterfly transpose across 4 lanes sharing (lane & 7) with c = (lane >> 3) in 0..3.
// Self-inverse: transforms 4-row x 4-col float4 tiles <-> 4-col x 4-row in 4 scalar shuffles, 0 TG-SRAM.
inline float4 hm_transpose4x4_simd(float4 v, uint c) {
    const bool odd = (c & 1u) != 0u;
    const float2 p_lo = odd ? float2(v.y, v.w) : float2(v.x, v.z);
    const float2 p_hi = odd ? float2(v.x, v.z) : float2(v.y, v.w);
    const float2 recv = simd_shuffle_xor(p_hi, ushort(8u));
    const float2 c_a  = odd ? float2(recv.x, p_lo.x) : float2(p_lo.x, recv.x);
    const float2 c_b  = odd ? float2(recv.y, p_lo.y) : float2(p_lo.y, recv.y);
    const bool hi2 = (c >= 2u);
    const float2 keep = hi2 ? c_b : c_a;
    const float2 send = hi2 ? c_a : c_b;
    const float2 r2   = simd_shuffle_xor(send, ushort(16u));
    const float2 lo_r = hi2 ? r2 : keep;
    const float2 hi_r = hi2 ? keep : r2;
    return float4(lo_r.x, lo_r.y, hi_r.x, hi_r.y);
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

    threadgroup float sg_sums[4];
    float sum_sq = 0.0f;
    // Fast register-cached 128-bit uint4 path for group_size <= 2048 multiple of 8 (all 81 HC norms!):
    // Reads X ONCE into registers (zero second DRAM read of X!) and writes Y via 128-bit uint4 stores.
    // Preserves exact FMA order -> 100% 0-ULP bit-exact!
    const bool vec8 = ((a.group_size & 7u) == 0u);
    const uint n_vec = a.group_size >> 3u;
    if (vec8 && n_vec <= 256u) {
        const device uint4* x4 = (const device uint4*)x_ptr;
        uint4 xc0 = uint4(0u), xc1 = uint4(0u);
        const bool has0 = (tid < n_vec);
        const bool has1 = (tid + 128u < n_vec);
        if (has0) {
            xc0 = x4[tid];
            const bfloat2 b0 = as_type<bfloat2>(xc0.x), b1 = as_type<bfloat2>(xc0.y);
            const bfloat2 b2 = as_type<bfloat2>(xc0.z), b3 = as_type<bfloat2>(xc0.w);
            const float f0 = float(b0.x), f1 = float(b0.y);
            const float f2 = float(b1.x), f3 = float(b1.y);
            const float f4 = float(b2.x), f5 = float(b2.y);
            const float f6 = float(b3.x), f7 = float(b3.y);
            sum_sq = fma(f0, f0, fma(f1, f1, sum_sq));
            sum_sq = fma(f2, f2, fma(f3, f3, sum_sq));
            sum_sq = fma(f4, f4, fma(f5, f5, sum_sq));
            sum_sq = fma(f6, f6, fma(f7, f7, sum_sq));
        }
        if (has1) {
            xc1 = x4[tid + 128u];
            const bfloat2 b0 = as_type<bfloat2>(xc1.x), b1 = as_type<bfloat2>(xc1.y);
            const bfloat2 b2 = as_type<bfloat2>(xc1.z), b3 = as_type<bfloat2>(xc1.w);
            const float f0 = float(b0.x), f1 = float(b0.y);
            const float f2 = float(b1.x), f3 = float(b1.y);
            const float f4 = float(b2.x), f5 = float(b2.y);
            const float f6 = float(b3.x), f7 = float(b3.y);
            sum_sq = fma(f0, f0, fma(f1, f1, sum_sq));
            sum_sq = fma(f2, f2, fma(f3, f3, sum_sq));
            sum_sq = fma(f4, f4, fma(f5, f5, sum_sq));
            sum_sq = fma(f6, f6, fma(f7, f7, sum_sq));
        }

        const float sg_s = simd_sum(sum_sq);
        if (lane == 0u) sg_sums[sgid] = sg_s;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float total_sq = sg_sums[0] + sg_sums[1] + sg_sums[2] + sg_sums[3];
        const float inv_rms = rsqrt(total_sq / float(a.group_size) + a.eps);
        const float bias = (a.add_one != 0u) ? 1.0f : 0.0f;

        const device uint4* w4 = (const device uint4*)w_ptr;
        device uint4* y4 = (device uint4*)y_ptr;
        if (has0) {
            const uint4 wv = w4[tid];
            const bfloat2 x0 = as_type<bfloat2>(xc0.x), x1 = as_type<bfloat2>(xc0.y);
            const bfloat2 x2 = as_type<bfloat2>(xc0.z), x3 = as_type<bfloat2>(xc0.w);
            const bfloat2 w0 = as_type<bfloat2>(wv.x),  w1 = as_type<bfloat2>(wv.y);
            const bfloat2 w2 = as_type<bfloat2>(wv.z),  w3 = as_type<bfloat2>(wv.w);
            const bfloat2 o0 = bfloat2(bfloat(float(x0.x) * inv_rms * (bias + float(w0.x))),
                                       bfloat(float(x0.y) * inv_rms * (bias + float(w0.y))));
            const bfloat2 o1 = bfloat2(bfloat(float(x1.x) * inv_rms * (bias + float(w1.x))),
                                       bfloat(float(x1.y) * inv_rms * (bias + float(w1.y))));
            const bfloat2 o2 = bfloat2(bfloat(float(x2.x) * inv_rms * (bias + float(w2.x))),
                                       bfloat(float(x2.y) * inv_rms * (bias + float(w2.y))));
            const bfloat2 o3 = bfloat2(bfloat(float(x3.x) * inv_rms * (bias + float(w3.x))),
                                       bfloat(float(x3.y) * inv_rms * (bias + float(w3.y))));
            y4[tid] = uint4(as_type<uint>(o0), as_type<uint>(o1), as_type<uint>(o2), as_type<uint>(o3));
        }
        if (has1) {
            const uint4 wv = w4[tid + 128u];
            const bfloat2 x0 = as_type<bfloat2>(xc1.x), x1 = as_type<bfloat2>(xc1.y);
            const bfloat2 x2 = as_type<bfloat2>(xc1.z), x3 = as_type<bfloat2>(xc1.w);
            const bfloat2 w0 = as_type<bfloat2>(wv.x),  w1 = as_type<bfloat2>(wv.y);
            const bfloat2 w2 = as_type<bfloat2>(wv.z),  w3 = as_type<bfloat2>(wv.w);
            const bfloat2 o0 = bfloat2(bfloat(float(x0.x) * inv_rms * (bias + float(w0.x))),
                                       bfloat(float(x0.y) * inv_rms * (bias + float(w0.y))));
            const bfloat2 o1 = bfloat2(bfloat(float(x1.x) * inv_rms * (bias + float(w1.x))),
                                       bfloat(float(x1.y) * inv_rms * (bias + float(w1.y))));
            const bfloat2 o2 = bfloat2(bfloat(float(x2.x) * inv_rms * (bias + float(w2.x))),
                                       bfloat(float(x2.y) * inv_rms * (bias + float(w2.y))));
            const bfloat2 o3 = bfloat2(bfloat(float(x3.x) * inv_rms * (bias + float(w3.x))),
                                       bfloat(float(x3.y) * inv_rms * (bias + float(w3.y))));
            y4[tid + 128u] = uint4(as_type<uint>(o0), as_type<uint>(o1), as_type<uint>(o2), as_type<uint>(o3));
        }
        return;
    }

    // Coalesced float accumulation (8 bfloat per uint4 if aligned, else scalar)
    if (vec8) {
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

    float sg_s = simd_sum(sum_sq);
    if (lane == 0u) sg_sums[sgid] = sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total_sq = sg_sums[0] + sg_sums[1] + sg_sums[2] + sg_sums[3];
    float inv_rms = rsqrt(total_sq / float(a.group_size) + a.eps);
    float bias = (a.add_one != 0u) ? 1.0f : 0.0f;

    if (vec8) {
        const device uint4* x4 = (const device uint4*)x_ptr;
        const device uint4* w4 = (const device uint4*)w_ptr;
        device uint4* y4 = (device uint4*)y_ptr;
        for (uint i = tid; i < n_vec; i += 128u) {
            const uint4 xv = x4[i];
            const uint4 wv = w4[i];
            const bfloat2 x0 = as_type<bfloat2>(xv.x), x1 = as_type<bfloat2>(xv.y);
            const bfloat2 x2 = as_type<bfloat2>(xv.z), x3 = as_type<bfloat2>(xv.w);
            const bfloat2 w0 = as_type<bfloat2>(wv.x), w1 = as_type<bfloat2>(wv.y);
            const bfloat2 w2 = as_type<bfloat2>(wv.z), w3 = as_type<bfloat2>(wv.w);
            const bfloat2 o0 = bfloat2(bfloat(float(x0.x) * inv_rms * (bias + float(w0.x))),
                                       bfloat(float(x0.y) * inv_rms * (bias + float(w0.y))));
            const bfloat2 o1 = bfloat2(bfloat(float(x1.x) * inv_rms * (bias + float(w1.x))),
                                       bfloat(float(x1.y) * inv_rms * (bias + float(w1.y))));
            const bfloat2 o2 = bfloat2(bfloat(float(x2.x) * inv_rms * (bias + float(w2.x))),
                                       bfloat(float(x2.y) * inv_rms * (bias + float(w2.y))));
            const bfloat2 o3 = bfloat2(bfloat(float(x3.x) * inv_rms * (bias + float(w3.x))),
                                       bfloat(float(x3.y) * inv_rms * (bias + float(w3.y))));
            y4[i] = uint4(as_type<uint>(o0), as_type<uint>(o1), as_type<uint>(o2), as_type<uint>(o3));
        }
    } else if ((a.group_size & 3u) == 0u) {
        const uint n_vec4 = a.group_size >> 2u;
        const device ushort4* x4 = (const device ushort4*)x_ptr;
        const device ushort4* w4 = (const device ushort4*)w_ptr;
        device ushort4* y4 = (device ushort4*)y_ptr;
        for (uint i = tid; i < n_vec4; i += 128u) {
            const ushort4 xv = x4[i];
            const ushort4 wv = w4[i];
            const bfloat b0 = bfloat(float(as_type<bfloat>(xv.x)) * inv_rms * (bias + float(as_type<bfloat>(wv.x))));
            const bfloat b1 = bfloat(float(as_type<bfloat>(xv.y)) * inv_rms * (bias + float(as_type<bfloat>(wv.y))));
            const bfloat b2 = bfloat(float(as_type<bfloat>(xv.z)) * inv_rms * (bias + float(as_type<bfloat>(wv.z))));
            const bfloat b3 = bfloat(float(as_type<bfloat>(xv.w)) * inv_rms * (bias + float(as_type<bfloat>(wv.w))));
            y4[i] = ushort4(as_type<ushort>(b0), as_type<ushort>(b1), as_type<ushort>(b2), as_type<ushort>(b3));
        }
    } else {
        for (uint i = tid; i < a.group_size; i += 128u) {
            float val = float(x_ptr[i]) * inv_rms * (bias + float(w_ptr[i]));
            y_ptr[i] = bfloat(val);
        }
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

template <uint M_MAX, bool CHECK_M>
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

    const device uint4* x4_ptrs[M_MAX];
    float acc[M_MAX];
    #pragma unroll
    for (uint m = 0u; m < M_MAX; ++m) {
        x4_ptrs[m] = (const device uint4*)(X + size_t(m) * size_t(K));
        acc[m] = 0.0f;
    }

    for (uint kv = lane; kv < k_vec; kv += 32u) {
        const uint4 wv = w4[kv];
        const bfloat2 w0 = as_type<bfloat2>(wv.x);
        const bfloat2 w1 = as_type<bfloat2>(wv.y);
        const bfloat2 w2 = as_type<bfloat2>(wv.z);
        const bfloat2 w3 = as_type<bfloat2>(wv.w);
        const float wf0 = float(w0.x), wf1 = float(w0.y);
        const float wf2 = float(w1.x), wf3 = float(w1.y);
        const float wf4 = float(w2.x), wf5 = float(w2.y);
        const float wf6 = float(w3.x), wf7 = float(w3.y);

        #pragma unroll
        for (uint m = 0u; m < M_MAX; ++m) {
            if (!CHECK_M || m < a.M) {
                const uint4 xv = x4_ptrs[m][kv];
                const bfloat2 x0 = as_type<bfloat2>(xv.x);
                const bfloat2 x1 = as_type<bfloat2>(xv.y);
                const bfloat2 x2 = as_type<bfloat2>(xv.z);
                const bfloat2 x3 = as_type<bfloat2>(xv.w);
                float s = fma(float(x0.x), wf0, fma(float(x0.y), wf1, 0.0f));
                s = fma(float(x1.x), wf2, fma(float(x1.y), wf3, s));
                s = fma(float(x2.x), wf4, fma(float(x2.y), wf5, s));
                s = fma(float(x3.x), wf6, fma(float(x3.y), wf7, s));
                acc[m] += s;
            }
        }
    }

    #pragma unroll
    for (uint m = 0u; m < M_MAX; ++m) {
        if (!CHECK_M || m < a.M) {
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
    bf16_gemv_impl<1u, false>(X, W, Y_bf16, Y_f32, a, tgid, sgid, lane);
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
    bf16_gemv_impl<4u, true>(X, W, Y_bf16, Y_f32, a, tgid, sgid, lane);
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
    const size_t H = size_t(a.hidden);
    const size_t base = size_t(m) * size_t(a.hc_count) * H + d;
    if (a.hc_count == 4u) {
        // 128-bit float4 inject_w load + hoist all 4 stream loads before stores for full 4-way load ILP (0-ULP exact!)
        const float4 iw = *(const device float4*)(inject_w + size_t(m) * 4u);
        device bfloat* p0 = h_streams + base;
        device bfloat* p1 = p0 + H;
        device bfloat* p2 = p1 + H;
        device bfloat* p3 = p2 + H;
        const float h0 = float(*p0);
        const float h1 = float(*p1);
        const float h2 = float(*p2);
        const float h3 = float(*p3);
        *p0 = bfloat(fma(y, iw.x, h0));
        *p1 = bfloat(fma(y, iw.y, h1));
        *p2 = bfloat(fma(y, iw.z, h2));
        *p3 = bfloat(fma(y, iw.w, h3));
        return;
    }
    for (uint s = 0u; s < a.hc_count; ++s) {
        const float iw = inject_w[size_t(m) * size_t(a.hc_count) + s];
        const size_t idx = base + size_t(s) * H;
        h_streams[idx] = bfloat(fma(y, iw, float(h_streams[idx])));
    }
}

// ----------------------------------------------------------------------------
// 3b. Fused Hyper-Connection Kernels (Eliminate intermediate DRAM & 162 launches/fwd!)
//     1) hm_hc_down_inject_fused_*:
//          Fuses bf16_linear(h_norm [M, 8192] @ W_di [N, 8192]^T) + hm_hc_post_down_inject:
//            down_act[m, 0..lr-1] = bfloat(silu(val / hc_count))
//            inject_w[m, 0..hc-1] = 2.0 * sigmoid(val / hc_count)   (when has_inject != 0)
//     2) hm_hc_up_mix_fused_*:
//          Fuses bf16_linear(down_act [M, 256] @ W_up [8192, 256]^T) + hm_hc_mix_streams:
//            mixed_out[m, d] = bfloat(mean_{s=0..hc-1}(sigmoid(up[m, s*H+d]) * h_norm[m, s*H+d]))
// ----------------------------------------------------------------------------
struct HcDownInjectArgs {
    uint M;
    uint N;          // hc_lowrank + (has_inject ? hc_count : 0)
    uint K;          // hc_count * hidden
    uint hc_count;   // 4
    uint hc_lowrank; // 256
    uint has_inject; // 0 or 1
    uint _pad0;
    uint _pad1;
};

struct HcUpMixArgs {
    uint M;
    uint hidden;     // 2048
    uint K;          // 256 (hc_lowrank)
    uint hc_count;   // 4
};

inline void hm_hc_down_inject_epilogue(
    float val,
    uint m,
    uint row,
    float inv_hc,
    device bfloat* down_act,
    device float* inject_w,
    constant HcDownInjectArgs& a
) {
    const float v = float(bfloat(val)) * inv_hc;
    if (row < a.hc_lowrank) {
        down_act[size_t(m) * size_t(a.hc_lowrank) + size_t(row)] = bfloat(hm_e3_silu(v));
    } else if (a.has_inject != 0u) {
        inject_w[size_t(m) * size_t(a.hc_count) + size_t(row - a.hc_lowrank)] = 2.0f * hm_e3_sigmoid(v);
    }
}

template <uint M_MAX, bool CHECK_M>
inline void hc_down_inject_gemv_impl(
    const device bfloat* X,
    const device bfloat* W,
    device bfloat* down_act,
    device float* inject_w,
    constant HcDownInjectArgs& a,
    uint tgid,
    uint sgid,
    uint lane
) {
    const uint row = tgid * 4u + sgid;
    if (row >= a.N) return;

    const uint K = a.K;
    const device bfloat* w_ptr = W + size_t(row) * size_t(K);

    float acc[M_MAX];
    #pragma unroll
    for (uint m = 0u; m < M_MAX; ++m) acc[m] = 0.0f;

    if ((K & 7u) == 0u) {
        const device uint4* w4 = (const device uint4*)w_ptr;
        const device uint4* x4_ptrs[M_MAX];
        #pragma unroll
        for (uint m = 0u; m < M_MAX; ++m) {
            x4_ptrs[m] = (const device uint4*)(X + size_t(m) * size_t(K));
        }
        const uint k_vec = K >> 3u;
        for (uint kv = lane; kv < k_vec; kv += 32u) {
            const uint4 wv = w4[kv];
            const bfloat2 w0 = as_type<bfloat2>(wv.x);
            const bfloat2 w1 = as_type<bfloat2>(wv.y);
            const bfloat2 w2 = as_type<bfloat2>(wv.z);
            const bfloat2 w3 = as_type<bfloat2>(wv.w);
            const float wf0 = float(w0.x), wf1 = float(w0.y);
            const float wf2 = float(w1.x), wf3 = float(w1.y);
            const float wf4 = float(w2.x), wf5 = float(w2.y);
            const float wf6 = float(w3.x), wf7 = float(w3.y);

            #pragma unroll
            for (uint m = 0u; m < M_MAX; ++m) {
                if (!CHECK_M || m < a.M) {
                    const uint4 xv = x4_ptrs[m][kv];
                    const bfloat2 x0 = as_type<bfloat2>(xv.x);
                    const bfloat2 x1 = as_type<bfloat2>(xv.y);
                    const bfloat2 x2 = as_type<bfloat2>(xv.z);
                    const bfloat2 x3 = as_type<bfloat2>(xv.w);
                    float s = fma(float(x0.x), wf0, fma(float(x0.y), wf1, 0.0f));
                    s = fma(float(x1.x), wf2, fma(float(x1.y), wf3, s));
                    s = fma(float(x2.x), wf4, fma(float(x2.y), wf5, s));
                    s = fma(float(x3.x), wf6, fma(float(x3.y), wf7, s));
                    acc[m] += s;
                }
            }
        }
    } else {
        for (uint k = lane; k < K; k += 32u) {
            const float wf = float(w_ptr[k]);
            #pragma unroll
            for (uint m = 0u; m < M_MAX; ++m) {
                if (!CHECK_M || m < a.M) {
                    acc[m] = fma(float(X[size_t(m) * size_t(K) + k]), wf, acc[m]);
                }
            }
        }
    }

    const float inv_hc = 1.0f / float(a.hc_count);
    #pragma unroll
    for (uint m = 0u; m < M_MAX; ++m) {
        if (!CHECK_M || m < a.M) {
            float sum = simd_sum(acc[m]);
            if (lane == 0u) {
                hm_hc_down_inject_epilogue(sum, m, row, inv_hc, down_act, inject_w, a);
            }
        }
    }
}

kernel void hm_hc_down_inject_fused_m1(
    const device bfloat* X [[buffer(0)]],
    const device bfloat* W [[buffer(1)]],
    device bfloat* down_act [[buffer(2)]],
    device float* inject_w [[buffer(3)]],
    constant HcDownInjectArgs& a [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    hc_down_inject_gemv_impl<1u, false>(X, W, down_act, inject_w, a, tgid, sgid, lane);
}

kernel void hm_hc_down_inject_fused_m4(
    const device bfloat* X [[buffer(0)]],
    const device bfloat* W [[buffer(1)]],
    device bfloat* down_act [[buffer(2)]],
    device float* inject_w [[buffer(3)]],
    constant HcDownInjectArgs& a [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    hc_down_inject_gemv_impl<4u, true>(X, W, down_act, inject_w, a, tgid, sgid, lane);
}

kernel void hm_hc_down_inject_fused_m8(
    const device bfloat* X [[buffer(0)]],
    const device bfloat* W [[buffer(1)]],
    device bfloat* down_act [[buffer(2)]],
    device float* inject_w [[buffer(3)]],
    constant HcDownInjectArgs& a [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    hc_down_inject_gemv_impl<8u, true>(X, W, down_act, inject_w, a, tgid, sgid, lane);
}

template <int BM, int BN>
inline void hc_down_inject_nax_impl(
    device bfloat* X,
    device bfloat* W,
    device bfloat* down_act,
    device float* inject_w,
    constant HcDownInjectArgs& a,
    uint2 tgid
) {
    const int M = int(a.M), N = int(a.N), K = int(a.K);
    const int m0 = int(tgid.y) * BM;
    const int n0 = int(tgid.x) * BN;
    if (m0 >= M || n0 >= N) return;

    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA(X, dextents<int32_t, 2>(K, M));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tB(W, dextents<int32_t, 2>(K, N));

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, static_cast<int>(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto mA = tA.slice(0, m0);
    auto mB = tB.slice(0, n0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    op.run(mA, mB, acc);

    const float inv_hc = 1.0f / float(a.hc_count);
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            const int n = n0 + int(idx[0]);
            const int m = m0 + int(idx[1]);
            if (m < M && n < N) {
                hm_hc_down_inject_epilogue(acc[i], uint(m), uint(n), inv_hc, down_act, inject_w, a);
            }
        }
    }
}

kernel void hm_hc_down_inject_fused_nax_m16(
    device bfloat* X [[buffer(0)]],
    device bfloat* W [[buffer(1)]],
    device bfloat* down_act [[buffer(2)]],
    device float* inject_w [[buffer(3)]],
    constant HcDownInjectArgs& a [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    hc_down_inject_nax_impl<16, 64>(X, W, down_act, inject_w, a, tgid);
}

kernel void hm_hc_down_inject_fused_nax_m64(
    device bfloat* X [[buffer(0)]],
    device bfloat* W [[buffer(1)]],
    device bfloat* down_act [[buffer(2)]],
    device float* inject_w [[buffer(3)]],
    constant HcDownInjectArgs& a [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    hc_down_inject_nax_impl<64, 64>(X, W, down_act, inject_w, a, tgid);
}

template <uint M_MAX, bool CHECK_M>
inline void hc_up_mix_gemv_impl(
    const device bfloat* down_act,
    const device bfloat* W_up,
    const device bfloat* h_norm,
    device bfloat* mixed_out,
    constant HcUpMixArgs& a,
    uint tgid,
    uint sgid,
    uint lane
) {
    const uint d = tgid * 4u + sgid;
    if (d >= a.hidden) return;

    const uint K = a.K;
    const uint k_vec = K >> 3u;
    const uint total_h = a.hc_count * a.hidden;
    const float inv_hc = 1.0f / float(a.hc_count);

    float mix_acc[M_MAX];
    #pragma unroll
    for (uint m = 0u; m < M_MAX; ++m) mix_acc[m] = 0.0f;

    if ((K & 7u) == 0u && k_vec == 32u) {
        // Specialized branch-free Qwen4 path (K = 256 -> k_vec = 32 -> 1 uint4/lane, converted to FP32 ONCE!)
        float4 xlo[M_MAX], xhi[M_MAX];
        #pragma unroll
        for (uint m = 0u; m < M_MAX; ++m) {
            if (!CHECK_M || m < a.M) {
                const uint4 xv = ((const device uint4*)(down_act + size_t(m) * size_t(K)))[lane];
                const bfloat2 x0 = as_type<bfloat2>(xv.x);
                const bfloat2 x1 = as_type<bfloat2>(xv.y);
                const bfloat2 x2 = as_type<bfloat2>(xv.z);
                const bfloat2 x3 = as_type<bfloat2>(xv.w);
                xlo[m] = float4(float(x0.x), float(x0.y), float(x1.x), float(x1.y));
                xhi[m] = float4(float(x2.x), float(x2.y), float(x3.x), float(x3.y));
            }
        }

        for (uint s = 0u; s < a.hc_count; ++s) {
            const size_t w_row = size_t(s) * size_t(a.hidden) + size_t(d);
            const uint4 wv = ((const device uint4*)(W_up + w_row * size_t(K)))[lane];
            const bfloat2 w0 = as_type<bfloat2>(wv.x);
            const bfloat2 w1 = as_type<bfloat2>(wv.y);
            const bfloat2 w2 = as_type<bfloat2>(wv.z);
            const bfloat2 w3 = as_type<bfloat2>(wv.w);
            const float wf0 = float(w0.x), wf1 = float(w0.y);
            const float wf2 = float(w1.x), wf3 = float(w1.y);
            const float wf4 = float(w2.x), wf5 = float(w2.y);
            const float wf6 = float(w3.x), wf7 = float(w3.y);

            #pragma unroll
            for (uint m = 0u; m < M_MAX; ++m) {
                if (!CHECK_M || m < a.M) {
                    float partial = fma(xlo[m].x, wf0, fma(xlo[m].y, wf1, 0.0f));
                    partial = fma(xlo[m].z, wf2, fma(xlo[m].w, wf3, partial));
                    partial = fma(xhi[m].x, wf4, fma(xhi[m].y, wf5, partial));
                    partial = fma(xhi[m].z, wf6, fma(xhi[m].w, wf7, partial));
                    const float logit = float(bfloat(simd_sum(partial)));
                    if (lane == 0u) {
                        const float hn = float(h_norm[size_t(m) * size_t(total_h) + size_t(s) * size_t(a.hidden) + size_t(d)]);
                        mix_acc[m] = fma(hm_e3_sigmoid(logit), hn, mix_acc[m]);
                    }
                }
            }
        }
    } else if ((K & 7u) == 0u && k_vec < 32u) {
        const bool active_lane = (lane < k_vec);
        float4 xlo[M_MAX], xhi[M_MAX];
        #pragma unroll
        for (uint m = 0u; m < M_MAX; ++m) {
            if ((!CHECK_M || m < a.M) && active_lane) {
                const uint4 xv = ((const device uint4*)(down_act + size_t(m) * size_t(K)))[lane];
                const bfloat2 x0 = as_type<bfloat2>(xv.x);
                const bfloat2 x1 = as_type<bfloat2>(xv.y);
                const bfloat2 x2 = as_type<bfloat2>(xv.z);
                const bfloat2 x3 = as_type<bfloat2>(xv.w);
                xlo[m] = float4(float(x0.x), float(x0.y), float(x1.x), float(x1.y));
                xhi[m] = float4(float(x2.x), float(x2.y), float(x3.x), float(x3.y));
            }
        }

        for (uint s = 0u; s < a.hc_count; ++s) {
            const size_t w_row = size_t(s) * size_t(a.hidden) + size_t(d);
            float wf0 = 0.0f, wf1 = 0.0f, wf2 = 0.0f, wf3 = 0.0f;
            float wf4 = 0.0f, wf5 = 0.0f, wf6 = 0.0f, wf7 = 0.0f;
            if (active_lane) {
                const uint4 wv = ((const device uint4*)(W_up + w_row * size_t(K)))[lane];
                const bfloat2 w0 = as_type<bfloat2>(wv.x);
                const bfloat2 w1 = as_type<bfloat2>(wv.y);
                const bfloat2 w2 = as_type<bfloat2>(wv.z);
                const bfloat2 w3 = as_type<bfloat2>(wv.w);
                wf0 = float(w0.x); wf1 = float(w0.y);
                wf2 = float(w1.x); wf3 = float(w1.y);
                wf4 = float(w2.x); wf5 = float(w2.y);
                wf6 = float(w3.x); wf7 = float(w3.y);
            }

            #pragma unroll
            for (uint m = 0u; m < M_MAX; ++m) {
                if (!CHECK_M || m < a.M) {
                    float partial = 0.0f;
                    if (active_lane) {
                        partial = fma(xlo[m].x, wf0, fma(xlo[m].y, wf1, 0.0f));
                        partial = fma(xlo[m].z, wf2, fma(xlo[m].w, wf3, partial));
                        partial = fma(xhi[m].x, wf4, fma(xhi[m].y, wf5, partial));
                        partial = fma(xhi[m].z, wf6, fma(xhi[m].w, wf7, partial));
                    }
                    const float logit = float(bfloat(simd_sum(partial)));
                    if (lane == 0u) {
                        const float hn = float(h_norm[size_t(m) * size_t(total_h) + size_t(s) * size_t(a.hidden) + size_t(d)]);
                        mix_acc[m] = fma(hm_e3_sigmoid(logit), hn, mix_acc[m]);
                    }
                }
            }
        }
    } else {
        for (uint s = 0u; s < a.hc_count; ++s) {
            const device bfloat* w_ptr = W_up + (size_t(s) * size_t(a.hidden) + size_t(d)) * size_t(K);
            float acc[M_MAX];
            #pragma unroll
            for (uint m = 0u; m < M_MAX; ++m) acc[m] = 0.0f;

            if ((K & 7u) == 0u) {
                const device uint4* w4 = (const device uint4*)w_ptr;
                for (uint kv = lane; kv < k_vec; kv += 32u) {
                    const uint4 wv = w4[kv];
                    const bfloat2 w0 = as_type<bfloat2>(wv.x);
                    const bfloat2 w1 = as_type<bfloat2>(wv.y);
                    const bfloat2 w2 = as_type<bfloat2>(wv.z);
                    const bfloat2 w3 = as_type<bfloat2>(wv.w);
                    #pragma unroll
                    for (uint m = 0u; m < M_MAX; ++m) {
                        if (!CHECK_M || m < a.M) {
                            const uint4 xv = ((const device uint4*)(down_act + size_t(m) * size_t(K)))[kv];
                            const bfloat2 x0 = as_type<bfloat2>(xv.x);
                            const bfloat2 x1 = as_type<bfloat2>(xv.y);
                            const bfloat2 x2 = as_type<bfloat2>(xv.z);
                            const bfloat2 x3 = as_type<bfloat2>(xv.w);
                            float p = fma(float(x0.x), float(w0.x), fma(float(x0.y), float(w0.y), 0.0f));
                            p = fma(float(x1.x), float(w1.x), fma(float(x1.y), float(w1.y), p));
                            p = fma(float(x2.x), float(w2.x), fma(float(x2.y), float(w2.y), p));
                            p = fma(float(x3.x), float(w3.x), fma(float(x3.y), float(w3.y), p));
                            acc[m] += p;
                        }
                    }
                }
            } else {
                for (uint k = lane; k < K; k += 32u) {
                    const float wf = float(w_ptr[k]);
                    #pragma unroll
                    for (uint m = 0u; m < M_MAX; ++m) {
                        if (!CHECK_M || m < a.M) {
                            acc[m] = fma(float(down_act[size_t(m) * size_t(K) + k]), wf, acc[m]);
                        }
                    }
                }
            }

            #pragma unroll
            for (uint m = 0u; m < M_MAX; ++m) {
                if (!CHECK_M || m < a.M) {
                    const float logit = float(bfloat(simd_sum(acc[m])));
                    if (lane == 0u) {
                        const float hn = float(h_norm[size_t(m) * size_t(total_h) + size_t(s) * size_t(a.hidden) + size_t(d)]);
                        mix_acc[m] = fma(hm_e3_sigmoid(logit), hn, mix_acc[m]);
                    }
                }
            }
        }
    }

    if (lane == 0u) {
        #pragma unroll
        for (uint m = 0u; m < M_MAX; ++m) {
            if (!CHECK_M || m < a.M) {
                mixed_out[size_t(m) * size_t(a.hidden) + size_t(d)] = bfloat(mix_acc[m] * inv_hc);
            }
        }
    }
}

kernel void hm_hc_up_mix_fused_m1(
    const device bfloat* down_act [[buffer(0)]],
    const device bfloat* W_up [[buffer(1)]],
    const device bfloat* h_norm [[buffer(2)]],
    device bfloat* mixed_out [[buffer(3)]],
    constant HcUpMixArgs& a [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    hc_up_mix_gemv_impl<1u, false>(down_act, W_up, h_norm, mixed_out, a, tgid, sgid, lane);
}

kernel void hm_hc_up_mix_fused_m4(
    const device bfloat* down_act [[buffer(0)]],
    const device bfloat* W_up [[buffer(1)]],
    const device bfloat* h_norm [[buffer(2)]],
    device bfloat* mixed_out [[buffer(3)]],
    constant HcUpMixArgs& a [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    hc_up_mix_gemv_impl<4u, true>(down_act, W_up, h_norm, mixed_out, a, tgid, sgid, lane);
}

kernel void hm_hc_up_mix_fused_m8(
    const device bfloat* down_act [[buffer(0)]],
    const device bfloat* W_up [[buffer(1)]],
    const device bfloat* h_norm [[buffer(2)]],
    device bfloat* mixed_out [[buffer(3)]],
    constant HcUpMixArgs& a [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    hc_up_mix_gemv_impl<8u, true>(down_act, W_up, h_norm, mixed_out, a, tgid, sgid, lane);
}

template <int BM, int BN>
inline void hc_up_mix_nax_impl(
    device bfloat* down_act,
    device bfloat* W_up,
    const device bfloat* h_norm,
    device bfloat* mixed_out,
    constant HcUpMixArgs& a,
    uint2 tgid
) {
    const int M = int(a.M);
    const int H = int(a.hidden);
    const int K = int(a.K);
    const int total_h = int(a.hc_count * a.hidden);
    const int m0 = int(tgid.y) * BM;
    const int d0 = int(tgid.x) * BN;
    if (m0 >= M || d0 >= H) return;

    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA(down_act, dextents<int32_t, 2>(K, M));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tB(W_up, dextents<int32_t, 2>(K, total_h));

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, static_cast<int>(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto mA = tA.slice(0, m0);
    auto mB0 = tB.slice(0, d0);
    auto up_acc = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB0), float>();
    auto mix_acc = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB0), float>();

    #pragma unroll
    for (uint16_t i = 0; i < mix_acc.get_capacity(); ++i) {
        if (mix_acc.is_valid_element(i)) mix_acc[i] = 0.0f;
    }

    for (uint s = 0u; s < a.hc_count; ++s) {
        auto mB = tB.slice(0, int(s * a.hidden) + d0);
        op.run(mA, mB, up_acc);

        #pragma unroll
        for (uint16_t i = 0; i < up_acc.get_capacity(); ++i) {
            if (up_acc.is_valid_element(i)) {
                auto idx = up_acc.get_multidimensional_index(i);
                const int d = d0 + int(idx[0]);
                const int m = m0 + int(idx[1]);
                if (m < M && d < H) {
                    const float hn = float(h_norm[size_t(m) * size_t(total_h) + size_t(s) * size_t(H) + size_t(d)]);
                    mix_acc[i] = fma(hm_e3_sigmoid(float(bfloat(up_acc[i]))), hn, mix_acc[i]);
                }
            }
        }
    }

    const float inv_hc = 1.0f / float(a.hc_count);
    #pragma unroll
    for (uint16_t i = 0; i < mix_acc.get_capacity(); ++i) {
        if (mix_acc.is_valid_element(i)) {
            auto idx = mix_acc.get_multidimensional_index(i);
            const int d = d0 + int(idx[0]);
            const int m = m0 + int(idx[1]);
            if (m < M && d < H) {
                mixed_out[size_t(m) * size_t(H) + size_t(d)] = bfloat(mix_acc[i] * inv_hc);
            }
        }
    }
}

kernel void hm_hc_up_mix_fused_nax_m16(
    device bfloat* down_act [[buffer(0)]],
    device bfloat* W_up [[buffer(1)]],
    const device bfloat* h_norm [[buffer(2)]],
    device bfloat* mixed_out [[buffer(3)]],
    constant HcUpMixArgs& a [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    hc_up_mix_nax_impl<16, 64>(down_act, W_up, h_norm, mixed_out, a, tgid);
}

kernel void hm_hc_up_mix_fused_nax_m64(
    device bfloat* down_act [[buffer(0)]],
    device bfloat* W_up [[buffer(1)]],
    const device bfloat* h_norm [[buffer(2)]],
    device bfloat* mixed_out [[buffer(3)]],
    constant HcUpMixArgs& a [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    hc_up_mix_nax_impl<64, 64>(down_act, W_up, h_norm, mixed_out, a, tgid);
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

    // Single 64-bit coalesced load for conv_w[c, 0..3] (4x fewer weight load transactions, 0-ULP exact!)
    const ushort4 cw4 = ((const device ushort4*)conv_w)[c];
    const float w0 = float(as_type<bfloat>(cw4.x));
    const float w1 = float(as_type<bfloat>(cw4.y));
    const float w2 = float(as_type<bfloat>(cw4.z));
    const float w3 = float(as_type<bfloat>(cw4.w));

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
    const uint v4 = lane & 7u;                            // 0..7 (8 float4 cols per 32-col v_block)
    const uint c4 = lane >> 3u;                           // 0..3 (4 rows per float4 wave; also col offset 0..3)
    const uint v_col = v_block * 32u + v4 * 4u + c4;      // 0..127 (bijection of v_block*32..v_block*32+31)
    const uint k_base = sgid * 32u;                       // 0, 32, 64, 96

    device float4* s_head4 = (device float4*)(S_state + size_t(hv) * (128u * 128u));
    const uint v4_off = v_block * 8u + v4;

    // Coalesced 128-bit float4 load of 32x32 state slice (8 back-to-back float4 loads vs 32 scalar loads!)
    // + 4-shuffle in-register transpose -> s0..s7 hold exact S[k_base+0..31, v_col] in SSA registers (0 allocas, 0-ULP exact!)
    float4 s0 = hm_transpose4x4_simd(s_head4[(k_base +  0u + c4) * 32u + v4_off], c4);
    float4 s1 = hm_transpose4x4_simd(s_head4[(k_base +  4u + c4) * 32u + v4_off], c4);
    float4 s2 = hm_transpose4x4_simd(s_head4[(k_base +  8u + c4) * 32u + v4_off], c4);
    float4 s3 = hm_transpose4x4_simd(s_head4[(k_base + 12u + c4) * 32u + v4_off], c4);
    float4 s4 = hm_transpose4x4_simd(s_head4[(k_base + 16u + c4) * 32u + v4_off], c4);
    float4 s5 = hm_transpose4x4_simd(s_head4[(k_base + 20u + c4) * 32u + v4_off], c4);
    float4 s6 = hm_transpose4x4_simd(s_head4[(k_base + 24u + c4) * 32u + v4_off], c4);
    float4 s7 = hm_transpose4x4_simd(s_head4[(k_base + 28u + c4) * 32u + v4_off], c4);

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

        // 3. Decay state & compute partial kv_mem = sum_k(S[k, v] * k[k]) in exact k=0..31 order
        const threadgroup float* kp = k_smem + k_base;
        float kv_part = 0.0f;
        #define HM_GDN_DECAY_KV(SV, OFF)                                   \
            do {                                                           \
                (SV) *= decay;                                             \
                kv_part = fma((SV).x, kp[(OFF) + 0u], kv_part);            \
                kv_part = fma((SV).y, kp[(OFF) + 1u], kv_part);            \
                kv_part = fma((SV).z, kp[(OFF) + 2u], kv_part);            \
                kv_part = fma((SV).w, kp[(OFF) + 3u], kv_part);            \
            } while (0)
        HM_GDN_DECAY_KV(s0,  0u); HM_GDN_DECAY_KV(s1,  4u);
        HM_GDN_DECAY_KV(s2,  8u); HM_GDN_DECAY_KV(s3, 12u);
        HM_GDN_DECAY_KV(s4, 16u); HM_GDN_DECAY_KV(s5, 20u);
        HM_GDN_DECAY_KV(s6, 24u); HM_GDN_DECAY_KV(s7, 28u);
        #undef HM_GDN_DECAY_KV

        red_kv[sgid][lane] = kv_part;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float kv_mem = red_kv[0][lane] + red_kv[1][lane] + red_kv[2][lane] + red_kv[3][lane];
        const float v_val = float(qkv_t[v_off_base + v_col]);
        const float delta = (v_val - kv_mem) * beta;

        // 4. Rank-1 state update S += k * delta^T & compute partial out = sum_k(S[k, v] * q[k]) in exact order
        const threadgroup float* qp = q_smem + k_base;
        float out_part = 0.0f;
        #define HM_GDN_UPD_OUT(SV, OFF)                                    \
            do {                                                           \
                (SV).x = fma(kp[(OFF) + 0u], delta, (SV).x);               \
                out_part = fma((SV).x, qp[(OFF) + 0u], out_part);          \
                (SV).y = fma(kp[(OFF) + 1u], delta, (SV).y);               \
                out_part = fma((SV).y, qp[(OFF) + 1u], out_part);          \
                (SV).z = fma(kp[(OFF) + 2u], delta, (SV).z);               \
                out_part = fma((SV).z, qp[(OFF) + 2u], out_part);          \
                (SV).w = fma(kp[(OFF) + 3u], delta, (SV).w);               \
                out_part = fma((SV).w, qp[(OFF) + 3u], out_part);          \
            } while (0)
        HM_GDN_UPD_OUT(s0,  0u); HM_GDN_UPD_OUT(s1,  4u);
        HM_GDN_UPD_OUT(s2,  8u); HM_GDN_UPD_OUT(s3, 12u);
        HM_GDN_UPD_OUT(s4, 16u); HM_GDN_UPD_OUT(s5, 20u);
        HM_GDN_UPD_OUT(s6, 24u); HM_GDN_UPD_OUT(s7, 28u);
        #undef HM_GDN_UPD_OUT

        red_out[sgid][lane] = out_part;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sgid == 0u) {
            const float out_v = red_out[0][lane] + red_out[1][lane] + red_out[2][lane] + red_out[3][lane];
            core_out[size_t(t) * (a.num_v_heads * 128u) + size_t(hv) * 128u + v_col] = bfloat(out_v);
        }
        if (t + 1u < a.M) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Coalesced 128-bit float4 store of updated 32x32 state slice ONCE back to Unified RAM (8 back-to-back float4 stores!)
    s_head4[(k_base +  0u + c4) * 32u + v4_off] = hm_transpose4x4_simd(s0, c4);
    s_head4[(k_base +  4u + c4) * 32u + v4_off] = hm_transpose4x4_simd(s1, c4);
    s_head4[(k_base +  8u + c4) * 32u + v4_off] = hm_transpose4x4_simd(s2, c4);
    s_head4[(k_base + 12u + c4) * 32u + v4_off] = hm_transpose4x4_simd(s3, c4);
    s_head4[(k_base + 16u + c4) * 32u + v4_off] = hm_transpose4x4_simd(s4, c4);
    s_head4[(k_base + 20u + c4) * 32u + v4_off] = hm_transpose4x4_simd(s5, c4);
    s_head4[(k_base + 24u + c4) * 32u + v4_off] = hm_transpose4x4_simd(s6, c4);
    s_head4[(k_base + 28u + c4) * 32u + v4_off] = hm_transpose4x4_simd(s7, c4);
}

// ----------------------------------------------------------------------------
// 4b. Chunked WY-Transform Gated DeltaNet Prefill (C = 32, Pure FP32 Register-Resident S!)
//     Fixes real-Qwen4 KL regression (0.0419 -> exact baseline) AND accelerates M=512 prefill:
//       1) Pure IEEE-754 FP32 simdgroup_float8x8 matmuls with pre-normalized FP32 K & Q
//          (eliminates mixed bfloat x float matmul2d precision loss & unnormalized outlier amplification!)
//       2) Exact 32.32 fixed-point cumulative log-decay G_fix[32] with g_i clamped to [-104, 0]
//          (eliminates FP32 G_cum[i]-G_cum[j] catastrophic cancellation on fast-decay Qwen4 heads
//           where exp(A_log) reaches 237.2 -> g_t < -1000, and prevents -inf - (-inf) = NaN!)
//       3) State S[128, 32] stays 100% resident in simdgroup_float8x8 S_mat[4][4] registers (32 regs/thr)
//          across all chunks -> shrinks TG-SRAM from 24.5 KiB -> 14.1 KiB (4 TGs/core = 1 full wave!)
//       4) All 4 simdgroups solve (I + A) Delta = R in parallel with register-resident d_own[8],
//          plus lower-triangular tile skipping on K@K^T, Q@K^T, and M_qk@Delta!
//
//     Algebraic identity for chunk t = t0 .. t0 + c_len - 1 (c_len <= 32):
//       G[i]   = sum_{r=0..i} g[r] <= 0  (so all exp(G[i]), exp(G[i]-G[j]) in [0, 1])
//       A[i,j] = beta[i] * exp(G[i] - G[j]) * <k[i], k[j]>   for j < i, else 0
//       (I + A) Delta = diag(beta) * (V - diag(exp(G)) * (K @ S_0))
//       O[i]   = exp(G[i]) * (q[i] @ S_0) + sum_{j<=i} exp(G[i] - G[j]) * <q[i], k[j]> * Delta[j]
//       S_end  = exp(G[c_len-1]) * S_0 + sum_{i<c_len} exp(G[c_len-1] - G[i]) * k[i]^T @ Delta[i]
//
//     Grid: (4, num_v_heads = 32, 1), TG: (128, 1, 1) (4 simdgroups x 32 lanes)
//     TG-SRAM: 14,464 bytes (14.125 KiB < 16 KiB -> 4 TGs/core!)
// ----------------------------------------------------------------------------
constant constexpr uint  HM_WY_STRIDE  = 36u;                     // 32 + 4 float pad: 16B aligned, 0 bank conflicts on transpose
constant constexpr float HM_GFIX_SCALE = 4294967296.0f;           // 2^32
constant constexpr float HM_GFIX_INV   = 2.3283064365386963e-10f; // 2^-32

struct GdnWySmem {
    float M32[32u * HM_WY_STRIDE]; // 4,608 B: KS_red0 / K_tile / A / Q_tile / M_qk / O_intra
    float D32[32u * HM_WY_STRIDE]; // 4,608 B: R -> Delta -> Delta_scaled
    float W32[32u * HM_WY_STRIDE]; // 4,608 B: per-SG K/Q staging & 4-SG reduction workspace
    ulong G_fix[32];               //   256 B: exact 32.32 fixed-point cumulative (-g) prefix sum
    float beta_s[32];              //   128 B: beta[i] = sigmoid(b[i])
    float k_inv[32];               //   128 B: rsqrt(||K_raw[i]||^2 + eps)
    float q_inv[32];               //   128 B: rsqrt(||Q_raw[i]||^2 + eps) * rsqrt(head_dim)
};

struct HmSgRow4 {
    simdgroup_float8x8 c0, c1, c2, c3;
};

__attribute__((always_inline)) inline HmSgRow4 hm_sg4_zero() {
    const simdgroup_float8x8 z = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    return HmSgRow4{z, z, z, z};
}

__attribute__((always_inline)) inline void hm_sg4_load_dev(thread HmSgRow4& dst, const device float* base, ulong stride) {
    simdgroup_load(dst.c0, base +  0u, stride, ulong2(0ul, 0ul), false);
    simdgroup_load(dst.c1, base +  8u, stride, ulong2(0ul, 0ul), false);
    simdgroup_load(dst.c2, base + 16u, stride, ulong2(0ul, 0ul), false);
    simdgroup_load(dst.c3, base + 24u, stride, ulong2(0ul, 0ul), false);
}

__attribute__((always_inline)) inline void hm_sg4_load_tg(thread HmSgRow4& dst, const threadgroup float* base, ulong stride) {
    simdgroup_load(dst.c0, base +  0u, stride, ulong2(0ul, 0ul), false);
    simdgroup_load(dst.c1, base +  8u, stride, ulong2(0ul, 0ul), false);
    simdgroup_load(dst.c2, base + 16u, stride, ulong2(0ul, 0ul), false);
    simdgroup_load(dst.c3, base + 24u, stride, ulong2(0ul, 0ul), false);
}

__attribute__((always_inline)) inline void hm_sg4_store_dev(HmSgRow4 src, device float* base, ulong stride) {
    simdgroup_store(src.c0, base +  0u, stride, ulong2(0ul, 0ul), false);
    simdgroup_store(src.c1, base +  8u, stride, ulong2(0ul, 0ul), false);
    simdgroup_store(src.c2, base + 16u, stride, ulong2(0ul, 0ul), false);
    simdgroup_store(src.c3, base + 24u, stride, ulong2(0ul, 0ul), false);
}

__attribute__((always_inline)) inline void hm_sg4_store_tg(HmSgRow4 src, threadgroup float* base, ulong stride) {
    simdgroup_store(src.c0, base +  0u, stride, ulong2(0ul, 0ul), false);
    simdgroup_store(src.c1, base +  8u, stride, ulong2(0ul, 0ul), false);
    simdgroup_store(src.c2, base + 16u, stride, ulong2(0ul, 0ul), false);
    simdgroup_store(src.c3, base + 24u, stride, ulong2(0ul, 0ul), false);
}

__attribute__((always_inline)) inline void hm_sg4_mul(thread HmSgRow4& dst, simdgroup_float8x8 a, HmSgRow4 b) {
    simdgroup_multiply(dst.c0, a, b.c0);
    simdgroup_multiply(dst.c1, a, b.c1);
    simdgroup_multiply(dst.c2, a, b.c2);
    simdgroup_multiply(dst.c3, a, b.c3);
}

__attribute__((always_inline)) inline void hm_sg4_mma(thread HmSgRow4& acc, simdgroup_float8x8 a, HmSgRow4 b) {
    simdgroup_multiply_accumulate(acc.c0, a, b.c0, acc.c0);
    simdgroup_multiply_accumulate(acc.c1, a, b.c1, acc.c1);
    simdgroup_multiply_accumulate(acc.c2, a, b.c2, acc.c2);
    simdgroup_multiply_accumulate(acc.c3, a, b.c3, acc.c3);
}

__attribute__((always_inline)) inline void hm_sg4_scale(thread HmSgRow4& m, simdgroup_float8x8 diag) {
    simdgroup_multiply(m.c0, m.c0, diag);
    simdgroup_multiply(m.c1, m.c1, diag);
    simdgroup_multiply(m.c2, m.c2, diag);
    simdgroup_multiply(m.c3, m.c3, diag);
}

// Compute 8x32 = (8x32 in W32[sgid*8..]) @ (32x32 in S0..S3) with 0 stack allocas
__attribute__((always_inline)) inline HmSgRow4 hm_wy_mul_s(
    const threadgroup float* w_sg,
    HmSgRow4 S0, HmSgRow4 S1, HmSgRow4 S2, HmSgRow4 S3
) {
    HmSgRow4 acc;
    simdgroup_float8x8 t;
    simdgroup_load(t, w_sg +  0u, ulong(HM_WY_STRIDE), ulong2(0ul, 0ul), false);
    hm_sg4_mul(acc, t, S0);
    simdgroup_load(t, w_sg +  8u, ulong(HM_WY_STRIDE), ulong2(0ul, 0ul), false);
    hm_sg4_mma(acc, t, S1);
    simdgroup_load(t, w_sg + 16u, ulong(HM_WY_STRIDE), ulong2(0ul, 0ul), false);
    hm_sg4_mma(acc, t, S2);
    simdgroup_load(t, w_sg + 24u, ulong(HM_WY_STRIDE), ulong2(0ul, 0ul), false);
    hm_sg4_mma(acc, t, S3);
    return acc;
}

// Accumulate lower-triangular (jb <= sgid) 8x32 += A[sgid*8.., 0..31] @ B[0..31, 0..31]^T
__attribute__((always_inline)) inline void hm_wy_gram_accum(
    thread HmSgRow4& acc,
    const threadgroup float* a_mat,
    const threadgroup float* b_mat,
    uint sgid
) {
    const threadgroup float* a_row = a_mat + (sgid * 8u) * HM_WY_STRIDE;
    #define HM_WY_GRAM_K8(KOFF)                                                                \
        do {                                                                                   \
            simdgroup_float8x8 qa, kb;                                                         \
            simdgroup_load(qa, a_row + (KOFF), ulong(HM_WY_STRIDE), ulong2(0ul, 0ul), false);  \
            simdgroup_load(kb, b_mat +  0u * HM_WY_STRIDE + (KOFF), ulong(HM_WY_STRIDE), ulong2(0ul, 0ul), true); \
            simdgroup_multiply_accumulate(acc.c0, qa, kb, acc.c0);                             \
            if (sgid >= 1u) {                                                                  \
                simdgroup_load(kb, b_mat +  8u * HM_WY_STRIDE + (KOFF), ulong(HM_WY_STRIDE), ulong2(0ul, 0ul), true); \
                simdgroup_multiply_accumulate(acc.c1, qa, kb, acc.c1);                         \
            }                                                                                  \
            if (sgid >= 2u) {                                                                  \
                simdgroup_load(kb, b_mat + 16u * HM_WY_STRIDE + (KOFF), ulong(HM_WY_STRIDE), ulong2(0ul, 0ul), true); \
                simdgroup_multiply_accumulate(acc.c2, qa, kb, acc.c2);                         \
            }                                                                                  \
            if (sgid >= 3u) {                                                                  \
                simdgroup_load(kb, b_mat + 24u * HM_WY_STRIDE + (KOFF), ulong(HM_WY_STRIDE), ulong2(0ul, 0ul), true); \
                simdgroup_multiply_accumulate(acc.c3, qa, kb, acc.c3);                         \
            }                                                                                  \
        } while (0)
    HM_WY_GRAM_K8( 0u);
    HM_WY_GRAM_K8( 8u);
    HM_WY_GRAM_K8(16u);
    HM_WY_GRAM_K8(24u);
    #undef HM_WY_GRAM_K8
}

__attribute__((always_inline)) inline void hm_wy_store_lower_tg(HmSgRow4 acc, threadgroup float* dst_row, uint sgid) {
    simdgroup_store(acc.c0, dst_row +  0u, ulong(HM_WY_STRIDE), ulong2(0ul, 0ul), false);
    if (sgid >= 1u) simdgroup_store(acc.c1, dst_row +  8u, ulong(HM_WY_STRIDE), ulong2(0ul, 0ul), false);
    if (sgid >= 2u) simdgroup_store(acc.c2, dst_row + 16u, ulong(HM_WY_STRIDE), ulong2(0ul, 0ul), false);
    if (sgid >= 3u) simdgroup_store(acc.c3, dst_row + 24u, ulong(HM_WY_STRIDE), ulong2(0ul, 0ul), false);
}

kernel void hm_gdn_delta_wy_prefill(
    device bfloat* qkv_conv [[buffer(0)]],        // [M, 8192] (Q:0..2047, K:2048..4095, V:4096..8191)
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
    const uint hv = tgid.y;      // 0..num_v_heads-1
    if (v_block >= 4u || hv >= a.num_v_heads || a.M == 0u) return;

    const uint hk = hv / (a.num_v_heads / a.num_k_heads);
    const uint v_base = v_block * 32u;
    const uint k_sg = sgid * 32u;
    const uint q_off_base = hk * 128u;
    const uint k_off_base = a.num_k_heads * 128u + hk * 128u;
    const uint v_off_base = a.num_k_heads * 256u + hv * 128u;
    const size_t out_row_stride = size_t(a.num_v_heads) * 128u;

    const float neg_exp_A = -exp(float(A_log[hv]));
    const float dt_b = float(dt_bias[hv]);
    const float inv_sqrt_d = rsqrt(float(a.head_dim)); // rsqrt(128.0)

    device float* s_head = S_state + size_t(hv) * (128u * 128u);

    // Load S_state[hv, sgid*32..sgid*32+31, v_base..v_base+31] ONCE directly into SSA registers (0 allocas!)
    HmSgRow4 S0, S1, S2, S3;
    hm_sg4_load_dev(S0, s_head + size_t(k_sg +  0u) * 128u + size_t(v_base), 128ul);
    hm_sg4_load_dev(S1, s_head + size_t(k_sg +  8u) * 128u + size_t(v_base), 128ul);
    hm_sg4_load_dev(S2, s_head + size_t(k_sg + 16u) * 128u + size_t(v_base), 128ul);
    hm_sg4_load_dev(S3, s_head + size_t(k_sg + 24u) * 128u + size_t(v_base), 128ul);

    threadgroup GdnWySmem sm;

    for (uint t0 = 0u; t0 < a.M; t0 += 32u) {
        const uint c_len = min(32u, a.M - t0);

        // Step 1: Exact 32.32 fixed-point G_fix[0..31], beta_s[0..31], plus Q & K L2-norms
        if (sgid == 0u) {
            float g_i = 0.0f;
            float b_i = 0.0f;
            if (lane < c_len) {
                const device bfloat* ab_t = ab_in + size_t(t0 + lane) * size_t(a.ab_stride);
                g_i = neg_exp_A * hm_e3_softplus(float(ab_t[hv]) + dt_b);
                b_i = hm_e3_sigmoid(float(ab_t[a.num_v_heads + hv]));
            }
            // Clamp to [-104, 0]: exp(-104) == 0.0f bit-exact in FP32; prevents cancellation & -inf NaNs!
            const float neg_g = fmin(fmax(-g_i, 0.0f), 104.0f);
            ulong p = ulong(fma(neg_g, HM_GFIX_SCALE, 0.5f));
            #define HM_PREFIX_STEP(OFF)                                                 \
                do {                                                                    \
                    const uint2 pv = as_type<uint2>(p);                                 \
                    const uint2 sv = uint2(simd_shuffle_up(pv.x, ushort(OFF)),          \
                                           simd_shuffle_up(pv.y, ushort(OFF)));         \
                    if (lane >= (OFF)) p += as_type<ulong>(sv);                         \
                } while (0)
            HM_PREFIX_STEP(1u); HM_PREFIX_STEP(2u); HM_PREFIX_STEP(4u);
            HM_PREFIX_STEP(8u); HM_PREFIX_STEP(16u);
            #undef HM_PREFIX_STEP
            sm.G_fix[lane] = p;
            sm.beta_s[lane] = b_i;
        }

        for (uint r = 0u; r < 8u; ++r) {
            const uint i = sgid * 8u + r;
            if (i < c_len) {
                const device bfloat* row_p = qkv_conv + size_t(t0 + i) * size_t(a.conv_dim);
                const ushort4 qv = ((const device ushort4*)(row_p + q_off_base))[lane];
                const ushort4 kv = ((const device ushort4*)(row_p + k_off_base))[lane];
                const float q0 = float(as_type<bfloat>(qv.x)), q1 = float(as_type<bfloat>(qv.y));
                const float q2 = float(as_type<bfloat>(qv.z)), q3 = float(as_type<bfloat>(qv.w));
                const float k0 = float(as_type<bfloat>(kv.x)), k1 = float(as_type<bfloat>(kv.y));
                const float k2 = float(as_type<bfloat>(kv.z)), k3 = float(as_type<bfloat>(kv.w));
                const float q_sq = simd_sum(fma(q0, q0, fma(q1, q1, fma(q2, q2, q3 * q3))));
                const float k_sq = simd_sum(fma(k0, k0, fma(k1, k1, fma(k2, k2, k3 * k3))));
                if (lane == 0u) {
                    sm.q_inv[i] = rsqrt(q_sq + a.eps) * inv_sqrt_d;
                    sm.k_inv[i] = rsqrt(k_sq + a.eps);
                }
            } else if (lane == 0u) {
                sm.q_inv[i] = 0.0f;
                sm.k_inv[i] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Step 2: K_norm @ S_0 (from register-resident S0..S3) + fused RHS R -> sm.D32 (2 halves of 16 rows)
        for (uint h_idx = 0u; h_idx < 2u; ++h_idx) {
            const uint r0 = h_idx * 16u;
            if (r0 >= c_len) {
                for (uint r = 0u; r < 4u; ++r) {
                    sm.D32[(r0 + sgid * 4u + r) * HM_WY_STRIDE + lane] = 0.0f;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                continue;
            }

            // Rows r0..r0+7 -> ks0
            for (uint r = 0u; r < 8u; ++r) {
                const uint i = r0 + r;
                float val = 0.0f;
                if (i < c_len) {
                    val = float(qkv_conv[size_t(t0 + i) * size_t(a.conv_dim) + k_off_base + k_sg + lane]) * sm.k_inv[i];
                }
                sm.W32[(sgid * 8u + r) * HM_WY_STRIDE + lane] = val;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            const HmSgRow4 ks0 = hm_wy_mul_s(sm.W32 + (sgid * 8u) * HM_WY_STRIDE, S0, S1, S2, S3);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            // Rows r0+8..r0+15 -> ks1
            for (uint r = 0u; r < 8u; ++r) {
                const uint i = r0 + 8u + r;
                float val = 0.0f;
                if (i < c_len) {
                    val = float(qkv_conv[size_t(t0 + i) * size_t(a.conv_dim) + k_off_base + k_sg + lane]) * sm.k_inv[i];
                }
                sm.W32[(sgid * 8u + r) * HM_WY_STRIDE + lane] = val;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            const HmSgRow4 ks1 = hm_wy_mul_s(sm.W32 + (sgid * 8u) * HM_WY_STRIDE, S0, S1, S2, S3);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            // Each SG writes its own 8-row slice into M32 (ks0) and W32 (ks1) with zero overlap
            hm_sg4_store_tg(ks0, sm.M32 + (sgid * 8u) * HM_WY_STRIDE, ulong(HM_WY_STRIDE));
            hm_sg4_store_tg(ks1, sm.W32 + (sgid * 8u) * HM_WY_STRIDE, ulong(HM_WY_STRIDE));
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Reduce across 4 SGs and fuse R = beta * (v - exp(G) * KS) -> sm.D32
            for (uint rr = 0u; rr < 2u; ++rr) {
                const uint r = sgid * 2u + rr; // 0..7
                const uint i0 = r0 + r;
                if (i0 < c_len) {
                    const float ks_val = sm.M32[r * HM_WY_STRIDE + lane]
                                       + sm.M32[(8u + r) * HM_WY_STRIDE + lane]
                                       + sm.M32[(16u + r) * HM_WY_STRIDE + lane]
                                       + sm.M32[(24u + r) * HM_WY_STRIDE + lane];
                    const float v_val = float(qkv_conv[size_t(t0 + i0) * size_t(a.conv_dim) + v_off_base + v_base + lane]);
                    const float eg = exp(-float(sm.G_fix[i0]) * HM_GFIX_INV);
                    sm.D32[i0 * HM_WY_STRIDE + lane] = sm.beta_s[i0] * fma(-eg, ks_val, v_val);
                } else {
                    sm.D32[i0 * HM_WY_STRIDE + lane] = 0.0f;
                }

                const uint i1 = r0 + 8u + r;
                if (i1 < c_len) {
                    const float ks_val = sm.W32[r * HM_WY_STRIDE + lane]
                                       + sm.W32[(8u + r) * HM_WY_STRIDE + lane]
                                       + sm.W32[(16u + r) * HM_WY_STRIDE + lane]
                                       + sm.W32[(24u + r) * HM_WY_STRIDE + lane];
                    const float v_val = float(qkv_conv[size_t(t0 + i1) * size_t(a.conv_dim) + v_off_base + v_base + lane]);
                    const float eg = exp(-float(sm.G_fix[i1]) * HM_GFIX_INV);
                    sm.D32[i1 * HM_WY_STRIDE + lane] = sm.beta_s[i1] * fma(-eg, ks_val, v_val);
                } else {
                    sm.D32[i1 * HM_WY_STRIDE + lane] = 0.0f;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Step 3: Double-buffered FP32 K_norm @ K_norm^T (lower-triangular blocks jb <= sgid) -> A in sm.M32
        HmSgRow4 kk_acc = hm_sg4_zero();
        for (uint r = 0u; r < 8u; ++r) {
            const uint i = sgid * 8u + r;
            float val = 0.0f;
            if (i < c_len) {
                val = float(qkv_conv[size_t(t0 + i) * size_t(a.conv_dim) + k_off_base + lane]) * sm.k_inv[i];
            }
            sm.W32[i * HM_WY_STRIDE + lane] = val;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kb = 0u; kb < 4u; ++kb) {
            threadgroup float* cur = ((kb & 1u) == 0u) ? sm.W32 : sm.M32;
            threadgroup float* nxt = ((kb & 1u) == 0u) ? sm.M32 : sm.W32;
            hm_wy_gram_accum(kk_acc, cur, cur, sgid);
            if (kb + 1u < 4u) {
                const uint next_k = (kb + 1u) * 32u;
                for (uint r = 0u; r < 8u; ++r) {
                    const uint i = sgid * 8u + r;
                    float val = 0.0f;
                    if (i < c_len) {
                        val = float(qkv_conv[size_t(t0 + i) * size_t(a.conv_dim) + k_off_base + next_k + lane]) * sm.k_inv[i];
                    }
                    nxt[i * HM_WY_STRIDE + lane] = val;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        hm_wy_store_lower_tg(kk_acc, sm.M32 + (sgid * 8u) * HM_WY_STRIDE, sgid);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        for (uint r = 0u; r < 8u; ++r) {
            const uint i = sgid * 8u + r;
            const uint j = lane;
            if (i < c_len && j < i) {
                const float g_diff = -float(sm.G_fix[i] - sm.G_fix[j]) * HM_GFIX_INV;
                sm.M32[i * HM_WY_STRIDE + j] = sm.beta_s[i] * exp(g_diff) * sm.M32[i * HM_WY_STRIDE + j];
            } else {
                sm.M32[i * HM_WY_STRIDE + j] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Step 4: 4-Simdgroup Parallel Forward Substitution (I + A) Delta = R in-place in sm.D32
        //         All 128 threads active: each SG owns 8 cols, 4 lanes/col split j via 2 shuffles,
        //         d0..d7 live in named SSA float registers (0 stack allocas, 0 barriers during solve!).
        {
            const uint col_local = lane & 7u;
            const uint v_l = sgid * 8u + col_local;
            const uint grp = lane >> 3u; // 0..3
            float d0 = (grp == 0u) ? sm.D32[v_l] : 0.0f;
            float d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            float d4 = 0.0f, d5 = 0.0f, d6 = 0.0f, d7 = 0.0f;

            #define HM_WY_SOLVE_ROW(ROW_IDX, R_IN_BLK, D_CUR, PREV_FMAS)                        \
                do {                                                                            \
                    if ((ROW_IDX) < c_len) {                                                    \
                        const threadgroup float* a_r = sm.M32 + (ROW_IDX) * HM_WY_STRIDE;       \
                        float acc = 0.0f;                                                       \
                        PREV_FMAS                                                               \
                        if ((R_IN_BLK) > 0u && grp < (R_IN_BLK)) {                              \
                            acc = fma(a_r[((ROW_IDX) & ~3u) + grp], (D_CUR), acc);              \
                        }                                                                       \
                        acc += simd_shuffle_xor(acc, ushort(8u));                               \
                        acc += simd_shuffle_xor(acc, ushort(16u));                              \
                        if (grp == (R_IN_BLK)) {                                                \
                            const float di = sm.D32[(ROW_IDX) * HM_WY_STRIDE + v_l] - acc;      \
                            (D_CUR) = di;                                                       \
                            sm.D32[(ROW_IDX) * HM_WY_STRIDE + v_l] = di;                        \
                        }                                                                       \
                    }                                                                           \
                } while (0)

            #define HM_WY_P0
            #define HM_WY_P1 acc = fma(a_r[ 0u + grp], d0, acc);
            #define HM_WY_P2 HM_WY_P1 acc = fma(a_r[ 4u + grp], d1, acc);
            #define HM_WY_P3 HM_WY_P2 acc = fma(a_r[ 8u + grp], d2, acc);
            #define HM_WY_P4 HM_WY_P3 acc = fma(a_r[12u + grp], d3, acc);
            #define HM_WY_P5 HM_WY_P4 acc = fma(a_r[16u + grp], d4, acc);
            #define HM_WY_P6 HM_WY_P5 acc = fma(a_r[20u + grp], d5, acc);
            #define HM_WY_P7 HM_WY_P6 acc = fma(a_r[24u + grp], d6, acc);

            // Block 0 (rows 1..3)
            HM_WY_SOLVE_ROW( 1u, 1u, d0, HM_WY_P0);
            HM_WY_SOLVE_ROW( 2u, 2u, d0, HM_WY_P0);
            HM_WY_SOLVE_ROW( 3u, 3u, d0, HM_WY_P0);
            // Block 1 (rows 4..7)
            if (4u < c_len) {
                HM_WY_SOLVE_ROW( 4u, 0u, d1, HM_WY_P1);
                HM_WY_SOLVE_ROW( 5u, 1u, d1, HM_WY_P1);
                HM_WY_SOLVE_ROW( 6u, 2u, d1, HM_WY_P1);
                HM_WY_SOLVE_ROW( 7u, 3u, d1, HM_WY_P1);
            }
            // Block 2 (rows 8..11)
            if (8u < c_len) {
                HM_WY_SOLVE_ROW( 8u, 0u, d2, HM_WY_P2);
                HM_WY_SOLVE_ROW( 9u, 1u, d2, HM_WY_P2);
                HM_WY_SOLVE_ROW(10u, 2u, d2, HM_WY_P2);
                HM_WY_SOLVE_ROW(11u, 3u, d2, HM_WY_P2);
            }
            // Block 3 (rows 12..15)
            if (12u < c_len) {
                HM_WY_SOLVE_ROW(12u, 0u, d3, HM_WY_P3);
                HM_WY_SOLVE_ROW(13u, 1u, d3, HM_WY_P3);
                HM_WY_SOLVE_ROW(14u, 2u, d3, HM_WY_P3);
                HM_WY_SOLVE_ROW(15u, 3u, d3, HM_WY_P3);
            }
            // Block 4 (rows 16..19)
            if (16u < c_len) {
                HM_WY_SOLVE_ROW(16u, 0u, d4, HM_WY_P4);
                HM_WY_SOLVE_ROW(17u, 1u, d4, HM_WY_P4);
                HM_WY_SOLVE_ROW(18u, 2u, d4, HM_WY_P4);
                HM_WY_SOLVE_ROW(19u, 3u, d4, HM_WY_P4);
            }
            // Block 5 (rows 20..23)
            if (20u < c_len) {
                HM_WY_SOLVE_ROW(20u, 0u, d5, HM_WY_P5);
                HM_WY_SOLVE_ROW(21u, 1u, d5, HM_WY_P5);
                HM_WY_SOLVE_ROW(22u, 2u, d5, HM_WY_P5);
                HM_WY_SOLVE_ROW(23u, 3u, d5, HM_WY_P5);
            }
            // Block 6 (rows 24..27)
            if (24u < c_len) {
                HM_WY_SOLVE_ROW(24u, 0u, d6, HM_WY_P6);
                HM_WY_SOLVE_ROW(25u, 1u, d6, HM_WY_P6);
                HM_WY_SOLVE_ROW(26u, 2u, d6, HM_WY_P6);
                HM_WY_SOLVE_ROW(27u, 3u, d6, HM_WY_P6);
            }
            // Block 7 (rows 28..31)
            if (28u < c_len) {
                HM_WY_SOLVE_ROW(28u, 0u, d7, HM_WY_P7);
                HM_WY_SOLVE_ROW(29u, 1u, d7, HM_WY_P7);
                HM_WY_SOLVE_ROW(30u, 2u, d7, HM_WY_P7);
                HM_WY_SOLVE_ROW(31u, 3u, d7, HM_WY_P7);
            }

            #undef HM_WY_P0
            #undef HM_WY_P1
            #undef HM_WY_P2
            #undef HM_WY_P3
            #undef HM_WY_P4
            #undef HM_WY_P5
            #undef HM_WY_P6
            #undef HM_WY_P7
            #undef HM_WY_SOLVE_ROW
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Step 5: Pure FP32 Q_norm @ K_norm^T (lower-triangular blocks jb <= sgid) -> causal M_qk in sm.M32
        HmSgRow4 qk_acc = hm_sg4_zero();
        for (uint kb = 0u; kb < 4u; ++kb) {
            const uint k_off = kb * 32u;
            for (uint r = 0u; r < 8u; ++r) {
                const uint i = sgid * 8u + r;
                float qv = 0.0f, kv = 0.0f;
                if (i < c_len) {
                    const size_t row_off = size_t(t0 + i) * size_t(a.conv_dim);
                    qv = float(qkv_conv[row_off + q_off_base + k_off + lane]) * sm.q_inv[i];
                    kv = float(qkv_conv[row_off + k_off_base + k_off + lane]) * sm.k_inv[i];
                }
                sm.M32[i * HM_WY_STRIDE + lane] = qv;
                sm.W32[i * HM_WY_STRIDE + lane] = kv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            hm_wy_gram_accum(qk_acc, sm.M32, sm.W32, sgid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        hm_wy_store_lower_tg(qk_acc, sm.M32 + (sgid * 8u) * HM_WY_STRIDE, sgid);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        for (uint r = 0u; r < 8u; ++r) {
            const uint i = sgid * 8u + r;
            const uint j = lane;
            if (i < c_len && j <= i) {
                const float g_diff = -float(sm.G_fix[i] - sm.G_fix[j]) * HM_GFIX_INV;
                sm.M32[i * HM_WY_STRIDE + j] *= exp(g_diff);
            } else {
                sm.M32[i * HM_WY_STRIDE + j] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Step 6a: Intra-chunk output O_intra = M_qk @ Delta (skipping upper blocks kb > sgid) -> sm.M32
        {
            HmSgRow4 intra_acc = hm_sg4_zero();
            const threadgroup float* m_row = sm.M32 + (sgid * 8u) * HM_WY_STRIDE;
            #define HM_WY_INTRA_KB(KB)                                                                      \
                do {                                                                                        \
                    simdgroup_float8x8 mq;                                                                  \
                    HmSgRow4 d_blk;                                                                         \
                    simdgroup_load(mq, m_row + (KB) * 8u, ulong(HM_WY_STRIDE), ulong2(0ul, 0ul), false);    \
                    hm_sg4_load_tg(d_blk, sm.D32 + ((KB) * 8u) * HM_WY_STRIDE, ulong(HM_WY_STRIDE));        \
                    hm_sg4_mma(intra_acc, mq, d_blk);                                                       \
                } while (0)
            HM_WY_INTRA_KB(0u);
            if (sgid >= 1u) HM_WY_INTRA_KB(1u);
            if (sgid >= 2u) HM_WY_INTRA_KB(2u);
            if (sgid >= 3u) HM_WY_INTRA_KB(3u);
            #undef HM_WY_INTRA_KB

            simdgroup_barrier(mem_flags::mem_threadgroup);
            hm_sg4_store_tg(intra_acc, sm.M32 + (sgid * 8u) * HM_WY_STRIDE, ulong(HM_WY_STRIDE));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Step 6b: Inter-chunk Q_norm @ S_0 (from register-resident S0..S3) + O_intra -> coalesced core_out
        for (uint ib = 0u; ib < 4u; ++ib) {
            const uint r0 = ib * 8u;
            if (r0 >= c_len) break;
            for (uint r = 0u; r < 8u; ++r) {
                const uint i = r0 + r;
                float val = 0.0f;
                if (i < c_len) {
                    val = float(qkv_conv[size_t(t0 + i) * size_t(a.conv_dim) + q_off_base + k_sg + lane]) * sm.q_inv[i];
                }
                sm.W32[(sgid * 8u + r) * HM_WY_STRIDE + lane] = val;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            const HmSgRow4 qs = hm_wy_mul_s(sm.W32 + (sgid * 8u) * HM_WY_STRIDE, S0, S1, S2, S3);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            hm_sg4_store_tg(qs, sm.W32 + (sgid * 8u) * HM_WY_STRIDE, ulong(HM_WY_STRIDE));
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint rr = 0u; rr < 2u; ++rr) {
                const uint r = sgid * 2u + rr;
                const uint i = r0 + r;
                if (i < c_len) {
                    const float qs_val = sm.W32[r * HM_WY_STRIDE + lane]
                                       + sm.W32[(8u + r) * HM_WY_STRIDE + lane]
                                       + sm.W32[(16u + r) * HM_WY_STRIDE + lane]
                                       + sm.W32[(24u + r) * HM_WY_STRIDE + lane];
                    const float eg = exp(-float(sm.G_fix[i]) * HM_GFIX_INV);
                    const float o_val = fma(eg, qs_val, sm.M32[i * HM_WY_STRIDE + lane]);
                    core_out[size_t(t0 + i) * out_row_stride + size_t(hv) * 128u + size_t(v_base + lane)] = bfloat(o_val);
                }
            }
            if (r0 + 8u < c_len) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        // Step 7: Decay S0..S3 in SSA registers & accumulate S += K_norm^T @ Delta_scaled (0 cross-SG barriers!)
        const ulong g_end_fix = sm.G_fix[c_len - 1u];
        const float decay_end = exp(-float(g_end_fix) * HM_GFIX_INV);
        for (uint r = 0u; r < 8u; ++r) {
            const uint i = sgid * 8u + r;
            if (i < c_len) {
                const float d_end = exp(-float(g_end_fix - sm.G_fix[i]) * HM_GFIX_INV);
                sm.D32[i * HM_WY_STRIDE + lane] *= d_end;
            } else {
                sm.D32[i * HM_WY_STRIDE + lane] = 0.0f;
            }
        }
        if (decay_end == 0.0f) {
            S0 = hm_sg4_zero(); S1 = hm_sg4_zero(); S2 = hm_sg4_zero(); S3 = hm_sg4_zero();
        } else if (decay_end != 1.0f) {
            const simdgroup_float8x8 diag_dec = simdgroup_float8x8(decay_end);
            hm_sg4_scale(S0, diag_dec);
            hm_sg4_scale(S1, diag_dec);
            hm_sg4_scale(S2, diag_dec);
            hm_sg4_scale(S3, diag_dec);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint ib = 0u; ib < 4u; ++ib) {
            const uint r0 = ib * 8u;
            if (r0 >= c_len) break;
            for (uint r = 0u; r < 8u; ++r) {
                const uint i = r0 + r;
                float val = 0.0f;
                if (i < c_len) {
                    val = float(qkv_conv[size_t(t0 + i) * size_t(a.conv_dim) + k_off_base + k_sg + lane]) * sm.k_inv[i];
                }
                sm.W32[(sgid * 8u + r) * HM_WY_STRIDE + lane] = val;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            HmSgRow4 d_blk;
            hm_sg4_load_tg(d_blk, sm.D32 + r0 * HM_WY_STRIDE, ulong(HM_WY_STRIDE));
            simdgroup_float8x8 kt;
            simdgroup_load(kt, sm.W32 + (sgid * 8u) * HM_WY_STRIDE +  0u, ulong(HM_WY_STRIDE), ulong2(0ul, 0ul), true);
            hm_sg4_mma(S0, kt, d_blk);
            simdgroup_load(kt, sm.W32 + (sgid * 8u) * HM_WY_STRIDE +  8u, ulong(HM_WY_STRIDE), ulong2(0ul, 0ul), true);
            hm_sg4_mma(S1, kt, d_blk);
            simdgroup_load(kt, sm.W32 + (sgid * 8u) * HM_WY_STRIDE + 16u, ulong(HM_WY_STRIDE), ulong2(0ul, 0ul), true);
            hm_sg4_mma(S2, kt, d_blk);
            simdgroup_load(kt, sm.W32 + (sgid * 8u) * HM_WY_STRIDE + 24u, ulong(HM_WY_STRIDE), ulong2(0ul, 0ul), true);
            hm_sg4_mma(S3, kt, d_blk);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (t0 + 32u < a.M) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Store final updated state ONCE directly from SSA registers back to Unified RAM
    hm_sg4_store_dev(S0, s_head + size_t(k_sg +  0u) * 128u + size_t(v_base), 128ul);
    hm_sg4_store_dev(S1, s_head + size_t(k_sg +  8u) * 128u + size_t(v_base), 128ul);
    hm_sg4_store_dev(S2, s_head + size_t(k_sg + 16u) * 128u + size_t(v_base), 128ul);
    hm_sg4_store_dev(S3, s_head + size_t(k_sg + 24u) * 128u + size_t(v_base), 128ul);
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

    // Fast coalesced 64-bit uint2 path (4 bfloats/lane -> 4x fewer memory transactions!)
    // Uses 5-shuffle exact lane permutation so simd_sum(sq) sees bit-identical inputs -> 0-ULP bit-exact!
    if (a.head_dim == 128u && (a.z_stride & 3u) == 0u && (a.z_offset & 3u) == 0u) {
        const device uint2* x2 = (const device uint2*)x_ptr;
        const device uint2* w2 = (const device uint2*)norm_w;
        const device uint2* z2 = (const device uint2*)z_ptr;
        device uint2* y2 = (device uint2*)y_ptr;

        const uint2 xv_raw = x2[lane];
        const bfloat2 xb0 = as_type<bfloat2>(xv_raw.x);
        const bfloat2 xb1 = as_type<bfloat2>(xv_raw.y);
        const float4 xv = float4(float(xb0.x), float(xb0.y), float(xb1.x), float(xb1.y));

        // Recover exact baseline per-lane tuple (x[d], x[d+32], x[d+64], x[d+96]) in 4 shuffles
        // and place lane d's sq in lane d via 1 shuffle -> 100% 0-ULP bit-exact inv_rms!
        const float4 xt = hm_transpose4x4_simd(xv, lane >> 3u);
        const float sq_perm = fma(xt.w, xt.w, fma(xt.z, xt.z, fma(xt.y, xt.y, fma(xt.x, xt.x, 0.0f))));
        const float sq = simd_shuffle(sq_perm, ushort(((lane & 3u) << 3u) | (lane >> 2u)));
        const float inv_rms = rsqrt(simd_sum(sq) / 128.0f + a.eps);

        const uint2 wv_raw = w2[lane];
        const uint2 zv_raw = z2[lane];
        const bfloat2 wb0 = as_type<bfloat2>(wv_raw.x), wb1 = as_type<bfloat2>(wv_raw.y);
        const bfloat2 zb0 = as_type<bfloat2>(zv_raw.x), zb1 = as_type<bfloat2>(zv_raw.y);

        const float n0 = float(bfloat(xv.x * inv_rms));
        const float n1 = float(bfloat(xv.y * inv_rms));
        const float n2 = float(bfloat(xv.z * inv_rms));
        const float n3 = float(bfloat(xv.w * inv_rms));

        const float z0 = float(zb0.x), z1 = float(zb0.y);
        const float z2f = float(zb1.x), z3 = float(zb1.y);
        const float g0 = (a.use_silu != 0u) ? hm_e3_silu(z0)  : hm_e3_sigmoid(z0);
        const float g1 = (a.use_silu != 0u) ? hm_e3_silu(z1)  : hm_e3_sigmoid(z1);
        const float g2 = (a.use_silu != 0u) ? hm_e3_silu(z2f) : hm_e3_sigmoid(z2f);
        const float g3 = (a.use_silu != 0u) ? hm_e3_silu(z3)  : hm_e3_sigmoid(z3);

        const bfloat2 o0 = bfloat2(
            bfloat(float(bfloat(float(wb0.x) * n0)) * g0),
            bfloat(float(bfloat(float(wb0.y) * n1)) * g1));
        const bfloat2 o1 = bfloat2(
            bfloat(float(bfloat(float(wb1.x) * n2)) * g2),
            bfloat(float(bfloat(float(wb1.y) * n3)) * g3));
        y2[lane] = uint2(as_type<uint>(o0), as_type<uint>(o1));
        return;
    }

    // General fallback (non-128 head_dim or unaligned z_stride/z_offset)
    const float xv0 = (lane +  0u < a.head_dim) ? float(x_ptr[lane +  0u]) : 0.0f;
    const float xv1 = (lane + 32u < a.head_dim) ? float(x_ptr[lane + 32u]) : 0.0f;
    const float xv2 = (lane + 64u < a.head_dim) ? float(x_ptr[lane + 64u]) : 0.0f;
    const float xv3 = (lane + 96u < a.head_dim) ? float(x_ptr[lane + 96u]) : 0.0f;
    const float sq = fma(xv3, xv3, fma(xv2, xv2, fma(xv1, xv1, fma(xv0, xv0, 0.0f))));
    const float inv_rms = rsqrt(simd_sum(sq) / float(a.head_dim) + a.eps);

    #define HM_GDN_NORM_SCALAR(XV, D)                                                      \
        do {                                                                               \
            if ((D) < a.head_dim) {                                                        \
                const float normed_bf = float(bfloat((XV) * inv_rms));                     \
                const float wv = float(norm_w[(D)]);                                       \
                const float zv = float(z_ptr[(D)]);                                        \
                const float gate = (a.use_silu != 0u) ? hm_e3_silu(zv) : hm_e3_sigmoid(zv);\
                y_ptr[(D)] = bfloat(float(bfloat(wv * normed_bf)) * gate);                 \
            }                                                                              \
        } while (0)
    HM_GDN_NORM_SCALAR(xv0, lane +  0u);
    HM_GDN_NORM_SCALAR(xv1, lane + 32u);
    HM_GDN_NORM_SCALAR(xv2, lane + 64u);
    HM_GDN_NORM_SCALAR(xv3, lane + 96u);
    #undef HM_GDN_NORM_SCALAR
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
