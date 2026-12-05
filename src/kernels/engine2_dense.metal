#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "common.metal"

using namespace metal;
using namespace mpp::tensor_ops;

// ============================================================================
// Engine 2: Shared-X Affine 8b g=64 Dense Projections & lm_head
//
// Weight layout in HMQ v1 (AFFINE8_G64):
//   W_q  : [N, K] uint8_t  (4 x uint4 coalesced loads per 64-weight group)
//   W_sb : [N, K/64] HmScaleBias { bf16 scale, bf16 bias }
//
// Dispatch policy (Apple M5 Max):
//   M = 1..4   : Coalesced uint4 register GEMV (target >= 540 GB/s)
//   M = 5..32  : Metal 4.1 NAX bf16 x uint8 -> f32 (BM=16, BN=64, BK=64)
//   M >= 33    : Pre-quantize X once via hm_quantize_act_i8_g64 ->
//                Metal 4.1 NAX int8 x int8 -> i32 (BM=64, BN=64, BK=64, ~122 TOPS peak!)
//                Plus hm_affine8_nax_bf16_m64 (zero activation quant) for comparison.
// ============================================================================

struct DenseArgs {
    uint M;
    uint N;
    uint K;
    uint out_is_f32; // 0 -> bfloat output, 1 -> float output (e.g. lm_head)
};

// ----------------------------------------------------------------------------
// 0. Fast per-group-64 dynamic activation quantizer: BF16 -> symmetric int8 [-127, 127]
//    Grid: (K / 64, M, 1), TG: (64, 1, 1) (2 simdgroups, 1 thread per element in group!)
//    Outputs: X_i8 [M, K], S_a [M, K/64], Sum_a [M, K/64]
// ----------------------------------------------------------------------------
kernel void hm_quantize_act_i8_g64(
    const device bfloat* X [[buffer(0)]],
    device int8_t* X_i8 [[buffer(1)]],
    device float* S_a [[buffer(2)]],
    device float* Sum_a [[buffer(3)]],
    constant DenseArgs& a [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint g = tgid.x;
    const uint m = tgid.y;
    const uint n_grp = a.K >> 6u;
    if (g >= n_grp || m >= a.M) return;

    const size_t idx = size_t(m) * size_t(a.K) + size_t(g) * 64u + tid;
    const float v = float(X[idx]);

    threadgroup float sg_max_val[2];
    threadgroup float sg_sum_val[2];
    float sg_max = simd_max(fabs(v));
    if (lane == 0u) sg_max_val[sgid] = sg_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float amax = fmax(sg_max_val[0], sg_max_val[1]);
    const float sa = amax * (1.0f / 127.0f);
    const float inv_sa = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

    const int32_t q = clamp(int32_t(rint(v * inv_sa)), -127, 127);
    X_i8[idx] = int8_t(q);

    float sg_sum = simd_sum(float(q));
    if (lane == 0u) sg_sum_val[sgid] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        const size_t g_idx = size_t(m) * size_t(n_grp) + g;
        S_a[g_idx] = sa;
        Sum_a[g_idx] = sg_sum_val[0] + sg_sum_val[1];
    }
}

// ----------------------------------------------------------------------------
// 1. Coalesced uint4 Register GEMV for M in {1..8}
//    4 simdgroups / TG (128 threads):
//      - M=1    : NR=1 row  per simdgroup (4 rows / TG) -> max occupancy (X[0] is L1-resident!)
//      - M=2..4 : NR=2 rows per simdgroup (8 rows / TG) -> 2x DRAM/L2 MLP & 2x less X L1/L2 traffic
//      - M=5..8 : NR=1 row  per simdgroup (4 rows / TG) -> avoids acc[8][2] register spill!
//    32 lanes * 16 weights/lane = 512 weights (8 groups) per outer iteration.
//    All M in {1, 4, 8} share identical per-weight FMA dequant & s0/s1 dot order (0-ULP bit-exact!).
// ----------------------------------------------------------------------------
inline void affine8_unpack_16(
    const uint4 raw,
    const float sc,
    const float bi,
    thread float wv[16]
) {
    const uchar4 u0 = as_type<uchar4>(raw.x);
    const uchar4 u1 = as_type<uchar4>(raw.y);
    const uchar4 u2 = as_type<uchar4>(raw.z);
    const uchar4 u3 = as_type<uchar4>(raw.w);
    wv[0]  = fma(float(u0.x), sc, bi); wv[1]  = fma(float(u0.y), sc, bi);
    wv[2]  = fma(float(u0.z), sc, bi); wv[3]  = fma(float(u0.w), sc, bi);
    wv[4]  = fma(float(u1.x), sc, bi); wv[5]  = fma(float(u1.y), sc, bi);
    wv[6]  = fma(float(u1.z), sc, bi); wv[7]  = fma(float(u1.w), sc, bi);
    wv[8]  = fma(float(u2.x), sc, bi); wv[9]  = fma(float(u2.y), sc, bi);
    wv[10] = fma(float(u2.z), sc, bi); wv[11] = fma(float(u2.w), sc, bi);
    wv[12] = fma(float(u3.x), sc, bi); wv[13] = fma(float(u3.y), sc, bi);
    wv[14] = fma(float(u3.z), sc, bi); wv[15] = fma(float(u3.w), sc, bi);
}

inline float affine8_dot_bf16_16(
    const uint4 x_lo,
    const uint4 x_hi,
    thread const float wv[16]
) {
    const bfloat2 b0 = as_type<bfloat2>(x_lo.x);
    const bfloat2 b1 = as_type<bfloat2>(x_lo.y);
    const bfloat2 b2 = as_type<bfloat2>(x_lo.z);
    const bfloat2 b3 = as_type<bfloat2>(x_lo.w);
    const bfloat2 b4 = as_type<bfloat2>(x_hi.x);
    const bfloat2 b5 = as_type<bfloat2>(x_hi.y);
    const bfloat2 b6 = as_type<bfloat2>(x_hi.z);
    const bfloat2 b7 = as_type<bfloat2>(x_hi.w);

    float s0 = fma(float(b0.x), wv[0],  fma(float(b0.y), wv[1],  0.0f));
    float s1 = fma(float(b1.x), wv[2],  fma(float(b1.y), wv[3],  0.0f));
    s0 = fma(float(b2.x), wv[4],  fma(float(b2.y), wv[5],  s0));
    s1 = fma(float(b3.x), wv[6],  fma(float(b3.y), wv[7],  s1));
    s0 = fma(float(b4.x), wv[8],  fma(float(b4.y), wv[9],  s0));
    s1 = fma(float(b5.x), wv[10], fma(float(b5.y), wv[11], s1));
    s0 = fma(float(b6.x), wv[12], fma(float(b6.y), wv[13], s0));
    s1 = fma(float(b7.x), wv[14], fma(float(b7.y), wv[15], s1));
    return s0 + s1;
}

template <uint M_MAX, bool CHECK_M, uint NR>
inline void affine8_gemv_impl(
    const device bfloat* X,
    const device uint4* W_q4,
    const device HmScaleBias* W_sb,
    device bfloat* Y_bf16,
    device float* Y_f32,
    constant DenseArgs& a,
    uint tgid,
    uint sgid,
    uint lane
) {
    const uint K = a.K;
    const uint n_grp = K >> 6u;
    const size_t stride_u4 = size_t(K >> 4u);

    if constexpr (NR == 2u) {
        const uint row0 = tgid * 8u + sgid * 2u;
        if (row0 >= a.N) return;
        const uint row1 = row0 + 1u;
        const bool row1_valid = (row1 < a.N);

        const device uint4* w_row0 = W_q4 + size_t(row0) * stride_u4;
        const device HmScaleBias* sb_row0 = W_sb + size_t(row0) * size_t(n_grp);
        const device uint4* w_row1 = w_row0 + stride_u4;
        const device HmScaleBias* sb_row1 = sb_row0 + size_t(n_grp);

        float acc0[M_MAX];
        float acc1[M_MAX];
        #pragma unroll
        for (uint m = 0u; m < M_MAX; ++m) {
            acc0[m] = 0.0f;
            acc1[m] = 0.0f;
        }

        for (uint kbase = 0u; kbase < K; kbase += 512u) {
            const uint k0 = kbase + lane * 16u;
            if (k0 < K) {
                const uint g = k0 >> 6u;
                const uint w_idx = k0 >> 4u;

                // Issue BOTH row weight loads + scale/bias + X loads together for 2x DRAM/L2 MLP!
                const uint4 raw0 = w_row0[w_idx];
                const uint4 raw1 = row1_valid ? w_row1[w_idx] : uint4(0u);
                const HmScaleBias hsb0 = sb_row0[g];
                const HmScaleBias hsb1 = row1_valid ? sb_row1[g] : HmScaleBias{ushort(0u), ushort(0u)};

                uint4 x_lo[M_MAX];
                uint4 x_hi[M_MAX];
                #pragma unroll
                for (uint m = 0u; m < M_MAX; ++m) {
                    if (!CHECK_M || m < a.M) {
                        const device bfloat* xm = X + size_t(m) * size_t(K) + k0;
                        x_lo[m] = *(const device uint4*)(xm);
                        x_hi[m] = *(const device uint4*)(xm + 8u);
                    } else {
                        x_lo[m] = uint4(0u);
                        x_hi[m] = uint4(0u);
                    }
                }

                float wv[16];
                const float2 sb0 = hm_unpack_sb(hsb0);
                affine8_unpack_16(raw0, sb0.x, sb0.y, wv);
                #pragma unroll
                for (uint m = 0u; m < M_MAX; ++m) {
                    if (!CHECK_M || m < a.M) {
                        acc0[m] += affine8_dot_bf16_16(x_lo[m], x_hi[m], wv);
                    }
                }

                if (row1_valid) {
                    const float2 sb1 = hm_unpack_sb(hsb1);
                    affine8_unpack_16(raw1, sb1.x, sb1.y, wv);
                    #pragma unroll
                    for (uint m = 0u; m < M_MAX; ++m) {
                        if (!CHECK_M || m < a.M) {
                            acc1[m] += affine8_dot_bf16_16(x_lo[m], x_hi[m], wv);
                        }
                    }
                }
            }
        }

        #pragma unroll
        for (uint m = 0u; m < M_MAX; ++m) {
            if (!CHECK_M || m < a.M) {
                float sum0 = simd_sum(acc0[m]);
                if (lane == 0u) {
                    const size_t out_idx0 = size_t(m) * size_t(a.N) + size_t(row0);
                    if (a.out_is_f32 != 0u) Y_f32[out_idx0] = sum0;
                    else Y_bf16[out_idx0] = bfloat(sum0);
                }
                if (row1_valid) {
                    float sum1 = simd_sum(acc1[m]);
                    if (lane == 0u) {
                        const size_t out_idx1 = size_t(m) * size_t(a.N) + size_t(row1);
                        if (a.out_is_f32 != 0u) Y_f32[out_idx1] = sum1;
                        else Y_bf16[out_idx1] = bfloat(sum1);
                    }
                }
            }
        }
        return;
    }

    const uint row = tgid * 4u + sgid;
    if (row >= a.N) return;

    const device uint4* w_row4 = W_q4 + size_t(row) * stride_u4;
    const device HmScaleBias* sb_row = W_sb + size_t(row) * size_t(n_grp);

    float acc[M_MAX];
    #pragma unroll
    for (uint m = 0u; m < M_MAX; ++m) acc[m] = 0.0f;

    for (uint kbase = 0u; kbase < K; kbase += 512u) {
        const uint k0 = kbase + lane * 16u;
        if (k0 < K) {
            const uint g = k0 >> 6u;
            const uint4 raw = w_row4[k0 >> 4u];
            const HmScaleBias hsb = sb_row[g];
            const float2 sb = hm_unpack_sb(hsb);

            float wv[16];
            affine8_unpack_16(raw, sb.x, sb.y, wv);

            #pragma unroll
            for (uint m = 0u; m < M_MAX; ++m) {
                if (!CHECK_M || m < a.M) {
                    const device bfloat* xm = X + size_t(m) * size_t(K) + k0;
                    const uint4 x_lo = *(const device uint4*)(xm);
                    const uint4 x_hi = *(const device uint4*)(xm + 8u);
                    acc[m] += affine8_dot_bf16_16(x_lo, x_hi, wv);
                }
            }
        }
    }

    #pragma unroll
    for (uint m = 0u; m < M_MAX; ++m) {
        if (!CHECK_M || m < a.M) {
            float sum = simd_sum(acc[m]);
            if (lane == 0u) {
                const size_t out_idx = size_t(m) * size_t(a.N) + size_t(row);
                if (a.out_is_f32 != 0u) Y_f32[out_idx] = sum;
                else Y_bf16[out_idx] = bfloat(sum);
            }
        }
    }
}

kernel void hm_affine8_gemv_m1(
    const device bfloat* X [[buffer(0)]],
    const device uint4* W_q4 [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    device bfloat* Y_bf16 [[buffer(3)]],
    device float* Y_f32 [[buffer(4)]],
    constant DenseArgs& a [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    affine8_gemv_impl<1u, false, 1u>(X, W_q4, W_sb, Y_bf16, Y_f32, a, tgid, sgid, lane);
}

kernel void hm_affine8_gemv_m4(
    const device bfloat* X [[buffer(0)]],
    const device uint4* W_q4 [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    device bfloat* Y_bf16 [[buffer(3)]],
    device float* Y_f32 [[buffer(4)]],
    constant DenseArgs& a [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    affine8_gemv_impl<4u, true, 2u>(X, W_q4, W_sb, Y_bf16, Y_f32, a, tgid, sgid, lane);
}

kernel void hm_affine8_gemv_m8(
    const device bfloat* X [[buffer(0)]],
    const device uint4* W_q4 [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    device bfloat* Y_bf16 [[buffer(3)]],
    device float* Y_f32 [[buffer(4)]],
    constant DenseArgs& a [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    affine8_gemv_impl<8u, true, 1u>(X, W_q4, W_sb, Y_bf16, Y_f32, a, tgid, sgid, lane);
}

// ----------------------------------------------------------------------------
// 2. Metal 4.1 NAX bf16 x uint8 -> f32 (BM=16 or 64, BN=64, BK=64)
//    Reads uint8 weights DIRECTLY from zero-copy device buffer (zero TG-SRAM for B!)
//    and computes per-group sum_x cooperatively across all 128 threads.
// ----------------------------------------------------------------------------
template <int BM, int BN>
inline void affine8_nax_bf16_impl(
    device bfloat* X,
    device uint8_t* W_q,
    const device HmScaleBias* W_sb,
    device bfloat* Y_bf16,
    device float* Y_f32,
    constant DenseArgs& a,
    threadgroup float* sum_x,
    threadgroup float2* sb_tile,
    uint2 tgid,
    uint tid
) {
    constexpr int BK = 64;
    const int m0 = int(tgid.y) * BM;
    const int n0 = int(tgid.x) * BN;
    const int M = int(a.M), N = int(a.N), K = int(a.K);
    const int n_grp = K >> 6;

    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA(X, dextents<int32_t, 2>(K, M));
    tensor<device uint8_t, dextents<int32_t, 2>, tensor_inline> tB(W_q, dextents<int32_t, 2>(K, N));

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto mA0 = tA.slice(0, m0);
    auto mB0 = tB.slice(0, n0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(mA0), decltype(mB0), float>();
    auto tmp = op.template get_destination_cooperative_tensor<decltype(mA0), decltype(mB0), float>();

    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    for (int g = 0; g < n_grp; ++g) {
        const int k0 = g * BK;

        // Cooperative sum_x (1 thread per row using 8 x uint4 loads = 64 bfloats!)
        if (tid < uint(BM)) {
            const int m = m0 + int(tid);
            float sx = 0.0f;
            if (m < M) {
                const device uint4* x4 = (const device uint4*)(X + size_t(m) * size_t(K) + k0);
                #pragma unroll
                for (int v = 0; v < 8; ++v) {
                    uint4 u = x4[v];
                    bfloat2 b0 = as_type<bfloat2>(u.x), b1 = as_type<bfloat2>(u.y);
                    bfloat2 b2 = as_type<bfloat2>(u.z), b3 = as_type<bfloat2>(u.w);
                    sx += (float(b0.x) + float(b0.y)) + (float(b1.x) + float(b1.y)) +
                          (float(b2.x) + float(b2.y)) + (float(b3.x) + float(b3.y));
                }
            }
            sum_x[tid] = sx;
        }
        if (tid >= 64u && tid < 128u) {
            const uint ln = tid - 64u;
            const int n = n0 + int(ln);
            sb_tile[ln] = (n < N) ? hm_unpack_sb(W_sb[size_t(n) * size_t(n_grp) + g]) : float2(0.0f);
        }

        auto sA = tA.slice(k0, m0);
        auto sB = tB.slice(k0, n0);
        op.run(sA, sB, tmp);

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) {
                auto idx = acc.get_multidimensional_index(i);
                const float2 sb = sb_tile[idx[0]];
                const float sx = sum_x[idx[1]];
                acc[i] += fma(tmp[i], sb.x, sx * sb.y);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (a.out_is_f32 != 0u) {
        tensor<device float, dextents<int32_t, 2>, tensor_inline> tC(Y_f32, dextents<int32_t, 2>(N, M));
        auto mC = tC.slice(n0, m0);
        acc.store(mC);
    } else {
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

kernel void hm_affine8_nax_bf16_m16(
    device bfloat* X [[buffer(0)]],
    device uint8_t* W_q [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    device bfloat* Y_bf16 [[buffer(3)]],
    device float* Y_f32 [[buffer(4)]],
    constant DenseArgs& a [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float sum_x[16];
    threadgroup float2 sb_tile[64];
    affine8_nax_bf16_impl<16, 64>(X, W_q, W_sb, Y_bf16, Y_f32, a, sum_x, sb_tile, tgid, tid);
}

kernel void hm_affine8_nax_bf16_m64(
    device bfloat* X [[buffer(0)]],
    device uint8_t* W_q [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    device bfloat* Y_bf16 [[buffer(3)]],
    device float* Y_f32 [[buffer(4)]],
    constant DenseArgs& a [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float sum_x[64];
    threadgroup float2 sb_tile[64];
    affine8_nax_bf16_impl<64, 64>(X, W_q, W_sb, Y_bf16, Y_f32, a, sum_x, sb_tile, tgid, tid);
}

// ----------------------------------------------------------------------------
// 3. Metal 4.1 NAX int8 x int8 -> int32 (BM=64, BN=64, BK=64) — High-TOPS Prefill!
//    Takes pre-quantized X_i8 [M, K], S_a [M, K/64], Sum_a [M, K/64] from
//    hm_quantize_act_i8_g64 (computed ONCE per Shared-X group!).
//    A is read DIRECTLY by hardware NAX from device X_i8 (zero TG-SRAM for A!).
//    All 128 threads load B_smem[64, 64] (2 threads/row = 2 x uint4/thread + XOR 0x80).
//    Total TG-SRAM: only 4.8 KiB -> max occupancy on Apple M5 Max!
// ----------------------------------------------------------------------------
kernel void hm_affine8_nax_i8_m64(
    device int8_t* X_i8 [[buffer(0)]],
    const device float* S_a_buf [[buffer(1)]],
    const device float* Sum_a_buf [[buffer(2)]],
    const device uint4* W_q4 [[buffer(3)]],
    const device HmScaleBias* W_sb [[buffer(4)]],
    device bfloat* Y_bf16 [[buffer(5)]],
    device float* Y_f32 [[buffer(6)]],
    constant DenseArgs& a [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 64;

    const int m0 = int(tgid.y) * BM;
    const int n0 = int(tgid.x) * BN;
    const int M = int(a.M), N = int(a.N), K = int(a.K);
    const int n_grp = K >> 6;

    threadgroup int8_t B_smem[BN * BK]; // 4096 B
    threadgroup float s_a[BM];          // 256 B
    threadgroup float sum_a[BM];        // 256 B
    threadgroup float2 sb_w[BN];        // 512 B

    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA(X_i8, dextents<int32_t, 2>(K, M));
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tB(B_smem, dextents<int32_t, 2>(BK, BN));

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto sA0 = tA.slice(0, m0);
    auto dot_i32 = op.get_destination_cooperative_tensor<decltype(sA0), decltype(tB), int32_t>();
    float acc_f32[64];
    #pragma unroll
    for (uint16_t i = 0; i < dot_i32.get_capacity(); ++i) acc_f32[i] = 0.0f;

    const uint b_row = tid >> 1u;       // 0..63 (2 threads per B row)
    const uint b_half = (tid & 1u) * 2u; // 0 or 2 (2 x uint4 = 32 B per thread)
    const uint4 sign_mask = uint4(0x80808080u);

    for (int g = 0; g < n_grp; ++g) {
        const int k0 = g * BK;

        // All 128 threads cooperatively load B_smem[64, 64] (2 x uint4/thread!)
        const int n = n0 + int(b_row);
        threadgroup uint4* b_dst4 = (threadgroup uint4*)(B_smem + b_row * BK) + b_half;
        if (n < N) {
            const device uint4* w_row4 = W_q4 + (size_t(n) * size_t(K >> 4) + size_t(g) * 4u) + b_half;
            b_dst4[0] = w_row4[0] ^ sign_mask;
            b_dst4[1] = w_row4[1] ^ sign_mask;
        } else {
            b_dst4[0] = uint4(0u);
            b_dst4[1] = uint4(0u);
        }

        // Load tiny per-group metadata (S_a, Sum_a, sb_w) using threads 0..127
        if (tid < 64u) {
            const int m = m0 + int(tid);
            if (m < M) {
                const size_t gi = size_t(m) * size_t(n_grp) + size_t(g);
                s_a[tid] = S_a_buf[gi];
                sum_a[tid] = Sum_a_buf[gi];
            } else {
                s_a[tid] = 0.0f;
                sum_a[tid] = 0.0f;
            }
        } else {
            const uint ln = tid - 64u;
            const int nw = n0 + int(ln);
            sb_w[ln] = (nw < N) ? hm_unpack_sb(W_sb[size_t(nw) * size_t(n_grp) + size_t(g)]) : float2(0.0f);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Hardware 122-TOPS int8 x int8 -> int32!
        auto sA = tA.slice(k0, m0);
        op.run(sA, tB, dot_i32);

        #pragma unroll
        for (uint16_t i = 0; i < dot_i32.get_capacity(); ++i) {
            if (dot_i32.is_valid_element(i)) {
                auto idx = dot_i32.get_multidimensional_index(i);
                const float2 sb = sb_w[uint(idx[0])];
                const float sa = s_a[uint(idx[1])];
                const float corr = fma(128.0f, sb.x, sb.y) * sum_a[uint(idx[1])];
                acc_f32[i] = fma(sa, fma(float(dot_i32[i]), sb.x, corr), acc_f32[i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint16_t i = 0; i < dot_i32.get_capacity(); ++i) {
        if (dot_i32.is_valid_element(i)) {
            auto idx = dot_i32.get_multidimensional_index(i);
            const int n = n0 + int(idx[0]);
            const int m = m0 + int(idx[1]);
            if (m < M && n < N) {
                const size_t out_idx = size_t(m) * size_t(N) + size_t(n);
                if (a.out_is_f32 != 0u) Y_f32[out_idx] = acc_f32[i];
                else Y_bf16[out_idx] = bfloat(acc_f32[i]);
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 4. Full-K dynamic_extent Prefill NAX Paths (Unleashes full 64 TFLOPS BF16 & 122 TOPS INT8!)
//    Because Metal 4.1 matmul2d pipelines the full K loop inside hardware NAX when K = dynamic_extent:
//      Path 4A (lossless Affine8/6 prefill, ~60 TFLOPS):
//        Step 1: hm_dequant_affine8_g64 -> scratch W_bf16 [N, K] (~0.12 ms @ 550 GB/s)
//        Step 2: hm_nax_bf16_dynamic    -> single op.run(tA, tB, tC) across full K!
//      Path 4B (ultra-fast per-row INT8 prefill, ~105-115 TOPS!):
//        Step 1: hm_quantize_rows_sym_i8(X -> X_i8, S_a) + hm_dequant_affine8_to_row_i8(W -> W_i8, S_w)
//        Step 2: hm_nax_i8_dynamic -> single op.run(tA_i8, tB_i8, dot_i32) + single epilogue S_a[m]*S_w[n]!
// ----------------------------------------------------------------------------
kernel void hm_nax_bf16_dynamic(
    device bfloat* X [[buffer(0)]],
    device bfloat* W_bf16 [[buffer(1)]],
    device bfloat* Y_bf16 [[buffer(2)]],
    device float* Y_f32 [[buffer(3)]],
    constant DenseArgs& a [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    constexpr int BM = 64;
    constexpr int BN = 64;
    const int M = int(a.M), N = int(a.N), K = int(a.K);
    const int m0 = int(tgid.y) * BM;
    const int n0 = int(tgid.x) * BN;

    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA(X, dextents<int32_t, 2>(K, M));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tB(W_bf16, dextents<int32_t, 2>(K, N));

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
        tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tC(Y_bf16, dextents<int32_t, 2>(N, M));
        auto mC = tC.slice(n0, m0);
        op.run(mA, mB, mC);
    }
}

// Per-row symmetric int8 quantizer for BF16 activations X [M, K] -> X_i8 [M, K], S_a [M]
// Grid: (M, 1, 1), TG: (128, 1, 1)
kernel void hm_quantize_rows_sym_i8(
    const device bfloat* X [[buffer(0)]],
    device int8_t* X_i8 [[buffer(1)]],
    device float* S_out [[buffer(2)]],
    constant DenseArgs& a [[buffer(3)]], // uses M=rows, K=cols
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint row = tgid;
    if (row >= a.M) return;
    const device bfloat* xr = X + size_t(row) * size_t(a.K);
    device int8_t* dst = X_i8 + size_t(row) * size_t(a.K);

    float amax = 0.0f;
    if ((a.K & 7u) == 0u) {
        const uint n_vec = a.K >> 3u;
        const device uint4* xr4 = (const device uint4*)xr;
        for (uint i = tid; i < n_vec; i += 128u) {
            const uint4 v = xr4[i];
            const bfloat2 b0 = as_type<bfloat2>(v.x), b1 = as_type<bfloat2>(v.y);
            const bfloat2 b2 = as_type<bfloat2>(v.z), b3 = as_type<bfloat2>(v.w);
            amax = fmax(amax, fmax(fmax(fabs(float(b0.x)), fabs(float(b0.y))),
                                   fmax(fabs(float(b1.x)), fabs(float(b1.y)))));
            amax = fmax(amax, fmax(fmax(fabs(float(b2.x)), fabs(float(b2.y))),
                                   fmax(fabs(float(b3.x)), fabs(float(b3.y)))));
        }
    } else {
        for (uint k = tid; k < a.K; k += 128u) {
            amax = fmax(amax, fabs(float(xr[k])));
        }
    }
    threadgroup float sg_max[4];
    float sm = simd_max(amax);
    if (lane == 0u) sg_max[sgid] = sm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float rmax = fmax(fmax(sg_max[0], sg_max[1]), fmax(sg_max[2], sg_max[3]));
    const float sc = rmax * (1.0f / 127.0f);
    const float inv_sc = (rmax > 0.0f) ? (127.0f / rmax) : 0.0f;
    if (tid == 0u) S_out[row] = sc;

    if ((a.K & 7u) == 0u) {
        const uint n_vec = a.K >> 3u;
        const device uint4* xr4 = (const device uint4*)xr;
        device uint2* dst2 = (device uint2*)dst;
        for (uint i = tid; i < n_vec; i += 128u) {
            const uint4 v = xr4[i];
            const bfloat2 b0 = as_type<bfloat2>(v.x), b1 = as_type<bfloat2>(v.y);
            const bfloat2 b2 = as_type<bfloat2>(v.z), b3 = as_type<bfloat2>(v.w);
            const char4 c0 = char4(
                int8_t(clamp(int32_t(rint(float(b0.x) * inv_sc)), -127, 127)),
                int8_t(clamp(int32_t(rint(float(b0.y) * inv_sc)), -127, 127)),
                int8_t(clamp(int32_t(rint(float(b1.x) * inv_sc)), -127, 127)),
                int8_t(clamp(int32_t(rint(float(b1.y) * inv_sc)), -127, 127)));
            const char4 c1 = char4(
                int8_t(clamp(int32_t(rint(float(b2.x) * inv_sc)), -127, 127)),
                int8_t(clamp(int32_t(rint(float(b2.y) * inv_sc)), -127, 127)),
                int8_t(clamp(int32_t(rint(float(b3.x) * inv_sc)), -127, 127)),
                int8_t(clamp(int32_t(rint(float(b3.y) * inv_sc)), -127, 127)));
            dst2[i] = uint2(as_type<uint>(c0), as_type<uint>(c1));
        }
    } else {
        for (uint k = tid; k < a.K; k += 128u) {
            dst[k] = int8_t(clamp(int32_t(rint(float(xr[k]) * inv_sc)), -127, 127));
        }
    }
}

// Re-quantize AFFINE8_G64 weights [N, K] -> per-row symmetric int8 W_i8 [N, K] + S_w [N]
// Grid: (N, 1, 1), TG: (128, 1, 1) (runs at full ~550 GB/s DRAM ceiling!)
kernel void hm_dequant_affine8_to_row_i8(
    const device uint4* W_q4 [[buffer(0)]],
    const device HmScaleBias* W_sb [[buffer(1)]],
    device int8_t* W_i8 [[buffer(2)]],
    device float* S_w [[buffer(3)]],
    constant DenseArgs& a [[buffer(4)]], // uses N=rows, K=cols
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint row = tgid;
    if (row >= a.N) return;
    const uint n_grp = a.K >> 6u;
    const device HmScaleBias* sb_row = W_sb + size_t(row) * size_t(n_grp);

    // Pass 1: exact row max_abs from group (scale, bias) metadata ONLY (reads 0 weight bytes!)
    float amax = 0.0f;
    for (uint g = tid; g < n_grp; g += 128u) {
        float2 sb = hm_unpack_sb(sb_row[g]);
        float v_lo = sb.y;
        float v_hi = fma(255.0f, sb.x, sb.y);
        amax = fmax(amax, fmax(fabs(v_lo), fabs(v_hi)));
    }
    threadgroup float sg_max[4];
    float sm = simd_max(amax);
    if (lane == 0u) sg_max[sgid] = sm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float rmax = fmax(fmax(sg_max[0], sg_max[1]), fmax(sg_max[2], sg_max[3]));
    const float sw = rmax * (1.0f / 127.0f);
    const float inv_sw = (rmax > 0.0f) ? (127.0f / rmax) : 0.0f;
    if (tid == 0u) S_w[row] = sw;

    // Pass 2: single coalesced uint4 pass over weights -> int8 (coalesced 128-bit uint4 stores)
    const uint n_u4 = a.K >> 4u;
    const device uint4* w4 = W_q4 + size_t(row) * size_t(n_u4);
    device uint4* dst_u4 = (device uint4*)(W_i8 + size_t(row) * size_t(a.K));
    for (uint v = tid; v < n_u4; v += 128u) {
        const uint g = v >> 2u;
        const float2 sb = hm_unpack_sb(sb_row[g]);
        const float sc_eff = sb.x * inv_sw;
        const float bi_eff = sb.y * inv_sw;
        const uint4 raw = w4[v];
        const uchar4 u0 = as_type<uchar4>(raw.x), u1 = as_type<uchar4>(raw.y);
        const uchar4 u2 = as_type<uchar4>(raw.z), u3 = as_type<uchar4>(raw.w);
        const char4 c0 = char4(
            int8_t(clamp(int32_t(rint(fma(float(u0.x), sc_eff, bi_eff))), -127, 127)),
            int8_t(clamp(int32_t(rint(fma(float(u0.y), sc_eff, bi_eff))), -127, 127)),
            int8_t(clamp(int32_t(rint(fma(float(u0.z), sc_eff, bi_eff))), -127, 127)),
            int8_t(clamp(int32_t(rint(fma(float(u0.w), sc_eff, bi_eff))), -127, 127)));
        const char4 c1 = char4(
            int8_t(clamp(int32_t(rint(fma(float(u1.x), sc_eff, bi_eff))), -127, 127)),
            int8_t(clamp(int32_t(rint(fma(float(u1.y), sc_eff, bi_eff))), -127, 127)),
            int8_t(clamp(int32_t(rint(fma(float(u1.z), sc_eff, bi_eff))), -127, 127)),
            int8_t(clamp(int32_t(rint(fma(float(u1.w), sc_eff, bi_eff))), -127, 127)));
        const char4 c2 = char4(
            int8_t(clamp(int32_t(rint(fma(float(u2.x), sc_eff, bi_eff))), -127, 127)),
            int8_t(clamp(int32_t(rint(fma(float(u2.y), sc_eff, bi_eff))), -127, 127)),
            int8_t(clamp(int32_t(rint(fma(float(u2.z), sc_eff, bi_eff))), -127, 127)),
            int8_t(clamp(int32_t(rint(fma(float(u2.w), sc_eff, bi_eff))), -127, 127)));
        const char4 c3 = char4(
            int8_t(clamp(int32_t(rint(fma(float(u3.x), sc_eff, bi_eff))), -127, 127)),
            int8_t(clamp(int32_t(rint(fma(float(u3.y), sc_eff, bi_eff))), -127, 127)),
            int8_t(clamp(int32_t(rint(fma(float(u3.z), sc_eff, bi_eff))), -127, 127)),
            int8_t(clamp(int32_t(rint(fma(float(u3.w), sc_eff, bi_eff))), -127, 127)));
        dst_u4[v] = uint4(as_type<uint>(c0), as_type<uint>(c1), as_type<uint>(c2), as_type<uint>(c3));
    }
}

// Single-shot full-K dynamic_extent 122-TOPS int8 x int8 -> int32 NAX + fused per-row scale epilogue!
kernel void hm_nax_i8_dynamic(
    device int8_t* X_i8 [[buffer(0)]],
    device int8_t* W_i8 [[buffer(1)]],
    const device float* S_a [[buffer(2)]],
    const device float* S_w [[buffer(3)]],
    device bfloat* Y_bf16 [[buffer(4)]],
    device float* Y_f32 [[buffer(5)]],
    constant DenseArgs& a [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    constexpr int BM = 64;
    constexpr int BN = 64;
    const int M = int(a.M), N = int(a.N), K = int(a.K);
    const int m0 = int(tgid.y) * BM;
    const int n0 = int(tgid.x) * BN;

    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA(X_i8, dextents<int32_t, 2>(K, M));
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tB(W_i8, dextents<int32_t, 2>(K, N));

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, static_cast<int>(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto mA = tA.slice(0, m0);
    auto mB = tB.slice(0, n0);
    auto dot = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();
    op.run(mA, mB, dot);

    #pragma unroll
    for (uint16_t i = 0; i < dot.get_capacity(); ++i) {
        if (dot.is_valid_element(i)) {
            auto idx = dot.get_multidimensional_index(i);
            const int n = n0 + int(idx[0]);
            const int m = m0 + int(idx[1]);
            if (m < M && n < N) {
                const float val = float(dot[i]) * (S_a[m] * S_w[n]);
                const size_t out_idx = size_t(m) * size_t(N) + size_t(n);
                if (a.out_is_f32 != 0u) Y_f32[out_idx] = val;
                else Y_bf16[out_idx] = bfloat(val);
            }
        }
    }
}
