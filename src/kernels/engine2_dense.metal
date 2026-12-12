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
//    4 simdgroups / TG (128 threads), ALL NR=2 rows/SG (8 rows/TG -> Grid ((N+7)/8, 1, 1)):
//      - M=1    : NR=2, pure-SSA HmA8Reg16 (0 allocas), pre-issued raw0/raw1/sb0/sb1/X -> 2x DRAM MLP!
//      - M=2..4 : NR=2, pure-SSA explicit scalars (0 allocas), pre-issued W & X -> 2x DRAM MLP & 2x less X!
//      - M=5..8 : NR=2, pure-SSA explicit scalars (0 allocas), pre-issued cold W0/W1 & L1-resident X!
//    32 lanes * 16 weights/lane = 512 weights (8 groups) per outer iteration.
//    All M in {1, 4, 8} share identical per-weight FMA dequant & s0/s1 dot order (0-ULP bit-exact!).
// ----------------------------------------------------------------------------
struct HmA8Reg16 {
    float4 v0;
    float4 v1;
    float4 v2;
    float4 v3;
};

static inline __attribute__((always_inline)) float2 hm_unpack_sb_u32(uint packed) {
    return float2(as_type<float>((packed & 0xFFFFu) << 16u), as_type<float>(packed & 0xFFFF0000u));
}

static inline __attribute__((always_inline)) HmA8Reg16 hm_affine8_unpack_16_reg(
    const uint4 raw,
    const float sc,
    const float bi
) {
    const uchar4 u0 = as_type<uchar4>(raw.x);
    const uchar4 u1 = as_type<uchar4>(raw.y);
    const uchar4 u2 = as_type<uchar4>(raw.z);
    const uchar4 u3 = as_type<uchar4>(raw.w);
    HmA8Reg16 w;
    w.v0 = float4(fma(float(u0.x), sc, bi), fma(float(u0.y), sc, bi),
                  fma(float(u0.z), sc, bi), fma(float(u0.w), sc, bi));
    w.v1 = float4(fma(float(u1.x), sc, bi), fma(float(u1.y), sc, bi),
                  fma(float(u1.z), sc, bi), fma(float(u1.w), sc, bi));
    w.v2 = float4(fma(float(u2.x), sc, bi), fma(float(u2.y), sc, bi),
                  fma(float(u2.z), sc, bi), fma(float(u2.w), sc, bi));
    w.v3 = float4(fma(float(u3.x), sc, bi), fma(float(u3.y), sc, bi),
                  fma(float(u3.z), sc, bi), fma(float(u3.w), sc, bi));
    return w;
}

static inline __attribute__((always_inline)) float hm_affine8_dot_bf16_16_reg(
    const uint4 x_lo,
    const uint4 x_hi,
    const HmA8Reg16 w
) {
    const bfloat2 b0 = as_type<bfloat2>(x_lo.x);
    const bfloat2 b1 = as_type<bfloat2>(x_lo.y);
    const bfloat2 b2 = as_type<bfloat2>(x_lo.z);
    const bfloat2 b3 = as_type<bfloat2>(x_lo.w);
    const bfloat2 b4 = as_type<bfloat2>(x_hi.x);
    const bfloat2 b5 = as_type<bfloat2>(x_hi.y);
    const bfloat2 b6 = as_type<bfloat2>(x_hi.z);
    const bfloat2 b7 = as_type<bfloat2>(x_hi.w);

    float s0 = fma(float(b0.x), w.v0.x, fma(float(b0.y), w.v0.y, 0.0f));
    float s1 = fma(float(b1.x), w.v0.z, fma(float(b1.y), w.v0.w, 0.0f));
    s0 = fma(float(b2.x), w.v1.x, fma(float(b2.y), w.v1.y, s0));
    s1 = fma(float(b3.x), w.v1.z, fma(float(b3.y), w.v1.w, s1));
    s0 = fma(float(b4.x), w.v2.x, fma(float(b4.y), w.v2.y, s0));
    s1 = fma(float(b5.x), w.v2.z, fma(float(b5.y), w.v2.w, s1));
    s0 = fma(float(b6.x), w.v3.x, fma(float(b6.y), w.v3.y, s0));
    s1 = fma(float(b7.x), w.v3.z, fma(float(b7.y), w.v3.w, s1));
    return s0 + s1;
}

static inline __attribute__((always_inline)) void hm_affine8_store_out(
    float sum,
    uint m,
    uint row,
    device bfloat* Y_bf16,
    device float* Y_f32,
    constant DenseArgs& a
) {
    const size_t out_idx = size_t(m) * size_t(a.N) + size_t(row);
    if (a.out_is_f32 != 0u) Y_f32[out_idx] = sum;
    else Y_bf16[out_idx] = bfloat(sum);
}

// AFFINE8_G64 GEMV M=1 (NR=2 rows/SG, 8 rows/TG -> Grid ((N+7)/8, 1, 1), TG (128, 1, 1))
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
    const uint row0 = tgid * 8u + sgid * 2u;
    if (row0 >= a.N || a.M == 0u) return;
    const uint row1 = row0 + 1u;
    const bool row1_valid = (row1 < a.N);

    const uint K = a.K;
    const uint n_grp = K >> 6u;
    const size_t stride_u4 = size_t(K >> 4u);
    const device uint4* w_row0 = W_q4 + size_t(row0) * stride_u4;
    const device uint* sb_row0 = (const device uint*)(W_sb + size_t(row0) * size_t(n_grp));
    const device uint4* w_row1 = row1_valid ? (w_row0 + stride_u4) : w_row0;
    const device uint* sb_row1 = row1_valid ? (sb_row0 + size_t(n_grp)) : sb_row0;

    float a0 = 0.0f, a1 = 0.0f;
    for (uint kbase = 0u; kbase < K; kbase += 512u) {
        const uint k0 = kbase + lane * 16u;
        if (k0 < K) {
            const uint g = k0 >> 6u;
            const uint w_idx = k0 >> 4u;

            // Branch-free upfront issue of BOTH row weight loads + packed 32-bit scale/bias + X (2x DRAM MLP!)
            const uint4 raw0 = w_row0[w_idx];
            const uint4 raw1 = w_row1[w_idx];
            const uint sb0_u32 = sb_row0[g];
            const uint sb1_u32 = sb_row1[g];
            const device bfloat* xm = X + k0;
            const uint4 x_lo = *(const device uint4*)(xm);
            const uint4 x_hi = *(const device uint4*)(xm + 8u);

            const float2 sb0 = hm_unpack_sb_u32(sb0_u32);
            const HmA8Reg16 w0 = hm_affine8_unpack_16_reg(raw0, sb0.x, sb0.y);
            a0 += hm_affine8_dot_bf16_16_reg(x_lo, x_hi, w0);

            if (row1_valid) {
                const float2 sb1 = hm_unpack_sb_u32(sb1_u32);
                const HmA8Reg16 w1 = hm_affine8_unpack_16_reg(raw1, sb1.x, sb1.y);
                a1 += hm_affine8_dot_bf16_16_reg(x_lo, x_hi, w1);
            }
        }
    }

    const float s0 = simd_sum(a0);
    if (lane == 0u) hm_affine8_store_out(s0, 0u, row0, Y_bf16, Y_f32, a);
    if (row1_valid) {
        const float s1 = simd_sum(a1);
        if (lane == 0u) hm_affine8_store_out(s1, 0u, row1, Y_bf16, Y_f32, a);
    }
}

// AFFINE8_G64 GEMV M=2..4 (NR=2 rows/SG, 8 rows/TG -> Grid ((N+7)/8, 1, 1), TG (128, 1, 1))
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
    const uint row0 = tgid * 8u + sgid * 2u;
    if (row0 >= a.N || a.M == 0u) return;
    const uint row1 = row0 + 1u;
    const bool row1_valid = (row1 < a.N);

    const uint K = a.K;
    const uint n_grp = K >> 6u;
    const size_t stride_u4 = size_t(K >> 4u);
    const size_t stride_x = size_t(K);
    const device uint4* w_row0 = W_q4 + size_t(row0) * stride_u4;
    const device uint* sb_row0 = (const device uint*)(W_sb + size_t(row0) * size_t(n_grp));
    const device uint4* w_row1 = row1_valid ? (w_row0 + stride_u4) : w_row0;
    const device uint* sb_row1 = row1_valid ? (sb_row0 + size_t(n_grp)) : sb_row0;

    float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
    float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;

    for (uint kbase = 0u; kbase < K; kbase += 512u) {
        const uint k0 = kbase + lane * 16u;
        if (k0 < K) {
            const uint g = k0 >> 6u;
            const uint w_idx = k0 >> 4u;

            // Branch-free upfront issue of BOTH row weight loads + packed 32-bit scale/bias + X[0..3]!
            const uint4 raw0 = w_row0[w_idx];
            const uint4 raw1 = w_row1[w_idx];
            const uint sb0_u32 = sb_row0[g];
            const uint sb1_u32 = sb_row1[g];

            const device bfloat* x0p = X + k0;
            const uint4 x0_lo = *(const device uint4*)(x0p);
            const uint4 x0_hi = *(const device uint4*)(x0p + 8u);
            const uint4 x1_lo = (1u < a.M) ? *(const device uint4*)(x0p + stride_x) : uint4(0u);
            const uint4 x1_hi = (1u < a.M) ? *(const device uint4*)(x0p + stride_x + 8u) : uint4(0u);
            const uint4 x2_lo = (2u < a.M) ? *(const device uint4*)(x0p + stride_x * 2u) : uint4(0u);
            const uint4 x2_hi = (2u < a.M) ? *(const device uint4*)(x0p + stride_x * 2u + 8u) : uint4(0u);
            const uint4 x3_lo = (3u < a.M) ? *(const device uint4*)(x0p + stride_x * 3u) : uint4(0u);
            const uint4 x3_hi = (3u < a.M) ? *(const device uint4*)(x0p + stride_x * 3u + 8u) : uint4(0u);

            const float2 sb0 = hm_unpack_sb_u32(sb0_u32);
            const HmA8Reg16 w0 = hm_affine8_unpack_16_reg(raw0, sb0.x, sb0.y);
            a00 += hm_affine8_dot_bf16_16_reg(x0_lo, x0_hi, w0);
            if (1u < a.M) a01 += hm_affine8_dot_bf16_16_reg(x1_lo, x1_hi, w0);
            if (2u < a.M) a02 += hm_affine8_dot_bf16_16_reg(x2_lo, x2_hi, w0);
            if (3u < a.M) a03 += hm_affine8_dot_bf16_16_reg(x3_lo, x3_hi, w0);

            if (row1_valid) {
                const float2 sb1 = hm_unpack_sb_u32(sb1_u32);
                const HmA8Reg16 w1 = hm_affine8_unpack_16_reg(raw1, sb1.x, sb1.y);
                a10 += hm_affine8_dot_bf16_16_reg(x0_lo, x0_hi, w1);
                if (1u < a.M) a11 += hm_affine8_dot_bf16_16_reg(x1_lo, x1_hi, w1);
                if (2u < a.M) a12 += hm_affine8_dot_bf16_16_reg(x2_lo, x2_hi, w1);
                if (3u < a.M) a13 += hm_affine8_dot_bf16_16_reg(x3_lo, x3_hi, w1);
            }
        }
    }

    {
        const float s0 = simd_sum(a00);
        if (lane == 0u) hm_affine8_store_out(s0, 0u, row0, Y_bf16, Y_f32, a);
        if (row1_valid) {
            const float s1 = simd_sum(a10);
            if (lane == 0u) hm_affine8_store_out(s1, 0u, row1, Y_bf16, Y_f32, a);
        }
    }
    if (1u < a.M) {
        const float s0 = simd_sum(a01);
        if (lane == 0u) hm_affine8_store_out(s0, 1u, row0, Y_bf16, Y_f32, a);
        if (row1_valid) {
            const float s1 = simd_sum(a11);
            if (lane == 0u) hm_affine8_store_out(s1, 1u, row1, Y_bf16, Y_f32, a);
        }
    }
    if (2u < a.M) {
        const float s0 = simd_sum(a02);
        if (lane == 0u) hm_affine8_store_out(s0, 2u, row0, Y_bf16, Y_f32, a);
        if (row1_valid) {
            const float s1 = simd_sum(a12);
            if (lane == 0u) hm_affine8_store_out(s1, 2u, row1, Y_bf16, Y_f32, a);
        }
    }
    if (3u < a.M) {
        const float s0 = simd_sum(a03);
        if (lane == 0u) hm_affine8_store_out(s0, 3u, row0, Y_bf16, Y_f32, a);
        if (row1_valid) {
            const float s1 = simd_sum(a13);
            if (lane == 0u) hm_affine8_store_out(s1, 3u, row1, Y_bf16, Y_f32, a);
        }
    }
}

// AFFINE8_G64 GEMV M=5..8 (NR=2 rows/SG, 8 rows/TG -> Grid ((N+7)/8, 1, 1), TG (128, 1, 1))
// Pre-issues BOTH cold weight rows (raw0, raw1, sb0, sb1) upfront for 2x DRAM MLP while keeping
// X loads L1-resident (~45 regs = max occupancy, 0 stack allocas, 0-ULP bit-exact!).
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
    const uint row0 = tgid * 8u + sgid * 2u;
    if (row0 >= a.N || a.M == 0u) return;
    const uint row1 = row0 + 1u;
    const bool row1_valid = (row1 < a.N);

    const uint K = a.K;
    const uint n_grp = K >> 6u;
    const size_t stride_u4 = size_t(K >> 4u);
    const size_t stride_x = size_t(K);
    const device uint4* w_row0 = W_q4 + size_t(row0) * stride_u4;
    const device uint* sb_row0 = (const device uint*)(W_sb + size_t(row0) * size_t(n_grp));
    const device uint4* w_row1 = row1_valid ? (w_row0 + stride_u4) : w_row0;
    const device uint* sb_row1 = row1_valid ? (sb_row0 + size_t(n_grp)) : sb_row0;

    float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
    float a04 = 0.0f, a05 = 0.0f, a06 = 0.0f, a07 = 0.0f;
    float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;
    float a14 = 0.0f, a15 = 0.0f, a16 = 0.0f, a17 = 0.0f;

    for (uint kbase = 0u; kbase < K; kbase += 512u) {
        const uint k0 = kbase + lane * 16u;
        if (k0 < K) {
            const uint g = k0 >> 6u;
            const uint w_idx = k0 >> 4u;

            // Branch-free upfront issue of BOTH cold weight rows + packed 32-bit scale/bias (2x DRAM MLP!)
            const uint4 raw0 = w_row0[w_idx];
            const uint4 raw1 = w_row1[w_idx];
            const uint sb0_u32 = sb_row0[g];
            const uint sb1_u32 = sb_row1[g];

            const device bfloat* xp = X + k0;
            const float2 sb0 = hm_unpack_sb_u32(sb0_u32);
            const HmA8Reg16 w0 = hm_affine8_unpack_16_reg(raw0, sb0.x, sb0.y);
            a00 += hm_affine8_dot_bf16_16_reg(*(const device uint4*)(xp), *(const device uint4*)(xp + 8u), w0);
            if (1u < a.M) { const device bfloat* xm = xp + stride_x * 1u; a01 += hm_affine8_dot_bf16_16_reg(*(const device uint4*)(xm), *(const device uint4*)(xm + 8u), w0); }
            if (2u < a.M) { const device bfloat* xm = xp + stride_x * 2u; a02 += hm_affine8_dot_bf16_16_reg(*(const device uint4*)(xm), *(const device uint4*)(xm + 8u), w0); }
            if (3u < a.M) { const device bfloat* xm = xp + stride_x * 3u; a03 += hm_affine8_dot_bf16_16_reg(*(const device uint4*)(xm), *(const device uint4*)(xm + 8u), w0); }
            if (4u < a.M) { const device bfloat* xm = xp + stride_x * 4u; a04 += hm_affine8_dot_bf16_16_reg(*(const device uint4*)(xm), *(const device uint4*)(xm + 8u), w0); }
            if (5u < a.M) { const device bfloat* xm = xp + stride_x * 5u; a05 += hm_affine8_dot_bf16_16_reg(*(const device uint4*)(xm), *(const device uint4*)(xm + 8u), w0); }
            if (6u < a.M) { const device bfloat* xm = xp + stride_x * 6u; a06 += hm_affine8_dot_bf16_16_reg(*(const device uint4*)(xm), *(const device uint4*)(xm + 8u), w0); }
            if (7u < a.M) { const device bfloat* xm = xp + stride_x * 7u; a07 += hm_affine8_dot_bf16_16_reg(*(const device uint4*)(xm), *(const device uint4*)(xm + 8u), w0); }

            if (row1_valid) {
                const float2 sb1 = hm_unpack_sb_u32(sb1_u32);
                const HmA8Reg16 w1 = hm_affine8_unpack_16_reg(raw1, sb1.x, sb1.y);
                a10 += hm_affine8_dot_bf16_16_reg(*(const device uint4*)(xp), *(const device uint4*)(xp + 8u), w1);
                if (1u < a.M) { const device bfloat* xm = xp + stride_x * 1u; a11 += hm_affine8_dot_bf16_16_reg(*(const device uint4*)(xm), *(const device uint4*)(xm + 8u), w1); }
                if (2u < a.M) { const device bfloat* xm = xp + stride_x * 2u; a12 += hm_affine8_dot_bf16_16_reg(*(const device uint4*)(xm), *(const device uint4*)(xm + 8u), w1); }
                if (3u < a.M) { const device bfloat* xm = xp + stride_x * 3u; a13 += hm_affine8_dot_bf16_16_reg(*(const device uint4*)(xm), *(const device uint4*)(xm + 8u), w1); }
                if (4u < a.M) { const device bfloat* xm = xp + stride_x * 4u; a14 += hm_affine8_dot_bf16_16_reg(*(const device uint4*)(xm), *(const device uint4*)(xm + 8u), w1); }
                if (5u < a.M) { const device bfloat* xm = xp + stride_x * 5u; a15 += hm_affine8_dot_bf16_16_reg(*(const device uint4*)(xm), *(const device uint4*)(xm + 8u), w1); }
                if (6u < a.M) { const device bfloat* xm = xp + stride_x * 6u; a16 += hm_affine8_dot_bf16_16_reg(*(const device uint4*)(xm), *(const device uint4*)(xm + 8u), w1); }
                if (7u < a.M) { const device bfloat* xm = xp + stride_x * 7u; a17 += hm_affine8_dot_bf16_16_reg(*(const device uint4*)(xm), *(const device uint4*)(xm + 8u), w1); }
            }
        }
    }

    #define HM_A8_M8_STORE(M_IDX, A0, A1)                                               \
        do {                                                                            \
            const float s0 = simd_sum((A0));                                            \
            if (lane == 0u) hm_affine8_store_out(s0, (M_IDX), row0, Y_bf16, Y_f32, a);  \
            if (row1_valid) {                                                           \
                const float s1 = simd_sum((A1));                                        \
                if (lane == 0u) hm_affine8_store_out(s1, (M_IDX), row1, Y_bf16, Y_f32, a); \
            }                                                                           \
        } while (0)
    HM_A8_M8_STORE(0u, a00, a10);
    if (1u < a.M) HM_A8_M8_STORE(1u, a01, a11);
    if (2u < a.M) HM_A8_M8_STORE(2u, a02, a12);
    if (3u < a.M) HM_A8_M8_STORE(3u, a03, a13);
    if (4u < a.M) HM_A8_M8_STORE(4u, a04, a14);
    if (5u < a.M) HM_A8_M8_STORE(5u, a05, a15);
    if (6u < a.M) HM_A8_M8_STORE(6u, a06, a16);
    if (7u < a.M) HM_A8_M8_STORE(7u, a07, a17);
    #undef HM_A8_M8_STORE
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
    if (m0 >= M || n0 >= N) return;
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
//    Double-buffered ping-pong B_smem[2][64*64] + metadata[2] (~10 KiB < 16 KiB -> max occupancy!)
//    overlaps group g+1 DRAM prefetch with group g FP32 epilogue using only ONE barrier per K-group!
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
    if (m0 >= M || n0 >= N) return;
    const int n_grp = K >> 6;

    // Ping-pong double buffers (10,240 B = 10.0 KiB < 16 KiB -> max occupancy, 16-byte aligned!)
    threadgroup uint4 B_smem_u4[2][(BN * BK) / 16]; // 2 x 4096 B = 8192 B
    threadgroup float s_a[2][BM];                   // 2 x 256 B  = 512 B
    threadgroup float sum_a[2][BM];                 // 2 x 256 B  = 512 B
    threadgroup float2 sb_w[2][BN];                 // 2 x 512 B  = 1024 B (.x = scale, .y = 128*scale + bias)

    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA(X_i8, dextents<int32_t, 2>(K, M));
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tB0(
        (threadgroup int8_t*)B_smem_u4[0], dextents<int32_t, 2>(BK, BN));
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tB1(
        (threadgroup int8_t*)B_smem_u4[1], dextents<int32_t, 2>(BK, BN));

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto sA0 = tA.slice(0, m0);
    auto dot_i32 = op.get_destination_cooperative_tensor<decltype(sA0), decltype(tB0), int32_t>();
    float acc_f32[64];
    #pragma unroll
    for (uint16_t i = 0; i < dot_i32.get_capacity(); ++i) acc_f32[i] = 0.0f;

    if (n_grp > 0) {
        const uint b_row = tid >> 1u;        // 0..63 (2 threads per B row)
        const uint b_half = (tid & 1u) * 2u; // 0 or 2 (2 x uint4 = 32 B per thread)
        const uint4 sign_mask = uint4(0x80808080u);
        const int b_n = n0 + int(b_row);
        const bool b_valid = (b_n < N);
        const device uint4* w_base4 = b_valid ? (W_q4 + size_t(b_n) * size_t(K >> 4) + b_half) : W_q4;

        const bool is_a_meta = (tid < 64u);
        const uint meta_idx = is_a_meta ? tid : (tid - 64u);
        const bool a_valid = is_a_meta && (m0 + int(meta_idx) < M);
        const bool w_meta_valid = (!is_a_meta) && (n0 + int(meta_idx) < N);
        const size_t a_grp_base = a_valid ? (size_t(m0 + int(meta_idx)) * size_t(n_grp)) : 0u;
        const size_t w_grp_base = w_meta_valid ? (size_t(n0 + int(meta_idx)) * size_t(n_grp)) : 0u;

        // Prologue: load group 0 into ping-pong buffer 0
        {
            threadgroup uint4* b_dst4 = B_smem_u4[0] + b_row * 4u + b_half;
            if (b_valid) {
                b_dst4[0] = w_base4[0] ^ sign_mask;
                b_dst4[1] = w_base4[1] ^ sign_mask;
            } else {
                b_dst4[0] = uint4(0u);
                b_dst4[1] = uint4(0u);
            }
            if (is_a_meta) {
                if (a_valid) {
                    s_a[0][meta_idx] = S_a_buf[a_grp_base];
                    sum_a[0][meta_idx] = Sum_a_buf[a_grp_base];
                } else {
                    s_a[0][meta_idx] = 0.0f;
                    sum_a[0][meta_idx] = 0.0f;
                }
            } else {
                if (w_meta_valid) {
                    const float2 sb = hm_unpack_sb(W_sb[w_grp_base]);
                    sb_w[0][meta_idx] = float2(sb.x, fma(128.0f, sb.x, sb.y));
                } else {
                    sb_w[0][meta_idx] = float2(0.0f);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int g = 0; g < n_grp; ++g) {
            const int cur = g & 1;
            const int nxt = (g + 1) & 1;
            const int k0 = g * BK;
            const bool has_next = (g + 1 < n_grp);

            // Hardware 122-TOPS int8 x int8 -> int32 on ready buffer `cur`
            auto sA = tA.slice(k0, m0);
            if (cur == 0) {
                op.run(sA, tB0, dot_i32);
            } else {
                op.run(sA, tB1, dot_i32);
            }

            // Prefetch group g + 1 from device memory before FP32 epilogue to overlap load latency with FMA
            uint4 w0_nxt = uint4(0u), w1_nxt = uint4(0u);
            float sa_nxt = 0.0f, suma_nxt = 0.0f;
            HmScaleBias sb_raw_nxt = HmScaleBias{ushort(0), ushort(0)};
            if (has_next) {
                const size_t g_nxt = size_t(g + 1);
                if (b_valid) {
                    const device uint4* w_row4 = w_base4 + g_nxt * 4u;
                    w0_nxt = w_row4[0];
                    w1_nxt = w_row4[1];
                }
                if (is_a_meta) {
                    if (a_valid) {
                        sa_nxt = S_a_buf[a_grp_base + g_nxt];
                        suma_nxt = Sum_a_buf[a_grp_base + g_nxt];
                    }
                } else {
                    if (w_meta_valid) {
                        sb_raw_nxt = W_sb[w_grp_base + g_nxt];
                    }
                }
            }

            // Per-group-64 exact FP32 dequant + accumulate from buffer `cur`
            #pragma unroll
            for (uint16_t i = 0; i < dot_i32.get_capacity(); ++i) {
                if (dot_i32.is_valid_element(i)) {
                    auto idx = dot_i32.get_multidimensional_index(i);
                    const float2 sb = sb_w[cur][uint(idx[0])];
                    const float sa = s_a[cur][uint(idx[1])];
                    const float corr = sb.y * sum_a[cur][uint(idx[1])];
                    acc_f32[i] = fma(sa, fma(float(dot_i32[i]), sb.x, corr), acc_f32[i]);
                }
            }

            // Commit prefetched group g + 1 into buffer `nxt`, then ONE barrier per K-group!
            if (has_next) {
                threadgroup uint4* b_dst4 = B_smem_u4[nxt] + b_row * 4u + b_half;
                if (b_valid) {
                    b_dst4[0] = w0_nxt ^ sign_mask;
                    b_dst4[1] = w1_nxt ^ sign_mask;
                } else {
                    b_dst4[0] = uint4(0u);
                    b_dst4[1] = uint4(0u);
                }
                if (is_a_meta) {
                    s_a[nxt][meta_idx] = sa_nxt;
                    sum_a[nxt][meta_idx] = suma_nxt;
                } else {
                    if (w_meta_valid) {
                        const float2 sb = hm_unpack_sb(sb_raw_nxt);
                        sb_w[nxt][meta_idx] = float2(sb.x, fma(128.0f, sb.x, sb.y));
                    } else {
                        sb_w[nxt][meta_idx] = float2(0.0f);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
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

// ----------------------------------------------------------------------------
// 5. 4-bit AFFINE4_G64 Runtime Re-quantizer & Coalesced Register GEMV (Draft lm_head)
//    Weight layout (AFFINE4_G64):
//      W_q4 : [N, K/2] uint8 packed 2 nibbles/byte (lo nibble = even col, hi nibble = odd col)
//             -> 32 bytes = 4 x uint2 per 64-weight group (8 bytes = 16 weights per lane!)
//      W_sb4: [N, K/64] HmScaleBias { bf16 scale, bf16 bias }
// ----------------------------------------------------------------------------
inline uint hm_quant4_nibble(uchar q8, float sc8, float bi8, float bi4_rt, float inv_sc4_rt) {
    const float w = fma(float(q8), sc8, bi8);
    return uint(clamp(int32_t(rint((w - bi4_rt) * inv_sc4_rt)), 0, 15));
}

// Re-quantizes AFFINE8_G64 [N, K] -> AFFINE4_G64 [N, K/2] + [N, K/64] HmScaleBias
// 4 lanes per 64-weight group, 32 groups per TG (128 threads), 100% coalesced uint4 reads & uint2 writes!
// Grid: ((N * (K/64) + 31) / 32, 1, 1), TG: (128, 1, 1)
kernel void hm_requant_affine8_to_affine4_g64(
    const device uint4* W_q8 [[buffer(0)]],
    const device HmScaleBias* W_sb8 [[buffer(1)]],
    device uint2* W_q4 [[buffer(2)]],
    device HmScaleBias* W_sb4 [[buffer(3)]],
    constant DenseArgs& a [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const size_t n_grp_total = size_t(a.N) * size_t(a.K >> 6u);
    const size_t g_global = size_t(tgid) * 32u + size_t(tid >> 2u);
    if (g_global >= n_grp_total) return;

    const uint sub = tid & 3u;
    const size_t chunk_idx = g_global * 4u + size_t(sub);
    const uint4 raw = W_q8[chunk_idx];
    const float2 sb8 = hm_unpack_sb(W_sb8[g_global]);

    const uchar4 u0 = as_type<uchar4>(raw.x);
    const uchar4 u1 = as_type<uchar4>(raw.y);
    const uchar4 u2 = as_type<uchar4>(raw.z);
    const uchar4 u3 = as_type<uchar4>(raw.w);

    const uchar4 mn4 = min(min(u0, u1), min(u2, u3));
    const uchar4 mx4 = max(max(u0, u1), max(u2, u3));
    uint q_min = uint(min(min(mn4.x, mn4.y), min(mn4.z, mn4.w)));
    uint q_max = uint(max(max(mx4.x, mx4.y), max(mx4.z, mx4.w)));

    // 4-lane quad reduction (lane & 3 in 0..3 -> uniform across the 4-lane quad)
    q_min = min(q_min, simd_shuffle_xor(q_min, ushort(1u)));
    q_min = min(q_min, simd_shuffle_xor(q_min, ushort(2u)));
    q_max = max(q_max, simd_shuffle_xor(q_max, ushort(1u)));
    q_max = max(q_max, simd_shuffle_xor(q_max, ushort(2u)));

    const float w_a = fma(float(q_min), sb8.x, sb8.y);
    const float w_b = fma(float(q_max), sb8.x, sb8.y);
    const float w_min = fmin(w_a, w_b);
    const float w_max = fmax(w_a, w_b);

    const float sc4 = (w_max > w_min) ? ((w_max - w_min) / 15.0f) : 0.0f;
    const float bi4 = w_min;
    const HmScaleBias hsb4 = HmScaleBias{hm_f32_to_bf16_rne(sc4), hm_f32_to_bf16_rne(bi4)};
    if (sub == 0u) {
        W_sb4[g_global] = hsb4;
    }

    // Round-tripped BF16 scale & bias so quantized nibbles match exact GPU dequant!
    const float2 sb4_rt = hm_unpack_sb(hsb4);
    const float inv_sc4_rt = (sb4_rt.x > 0.0f) ? (1.0f / sb4_rt.x) : 0.0f;

    const uint p0 =
        (hm_quant4_nibble(u0.x, sb8.x, sb8.y, sb4_rt.y, inv_sc4_rt) <<  0u) |
        (hm_quant4_nibble(u0.y, sb8.x, sb8.y, sb4_rt.y, inv_sc4_rt) <<  4u) |
        (hm_quant4_nibble(u0.z, sb8.x, sb8.y, sb4_rt.y, inv_sc4_rt) <<  8u) |
        (hm_quant4_nibble(u0.w, sb8.x, sb8.y, sb4_rt.y, inv_sc4_rt) << 12u) |
        (hm_quant4_nibble(u1.x, sb8.x, sb8.y, sb4_rt.y, inv_sc4_rt) << 16u) |
        (hm_quant4_nibble(u1.y, sb8.x, sb8.y, sb4_rt.y, inv_sc4_rt) << 20u) |
        (hm_quant4_nibble(u1.z, sb8.x, sb8.y, sb4_rt.y, inv_sc4_rt) << 24u) |
        (hm_quant4_nibble(u1.w, sb8.x, sb8.y, sb4_rt.y, inv_sc4_rt) << 28u);
    const uint p1 =
        (hm_quant4_nibble(u2.x, sb8.x, sb8.y, sb4_rt.y, inv_sc4_rt) <<  0u) |
        (hm_quant4_nibble(u2.y, sb8.x, sb8.y, sb4_rt.y, inv_sc4_rt) <<  4u) |
        (hm_quant4_nibble(u2.z, sb8.x, sb8.y, sb4_rt.y, inv_sc4_rt) <<  8u) |
        (hm_quant4_nibble(u2.w, sb8.x, sb8.y, sb4_rt.y, inv_sc4_rt) << 12u) |
        (hm_quant4_nibble(u3.x, sb8.x, sb8.y, sb4_rt.y, inv_sc4_rt) << 16u) |
        (hm_quant4_nibble(u3.y, sb8.x, sb8.y, sb4_rt.y, inv_sc4_rt) << 20u) |
        (hm_quant4_nibble(u3.z, sb8.x, sb8.y, sb4_rt.y, inv_sc4_rt) << 24u) |
        (hm_quant4_nibble(u3.w, sb8.x, sb8.y, sb4_rt.y, inv_sc4_rt) << 28u);
    W_q4[chunk_idx] = uint2(p0, p1);
}

struct DenseStridedArgs {
    uint M;
    uint N;
    uint K;
    uint out_is_f32;
    uint out_stride;   // 0 -> N
    uint col_offset;   // column offset into Y
    uint max_src_rows; // bounds check for indexed source row_ids
    uint _pad;
};

// Re-quantizes selected row_ids[0..N-1] from AFFINE8_G64 -> contiguous AFFINE4_G64 [N, K/2] + [N, K/64]
// Used to build compact Core vocab shortlist (e.g. 49,152 rows = 56.6 MB instead of 286 MB!) at startup.
// Grid: ((N * (K/64) + 31) / 32, 1, 1), TG: (128, 1, 1)
kernel void hm_requant_affine8_to_affine4_g64_indexed(
    const device uint4* W_q8 [[buffer(0)]],
    const device HmScaleBias* W_sb8 [[buffer(1)]],
    const device int* row_ids [[buffer(2)]],
    device uint2* W_q4 [[buffer(3)]],
    device HmScaleBias* W_sb4 [[buffer(4)]],
    constant DenseStridedArgs& a [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint n_grp_row = a.K >> 6u;
    const size_t n_grp_total = size_t(a.N) * size_t(n_grp_row);
    const size_t g_out = size_t(tgid) * 32u + size_t(tid >> 2u);
    if (g_out >= n_grp_total) return;

    const uint out_row = uint(g_out / size_t(n_grp_row));
    const uint grp_in_row = uint(g_out - size_t(out_row) * size_t(n_grp_row));
    uint src_row = out_row;
    if (a.out_is_f32 == 0u) {
        const int raw_id = row_ids[out_row];
        src_row = (raw_id >= 0 && uint(raw_id) < a.max_src_rows) ? uint(raw_id) : 0u;
    }
    const size_t g_src = size_t(src_row) * size_t(n_grp_row) + size_t(grp_in_row);

    const uint sub = tid & 3u;
    const uint4 raw = W_q8[g_src * 4u + size_t(sub)];
    const float2 sb8 = hm_unpack_sb(W_sb8[g_src]);

    const uchar4 u0 = as_type<uchar4>(raw.x);
    const uchar4 u1 = as_type<uchar4>(raw.y);
    const uchar4 u2 = as_type<uchar4>(raw.z);
    const uchar4 u3 = as_type<uchar4>(raw.w);

    const uchar4 mn4 = min(min(u0, u1), min(u2, u3));
    const uchar4 mx4 = max(max(u0, u1), max(u2, u3));
    uint q_min = uint(min(min(mn4.x, mn4.y), min(mn4.z, mn4.w)));
    uint q_max = uint(max(max(mx4.x, mx4.y), max(mx4.z, mx4.w)));

    q_min = min(q_min, simd_shuffle_xor(q_min, ushort(1u)));
    q_min = min(q_min, simd_shuffle_xor(q_min, ushort(2u)));
    q_max = max(q_max, simd_shuffle_xor(q_max, ushort(1u)));
    q_max = max(q_max, simd_shuffle_xor(q_max, ushort(2u)));

    const float w_a = fma(float(q_min), sb8.x, sb8.y);
    const float w_b = fma(float(q_max), sb8.x, sb8.y);
    const float w_min = fmin(w_a, w_b);
    const float w_max = fmax(w_a, w_b);

    const float sc4 = (w_max > w_min) ? ((w_max - w_min) / 15.0f) : 0.0f;
    const float bi4 = w_min;
    const HmScaleBias hsb4 = HmScaleBias{hm_f32_to_bf16_rne(sc4), hm_f32_to_bf16_rne(bi4)};
    if (sub == 0u) {
        W_sb4[g_out] = hsb4;
    }

    const float2 sb4_rt = hm_unpack_sb(hsb4);
    const float inv_sc4_rt = (sb4_rt.x > 0.0f) ? (1.0f / sb4_rt.x) : 0.0f;

    const uint p0 =
        (hm_quant4_nibble(u0.x, sb8.x, sb8.y, sb4_rt.y, inv_sc4_rt) <<  0u) |
        (hm_quant4_nibble(u0.y, sb8.x, sb8.y, sb4_rt.y, inv_sc4_rt) <<  4u) |
        (hm_quant4_nibble(u0.z, sb8.x, sb8.y, sb4_rt.y, inv_sc4_rt) <<  8u) |
        (hm_quant4_nibble(u0.w, sb8.x, sb8.y, sb4_rt.y, inv_sc4_rt) << 12u) |
        (hm_quant4_nibble(u1.x, sb8.x, sb8.y, sb4_rt.y, inv_sc4_rt) << 16u) |
        (hm_quant4_nibble(u1.y, sb8.x, sb8.y, sb4_rt.y, inv_sc4_rt) << 20u) |
        (hm_quant4_nibble(u1.z, sb8.x, sb8.y, sb4_rt.y, inv_sc4_rt) << 24u) |
        (hm_quant4_nibble(u1.w, sb8.x, sb8.y, sb4_rt.y, inv_sc4_rt) << 28u);
    const uint p1 =
        (hm_quant4_nibble(u2.x, sb8.x, sb8.y, sb4_rt.y, inv_sc4_rt) <<  0u) |
        (hm_quant4_nibble(u2.y, sb8.x, sb8.y, sb4_rt.y, inv_sc4_rt) <<  4u) |
        (hm_quant4_nibble(u2.z, sb8.x, sb8.y, sb4_rt.y, inv_sc4_rt) <<  8u) |
        (hm_quant4_nibble(u2.w, sb8.x, sb8.y, sb4_rt.y, inv_sc4_rt) << 12u) |
        (hm_quant4_nibble(u3.x, sb8.x, sb8.y, sb4_rt.y, inv_sc4_rt) << 16u) |
        (hm_quant4_nibble(u3.y, sb8.x, sb8.y, sb4_rt.y, inv_sc4_rt) << 20u) |
        (hm_quant4_nibble(u3.z, sb8.x, sb8.y, sb4_rt.y, inv_sc4_rt) << 24u) |
        (hm_quant4_nibble(u3.w, sb8.x, sb8.y, sb4_rt.y, inv_sc4_rt) << 28u);
    W_q4[g_out * 4u + size_t(sub)] = uint2(p0, p1);
}

struct HmA4Reg16 {
    float4 v0;
    float4 v1;
    float4 v2;
    float4 v3;
};

static inline __attribute__((always_inline)) HmA4Reg16 hm_affine4_unpack_16(
    const uint2 raw,
    const float sc,
    const float bi
) {
    HmA4Reg16 w;
    w.v0 = float4(
        fma(float((raw.x >>  0u) & 0xFu), sc, bi),
        fma(float((raw.x >>  4u) & 0xFu), sc, bi),
        fma(float((raw.x >>  8u) & 0xFu), sc, bi),
        fma(float((raw.x >> 12u) & 0xFu), sc, bi));
    w.v1 = float4(
        fma(float((raw.x >> 16u) & 0xFu), sc, bi),
        fma(float((raw.x >> 20u) & 0xFu), sc, bi),
        fma(float((raw.x >> 24u) & 0xFu), sc, bi),
        fma(float((raw.x >> 28u) & 0xFu), sc, bi));
    w.v2 = float4(
        fma(float((raw.y >>  0u) & 0xFu), sc, bi),
        fma(float((raw.y >>  4u) & 0xFu), sc, bi),
        fma(float((raw.y >>  8u) & 0xFu), sc, bi),
        fma(float((raw.y >> 12u) & 0xFu), sc, bi));
    w.v3 = float4(
        fma(float((raw.y >> 16u) & 0xFu), sc, bi),
        fma(float((raw.y >> 20u) & 0xFu), sc, bi),
        fma(float((raw.y >> 24u) & 0xFu), sc, bi),
        fma(float((raw.y >> 28u) & 0xFu), sc, bi));
    return w;
}

static inline __attribute__((always_inline)) float hm_affine4_dot_bf16_16(
    const uint4 x_lo,
    const uint4 x_hi,
    const HmA4Reg16 w
) {
    const bfloat2 b0 = as_type<bfloat2>(x_lo.x);
    const bfloat2 b1 = as_type<bfloat2>(x_lo.y);
    const bfloat2 b2 = as_type<bfloat2>(x_lo.z);
    const bfloat2 b3 = as_type<bfloat2>(x_lo.w);
    const bfloat2 b4 = as_type<bfloat2>(x_hi.x);
    const bfloat2 b5 = as_type<bfloat2>(x_hi.y);
    const bfloat2 b6 = as_type<bfloat2>(x_hi.z);
    const bfloat2 b7 = as_type<bfloat2>(x_hi.w);

    float s0 = fma(float(b0.x), w.v0.x, fma(float(b0.y), w.v0.y, 0.0f));
    float s1 = fma(float(b1.x), w.v0.z, fma(float(b1.y), w.v0.w, 0.0f));
    s0 = fma(float(b2.x), w.v1.x, fma(float(b2.y), w.v1.y, s0));
    s1 = fma(float(b3.x), w.v1.z, fma(float(b3.y), w.v1.w, s1));
    s0 = fma(float(b4.x), w.v2.x, fma(float(b4.y), w.v2.y, s0));
    s1 = fma(float(b5.x), w.v2.z, fma(float(b5.y), w.v2.w, s1));
    s0 = fma(float(b6.x), w.v3.x, fma(float(b6.y), w.v3.y, s0));
    s1 = fma(float(b7.x), w.v3.z, fma(float(b7.y), w.v3.w, s1));
    return s0 + s1;
}

static inline __attribute__((always_inline)) void hm_affine4_store_out(
    float sum,
    uint m,
    uint row,
    device bfloat* Y_bf16,
    device float* Y_f32,
    constant DenseStridedArgs& a
) {
    const uint stride = (a.out_stride != 0u) ? a.out_stride : a.N;
    const size_t out_idx = size_t(m) * size_t(stride) + size_t(a.col_offset) + size_t(row);
    if (a.out_is_f32 != 0u) Y_f32[out_idx] = sum;
    else Y_bf16[out_idx] = bfloat(sum);
}

// AFFINE4_G64 GEMV M=1 (NR=2 rows/SG, 8 rows/TG -> Grid ((N+7)/8, 1, 1), TG (128, 1, 1))
// Pre-issues BOTH row weight loads + packed 32-bit scale/bias + X upfront for 2x DRAM MLP!
kernel void hm_affine4_gemv_m1(
    const device bfloat* X [[buffer(0)]],
    const device uint2* W_q4 [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    device bfloat* Y_bf16 [[buffer(3)]],
    device float* Y_f32 [[buffer(4)]],
    constant DenseStridedArgs& a [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint row0 = tgid * 8u + sgid * 2u;
    if (row0 >= a.N || a.M == 0u) return;
    const uint row1 = row0 + 1u;
    const bool row1_valid = (row1 < a.N);

    const uint K = a.K;
    const uint n_grp = K >> 6u;
    const size_t stride_u2 = size_t(K >> 4u);
    const device uint2* w_row0 = W_q4 + size_t(row0) * stride_u2;
    const device uint* sb_row0 = (const device uint*)(W_sb + size_t(row0) * size_t(n_grp));
    const device uint2* w_row1 = row1_valid ? (w_row0 + stride_u2) : w_row0;
    const device uint* sb_row1 = row1_valid ? (sb_row0 + size_t(n_grp)) : sb_row0;

    float a0 = 0.0f, a1 = 0.0f;
    for (uint kbase = 0u; kbase < K; kbase += 512u) {
        const uint k0 = kbase + lane * 16u;
        if (k0 < K) {
            const uint g = k0 >> 6u;
            const uint w_idx = k0 >> 4u;

            const uint2 raw0 = w_row0[w_idx];
            const uint2 raw1 = w_row1[w_idx];
            const uint sb0_u32 = sb_row0[g];
            const uint sb1_u32 = sb_row1[g];
            const device bfloat* xm = X + k0;
            const uint4 x_lo = *(const device uint4*)(xm);
            const uint4 x_hi = *(const device uint4*)(xm + 8u);

            const float2 sb0 = hm_unpack_sb_u32(sb0_u32);
            const HmA4Reg16 w0 = hm_affine4_unpack_16(raw0, sb0.x, sb0.y);
            a0 += hm_affine4_dot_bf16_16(x_lo, x_hi, w0);

            if (row1_valid) {
                const float2 sb1 = hm_unpack_sb_u32(sb1_u32);
                const HmA4Reg16 w1 = hm_affine4_unpack_16(raw1, sb1.x, sb1.y);
                a1 += hm_affine4_dot_bf16_16(x_lo, x_hi, w1);
            }
        }
    }

    const float s0 = simd_sum(a0);
    if (lane == 0u) hm_affine4_store_out(s0, 0u, row0, Y_bf16, Y_f32, a);
    if (row1_valid) {
        const float s1 = simd_sum(a1);
        if (lane == 0u) hm_affine4_store_out(s1, 0u, row1, Y_bf16, Y_f32, a);
    }
}

// AFFINE4_G64 GEMV M=2..4 (NR=2 rows/SG, 8 rows/TG -> Grid ((N+7)/8, 1, 1), TG (128, 1, 1))
kernel void hm_affine4_gemv_m4(
    const device bfloat* X [[buffer(0)]],
    const device uint2* W_q4 [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    device bfloat* Y_bf16 [[buffer(3)]],
    device float* Y_f32 [[buffer(4)]],
    constant DenseStridedArgs& a [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint row0 = tgid * 8u + sgid * 2u;
    if (row0 >= a.N || a.M == 0u) return;
    const uint row1 = row0 + 1u;
    const bool row1_valid = (row1 < a.N);

    const uint K = a.K;
    const uint n_grp = K >> 6u;
    const size_t stride_u2 = size_t(K >> 4u);
    const size_t stride_x = size_t(K);
    const device uint2* w_row0 = W_q4 + size_t(row0) * stride_u2;
    const device uint* sb_row0 = (const device uint*)(W_sb + size_t(row0) * size_t(n_grp));
    const device uint2* w_row1 = row1_valid ? (w_row0 + stride_u2) : w_row0;
    const device uint* sb_row1 = row1_valid ? (sb_row0 + size_t(n_grp)) : sb_row0;

    float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
    float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;

    for (uint kbase = 0u; kbase < K; kbase += 512u) {
        const uint k0 = kbase + lane * 16u;
        if (k0 < K) {
            const uint g = k0 >> 6u;
            const uint w_idx = k0 >> 4u;

            const uint2 raw0 = w_row0[w_idx];
            const uint2 raw1 = w_row1[w_idx];
            const uint sb0_u32 = sb_row0[g];
            const uint sb1_u32 = sb_row1[g];

            const device bfloat* x0p = X + k0;
            const uint4 x0_lo = *(const device uint4*)(x0p);
            const uint4 x0_hi = *(const device uint4*)(x0p + 8u);
            const uint4 x1_lo = (1u < a.M) ? *(const device uint4*)(x0p + stride_x) : uint4(0u);
            const uint4 x1_hi = (1u < a.M) ? *(const device uint4*)(x0p + stride_x + 8u) : uint4(0u);
            const uint4 x2_lo = (2u < a.M) ? *(const device uint4*)(x0p + stride_x * 2u) : uint4(0u);
            const uint4 x2_hi = (2u < a.M) ? *(const device uint4*)(x0p + stride_x * 2u + 8u) : uint4(0u);
            const uint4 x3_lo = (3u < a.M) ? *(const device uint4*)(x0p + stride_x * 3u) : uint4(0u);
            const uint4 x3_hi = (3u < a.M) ? *(const device uint4*)(x0p + stride_x * 3u + 8u) : uint4(0u);

            const float2 sb0 = hm_unpack_sb_u32(sb0_u32);
            const HmA4Reg16 w0 = hm_affine4_unpack_16(raw0, sb0.x, sb0.y);
            a00 += hm_affine4_dot_bf16_16(x0_lo, x0_hi, w0);
            if (1u < a.M) a01 += hm_affine4_dot_bf16_16(x1_lo, x1_hi, w0);
            if (2u < a.M) a02 += hm_affine4_dot_bf16_16(x2_lo, x2_hi, w0);
            if (3u < a.M) a03 += hm_affine4_dot_bf16_16(x3_lo, x3_hi, w0);

            if (row1_valid) {
                const float2 sb1 = hm_unpack_sb_u32(sb1_u32);
                const HmA4Reg16 w1 = hm_affine4_unpack_16(raw1, sb1.x, sb1.y);
                a10 += hm_affine4_dot_bf16_16(x0_lo, x0_hi, w1);
                if (1u < a.M) a11 += hm_affine4_dot_bf16_16(x1_lo, x1_hi, w1);
                if (2u < a.M) a12 += hm_affine4_dot_bf16_16(x2_lo, x2_hi, w1);
                if (3u < a.M) a13 += hm_affine4_dot_bf16_16(x3_lo, x3_hi, w1);
            }
        }
    }

    {
        const float s0 = simd_sum(a00);
        if (lane == 0u) hm_affine4_store_out(s0, 0u, row0, Y_bf16, Y_f32, a);
        if (row1_valid) {
            const float s1 = simd_sum(a10);
            if (lane == 0u) hm_affine4_store_out(s1, 0u, row1, Y_bf16, Y_f32, a);
        }
    }
    if (1u < a.M) {
        const float s0 = simd_sum(a01);
        if (lane == 0u) hm_affine4_store_out(s0, 1u, row0, Y_bf16, Y_f32, a);
        if (row1_valid) {
            const float s1 = simd_sum(a11);
            if (lane == 0u) hm_affine4_store_out(s1, 1u, row1, Y_bf16, Y_f32, a);
        }
    }
    if (2u < a.M) {
        const float s0 = simd_sum(a02);
        if (lane == 0u) hm_affine4_store_out(s0, 2u, row0, Y_bf16, Y_f32, a);
        if (row1_valid) {
            const float s1 = simd_sum(a12);
            if (lane == 0u) hm_affine4_store_out(s1, 2u, row1, Y_bf16, Y_f32, a);
        }
    }
    if (3u < a.M) {
        const float s0 = simd_sum(a03);
        if (lane == 0u) hm_affine4_store_out(s0, 3u, row0, Y_bf16, Y_f32, a);
        if (row1_valid) {
            const float s1 = simd_sum(a13);
            if (lane == 0u) hm_affine4_store_out(s1, 3u, row1, Y_bf16, Y_f32, a);
        }
    }
}

// AFFINE4_G64 GEMV M=5..8 (NR=1 row/SG, 4 rows/TG -> Grid ((N+3)/4, 1, 1), TG (128, 1, 1))
kernel void hm_affine4_gemv_m8(
    const device bfloat* X [[buffer(0)]],
    const device uint2* W_q4 [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    device bfloat* Y_bf16 [[buffer(3)]],
    device float* Y_f32 [[buffer(4)]],
    constant DenseStridedArgs& a [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint row = tgid * 4u + sgid;
    if (row >= a.N || a.M == 0u) return;

    const uint K = a.K;
    const uint n_grp = K >> 6u;
    const size_t stride_u2 = size_t(K >> 4u);
    const size_t stride_x = size_t(K);
    const device uint2* w_row2 = W_q4 + size_t(row) * stride_u2;
    const device uint* sb_row = (const device uint*)(W_sb + size_t(row) * size_t(n_grp));

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    for (uint kbase = 0u; kbase < K; kbase += 512u) {
        const uint k0 = kbase + lane * 16u;
        if (k0 < K) {
            const uint2 raw = w_row2[k0 >> 4u];
            const float2 sb = hm_unpack_sb_u32(sb_row[k0 >> 6u]);
            const HmA4Reg16 w = hm_affine4_unpack_16(raw, sb.x, sb.y);
            const device bfloat* xp = X + k0;
            a0 += hm_affine4_dot_bf16_16(*(const device uint4*)(xp), *(const device uint4*)(xp + 8u), w);
            if (1u < a.M) { const device bfloat* xm = xp + stride_x * 1u; a1 += hm_affine4_dot_bf16_16(*(const device uint4*)(xm), *(const device uint4*)(xm + 8u), w); }
            if (2u < a.M) { const device bfloat* xm = xp + stride_x * 2u; a2 += hm_affine4_dot_bf16_16(*(const device uint4*)(xm), *(const device uint4*)(xm + 8u), w); }
            if (3u < a.M) { const device bfloat* xm = xp + stride_x * 3u; a3 += hm_affine4_dot_bf16_16(*(const device uint4*)(xm), *(const device uint4*)(xm + 8u), w); }
            if (4u < a.M) { const device bfloat* xm = xp + stride_x * 4u; a4 += hm_affine4_dot_bf16_16(*(const device uint4*)(xm), *(const device uint4*)(xm + 8u), w); }
            if (5u < a.M) { const device bfloat* xm = xp + stride_x * 5u; a5 += hm_affine4_dot_bf16_16(*(const device uint4*)(xm), *(const device uint4*)(xm + 8u), w); }
            if (6u < a.M) { const device bfloat* xm = xp + stride_x * 6u; a6 += hm_affine4_dot_bf16_16(*(const device uint4*)(xm), *(const device uint4*)(xm + 8u), w); }
            if (7u < a.M) { const device bfloat* xm = xp + stride_x * 7u; a7 += hm_affine4_dot_bf16_16(*(const device uint4*)(xm), *(const device uint4*)(xm + 8u), w); }
        }
    }

    { const float s = simd_sum(a0); if (lane == 0u) hm_affine4_store_out(s, 0u, row, Y_bf16, Y_f32, a); }
    if (1u < a.M) { const float s = simd_sum(a1); if (lane == 0u) hm_affine4_store_out(s, 1u, row, Y_bf16, Y_f32, a); }
    if (2u < a.M) { const float s = simd_sum(a2); if (lane == 0u) hm_affine4_store_out(s, 2u, row, Y_bf16, Y_f32, a); }
    if (3u < a.M) { const float s = simd_sum(a3); if (lane == 0u) hm_affine4_store_out(s, 3u, row, Y_bf16, Y_f32, a); }
    if (4u < a.M) { const float s = simd_sum(a4); if (lane == 0u) hm_affine4_store_out(s, 4u, row, Y_bf16, Y_f32, a); }
    if (5u < a.M) { const float s = simd_sum(a5); if (lane == 0u) hm_affine4_store_out(s, 5u, row, Y_bf16, Y_f32, a); }
    if (6u < a.M) { const float s = simd_sum(a6); if (lane == 0u) hm_affine4_store_out(s, 6u, row, Y_bf16, Y_f32, a); }
    if (7u < a.M) { const float s = simd_sum(a7); if (lane == 0u) hm_affine4_store_out(s, 7u, row, Y_bf16, Y_f32, a); }
}

// Indexed AFFINE8_G64 GEMV M=1..8 -> FP32 (for prompt-augmented dynamic shortlist rows!)
// Computes U = a.N arbitrary rows `row_ids[0..U-1]` directly from mmap'd AFFINE8_G64 lm_head
// and writes to Y_f32[m * out_stride + col_offset + u]. Runs CONCURRENTLY with Core 48K GEMV!
// Grid: ((U + 3) / 4, 1, 1), TG: (128, 1, 1) (4 simdgroups, 1 row/SG)
kernel void hm_affine8_indexed_gemv_f32(
    const device bfloat* X [[buffer(0)]],
    const device uint4* W_q8 [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    const device int* row_ids [[buffer(3)]],
    device float* Y_f32 [[buffer(4)]],
    constant DenseStridedArgs& a [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint u = tgid * 4u + sgid;
    if (u >= a.N || a.M == 0u) return;

    const int raw_id = row_ids[u];
    const uint src_row = (raw_id >= 0 && uint(raw_id) < a.max_src_rows) ? uint(raw_id) : 0u;

    const uint K = a.K;
    const uint n_grp = K >> 6u;
    const size_t stride_u4 = size_t(K >> 4u);
    const size_t stride_x = size_t(K);
    const device uint4* w_row = W_q8 + size_t(src_row) * stride_u4;
    const device uint* sb_row = (const device uint*)(W_sb + size_t(src_row) * size_t(n_grp));

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    for (uint kbase = 0u; kbase < K; kbase += 512u) {
        const uint k0 = kbase + lane * 16u;
        if (k0 < K) {
            const uint4 raw = w_row[k0 >> 4u];
            const float2 sb = hm_unpack_sb_u32(sb_row[k0 >> 6u]);
            const HmA8Reg16 w = hm_affine8_unpack_16_reg(raw, sb.x, sb.y);
            const device bfloat* xp = X + k0;
            a0 += hm_affine8_dot_bf16_16_reg(*(const device uint4*)(xp), *(const device uint4*)(xp + 8u), w);
            if (1u < a.M) { const device bfloat* xm = xp + stride_x * 1u; a1 += hm_affine8_dot_bf16_16_reg(*(const device uint4*)(xm), *(const device uint4*)(xm + 8u), w); }
            if (2u < a.M) { const device bfloat* xm = xp + stride_x * 2u; a2 += hm_affine8_dot_bf16_16_reg(*(const device uint4*)(xm), *(const device uint4*)(xm + 8u), w); }
            if (3u < a.M) { const device bfloat* xm = xp + stride_x * 3u; a3 += hm_affine8_dot_bf16_16_reg(*(const device uint4*)(xm), *(const device uint4*)(xm + 8u), w); }
            if (4u < a.M) { const device bfloat* xm = xp + stride_x * 4u; a4 += hm_affine8_dot_bf16_16_reg(*(const device uint4*)(xm), *(const device uint4*)(xm + 8u), w); }
            if (5u < a.M) { const device bfloat* xm = xp + stride_x * 5u; a5 += hm_affine8_dot_bf16_16_reg(*(const device uint4*)(xm), *(const device uint4*)(xm + 8u), w); }
            if (6u < a.M) { const device bfloat* xm = xp + stride_x * 6u; a6 += hm_affine8_dot_bf16_16_reg(*(const device uint4*)(xm), *(const device uint4*)(xm + 8u), w); }
            if (7u < a.M) { const device bfloat* xm = xp + stride_x * 7u; a7 += hm_affine8_dot_bf16_16_reg(*(const device uint4*)(xm), *(const device uint4*)(xm + 8u), w); }
        }
    }

    const uint out_stride = (a.out_stride != 0u) ? a.out_stride : (a.col_offset + a.N);
    const size_t col = size_t(a.col_offset) + size_t(u);
    { const float s = simd_sum(a0); if (lane == 0u) Y_f32[col] = s; }
    if (1u < a.M) { const float s = simd_sum(a1); if (lane == 0u) Y_f32[size_t(1u) * size_t(out_stride) + col] = s; }
    if (2u < a.M) { const float s = simd_sum(a2); if (lane == 0u) Y_f32[size_t(2u) * size_t(out_stride) + col] = s; }
    if (3u < a.M) { const float s = simd_sum(a3); if (lane == 0u) Y_f32[size_t(3u) * size_t(out_stride) + col] = s; }
    if (4u < a.M) { const float s = simd_sum(a4); if (lane == 0u) Y_f32[size_t(4u) * size_t(out_stride) + col] = s; }
    if (5u < a.M) { const float s = simd_sum(a5); if (lane == 0u) Y_f32[size_t(5u) * size_t(out_stride) + col] = s; }
    if (6u < a.M) { const float s = simd_sum(a6); if (lane == 0u) Y_f32[size_t(6u) * size_t(out_stride) + col] = s; }
    if (7u < a.M) { const float s = simd_sum(a7); if (lane == 0u) Y_f32[size_t(7u) * size_t(out_stride) + col] = s; }
}

// ============================================================================
// 6. HMQ v2 Progressive MSB-First Dense & lm_head Kernels (Full 8b + Lite 4b)
//
// Weight layout in HMQ v2 (AFFINE8_PROG_G64, 64 weights/group):
//   W_base  (32 B/grp = 4 x uint2 = 2 x uint4): hi4[i] = (q[i] >> 4) & 0xF
//     byte j (0..31) holds hi4[2j] | (hi4[2j+1] << 4)
//   W_delta (32 B/grp = 4 x uint2 = 2 x uint4): lo4[i] = q[i] & 0xF
//     byte j (0..31) holds lo4[2j] | (lo4[2j+1] << 4)
//   W_sb    ( 4 B/grp = HmScaleBias { bf16 scale, bf16 bias })
//
// Full reconstruction (0-ULP bit-exact with AFFINE8_G64):
//   q[i] = (hi4[i] << 4) | lo4[i],  w = fma(float(q[i]), scale, bias)
// Lite reconstruction (reads ONLY W_base + W_sb, ZERO W_delta reads!):
//   s_eff = scale * s_mult,  b_eff = fma(b_shift, scale, bias)
//   w = fma(float(hi4[i]), s_eff, b_eff)
// ============================================================================

// Reconstruct 8 contiguous uint8 weights [q0..q7] from 1 base uint32 (8 hi4) + 1 delta uint32 (8 lo4).
// Returns uint2(w0=[q0,q1,q2,q3], w1=[q4,q5,q6,q7]).
static inline __attribute__((always_inline)) uint2 hm_prog8_reconstruct_8_u8(
    const uint bw,
    const uint dw
) {
    const uint e = ((bw & 0x0F0F0F0Fu) << 4u) | (dw & 0x0F0F0F0Fu);        // [q0, q2, q4, q6]
    const uint o = (bw & 0xF0F0F0F0u) | ((dw >> 4u) & 0x0F0F0F0Fu);        // [q1, q3, q5, q7]
    const uint w0 = (e & 0x000000FFu)
                  | ((o & 0x000000FFu) << 8u)
                  | ((e & 0x0000FF00u) << 8u)
                  | ((o & 0x0000FF00u) << 16u);
    const uint w1 = ((e >> 16u) & 0x000000FFu)
                  | ((o >>  8u) & 0x0000FF00u)
                  | ((e >>  8u) & 0x00FF0000u)
                  | (o & 0xFF000000u);
    return uint2(w0, w1);
}

// Reconstruct 32 weights (half a 64-weight group) from uint4 base + uint4 delta into 2 x uint4 in TG-SRAM.
// xor_mask = 0u -> uint8_t [0..255] (BF16 NAX); xor_mask = 0x80808080u -> int8_t [-128..127] (INT8 NAX).
static inline __attribute__((always_inline)) void hm_prog8_store_32_u8(
    const uint4 b4,
    const uint4 d4,
    threadgroup uint4* dst4,
    const uint xor_mask
) {
    const uint2 p0 = hm_prog8_reconstruct_8_u8(b4.x, d4.x);
    const uint2 p1 = hm_prog8_reconstruct_8_u8(b4.y, d4.y);
    const uint2 p2 = hm_prog8_reconstruct_8_u8(b4.z, d4.z);
    const uint2 p3 = hm_prog8_reconstruct_8_u8(b4.w, d4.w);
    const uint4 m4 = uint4(xor_mask);
    dst4[0] = uint4(p0.x, p0.y, p1.x, p1.y) ^ m4;
    dst4[1] = uint4(p2.x, p2.y, p3.x, p3.y) ^ m4;
}

// Unpack 16 weights from AFFINE8_PROG_G64 (uint2 base + uint2 delta) into pure-SSA HmA8Reg16.
// Uses vectorized even_q4/odd_q4 bitwise unpack and preserves exact sequential order [w0..w15]
// so hm_affine8_dot_bf16_16_reg is 0-ULP bit-exact with HMQ v1 hm_affine8_gemv_*!
static inline __attribute__((always_inline)) HmA8Reg16 hm_affine8_prog_unpack_16_reg(
    const uint2 b2,
    const uint2 d2,
    const float sc,
    const float bi
) {
    const uchar4 e0 = as_type<uchar4>(((b2.x & 0x0F0F0F0Fu) << 4u) | (d2.x & 0x0F0F0F0Fu));
    const uchar4 o0 = as_type<uchar4>((b2.x & 0xF0F0F0F0u) | ((d2.x >> 4u) & 0x0F0F0F0Fu));
    const uchar4 e1 = as_type<uchar4>(((b2.y & 0x0F0F0F0Fu) << 4u) | (d2.y & 0x0F0F0F0Fu));
    const uchar4 o1 = as_type<uchar4>((b2.y & 0xF0F0F0F0u) | ((d2.y >> 4u) & 0x0F0F0F0Fu));

    HmA8Reg16 w;
    w.v0 = float4(fma(float(e0.x), sc, bi), fma(float(o0.x), sc, bi),
                  fma(float(e0.y), sc, bi), fma(float(o0.y), sc, bi));
    w.v1 = float4(fma(float(e0.z), sc, bi), fma(float(o0.z), sc, bi),
                  fma(float(e0.w), sc, bi), fma(float(o0.w), sc, bi));
    w.v2 = float4(fma(float(e1.x), sc, bi), fma(float(o1.x), sc, bi),
                  fma(float(e1.y), sc, bi), fma(float(o1.y), sc, bi));
    w.v3 = float4(fma(float(e1.z), sc, bi), fma(float(o1.z), sc, bi),
                  fma(float(e1.w), sc, bi), fma(float(o1.w), sc, bi));
    return w;
}

// ----------------------------------------------------------------------------
// 6A. Full 8-bit Progressive GEMV for M in {1..8} (0-ULP bit-exact with hm_affine8_gemv_*)
//     NR=2 rows/SG, 8 rows/TG -> Grid ((N+7)/8, 1, 1), TG (128, 1, 1)
// ----------------------------------------------------------------------------
kernel void hm_affine8_prog_gemv_m1(
    const device bfloat* X [[buffer(0)]],
    const device uint2* W_base [[buffer(1)]],
    const device uint2* W_delta [[buffer(2)]],
    const device HmScaleBias* W_sb [[buffer(3)]],
    device bfloat* Y_bf16 [[buffer(4)]],
    device float* Y_f32 [[buffer(5)]],
    constant DenseArgs& a [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint row0 = tgid * 8u + sgid * 2u;
    if (row0 >= a.N || a.M == 0u) return;
    const uint row1 = row0 + 1u;
    const bool row1_valid = (row1 < a.N);

    const uint K = a.K;
    const uint n_grp = K >> 6u;
    const size_t stride_u2 = size_t(K >> 4u);
    const device uint2* wb_row0 = W_base  + size_t(row0) * stride_u2;
    const device uint2* wd_row0 = W_delta + size_t(row0) * stride_u2;
    const device uint*  sb_row0 = (const device uint*)(W_sb + size_t(row0) * size_t(n_grp));
    const device uint2* wb_row1 = row1_valid ? (wb_row0 + stride_u2) : wb_row0;
    const device uint2* wd_row1 = row1_valid ? (wd_row0 + stride_u2) : wd_row0;
    const device uint*  sb_row1 = row1_valid ? (sb_row0 + size_t(n_grp)) : sb_row0;

    float a0 = 0.0f, a1 = 0.0f;
    for (uint kbase = 0u; kbase < K; kbase += 512u) {
        const uint k0 = kbase + lane * 16u;
        if (k0 < K) {
            const uint g = k0 >> 6u;
            const uint w_idx = k0 >> 4u;

            // Branch-free upfront issue of BOTH rows' base+delta+sb + X (4-stream DRAM MLP!)
            const uint2 b0 = wb_row0[w_idx];
            const uint2 d0 = wd_row0[w_idx];
            const uint2 b1 = wb_row1[w_idx];
            const uint2 d1 = wd_row1[w_idx];
            const uint sb0_u32 = sb_row0[g];
            const uint sb1_u32 = sb_row1[g];
            const device bfloat* xm = X + k0;
            const uint4 x_lo = *(const device uint4*)(xm);
            const uint4 x_hi = *(const device uint4*)(xm + 8u);

            const float2 sb0 = hm_unpack_sb_u32(sb0_u32);
            const HmA8Reg16 w0 = hm_affine8_prog_unpack_16_reg(b0, d0, sb0.x, sb0.y);
            a0 += hm_affine8_dot_bf16_16_reg(x_lo, x_hi, w0);

            if (row1_valid) {
                const float2 sb1 = hm_unpack_sb_u32(sb1_u32);
                const HmA8Reg16 w1 = hm_affine8_prog_unpack_16_reg(b1, d1, sb1.x, sb1.y);
                a1 += hm_affine8_dot_bf16_16_reg(x_lo, x_hi, w1);
            }
        }
    }

    const float s0 = simd_sum(a0);
    if (lane == 0u) hm_affine8_store_out(s0, 0u, row0, Y_bf16, Y_f32, a);
    if (row1_valid) {
        const float s1 = simd_sum(a1);
        if (lane == 0u) hm_affine8_store_out(s1, 0u, row1, Y_bf16, Y_f32, a);
    }
}

kernel void hm_affine8_prog_gemv_m4(
    const device bfloat* X [[buffer(0)]],
    const device uint2* W_base [[buffer(1)]],
    const device uint2* W_delta [[buffer(2)]],
    const device HmScaleBias* W_sb [[buffer(3)]],
    device bfloat* Y_bf16 [[buffer(4)]],
    device float* Y_f32 [[buffer(5)]],
    constant DenseArgs& a [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint row0 = tgid * 8u + sgid * 2u;
    if (row0 >= a.N || a.M == 0u) return;
    const uint row1 = row0 + 1u;
    const bool row1_valid = (row1 < a.N);

    const uint K = a.K;
    const uint n_grp = K >> 6u;
    const size_t stride_u2 = size_t(K >> 4u);
    const size_t stride_x = size_t(K);
    const device uint2* wb_row0 = W_base  + size_t(row0) * stride_u2;
    const device uint2* wd_row0 = W_delta + size_t(row0) * stride_u2;
    const device uint*  sb_row0 = (const device uint*)(W_sb + size_t(row0) * size_t(n_grp));
    const device uint2* wb_row1 = row1_valid ? (wb_row0 + stride_u2) : wb_row0;
    const device uint2* wd_row1 = row1_valid ? (wd_row0 + stride_u2) : wd_row0;
    const device uint*  sb_row1 = row1_valid ? (sb_row0 + size_t(n_grp)) : sb_row0;

    float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
    float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;

    for (uint kbase = 0u; kbase < K; kbase += 512u) {
        const uint k0 = kbase + lane * 16u;
        if (k0 < K) {
            const uint g = k0 >> 6u;
            const uint w_idx = k0 >> 4u;

            const uint2 b0 = wb_row0[w_idx];
            const uint2 d0 = wd_row0[w_idx];
            const uint2 b1 = wb_row1[w_idx];
            const uint2 d1 = wd_row1[w_idx];
            const uint sb0_u32 = sb_row0[g];
            const uint sb1_u32 = sb_row1[g];

            const device bfloat* x0p = X + k0;
            const uint4 x0_lo = *(const device uint4*)(x0p);
            const uint4 x0_hi = *(const device uint4*)(x0p + 8u);
            const uint4 x1_lo = (1u < a.M) ? *(const device uint4*)(x0p + stride_x) : uint4(0u);
            const uint4 x1_hi = (1u < a.M) ? *(const device uint4*)(x0p + stride_x + 8u) : uint4(0u);
            const uint4 x2_lo = (2u < a.M) ? *(const device uint4*)(x0p + stride_x * 2u) : uint4(0u);
            const uint4 x2_hi = (2u < a.M) ? *(const device uint4*)(x0p + stride_x * 2u + 8u) : uint4(0u);
            const uint4 x3_lo = (3u < a.M) ? *(const device uint4*)(x0p + stride_x * 3u) : uint4(0u);
            const uint4 x3_hi = (3u < a.M) ? *(const device uint4*)(x0p + stride_x * 3u + 8u) : uint4(0u);

            const float2 sb0 = hm_unpack_sb_u32(sb0_u32);
            const HmA8Reg16 w0 = hm_affine8_prog_unpack_16_reg(b0, d0, sb0.x, sb0.y);
            a00 += hm_affine8_dot_bf16_16_reg(x0_lo, x0_hi, w0);
            if (1u < a.M) a01 += hm_affine8_dot_bf16_16_reg(x1_lo, x1_hi, w0);
            if (2u < a.M) a02 += hm_affine8_dot_bf16_16_reg(x2_lo, x2_hi, w0);
            if (3u < a.M) a03 += hm_affine8_dot_bf16_16_reg(x3_lo, x3_hi, w0);

            if (row1_valid) {
                const float2 sb1 = hm_unpack_sb_u32(sb1_u32);
                const HmA8Reg16 w1 = hm_affine8_prog_unpack_16_reg(b1, d1, sb1.x, sb1.y);
                a10 += hm_affine8_dot_bf16_16_reg(x0_lo, x0_hi, w1);
                if (1u < a.M) a11 += hm_affine8_dot_bf16_16_reg(x1_lo, x1_hi, w1);
                if (2u < a.M) a12 += hm_affine8_dot_bf16_16_reg(x2_lo, x2_hi, w1);
                if (3u < a.M) a13 += hm_affine8_dot_bf16_16_reg(x3_lo, x3_hi, w1);
            }
        }
    }

    {
        const float s0 = simd_sum(a00);
        if (lane == 0u) hm_affine8_store_out(s0, 0u, row0, Y_bf16, Y_f32, a);
        if (row1_valid) {
            const float s1 = simd_sum(a10);
            if (lane == 0u) hm_affine8_store_out(s1, 0u, row1, Y_bf16, Y_f32, a);
        }
    }
    if (1u < a.M) {
        const float s0 = simd_sum(a01);
        if (lane == 0u) hm_affine8_store_out(s0, 1u, row0, Y_bf16, Y_f32, a);
        if (row1_valid) {
            const float s1 = simd_sum(a11);
            if (lane == 0u) hm_affine8_store_out(s1, 1u, row1, Y_bf16, Y_f32, a);
        }
    }
    if (2u < a.M) {
        const float s0 = simd_sum(a02);
        if (lane == 0u) hm_affine8_store_out(s0, 2u, row0, Y_bf16, Y_f32, a);
        if (row1_valid) {
            const float s1 = simd_sum(a12);
            if (lane == 0u) hm_affine8_store_out(s1, 2u, row1, Y_bf16, Y_f32, a);
        }
    }
    if (3u < a.M) {
        const float s0 = simd_sum(a03);
        if (lane == 0u) hm_affine8_store_out(s0, 3u, row0, Y_bf16, Y_f32, a);
        if (row1_valid) {
            const float s1 = simd_sum(a13);
            if (lane == 0u) hm_affine8_store_out(s1, 3u, row1, Y_bf16, Y_f32, a);
        }
    }
}

kernel void hm_affine8_prog_gemv_m8(
    const device bfloat* X [[buffer(0)]],
    const device uint2* W_base [[buffer(1)]],
    const device uint2* W_delta [[buffer(2)]],
    const device HmScaleBias* W_sb [[buffer(3)]],
    device bfloat* Y_bf16 [[buffer(4)]],
    device float* Y_f32 [[buffer(5)]],
    constant DenseArgs& a [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint row0 = tgid * 8u + sgid * 2u;
    if (row0 >= a.N || a.M == 0u) return;
    const uint row1 = row0 + 1u;
    const bool row1_valid = (row1 < a.N);

    const uint K = a.K;
    const uint n_grp = K >> 6u;
    const size_t stride_u2 = size_t(K >> 4u);
    const size_t stride_x = size_t(K);
    const device uint2* wb_row0 = W_base  + size_t(row0) * stride_u2;
    const device uint2* wd_row0 = W_delta + size_t(row0) * stride_u2;
    const device uint*  sb_row0 = (const device uint*)(W_sb + size_t(row0) * size_t(n_grp));
    const device uint2* wb_row1 = row1_valid ? (wb_row0 + stride_u2) : wb_row0;
    const device uint2* wd_row1 = row1_valid ? (wd_row0 + stride_u2) : wd_row0;
    const device uint*  sb_row1 = row1_valid ? (sb_row0 + size_t(n_grp)) : sb_row0;

    float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
    float a04 = 0.0f, a05 = 0.0f, a06 = 0.0f, a07 = 0.0f;
    float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;
    float a14 = 0.0f, a15 = 0.0f, a16 = 0.0f, a17 = 0.0f;

    for (uint kbase = 0u; kbase < K; kbase += 512u) {
        const uint k0 = kbase + lane * 16u;
        if (k0 < K) {
            const uint g = k0 >> 6u;
            const uint w_idx = k0 >> 4u;

            const uint2 b0 = wb_row0[w_idx];
            const uint2 d0 = wd_row0[w_idx];
            const uint2 b1 = wb_row1[w_idx];
            const uint2 d1 = wd_row1[w_idx];
            const uint sb0_u32 = sb_row0[g];
            const uint sb1_u32 = sb_row1[g];

            const device bfloat* xp = X + k0;
            const float2 sb0 = hm_unpack_sb_u32(sb0_u32);
            const HmA8Reg16 w0 = hm_affine8_prog_unpack_16_reg(b0, d0, sb0.x, sb0.y);
            a00 += hm_affine8_dot_bf16_16_reg(*(const device uint4*)(xp), *(const device uint4*)(xp + 8u), w0);
            if (1u < a.M) { const device bfloat* xm = xp + stride_x * 1u; a01 += hm_affine8_dot_bf16_16_reg(*(const device uint4*)(xm), *(const device uint4*)(xm + 8u), w0); }
            if (2u < a.M) { const device bfloat* xm = xp + stride_x * 2u; a02 += hm_affine8_dot_bf16_16_reg(*(const device uint4*)(xm), *(const device uint4*)(xm + 8u), w0); }
            if (3u < a.M) { const device bfloat* xm = xp + stride_x * 3u; a03 += hm_affine8_dot_bf16_16_reg(*(const device uint4*)(xm), *(const device uint4*)(xm + 8u), w0); }
            if (4u < a.M) { const device bfloat* xm = xp + stride_x * 4u; a04 += hm_affine8_dot_bf16_16_reg(*(const device uint4*)(xm), *(const device uint4*)(xm + 8u), w0); }
            if (5u < a.M) { const device bfloat* xm = xp + stride_x * 5u; a05 += hm_affine8_dot_bf16_16_reg(*(const device uint4*)(xm), *(const device uint4*)(xm + 8u), w0); }
            if (6u < a.M) { const device bfloat* xm = xp + stride_x * 6u; a06 += hm_affine8_dot_bf16_16_reg(*(const device uint4*)(xm), *(const device uint4*)(xm + 8u), w0); }
            if (7u < a.M) { const device bfloat* xm = xp + stride_x * 7u; a07 += hm_affine8_dot_bf16_16_reg(*(const device uint4*)(xm), *(const device uint4*)(xm + 8u), w0); }

            if (row1_valid) {
                const float2 sb1 = hm_unpack_sb_u32(sb1_u32);
                const HmA8Reg16 w1 = hm_affine8_prog_unpack_16_reg(b1, d1, sb1.x, sb1.y);
                a10 += hm_affine8_dot_bf16_16_reg(*(const device uint4*)(xp), *(const device uint4*)(xp + 8u), w1);
                if (1u < a.M) { const device bfloat* xm = xp + stride_x * 1u; a11 += hm_affine8_dot_bf16_16_reg(*(const device uint4*)(xm), *(const device uint4*)(xm + 8u), w1); }
                if (2u < a.M) { const device bfloat* xm = xp + stride_x * 2u; a12 += hm_affine8_dot_bf16_16_reg(*(const device uint4*)(xm), *(const device uint4*)(xm + 8u), w1); }
                if (3u < a.M) { const device bfloat* xm = xp + stride_x * 3u; a13 += hm_affine8_dot_bf16_16_reg(*(const device uint4*)(xm), *(const device uint4*)(xm + 8u), w1); }
                if (4u < a.M) { const device bfloat* xm = xp + stride_x * 4u; a14 += hm_affine8_dot_bf16_16_reg(*(const device uint4*)(xm), *(const device uint4*)(xm + 8u), w1); }
                if (5u < a.M) { const device bfloat* xm = xp + stride_x * 5u; a15 += hm_affine8_dot_bf16_16_reg(*(const device uint4*)(xm), *(const device uint4*)(xm + 8u), w1); }
                if (6u < a.M) { const device bfloat* xm = xp + stride_x * 6u; a16 += hm_affine8_dot_bf16_16_reg(*(const device uint4*)(xm), *(const device uint4*)(xm + 8u), w1); }
                if (7u < a.M) { const device bfloat* xm = xp + stride_x * 7u; a17 += hm_affine8_dot_bf16_16_reg(*(const device uint4*)(xm), *(const device uint4*)(xm + 8u), w1); }
            }
        }
    }

    #define HM_A8P_M8_STORE(M_IDX, A0, A1)                                                 \
        do {                                                                               \
            const float s0 = simd_sum((A0));                                               \
            if (lane == 0u) hm_affine8_store_out(s0, (M_IDX), row0, Y_bf16, Y_f32, a);     \
            if (row1_valid) {                                                              \
                const float s1 = simd_sum((A1));                                           \
                if (lane == 0u) hm_affine8_store_out(s1, (M_IDX), row1, Y_bf16, Y_f32, a); \
            }                                                                              \
        } while (0)
    HM_A8P_M8_STORE(0u, a00, a10);
    if (1u < a.M) HM_A8P_M8_STORE(1u, a01, a11);
    if (2u < a.M) HM_A8P_M8_STORE(2u, a02, a12);
    if (3u < a.M) HM_A8P_M8_STORE(3u, a03, a13);
    if (4u < a.M) HM_A8P_M8_STORE(4u, a04, a14);
    if (5u < a.M) HM_A8P_M8_STORE(5u, a05, a15);
    if (6u < a.M) HM_A8P_M8_STORE(6u, a06, a16);
    if (7u < a.M) HM_A8P_M8_STORE(7u, a07, a17);
    #undef HM_A8P_M8_STORE
}

// ----------------------------------------------------------------------------
// 6B. Full 8-bit Progressive BF16 x uint8 NAX (BM=16, BN=64, BK=64) for M = 9..31
//     Ping-pong double-buffered TG-SRAM: 9,344 B (9.125 KiB < 16 KiB -> max occupancy!)
//     Grid: ((N+63)/64, (M+15)/16, 1), TG: (128, 1, 1)
// ----------------------------------------------------------------------------
kernel void hm_affine8_prog_nax_bf16_m16(
    device bfloat* X [[buffer(0)]],
    const device uint4* W_base [[buffer(1)]],
    const device uint4* W_delta [[buffer(2)]],
    const device HmScaleBias* W_sb [[buffer(3)]],
    device bfloat* Y_bf16 [[buffer(4)]],
    device float* Y_f32 [[buffer(5)]],
    constant DenseArgs& a [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    constexpr int BM = 16;
    constexpr int BN = 64;
    constexpr int BK = 64;

    const int m0 = int(tgid.y) * BM;
    const int n0 = int(tgid.x) * BN;
    const int M = int(a.M), N = int(a.N), K = int(a.K);
    if (m0 >= M || n0 >= N) return;
    const int n_grp = K >> 6;

    // Ping-pong double buffers (9,344 B = 9.125 KiB < 16 KiB -> max occupancy, 16-byte aligned!)
    threadgroup uint4 B_smem_u4[2][(BN * BK) / 16]; // 2 x 4096 B = 8192 B
    threadgroup float sum_x[2][BM];                 // 2 x   64 B =  128 B
    threadgroup float2 sb_tile[2][BN];              // 2 x  512 B = 1024 B

    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA(X, dextents<int32_t, 2>(K, M));
    tensor<threadgroup uint8_t, dextents<int32_t, 2>, tensor_inline> tB0(
        (threadgroup uint8_t*)B_smem_u4[0], dextents<int32_t, 2>(BK, BN));
    tensor<threadgroup uint8_t, dextents<int32_t, 2>, tensor_inline> tB1(
        (threadgroup uint8_t*)B_smem_u4[1], dextents<int32_t, 2>(BK, BN));

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto sA0 = tA.slice(0, m0);
    auto acc = op.get_destination_cooperative_tensor<decltype(sA0), decltype(tB0), float>();
    auto tmp = op.get_destination_cooperative_tensor<decltype(sA0), decltype(tB0), float>();

    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    if (n_grp > 0) {
        const uint b_row = tid >> 1u;   // 0..63 (2 threads per B row)
        const uint b_half = tid & 1u;   // 0 or 1 (1 x uint4 base + 1 x uint4 delta -> 32 uint8 weights)
        const int b_n = n0 + int(b_row);
        const bool b_valid = (b_n < N);
        const size_t stride_u4 = size_t(K >> 5); // 2 x uint4 per 64-weight group
        const device uint4* wb_base4 = b_valid ? (W_base  + size_t(b_n) * stride_u4 + b_half) : W_base;
        const device uint4* wd_base4 = b_valid ? (W_delta + size_t(b_n) * stride_u4 + b_half) : W_delta;

        const bool is_sx = (tid < uint(BM));
        const int sx_m = m0 + int(tid);
        const bool sx_valid = is_sx && (sx_m < M);

        const bool is_sb = (tid >= 64u && tid < 128u);
        const uint sb_ln = tid - 64u;
        const int sb_n = n0 + int(sb_ln);
        const bool sb_valid = is_sb && (sb_n < N);
        const size_t sb_row_base = sb_valid ? (size_t(sb_n) * size_t(n_grp)) : 0u;

        // Prologue: load group 0 into ping-pong buffer 0
        {
            threadgroup uint4* b_dst4 = B_smem_u4[0] + b_row * 4u + b_half * 2u;
            if (b_valid) {
                hm_prog8_store_32_u8(wb_base4[0], wd_base4[0], b_dst4, 0u);
            } else {
                b_dst4[0] = uint4(0u);
                b_dst4[1] = uint4(0u);
            }
            if (is_sx) {
                float sx = 0.0f;
                if (sx_valid) {
                    const device uint4* x4 = (const device uint4*)(X + size_t(sx_m) * size_t(K));
                    #pragma unroll
                    for (int v = 0; v < 8; ++v) {
                        const uint4 u = x4[v];
                        const bfloat2 b0 = as_type<bfloat2>(u.x), b1 = as_type<bfloat2>(u.y);
                        const bfloat2 b2 = as_type<bfloat2>(u.z), b3 = as_type<bfloat2>(u.w);
                        sx += (float(b0.x) + float(b0.y)) + (float(b1.x) + float(b1.y)) +
                              (float(b2.x) + float(b2.y)) + (float(b3.x) + float(b3.y));
                    }
                }
                sum_x[0][tid] = sx;
            }
            if (is_sb) {
                sb_tile[0][sb_ln] = sb_valid ? hm_unpack_sb(W_sb[sb_row_base]) : float2(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int g = 0; g < n_grp; ++g) {
            const int cur = g & 1;
            const int nxt = (g + 1) & 1;
            const int k0 = g * BK;
            const bool has_next = (g + 1 < n_grp);

            auto sA = tA.slice(k0, m0);
            if (cur == 0) {
                op.run(sA, tB0, tmp);
            } else {
                op.run(sA, tB1, tmp);
            }

            // Prefetch group g + 1 before FP32 epilogue to overlap load latency with FMA
            uint4 b4_nxt = uint4(0u), d4_nxt = uint4(0u);
            float sx_nxt = 0.0f;
            HmScaleBias sb_raw_nxt = HmScaleBias{ushort(0), ushort(0)};
            if (has_next) {
                const size_t g_nxt = size_t(g + 1);
                if (b_valid) {
                    b4_nxt = wb_base4[g_nxt * 2u];
                    d4_nxt = wd_base4[g_nxt * 2u];
                }
                if (sx_valid) {
                    const device uint4* x4 = (const device uint4*)(X + size_t(sx_m) * size_t(K) + g_nxt * size_t(BK));
                    #pragma unroll
                    for (int v = 0; v < 8; ++v) {
                        const uint4 u = x4[v];
                        const bfloat2 b0 = as_type<bfloat2>(u.x), b1 = as_type<bfloat2>(u.y);
                        const bfloat2 b2 = as_type<bfloat2>(u.z), b3 = as_type<bfloat2>(u.w);
                        sx_nxt += (float(b0.x) + float(b0.y)) + (float(b1.x) + float(b1.y)) +
                                  (float(b2.x) + float(b2.y)) + (float(b3.x) + float(b3.y));
                    }
                }
                if (sb_valid) {
                    sb_raw_nxt = W_sb[sb_row_base + g_nxt];
                }
            }

            #pragma unroll
            for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
                if (acc.is_valid_element(i)) {
                    auto idx = acc.get_multidimensional_index(i);
                    const float2 sb = sb_tile[cur][uint(idx[0])];
                    const float sx = sum_x[cur][uint(idx[1])];
                    acc[i] += fma(tmp[i], sb.x, sx * sb.y);
                }
            }

            if (has_next) {
                threadgroup uint4* b_dst4 = B_smem_u4[nxt] + b_row * 4u + b_half * 2u;
                if (b_valid) {
                    hm_prog8_store_32_u8(b4_nxt, d4_nxt, b_dst4, 0u);
                } else {
                    b_dst4[0] = uint4(0u);
                    b_dst4[1] = uint4(0u);
                }
                if (is_sx) {
                    sum_x[nxt][tid] = sx_nxt;
                }
                if (is_sb) {
                    sb_tile[nxt][sb_ln] = sb_valid ? hm_unpack_sb(sb_raw_nxt) : float2(0.0f);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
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

// ----------------------------------------------------------------------------
// 6C. Full 8-bit Progressive Double-Buffered INT8 NAX (BM=64, BN=64, BK=64) for M >= 32
//     Ping-pong double-buffered TG-SRAM: 10,240 B (10.0 KiB <= 16 KiB -> max occupancy!)
//     Grid: ((N+63)/64, (M+63)/64, 1), TG: (128, 1, 1)
// ----------------------------------------------------------------------------
kernel void hm_affine8_prog_nax_i8_m64(
    device int8_t* X_i8 [[buffer(0)]],
    const device float* S_a_buf [[buffer(1)]],
    const device float* Sum_a_buf [[buffer(2)]],
    const device uint4* W_base [[buffer(3)]],
    const device uint4* W_delta [[buffer(4)]],
    const device HmScaleBias* W_sb [[buffer(5)]],
    device bfloat* Y_bf16 [[buffer(6)]],
    device float* Y_f32 [[buffer(7)]],
    constant DenseArgs& a [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 64;

    const int m0 = int(tgid.y) * BM;
    const int n0 = int(tgid.x) * BN;
    const int M = int(a.M), N = int(a.N), K = int(a.K);
    if (m0 >= M || n0 >= N) return;
    const int n_grp = K >> 6;

    // Ping-pong double buffers (10,240 B = 10.0 KiB < 16 KiB -> max occupancy, 16-byte aligned!)
    threadgroup uint4 B_smem_u4[2][(BN * BK) / 16]; // 2 x 4096 B = 8192 B
    threadgroup float s_a[2][BM];                   // 2 x  256 B =  512 B
    threadgroup float sum_a[2][BM];                 // 2 x  256 B =  512 B
    threadgroup float2 sb_w[2][BN];                 // 2 x  512 B = 1024 B (.x = scale, .y = 128*scale + bias)

    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA(X_i8, dextents<int32_t, 2>(K, M));
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tB0(
        (threadgroup int8_t*)B_smem_u4[0], dextents<int32_t, 2>(BK, BN));
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tB1(
        (threadgroup int8_t*)B_smem_u4[1], dextents<int32_t, 2>(BK, BN));

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto sA0 = tA.slice(0, m0);
    auto dot_i32 = op.get_destination_cooperative_tensor<decltype(sA0), decltype(tB0), int32_t>();
    float acc_f32[64];
    #pragma unroll
    for (uint16_t i = 0; i < dot_i32.get_capacity(); ++i) acc_f32[i] = 0.0f;

    if (n_grp > 0) {
        const uint b_row = tid >> 1u;   // 0..63 (2 threads per B row)
        const uint b_half = tid & 1u;   // 0 or 1
        const int b_n = n0 + int(b_row);
        const bool b_valid = (b_n < N);
        const size_t stride_u4 = size_t(K >> 5); // 2 x uint4 per 64-weight group
        const device uint4* wb_base4 = b_valid ? (W_base  + size_t(b_n) * stride_u4 + b_half) : W_base;
        const device uint4* wd_base4 = b_valid ? (W_delta + size_t(b_n) * stride_u4 + b_half) : W_delta;

        const bool is_a_meta = (tid < 64u);
        const uint meta_idx = is_a_meta ? tid : (tid - 64u);
        const bool a_valid = is_a_meta && (m0 + int(meta_idx) < M);
        const bool w_meta_valid = (!is_a_meta) && (n0 + int(meta_idx) < N);
        const size_t a_grp_base = a_valid ? (size_t(m0 + int(meta_idx)) * size_t(n_grp)) : 0u;
        const size_t w_grp_base = w_meta_valid ? (size_t(n0 + int(meta_idx)) * size_t(n_grp)) : 0u;

        // Prologue: load group 0 into ping-pong buffer 0
        {
            threadgroup uint4* b_dst4 = B_smem_u4[0] + b_row * 4u + b_half * 2u;
            if (b_valid) {
                hm_prog8_store_32_u8(wb_base4[0], wd_base4[0], b_dst4, 0x80808080u);
            } else {
                b_dst4[0] = uint4(0u);
                b_dst4[1] = uint4(0u);
            }
            if (is_a_meta) {
                if (a_valid) {
                    s_a[0][meta_idx] = S_a_buf[a_grp_base];
                    sum_a[0][meta_idx] = Sum_a_buf[a_grp_base];
                } else {
                    s_a[0][meta_idx] = 0.0f;
                    sum_a[0][meta_idx] = 0.0f;
                }
            } else {
                if (w_meta_valid) {
                    const float2 sb = hm_unpack_sb(W_sb[w_grp_base]);
                    sb_w[0][meta_idx] = float2(sb.x, fma(128.0f, sb.x, sb.y));
                } else {
                    sb_w[0][meta_idx] = float2(0.0f);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int g = 0; g < n_grp; ++g) {
            const int cur = g & 1;
            const int nxt = (g + 1) & 1;
            const int k0 = g * BK;
            const bool has_next = (g + 1 < n_grp);

            auto sA = tA.slice(k0, m0);
            if (cur == 0) {
                op.run(sA, tB0, dot_i32);
            } else {
                op.run(sA, tB1, dot_i32);
            }

            // Prefetch group g + 1 from device memory before FP32 epilogue
            uint4 b4_nxt = uint4(0u), d4_nxt = uint4(0u);
            float sa_nxt = 0.0f, suma_nxt = 0.0f;
            HmScaleBias sb_raw_nxt = HmScaleBias{ushort(0), ushort(0)};
            if (has_next) {
                const size_t g_nxt = size_t(g + 1);
                if (b_valid) {
                    b4_nxt = wb_base4[g_nxt * 2u];
                    d4_nxt = wd_base4[g_nxt * 2u];
                }
                if (is_a_meta) {
                    if (a_valid) {
                        sa_nxt = S_a_buf[a_grp_base + g_nxt];
                        suma_nxt = Sum_a_buf[a_grp_base + g_nxt];
                    }
                } else {
                    if (w_meta_valid) {
                        sb_raw_nxt = W_sb[w_grp_base + g_nxt];
                    }
                }
            }

            // Per-group-64 exact FP32 dequant + accumulate from buffer `cur`
            #pragma unroll
            for (uint16_t i = 0; i < dot_i32.get_capacity(); ++i) {
                if (dot_i32.is_valid_element(i)) {
                    auto idx = dot_i32.get_multidimensional_index(i);
                    const float2 sb = sb_w[cur][uint(idx[0])];
                    const float sa = s_a[cur][uint(idx[1])];
                    const float corr = sb.y * sum_a[cur][uint(idx[1])];
                    acc_f32[i] = fma(sa, fma(float(dot_i32[i]), sb.x, corr), acc_f32[i]);
                }
            }

            // Commit prefetched group g + 1 into buffer `nxt`, then ONE barrier per K-group!
            if (has_next) {
                threadgroup uint4* b_dst4 = B_smem_u4[nxt] + b_row * 4u + b_half * 2u;
                if (b_valid) {
                    hm_prog8_store_32_u8(b4_nxt, d4_nxt, b_dst4, 0x80808080u);
                } else {
                    b_dst4[0] = uint4(0u);
                    b_dst4[1] = uint4(0u);
                }
                if (is_a_meta) {
                    s_a[nxt][meta_idx] = sa_nxt;
                    sum_a[nxt][meta_idx] = suma_nxt;
                } else {
                    if (w_meta_valid) {
                        const float2 sb = hm_unpack_sb(sb_raw_nxt);
                        sb_w[nxt][meta_idx] = float2(sb.x, fma(128.0f, sb.x, sb.y));
                    } else {
                        sb_w[nxt][meta_idx] = float2(0.0f);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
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
// 6D. Full 8-bit Progressive Indexed Extra Vocab GEMV M=1..8 -> FP32
//     0-ULP bit-exact with hm_affine8_indexed_gemv_f32.
//     Grid: ((N+3)/4, 1, 1), TG: (128, 1, 1) (4 simdgroups, 1 row/SG)
// ----------------------------------------------------------------------------
kernel void hm_affine8_prog_indexed_gemv_f32(
    const device bfloat* X [[buffer(0)]],
    const device uint2* W_base [[buffer(1)]],
    const device uint2* W_delta [[buffer(2)]],
    const device HmScaleBias* W_sb [[buffer(3)]],
    const device int* row_ids [[buffer(4)]],
    device float* Y_f32 [[buffer(5)]],
    constant DenseStridedArgs& a [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint u = tgid * 4u + sgid;
    if (u >= a.N || a.M == 0u) return;

    const int raw_id = row_ids[u];
    const uint src_row = (raw_id >= 0 && uint(raw_id) < a.max_src_rows) ? uint(raw_id) : 0u;

    const uint K = a.K;
    const uint n_grp = K >> 6u;
    const size_t stride_u2 = size_t(K >> 4u);
    const size_t stride_x = size_t(K);
    const device uint2* wb_row = W_base  + size_t(src_row) * stride_u2;
    const device uint2* wd_row = W_delta + size_t(src_row) * stride_u2;
    const device uint*  sb_row = (const device uint*)(W_sb + size_t(src_row) * size_t(n_grp));

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    for (uint kbase = 0u; kbase < K; kbase += 512u) {
        const uint k0 = kbase + lane * 16u;
        if (k0 < K) {
            const uint w_idx = k0 >> 4u;
            const uint2 b2 = wb_row[w_idx];
            const uint2 d2 = wd_row[w_idx];
            const float2 sb = hm_unpack_sb_u32(sb_row[k0 >> 6u]);
            const HmA8Reg16 w = hm_affine8_prog_unpack_16_reg(b2, d2, sb.x, sb.y);
            const device bfloat* xp = X + k0;
            a0 += hm_affine8_dot_bf16_16_reg(*(const device uint4*)(xp), *(const device uint4*)(xp + 8u), w);
            if (1u < a.M) { const device bfloat* xm = xp + stride_x * 1u; a1 += hm_affine8_dot_bf16_16_reg(*(const device uint4*)(xm), *(const device uint4*)(xm + 8u), w); }
            if (2u < a.M) { const device bfloat* xm = xp + stride_x * 2u; a2 += hm_affine8_dot_bf16_16_reg(*(const device uint4*)(xm), *(const device uint4*)(xm + 8u), w); }
            if (3u < a.M) { const device bfloat* xm = xp + stride_x * 3u; a3 += hm_affine8_dot_bf16_16_reg(*(const device uint4*)(xm), *(const device uint4*)(xm + 8u), w); }
            if (4u < a.M) { const device bfloat* xm = xp + stride_x * 4u; a4 += hm_affine8_dot_bf16_16_reg(*(const device uint4*)(xm), *(const device uint4*)(xm + 8u), w); }
            if (5u < a.M) { const device bfloat* xm = xp + stride_x * 5u; a5 += hm_affine8_dot_bf16_16_reg(*(const device uint4*)(xm), *(const device uint4*)(xm + 8u), w); }
            if (6u < a.M) { const device bfloat* xm = xp + stride_x * 6u; a6 += hm_affine8_dot_bf16_16_reg(*(const device uint4*)(xm), *(const device uint4*)(xm + 8u), w); }
            if (7u < a.M) { const device bfloat* xm = xp + stride_x * 7u; a7 += hm_affine8_dot_bf16_16_reg(*(const device uint4*)(xm), *(const device uint4*)(xm + 8u), w); }
        }
    }

    const uint out_stride = (a.out_stride != 0u) ? a.out_stride : (a.col_offset + a.N);
    const size_t col = size_t(a.col_offset) + size_t(u);
    { const float s = simd_sum(a0); if (lane == 0u) Y_f32[col] = s; }
    if (1u < a.M) { const float s = simd_sum(a1); if (lane == 0u) Y_f32[size_t(1u) * size_t(out_stride) + col] = s; }
    if (2u < a.M) { const float s = simd_sum(a2); if (lane == 0u) Y_f32[size_t(2u) * size_t(out_stride) + col] = s; }
    if (3u < a.M) { const float s = simd_sum(a3); if (lane == 0u) Y_f32[size_t(3u) * size_t(out_stride) + col] = s; }
    if (4u < a.M) { const float s = simd_sum(a4); if (lane == 0u) Y_f32[size_t(4u) * size_t(out_stride) + col] = s; }
    if (5u < a.M) { const float s = simd_sum(a5); if (lane == 0u) Y_f32[size_t(5u) * size_t(out_stride) + col] = s; }
    if (6u < a.M) { const float s = simd_sum(a6); if (lane == 0u) Y_f32[size_t(6u) * size_t(out_stride) + col] = s; }
    if (7u < a.M) { const float s = simd_sum(a7); if (lane == 0u) Y_f32[size_t(7u) * size_t(out_stride) + col] = s; }
}

// ----------------------------------------------------------------------------
// 6E. Full 8-bit Progressive -> Standalone 4-bit Indexed Requantizer
//     Builds MTP3 Core 48K/96K draft lm_head directly from HMQ v2 AFFINE8_PROG_G64.
//     0-ULP bit-exact with hm_requant_affine8_to_affine4_g64_indexed!
//     Grid: ((N * (K/64) + 31) / 32, 1, 1), TG: (128, 1, 1)
// ----------------------------------------------------------------------------
kernel void hm_requant_affine8_prog_to_affine4_g64_indexed(
    const device uint2* src_base [[buffer(0)]],
    const device uint2* src_delta [[buffer(1)]],
    const device HmScaleBias* src_sb [[buffer(2)]],
    const device int* row_ids [[buffer(3)]],
    device uint2* dst_q4 [[buffer(4)]],
    device HmScaleBias* dst_sb [[buffer(5)]],
    constant DenseStridedArgs& a [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint n_grp_row = a.K >> 6u;
    const size_t n_grp_total = size_t(a.N) * size_t(n_grp_row);
    const size_t g_out = size_t(tgid) * 32u + size_t(tid >> 2u);
    if (g_out >= n_grp_total) return;

    const uint out_row = uint(g_out / size_t(n_grp_row));
    const uint grp_in_row = uint(g_out - size_t(out_row) * size_t(n_grp_row));
    uint src_row = out_row;
    if (a.out_is_f32 == 0u) {
        const int raw_id = row_ids[out_row];
        src_row = (raw_id >= 0 && uint(raw_id) < a.max_src_rows) ? uint(raw_id) : 0u;
    }
    const size_t g_src = size_t(src_row) * size_t(n_grp_row) + size_t(grp_in_row);

    const uint sub = tid & 3u;
    const uint2 b2 = src_base[g_src * 4u + size_t(sub)];
    const uint2 d2 = src_delta[g_src * 4u + size_t(sub)];
    const float2 sb8 = hm_unpack_sb(src_sb[g_src]);

    const uint2 r0 = hm_prog8_reconstruct_8_u8(b2.x, d2.x);
    const uint2 r1 = hm_prog8_reconstruct_8_u8(b2.y, d2.y);
    const uchar4 u0 = as_type<uchar4>(r0.x);
    const uchar4 u1 = as_type<uchar4>(r0.y);
    const uchar4 u2 = as_type<uchar4>(r1.x);
    const uchar4 u3 = as_type<uchar4>(r1.y);

    const uchar4 mn4 = min(min(u0, u1), min(u2, u3));
    const uchar4 mx4 = max(max(u0, u1), max(u2, u3));
    uint q_min = uint(min(min(mn4.x, mn4.y), min(mn4.z, mn4.w)));
    uint q_max = uint(max(max(mx4.x, mx4.y), max(mx4.z, mx4.w)));

    q_min = min(q_min, simd_shuffle_xor(q_min, ushort(1u)));
    q_min = min(q_min, simd_shuffle_xor(q_min, ushort(2u)));
    q_max = max(q_max, simd_shuffle_xor(q_max, ushort(1u)));
    q_max = max(q_max, simd_shuffle_xor(q_max, ushort(2u)));

    const float w_a = fma(float(q_min), sb8.x, sb8.y);
    const float w_b = fma(float(q_max), sb8.x, sb8.y);
    const float w_min = fmin(w_a, w_b);
    const float w_max = fmax(w_a, w_b);

    const float sc4 = (w_max > w_min) ? ((w_max - w_min) / 15.0f) : 0.0f;
    const float bi4 = w_min;
    const HmScaleBias hsb4 = HmScaleBias{hm_f32_to_bf16_rne(sc4), hm_f32_to_bf16_rne(bi4)};
    if (sub == 0u) {
        dst_sb[g_out] = hsb4;
    }

    const float2 sb4_rt = hm_unpack_sb(hsb4);
    const float inv_sc4_rt = (sb4_rt.x > 0.0f) ? (1.0f / sb4_rt.x) : 0.0f;

    const uint p0 =
        (hm_quant4_nibble(u0.x, sb8.x, sb8.y, sb4_rt.y, inv_sc4_rt) <<  0u) |
        (hm_quant4_nibble(u0.y, sb8.x, sb8.y, sb4_rt.y, inv_sc4_rt) <<  4u) |
        (hm_quant4_nibble(u0.z, sb8.x, sb8.y, sb4_rt.y, inv_sc4_rt) <<  8u) |
        (hm_quant4_nibble(u0.w, sb8.x, sb8.y, sb4_rt.y, inv_sc4_rt) << 12u) |
        (hm_quant4_nibble(u1.x, sb8.x, sb8.y, sb4_rt.y, inv_sc4_rt) << 16u) |
        (hm_quant4_nibble(u1.y, sb8.x, sb8.y, sb4_rt.y, inv_sc4_rt) << 20u) |
        (hm_quant4_nibble(u1.z, sb8.x, sb8.y, sb4_rt.y, inv_sc4_rt) << 24u) |
        (hm_quant4_nibble(u1.w, sb8.x, sb8.y, sb4_rt.y, inv_sc4_rt) << 28u);
    const uint p1 =
        (hm_quant4_nibble(u2.x, sb8.x, sb8.y, sb4_rt.y, inv_sc4_rt) <<  0u) |
        (hm_quant4_nibble(u2.y, sb8.x, sb8.y, sb4_rt.y, inv_sc4_rt) <<  4u) |
        (hm_quant4_nibble(u2.z, sb8.x, sb8.y, sb4_rt.y, inv_sc4_rt) <<  8u) |
        (hm_quant4_nibble(u2.w, sb8.x, sb8.y, sb4_rt.y, inv_sc4_rt) << 12u) |
        (hm_quant4_nibble(u3.x, sb8.x, sb8.y, sb4_rt.y, inv_sc4_rt) << 16u) |
        (hm_quant4_nibble(u3.y, sb8.x, sb8.y, sb4_rt.y, inv_sc4_rt) << 20u) |
        (hm_quant4_nibble(u3.z, sb8.x, sb8.y, sb4_rt.y, inv_sc4_rt) << 24u) |
        (hm_quant4_nibble(u3.w, sb8.x, sb8.y, sb4_rt.y, inv_sc4_rt) << 28u);
    dst_q4[g_out * 4u + size_t(sub)] = uint2(p0, p1);
}

// ----------------------------------------------------------------------------
// 6F. Lite 4-bit Base-Only Progressive GEMV (W_base-only, ZERO W_delta reads!)
//     Centered scaling: s_eff = sb.x * a.s_mult, b_eff = fma(a.b_shift, sb.x, sb.y)
//       - 8b->4b (AFFINE8_PROG_G64): s_mult = 16.0f, b_shift = 7.5f
//       - 6b->4b (AFFINE6_PROG_G64): s_mult =  4.0f, b_shift = 1.5f
//       - standalone 4b:             s_mult =  1.0f, b_shift = 0.0f
//     m1/m4/m8: NR=2 rows/SG, 8 rows/TG -> Grid ((N+7)/8, 1, 1), TG (128, 1, 1)
//     indexed_f32: NR=1 row/SG, 4 rows/TG -> Grid ((N+3)/4, 1, 1), TG (128, 1, 1)
// ----------------------------------------------------------------------------
struct DenseProgLiteArgs {
    uint M;
    uint N;
    uint K;
    uint out_is_f32;
    uint y_stride;   // 0 -> col_offset + N (equals N when col_offset == 0)
    float s_mult;
    float b_shift;
    uint col_offset; // column offset into Y (0 when unused; 32-byte struct)
};

static inline __attribute__((always_inline)) void hm_affine4_prog_store_out(
    float sum,
    uint m,
    uint row,
    device bfloat* Y_bf16,
    device float* Y_f32,
    constant DenseProgLiteArgs& a
) {
    const uint stride = (a.y_stride != 0u) ? a.y_stride : (a.col_offset + a.N);
    const size_t out_idx = size_t(m) * size_t(stride) + size_t(a.col_offset) + size_t(row);
    if (a.out_is_f32 != 0u) Y_f32[out_idx] = sum;
    else Y_bf16[out_idx] = bfloat(sum);
}

kernel void hm_affine4_prog_gemv_m1(
    const device bfloat* X [[buffer(0)]],
    const device uint2* W_base [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    device bfloat* Y_bf16 [[buffer(3)]],
    device float* Y_f32 [[buffer(4)]],
    constant DenseProgLiteArgs& a [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint row0 = tgid * 8u + sgid * 2u;
    if (row0 >= a.N || a.M == 0u) return;
    const uint row1 = row0 + 1u;
    const bool row1_valid = (row1 < a.N);

    const uint K = a.K;
    const uint n_grp = K >> 6u;
    const size_t stride_u2 = size_t(K >> 4u);
    const device uint2* w_row0 = W_base + size_t(row0) * stride_u2;
    const device uint*  sb_row0 = (const device uint*)(W_sb + size_t(row0) * size_t(n_grp));
    const device uint2* w_row1 = row1_valid ? (w_row0 + stride_u2) : w_row0;
    const device uint*  sb_row1 = row1_valid ? (sb_row0 + size_t(n_grp)) : sb_row0;

    float a0 = 0.0f, a1 = 0.0f;
    for (uint kbase = 0u; kbase < K; kbase += 512u) {
        const uint k0 = kbase + lane * 16u;
        if (k0 < K) {
            const uint g = k0 >> 6u;
            const uint w_idx = k0 >> 4u;

            const uint2 raw0 = w_row0[w_idx];
            const uint2 raw1 = w_row1[w_idx];
            const uint sb0_u32 = sb_row0[g];
            const uint sb1_u32 = sb_row1[g];
            const device bfloat* xm = X + k0;
            const uint4 x_lo = *(const device uint4*)(xm);
            const uint4 x_hi = *(const device uint4*)(xm + 8u);

            const float2 sb0 = hm_unpack_sb_u32(sb0_u32);
            const HmA4Reg16 w0 = hm_affine4_unpack_16(raw0, sb0.x * a.s_mult, fma(a.b_shift, sb0.x, sb0.y));
            a0 += hm_affine4_dot_bf16_16(x_lo, x_hi, w0);

            if (row1_valid) {
                const float2 sb1 = hm_unpack_sb_u32(sb1_u32);
                const HmA4Reg16 w1 = hm_affine4_unpack_16(raw1, sb1.x * a.s_mult, fma(a.b_shift, sb1.x, sb1.y));
                a1 += hm_affine4_dot_bf16_16(x_lo, x_hi, w1);
            }
        }
    }

    const float s0 = simd_sum(a0);
    if (lane == 0u) hm_affine4_prog_store_out(s0, 0u, row0, Y_bf16, Y_f32, a);
    if (row1_valid) {
        const float s1 = simd_sum(a1);
        if (lane == 0u) hm_affine4_prog_store_out(s1, 0u, row1, Y_bf16, Y_f32, a);
    }
}

kernel void hm_affine4_prog_gemv_m4(
    const device bfloat* X [[buffer(0)]],
    const device uint2* W_base [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    device bfloat* Y_bf16 [[buffer(3)]],
    device float* Y_f32 [[buffer(4)]],
    constant DenseProgLiteArgs& a [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint row0 = tgid * 8u + sgid * 2u;
    if (row0 >= a.N || a.M == 0u) return;
    const uint row1 = row0 + 1u;
    const bool row1_valid = (row1 < a.N);

    const uint K = a.K;
    const uint n_grp = K >> 6u;
    const size_t stride_u2 = size_t(K >> 4u);
    const size_t stride_x = size_t(K);
    const device uint2* w_row0 = W_base + size_t(row0) * stride_u2;
    const device uint*  sb_row0 = (const device uint*)(W_sb + size_t(row0) * size_t(n_grp));
    const device uint2* w_row1 = row1_valid ? (w_row0 + stride_u2) : w_row0;
    const device uint*  sb_row1 = row1_valid ? (sb_row0 + size_t(n_grp)) : sb_row0;

    float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
    float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;

    for (uint kbase = 0u; kbase < K; kbase += 512u) {
        const uint k0 = kbase + lane * 16u;
        if (k0 < K) {
            const uint g = k0 >> 6u;
            const uint w_idx = k0 >> 4u;

            const uint2 raw0 = w_row0[w_idx];
            const uint2 raw1 = w_row1[w_idx];
            const uint sb0_u32 = sb_row0[g];
            const uint sb1_u32 = sb_row1[g];

            const device bfloat* x0p = X + k0;
            const uint4 x0_lo = *(const device uint4*)(x0p);
            const uint4 x0_hi = *(const device uint4*)(x0p + 8u);
            const uint4 x1_lo = (1u < a.M) ? *(const device uint4*)(x0p + stride_x) : uint4(0u);
            const uint4 x1_hi = (1u < a.M) ? *(const device uint4*)(x0p + stride_x + 8u) : uint4(0u);
            const uint4 x2_lo = (2u < a.M) ? *(const device uint4*)(x0p + stride_x * 2u) : uint4(0u);
            const uint4 x2_hi = (2u < a.M) ? *(const device uint4*)(x0p + stride_x * 2u + 8u) : uint4(0u);
            const uint4 x3_lo = (3u < a.M) ? *(const device uint4*)(x0p + stride_x * 3u) : uint4(0u);
            const uint4 x3_hi = (3u < a.M) ? *(const device uint4*)(x0p + stride_x * 3u + 8u) : uint4(0u);

            const float2 sb0 = hm_unpack_sb_u32(sb0_u32);
            const HmA4Reg16 w0 = hm_affine4_unpack_16(raw0, sb0.x * a.s_mult, fma(a.b_shift, sb0.x, sb0.y));
            a00 += hm_affine4_dot_bf16_16(x0_lo, x0_hi, w0);
            if (1u < a.M) a01 += hm_affine4_dot_bf16_16(x1_lo, x1_hi, w0);
            if (2u < a.M) a02 += hm_affine4_dot_bf16_16(x2_lo, x2_hi, w0);
            if (3u < a.M) a03 += hm_affine4_dot_bf16_16(x3_lo, x3_hi, w0);

            if (row1_valid) {
                const float2 sb1 = hm_unpack_sb_u32(sb1_u32);
                const HmA4Reg16 w1 = hm_affine4_unpack_16(raw1, sb1.x * a.s_mult, fma(a.b_shift, sb1.x, sb1.y));
                a10 += hm_affine4_dot_bf16_16(x0_lo, x0_hi, w1);
                if (1u < a.M) a11 += hm_affine4_dot_bf16_16(x1_lo, x1_hi, w1);
                if (2u < a.M) a12 += hm_affine4_dot_bf16_16(x2_lo, x2_hi, w1);
                if (3u < a.M) a13 += hm_affine4_dot_bf16_16(x3_lo, x3_hi, w1);
            }
        }
    }

    {
        const float s0 = simd_sum(a00);
        if (lane == 0u) hm_affine4_prog_store_out(s0, 0u, row0, Y_bf16, Y_f32, a);
        if (row1_valid) {
            const float s1 = simd_sum(a10);
            if (lane == 0u) hm_affine4_prog_store_out(s1, 0u, row1, Y_bf16, Y_f32, a);
        }
    }
    if (1u < a.M) {
        const float s0 = simd_sum(a01);
        if (lane == 0u) hm_affine4_prog_store_out(s0, 1u, row0, Y_bf16, Y_f32, a);
        if (row1_valid) {
            const float s1 = simd_sum(a11);
            if (lane == 0u) hm_affine4_prog_store_out(s1, 1u, row1, Y_bf16, Y_f32, a);
        }
    }
    if (2u < a.M) {
        const float s0 = simd_sum(a02);
        if (lane == 0u) hm_affine4_prog_store_out(s0, 2u, row0, Y_bf16, Y_f32, a);
        if (row1_valid) {
            const float s1 = simd_sum(a12);
            if (lane == 0u) hm_affine4_prog_store_out(s1, 2u, row1, Y_bf16, Y_f32, a);
        }
    }
    if (3u < a.M) {
        const float s0 = simd_sum(a03);
        if (lane == 0u) hm_affine4_prog_store_out(s0, 3u, row0, Y_bf16, Y_f32, a);
        if (row1_valid) {
            const float s1 = simd_sum(a13);
            if (lane == 0u) hm_affine4_prog_store_out(s1, 3u, row1, Y_bf16, Y_f32, a);
        }
    }
}

kernel void hm_affine4_prog_gemv_m8(
    const device bfloat* X [[buffer(0)]],
    const device uint2* W_base [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    device bfloat* Y_bf16 [[buffer(3)]],
    device float* Y_f32 [[buffer(4)]],
    constant DenseProgLiteArgs& a [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint row0 = tgid * 8u + sgid * 2u;
    if (row0 >= a.N || a.M == 0u) return;
    const uint row1 = row0 + 1u;
    const bool row1_valid = (row1 < a.N);

    const uint K = a.K;
    const uint n_grp = K >> 6u;
    const size_t stride_u2 = size_t(K >> 4u);
    const size_t stride_x = size_t(K);
    const device uint2* w_row0 = W_base + size_t(row0) * stride_u2;
    const device uint*  sb_row0 = (const device uint*)(W_sb + size_t(row0) * size_t(n_grp));
    const device uint2* w_row1 = row1_valid ? (w_row0 + stride_u2) : w_row0;
    const device uint*  sb_row1 = row1_valid ? (sb_row0 + size_t(n_grp)) : sb_row0;

    float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
    float a04 = 0.0f, a05 = 0.0f, a06 = 0.0f, a07 = 0.0f;
    float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;
    float a14 = 0.0f, a15 = 0.0f, a16 = 0.0f, a17 = 0.0f;

    for (uint kbase = 0u; kbase < K; kbase += 512u) {
        const uint k0 = kbase + lane * 16u;
        if (k0 < K) {
            const uint g = k0 >> 6u;
            const uint w_idx = k0 >> 4u;

            const uint2 raw0 = w_row0[w_idx];
            const uint2 raw1 = w_row1[w_idx];
            const uint sb0_u32 = sb_row0[g];
            const uint sb1_u32 = sb_row1[g];

            const device bfloat* xp = X + k0;
            const float2 sb0 = hm_unpack_sb_u32(sb0_u32);
            const HmA4Reg16 w0 = hm_affine4_unpack_16(raw0, sb0.x * a.s_mult, fma(a.b_shift, sb0.x, sb0.y));
            a00 += hm_affine4_dot_bf16_16(*(const device uint4*)(xp), *(const device uint4*)(xp + 8u), w0);
            if (1u < a.M) { const device bfloat* xm = xp + stride_x * 1u; a01 += hm_affine4_dot_bf16_16(*(const device uint4*)(xm), *(const device uint4*)(xm + 8u), w0); }
            if (2u < a.M) { const device bfloat* xm = xp + stride_x * 2u; a02 += hm_affine4_dot_bf16_16(*(const device uint4*)(xm), *(const device uint4*)(xm + 8u), w0); }
            if (3u < a.M) { const device bfloat* xm = xp + stride_x * 3u; a03 += hm_affine4_dot_bf16_16(*(const device uint4*)(xm), *(const device uint4*)(xm + 8u), w0); }
            if (4u < a.M) { const device bfloat* xm = xp + stride_x * 4u; a04 += hm_affine4_dot_bf16_16(*(const device uint4*)(xm), *(const device uint4*)(xm + 8u), w0); }
            if (5u < a.M) { const device bfloat* xm = xp + stride_x * 5u; a05 += hm_affine4_dot_bf16_16(*(const device uint4*)(xm), *(const device uint4*)(xm + 8u), w0); }
            if (6u < a.M) { const device bfloat* xm = xp + stride_x * 6u; a06 += hm_affine4_dot_bf16_16(*(const device uint4*)(xm), *(const device uint4*)(xm + 8u), w0); }
            if (7u < a.M) { const device bfloat* xm = xp + stride_x * 7u; a07 += hm_affine4_dot_bf16_16(*(const device uint4*)(xm), *(const device uint4*)(xm + 8u), w0); }

            if (row1_valid) {
                const float2 sb1 = hm_unpack_sb_u32(sb1_u32);
                const HmA4Reg16 w1 = hm_affine4_unpack_16(raw1, sb1.x * a.s_mult, fma(a.b_shift, sb1.x, sb1.y));
                a10 += hm_affine4_dot_bf16_16(*(const device uint4*)(xp), *(const device uint4*)(xp + 8u), w1);
                if (1u < a.M) { const device bfloat* xm = xp + stride_x * 1u; a11 += hm_affine4_dot_bf16_16(*(const device uint4*)(xm), *(const device uint4*)(xm + 8u), w1); }
                if (2u < a.M) { const device bfloat* xm = xp + stride_x * 2u; a12 += hm_affine4_dot_bf16_16(*(const device uint4*)(xm), *(const device uint4*)(xm + 8u), w1); }
                if (3u < a.M) { const device bfloat* xm = xp + stride_x * 3u; a13 += hm_affine4_dot_bf16_16(*(const device uint4*)(xm), *(const device uint4*)(xm + 8u), w1); }
                if (4u < a.M) { const device bfloat* xm = xp + stride_x * 4u; a14 += hm_affine4_dot_bf16_16(*(const device uint4*)(xm), *(const device uint4*)(xm + 8u), w1); }
                if (5u < a.M) { const device bfloat* xm = xp + stride_x * 5u; a15 += hm_affine4_dot_bf16_16(*(const device uint4*)(xm), *(const device uint4*)(xm + 8u), w1); }
                if (6u < a.M) { const device bfloat* xm = xp + stride_x * 6u; a16 += hm_affine4_dot_bf16_16(*(const device uint4*)(xm), *(const device uint4*)(xm + 8u), w1); }
                if (7u < a.M) { const device bfloat* xm = xp + stride_x * 7u; a17 += hm_affine4_dot_bf16_16(*(const device uint4*)(xm), *(const device uint4*)(xm + 8u), w1); }
            }
        }
    }

    #define HM_A4P_M8_STORE(M_IDX, A0, A1)                                                     \
        do {                                                                                   \
            const float s0 = simd_sum((A0));                                                   \
            if (lane == 0u) hm_affine4_prog_store_out(s0, (M_IDX), row0, Y_bf16, Y_f32, a);    \
            if (row1_valid) {                                                                  \
                const float s1 = simd_sum((A1));                                               \
                if (lane == 0u) hm_affine4_prog_store_out(s1, (M_IDX), row1, Y_bf16, Y_f32, a);\
            }                                                                                  \
        } while (0)
    HM_A4P_M8_STORE(0u, a00, a10);
    if (1u < a.M) HM_A4P_M8_STORE(1u, a01, a11);
    if (2u < a.M) HM_A4P_M8_STORE(2u, a02, a12);
    if (3u < a.M) HM_A4P_M8_STORE(3u, a03, a13);
    if (4u < a.M) HM_A4P_M8_STORE(4u, a04, a14);
    if (5u < a.M) HM_A4P_M8_STORE(5u, a05, a15);
    if (6u < a.M) HM_A4P_M8_STORE(6u, a06, a16);
    if (7u < a.M) HM_A4P_M8_STORE(7u, a07, a17);
    #undef HM_A4P_M8_STORE
}

// Indexed Lite 4-bit Base-Only Progressive GEMV M=1..8 -> FP32
// Reads ONLY lm_head.W_base + W_sb (ZERO W_delta reads!) for prompt-unique dynamic shortlist rows.
// Writes to Y_f32[m * eff_stride + col_offset + u], eff_stride = out_stride ? out_stride : (col_offset + N).
// Grid: ((N+3)/4, 1, 1), TG: (128, 1, 1) (4 simdgroups, 1 row/SG)
kernel void hm_affine4_prog_indexed_gemv_f32(
    const device bfloat* X [[buffer(0)]],
    const device uint2* W_base [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    const device int* row_ids [[buffer(3)]],
    device float* Y_f32 [[buffer(4)]],
    constant DenseStridedArgs& a [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint u = tgid * 4u + sgid;
    if (u >= a.N || a.M == 0u) return;

    const int raw_id = row_ids[u];
    const uint src_row = (raw_id >= 0 && uint(raw_id) < a.max_src_rows) ? uint(raw_id) : 0u;

    const uint K = a.K;
    const uint n_grp = K >> 6u;
    const size_t stride_u2 = size_t(K >> 4u);
    const size_t stride_x = size_t(K);
    const device uint2* w_row = W_base + size_t(src_row) * stride_u2;
    const device uint*  sb_row = (const device uint*)(W_sb + size_t(src_row) * size_t(n_grp));

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    for (uint kbase = 0u; kbase < K; kbase += 512u) {
        const uint k0 = kbase + lane * 16u;
        if (k0 < K) {
            const uint2 raw = w_row[k0 >> 4u];
            const float2 sb = hm_unpack_sb_u32(sb_row[k0 >> 6u]);
            // AFFINE8 Lite reconstructs each high nibble at the midpoint of its 16 codes.
            const HmA4Reg16 w = hm_affine4_unpack_16(raw, sb.x * 16.0f, fma(7.5f, sb.x, sb.y));
            const device bfloat* xp = X + k0;
            a0 += hm_affine4_dot_bf16_16(*(const device uint4*)(xp), *(const device uint4*)(xp + 8u), w);
            if (1u < a.M) { const device bfloat* xm = xp + stride_x * 1u; a1 += hm_affine4_dot_bf16_16(*(const device uint4*)(xm), *(const device uint4*)(xm + 8u), w); }
            if (2u < a.M) { const device bfloat* xm = xp + stride_x * 2u; a2 += hm_affine4_dot_bf16_16(*(const device uint4*)(xm), *(const device uint4*)(xm + 8u), w); }
            if (3u < a.M) { const device bfloat* xm = xp + stride_x * 3u; a3 += hm_affine4_dot_bf16_16(*(const device uint4*)(xm), *(const device uint4*)(xm + 8u), w); }
            if (4u < a.M) { const device bfloat* xm = xp + stride_x * 4u; a4 += hm_affine4_dot_bf16_16(*(const device uint4*)(xm), *(const device uint4*)(xm + 8u), w); }
            if (5u < a.M) { const device bfloat* xm = xp + stride_x * 5u; a5 += hm_affine4_dot_bf16_16(*(const device uint4*)(xm), *(const device uint4*)(xm + 8u), w); }
            if (6u < a.M) { const device bfloat* xm = xp + stride_x * 6u; a6 += hm_affine4_dot_bf16_16(*(const device uint4*)(xm), *(const device uint4*)(xm + 8u), w); }
            if (7u < a.M) { const device bfloat* xm = xp + stride_x * 7u; a7 += hm_affine4_dot_bf16_16(*(const device uint4*)(xm), *(const device uint4*)(xm + 8u), w); }
        }
    }

    const uint out_stride = (a.out_stride != 0u) ? a.out_stride : (a.col_offset + a.N);
    const size_t col = size_t(a.col_offset) + size_t(u);
    { const float s = simd_sum(a0); if (lane == 0u) Y_f32[col] = s; }
    if (1u < a.M) { const float s = simd_sum(a1); if (lane == 0u) Y_f32[size_t(1u) * size_t(out_stride) + col] = s; }
    if (2u < a.M) { const float s = simd_sum(a2); if (lane == 0u) Y_f32[size_t(2u) * size_t(out_stride) + col] = s; }
    if (3u < a.M) { const float s = simd_sum(a3); if (lane == 0u) Y_f32[size_t(3u) * size_t(out_stride) + col] = s; }
    if (4u < a.M) { const float s = simd_sum(a4); if (lane == 0u) Y_f32[size_t(4u) * size_t(out_stride) + col] = s; }
    if (5u < a.M) { const float s = simd_sum(a5); if (lane == 0u) Y_f32[size_t(5u) * size_t(out_stride) + col] = s; }
    if (6u < a.M) { const float s = simd_sum(a6); if (lane == 0u) Y_f32[size_t(6u) * size_t(out_stride) + col] = s; }
    if (7u < a.M) { const float s = simd_sum(a7); if (lane == 0u) Y_f32[size_t(7u) * size_t(out_stride) + col] = s; }
}
