#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "common.metal"

using namespace metal;
using namespace mpp::tensor_ops;

// ============================================================================
// Engine 1: Deduplicated Fused Affine 6b (and 8b) Routed MoE
//
// Qwen4-35B-A3B MoE geometry:
//   num_experts = 256, top_k = 8, hidden = 2048, moe_inter = 512
//   gate_up_proj : [256, 1024, 2048]  (rows 0..511 = gate, 512..1023 = up)
//   down_proj    : [256, 2048, 512]
//
// Pipeline (100% deterministic, zero device atomics in output accumulation):
//   1. hm_moe_router_topk8       : BF16 router + softmax + top-8 renorm + shared_expert_gate
//   2. hm_moe_dedup_sort         : TG counting sort -> expert_offsets[257], sorted_tok_slot, sorted_weights
//   3. hm_moe_gate_up_silu_*     : Fused gate+up+SiLU per active expert (GEMV cnt<8, NAX i8 cnt>=8)
//   4. hm_moe_down_*             : Expert down_proj * routing_weight -> slot_out[M*8, 2048]
//   5. hm_moe_gather_add_shared  : Deterministic k=0..7 sum + shared_gate * shared_out
// ============================================================================

struct MoeRouterArgs {
    uint M;
    uint hidden;       // 2048
    uint num_experts;  // 256
    uint has_shared_gate;
};

struct MoeSortArgs {
    uint M;
    uint num_experts;  // 256
    uint top_k;        // 8
    uint nax_thresh;   // e.g. 8
    uint hidden;       // 2048
    uint inter;        // 512
    uint nax_bm;       // 0 -> default 64 (backward compat), 16 -> BM=16 NAX
    uint _pad1;
};

struct MoeExpertArgs {
    uint hidden;       // 2048
    uint inter;        // 512
    uint num_experts;  // 256
    uint nax_thresh;   // cnt >= nax_thresh handled by NAX i8 kernel (e.g. 8)
};

struct MoeGatherArgs {
    uint M;
    uint hidden;       // 2048
    uint top_k;        // 8
    uint add_shared;
};

inline float hm_silu(float x) {
    return x / (1.0f + exp(-x));
}

inline float hm_sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

struct HmW16 {
    float4 v0;
    float4 v1;
    float4 v2;
    float4 v3;
};

static inline __attribute__((always_inline)) float2 hm_unpack_sb_u32(uint packed) {
    return float2(as_type<float>((packed & 0xFFFFu) << 16u), as_type<float>(packed & 0xFFFF0000u));
}

static inline __attribute__((always_inline)) float hm_deq6(
    uint lo_word,
    uint hi_word,
    uint lo_shift,
    uint hi_shift,
    float sc,
    float bi
) {
    const uint q = ((lo_word >> lo_shift) & 0xFu) | (((hi_word >> hi_shift) & 0x3u) << 4u);
    return fma(float(q), sc, bi);
}

// Helper: unpack 16 weights from pre-fetched AFFINE6_G64 raw words (lo4+hi2) into pure SSA float4s (0 allocas!)
static inline __attribute__((always_inline)) HmW16 hm_unpack_affine6_16_w16(
    const uint2 lo,
    const uint hi,
    float sc,
    float bi
) {
    HmW16 w;
    w.v0 = float4(
        hm_deq6(lo.x, hi,  0u,  0u, sc, bi),
        hm_deq6(lo.x, hi,  4u,  2u, sc, bi),
        hm_deq6(lo.x, hi,  8u,  4u, sc, bi),
        hm_deq6(lo.x, hi, 12u,  6u, sc, bi)
    );
    w.v1 = float4(
        hm_deq6(lo.x, hi, 16u,  8u, sc, bi),
        hm_deq6(lo.x, hi, 20u, 10u, sc, bi),
        hm_deq6(lo.x, hi, 24u, 12u, sc, bi),
        hm_deq6(lo.x, hi, 28u, 14u, sc, bi)
    );
    w.v2 = float4(
        hm_deq6(lo.y, hi,  0u, 16u, sc, bi),
        hm_deq6(lo.y, hi,  4u, 18u, sc, bi),
        hm_deq6(lo.y, hi,  8u, 20u, sc, bi),
        hm_deq6(lo.y, hi, 12u, 22u, sc, bi)
    );
    w.v3 = float4(
        hm_deq6(lo.y, hi, 16u, 24u, sc, bi),
        hm_deq6(lo.y, hi, 20u, 26u, sc, bi),
        hm_deq6(lo.y, hi, 24u, 28u, sc, bi),
        hm_deq6(lo.y, hi, 28u, 30u, sc, bi)
    );
    return w;
}

// Helper: unpack 16 weights from a pre-fetched uint4 of AFFINE8_G64 into pure SSA float4s (0 allocas!)
static inline __attribute__((always_inline)) HmW16 hm_unpack_affine8_16_w16(
    const uint4 raw,
    float sc,
    float bi
) {
    const uchar4 u0 = as_type<uchar4>(raw.x);
    const uchar4 u1 = as_type<uchar4>(raw.y);
    const uchar4 u2 = as_type<uchar4>(raw.z);
    const uchar4 u3 = as_type<uchar4>(raw.w);
    HmW16 w;
    w.v0 = fma(float4(u0), sc, bi);
    w.v1 = fma(float4(u1), sc, bi);
    w.v2 = fma(float4(u2), sc, bi);
    w.v3 = fma(float4(u3), sc, bi);
    return w;
}

// MoE weight packing format selectors (template non-type argument for zero-overhead specialization)
constant constexpr int HM_MOE_FMT_A6_V1   = 0; // HMQ v1 AFFINE6_G64 (lo4+hi2, 48 B/grp)
constant constexpr int HM_MOE_FMT_A8_V1   = 1; // HMQ v1 AFFINE8_G64 (uint8, 64 B/grp)
constant constexpr int HM_MOE_FMT_A6_PROG = 2; // HMQ v2 AFFINE6_PROG_G64 Full (W_base hi4 32 B + W_delta lo2 16 B)
constant constexpr int HM_MOE_FMT_A4_PROG = 3; // HMQ v2 AFFINE6_PROG_G64 Lite (W_base hi4 32 B ONLY, s_eff=4*s, b_eff=b+1.5*s)
constant constexpr int HM_MOE_FMT_LM3_G64 = 4; // Low-RAM RHT-64 + 3-bit Lloyd-Max (lo2 16 B + hi1 8 B = 24 B/grp + 2 B BF16 scale)
constant constexpr int HM_MOE_FMT_LM2_G64 = 5; // Ultra-Low-RAM RHT-64 + 2-bit Lloyd-Max (lo2 16 B/grp + 2 B BF16 scale)

constant float kHmLm3Lut[8] = {
    -2.152226f, -1.344201f, -0.756239f, -0.245214f,
     0.245163f,  0.756239f,  1.344201f,  2.152226f
};
constant float kHmLm2Lut[4] = {
    -1.510538f, -0.452865f, 0.452773f, 1.510458f
};
constant int8_t kHmLm3I8[8] = { -127, -79, -45, -14, 14, 45, 79, 127 };
constant int8_t kHmLm2I8[4] = { -127, -38, 38, 127 };

static inline __attribute__((always_inline)) float hm_rht_sign(uint seed, uint k) {
    uint h = (seed ^ (k * 0x9E3779B9u)) * 0x85EBCA6Bu;
    h = (h ^ (h >> 13u)) * 0xC2B2AE35u;
    return ((h ^ (h >> 16u)) & 1u) ? 1.0f : -1.0f;
}

static inline __attribute__((always_inline)) float hm_bf16_u16_to_f32(ushort bits) {
    return as_type<float>(uint(bits) << 16u);
}

static inline __attribute__((always_inline)) HmW16 hm_unpack_lm3_16_w16(
    uint lo_w,
    ushort hi_h,
    float sc
) {
    const uint hi = uint(hi_h);
    HmW16 w;
    w.v0 = float4(
        kHmLm3Lut[((lo_w >>  0u) & 3u) | (((hi >>  0u) & 1u) << 2u)] * sc,
        kHmLm3Lut[((lo_w >>  2u) & 3u) | (((hi >>  1u) & 1u) << 2u)] * sc,
        kHmLm3Lut[((lo_w >>  4u) & 3u) | (((hi >>  2u) & 1u) << 2u)] * sc,
        kHmLm3Lut[((lo_w >>  6u) & 3u) | (((hi >>  3u) & 1u) << 2u)] * sc
    );
    w.v1 = float4(
        kHmLm3Lut[((lo_w >>  8u) & 3u) | (((hi >>  4u) & 1u) << 2u)] * sc,
        kHmLm3Lut[((lo_w >> 10u) & 3u) | (((hi >>  5u) & 1u) << 2u)] * sc,
        kHmLm3Lut[((lo_w >> 12u) & 3u) | (((hi >>  6u) & 1u) << 2u)] * sc,
        kHmLm3Lut[((lo_w >> 14u) & 3u) | (((hi >>  7u) & 1u) << 2u)] * sc
    );
    w.v2 = float4(
        kHmLm3Lut[((lo_w >> 16u) & 3u) | (((hi >>  8u) & 1u) << 2u)] * sc,
        kHmLm3Lut[((lo_w >> 18u) & 3u) | (((hi >>  9u) & 1u) << 2u)] * sc,
        kHmLm3Lut[((lo_w >> 20u) & 3u) | (((hi >> 10u) & 1u) << 2u)] * sc,
        kHmLm3Lut[((lo_w >> 22u) & 3u) | (((hi >> 11u) & 1u) << 2u)] * sc
    );
    w.v3 = float4(
        kHmLm3Lut[((lo_w >> 24u) & 3u) | (((hi >> 12u) & 1u) << 2u)] * sc,
        kHmLm3Lut[((lo_w >> 26u) & 3u) | (((hi >> 13u) & 1u) << 2u)] * sc,
        kHmLm3Lut[((lo_w >> 28u) & 3u) | (((hi >> 14u) & 1u) << 2u)] * sc,
        kHmLm3Lut[((lo_w >> 30u) & 3u) | (((hi >> 15u) & 1u) << 2u)] * sc
    );
    return w;
}

static inline __attribute__((always_inline)) HmW16 hm_unpack_lm2_16_w16(
    uint lo_w,
    float sc
) {
    HmW16 w;
    w.v0 = float4(
        kHmLm2Lut[(lo_w >>  0u) & 3u] * sc,
        kHmLm2Lut[(lo_w >>  2u) & 3u] * sc,
        kHmLm2Lut[(lo_w >>  4u) & 3u] * sc,
        kHmLm2Lut[(lo_w >>  6u) & 3u] * sc
    );
    w.v1 = float4(
        kHmLm2Lut[(lo_w >>  8u) & 3u] * sc,
        kHmLm2Lut[(lo_w >> 10u) & 3u] * sc,
        kHmLm2Lut[(lo_w >> 12u) & 3u] * sc,
        kHmLm2Lut[(lo_w >> 14u) & 3u] * sc
    );
    w.v2 = float4(
        kHmLm2Lut[(lo_w >> 16u) & 3u] * sc,
        kHmLm2Lut[(lo_w >> 18u) & 3u] * sc,
        kHmLm2Lut[(lo_w >> 20u) & 3u] * sc,
        kHmLm2Lut[(lo_w >> 22u) & 3u] * sc
    );
    w.v3 = float4(
        kHmLm2Lut[(lo_w >> 24u) & 3u] * sc,
        kHmLm2Lut[(lo_w >> 26u) & 3u] * sc,
        kHmLm2Lut[(lo_w >> 28u) & 3u] * sc,
        kHmLm2Lut[(lo_w >> 30u) & 3u] * sc
    );
    return w;
}

struct Rht64Args {
    uint num_rows;
    uint K;
    uint seed;
    uint _pad;
};

// Fast 1D Block-64 Randomized Walsh-Hadamard Transform on BF16 activations (out-of-place or in-place).
// Grid: (K / 64, num_rows, 1), TG: (64, 1, 1). Stages 1..5 use pure simd_shuffle_xor (0 barriers!).
kernel void hm_rht64_bf16(
    const device bfloat* src [[buffer(0)]],
    device bfloat* dst [[buffer(1)]],
    constant Rht64Args& a [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint row = tgid.y;
    const uint k = tgid.x * 64u + tid;
    if (row >= a.num_rows || k >= a.K) return;

    const size_t idx = size_t(row) * size_t(a.K) + size_t(k);
    float v = float(src[idx]) * hm_rht_sign(a.seed, k);

    // 5 intra-simdgroup butterfly stages (stride = 1, 2, 4, 8, 16)
    const uint lane = tid & 31u;
    #pragma unroll
    for (uint s = 1u; s < 32u; s <<= 1u) {
        const float other = simd_shuffle_xor(v, ushort(s));
        v = ((lane & s) == 0u) ? (v + other) : (other - v);
    }

    // Final stage (stride = 32) across the two 32-lane simdgroups
    threadgroup float sm[64];
    sm[tid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float partner = sm[tid ^ 32u];
    const float out_val = ((tid < 32u) ? (v + partner) : (partner - v)) * 0.125f;
    dst[idx] = bfloat(out_val);
}

static inline __attribute__((always_inline)) float hm_deq6_prog(
    uint hi4_word,
    uint lo2_word,
    uint hi4_shift,
    uint lo2_shift,
    float sc,
    float bi
) {
    const uint q = (((hi4_word >> hi4_shift) & 0xFu) << 2u) | ((lo2_word >> lo2_shift) & 0x3u);
    return fma(float(q), sc, bi);
}

// Helper: unpack 16 weights from HMQ v2 AFFINE6_PROG_G64 (W_base hi4 uint2 + W_delta lo2 uint) -> pure SSA HmW16
// 0-ULP bit-exact with HMQ v1 hm_unpack_affine6_16_w16!
static inline __attribute__((always_inline)) HmW16 hm_unpack_affine6_prog_16_w16(
    const uint2 hi4_u2,
    const uint lo2_u32,
    float sc,
    float bi
) {
    HmW16 w;
    w.v0 = float4(
        hm_deq6_prog(hi4_u2.x, lo2_u32,  0u,  0u, sc, bi),
        hm_deq6_prog(hi4_u2.x, lo2_u32,  4u,  2u, sc, bi),
        hm_deq6_prog(hi4_u2.x, lo2_u32,  8u,  4u, sc, bi),
        hm_deq6_prog(hi4_u2.x, lo2_u32, 12u,  6u, sc, bi)
    );
    w.v1 = float4(
        hm_deq6_prog(hi4_u2.x, lo2_u32, 16u,  8u, sc, bi),
        hm_deq6_prog(hi4_u2.x, lo2_u32, 20u, 10u, sc, bi),
        hm_deq6_prog(hi4_u2.x, lo2_u32, 24u, 12u, sc, bi),
        hm_deq6_prog(hi4_u2.x, lo2_u32, 28u, 14u, sc, bi)
    );
    w.v2 = float4(
        hm_deq6_prog(hi4_u2.y, lo2_u32,  0u, 16u, sc, bi),
        hm_deq6_prog(hi4_u2.y, lo2_u32,  4u, 18u, sc, bi),
        hm_deq6_prog(hi4_u2.y, lo2_u32,  8u, 20u, sc, bi),
        hm_deq6_prog(hi4_u2.y, lo2_u32, 12u, 22u, sc, bi)
    );
    w.v3 = float4(
        hm_deq6_prog(hi4_u2.y, lo2_u32, 16u, 24u, sc, bi),
        hm_deq6_prog(hi4_u2.y, lo2_u32, 20u, 26u, sc, bi),
        hm_deq6_prog(hi4_u2.y, lo2_u32, 24u, 28u, sc, bi),
        hm_deq6_prog(hi4_u2.y, lo2_u32, 28u, 30u, sc, bi)
    );
    return w;
}

// Helper: unpack 16 weights from HMQ v2 W_base-only (Lite 4-bit, ZERO W_delta reads!) -> pure SSA HmW16
static inline __attribute__((always_inline)) HmW16 hm_unpack_affine4_prog_16_w16(
    const uint2 hi4_u2,
    float s_eff,
    float b_eff
) {
    HmW16 w;
    w.v0 = float4(
        fma(float((hi4_u2.x >>  0u) & 0xFu), s_eff, b_eff),
        fma(float((hi4_u2.x >>  4u) & 0xFu), s_eff, b_eff),
        fma(float((hi4_u2.x >>  8u) & 0xFu), s_eff, b_eff),
        fma(float((hi4_u2.x >> 12u) & 0xFu), s_eff, b_eff)
    );
    w.v1 = float4(
        fma(float((hi4_u2.x >> 16u) & 0xFu), s_eff, b_eff),
        fma(float((hi4_u2.x >> 20u) & 0xFu), s_eff, b_eff),
        fma(float((hi4_u2.x >> 24u) & 0xFu), s_eff, b_eff),
        fma(float((hi4_u2.x >> 28u) & 0xFu), s_eff, b_eff)
    );
    w.v2 = float4(
        fma(float((hi4_u2.y >>  0u) & 0xFu), s_eff, b_eff),
        fma(float((hi4_u2.y >>  4u) & 0xFu), s_eff, b_eff),
        fma(float((hi4_u2.y >>  8u) & 0xFu), s_eff, b_eff),
        fma(float((hi4_u2.y >> 12u) & 0xFu), s_eff, b_eff)
    );
    w.v3 = float4(
        fma(float((hi4_u2.y >> 16u) & 0xFu), s_eff, b_eff),
        fma(float((hi4_u2.y >> 20u) & 0xFu), s_eff, b_eff),
        fma(float((hi4_u2.y >> 24u) & 0xFu), s_eff, b_eff),
        fma(float((hi4_u2.y >> 28u) & 0xFu), s_eff, b_eff)
    );
    return w;
}

// Helper: unpack 8 hi4 nibbles [h0..h7] in [0..15] from 1 uint32 into 8 contiguous int8_t bytes = uint2
static inline __attribute__((always_inline)) uint2 hm_prog4_unpack_8_i8(const uint bw) {
    const uint e = bw & 0x0F0F0F0Fu;         // [h0, h2, h4, h6]
    const uint o = (bw >> 4u) & 0x0F0F0F0Fu; // [h1, h3, h5, h7]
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

// Helper: encode flat packed slot index s = m * top_k + r into (m << 3u) | r for ANY top_k in 1..8.
// Allows downstream gate_up/down/gather kernels to extract m = tok_slot >> 3u and slot_out row = tok_slot
// with ZERO integer division!
static inline __attribute__((always_inline)) uint hm_encode_tok_slot(uint s, uint top_k) {
    if (top_k == 8u) return s;
    if (top_k == 4u) return ((s >> 2u) << 3u) | (s & 3u);
    if (top_k == 2u) return ((s >> 1u) << 3u) | (s & 1u);
    if (top_k == 1u) return s << 3u;
    const uint m = s / top_k;
    const uint r = s - m * top_k;
    return (m << 3u) | r;
}

// Helper: dot 16 pre-fetched bfloat inputs (2 x uint4) with 16 SSA float weights (exact s0/s1 order)
static inline __attribute__((always_inline)) float hm_dot_bf16_16_w16(
    const uint4 x_lo,
    const uint4 x_hi,
    const HmW16 w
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

// Helper: load 16 bfloat inputs via 2 x uint4 and dot with 16 SSA float weights
static inline __attribute__((always_inline)) float hm_dot_bf16_16_ptr(
    const device bfloat* x16,
    const HmW16 w
) {
    const uint4 x_lo = *(const device uint4*)(x16);
    const uint4 x_hi = *(const device uint4*)(x16 + 8u);
    return hm_dot_bf16_16_w16(x_lo, x_hi, w);
}

static inline __attribute__((always_inline)) float hm_router_fma8(
    float acc,
    float xf0, float xf1, float xf2, float xf3,
    float xf4, float xf5, float xf6, float xf7,
    const uint4 wv
) {
    const bfloat2 w0 = as_type<bfloat2>(wv.x);
    const bfloat2 w1 = as_type<bfloat2>(wv.y);
    const bfloat2 w2 = as_type<bfloat2>(wv.z);
    const bfloat2 w3 = as_type<bfloat2>(wv.w);
    acc = fma(xf0, float(w0.x), fma(xf1, float(w0.y), acc));
    acc = fma(xf2, float(w1.x), fma(xf3, float(w1.y), acc));
    acc = fma(xf4, float(w2.x), fma(xf5, float(w2.y), acc));
    acc = fma(xf6, float(w3.x), fma(xf7, float(w3.y), acc));
    return acc;
}

// ----------------------------------------------------------------------------
// 1A. Parallel Multi-TG Router Logits GEMV + Shared Expert Gate
//     Grid: (num_experts / 16 = 16, M, 1), TG: (128, 1, 1) (4 simdgroups, 4 rows/SG)
//     Reuses x_tok across all 4 expert rows (+ shared_gate in TG0 SG0) in one K loop:
//     4x-5x fewer x_tok loads, 4x DRAM MLP on W_gate, 0-ULP bit-exact FMA order!
// ----------------------------------------------------------------------------
kernel void hm_moe_router_logits(
    const device bfloat* X [[buffer(0)]],              // [M, 2048]
    const device bfloat* W_gate [[buffer(1)]],         // [256, 2048]
    const device bfloat* W_shared_gate [[buffer(2)]],  // [1, 2048] (optional)
    device float* router_logits [[buffer(3)]],         // [M, 256]
    device float* shared_gate_out [[buffer(4)]],       // [M]
    constant MoeRouterArgs& a [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint m = tgid.y;
    if (m >= a.M) return;

    const uint e0 = tgid.x * 16u + sgid * 4u;
    const bool do_shared = (tgid.x == 0u && sgid == 0u && a.has_shared_gate != 0u);
    if (e0 >= a.num_experts && !do_shared) return;

    const bool v0 = (e0      < a.num_experts);
    const bool v1 = (e0 + 1u < a.num_experts);
    const bool v2 = (e0 + 2u < a.num_experts);
    const bool v3 = (e0 + 3u < a.num_experts);

    const size_t H = size_t(a.hidden);
    const device bfloat* x_tok = X + size_t(m) * H;
    const device bfloat* w0_row = v0 ? (W_gate + size_t(e0)      * H) : W_gate;
    const device bfloat* w1_row = v1 ? (W_gate + size_t(e0 + 1u) * H) : W_gate;
    const device bfloat* w2_row = v2 ? (W_gate + size_t(e0 + 2u) * H) : W_gate;
    const device bfloat* w3_row = v3 ? (W_gate + size_t(e0 + 3u) * H) : W_gate;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float sg_acc = 0.0f;

    if (v3) {
        for (uint k = lane * 8u; k < a.hidden; k += 256u) {
            const uint4 xv = *(const device uint4*)(x_tok + k);
            // Issue all 4 W_gate row loads (+ optional shared_gate) upfront -> 4x DRAM MLP!
            const uint4 wv0 = *(const device uint4*)(w0_row + k);
            const uint4 wv1 = *(const device uint4*)(w1_row + k);
            const uint4 wv2 = *(const device uint4*)(w2_row + k);
            const uint4 wv3 = *(const device uint4*)(w3_row + k);
            uint4 wvs = uint4(0u);
            if (do_shared) {
                wvs = *(const device uint4*)(W_shared_gate + k);
            }

            const bfloat2 x0 = as_type<bfloat2>(xv.x);
            const bfloat2 x1 = as_type<bfloat2>(xv.y);
            const bfloat2 x2 = as_type<bfloat2>(xv.z);
            const bfloat2 x3 = as_type<bfloat2>(xv.w);
            const float xf0 = float(x0.x), xf1 = float(x0.y);
            const float xf2 = float(x1.x), xf3 = float(x1.y);
            const float xf4 = float(x2.x), xf5 = float(x2.y);
            const float xf6 = float(x3.x), xf7 = float(x3.y);

            acc0 = hm_router_fma8(acc0, xf0, xf1, xf2, xf3, xf4, xf5, xf6, xf7, wv0);
            acc1 = hm_router_fma8(acc1, xf0, xf1, xf2, xf3, xf4, xf5, xf6, xf7, wv1);
            acc2 = hm_router_fma8(acc2, xf0, xf1, xf2, xf3, xf4, xf5, xf6, xf7, wv2);
            acc3 = hm_router_fma8(acc3, xf0, xf1, xf2, xf3, xf4, xf5, xf6, xf7, wv3);
            if (do_shared) {
                sg_acc = hm_router_fma8(sg_acc, xf0, xf1, xf2, xf3, xf4, xf5, xf6, xf7, wvs);
            }
        }
    } else {
        for (uint k = lane * 8u; k < a.hidden; k += 256u) {
            const uint4 xv = *(const device uint4*)(x_tok + k);
            const bfloat2 x0 = as_type<bfloat2>(xv.x);
            const bfloat2 x1 = as_type<bfloat2>(xv.y);
            const bfloat2 x2 = as_type<bfloat2>(xv.z);
            const bfloat2 x3 = as_type<bfloat2>(xv.w);
            const float xf0 = float(x0.x), xf1 = float(x0.y);
            const float xf2 = float(x1.x), xf3 = float(x1.y);
            const float xf4 = float(x2.x), xf5 = float(x2.y);
            const float xf6 = float(x3.x), xf7 = float(x3.y);

            if (v0) acc0 = hm_router_fma8(acc0, xf0, xf1, xf2, xf3, xf4, xf5, xf6, xf7, *(const device uint4*)(w0_row + k));
            if (v1) acc1 = hm_router_fma8(acc1, xf0, xf1, xf2, xf3, xf4, xf5, xf6, xf7, *(const device uint4*)(w1_row + k));
            if (v2) acc2 = hm_router_fma8(acc2, xf0, xf1, xf2, xf3, xf4, xf5, xf6, xf7, *(const device uint4*)(w2_row + k));
            if (do_shared) {
                sg_acc = hm_router_fma8(sg_acc, xf0, xf1, xf2, xf3, xf4, xf5, xf6, xf7, *(const device uint4*)(W_shared_gate + k));
            }
        }
    }

    const size_t out_base = size_t(m) * size_t(a.num_experts);
    if (v0) {
        const float s0 = simd_sum(acc0);
        if (lane == 0u) router_logits[out_base + e0] = s0;
    }
    if (v1) {
        const float s1 = simd_sum(acc1);
        if (lane == 0u) router_logits[out_base + e0 + 1u] = s1;
    }
    if (v2) {
        const float s2 = simd_sum(acc2);
        if (lane == 0u) router_logits[out_base + e0 + 2u] = s2;
    }
    if (v3) {
        const float s3 = simd_sum(acc3);
        if (lane == 0u) router_logits[out_base + e0 + 3u] = s3;
    }
    if (do_shared) {
        const float sg_dot = simd_sum(sg_acc);
        if (lane == 0u) shared_gate_out[m] = hm_sigmoid(sg_dot);
    }
}

// ----------------------------------------------------------------------------
// 1B. Fused Softmax + Top-8 + Dedup Counting Sort + Indirect Dispatch Builder
//     Grid: (1, 1, 1), TG: (256, 1, 1) (8 simdgroups process up to 8 tokens in parallel!)
//     Eliminates an entire barrier/kernel launch between router and sort!
// ----------------------------------------------------------------------------
kernel void hm_moe_topk8_dedup_sort(
    const device float* router_logits [[buffer(0)]],    // [M, num_experts]
    device ushort* topk_ids [[buffer(1)]],              // [M * 8]
    device float* topk_weights [[buffer(2)]],           // [M * 8]
    device uint* expert_offsets [[buffer(3)]],          // [257]
    device uint* sorted_tok_slot [[buffer(4)]],         // [M * 8]
    device float* sorted_weights [[buffer(5)]],         // [M * 8]
    device uint* active_gemv_ids [[buffer(6)]],         // [256]
    device uint* active_nax_ids [[buffer(7)]],          // [256]
    device uint* indirect_args [[buffer(8)]],           // [12]
    constant MoeSortArgs& a [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup atomic_uint counts[256];
    threadgroup atomic_uint write_pos[256];
    threadgroup uint sg_off_tot[8];
    threadgroup uint sg_gemv_tot[8];
    threadgroup uint sg_nax_tot[8];
    threadgroup uint sg_nax_max[8];
    threadgroup ushort tg_topk_ids[256];
    threadgroup float tg_topk_weights[256];

    const uint top_k = min(a.top_k, 8u);
    const uint total_slots = a.M * top_k;
    const bool use_tg_cache = (total_slots <= 256u);

    if (tid < 256u) {
        atomic_store_explicit(&counts[tid], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 8 simdgroups cooperatively compute exact FP32 softmax + top-K across all M tokens
    for (uint m = sgid; m < a.M; m += 8u) {
        const device float* lg = router_logits + size_t(m) * size_t(a.num_experts);
        float vals[8];
        float local_max = -INFINITY;
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            uint e = lane + i * 32u;
            float v = (e < a.num_experts) ? lg[e] : -INFINITY;
            vals[i] = v;
            local_max = fmax(local_max, v);
        }
        float global_max = simd_max(local_max);

        float local_sum = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            uint e = lane + i * 32u;
            float p = (e < a.num_experts) ? exp(vals[i] - global_max) : 0.0f;
            vals[i] = p;
            local_sum += p;
        }
        const float total_p = simd_sum(local_sum);
        const float inv_sum = (total_p > 0.0f) ? (1.0f / total_p) : 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) vals[i] *= inv_sum;

        const uint max_e = min(a.num_experts, 256u);
        ushort chosen_id[8];
        float chosen_w[8];
        float w_sum = 0.0f;

        for (uint k = 0u; k < top_k; ++k) {
            float lmax = -1.0f;
            uint le = 9999u;
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                uint e = lane + i * 32u;
                if (e < max_e && (vals[i] > lmax || (vals[i] == lmax && e < le))) {
                    lmax = vals[i];
                    le = e;
                }
            }
            float gmax = simd_max(lmax);
            uint cand_e = (lmax == gmax) ? le : 9999u;
            uint win_e = simd_min(cand_e);
            if (win_e >= max_e) {
                win_e = (max_e > 0u) ? (k % max_e) : 0u;
                gmax = 0.0f;
            }
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                if (lane + i * 32u == win_e) vals[i] = -2.0f;
            }
            if (lane == 0u) {
                chosen_id[k] = ushort(win_e);
                chosen_w[k] = gmax;
                w_sum += gmax;
            }
        }

        if (lane == 0u) {
            const float inv_w = (w_sum > 0.0f) ? (1.0f / w_sum) : 1.0f;
            const size_t base = size_t(m) * size_t(top_k);
            if (top_k == 8u) {
                float rw[8];
                #pragma unroll
                for (uint k = 0u; k < 8u; ++k) {
                    rw[k] = float(bfloat(chosen_w[k] * inv_w));
                    if (chosen_id[k] < 256u) {
                        atomic_fetch_add_explicit(&counts[chosen_id[k]], 1u, memory_order_relaxed);
                    }
                    if (use_tg_cache) {
                        tg_topk_ids[base + k] = chosen_id[k];
                        tg_topk_weights[base + k] = rw[k];
                    }
                }
                device ushort4* id4 = (device ushort4*)(topk_ids + base);
                id4[0] = ushort4(chosen_id[0], chosen_id[1], chosen_id[2], chosen_id[3]);
                id4[1] = ushort4(chosen_id[4], chosen_id[5], chosen_id[6], chosen_id[7]);
                device float4* w4 = (device float4*)(topk_weights + base);
                w4[0] = float4(rw[0], rw[1], rw[2], rw[3]);
                w4[1] = float4(rw[4], rw[5], rw[6], rw[7]);
            } else {
                for (uint k = 0u; k < top_k; ++k) {
                    const float rw = float(bfloat(chosen_w[k] * inv_w));
                    if (chosen_id[k] < 256u) {
                        atomic_fetch_add_explicit(&counts[chosen_id[k]], 1u, memory_order_relaxed);
                    }
                    if (use_tg_cache) {
                        tg_topk_ids[base + k] = chosen_id[k];
                        tg_topk_weights[base + k] = rw;
                    }
                    topk_ids[base + k] = chosen_id[k];
                    topk_weights[base + k] = rw;
                }
            }
        }
    }
    // For M <= 32 (total_slots <= 256), topk_ids/topk_weights are cached in TG-SRAM -> pure TG barrier.
    // Otherwise, device barrier ensures topk_ids/topk_weights are visible to all 256 scatter threads.
    if (use_tg_cache) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }

    // Parallel 256-thread 2-level simdgroup exclusive prefix sum + active expert compaction + indirect args
    const uint c = atomic_load_explicit(&counts[tid], memory_order_relaxed);
    const uint is_gemv = (c > 0u && c < a.nax_thresh) ? 1u : 0u;
    const uint is_nax  = (c > 0u && c >= a.nax_thresh) ? 1u : 0u;
    const uint nax_c   = (is_nax != 0u) ? c : 0u;

    const uint off_in_sg  = simd_prefix_exclusive_sum(c);
    const uint gemv_in_sg = simd_prefix_exclusive_sum(is_gemv);
    const uint nax_in_sg  = simd_prefix_exclusive_sum(is_nax);
    const uint sg_max_v   = simd_max(nax_c);

    if (lane == 31u) {
        sg_off_tot[sgid]  = off_in_sg + c;
        sg_gemv_tot[sgid] = gemv_in_sg + is_gemv;
        sg_nax_tot[sgid]  = nax_in_sg + is_nax;
        sg_nax_max[sgid]  = sg_max_v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgid == 0u) {
        const uint v_off  = (lane < 8u) ? sg_off_tot[lane]  : 0u;
        const uint v_gemv = (lane < 8u) ? sg_gemv_tot[lane] : 0u;
        const uint v_nax  = (lane < 8u) ? sg_nax_tot[lane]  : 0u;
        const uint v_max  = (lane < 8u) ? sg_nax_max[lane]  : 0u;

        const uint p_off  = simd_prefix_exclusive_sum(v_off);
        const uint p_gemv = simd_prefix_exclusive_sum(v_gemv);
        const uint p_nax  = simd_prefix_exclusive_sum(v_nax);
        const uint g_max  = simd_max(v_max);

        if (lane < 8u) {
            sg_off_tot[lane]  = p_off;
            sg_gemv_tot[lane] = p_gemv;
            sg_nax_tot[lane]  = p_nax;
        }
        if (lane == 7u) {
            const uint total_acc  = p_off + v_off;
            const uint total_gemv = p_gemv + v_gemv;
            const uint total_nax  = p_nax + v_nax;
            expert_offsets[256] = total_acc;
            const uint bm = (a.nax_bm == 16u) ? 16u : 64u;
            const uint max_mtiles = (bm == 16u) ? ((g_max + 15u) >> 4u) : ((g_max + 63u) >> 6u);
            indirect_args[0]  = (a.inter + 3u) >> 2u;   indirect_args[1]  = 1u;         indirect_args[2]  = total_gemv;
            indirect_args[3]  = (a.hidden + 7u) >> 3u;  indirect_args[4]  = 1u;         indirect_args[5]  = total_gemv;
            indirect_args[6]  = (a.inter + 63u) >> 6u;  indirect_args[7]  = max_mtiles; indirect_args[8]  = total_nax;
            indirect_args[9]  = (a.hidden + 63u) >> 6u; indirect_args[10] = max_mtiles; indirect_args[11] = total_nax;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint my_off = sg_off_tot[sgid] + off_in_sg;
    expert_offsets[tid] = my_off;
    atomic_store_explicit(&write_pos[tid], my_off, memory_order_relaxed);
    if (is_gemv != 0u) {
        active_gemv_ids[sg_gemv_tot[sgid] + gemv_in_sg] = tid;
    } else if (is_nax != 0u) {
        active_nax_ids[sg_nax_tot[sgid] + nax_in_sg] = tid;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = tid; s < total_slots; s += 256u) {
        const uint e = use_tg_cache ? uint(tg_topk_ids[s]) : uint(topk_ids[s]);
        if (e < 256u) {
            const uint dst = atomic_fetch_add_explicit(&write_pos[e], 1u, memory_order_relaxed);
            sorted_tok_slot[dst] = hm_encode_tok_slot(s, top_k);
            sorted_weights[dst] = use_tg_cache ? tg_topk_weights[s] : topk_weights[s];
        }
    }
}

// ----------------------------------------------------------------------------
// 1C. Multi-TG Parallel MoE Router Softmax + Top-K (for M > 32 Prefill!)
//     Grid: ((M + 7) / 8, 1, 1), TG: (256, 1, 1) (8 simdgroups -> m = tgid * 8 + sgid)
//     Exact FP32 softmax + top-K (K = min(a.top_k, 8)) + L1 BF16 renorm, 0-ULP match with 1B!
// ----------------------------------------------------------------------------
kernel void hm_moe_topk_softmax_parallel(
    const device float* router_logits [[buffer(0)]],
    device ushort* topk_ids [[buffer(1)]],
    device float* topk_weights [[buffer(2)]],
    constant MoeSortArgs& a [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint m = tgid * 8u + sgid;
    if (m >= a.M) return;

    const uint K = min(a.top_k, 8u);
    if (K == 0u) return;

    const device float* lg = router_logits + size_t(m) * size_t(a.num_experts);
    float vals[8];
    float local_max = -INFINITY;
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        uint e = lane + i * 32u;
        float v = (e < a.num_experts) ? lg[e] : -INFINITY;
        vals[i] = v;
        local_max = fmax(local_max, v);
    }
    const float global_max = simd_max(local_max);

    float local_sum = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        uint e = lane + i * 32u;
        float p = (e < a.num_experts) ? exp(vals[i] - global_max) : 0.0f;
        vals[i] = p;
        local_sum += p;
    }
    const float total_p = simd_sum(local_sum);
    const float inv_sum = (total_p > 0.0f) ? (1.0f / total_p) : 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) vals[i] *= inv_sum;

    const uint max_e = min(a.num_experts, 256u);
    ushort chosen_id[8];
    float chosen_w[8];
    float w_sum = 0.0f;

    for (uint r = 0u; r < K; ++r) {
        float lmax = -1.0f;
        uint le = 9999u;
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            uint e = lane + i * 32u;
            if (e < max_e && (vals[i] > lmax || (vals[i] == lmax && e < le))) {
                lmax = vals[i];
                le = e;
            }
        }
        float gmax = simd_max(lmax);
        uint cand_e = (lmax == gmax) ? le : 9999u;
        uint win_e = simd_min(cand_e);
        if (win_e >= max_e) {
            win_e = (max_e > 0u) ? (r % max_e) : 0u;
            gmax = 0.0f;
        }
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            if (lane + i * 32u == win_e) vals[i] = -2.0f;
        }
        if (lane == 0u) {
            chosen_id[r] = ushort(win_e);
            chosen_w[r] = gmax;
            w_sum += gmax;
        }
    }

    if (lane == 0u) {
        const float inv_w = (w_sum > 0.0f) ? (1.0f / w_sum) : 1.0f;
        const size_t base = size_t(m) * size_t(K);
        if (K == 8u) {
            float rw[8];
            #pragma unroll
            for (uint r = 0u; r < 8u; ++r) {
                rw[r] = float(bfloat(chosen_w[r] * inv_w));
            }
            device ushort4* id4 = (device ushort4*)(topk_ids + base);
            id4[0] = ushort4(chosen_id[0], chosen_id[1], chosen_id[2], chosen_id[3]);
            id4[1] = ushort4(chosen_id[4], chosen_id[5], chosen_id[6], chosen_id[7]);
            device float4* w4 = (device float4*)(topk_weights + base);
            w4[0] = float4(rw[0], rw[1], rw[2], rw[3]);
            w4[1] = float4(rw[4], rw[5], rw[6], rw[7]);
        } else {
            for (uint r = 0u; r < K; ++r) {
                topk_ids[base + r] = chosen_id[r];
                topk_weights[base + r] = float(bfloat(chosen_w[r] * inv_w));
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 1D. Single-TG Histogram + Prefix Sum + GEMV/NAX Partition + Scatter from Top-K
//     Paired with hm_moe_topk_softmax_parallel for M > 32 Prefill!
//     Grid: (1, 1, 1), TG: (256, 1, 1) — exact match with hm_moe_topk8_dedup_sort!
// ----------------------------------------------------------------------------
kernel void hm_moe_dedup_scatter_from_topk(
    const device ushort* topk_ids [[buffer(0)]],
    const device float* topk_weights [[buffer(1)]],
    device uint* expert_offsets [[buffer(2)]],
    device uint* sorted_tok_slot [[buffer(3)]],
    device float* sorted_weights [[buffer(4)]],
    device uint* active_gemv_ids [[buffer(5)]],
    device uint* active_nax_ids [[buffer(6)]],
    device uint* indirect_args [[buffer(7)]],
    constant MoeSortArgs& a [[buffer(8)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup atomic_uint counts[256];
    threadgroup atomic_uint write_pos[256];
    threadgroup uint sg_off_tot[8];
    threadgroup uint sg_gemv_tot[8];
    threadgroup uint sg_nax_tot[8];
    threadgroup uint sg_nax_max[8];

    const uint K = min(a.top_k, 8u);
    const uint total_slots = a.M * K;

    if (tid < 256u) {
        atomic_store_explicit(&counts[tid], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = tid; s < total_slots; s += 256u) {
        const uint e = uint(topk_ids[s]);
        if (e < 256u) {
            atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Parallel 256-thread 2-level simdgroup exclusive prefix sum + active expert compaction + indirect args
    const uint c = atomic_load_explicit(&counts[tid], memory_order_relaxed);
    const uint is_gemv = (c > 0u && c < a.nax_thresh) ? 1u : 0u;
    const uint is_nax  = (c > 0u && c >= a.nax_thresh) ? 1u : 0u;
    const uint nax_c   = (is_nax != 0u) ? c : 0u;

    const uint off_in_sg  = simd_prefix_exclusive_sum(c);
    const uint gemv_in_sg = simd_prefix_exclusive_sum(is_gemv);
    const uint nax_in_sg  = simd_prefix_exclusive_sum(is_nax);
    const uint sg_max_v   = simd_max(nax_c);

    if (lane == 31u) {
        sg_off_tot[sgid]  = off_in_sg + c;
        sg_gemv_tot[sgid] = gemv_in_sg + is_gemv;
        sg_nax_tot[sgid]  = nax_in_sg + is_nax;
        sg_nax_max[sgid]  = sg_max_v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgid == 0u) {
        const uint v_off  = (lane < 8u) ? sg_off_tot[lane]  : 0u;
        const uint v_gemv = (lane < 8u) ? sg_gemv_tot[lane] : 0u;
        const uint v_nax  = (lane < 8u) ? sg_nax_tot[lane]  : 0u;
        const uint v_max  = (lane < 8u) ? sg_nax_max[lane]  : 0u;

        const uint p_off  = simd_prefix_exclusive_sum(v_off);
        const uint p_gemv = simd_prefix_exclusive_sum(v_gemv);
        const uint p_nax  = simd_prefix_exclusive_sum(v_nax);
        const uint g_max  = simd_max(v_max);

        if (lane < 8u) {
            sg_off_tot[lane]  = p_off;
            sg_gemv_tot[lane] = p_gemv;
            sg_nax_tot[lane]  = p_nax;
        }
        if (lane == 7u) {
            const uint total_acc  = p_off + v_off;
            const uint total_gemv = p_gemv + v_gemv;
            const uint total_nax  = p_nax + v_nax;
            expert_offsets[256] = total_acc;
            const uint bm = (a.nax_bm == 16u) ? 16u : 64u;
            const uint max_mtiles = (bm == 16u) ? ((g_max + 15u) >> 4u) : ((g_max + 63u) >> 6u);
            indirect_args[0]  = (a.inter + 3u) >> 2u;   indirect_args[1]  = 1u;         indirect_args[2]  = total_gemv;
            indirect_args[3]  = (a.hidden + 7u) >> 3u;  indirect_args[4]  = 1u;         indirect_args[5]  = total_gemv;
            indirect_args[6]  = (a.inter + 63u) >> 6u;  indirect_args[7]  = max_mtiles; indirect_args[8]  = total_nax;
            indirect_args[9]  = (a.hidden + 63u) >> 6u; indirect_args[10] = max_mtiles; indirect_args[11] = total_nax;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint my_off = sg_off_tot[sgid] + off_in_sg;
    expert_offsets[tid] = my_off;
    atomic_store_explicit(&write_pos[tid], my_off, memory_order_relaxed);
    if (is_gemv != 0u) {
        active_gemv_ids[sg_gemv_tot[sgid] + gemv_in_sg] = tid;
    } else if (is_nax != 0u) {
        active_nax_ids[sg_nax_tot[sgid] + nax_in_sg] = tid;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = tid; s < total_slots; s += 256u) {
        const uint e = uint(topk_ids[s]);
        if (e < 256u) {
            const uint dst = atomic_fetch_add_explicit(&write_pos[e], 1u, memory_order_relaxed);
            sorted_tok_slot[dst] = hm_encode_tok_slot(s, K);
            sorted_weights[dst] = topk_weights[s];
        }
    }
}

// ----------------------------------------------------------------------------
// 1. Legacy single-TG Router BF16 GEMV + FP32 Softmax + Top-8 (kept for reference)
//    Grid: (M, 1, 1), TG: (128, 1, 1) (4 simdgroups)
// ----------------------------------------------------------------------------
kernel void hm_moe_router_topk8(
    const device bfloat* X [[buffer(0)]],              // [M, 2048]
    const device bfloat* W_gate [[buffer(1)]],         // [256, 2048]
    const device bfloat* W_shared_gate [[buffer(2)]],  // [1, 2048] (optional)
    device ushort* topk_ids [[buffer(3)]],             // [M, 8]
    device float* topk_weights [[buffer(4)]],          // [M, 8]
    device float* shared_gate_out [[buffer(5)]],       // [M]
    constant MoeRouterArgs& a [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (tgid >= a.M) return;

    const device bfloat* x_tok = X + size_t(tgid) * size_t(a.hidden);
    threadgroup float logits[256];

    // 4 simdgroups compute 256 router logits (64 rows per simdgroup)
    for (uint e = sgid; e < a.num_experts; e += 4u) {
        const device bfloat* w_row = W_gate + size_t(e) * size_t(a.hidden);
        float acc = 0.0f;
        for (uint k = lane * 8u; k < a.hidden; k += 256u) {
            const uint4 xv = *(const device uint4*)(x_tok + k);
            const uint4 wv = *(const device uint4*)(w_row + k);
            const bfloat2 x0 = as_type<bfloat2>(xv.x), w0 = as_type<bfloat2>(wv.x);
            const bfloat2 x1 = as_type<bfloat2>(xv.y), w1 = as_type<bfloat2>(wv.y);
            const bfloat2 x2 = as_type<bfloat2>(xv.z), w2 = as_type<bfloat2>(wv.z);
            const bfloat2 x3 = as_type<bfloat2>(xv.w), w3 = as_type<bfloat2>(wv.w);
            acc = fma(float(x0.x), float(w0.x), fma(float(x0.y), float(w0.y), acc));
            acc = fma(float(x1.x), float(w1.x), fma(float(x1.y), float(w1.y), acc));
            acc = fma(float(x2.x), float(w2.x), fma(float(x2.y), float(w2.y), acc));
            acc = fma(float(x3.x), float(w3.x), fma(float(x3.y), float(w3.y), acc));
        }
        float sum = simd_sum(acc);
        if (lane == 0u) logits[e] = sum;
    }

    // Fused shared_expert_gate scalar dot product while x_tok is hot in L1!
    if (a.has_shared_gate != 0u && sgid == 0u) {
        float acc = 0.0f;
        for (uint k = lane * 8u; k < a.hidden; k += 256u) {
            const uint4 xv = *(const device uint4*)(x_tok + k);
            const uint4 wv = *(const device uint4*)(W_shared_gate + k);
            const bfloat2 x0 = as_type<bfloat2>(xv.x), w0 = as_type<bfloat2>(wv.x);
            const bfloat2 x1 = as_type<bfloat2>(xv.y), w1 = as_type<bfloat2>(wv.y);
            const bfloat2 x2 = as_type<bfloat2>(xv.z), w2 = as_type<bfloat2>(wv.z);
            const bfloat2 x3 = as_type<bfloat2>(xv.w), w3 = as_type<bfloat2>(wv.w);
            acc = fma(float(x0.x), float(w0.x), fma(float(x0.y), float(w0.y), acc));
            acc = fma(float(x1.x), float(w1.x), fma(float(x1.y), float(w1.y), acc));
            acc = fma(float(x2.x), float(w2.x), fma(float(x2.y), float(w2.y), acc));
            acc = fma(float(x3.x), float(w3.x), fma(float(x3.y), float(w3.y), acc));
        }
        float sg_dot = simd_sum(acc);
        if (lane == 0u) shared_gate_out[tgid] = hm_sigmoid(sg_dot);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Simdgroup 0 performs exact FP32 softmax + deterministic top-8 selection & renorm
    if (sgid == 0u) {
        // Each of 32 lanes owns 8 experts: lane + i*32
        float vals[8];
        float local_max = -INFINITY;
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            uint e = lane + i * 32u;
            float v = (e < a.num_experts) ? logits[e] : -INFINITY;
            vals[i] = v;
            local_max = fmax(local_max, v);
        }
        float global_max = simd_max(local_max);

        float local_sum = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            uint e = lane + i * 32u;
            float p = (e < a.num_experts) ? exp(vals[i] - global_max) : 0.0f;
            vals[i] = p;
            local_sum += p;
        }
        const float total_p = simd_sum(local_sum);
        const float inv_sum = (total_p > 0.0f) ? (1.0f / total_p) : 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) vals[i] *= inv_sum;

        const uint max_e = min(a.num_experts, 256u);
        ushort chosen_id[8];
        float chosen_w[8];
        float w_sum = 0.0f;

        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) {
            float lmax = -1.0f;
            uint le = 9999u;
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                uint e = lane + i * 32u;
                if (e < max_e && (vals[i] > lmax || (vals[i] == lmax && e < le))) {
                    lmax = vals[i];
                    le = e;
                }
            }
            float gmax = simd_max(lmax);
            uint cand_e = (lmax == gmax) ? le : 9999u;
            uint win_e = simd_min(cand_e);
            if (win_e >= max_e) {
                win_e = (max_e > 0u) ? (k % max_e) : 0u;
                gmax = 0.0f;
            }

            // Mask out the winning expert in its owning lane
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                if (lane + i * 32u == win_e) vals[i] = -2.0f;
            }
            if (lane == 0u) {
                chosen_id[k] = ushort(win_e);
                chosen_w[k] = gmax;
                w_sum += gmax;
            }
        }

        if (lane == 0u) {
            float inv_w = (w_sum > 0.0f) ? (1.0f / w_sum) : 1.0f;
            const size_t base = size_t(tgid) * 8u;
            #pragma unroll
            for (uint k = 0u; k < 8u; ++k) {
                topk_ids[base + k] = chosen_id[k];
                // Match Qwen4MoeTextTopKRouter: router_top_value = (w / sum).to(bfloat16)
                topk_weights[base + k] = float(bfloat(chosen_w[k] * inv_w));
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 2. Single-TG Expert Counting Sort, Deduplication & Indirect Dispatch Builder
//    Eliminates 100% of empty expert threadgroups via GPU indirect dispatch!
//    indirect_args[12] = 4 x MTLDispatchThreadgroupsIndirectArguments:
//      [0..2]  : gate_up GEMV  { inter/4,   1,             n_gemv }
//      [3..5]  : down    GEMV  { hidden/8,  1,             n_gemv }
//      [6..8]  : gate_up NAX   { inter/64,  max_nax_tiles, n_nax  }
//      [9..11] : down    NAX   { hidden/64, max_nax_tiles, n_nax  }
//    Grid: (1, 1, 1), TG: (256, 1, 1)
// ----------------------------------------------------------------------------
kernel void hm_moe_dedup_sort(
    const device ushort* topk_ids [[buffer(0)]],        // [M * 8]
    const device float* topk_weights [[buffer(1)]],     // [M * 8]
    device uint* expert_offsets [[buffer(2)]],          // [257]
    device uint* sorted_tok_slot [[buffer(3)]],         // [M * 8]
    device float* sorted_weights [[buffer(4)]],         // [M * 8]
    device uint* active_gemv_ids [[buffer(5)]],         // [256]
    device uint* active_nax_ids [[buffer(6)]],          // [256]
    device uint* indirect_args [[buffer(7)]],           // [12]
    constant MoeSortArgs& a [[buffer(8)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup atomic_uint counts[256];
    threadgroup atomic_uint write_pos[256];
    threadgroup uint sg_off_tot[8];
    threadgroup uint sg_gemv_tot[8];
    threadgroup uint sg_nax_tot[8];
    threadgroup uint sg_nax_max[8];

    const uint sgid = tid >> 5u;
    const uint lane = tid & 31u;
    const uint K = min(a.top_k, 8u);
    const uint total_slots = a.M * K;
    if (tid < 256u) {
        atomic_store_explicit(&counts[tid], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = tid; s < total_slots; s += 256u) {
        uint e = uint(topk_ids[s]);
        if (e < 256u) {
            atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Parallel 256-thread 2-level simdgroup exclusive prefix sum + compaction + indirect args
    const uint c = atomic_load_explicit(&counts[tid], memory_order_relaxed);
    const uint is_gemv = (c > 0u && c < a.nax_thresh) ? 1u : 0u;
    const uint is_nax  = (c > 0u && c >= a.nax_thresh) ? 1u : 0u;
    const uint nax_c   = (is_nax != 0u) ? c : 0u;

    const uint off_in_sg  = simd_prefix_exclusive_sum(c);
    const uint gemv_in_sg = simd_prefix_exclusive_sum(is_gemv);
    const uint nax_in_sg  = simd_prefix_exclusive_sum(is_nax);
    const uint sg_max_v   = simd_max(nax_c);

    if (lane == 31u) {
        sg_off_tot[sgid]  = off_in_sg + c;
        sg_gemv_tot[sgid] = gemv_in_sg + is_gemv;
        sg_nax_tot[sgid]  = nax_in_sg + is_nax;
        sg_nax_max[sgid]  = sg_max_v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgid == 0u) {
        const uint v_off  = (lane < 8u) ? sg_off_tot[lane]  : 0u;
        const uint v_gemv = (lane < 8u) ? sg_gemv_tot[lane] : 0u;
        const uint v_nax  = (lane < 8u) ? sg_nax_tot[lane]  : 0u;
        const uint v_max  = (lane < 8u) ? sg_nax_max[lane]  : 0u;

        const uint p_off  = simd_prefix_exclusive_sum(v_off);
        const uint p_gemv = simd_prefix_exclusive_sum(v_gemv);
        const uint p_nax  = simd_prefix_exclusive_sum(v_nax);
        const uint g_max  = simd_max(v_max);

        if (lane < 8u) {
            sg_off_tot[lane]  = p_off;
            sg_gemv_tot[lane] = p_gemv;
            sg_nax_tot[lane]  = p_nax;
        }
        if (lane == 7u) {
            const uint total_acc  = p_off + v_off;
            const uint total_gemv = p_gemv + v_gemv;
            const uint total_nax  = p_nax + v_nax;
            expert_offsets[256] = total_acc;
            const uint bm = (a.nax_bm == 16u) ? 16u : 64u;
            const uint max_mtiles = (bm == 16u) ? ((g_max + 15u) >> 4u) : ((g_max + 63u) >> 6u);
            indirect_args[0]  = (a.inter + 3u) >> 2u;   indirect_args[1]  = 1u;         indirect_args[2]  = total_gemv;
            indirect_args[3]  = (a.hidden + 7u) >> 3u;  indirect_args[4]  = 1u;         indirect_args[5]  = total_gemv;
            indirect_args[6]  = (a.inter + 63u) >> 6u;  indirect_args[7]  = max_mtiles; indirect_args[8]  = total_nax;
            indirect_args[9]  = (a.hidden + 63u) >> 6u; indirect_args[10] = max_mtiles; indirect_args[11] = total_nax;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint my_off = sg_off_tot[sgid] + off_in_sg;
    expert_offsets[tid] = my_off;
    atomic_store_explicit(&write_pos[tid], my_off, memory_order_relaxed);
    if (is_gemv != 0u) {
        active_gemv_ids[sg_gemv_tot[sgid] + gemv_in_sg] = tid;
    } else if (is_nax != 0u) {
        active_nax_ids[sg_nax_tot[sgid] + nax_in_sg] = tid;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = tid; s < total_slots; s += 256u) {
        uint e = uint(topk_ids[s]);
        if (e < 256u) {
            uint dst = atomic_fetch_add_explicit(&write_pos[e], 1u, memory_order_relaxed);
            sorted_tok_slot[dst] = hm_encode_tok_slot(s, K);
            sorted_weights[dst] = topk_weights[s];
        }
    }
}

// ----------------------------------------------------------------------------
// 3a. Fused gate+up+SiLU GEMV per Active Expert (v1 6b/8b + HMQ v2 Full 6b / Lite 4b)
//     Launched via indirect dispatch: Grid = (inter/4, 1, n_active_gemv) -> ZERO idle TGs!
//     Pure SSA registers (0 stack allocas!), pre-issued Gate & Up cold DRAM loads,
//     32-bit packed scale/bias load, 0-ULP bit-exact parity between cnt == 1 and cnt > 1!
// ----------------------------------------------------------------------------
template <int FMT>
static inline __attribute__((always_inline)) void moe_gate_up_silu_gemv_impl(
    const device bfloat* X,
    const device uint* W_q,
    const device uint* W_delta,
    const device HmScaleBias* W_sb,
    const device uint* expert_offsets,
    const device uint* sorted_tok_slot,
    const device uint* active_ids,
    device bfloat* mid_out,
    constant MoeExpertArgs& a,
    uint3 tgid,
    uint sgid,
    uint lane
) {
    const uint e = active_ids[tgid.z];
    const uint off = expert_offsets[e];
    const uint cnt = expert_offsets[e + 1u] - off;

    const uint r = tgid.x * 4u + sgid; // 0 .. inter-1
    if (r >= a.inter) return;

    const uint K = a.hidden;
    const uint n_grp = K >> 6u;
    constexpr uint kGrpU32 = (FMT == HM_MOE_FMT_A6_V1)   ? 12u
                           : (FMT == HM_MOE_FMT_A8_V1)   ? 16u
                           : (FMT == HM_MOE_FMT_LM3_G64) ? 6u
                           : (FMT == HM_MOE_FMT_LM2_G64) ? 4u : 8u;
    const uint row_stride_u32 = n_grp * kGrpU32;
    const uint delta_stride_u32 = n_grp * 4u;
    const size_t exp_rows = size_t(2u * a.inter);

    const size_t gate_row_idx = size_t(e) * exp_rows + size_t(r);
    const size_t up_row_idx   = gate_row_idx + size_t(a.inter);

    const device uint* wg_row = W_q + gate_row_idx * size_t(row_stride_u32);
    const device uint* wu_row = W_q + up_row_idx   * size_t(row_stride_u32);
    const device uint* dg_row = (FMT == HM_MOE_FMT_A6_PROG) ? (W_delta + gate_row_idx * size_t(delta_stride_u32)) : nullptr;
    const device uint* du_row = (FMT == HM_MOE_FMT_A6_PROG) ? (W_delta + up_row_idx   * size_t(delta_stride_u32)) : nullptr;
    const device uint* sbg_u32_row = (const device uint*)(W_sb + gate_row_idx * size_t(n_grp));
    const device uint* sbu_u32_row = (const device uint*)(W_sb + up_row_idx   * size_t(n_grp));
    const device ushort* sbg_bf16_row = (const device ushort*)W_sb + gate_row_idx * size_t(n_grp);
    const device ushort* sbu_bf16_row = (const device ushort*)W_sb + up_row_idx   * size_t(n_grp);

    const uint lane_in_grp = lane & 3u;

    // Fast path for cnt == 1:
    //   - Loads x0 + k0 ONCE (2x less L1 traffic)
    //   - Issues BOTH Gate and Up weight + scale/bias loads upfront before unpack+FMA (2x DRAM/L2 MLP!)
    //   - Pure SSA HmW16 (0 stack allocas!) -> 100% 0-ULP bit-exact with cnt > 1!
    if (cnt == 1u) {
        const uint tok0 = sorted_tok_slot[off] >> 3u;
        const device bfloat* x0 = X + size_t(tok0) * size_t(K);
        float ga = 0.0f, ua = 0.0f;
        for (uint kbase = 0u; kbase < K; kbase += 512u) {
            const uint k0 = kbase + lane * 16u;
            if (k0 < K) {
                const uint g = k0 >> 6u;

                if constexpr (FMT == HM_MOE_FMT_LM3_G64) {
                    const device uint* grp_g = wg_row + g * 6u;
                    const device uint* grp_u = wu_row + g * 6u;
                    const uint lo_g = grp_g[lane_in_grp];
                    const ushort hi_g = ((const device ushort*)(grp_g + 4u))[lane_in_grp];
                    const uint lo_u = grp_u[lane_in_grp];
                    const ushort hi_u = ((const device ushort*)(grp_u + 4u))[lane_in_grp];
                    const float sc_g = hm_bf16_u16_to_f32(sbg_bf16_row[g]);
                    const float sc_u = hm_bf16_u16_to_f32(sbu_bf16_row[g]);
                    const uint4 x_lo = *(const device uint4*)(x0 + k0);
                    const uint4 x_hi = *(const device uint4*)(x0 + k0 + 8u);
                    ga += hm_dot_bf16_16_w16(x_lo, x_hi, hm_unpack_lm3_16_w16(lo_g, hi_g, sc_g));
                    ua += hm_dot_bf16_16_w16(x_lo, x_hi, hm_unpack_lm3_16_w16(lo_u, hi_u, sc_u));
                } else if constexpr (FMT == HM_MOE_FMT_LM2_G64) {
                    const uint lo_g = (wg_row + g * 4u)[lane_in_grp];
                    const uint lo_u = (wu_row + g * 4u)[lane_in_grp];
                    const float sc_g = hm_bf16_u16_to_f32(sbg_bf16_row[g]);
                    const float sc_u = hm_bf16_u16_to_f32(sbu_bf16_row[g]);
                    const uint4 x_lo = *(const device uint4*)(x0 + k0);
                    const uint4 x_hi = *(const device uint4*)(x0 + k0 + 8u);
                    ga += hm_dot_bf16_16_w16(x_lo, x_hi, hm_unpack_lm2_16_w16(lo_g, sc_g));
                    ua += hm_dot_bf16_16_w16(x_lo, x_hi, hm_unpack_lm2_16_w16(lo_u, sc_u));
                } else if constexpr (FMT == HM_MOE_FMT_A6_V1) {
                    const uint sbg_u32 = sbg_u32_row[g];
                    const uint sbu_u32 = sbu_u32_row[g];
                    const device uint* grp_g = wg_row + g * 12u;
                    const device uint* grp_u = wu_row + g * 12u;
                    const uint2 lo_g = *(const device uint2*)(grp_g + lane_in_grp * 2u);
                    const uint  hi_g = grp_g[8u + lane_in_grp];
                    const uint2 lo_u = *(const device uint2*)(grp_u + lane_in_grp * 2u);
                    const uint  hi_u = grp_u[8u + lane_in_grp];
                    const uint4 x_lo = *(const device uint4*)(x0 + k0);
                    const uint4 x_hi = *(const device uint4*)(x0 + k0 + 8u);

                    const float2 sbg = hm_unpack_sb_u32(sbg_u32);
                    const HmW16 wg = hm_unpack_affine6_16_w16(lo_g, hi_g, sbg.x, sbg.y);
                    ga += hm_dot_bf16_16_w16(x_lo, x_hi, wg);

                    const float2 sbu = hm_unpack_sb_u32(sbu_u32);
                    const HmW16 wu = hm_unpack_affine6_16_w16(lo_u, hi_u, sbu.x, sbu.y);
                    ua += hm_dot_bf16_16_w16(x_lo, x_hi, wu);
                } else if constexpr (FMT == HM_MOE_FMT_A8_V1) {
                    const uint sbg_u32 = sbg_u32_row[g];
                    const uint sbu_u32 = sbu_u32_row[g];
                    const uint4 raw_g = ((const device uint4*)(wg_row + g * 16u))[lane_in_grp];
                    const uint4 raw_u = ((const device uint4*)(wu_row + g * 16u))[lane_in_grp];
                    const uint4 x_lo = *(const device uint4*)(x0 + k0);
                    const uint4 x_hi = *(const device uint4*)(x0 + k0 + 8u);

                    const float2 sbg = hm_unpack_sb_u32(sbg_u32);
                    const HmW16 wg = hm_unpack_affine8_16_w16(raw_g, sbg.x, sbg.y);
                    ga += hm_dot_bf16_16_w16(x_lo, x_hi, wg);

                    const float2 sbu = hm_unpack_sb_u32(sbu_u32);
                    const HmW16 wu = hm_unpack_affine8_16_w16(raw_u, sbu.x, sbu.y);
                    ua += hm_dot_bf16_16_w16(x_lo, x_hi, wu);
                } else if constexpr (FMT == HM_MOE_FMT_A6_PROG) {
                    const uint sbg_u32 = sbg_u32_row[g];
                    const uint sbu_u32 = sbu_u32_row[g];
                    const uint2 bg = *(const device uint2*)(wg_row + g * 8u + lane_in_grp * 2u);
                    const uint  dg = (dg_row + g * 4u)[lane_in_grp];
                    const uint2 bu = *(const device uint2*)(wu_row + g * 8u + lane_in_grp * 2u);
                    const uint  du = (du_row + g * 4u)[lane_in_grp];
                    const uint4 x_lo = *(const device uint4*)(x0 + k0);
                    const uint4 x_hi = *(const device uint4*)(x0 + k0 + 8u);

                    const float2 sbg = hm_unpack_sb_u32(sbg_u32);
                    const HmW16 wg = hm_unpack_affine6_prog_16_w16(bg, dg, sbg.x, sbg.y);
                    ga += hm_dot_bf16_16_w16(x_lo, x_hi, wg);

                    const float2 sbu = hm_unpack_sb_u32(sbu_u32);
                    const HmW16 wu = hm_unpack_affine6_prog_16_w16(bu, du, sbu.x, sbu.y);
                    ua += hm_dot_bf16_16_w16(x_lo, x_hi, wu);
                } else {
                    const uint sbg_u32 = sbg_u32_row[g];
                    const uint sbu_u32 = sbu_u32_row[g];
                    // HM_MOE_FMT_A4_PROG: Lite 4-bit base-only (ZERO W_delta reads!)
                    const uint2 bg = *(const device uint2*)(wg_row + g * 8u + lane_in_grp * 2u);
                    const uint2 bu = *(const device uint2*)(wu_row + g * 8u + lane_in_grp * 2u);
                    const uint4 x_lo = *(const device uint4*)(x0 + k0);
                    const uint4 x_hi = *(const device uint4*)(x0 + k0 + 8u);

                    const float2 sbg = hm_unpack_sb_u32(sbg_u32);
                    const HmW16 wg = hm_unpack_affine4_prog_16_w16(bg, 4.0f * sbg.x, fma(1.5f, sbg.x, sbg.y));
                    ga += hm_dot_bf16_16_w16(x_lo, x_hi, wg);

                    const float2 sbu = hm_unpack_sb_u32(sbu_u32);
                    const HmW16 wu = hm_unpack_affine4_prog_16_w16(bu, 4.0f * sbu.x, fma(1.5f, sbu.x, sbu.y));
                    ua += hm_dot_bf16_16_w16(x_lo, x_hi, wu);
                }
            }
        }
        const float gv = simd_sum(ga);
        const float uv = simd_sum(ua);
        if (lane == 0u) mid_out[size_t(off) * size_t(a.inter) + size_t(r)] = bfloat(hm_silu(gv) * uv);
        return;
    }

    for (uint t0 = 0u; t0 < cnt; t0 += 4u) {
        const uint ntok = min(4u, cnt - t0);
        const device bfloat* x0 = X + size_t(sorted_tok_slot[off + t0] >> 3u) * size_t(K);
        const device bfloat* x1 = (ntok > 1u) ? (X + size_t(sorted_tok_slot[off + t0 + 1u] >> 3u) * size_t(K)) : x0;
        const device bfloat* x2 = (ntok > 2u) ? (X + size_t(sorted_tok_slot[off + t0 + 2u] >> 3u) * size_t(K)) : x0;
        const device bfloat* x3 = (ntok > 3u) ? (X + size_t(sorted_tok_slot[off + t0 + 3u] >> 3u) * size_t(K)) : x0;

        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
        float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;

        for (uint kbase = 0u; kbase < K; kbase += 512u) {
            const uint k0 = kbase + lane * 16u;
            if (k0 < K) {
                const uint g = k0 >> 6u;

                if constexpr (FMT == HM_MOE_FMT_LM3_G64) {
                    const device uint* grp_g = wg_row + g * 6u;
                    const device uint* grp_u = wu_row + g * 6u;
                    const HmW16 wg = hm_unpack_lm3_16_w16(
                        grp_g[lane_in_grp], ((const device ushort*)(grp_g + 4u))[lane_in_grp],
                        hm_bf16_u16_to_f32(sbg_bf16_row[g]));
                    g0 += hm_dot_bf16_16_ptr(x0 + k0, wg);
                    if (ntok > 1u) g1 += hm_dot_bf16_16_ptr(x1 + k0, wg);
                    if (ntok > 2u) g2 += hm_dot_bf16_16_ptr(x2 + k0, wg);
                    if (ntok > 3u) g3 += hm_dot_bf16_16_ptr(x3 + k0, wg);

                    const HmW16 wu = hm_unpack_lm3_16_w16(
                        grp_u[lane_in_grp], ((const device ushort*)(grp_u + 4u))[lane_in_grp],
                        hm_bf16_u16_to_f32(sbu_bf16_row[g]));
                    u0 += hm_dot_bf16_16_ptr(x0 + k0, wu);
                    if (ntok > 1u) u1 += hm_dot_bf16_16_ptr(x1 + k0, wu);
                    if (ntok > 2u) u2 += hm_dot_bf16_16_ptr(x2 + k0, wu);
                    if (ntok > 3u) u3 += hm_dot_bf16_16_ptr(x3 + k0, wu);
                } else if constexpr (FMT == HM_MOE_FMT_LM2_G64) {
                    const HmW16 wg = hm_unpack_lm2_16_w16(
                        (wg_row + g * 4u)[lane_in_grp], hm_bf16_u16_to_f32(sbg_bf16_row[g]));
                    g0 += hm_dot_bf16_16_ptr(x0 + k0, wg);
                    if (ntok > 1u) g1 += hm_dot_bf16_16_ptr(x1 + k0, wg);
                    if (ntok > 2u) g2 += hm_dot_bf16_16_ptr(x2 + k0, wg);
                    if (ntok > 3u) g3 += hm_dot_bf16_16_ptr(x3 + k0, wg);

                    const HmW16 wu = hm_unpack_lm2_16_w16(
                        (wu_row + g * 4u)[lane_in_grp], hm_bf16_u16_to_f32(sbu_bf16_row[g]));
                    u0 += hm_dot_bf16_16_ptr(x0 + k0, wu);
                    if (ntok > 1u) u1 += hm_dot_bf16_16_ptr(x1 + k0, wu);
                    if (ntok > 2u) u2 += hm_dot_bf16_16_ptr(x2 + k0, wu);
                    if (ntok > 3u) u3 += hm_dot_bf16_16_ptr(x3 + k0, wu);
                } else if constexpr (FMT == HM_MOE_FMT_A6_V1) {
                    const uint sbg_u32 = sbg_u32_row[g];
                    const uint sbu_u32 = sbu_u32_row[g];
                    const device uint* grp_g = wg_row + g * 12u;
                    const device uint* grp_u = wu_row + g * 12u;
                    const uint2 lo_g = *(const device uint2*)(grp_g + lane_in_grp * 2u);
                    const uint  hi_g = grp_g[8u + lane_in_grp];
                    const uint2 lo_u = *(const device uint2*)(grp_u + lane_in_grp * 2u);
                    const uint  hi_u = grp_u[8u + lane_in_grp];

                    const float2 sbg = hm_unpack_sb_u32(sbg_u32);
                    const HmW16 wg = hm_unpack_affine6_16_w16(lo_g, hi_g, sbg.x, sbg.y);
                    g0 += hm_dot_bf16_16_ptr(x0 + k0, wg);
                    if (ntok > 1u) g1 += hm_dot_bf16_16_ptr(x1 + k0, wg);
                    if (ntok > 2u) g2 += hm_dot_bf16_16_ptr(x2 + k0, wg);
                    if (ntok > 3u) g3 += hm_dot_bf16_16_ptr(x3 + k0, wg);

                    const float2 sbu = hm_unpack_sb_u32(sbu_u32);
                    const HmW16 wu = hm_unpack_affine6_16_w16(lo_u, hi_u, sbu.x, sbu.y);
                    u0 += hm_dot_bf16_16_ptr(x0 + k0, wu);
                    if (ntok > 1u) u1 += hm_dot_bf16_16_ptr(x1 + k0, wu);
                    if (ntok > 2u) u2 += hm_dot_bf16_16_ptr(x2 + k0, wu);
                    if (ntok > 3u) u3 += hm_dot_bf16_16_ptr(x3 + k0, wu);
                } else if constexpr (FMT == HM_MOE_FMT_A8_V1) {
                    const uint sbg_u32 = sbg_u32_row[g];
                    const uint sbu_u32 = sbu_u32_row[g];
                    const uint4 raw_g = ((const device uint4*)(wg_row + g * 16u))[lane_in_grp];
                    const uint4 raw_u = ((const device uint4*)(wu_row + g * 16u))[lane_in_grp];

                    const float2 sbg = hm_unpack_sb_u32(sbg_u32);
                    const HmW16 wg = hm_unpack_affine8_16_w16(raw_g, sbg.x, sbg.y);
                    g0 += hm_dot_bf16_16_ptr(x0 + k0, wg);
                    if (ntok > 1u) g1 += hm_dot_bf16_16_ptr(x1 + k0, wg);
                    if (ntok > 2u) g2 += hm_dot_bf16_16_ptr(x2 + k0, wg);
                    if (ntok > 3u) g3 += hm_dot_bf16_16_ptr(x3 + k0, wg);

                    const float2 sbu = hm_unpack_sb_u32(sbu_u32);
                    const HmW16 wu = hm_unpack_affine8_16_w16(raw_u, sbu.x, sbu.y);
                    u0 += hm_dot_bf16_16_ptr(x0 + k0, wu);
                    if (ntok > 1u) u1 += hm_dot_bf16_16_ptr(x1 + k0, wu);
                    if (ntok > 2u) u2 += hm_dot_bf16_16_ptr(x2 + k0, wu);
                    if (ntok > 3u) u3 += hm_dot_bf16_16_ptr(x3 + k0, wu);
                } else if constexpr (FMT == HM_MOE_FMT_A6_PROG) {
                    const uint sbg_u32 = sbg_u32_row[g];
                    const uint sbu_u32 = sbu_u32_row[g];
                    const uint2 bg = *(const device uint2*)(wg_row + g * 8u + lane_in_grp * 2u);
                    const uint  dg = (dg_row + g * 4u)[lane_in_grp];
                    const uint2 bu = *(const device uint2*)(wu_row + g * 8u + lane_in_grp * 2u);
                    const uint  du = (du_row + g * 4u)[lane_in_grp];

                    const float2 sbg = hm_unpack_sb_u32(sbg_u32);
                    const HmW16 wg = hm_unpack_affine6_prog_16_w16(bg, dg, sbg.x, sbg.y);
                    g0 += hm_dot_bf16_16_ptr(x0 + k0, wg);
                    if (ntok > 1u) g1 += hm_dot_bf16_16_ptr(x1 + k0, wg);
                    if (ntok > 2u) g2 += hm_dot_bf16_16_ptr(x2 + k0, wg);
                    if (ntok > 3u) g3 += hm_dot_bf16_16_ptr(x3 + k0, wg);

                    const float2 sbu = hm_unpack_sb_u32(sbu_u32);
                    const HmW16 wu = hm_unpack_affine6_prog_16_w16(bu, du, sbu.x, sbu.y);
                    u0 += hm_dot_bf16_16_ptr(x0 + k0, wu);
                    if (ntok > 1u) u1 += hm_dot_bf16_16_ptr(x1 + k0, wu);
                    if (ntok > 2u) u2 += hm_dot_bf16_16_ptr(x2 + k0, wu);
                    if (ntok > 3u) u3 += hm_dot_bf16_16_ptr(x3 + k0, wu);
                } else {
                    const uint sbg_u32 = sbg_u32_row[g];
                    const uint sbu_u32 = sbu_u32_row[g];
                    const uint2 bg = *(const device uint2*)(wg_row + g * 8u + lane_in_grp * 2u);
                    const uint2 bu = *(const device uint2*)(wu_row + g * 8u + lane_in_grp * 2u);

                    const float2 sbg = hm_unpack_sb_u32(sbg_u32);
                    const HmW16 wg = hm_unpack_affine4_prog_16_w16(bg, 4.0f * sbg.x, fma(1.5f, sbg.x, sbg.y));
                    g0 += hm_dot_bf16_16_ptr(x0 + k0, wg);
                    if (ntok > 1u) g1 += hm_dot_bf16_16_ptr(x1 + k0, wg);
                    if (ntok > 2u) g2 += hm_dot_bf16_16_ptr(x2 + k0, wg);
                    if (ntok > 3u) g3 += hm_dot_bf16_16_ptr(x3 + k0, wg);

                    const float2 sbu = hm_unpack_sb_u32(sbu_u32);
                    const HmW16 wu = hm_unpack_affine4_prog_16_w16(bu, 4.0f * sbu.x, fma(1.5f, sbu.x, sbu.y));
                    u0 += hm_dot_bf16_16_ptr(x0 + k0, wu);
                    if (ntok > 1u) u1 += hm_dot_bf16_16_ptr(x1 + k0, wu);
                    if (ntok > 2u) u2 += hm_dot_bf16_16_ptr(x2 + k0, wu);
                    if (ntok > 3u) u3 += hm_dot_bf16_16_ptr(x3 + k0, wu);
                }
            }
        }

        {
            const float gv = simd_sum(g0);
            const float uv = simd_sum(u0);
            if (lane == 0u) mid_out[size_t(off + t0) * size_t(a.inter) + size_t(r)] = bfloat(hm_silu(gv) * uv);
        }
        if (ntok > 1u) {
            const float gv = simd_sum(g1);
            const float uv = simd_sum(u1);
            if (lane == 0u) mid_out[size_t(off + t0 + 1u) * size_t(a.inter) + size_t(r)] = bfloat(hm_silu(gv) * uv);
        }
        if (ntok > 2u) {
            const float gv = simd_sum(g2);
            const float uv = simd_sum(u2);
            if (lane == 0u) mid_out[size_t(off + t0 + 2u) * size_t(a.inter) + size_t(r)] = bfloat(hm_silu(gv) * uv);
        }
        if (ntok > 3u) {
            const float gv = simd_sum(g3);
            const float uv = simd_sum(u3);
            if (lane == 0u) mid_out[size_t(off + t0 + 3u) * size_t(a.inter) + size_t(r)] = bfloat(hm_silu(gv) * uv);
        }
    }
}

kernel void hm_moe_gate_up_silu_affine6_gemv(
    const device bfloat* X [[buffer(0)]],
    const device uint* W_q [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    const device uint* expert_offsets [[buffer(3)]],
    const device uint* sorted_tok_slot [[buffer(4)]],
    const device uint* active_ids [[buffer(5)]],
    device bfloat* mid_out [[buffer(6)]],
    constant MoeExpertArgs& a [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    moe_gate_up_silu_gemv_impl<HM_MOE_FMT_A6_V1>(
        X, W_q, nullptr, W_sb, expert_offsets, sorted_tok_slot, active_ids, mid_out, a, tgid, sgid, lane);
}

kernel void hm_moe_gate_up_silu_affine8_gemv(
    const device bfloat* X [[buffer(0)]],
    const device uint* W_q [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    const device uint* expert_offsets [[buffer(3)]],
    const device uint* sorted_tok_slot [[buffer(4)]],
    const device uint* active_ids [[buffer(5)]],
    device bfloat* mid_out [[buffer(6)]],
    constant MoeExpertArgs& a [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    moe_gate_up_silu_gemv_impl<HM_MOE_FMT_A8_V1>(
        X, W_q, nullptr, W_sb, expert_offsets, sorted_tok_slot, active_ids, mid_out, a, tgid, sgid, lane);
}

// HMQ v2 Full 6-bit Progressive gate+up+SiLU GEMV (0-ULP bit-exact with hm_moe_gate_up_silu_affine6_gemv)
kernel void hm_moe_gate_up_silu_affine6_prog_gemv(
    const device bfloat* X [[buffer(0)]],
    const device uint* W_base [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    const device uint* expert_offsets [[buffer(3)]],
    const device uint* sorted_tok_slot [[buffer(4)]],
    const device uint* active_ids [[buffer(5)]],
    device bfloat* mid_out [[buffer(6)]],
    constant MoeExpertArgs& a [[buffer(7)]],
    const device uint* W_delta [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    moe_gate_up_silu_gemv_impl<HM_MOE_FMT_A6_PROG>(
        X, W_base, W_delta, W_sb, expert_offsets, sorted_tok_slot, active_ids, mid_out, a, tgid, sgid, lane);
}

// HMQ v2 Lite 4-bit Base-Only Progressive gate+up+SiLU GEMV (W_base-only, ZERO W_delta reads!)
kernel void hm_moe_gate_up_silu_affine4_prog_gemv(
    const device bfloat* X [[buffer(0)]],
    const device uint* W_base [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    const device uint* expert_offsets [[buffer(3)]],
    const device uint* sorted_tok_slot [[buffer(4)]],
    const device uint* active_ids [[buffer(5)]],
    device bfloat* mid_out [[buffer(6)]],
    constant MoeExpertArgs& a [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    moe_gate_up_silu_gemv_impl<HM_MOE_FMT_A4_PROG>(
        X, W_base, nullptr, W_sb, expert_offsets, sorted_tok_slot, active_ids, mid_out, a, tgid, sgid, lane);
}

kernel void hm_moe_gate_up_silu_lm3_gemv(
    const device bfloat* X [[buffer(0)]],
    const device uint* W_q [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    const device uint* expert_offsets [[buffer(3)]],
    const device uint* sorted_tok_slot [[buffer(4)]],
    const device uint* active_ids [[buffer(5)]],
    device bfloat* mid_out [[buffer(6)]],
    constant MoeExpertArgs& a [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    moe_gate_up_silu_gemv_impl<HM_MOE_FMT_LM3_G64>(
        X, W_q, nullptr, W_sb, expert_offsets, sorted_tok_slot, active_ids, mid_out, a, tgid, sgid, lane);
}

kernel void hm_moe_gate_up_silu_lm2_gemv(
    const device bfloat* X [[buffer(0)]],
    const device uint* W_q [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    const device uint* expert_offsets [[buffer(3)]],
    const device uint* sorted_tok_slot [[buffer(4)]],
    const device uint* active_ids [[buffer(5)]],
    device bfloat* mid_out [[buffer(6)]],
    constant MoeExpertArgs& a [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    moe_gate_up_silu_gemv_impl<HM_MOE_FMT_LM2_G64>(
        X, W_q, nullptr, W_sb, expert_offsets, sorted_tok_slot, active_ids, mid_out, a, tgid, sgid, lane);
}

// ----------------------------------------------------------------------------
// 3b. Fused gate+up+SiLU NAX int8 x int8 (122 TOPS) for Hot Experts (cnt >= nax_thresh)
//     Supports BM=64 and BM=16, both on-the-fly A quantization and pre-quantized X_i8!
//     All 128 threads cooperate on A load/quant, Gate unpack, AND Up unpack (zero idle threads!).
// ----------------------------------------------------------------------------

// Cooperative 2-threads-per-row unpack of 64 weights into B_smem[64, 64] using 128-bit uint4 I/O.
// half_idx == 0 -> weights 0..31, half_idx == 1 -> weights 32..63.
template <int FMT>
inline void hm_unpack_row_i8_half(
    const device uint* grp_u32,
    const device uint* delta_grp_u32,
    uint half_idx,
    threadgroup int8_t* dst32
) {
    threadgroup uint4* dst4 = (threadgroup uint4*)dst32;
    if constexpr (FMT == HM_MOE_FMT_A6_V1) {
        const uint4 lo4 = *(const device uint4*)(grp_u32 + half_idx * 4u);
        const uint hi_base = 8u + half_idx * 2u;
        const uint hi0 = grp_u32[hi_base + 0u];
        const uint hi1 = grp_u32[hi_base + 1u];

        const uint lo_arr[4] = { lo4.x, lo4.y, lo4.z, lo4.w };
        const uint hi_arr[4] = { hi0 & 0xFFFFu, hi0 >> 16u, hi1 & 0xFFFFu, hi1 >> 16u };

        uint out_w[8];
        #pragma unroll
        for (uint w = 0u; w < 4u; ++w) {
            const uint lo = lo_arr[w];
            const uint hi = hi_arr[w];
            const char4 c0 = char4(
                int8_t(int(((lo >>  0u) & 0xFu) | (((hi >>  0u) & 0x3u) << 4u)) - 32),
                int8_t(int(((lo >>  4u) & 0xFu) | (((hi >>  2u) & 0x3u) << 4u)) - 32),
                int8_t(int(((lo >>  8u) & 0xFu) | (((hi >>  4u) & 0x3u) << 4u)) - 32),
                int8_t(int(((lo >> 12u) & 0xFu) | (((hi >>  6u) & 0x3u) << 4u)) - 32));
            const char4 c1 = char4(
                int8_t(int(((lo >> 16u) & 0xFu) | (((hi >>  8u) & 0x3u) << 4u)) - 32),
                int8_t(int(((lo >> 20u) & 0xFu) | (((hi >> 10u) & 0x3u) << 4u)) - 32),
                int8_t(int(((lo >> 24u) & 0xFu) | (((hi >> 12u) & 0x3u) << 4u)) - 32),
                int8_t(int(((lo >> 28u) & 0xFu) | (((hi >> 14u) & 0x3u) << 4u)) - 32));
            out_w[w * 2u + 0u] = as_type<uint>(c0);
            out_w[w * 2u + 1u] = as_type<uint>(c1);
        }
        dst4[0] = uint4(out_w[0], out_w[1], out_w[2], out_w[3]);
        dst4[1] = uint4(out_w[4], out_w[5], out_w[6], out_w[7]);
    } else if constexpr (FMT == HM_MOE_FMT_A8_V1) {
        const device uint4* src4 = (const device uint4*)grp_u32 + half_idx * 2u;
        const uint4 mask = uint4(0x80808080u);
        dst4[0] = src4[0] ^ mask;
        dst4[1] = src4[1] ^ mask;
    } else if constexpr (FMT == HM_MOE_FMT_A6_PROG) {
        const uint4 hi4 = *(const device uint4*)(grp_u32 + half_idx * 4u);
        const uint2 lo2 = *(const device uint2*)(delta_grp_u32 + half_idx * 2u);

        const uint hi_arr[4] = { hi4.x, hi4.y, hi4.z, hi4.w };
        const uint lo_arr[4] = { lo2.x & 0xFFFFu, lo2.x >> 16u, lo2.y & 0xFFFFu, lo2.y >> 16u };

        uint out_w[8];
        #pragma unroll
        for (uint w = 0u; w < 4u; ++w) {
            const uint hi = hi_arr[w];
            const uint lo = lo_arr[w];
            const char4 c0 = char4(
                int8_t(int((((hi >>  0u) & 0xFu) << 2u) | ((lo >>  0u) & 0x3u)) - 32),
                int8_t(int((((hi >>  4u) & 0xFu) << 2u) | ((lo >>  2u) & 0x3u)) - 32),
                int8_t(int((((hi >>  8u) & 0xFu) << 2u) | ((lo >>  4u) & 0x3u)) - 32),
                int8_t(int((((hi >> 12u) & 0xFu) << 2u) | ((lo >>  6u) & 0x3u)) - 32));
            const char4 c1 = char4(
                int8_t(int((((hi >> 16u) & 0xFu) << 2u) | ((lo >>  8u) & 0x3u)) - 32),
                int8_t(int((((hi >> 20u) & 0xFu) << 2u) | ((lo >> 10u) & 0x3u)) - 32),
                int8_t(int((((hi >> 24u) & 0xFu) << 2u) | ((lo >> 12u) & 0x3u)) - 32),
                int8_t(int((((hi >> 28u) & 0xFu) << 2u) | ((lo >> 14u) & 0x3u)) - 32));
            out_w[w * 2u + 0u] = as_type<uint>(c0);
            out_w[w * 2u + 1u] = as_type<uint>(c1);
        }
        dst4[0] = uint4(out_w[0], out_w[1], out_w[2], out_w[3]);
        dst4[1] = uint4(out_w[4], out_w[5], out_w[6], out_w[7]);
    } else if constexpr (FMT == HM_MOE_FMT_LM3_G64) {
        const uint lo0 = grp_u32[half_idx * 2u + 0u];
        const uint lo1 = grp_u32[half_idx * 2u + 1u];
        const uint hi_pair = grp_u32[4u + half_idx];
        const uint lo_arr[2] = { lo0, lo1 };
        const uint hi_arr[2] = { hi_pair & 0xFFFFu, hi_pair >> 16u };
        uint out_w[8];
        #pragma unroll
        for (uint p = 0u; p < 2u; ++p) {
            const uint lo = lo_arr[p];
            const uint hi = hi_arr[p];
            #pragma unroll
            for (uint w = 0u; w < 4u; ++w) {
                const uint b = w * 4u;
                const char4 c = char4(
                    kHmLm3I8[((lo >> (2u * (b + 0u))) & 3u) | (((hi >> (b + 0u)) & 1u) << 2u)],
                    kHmLm3I8[((lo >> (2u * (b + 1u))) & 3u) | (((hi >> (b + 1u)) & 1u) << 2u)],
                    kHmLm3I8[((lo >> (2u * (b + 2u))) & 3u) | (((hi >> (b + 2u)) & 1u) << 2u)],
                    kHmLm3I8[((lo >> (2u * (b + 3u))) & 3u) | (((hi >> (b + 3u)) & 1u) << 2u)]
                );
                out_w[p * 4u + w] = as_type<uint>(c);
            }
        }
        dst4[0] = uint4(out_w[0], out_w[1], out_w[2], out_w[3]);
        dst4[1] = uint4(out_w[4], out_w[5], out_w[6], out_w[7]);
    } else if constexpr (FMT == HM_MOE_FMT_LM2_G64) {
        const uint lo_arr[2] = { grp_u32[half_idx * 2u + 0u], grp_u32[half_idx * 2u + 1u] };
        uint out_w[8];
        #pragma unroll
        for (uint p = 0u; p < 2u; ++p) {
            const uint lo = lo_arr[p];
            #pragma unroll
            for (uint w = 0u; w < 4u; ++w) {
                const uint b = w * 4u;
                const char4 c = char4(
                    kHmLm2I8[(lo >> (2u * (b + 0u))) & 3u],
                    kHmLm2I8[(lo >> (2u * (b + 1u))) & 3u],
                    kHmLm2I8[(lo >> (2u * (b + 2u))) & 3u],
                    kHmLm2I8[(lo >> (2u * (b + 3u))) & 3u]
                );
                out_w[p * 4u + w] = as_type<uint>(c);
            }
        }
        dst4[0] = uint4(out_w[0], out_w[1], out_w[2], out_w[3]);
        dst4[1] = uint4(out_w[4], out_w[5], out_w[6], out_w[7]);
    } else {
        // HM_MOE_FMT_A4_PROG: Lite 4-bit base-only (hi4 in [0..15] directly as int8_t, ZERO delta reads!)
        const uint4 hi4 = *(const device uint4*)(grp_u32 + half_idx * 4u);
        const uint2 p0 = hm_prog4_unpack_8_i8(hi4.x);
        const uint2 p1 = hm_prog4_unpack_8_i8(hi4.y);
        const uint2 p2 = hm_prog4_unpack_8_i8(hi4.z);
        const uint2 p3 = hm_prog4_unpack_8_i8(hi4.w);
        dst4[0] = uint4(p0.x, p0.y, p1.x, p1.y);
        dst4[1] = uint4(p2.x, p2.y, p3.x, p3.y);
    }
}

// All 128 threads load B_smem[64, 64] & precomputed sb_w[64] with OOB guard:
//   - v1 6b / prog6: sb_w = { scale, 32*scale + bias }    (q_i8 = q - 32)
//   - v1 8b:         sb_w = { scale, 128*scale + bias }   (q_i8 = q - 128)
//   - lite 4b:       sb_w = { 4*scale, 1.5*scale + bias } (q_i8 = hi4 in [0..15], zero offset = 0!)
//   - rht lm3 / lm2: sb_w = { scale * max_c / 127, 0 }    (q_i8 = symmetric Lloyd-Max i8, bias = 0!)
template <int FMT>
inline void hm_load_b_tile_i8(
    const device uint* W_q,
    const device uint* W_delta,
    const device HmScaleBias* W_sb,
    size_t base_row,
    uint n0,
    uint n_limit,
    uint g,
    uint n_grp,
    uint row_stride_u32,
    uint delta_stride_u32,
    threadgroup int8_t* B_smem,
    threadgroup float2* sb_w,
    uint tid
) {
    constexpr uint BK = 64u;
    constexpr uint kGrpU32 = (FMT == HM_MOE_FMT_A6_V1)   ? 12u
                           : (FMT == HM_MOE_FMT_A8_V1)   ? 16u
                           : (FMT == HM_MOE_FMT_LM3_G64) ? 6u
                           : (FMT == HM_MOE_FMT_LM2_G64) ? 4u : 8u;
    const uint ln = tid >> 1u;       // 0..63
    const uint half_idx = tid & 1u;  // 0 or 1
    threadgroup int8_t* dst32 = B_smem + ln * BK + half_idx * 32u;
    if (n0 + ln < n_limit) {
        const size_t row_idx = base_row + size_t(n0 + ln);
        const device uint* grp = W_q + row_idx * size_t(row_stride_u32) + size_t(g) * kGrpU32;
        const device uint* d_grp = (FMT == HM_MOE_FMT_A6_PROG)
            ? (W_delta + row_idx * size_t(delta_stride_u32) + size_t(g) * 4u)
            : nullptr;
        hm_unpack_row_i8_half<FMT>(grp, d_grp, half_idx, dst32);
        if (half_idx == 0u) {
            if constexpr (FMT == HM_MOE_FMT_LM3_G64 || FMT == HM_MOE_FMT_LM2_G64) {
                const device ushort* sb_bf16 = (const device ushort*)W_sb;
                const float sc = hm_bf16_u16_to_f32(sb_bf16[row_idx * size_t(n_grp) + g]);
                constexpr float kMaxC = (FMT == HM_MOE_FMT_LM3_G64) ? 2.152226f : 1.510538f;
                sb_w[ln] = float2(sc * (kMaxC / 127.0f), 0.0f);
            } else {
                const float2 sb = hm_unpack_sb(W_sb[row_idx * size_t(n_grp) + g]);
                if constexpr (FMT == HM_MOE_FMT_A4_PROG) {
                    sb_w[ln] = float2(4.0f * sb.x, fma(1.5f, sb.x, sb.y));
                } else {
                    constexpr float kZ = (FMT == HM_MOE_FMT_A8_V1) ? 128.0f : 32.0f;
                    sb_w[ln] = float2(sb.x, fma(kZ, sb.x, sb.y));
                }
            }
        }
    } else {
        threadgroup uint4* dst4 = (threadgroup uint4*)dst32;
        dst4[0] = uint4(0u);
        dst4[1] = uint4(0u);
        if (half_idx == 0u) sb_w[ln] = float2(0.0f);
    }
}

// All 128 threads cooperatively load & quantize BF16 activations into A_smem[BM, 64] + a_meta[BM].
// BM=64: 2 threads/row (32 elems/thread, 4x uint4 load, 2x uint4 store, 1 simd_shuffle_xor).
// BM=16: 8 threads/row ( 8 elems/thread, 1x uint4 load, 1x uint2 store, 3 simd_shuffle_xor).
template <int BM, bool USE_TOK_CACHE>
inline void hm_quantize_a_tile_bf16_to_i8(
    const device bfloat* src,
    const threadgroup uint* tok_cache,
    uint off,
    uint m0,
    uint cnt,
    uint K,
    uint k0,
    threadgroup int8_t* A_smem,
    threadgroup float2* a_meta,
    uint tid
) {
    constexpr uint BK = 64u;
    if constexpr (BM == 64) {
        const uint a_row = tid >> 1u;   // 0..63
        const uint a_half = tid & 1u;   // 0 or 1
        const bool a_valid = (m0 + a_row < cnt);
        float vals[32];
        float local_max = 0.0f;
        if (a_valid) {
            size_t src_row;
            if constexpr (USE_TOK_CACHE) {
                src_row = size_t(tok_cache[a_row]);
            } else {
                src_row = size_t(off + m0 + a_row);
            }
            const device uint4* xr4 = (const device uint4*)(src + src_row * size_t(K) + k0 + a_half * 32u);
            #pragma unroll
            for (uint v = 0u; v < 4u; ++v) {
                const uint4 u = xr4[v];
                const bfloat2 b0 = as_type<bfloat2>(u.x), b1 = as_type<bfloat2>(u.y);
                const bfloat2 b2 = as_type<bfloat2>(u.z), b3 = as_type<bfloat2>(u.w);
                const float f0 = float(b0.x), f1 = float(b0.y);
                const float f2 = float(b1.x), f3 = float(b1.y);
                const float f4 = float(b2.x), f5 = float(b2.y);
                const float f6 = float(b3.x), f7 = float(b3.y);
                vals[v * 8u + 0u] = f0; vals[v * 8u + 1u] = f1;
                vals[v * 8u + 2u] = f2; vals[v * 8u + 3u] = f3;
                vals[v * 8u + 4u] = f4; vals[v * 8u + 5u] = f5;
                vals[v * 8u + 6u] = f6; vals[v * 8u + 7u] = f7;
                local_max = fmax(local_max, fmax(fmax(fabs(f0), fabs(f1)), fmax(fabs(f2), fabs(f3))));
                local_max = fmax(local_max, fmax(fmax(fabs(f4), fabs(f5)), fmax(fabs(f6), fabs(f7))));
            }
        }
        const float amax = fmax(local_max, simd_shuffle_xor(local_max, ushort(1u)));
        const float sa = amax * (1.0f / 127.0f);
        const float inv_sa = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

        threadgroup uint4* a_dst4 = (threadgroup uint4*)(A_smem + a_row * BK) + a_half * 2u;
        int32_t half_sum = 0;
        if (a_valid) {
            uint out_w[8];
            #pragma unroll
            for (uint w = 0u; w < 8u; ++w) {
                const int32_t q0 = clamp(int32_t(rint(vals[w * 4u + 0u] * inv_sa)), -127, 127);
                const int32_t q1 = clamp(int32_t(rint(vals[w * 4u + 1u] * inv_sa)), -127, 127);
                const int32_t q2 = clamp(int32_t(rint(vals[w * 4u + 2u] * inv_sa)), -127, 127);
                const int32_t q3 = clamp(int32_t(rint(vals[w * 4u + 3u] * inv_sa)), -127, 127);
                half_sum += (q0 + q1) + (q2 + q3);
                out_w[w] = as_type<uint>(char4(int8_t(q0), int8_t(q1), int8_t(q2), int8_t(q3)));
            }
            a_dst4[0] = uint4(out_w[0], out_w[1], out_w[2], out_w[3]);
            a_dst4[1] = uint4(out_w[4], out_w[5], out_w[6], out_w[7]);
        } else {
            a_dst4[0] = uint4(0u);
            a_dst4[1] = uint4(0u);
        }
        const int32_t full_sum = half_sum + simd_shuffle_xor(half_sum, ushort(1u));
        if (a_half == 0u) {
            a_meta[a_row] = a_valid ? float2(sa, float(full_sum)) : float2(0.0f);
        }
    } else {
        // BM == 16: 8 consecutive lanes own 1 row (1 x uint4 = 8 bfloats per thread!)
        const uint a_row = tid >> 3u;    // 0..15
        const uint a_chunk = tid & 7u;   // 0..7
        const bool a_valid = (m0 + a_row < cnt);
        float vals[8];
        float local_max = 0.0f;
        if (a_valid) {
            size_t src_row;
            if constexpr (USE_TOK_CACHE) {
                src_row = size_t(tok_cache[a_row]);
            } else {
                src_row = size_t(off + m0 + a_row);
            }
            const uint4 u = ((const device uint4*)(src + src_row * size_t(K) + k0))[a_chunk];
            const bfloat2 b0 = as_type<bfloat2>(u.x), b1 = as_type<bfloat2>(u.y);
            const bfloat2 b2 = as_type<bfloat2>(u.z), b3 = as_type<bfloat2>(u.w);
            vals[0] = float(b0.x); vals[1] = float(b0.y);
            vals[2] = float(b1.x); vals[3] = float(b1.y);
            vals[4] = float(b2.x); vals[5] = float(b2.y);
            vals[6] = float(b3.x); vals[7] = float(b3.y);
            local_max = fmax(fmax(fmax(fabs(vals[0]), fabs(vals[1])), fmax(fabs(vals[2]), fabs(vals[3]))),
                             fmax(fmax(fabs(vals[4]), fabs(vals[5])), fmax(fabs(vals[6]), fabs(vals[7]))));
        }
        float amax = fmax(local_max, simd_shuffle_xor(local_max, ushort(1u)));
        amax = fmax(amax, simd_shuffle_xor(amax, ushort(2u)));
        amax = fmax(amax, simd_shuffle_xor(amax, ushort(4u)));
        const float sa = amax * (1.0f / 127.0f);
        const float inv_sa = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

        threadgroup uint2* a_dst2 = (threadgroup uint2*)(A_smem + a_row * BK);
        int32_t chunk_sum = 0;
        if (a_valid) {
            const int32_t q0 = clamp(int32_t(rint(vals[0] * inv_sa)), -127, 127);
            const int32_t q1 = clamp(int32_t(rint(vals[1] * inv_sa)), -127, 127);
            const int32_t q2 = clamp(int32_t(rint(vals[2] * inv_sa)), -127, 127);
            const int32_t q3 = clamp(int32_t(rint(vals[3] * inv_sa)), -127, 127);
            const int32_t q4 = clamp(int32_t(rint(vals[4] * inv_sa)), -127, 127);
            const int32_t q5 = clamp(int32_t(rint(vals[5] * inv_sa)), -127, 127);
            const int32_t q6 = clamp(int32_t(rint(vals[6] * inv_sa)), -127, 127);
            const int32_t q7 = clamp(int32_t(rint(vals[7] * inv_sa)), -127, 127);
            chunk_sum = ((q0 + q1) + (q2 + q3)) + ((q4 + q5) + (q6 + q7));
            a_dst2[a_chunk] = uint2(
                as_type<uint>(char4(int8_t(q0), int8_t(q1), int8_t(q2), int8_t(q3))),
                as_type<uint>(char4(int8_t(q4), int8_t(q5), int8_t(q6), int8_t(q7)))
            );
        } else {
            a_dst2[a_chunk] = uint2(0u);
        }
        int32_t full_sum = chunk_sum + simd_shuffle_xor(chunk_sum, ushort(1u));
        full_sum += simd_shuffle_xor(full_sum, ushort(2u));
        full_sum += simd_shuffle_xor(full_sum, ushort(4u));
        if (a_chunk == 0u) {
            a_meta[a_row] = a_valid ? float2(sa, float(full_sum)) : float2(0.0f);
        }
    }
}

// All 128 threads cooperatively gather pre-quantized X_i8 into A_smem[BM, 64] + a_meta[BM].
// Zero quantization math! Eliminates 8x redundant per-N-tile re-quantization of X!
template <int BM>
inline void hm_load_a_tile_preq_i8(
    const device int8_t* X_i8,
    const device float* S_a,
    const device float* Sum_a,
    const threadgroup uint* tok_cache,
    uint m0,
    uint cnt,
    uint K,
    uint g,
    uint n_grp,
    threadgroup int8_t* A_smem,
    threadgroup float2* a_meta,
    uint tid
) {
    constexpr uint BK = 64u;
    const uint k0 = g * BK;
    if constexpr (BM == 64) {
        const uint a_row = tid >> 1u;   // 0..63
        const uint a_half = tid & 1u;   // 0 or 1
        threadgroup uint4* a_dst4 = (threadgroup uint4*)(A_smem + a_row * BK) + a_half * 2u;
        if (m0 + a_row < cnt) {
            const uint tok = tok_cache[a_row];
            const device uint4* a_src4 = (const device uint4*)(X_i8 + size_t(tok) * size_t(K) + k0) + a_half * 2u;
            a_dst4[0] = a_src4[0];
            a_dst4[1] = a_src4[1];
            if (a_half == 0u) {
                const size_t gi = size_t(tok) * size_t(n_grp) + size_t(g);
                a_meta[a_row] = float2(S_a[gi], Sum_a[gi]);
            }
        } else {
            a_dst4[0] = uint4(0u);
            a_dst4[1] = uint4(0u);
            if (a_half == 0u) a_meta[a_row] = float2(0.0f);
        }
    } else {
        const uint a_row = tid >> 3u;    // 0..15
        const uint a_chunk = tid & 7u;   // 0..7
        threadgroup uint2* a_dst2 = (threadgroup uint2*)(A_smem + a_row * BK);
        if (m0 + a_row < cnt) {
            const uint tok = tok_cache[a_row];
            const device uint2* a_src2 = (const device uint2*)(X_i8 + size_t(tok) * size_t(K) + k0);
            a_dst2[a_chunk] = a_src2[a_chunk];
            if (a_chunk == 0u) {
                const size_t gi = size_t(tok) * size_t(n_grp) + size_t(g);
                a_meta[a_row] = float2(S_a[gi], Sum_a[gi]);
            }
        } else {
            a_dst2[a_chunk] = uint2(0u);
            if (a_chunk == 0u) a_meta[a_row] = float2(0.0f);
        }
    }
}

template <int BM>
struct MoeNaxSmem {
    uint4 A_u4[(BM * 64) / 16]; // guaranteed 16-byte aligned int8_t[BM * 64]
    uint4 B_u4[(64 * 64) / 16]; // guaranteed 16-byte aligned int8_t[64 * 64]
    float2 a_meta[BM];          // .x = s_a, .y = sum_a
    float2 sb_w[64];            // .x = scale, .y = kWeightZeroOffset * scale + bias
    uint slot_cache[BM];
    float rw_cache[BM];
};

template <int FMT, int BM, bool PREQ_X>
inline void moe_gate_up_silu_nax_i8_impl(
    const device bfloat* X_bf16,
    const device int8_t* X_i8,
    const device float* S_a_buf,
    const device float* Sum_a_buf,
    const device uint* W_q,
    const device uint* W_delta,
    const device HmScaleBias* W_sb,
    const device uint* expert_offsets,
    const device uint* sorted_tok_slot,
    const device uint* active_ids,
    device bfloat* mid_out,
    constant MoeExpertArgs& a,
    threadgroup MoeNaxSmem<BM>& sm,
    uint3 tgid,
    uint tid
) {
    constexpr int BN = 64;
    constexpr int BK = 64;

    const uint e = active_ids[tgid.z];
    const uint off = expert_offsets[e];
    const uint cnt = expert_offsets[e + 1u] - off;

    const uint m0 = tgid.y * uint(BM);
    if (m0 >= cnt) return;
    const uint n0 = tgid.x * uint(BN);
    if (n0 >= a.inter) return;

    const uint K = a.hidden;
    const uint n_grp = K >> 6u;
    constexpr uint kGrpU32 = (FMT == HM_MOE_FMT_A6_V1)   ? 12u
                           : (FMT == HM_MOE_FMT_A8_V1)   ? 16u
                           : (FMT == HM_MOE_FMT_LM3_G64) ? 6u
                           : (FMT == HM_MOE_FMT_LM2_G64) ? 4u : 8u;
    const uint row_stride_u32 = n_grp * kGrpU32;
    const uint delta_stride_u32 = n_grp * 4u;
    const size_t exp_base_row = size_t(e) * size_t(2u * a.inter);

    threadgroup int8_t* A_smem = (threadgroup int8_t*)sm.A_u4;
    threadgroup int8_t* B_smem = (threadgroup int8_t*)sm.B_u4;
    threadgroup float2* a_meta = sm.a_meta;
    threadgroup float2* sb_w = sm.sb_w;
    threadgroup uint* tok_cache = sm.slot_cache;

    if (tid < uint(BM)) {
        const uint pos = m0 + tid;
        tok_cache[tid] = (pos < cnt) ? (sorted_tok_slot[off + pos] >> 3u) : 0u;
    }

    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tA(A_smem, dextents<int32_t, 2>(BK, BM));
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tB(B_smem, dextents<int32_t, 2>(BK, BN));

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto dot_i32 = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), int32_t>();
    float acc_gate[64];
    float acc_up[64];
    #pragma unroll
    for (uint16_t i = 0; i < dot_i32.get_capacity(); ++i) {
        acc_gate[i] = 0.0f;
        acc_up[i] = 0.0f;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint g = 0u; g < n_grp; ++g) {
        const uint k0 = g * uint(BK);

        // 1. All 128 threads load/quantize A_smem + a_meta, then unpack Gate weights into B_smem
        if constexpr (PREQ_X) {
            hm_load_a_tile_preq_i8<BM>(X_i8, S_a_buf, Sum_a_buf, tok_cache, m0, cnt, K, g, n_grp, A_smem, a_meta, tid);
        } else {
            hm_quantize_a_tile_bf16_to_i8<BM, true>(X_bf16, tok_cache, off, m0, cnt, K, k0, A_smem, a_meta, tid);
        }
        hm_load_b_tile_i8<FMT>(W_q, W_delta, W_sb, exp_base_row, n0, a.inter, g, n_grp,
                               row_stride_u32, delta_stride_u32, B_smem, sb_w, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Pass 1: Gate matmul on 122-TOPS int8 NAX
        op.run(tA, tB, dot_i32);
        #pragma unroll
        for (uint16_t i = 0; i < dot_i32.get_capacity(); ++i) {
            if (dot_i32.is_valid_element(i)) {
                auto idx = dot_i32.get_multidimensional_index(i);
                const float2 sb = sb_w[uint(idx[0])];
                const float2 am = a_meta[uint(idx[1])];
                acc_gate[i] = fma(am.x, fma(float(dot_i32[i]), sb.x, am.y * sb.y), acc_gate[i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. All 128 threads cooperatively unpack Up weights into B_smem (A_smem stays hot in TG-SRAM!)
        hm_load_b_tile_i8<FMT>(W_q, W_delta, W_sb, exp_base_row + size_t(a.inter), n0, a.inter, g, n_grp,
                               row_stride_u32, delta_stride_u32, B_smem, sb_w, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Pass 2: Up matmul on 122-TOPS int8 NAX
        op.run(tA, tB, dot_i32);
        #pragma unroll
        for (uint16_t i = 0; i < dot_i32.get_capacity(); ++i) {
            if (dot_i32.is_valid_element(i)) {
                auto idx = dot_i32.get_multidimensional_index(i);
                const float2 sb = sb_w[uint(idx[0])];
                const float2 am = a_meta[uint(idx[1])];
                acc_up[i] = fma(am.x, fma(float(dot_i32[i]), sb.x, am.y * sb.y), acc_up[i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Epilogue: fused silu(gate) * up straight to mid_out
    #pragma unroll
    for (uint16_t i = 0; i < dot_i32.get_capacity(); ++i) {
        if (dot_i32.is_valid_element(i)) {
            auto idx = dot_i32.get_multidimensional_index(i);
            const uint ln = uint(idx[0]);
            const uint lm = uint(idx[1]);
            if (m0 + lm < cnt && n0 + ln < a.inter) {
                mid_out[size_t(off + m0 + lm) * size_t(a.inter) + size_t(n0 + ln)] =
                    bfloat(hm_silu(acc_gate[i]) * acc_up[i]);
            }
        }
    }
}

kernel void hm_moe_gate_up_silu_affine6_nax_i8(
    const device bfloat* X [[buffer(0)]],
    const device uint* W_q [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    const device uint* expert_offsets [[buffer(3)]],
    const device uint* sorted_tok_slot [[buffer(4)]],
    const device uint* active_ids [[buffer(5)]],
    device bfloat* mid_out [[buffer(6)]],
    constant MoeExpertArgs& a [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup MoeNaxSmem<64> sm;
    moe_gate_up_silu_nax_i8_impl<HM_MOE_FMT_A6_V1, 64, false>(
        X, nullptr, nullptr, nullptr, W_q, nullptr, W_sb, expert_offsets, sorted_tok_slot, active_ids, mid_out, a, sm, tgid, tid);
}

kernel void hm_moe_gate_up_silu_affine8_nax_i8(
    const device bfloat* X [[buffer(0)]],
    const device uint* W_q [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    const device uint* expert_offsets [[buffer(3)]],
    const device uint* sorted_tok_slot [[buffer(4)]],
    const device uint* active_ids [[buffer(5)]],
    device bfloat* mid_out [[buffer(6)]],
    constant MoeExpertArgs& a [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup MoeNaxSmem<64> sm;
    moe_gate_up_silu_nax_i8_impl<HM_MOE_FMT_A8_V1, 64, false>(
        X, nullptr, nullptr, nullptr, W_q, nullptr, W_sb, expert_offsets, sorted_tok_slot, active_ids, mid_out, a, sm, tgid, tid);
}

// Pre-quantized X_i8 NAX kernels (eliminate 8x redundant per-N-tile re-quantization of X!)
kernel void hm_moe_gate_up_silu_affine6_nax_i8_preq(
    const device int8_t* X_i8 [[buffer(0)]],
    const device uint* W_q [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    const device uint* expert_offsets [[buffer(3)]],
    const device uint* sorted_tok_slot [[buffer(4)]],
    const device uint* active_ids [[buffer(5)]],
    device bfloat* mid_out [[buffer(6)]],
    const device float* S_a [[buffer(7)]],
    const device float* Sum_a [[buffer(8)]],
    constant MoeExpertArgs& a [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup MoeNaxSmem<64> sm;
    moe_gate_up_silu_nax_i8_impl<HM_MOE_FMT_A6_V1, 64, true>(
        nullptr, X_i8, S_a, Sum_a, W_q, nullptr, W_sb, expert_offsets, sorted_tok_slot, active_ids, mid_out, a, sm, tgid, tid);
}

kernel void hm_moe_gate_up_silu_affine8_nax_i8_preq(
    const device int8_t* X_i8 [[buffer(0)]],
    const device uint* W_q [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    const device uint* expert_offsets [[buffer(3)]],
    const device uint* sorted_tok_slot [[buffer(4)]],
    const device uint* active_ids [[buffer(5)]],
    device bfloat* mid_out [[buffer(6)]],
    const device float* S_a [[buffer(7)]],
    const device float* Sum_a [[buffer(8)]],
    constant MoeExpertArgs& a [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup MoeNaxSmem<64> sm;
    moe_gate_up_silu_nax_i8_impl<HM_MOE_FMT_A8_V1, 64, true>(
        nullptr, X_i8, S_a, Sum_a, W_q, nullptr, W_sb, expert_offsets, sorted_tok_slot, active_ids, mid_out, a, sm, tgid, tid);
}

kernel void hm_moe_gate_up_silu_affine6_nax_i8_preq_m16(
    const device int8_t* X_i8 [[buffer(0)]],
    const device uint* W_q [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    const device uint* expert_offsets [[buffer(3)]],
    const device uint* sorted_tok_slot [[buffer(4)]],
    const device uint* active_ids [[buffer(5)]],
    device bfloat* mid_out [[buffer(6)]],
    const device float* S_a [[buffer(7)]],
    const device float* Sum_a [[buffer(8)]],
    constant MoeExpertArgs& a [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup MoeNaxSmem<16> sm;
    moe_gate_up_silu_nax_i8_impl<HM_MOE_FMT_A6_V1, 16, true>(
        nullptr, X_i8, S_a, Sum_a, W_q, nullptr, W_sb, expert_offsets, sorted_tok_slot, active_ids, mid_out, a, sm, tgid, tid);
}

kernel void hm_moe_gate_up_silu_affine8_nax_i8_preq_m16(
    const device int8_t* X_i8 [[buffer(0)]],
    const device uint* W_q [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    const device uint* expert_offsets [[buffer(3)]],
    const device uint* sorted_tok_slot [[buffer(4)]],
    const device uint* active_ids [[buffer(5)]],
    device bfloat* mid_out [[buffer(6)]],
    const device float* S_a [[buffer(7)]],
    const device float* Sum_a [[buffer(8)]],
    constant MoeExpertArgs& a [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup MoeNaxSmem<16> sm;
    moe_gate_up_silu_nax_i8_impl<HM_MOE_FMT_A8_V1, 16, true>(
        nullptr, X_i8, S_a, Sum_a, W_q, nullptr, W_sb, expert_offsets, sorted_tok_slot, active_ids, mid_out, a, sm, tgid, tid);
}

// HMQ v2 Full 6-bit Progressive Pre-quantized X_i8 NAX kernels (BM=64: 9.5 KiB, BM=16: 5.75 KiB TG-SRAM!)
kernel void hm_moe_gate_up_silu_affine6_prog_nax_i8_preq(
    const device int8_t* X_i8 [[buffer(0)]],
    const device uint* W_base [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    const device uint* expert_offsets [[buffer(3)]],
    const device uint* sorted_tok_slot [[buffer(4)]],
    const device uint* active_ids [[buffer(5)]],
    device bfloat* mid_out [[buffer(6)]],
    const device float* S_a [[buffer(7)]],
    const device float* Sum_a [[buffer(8)]],
    constant MoeExpertArgs& a [[buffer(9)]],
    const device uint* W_delta [[buffer(10)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup MoeNaxSmem<64> sm;
    moe_gate_up_silu_nax_i8_impl<HM_MOE_FMT_A6_PROG, 64, true>(
        nullptr, X_i8, S_a, Sum_a, W_base, W_delta, W_sb, expert_offsets, sorted_tok_slot, active_ids, mid_out, a, sm, tgid, tid);
}

kernel void hm_moe_gate_up_silu_affine6_prog_nax_i8_preq_m16(
    const device int8_t* X_i8 [[buffer(0)]],
    const device uint* W_base [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    const device uint* expert_offsets [[buffer(3)]],
    const device uint* sorted_tok_slot [[buffer(4)]],
    const device uint* active_ids [[buffer(5)]],
    device bfloat* mid_out [[buffer(6)]],
    const device float* S_a [[buffer(7)]],
    const device float* Sum_a [[buffer(8)]],
    constant MoeExpertArgs& a [[buffer(9)]],
    const device uint* W_delta [[buffer(10)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup MoeNaxSmem<16> sm;
    moe_gate_up_silu_nax_i8_impl<HM_MOE_FMT_A6_PROG, 16, true>(
        nullptr, X_i8, S_a, Sum_a, W_base, W_delta, W_sb, expert_offsets, sorted_tok_slot, active_ids, mid_out, a, sm, tgid, tid);
}

// HMQ v2 Lite 4-bit Base-Only Progressive Pre-quantized X_i8 NAX kernels (W_base-only, ZERO W_delta reads!)
kernel void hm_moe_gate_up_silu_affine4_prog_nax_i8_preq(
    const device int8_t* X_i8 [[buffer(0)]],
    const device uint* W_base [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    const device uint* expert_offsets [[buffer(3)]],
    const device uint* sorted_tok_slot [[buffer(4)]],
    const device uint* active_ids [[buffer(5)]],
    device bfloat* mid_out [[buffer(6)]],
    const device float* S_a [[buffer(7)]],
    const device float* Sum_a [[buffer(8)]],
    constant MoeExpertArgs& a [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup MoeNaxSmem<64> sm;
    moe_gate_up_silu_nax_i8_impl<HM_MOE_FMT_A4_PROG, 64, true>(
        nullptr, X_i8, S_a, Sum_a, W_base, nullptr, W_sb, expert_offsets, sorted_tok_slot, active_ids, mid_out, a, sm, tgid, tid);
}

kernel void hm_moe_gate_up_silu_affine4_prog_nax_i8_preq_m16(
    const device int8_t* X_i8 [[buffer(0)]],
    const device uint* W_base [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    const device uint* expert_offsets [[buffer(3)]],
    const device uint* sorted_tok_slot [[buffer(4)]],
    const device uint* active_ids [[buffer(5)]],
    device bfloat* mid_out [[buffer(6)]],
    const device float* S_a [[buffer(7)]],
    const device float* Sum_a [[buffer(8)]],
    constant MoeExpertArgs& a [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup MoeNaxSmem<16> sm;
    moe_gate_up_silu_nax_i8_impl<HM_MOE_FMT_A4_PROG, 16, true>(
        nullptr, X_i8, S_a, Sum_a, W_base, nullptr, W_sb, expert_offsets, sorted_tok_slot, active_ids, mid_out, a, sm, tgid, tid);
}

// Low-RAM RHT-64 + 3-bit / 2-bit Lloyd-Max Pre-quantized X_i8 NAX kernels (122 TOPS!)
kernel void hm_moe_gate_up_silu_lm3_nax_i8_preq(
    const device int8_t* X_i8 [[buffer(0)]],
    const device uint* W_q [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    const device uint* expert_offsets [[buffer(3)]],
    const device uint* sorted_tok_slot [[buffer(4)]],
    const device uint* active_ids [[buffer(5)]],
    device bfloat* mid_out [[buffer(6)]],
    const device float* S_a [[buffer(7)]],
    const device float* Sum_a [[buffer(8)]],
    constant MoeExpertArgs& a [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup MoeNaxSmem<64> sm;
    moe_gate_up_silu_nax_i8_impl<HM_MOE_FMT_LM3_G64, 64, true>(
        nullptr, X_i8, S_a, Sum_a, W_q, nullptr, W_sb, expert_offsets, sorted_tok_slot, active_ids, mid_out, a, sm, tgid, tid);
}

kernel void hm_moe_gate_up_silu_lm3_nax_i8_preq_m16(
    const device int8_t* X_i8 [[buffer(0)]],
    const device uint* W_q [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    const device uint* expert_offsets [[buffer(3)]],
    const device uint* sorted_tok_slot [[buffer(4)]],
    const device uint* active_ids [[buffer(5)]],
    device bfloat* mid_out [[buffer(6)]],
    const device float* S_a [[buffer(7)]],
    const device float* Sum_a [[buffer(8)]],
    constant MoeExpertArgs& a [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup MoeNaxSmem<16> sm;
    moe_gate_up_silu_nax_i8_impl<HM_MOE_FMT_LM3_G64, 16, true>(
        nullptr, X_i8, S_a, Sum_a, W_q, nullptr, W_sb, expert_offsets, sorted_tok_slot, active_ids, mid_out, a, sm, tgid, tid);
}

kernel void hm_moe_gate_up_silu_lm2_nax_i8_preq(
    const device int8_t* X_i8 [[buffer(0)]],
    const device uint* W_q [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    const device uint* expert_offsets [[buffer(3)]],
    const device uint* sorted_tok_slot [[buffer(4)]],
    const device uint* active_ids [[buffer(5)]],
    device bfloat* mid_out [[buffer(6)]],
    const device float* S_a [[buffer(7)]],
    const device float* Sum_a [[buffer(8)]],
    constant MoeExpertArgs& a [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup MoeNaxSmem<64> sm;
    moe_gate_up_silu_nax_i8_impl<HM_MOE_FMT_LM2_G64, 64, true>(
        nullptr, X_i8, S_a, Sum_a, W_q, nullptr, W_sb, expert_offsets, sorted_tok_slot, active_ids, mid_out, a, sm, tgid, tid);
}

kernel void hm_moe_gate_up_silu_lm2_nax_i8_preq_m16(
    const device int8_t* X_i8 [[buffer(0)]],
    const device uint* W_q [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    const device uint* expert_offsets [[buffer(3)]],
    const device uint* sorted_tok_slot [[buffer(4)]],
    const device uint* active_ids [[buffer(5)]],
    device bfloat* mid_out [[buffer(6)]],
    const device float* S_a [[buffer(7)]],
    const device float* Sum_a [[buffer(8)]],
    constant MoeExpertArgs& a [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup MoeNaxSmem<16> sm;
    moe_gate_up_silu_nax_i8_impl<HM_MOE_FMT_LM2_G64, 16, true>(
        nullptr, X_i8, S_a, Sum_a, W_q, nullptr, W_sb, expert_offsets, sorted_tok_slot, active_ids, mid_out, a, sm, tgid, tid);
}

// ----------------------------------------------------------------------------
// 4a. Expert down_proj * routing_weight GEMV (indirect dispatch: ZERO idle TGs!)
//     32-lane NR=2 rows/simdgroup, 8 rows / TG -> indirect_args[3] = (hidden + 7) / 8:
//       - Cuts TG grid 2x (4,096 -> 2,048 TGs at M=1)
//       - Loads mid_in ONCE across both rows (2x less L1 traffic)
//       - Issues row0 & row1 cold weight + scale/bias loads together (2x DRAM/L2 MLP!)
//       - Hardware single-cycle simd_sum(), 0 stack allocas, 100% 0-ULP bit-exact!
// ----------------------------------------------------------------------------
template <int FMT>
static inline __attribute__((always_inline)) void moe_down_gemv_impl(
    const device bfloat* mid_in,
    const device uint* W_q,
    const device uint* W_delta,
    const device HmScaleBias* W_sb,
    const device uint* expert_offsets,
    const device uint* sorted_tok_slot,
    const device float* sorted_weights,
    const device uint* active_ids,
    device bfloat* slot_out,
    constant MoeExpertArgs& a,
    uint3 tgid,
    uint sgid,
    uint lane
) {
    const uint e = active_ids[tgid.z];
    const uint off = expert_offsets[e];
    const uint cnt = expert_offsets[e + 1u] - off;

    const uint row0 = tgid.x * 8u + sgid * 2u;
    if (row0 >= a.hidden) return;
    const uint row1 = row0 + 1u;
    const bool r1_ok = (row1 < a.hidden);

    const uint K = a.inter;
    const uint n_grp = K >> 6u;
    constexpr uint kGrpU32 = (FMT == HM_MOE_FMT_A6_V1)   ? 12u
                           : (FMT == HM_MOE_FMT_A8_V1)   ? 16u
                           : (FMT == HM_MOE_FMT_LM3_G64) ? 6u
                           : (FMT == HM_MOE_FMT_LM2_G64) ? 4u : 8u;
    const uint row_stride_u32 = n_grp * kGrpU32;
    const uint delta_stride_u32 = n_grp * 4u;
    const size_t row0_idx = size_t(e) * size_t(a.hidden) + size_t(row0);
    const size_t row1_idx = row0_idx + 1u;

    const device uint* w0_row = W_q + row0_idx * size_t(row_stride_u32);
    const device uint* w1_row = W_q + row1_idx * size_t(row_stride_u32);
    const device uint* d0_row = (FMT == HM_MOE_FMT_A6_PROG) ? (W_delta + row0_idx * size_t(delta_stride_u32)) : nullptr;
    const device uint* d1_row = (FMT == HM_MOE_FMT_A6_PROG) ? (W_delta + row1_idx * size_t(delta_stride_u32)) : nullptr;
    const device uint* sb0_u32 = (const device uint*)(W_sb + row0_idx * size_t(n_grp));
    const device uint* sb1_u32 = (const device uint*)(W_sb + row1_idx * size_t(n_grp));
    const device ushort* sb0_bf16 = (const device ushort*)W_sb + row0_idx * size_t(n_grp);
    const device ushort* sb1_bf16 = (const device ushort*)W_sb + row1_idx * size_t(n_grp);
    const uint lane_in_grp = lane & 3u;

    if (cnt == 1u) {
        const device bfloat* x0 = mid_in + size_t(off) * size_t(K);
        float acc0 = 0.0f, acc1 = 0.0f;
        for (uint kbase = 0u; kbase < K; kbase += 512u) {
            const uint k0 = kbase + lane * 16u;
            if (k0 < K) {
                const uint g = k0 >> 6u;
                if constexpr (FMT == HM_MOE_FMT_LM3_G64) {
                    const device uint* g0 = w0_row + g * 6u;
                    const device uint* g1 = w1_row + g * 6u;
                    const uint lo0 = g0[lane_in_grp];
                    const ushort hi0 = ((const device ushort*)(g0 + 4u))[lane_in_grp];
                    const uint lo1 = r1_ok ? g1[lane_in_grp] : 0u;
                    const ushort hi1 = r1_ok ? ((const device ushort*)(g1 + 4u))[lane_in_grp] : ushort(0u);
                    const float sc0 = hm_bf16_u16_to_f32(sb0_bf16[g]);
                    const float sc1 = r1_ok ? hm_bf16_u16_to_f32(sb1_bf16[g]) : 0.0f;
                    const uint4 x_lo = *(const device uint4*)(x0 + k0);
                    const uint4 x_hi = *(const device uint4*)(x0 + k0 + 8u);
                    acc0 += hm_dot_bf16_16_w16(x_lo, x_hi, hm_unpack_lm3_16_w16(lo0, hi0, sc0));
                    if (r1_ok) acc1 += hm_dot_bf16_16_w16(x_lo, x_hi, hm_unpack_lm3_16_w16(lo1, hi1, sc1));
                } else if constexpr (FMT == HM_MOE_FMT_LM2_G64) {
                    const uint lo0 = (w0_row + g * 4u)[lane_in_grp];
                    const uint lo1 = r1_ok ? (w1_row + g * 4u)[lane_in_grp] : 0u;
                    const float sc0 = hm_bf16_u16_to_f32(sb0_bf16[g]);
                    const float sc1 = r1_ok ? hm_bf16_u16_to_f32(sb1_bf16[g]) : 0.0f;
                    const uint4 x_lo = *(const device uint4*)(x0 + k0);
                    const uint4 x_hi = *(const device uint4*)(x0 + k0 + 8u);
                    acc0 += hm_dot_bf16_16_w16(x_lo, x_hi, hm_unpack_lm2_16_w16(lo0, sc0));
                    if (r1_ok) acc1 += hm_dot_bf16_16_w16(x_lo, x_hi, hm_unpack_lm2_16_w16(lo1, sc1));
                } else if constexpr (FMT == HM_MOE_FMT_A6_V1) {
                    const uint s0 = sb0_u32[g];
                    const uint s1 = r1_ok ? sb1_u32[g] : 0u;
                    const device uint* g0 = w0_row + g * 12u;
                    const device uint* g1 = w1_row + g * 12u;
                    const uint2 lo0 = *(const device uint2*)(g0 + lane_in_grp * 2u);
                    const uint  hi0 = g0[8u + lane_in_grp];
                    const uint2 lo1 = r1_ok ? *(const device uint2*)(g1 + lane_in_grp * 2u) : uint2(0u);
                    const uint  hi1 = r1_ok ? g1[8u + lane_in_grp] : 0u;
                    const uint4 x_lo = *(const device uint4*)(x0 + k0);
                    const uint4 x_hi = *(const device uint4*)(x0 + k0 + 8u);

                    const float2 sb0 = hm_unpack_sb_u32(s0);
                    acc0 += hm_dot_bf16_16_w16(x_lo, x_hi, hm_unpack_affine6_16_w16(lo0, hi0, sb0.x, sb0.y));
                    if (r1_ok) {
                        const float2 sb1 = hm_unpack_sb_u32(s1);
                        acc1 += hm_dot_bf16_16_w16(x_lo, x_hi, hm_unpack_affine6_16_w16(lo1, hi1, sb1.x, sb1.y));
                    }
                } else if constexpr (FMT == HM_MOE_FMT_A8_V1) {
                    const uint s0 = sb0_u32[g];
                    const uint s1 = r1_ok ? sb1_u32[g] : 0u;
                    const uint4 r0 = ((const device uint4*)(w0_row + g * 16u))[lane_in_grp];
                    const uint4 r1 = r1_ok ? ((const device uint4*)(w1_row + g * 16u))[lane_in_grp] : uint4(0u);
                    const uint4 x_lo = *(const device uint4*)(x0 + k0);
                    const uint4 x_hi = *(const device uint4*)(x0 + k0 + 8u);

                    const float2 sb0 = hm_unpack_sb_u32(s0);
                    acc0 += hm_dot_bf16_16_w16(x_lo, x_hi, hm_unpack_affine8_16_w16(r0, sb0.x, sb0.y));
                    if (r1_ok) {
                        const float2 sb1 = hm_unpack_sb_u32(s1);
                        acc1 += hm_dot_bf16_16_w16(x_lo, x_hi, hm_unpack_affine8_16_w16(r1, sb1.x, sb1.y));
                    }
                } else if constexpr (FMT == HM_MOE_FMT_A6_PROG) {
                    const uint s0 = sb0_u32[g];
                    const uint s1 = r1_ok ? sb1_u32[g] : 0u;
                    const uint2 b0 = *(const device uint2*)(w0_row + g * 8u + lane_in_grp * 2u);
                    const uint  d0 = (d0_row + g * 4u)[lane_in_grp];
                    const uint2 b1 = r1_ok ? *(const device uint2*)(w1_row + g * 8u + lane_in_grp * 2u) : uint2(0u);
                    const uint  d1 = r1_ok ? (d1_row + g * 4u)[lane_in_grp] : 0u;
                    const uint4 x_lo = *(const device uint4*)(x0 + k0);
                    const uint4 x_hi = *(const device uint4*)(x0 + k0 + 8u);

                    const float2 sb0 = hm_unpack_sb_u32(s0);
                    acc0 += hm_dot_bf16_16_w16(x_lo, x_hi, hm_unpack_affine6_prog_16_w16(b0, d0, sb0.x, sb0.y));
                    if (r1_ok) {
                        const float2 sb1 = hm_unpack_sb_u32(s1);
                        acc1 += hm_dot_bf16_16_w16(x_lo, x_hi, hm_unpack_affine6_prog_16_w16(b1, d1, sb1.x, sb1.y));
                    }
                } else {
                    const uint s0 = sb0_u32[g];
                    const uint s1 = r1_ok ? sb1_u32[g] : 0u;
                    const uint2 b0 = *(const device uint2*)(w0_row + g * 8u + lane_in_grp * 2u);
                    const uint2 b1 = r1_ok ? *(const device uint2*)(w1_row + g * 8u + lane_in_grp * 2u) : uint2(0u);
                    const uint4 x_lo = *(const device uint4*)(x0 + k0);
                    const uint4 x_hi = *(const device uint4*)(x0 + k0 + 8u);

                    const float2 sb0 = hm_unpack_sb_u32(s0);
                    acc0 += hm_dot_bf16_16_w16(x_lo, x_hi,
                        hm_unpack_affine4_prog_16_w16(b0, 4.0f * sb0.x, fma(1.5f, sb0.x, sb0.y)));
                    if (r1_ok) {
                        const float2 sb1 = hm_unpack_sb_u32(s1);
                        acc1 += hm_dot_bf16_16_w16(x_lo, x_hi,
                            hm_unpack_affine4_prog_16_w16(b1, 4.0f * sb1.x, fma(1.5f, sb1.x, sb1.y)));
                    }
                }
            }
        }
        const float sum0 = simd_sum(acc0);
        const float sum1 = r1_ok ? simd_sum(acc1) : 0.0f;
        if (lane == 0u) {
            const uint orig_slot = sorted_tok_slot[off];
            const float rw = sorted_weights[off];
            const size_t base = size_t(orig_slot) * size_t(a.hidden);
            slot_out[base + size_t(row0)] = bfloat(sum0 * rw);
            if (r1_ok) slot_out[base + size_t(row1)] = bfloat(sum1 * rw);
        }
        return;
    }

    for (uint t0 = 0u; t0 < cnt; t0 += 4u) {
        const uint ntok = min(4u, cnt - t0);
        const device bfloat* x0 = mid_in + size_t(off + t0) * size_t(K);
        const device bfloat* x1 = x0 + size_t(K);
        const device bfloat* x2 = x1 + size_t(K);
        const device bfloat* x3 = x2 + size_t(K);
        float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
        float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;

        for (uint kbase = 0u; kbase < K; kbase += 512u) {
            const uint k0 = kbase + lane * 16u;
            if (k0 < K) {
                const uint g = k0 >> 6u;
                const uint4 x0_lo = *(const device uint4*)(x0 + k0);
                const uint4 x0_hi = *(const device uint4*)(x0 + k0 + 8u);
                const uint4 x1_lo = (ntok > 1u) ? *(const device uint4*)(x1 + k0) : uint4(0u);
                const uint4 x1_hi = (ntok > 1u) ? *(const device uint4*)(x1 + k0 + 8u) : uint4(0u);
                const uint4 x2_lo = (ntok > 2u) ? *(const device uint4*)(x2 + k0) : uint4(0u);
                const uint4 x2_hi = (ntok > 2u) ? *(const device uint4*)(x2 + k0 + 8u) : uint4(0u);
                const uint4 x3_lo = (ntok > 3u) ? *(const device uint4*)(x3 + k0) : uint4(0u);
                const uint4 x3_hi = (ntok > 3u) ? *(const device uint4*)(x3 + k0 + 8u) : uint4(0u);

                if constexpr (FMT == HM_MOE_FMT_LM3_G64) {
                    const device uint* g0 = w0_row + g * 6u;
                    const device uint* g1 = w1_row + g * 6u;
                    const HmW16 w0 = hm_unpack_lm3_16_w16(
                        g0[lane_in_grp], ((const device ushort*)(g0 + 4u))[lane_in_grp],
                        hm_bf16_u16_to_f32(sb0_bf16[g]));
                    a00 += hm_dot_bf16_16_w16(x0_lo, x0_hi, w0);
                    if (ntok > 1u) a01 += hm_dot_bf16_16_w16(x1_lo, x1_hi, w0);
                    if (ntok > 2u) a02 += hm_dot_bf16_16_w16(x2_lo, x2_hi, w0);
                    if (ntok > 3u) a03 += hm_dot_bf16_16_w16(x3_lo, x3_hi, w0);
                    if (r1_ok) {
                        const HmW16 w1 = hm_unpack_lm3_16_w16(
                            g1[lane_in_grp], ((const device ushort*)(g1 + 4u))[lane_in_grp],
                            hm_bf16_u16_to_f32(sb1_bf16[g]));
                        a10 += hm_dot_bf16_16_w16(x0_lo, x0_hi, w1);
                        if (ntok > 1u) a11 += hm_dot_bf16_16_w16(x1_lo, x1_hi, w1);
                        if (ntok > 2u) a12 += hm_dot_bf16_16_w16(x2_lo, x2_hi, w1);
                        if (ntok > 3u) a13 += hm_dot_bf16_16_w16(x3_lo, x3_hi, w1);
                    }
                } else if constexpr (FMT == HM_MOE_FMT_LM2_G64) {
                    const HmW16 w0 = hm_unpack_lm2_16_w16(
                        (w0_row + g * 4u)[lane_in_grp], hm_bf16_u16_to_f32(sb0_bf16[g]));
                    a00 += hm_dot_bf16_16_w16(x0_lo, x0_hi, w0);
                    if (ntok > 1u) a01 += hm_dot_bf16_16_w16(x1_lo, x1_hi, w0);
                    if (ntok > 2u) a02 += hm_dot_bf16_16_w16(x2_lo, x2_hi, w0);
                    if (ntok > 3u) a03 += hm_dot_bf16_16_w16(x3_lo, x3_hi, w0);
                    if (r1_ok) {
                        const HmW16 w1 = hm_unpack_lm2_16_w16(
                            (w1_row + g * 4u)[lane_in_grp], hm_bf16_u16_to_f32(sb1_bf16[g]));
                        a10 += hm_dot_bf16_16_w16(x0_lo, x0_hi, w1);
                        if (ntok > 1u) a11 += hm_dot_bf16_16_w16(x1_lo, x1_hi, w1);
                        if (ntok > 2u) a12 += hm_dot_bf16_16_w16(x2_lo, x2_hi, w1);
                        if (ntok > 3u) a13 += hm_dot_bf16_16_w16(x3_lo, x3_hi, w1);
                    }
                } else if constexpr (FMT == HM_MOE_FMT_A6_V1) {
                    const uint s0 = sb0_u32[g];
                    const uint s1 = r1_ok ? sb1_u32[g] : 0u;
                    const device uint* g0 = w0_row + g * 12u;
                    const device uint* g1 = w1_row + g * 12u;
                    const uint2 lo0 = *(const device uint2*)(g0 + lane_in_grp * 2u);
                    const uint  hi0 = g0[8u + lane_in_grp];
                    const uint2 lo1 = r1_ok ? *(const device uint2*)(g1 + lane_in_grp * 2u) : uint2(0u);
                    const uint  hi1 = r1_ok ? g1[8u + lane_in_grp] : 0u;

                    const float2 sb0 = hm_unpack_sb_u32(s0);
                    const HmW16 w0 = hm_unpack_affine6_16_w16(lo0, hi0, sb0.x, sb0.y);
                    a00 += hm_dot_bf16_16_w16(x0_lo, x0_hi, w0);
                    if (ntok > 1u) a01 += hm_dot_bf16_16_w16(x1_lo, x1_hi, w0);
                    if (ntok > 2u) a02 += hm_dot_bf16_16_w16(x2_lo, x2_hi, w0);
                    if (ntok > 3u) a03 += hm_dot_bf16_16_w16(x3_lo, x3_hi, w0);

                    if (r1_ok) {
                        const float2 sb1 = hm_unpack_sb_u32(s1);
                        const HmW16 w1 = hm_unpack_affine6_16_w16(lo1, hi1, sb1.x, sb1.y);
                        a10 += hm_dot_bf16_16_w16(x0_lo, x0_hi, w1);
                        if (ntok > 1u) a11 += hm_dot_bf16_16_w16(x1_lo, x1_hi, w1);
                        if (ntok > 2u) a12 += hm_dot_bf16_16_w16(x2_lo, x2_hi, w1);
                        if (ntok > 3u) a13 += hm_dot_bf16_16_w16(x3_lo, x3_hi, w1);
                    }
                } else if constexpr (FMT == HM_MOE_FMT_A8_V1) {
                    const uint s0 = sb0_u32[g];
                    const uint s1 = r1_ok ? sb1_u32[g] : 0u;
                    const uint4 r0 = ((const device uint4*)(w0_row + g * 16u))[lane_in_grp];
                    const uint4 r1 = r1_ok ? ((const device uint4*)(w1_row + g * 16u))[lane_in_grp] : uint4(0u);

                    const float2 sb0 = hm_unpack_sb_u32(s0);
                    const HmW16 w0 = hm_unpack_affine8_16_w16(r0, sb0.x, sb0.y);
                    a00 += hm_dot_bf16_16_w16(x0_lo, x0_hi, w0);
                    if (ntok > 1u) a01 += hm_dot_bf16_16_w16(x1_lo, x1_hi, w0);
                    if (ntok > 2u) a02 += hm_dot_bf16_16_w16(x2_lo, x2_hi, w0);
                    if (ntok > 3u) a03 += hm_dot_bf16_16_w16(x3_lo, x3_hi, w0);

                    if (r1_ok) {
                        const float2 sb1 = hm_unpack_sb_u32(s1);
                        const HmW16 w1 = hm_unpack_affine8_16_w16(r1, sb1.x, sb1.y);
                        a10 += hm_dot_bf16_16_w16(x0_lo, x0_hi, w1);
                        if (ntok > 1u) a11 += hm_dot_bf16_16_w16(x1_lo, x1_hi, w1);
                        if (ntok > 2u) a12 += hm_dot_bf16_16_w16(x2_lo, x2_hi, w1);
                        if (ntok > 3u) a13 += hm_dot_bf16_16_w16(x3_lo, x3_hi, w1);
                    }
                } else if constexpr (FMT == HM_MOE_FMT_A6_PROG) {
                    const uint s0 = sb0_u32[g];
                    const uint s1 = r1_ok ? sb1_u32[g] : 0u;
                    const uint2 b0 = *(const device uint2*)(w0_row + g * 8u + lane_in_grp * 2u);
                    const uint  d0 = (d0_row + g * 4u)[lane_in_grp];
                    const uint2 b1 = r1_ok ? *(const device uint2*)(w1_row + g * 8u + lane_in_grp * 2u) : uint2(0u);
                    const uint  d1 = r1_ok ? (d1_row + g * 4u)[lane_in_grp] : 0u;

                    const float2 sb0 = hm_unpack_sb_u32(s0);
                    const HmW16 w0 = hm_unpack_affine6_prog_16_w16(b0, d0, sb0.x, sb0.y);
                    a00 += hm_dot_bf16_16_w16(x0_lo, x0_hi, w0);
                    if (ntok > 1u) a01 += hm_dot_bf16_16_w16(x1_lo, x1_hi, w0);
                    if (ntok > 2u) a02 += hm_dot_bf16_16_w16(x2_lo, x2_hi, w0);
                    if (ntok > 3u) a03 += hm_dot_bf16_16_w16(x3_lo, x3_hi, w0);

                    if (r1_ok) {
                        const float2 sb1 = hm_unpack_sb_u32(s1);
                        const HmW16 w1 = hm_unpack_affine6_prog_16_w16(b1, d1, sb1.x, sb1.y);
                        a10 += hm_dot_bf16_16_w16(x0_lo, x0_hi, w1);
                        if (ntok > 1u) a11 += hm_dot_bf16_16_w16(x1_lo, x1_hi, w1);
                        if (ntok > 2u) a12 += hm_dot_bf16_16_w16(x2_lo, x2_hi, w1);
                        if (ntok > 3u) a13 += hm_dot_bf16_16_w16(x3_lo, x3_hi, w1);
                    }
                } else {
                    const uint s0 = sb0_u32[g];
                    const uint s1 = r1_ok ? sb1_u32[g] : 0u;
                    const uint2 b0 = *(const device uint2*)(w0_row + g * 8u + lane_in_grp * 2u);
                    const uint2 b1 = r1_ok ? *(const device uint2*)(w1_row + g * 8u + lane_in_grp * 2u) : uint2(0u);

                    const float2 sb0 = hm_unpack_sb_u32(s0);
                    const HmW16 w0 = hm_unpack_affine4_prog_16_w16(b0, 4.0f * sb0.x, fma(1.5f, sb0.x, sb0.y));
                    a00 += hm_dot_bf16_16_w16(x0_lo, x0_hi, w0);
                    if (ntok > 1u) a01 += hm_dot_bf16_16_w16(x1_lo, x1_hi, w0);
                    if (ntok > 2u) a02 += hm_dot_bf16_16_w16(x2_lo, x2_hi, w0);
                    if (ntok > 3u) a03 += hm_dot_bf16_16_w16(x3_lo, x3_hi, w0);

                    if (r1_ok) {
                        const float2 sb1 = hm_unpack_sb_u32(s1);
                        const HmW16 w1 = hm_unpack_affine4_prog_16_w16(b1, 4.0f * sb1.x, fma(1.5f, sb1.x, sb1.y));
                        a10 += hm_dot_bf16_16_w16(x0_lo, x0_hi, w1);
                        if (ntok > 1u) a11 += hm_dot_bf16_16_w16(x1_lo, x1_hi, w1);
                        if (ntok > 2u) a12 += hm_dot_bf16_16_w16(x2_lo, x2_hi, w1);
                        if (ntok > 3u) a13 += hm_dot_bf16_16_w16(x3_lo, x3_hi, w1);
                    }
                }
            }
        }

        {
            const float s0 = simd_sum(a00);
            const float s1 = r1_ok ? simd_sum(a10) : 0.0f;
            if (lane == 0u) {
                const size_t base = size_t(sorted_tok_slot[off + t0]) * size_t(a.hidden);
                const float rw = sorted_weights[off + t0];
                slot_out[base + size_t(row0)] = bfloat(s0 * rw);
                if (r1_ok) slot_out[base + size_t(row1)] = bfloat(s1 * rw);
            }
        }
        if (ntok > 1u) {
            const float s0 = simd_sum(a01);
            const float s1 = r1_ok ? simd_sum(a11) : 0.0f;
            if (lane == 0u) {
                const size_t base = size_t(sorted_tok_slot[off + t0 + 1u]) * size_t(a.hidden);
                const float rw = sorted_weights[off + t0 + 1u];
                slot_out[base + size_t(row0)] = bfloat(s0 * rw);
                if (r1_ok) slot_out[base + size_t(row1)] = bfloat(s1 * rw);
            }
        }
        if (ntok > 2u) {
            const float s0 = simd_sum(a02);
            const float s1 = r1_ok ? simd_sum(a12) : 0.0f;
            if (lane == 0u) {
                const size_t base = size_t(sorted_tok_slot[off + t0 + 2u]) * size_t(a.hidden);
                const float rw = sorted_weights[off + t0 + 2u];
                slot_out[base + size_t(row0)] = bfloat(s0 * rw);
                if (r1_ok) slot_out[base + size_t(row1)] = bfloat(s1 * rw);
            }
        }
        if (ntok > 3u) {
            const float s0 = simd_sum(a03);
            const float s1 = r1_ok ? simd_sum(a13) : 0.0f;
            if (lane == 0u) {
                const size_t base = size_t(sorted_tok_slot[off + t0 + 3u]) * size_t(a.hidden);
                const float rw = sorted_weights[off + t0 + 3u];
                slot_out[base + size_t(row0)] = bfloat(s0 * rw);
                if (r1_ok) slot_out[base + size_t(row1)] = bfloat(s1 * rw);
            }
        }
    }
}

kernel void hm_moe_down_affine6_gemv(
    const device bfloat* mid_in [[buffer(0)]],
    const device uint* W_q [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    const device uint* expert_offsets [[buffer(3)]],
    const device uint* sorted_tok_slot [[buffer(4)]],
    const device float* sorted_weights [[buffer(5)]],
    const device uint* active_ids [[buffer(6)]],
    device bfloat* slot_out [[buffer(7)]],
    constant MoeExpertArgs& a [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    moe_down_gemv_impl<HM_MOE_FMT_A6_V1>(
        mid_in, W_q, nullptr, W_sb, expert_offsets, sorted_tok_slot, sorted_weights, active_ids, slot_out, a, tgid, sgid, lane);
}

kernel void hm_moe_down_affine8_gemv(
    const device bfloat* mid_in [[buffer(0)]],
    const device uint* W_q [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    const device uint* expert_offsets [[buffer(3)]],
    const device uint* sorted_tok_slot [[buffer(4)]],
    const device float* sorted_weights [[buffer(5)]],
    const device uint* active_ids [[buffer(6)]],
    device bfloat* slot_out [[buffer(7)]],
    constant MoeExpertArgs& a [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    moe_down_gemv_impl<HM_MOE_FMT_A8_V1>(
        mid_in, W_q, nullptr, W_sb, expert_offsets, sorted_tok_slot, sorted_weights, active_ids, slot_out, a, tgid, sgid, lane);
}

// HMQ v2 Full 6-bit Progressive down_proj GEMV (0-ULP bit-exact with hm_moe_down_affine6_gemv)
kernel void hm_moe_down_affine6_prog_gemv(
    const device bfloat* mid_in [[buffer(0)]],
    const device uint* W_base [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    const device uint* expert_offsets [[buffer(3)]],
    const device uint* sorted_tok_slot [[buffer(4)]],
    const device float* sorted_weights [[buffer(5)]],
    const device uint* active_ids [[buffer(6)]],
    device bfloat* slot_out [[buffer(7)]],
    constant MoeExpertArgs& a [[buffer(8)]],
    const device uint* W_delta [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    moe_down_gemv_impl<HM_MOE_FMT_A6_PROG>(
        mid_in, W_base, W_delta, W_sb, expert_offsets, sorted_tok_slot, sorted_weights, active_ids, slot_out, a, tgid, sgid, lane);
}

// HMQ v2 Lite 4-bit Base-Only Progressive down_proj GEMV (W_base-only, ZERO W_delta reads!)
kernel void hm_moe_down_affine4_prog_gemv(
    const device bfloat* mid_in [[buffer(0)]],
    const device uint* W_base [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    const device uint* expert_offsets [[buffer(3)]],
    const device uint* sorted_tok_slot [[buffer(4)]],
    const device float* sorted_weights [[buffer(5)]],
    const device uint* active_ids [[buffer(6)]],
    device bfloat* slot_out [[buffer(7)]],
    constant MoeExpertArgs& a [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    moe_down_gemv_impl<HM_MOE_FMT_A4_PROG>(
        mid_in, W_base, nullptr, W_sb, expert_offsets, sorted_tok_slot, sorted_weights, active_ids, slot_out, a, tgid, sgid, lane);
}

kernel void hm_moe_down_lm3_gemv(
    const device bfloat* mid_in [[buffer(0)]],
    const device uint* W_q [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    const device uint* expert_offsets [[buffer(3)]],
    const device uint* sorted_tok_slot [[buffer(4)]],
    const device float* sorted_weights [[buffer(5)]],
    const device uint* active_ids [[buffer(6)]],
    device bfloat* slot_out [[buffer(7)]],
    constant MoeExpertArgs& a [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    moe_down_gemv_impl<HM_MOE_FMT_LM3_G64>(
        mid_in, W_q, nullptr, W_sb, expert_offsets, sorted_tok_slot, sorted_weights, active_ids, slot_out, a, tgid, sgid, lane);
}

kernel void hm_moe_down_lm2_gemv(
    const device bfloat* mid_in [[buffer(0)]],
    const device uint* W_q [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    const device uint* expert_offsets [[buffer(3)]],
    const device uint* sorted_tok_slot [[buffer(4)]],
    const device float* sorted_weights [[buffer(5)]],
    const device uint* active_ids [[buffer(6)]],
    device bfloat* slot_out [[buffer(7)]],
    constant MoeExpertArgs& a [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    moe_down_gemv_impl<HM_MOE_FMT_LM2_G64>(
        mid_in, W_q, nullptr, W_sb, expert_offsets, sorted_tok_slot, sorted_weights, active_ids, slot_out, a, tgid, sgid, lane);
}

// ----------------------------------------------------------------------------
// 4b. Expert down_proj * routing_weight NAX int8 x int8 (BM=64 and BM=16, indirect dispatch!)
// ----------------------------------------------------------------------------
template <int FMT, int BM>
inline void moe_down_nax_i8_impl(
    const device bfloat* mid_in,
    const device uint* W_q,
    const device uint* W_delta,
    const device HmScaleBias* W_sb,
    const device uint* expert_offsets,
    const device uint* sorted_tok_slot,
    const device float* sorted_weights,
    const device uint* active_ids,
    device bfloat* slot_out,
    constant MoeExpertArgs& a,
    threadgroup MoeNaxSmem<BM>& sm,
    uint3 tgid,
    uint tid
) {
    constexpr int BN = 64;
    constexpr int BK = 64;

    const uint e = active_ids[tgid.z];
    const uint off = expert_offsets[e];
    const uint cnt = expert_offsets[e + 1u] - off;

    const uint m0 = tgid.y * uint(BM);
    if (m0 >= cnt) return;
    const uint n0 = tgid.x * uint(BN);
    if (n0 >= a.hidden) return;

    const uint K = a.inter;
    const uint n_grp = K >> 6u;
    constexpr uint kGrpU32 = (FMT == HM_MOE_FMT_A6_V1)   ? 12u
                           : (FMT == HM_MOE_FMT_A8_V1)   ? 16u
                           : (FMT == HM_MOE_FMT_LM3_G64) ? 6u
                           : (FMT == HM_MOE_FMT_LM2_G64) ? 4u : 8u;
    const uint row_stride_u32 = n_grp * kGrpU32;
    const uint delta_stride_u32 = n_grp * 4u;
    const size_t exp_base_row = size_t(e) * size_t(a.hidden);

    threadgroup int8_t* A_smem = (threadgroup int8_t*)sm.A_u4;
    threadgroup int8_t* B_smem = (threadgroup int8_t*)sm.B_u4;
    threadgroup float2* a_meta = sm.a_meta;
    threadgroup float2* sb_w = sm.sb_w;
    threadgroup uint* orig_slot_cache = sm.slot_cache;
    threadgroup float* rw_cache = sm.rw_cache;

    if (tid < uint(BM)) {
        const uint pos = m0 + tid;
        if (pos < cnt) {
            orig_slot_cache[tid] = sorted_tok_slot[off + pos];
            rw_cache[tid] = sorted_weights[off + pos];
        } else {
            orig_slot_cache[tid] = 0u;
            rw_cache[tid] = 0.0f;
        }
    }

    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tA(A_smem, dextents<int32_t, 2>(BK, BM));
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tB(B_smem, dextents<int32_t, 2>(BK, BN));

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto dot_i32 = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), int32_t>();
    float acc_f32[64];
    #pragma unroll
    for (uint16_t i = 0; i < dot_i32.get_capacity(); ++i) acc_f32[i] = 0.0f;

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint g = 0u; g < n_grp; ++g) {
        const uint k0 = g * uint(BK);

        hm_quantize_a_tile_bf16_to_i8<BM, false>(mid_in, orig_slot_cache, off, m0, cnt, K, k0, A_smem, a_meta, tid);
        hm_load_b_tile_i8<FMT>(W_q, W_delta, W_sb, exp_base_row, n0, a.hidden, g, n_grp,
                               row_stride_u32, delta_stride_u32, B_smem, sb_w, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        op.run(tA, tB, dot_i32);

        #pragma unroll
        for (uint16_t i = 0; i < dot_i32.get_capacity(); ++i) {
            if (dot_i32.is_valid_element(i)) {
                auto idx = dot_i32.get_multidimensional_index(i);
                const float2 sb = sb_w[uint(idx[0])];
                const float2 am = a_meta[uint(idx[1])];
                acc_f32[i] = fma(am.x, fma(float(dot_i32[i]), sb.x, am.y * sb.y), acc_f32[i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint16_t i = 0; i < dot_i32.get_capacity(); ++i) {
        if (dot_i32.is_valid_element(i)) {
            auto idx = dot_i32.get_multidimensional_index(i);
            const uint ln = uint(idx[0]);
            const uint lm = uint(idx[1]);
            if (m0 + lm < cnt && n0 + ln < a.hidden) {
                const uint orig_slot = orig_slot_cache[lm];
                slot_out[size_t(orig_slot) * size_t(a.hidden) + size_t(n0 + ln)] =
                    bfloat(acc_f32[i] * rw_cache[lm]);
            }
        }
    }
}

kernel void hm_moe_down_affine6_nax_i8(
    const device bfloat* mid_in [[buffer(0)]],
    const device uint* W_q [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    const device uint* expert_offsets [[buffer(3)]],
    const device uint* sorted_tok_slot [[buffer(4)]],
    const device float* sorted_weights [[buffer(5)]],
    const device uint* active_ids [[buffer(6)]],
    device bfloat* slot_out [[buffer(7)]],
    constant MoeExpertArgs& a [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup MoeNaxSmem<64> sm;
    moe_down_nax_i8_impl<HM_MOE_FMT_A6_V1, 64>(
        mid_in, W_q, nullptr, W_sb, expert_offsets, sorted_tok_slot, sorted_weights, active_ids, slot_out, a, sm, tgid, tid);
}

kernel void hm_moe_down_affine8_nax_i8(
    const device bfloat* mid_in [[buffer(0)]],
    const device uint* W_q [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    const device uint* expert_offsets [[buffer(3)]],
    const device uint* sorted_tok_slot [[buffer(4)]],
    const device float* sorted_weights [[buffer(5)]],
    const device uint* active_ids [[buffer(6)]],
    device bfloat* slot_out [[buffer(7)]],
    constant MoeExpertArgs& a [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup MoeNaxSmem<64> sm;
    moe_down_nax_i8_impl<HM_MOE_FMT_A8_V1, 64>(
        mid_in, W_q, nullptr, W_sb, expert_offsets, sorted_tok_slot, sorted_weights, active_ids, slot_out, a, sm, tgid, tid);
}

kernel void hm_moe_down_affine6_nax_i8_m16(
    const device bfloat* mid_in [[buffer(0)]],
    const device uint* W_q [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    const device uint* expert_offsets [[buffer(3)]],
    const device uint* sorted_tok_slot [[buffer(4)]],
    const device float* sorted_weights [[buffer(5)]],
    const device uint* active_ids [[buffer(6)]],
    device bfloat* slot_out [[buffer(7)]],
    constant MoeExpertArgs& a [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup MoeNaxSmem<16> sm;
    moe_down_nax_i8_impl<HM_MOE_FMT_A6_V1, 16>(
        mid_in, W_q, nullptr, W_sb, expert_offsets, sorted_tok_slot, sorted_weights, active_ids, slot_out, a, sm, tgid, tid);
}

kernel void hm_moe_down_affine8_nax_i8_m16(
    const device bfloat* mid_in [[buffer(0)]],
    const device uint* W_q [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    const device uint* expert_offsets [[buffer(3)]],
    const device uint* sorted_tok_slot [[buffer(4)]],
    const device float* sorted_weights [[buffer(5)]],
    const device uint* active_ids [[buffer(6)]],
    device bfloat* slot_out [[buffer(7)]],
    constant MoeExpertArgs& a [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup MoeNaxSmem<16> sm;
    moe_down_nax_i8_impl<HM_MOE_FMT_A8_V1, 16>(
        mid_in, W_q, nullptr, W_sb, expert_offsets, sorted_tok_slot, sorted_weights, active_ids, slot_out, a, sm, tgid, tid);
}

// HMQ v2 Full 6-bit Progressive down_proj NAX i8 kernels (BM=64: 9.5 KiB, BM=16: 5.75 KiB TG-SRAM!)
kernel void hm_moe_down_affine6_prog_nax_i8(
    const device bfloat* mid_in [[buffer(0)]],
    const device uint* W_base [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    const device uint* expert_offsets [[buffer(3)]],
    const device uint* sorted_tok_slot [[buffer(4)]],
    const device float* sorted_weights [[buffer(5)]],
    const device uint* active_ids [[buffer(6)]],
    device bfloat* slot_out [[buffer(7)]],
    constant MoeExpertArgs& a [[buffer(8)]],
    const device uint* W_delta [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup MoeNaxSmem<64> sm;
    moe_down_nax_i8_impl<HM_MOE_FMT_A6_PROG, 64>(
        mid_in, W_base, W_delta, W_sb, expert_offsets, sorted_tok_slot, sorted_weights, active_ids, slot_out, a, sm, tgid, tid);
}

kernel void hm_moe_down_affine6_prog_nax_i8_m16(
    const device bfloat* mid_in [[buffer(0)]],
    const device uint* W_base [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    const device uint* expert_offsets [[buffer(3)]],
    const device uint* sorted_tok_slot [[buffer(4)]],
    const device float* sorted_weights [[buffer(5)]],
    const device uint* active_ids [[buffer(6)]],
    device bfloat* slot_out [[buffer(7)]],
    constant MoeExpertArgs& a [[buffer(8)]],
    const device uint* W_delta [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup MoeNaxSmem<16> sm;
    moe_down_nax_i8_impl<HM_MOE_FMT_A6_PROG, 16>(
        mid_in, W_base, W_delta, W_sb, expert_offsets, sorted_tok_slot, sorted_weights, active_ids, slot_out, a, sm, tgid, tid);
}

// HMQ v2 Lite 4-bit Base-Only Progressive down_proj NAX i8 kernels (W_base-only, ZERO W_delta reads!)
kernel void hm_moe_down_affine4_prog_nax_i8(
    const device bfloat* mid_in [[buffer(0)]],
    const device uint* W_base [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    const device uint* expert_offsets [[buffer(3)]],
    const device uint* sorted_tok_slot [[buffer(4)]],
    const device float* sorted_weights [[buffer(5)]],
    const device uint* active_ids [[buffer(6)]],
    device bfloat* slot_out [[buffer(7)]],
    constant MoeExpertArgs& a [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup MoeNaxSmem<64> sm;
    moe_down_nax_i8_impl<HM_MOE_FMT_A4_PROG, 64>(
        mid_in, W_base, nullptr, W_sb, expert_offsets, sorted_tok_slot, sorted_weights, active_ids, slot_out, a, sm, tgid, tid);
}

kernel void hm_moe_down_affine4_prog_nax_i8_m16(
    const device bfloat* mid_in [[buffer(0)]],
    const device uint* W_base [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    const device uint* expert_offsets [[buffer(3)]],
    const device uint* sorted_tok_slot [[buffer(4)]],
    const device float* sorted_weights [[buffer(5)]],
    const device uint* active_ids [[buffer(6)]],
    device bfloat* slot_out [[buffer(7)]],
    constant MoeExpertArgs& a [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup MoeNaxSmem<16> sm;
    moe_down_nax_i8_impl<HM_MOE_FMT_A4_PROG, 16>(
        mid_in, W_base, nullptr, W_sb, expert_offsets, sorted_tok_slot, sorted_weights, active_ids, slot_out, a, sm, tgid, tid);
}

kernel void hm_moe_down_lm3_nax_i8(
    const device bfloat* mid_in [[buffer(0)]],
    const device uint* W_q [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    const device uint* expert_offsets [[buffer(3)]],
    const device uint* sorted_tok_slot [[buffer(4)]],
    const device float* sorted_weights [[buffer(5)]],
    const device uint* active_ids [[buffer(6)]],
    device bfloat* slot_out [[buffer(7)]],
    constant MoeExpertArgs& a [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup MoeNaxSmem<64> sm;
    moe_down_nax_i8_impl<HM_MOE_FMT_LM3_G64, 64>(
        mid_in, W_q, nullptr, W_sb, expert_offsets, sorted_tok_slot, sorted_weights, active_ids, slot_out, a, sm, tgid, tid);
}

kernel void hm_moe_down_lm3_nax_i8_m16(
    const device bfloat* mid_in [[buffer(0)]],
    const device uint* W_q [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    const device uint* expert_offsets [[buffer(3)]],
    const device uint* sorted_tok_slot [[buffer(4)]],
    const device float* sorted_weights [[buffer(5)]],
    const device uint* active_ids [[buffer(6)]],
    device bfloat* slot_out [[buffer(7)]],
    constant MoeExpertArgs& a [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup MoeNaxSmem<16> sm;
    moe_down_nax_i8_impl<HM_MOE_FMT_LM3_G64, 16>(
        mid_in, W_q, nullptr, W_sb, expert_offsets, sorted_tok_slot, sorted_weights, active_ids, slot_out, a, sm, tgid, tid);
}

kernel void hm_moe_down_lm2_nax_i8(
    const device bfloat* mid_in [[buffer(0)]],
    const device uint* W_q [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    const device uint* expert_offsets [[buffer(3)]],
    const device uint* sorted_tok_slot [[buffer(4)]],
    const device float* sorted_weights [[buffer(5)]],
    const device uint* active_ids [[buffer(6)]],
    device bfloat* slot_out [[buffer(7)]],
    constant MoeExpertArgs& a [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup MoeNaxSmem<64> sm;
    moe_down_nax_i8_impl<HM_MOE_FMT_LM2_G64, 64>(
        mid_in, W_q, nullptr, W_sb, expert_offsets, sorted_tok_slot, sorted_weights, active_ids, slot_out, a, sm, tgid, tid);
}

kernel void hm_moe_down_lm2_nax_i8_m16(
    const device bfloat* mid_in [[buffer(0)]],
    const device uint* W_q [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    const device uint* expert_offsets [[buffer(3)]],
    const device uint* sorted_tok_slot [[buffer(4)]],
    const device float* sorted_weights [[buffer(5)]],
    const device uint* active_ids [[buffer(6)]],
    device bfloat* slot_out [[buffer(7)]],
    constant MoeExpertArgs& a [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup MoeNaxSmem<16> sm;
    moe_down_nax_i8_impl<HM_MOE_FMT_LM2_G64, 16>(
        mid_in, W_q, nullptr, W_sb, expert_offsets, sorted_tok_slot, sorted_weights, active_ids, slot_out, a, sm, tgid, tid);
}

// ----------------------------------------------------------------------------
// 5. Vectorized uint4 Deterministic Gather (k=0..min(top_k,8)-1) + Shared Expert Gate Add
//    Each thread processes 8 BF16 elements via 128-bit coalesced uint4 I/O!
//    slot_out is ALWAYS indexed at [(m * 8u + k) * hidden] (matching sorted_tok_slot = (m<<3)|r)
//    so configurable top_k in 1..8 works bit-exact for ALL M >= 1 with zero integer division!
//    Grid: ((hidden + 7) / 8, M, 1) threads (also backward-compatible if caller
//    dispatches hidden threads — extra threads exit immediately).
// ----------------------------------------------------------------------------
kernel void hm_moe_gather_add_shared(
    const device bfloat* slot_out [[buffer(0)]],      // [M * 8, hidden]
    const device bfloat* shared_out [[buffer(1)]],    // [M, hidden] (optional)
    const device float* shared_gate [[buffer(2)]],    // [M] (optional)
    device bfloat* Y [[buffer(3)]],                   // [M, hidden]
    constant MoeGatherArgs& a [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint vec_idx = gid.x;
    const uint m = gid.y;
    const uint d0 = vec_idx << 3u;
    if (d0 >= a.hidden || m >= a.M) return;

    const uint K = min(a.top_k, 8u);
    const size_t base = size_t(m) * 8ul;
    if (((a.hidden & 7u) == 0u) && (d0 + 8u <= a.hidden)) {
        const size_t stride_u4 = size_t(a.hidden >> 3u);
        const device uint4* slot_u4 = (const device uint4*)slot_out;

        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;

        if (K == 8u) {
            #pragma unroll
            for (uint k = 0u; k < 8u; ++k) {
                const uint4 v = slot_u4[(base + k) * stride_u4 + size_t(vec_idx)];
                const bfloat2 b0 = as_type<bfloat2>(v.x);
                const bfloat2 b1 = as_type<bfloat2>(v.y);
                const bfloat2 b2 = as_type<bfloat2>(v.z);
                const bfloat2 b3 = as_type<bfloat2>(v.w);
                s0 += float(b0.x); s1 += float(b0.y);
                s2 += float(b1.x); s3 += float(b1.y);
                s4 += float(b2.x); s5 += float(b2.y);
                s6 += float(b3.x); s7 += float(b3.y);
            }
        } else {
            for (uint k = 0u; k < K; ++k) {
                const uint4 v = slot_u4[(base + k) * stride_u4 + size_t(vec_idx)];
                const bfloat2 b0 = as_type<bfloat2>(v.x);
                const bfloat2 b1 = as_type<bfloat2>(v.y);
                const bfloat2 b2 = as_type<bfloat2>(v.z);
                const bfloat2 b3 = as_type<bfloat2>(v.w);
                s0 += float(b0.x); s1 += float(b0.y);
                s2 += float(b1.x); s3 += float(b1.y);
                s4 += float(b2.x); s5 += float(b2.y);
                s6 += float(b3.x); s7 += float(b3.y);
            }
        }

        if (a.add_shared != 0u) {
            const float sg = shared_gate[m];
            const uint4 sv = ((const device uint4*)shared_out)[size_t(m) * stride_u4 + size_t(vec_idx)];
            const bfloat2 b0 = as_type<bfloat2>(sv.x);
            const bfloat2 b1 = as_type<bfloat2>(sv.y);
            const bfloat2 b2 = as_type<bfloat2>(sv.z);
            const bfloat2 b3 = as_type<bfloat2>(sv.w);
            s0 = fma(sg, float(b0.x), s0); s1 = fma(sg, float(b0.y), s1);
            s2 = fma(sg, float(b1.x), s2); s3 = fma(sg, float(b1.y), s3);
            s4 = fma(sg, float(b2.x), s4); s5 = fma(sg, float(b2.y), s5);
            s6 = fma(sg, float(b3.x), s6); s7 = fma(sg, float(b3.y), s7);
        }

        device uint4* y_u4 = (device uint4*)Y;
        y_u4[size_t(m) * stride_u4 + size_t(vec_idx)] = uint4(
            as_type<uint>(bfloat2(bfloat(s0), bfloat(s1))),
            as_type<uint>(bfloat2(bfloat(s2), bfloat(s3))),
            as_type<uint>(bfloat2(bfloat(s4), bfloat(s5))),
            as_type<uint>(bfloat2(bfloat(s6), bfloat(s7)))
        );
    } else {
        const uint d_end = min(d0 + 8u, a.hidden);
        const float sg = (a.add_shared != 0u) ? shared_gate[m] : 0.0f;
        for (uint d = d0; d < d_end; ++d) {
            float sum = 0.0f;
            for (uint k = 0u; k < K; ++k) {
                sum += float(slot_out[(base + k) * size_t(a.hidden) + size_t(d)]);
            }
            if (a.add_shared != 0u) {
                sum = fma(sg, float(shared_out[size_t(m) * size_t(a.hidden) + size_t(d)]), sum);
            }
            Y[size_t(m) * size_t(a.hidden) + size_t(d)] = bfloat(sum);
        }
    }
}
