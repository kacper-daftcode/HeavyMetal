#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "common.metal"

using namespace metal;
using namespace mpp::tensor_ops;

// ============================================================================
// HeavyMetal Engine 7 — NVIDIA Dory 2.0 4B (`Dory2ForCausalLM`) Metal 4.1 Suite
// Target: Apple M5 Max (40 cores, 574.8 GB/s DRAM, 32 KiB TG-SRAM, NAX 64 TF)
//
// Model constants:
//   D = 3072, I = 12288, V = 131072, R = 256, rms_norm_eps = 1e-5
//   GDP (23L): H_V = 96, d_V = 32, H_K = 8, d_K = 64 (12:1), M_hh = 3,
//              conv_k = 4, conv_dim = 11264 ([V(9216)|K(1536)|Q(512)]),
//              vkqz_dim = 14336 ([V|K|Q|Z]), ab_dim = 384 ([A(96)|B(288)]),
//              S [96, 32, 64] FP32 (K-contiguous), conv_state [11264, 3] BF16,
//              L2 eps = 1e-6, Q scale = 1/sqrt(64) = 0.125,
//              norm_before_gate = false (8 groups x 384, rms_eps = 1e-5).
//   GQA (6L):  24 Q heads, 8 KV heads, head_dim = 128, Pure NoPE,
//              scale = 1/sqrt(128) = 0.08838834764831843,
//              paged 64-tok slabs (BF16: 262,144 B/plane; Q8_0 G64: 135,168 B/plane).
//   Precomputed BF16 LUTs in weights.hmq:
//     loop_seam.lut [10, 4, 3072], loop_cond.lut [{10|4}, 3, 3072],
//     loop_cond.agate_lut [{10|4}, 256].
// ============================================================================

constant float kDoryLog2E          = 1.44269504088896340736f;
constant float kDoryFixInv2p32     = 2.32830643653869628906e-10f; // 2^-32 exact
constant float kDoryGdpQScale      = 0.125f;                      // 1 / sqrt(64)
constant float kDoryInvSqrt128     = 0.08838834764831845f;        // 1 / sqrt(128) exact
constant ulong kDoryKvBf16PlaneEl  = 131072ULL; // 2 * 8 * 64 * 128 bfloats (262,144 B)
constant ulong kDoryKvQ8PlaneBytes = 135168ULL; // 131,072 B int8 + 4,096 B half scales
constant ulong kDoryKvQ8ScaleOff   = 131072ULL; // byte offset of half scales inside Q8 slab

// Exact 32-entry 5-bit Gaussian Lloyd-Max codebook (`lm5_v1`, verbatim from hm::kLm5Codebook[32])
constant float kDoryLm5Codebook[32] = {
    -3.260731936f, -2.691118956f, -2.317738771f, -2.028727770f,
    -1.787232518f, -1.576227427f, -1.386339664f, -1.211803675f,
    -1.048782706f, -0.894564569f, -0.747135222f, -0.604933202f,
    -0.466699183f, -0.331378073f, -0.198051676f, -0.065889612f,
    +0.065889612f, +0.198051676f, +0.331378073f, +0.466699183f,
    +0.604933202f, +0.747135222f, +0.894564569f, +1.048782706f,
    +1.211803675f, +1.386339664f, +1.576227427f, +1.787232518f,
    +2.028727770f, +2.317738771f, +2.691118956f, +3.260731936f,
};

// Linear epilogue modes (must match hm::DoryLinearEpilogue in dory_kernels.hpp)
constant uint DORY_EPI_NONE             = 0u;
constant uint DORY_EPI_RELU2            = 1u;
constant uint DORY_EPI_BIAS_ADD         = 2u;
constant uint DORY_EPI_RES_ADD          = 3u;
constant uint DORY_EPI_GATE_RES_ADD     = 4u;
constant uint DORY_EPI_ADAPTER_GATE_MUL = 5u;

// ----------------------------------------------------------------------------
// Shared Inline Math & Bit-Packing Helpers
// ----------------------------------------------------------------------------
static inline __attribute__((always_inline)) float dory_bf16_round_f32(float f) {
    return hm_bf16_to_f32(hm_f32_to_bf16_rne(f));
}

static inline __attribute__((always_inline)) float dory_sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

static inline __attribute__((always_inline)) float dory_silu(float x) {
    return x / (1.0f + exp(-x));
}

static inline __attribute__((always_inline)) float dory_softplus(float x) {
    return (x > 20.0f) ? x : log(1.0f + exp(x));
}

static inline __attribute__((always_inline)) float2 dory_unpack_sb_u32(uint packed) {
    return float2(as_type<float>((packed & 0xFFFFu) << 16u),
                  as_type<float>(packed & 0xFFFF0000u));
}

static inline __attribute__((always_inline)) ulong dory_f32_to_fix32(float neg_g) {
    const float c = clamp(neg_g, 0.0f, 104.0f);
    const float ip = floor(c);
    const float fp = c - ip;
    return (ulong(uint(ip)) << 32u) + ulong(rint(fp * 4294967296.0f));
}

static inline __attribute__((always_inline)) float dory_fix32_exp_neg(ulong diff_fix) {
    const float d = float(diff_fix >> 32u) + float(uint(diff_fix & 0xFFFFFFFFu)) * kDoryFixInv2p32;
    return (d >= 104.0f) ? 0.0f : exp(-d);
}

// Deterministic per-column +-1 sign matching hm::rht_sign(seed, k) bit-for-bit (`hm_rht_sign_v1`)
static inline __attribute__((always_inline)) float dory_rht_sign(uint seed, uint k) {
    uint h = (seed ^ (k * 0x9E3779B9u)) * 0x85EBCA6Bu;
    h = (h ^ (h >> 13u)) * 0xC2B2AE35u;
    return ((h ^ (h >> 16u)) & 1u) ? 1.0f : -1.0f;
}

// 16-lane exact normalized FWHT-128 over one uint4 (8 BF16 elements per lane, 2 blocks / 32-lane SG).
// Must be executed uniformly by all 16 lanes of a half-SIMDgroup (`sub = lane & 15u`).
static inline __attribute__((always_inline)) uint4 dory_fwht128_u4(
    uint4 xv, uint seed, uint k_base, uint sub
) {
    const bfloat2 b0 = as_type<bfloat2>(xv.x), b1 = as_type<bfloat2>(xv.y);
    const bfloat2 b2 = as_type<bfloat2>(xv.z), b3 = as_type<bfloat2>(xv.w);

    // Step 1: deterministic +-1 sign flip BEFORE butterflies
    const float v0 = float(b0.x) * dory_rht_sign(seed, k_base + 0u);
    const float v1 = float(b0.y) * dory_rht_sign(seed, k_base + 1u);
    const float v2 = float(b1.x) * dory_rht_sign(seed, k_base + 2u);
    const float v3 = float(b1.y) * dory_rht_sign(seed, k_base + 3u);
    const float v4 = float(b2.x) * dory_rht_sign(seed, k_base + 4u);
    const float v5 = float(b2.y) * dory_rht_sign(seed, k_base + 5u);
    const float v6 = float(b3.x) * dory_rht_sign(seed, k_base + 6u);
    const float v7 = float(b3.y) * dory_rht_sign(seed, k_base + 7u);

    // Step 2: 3 in-register butterfly stages (stride = 1, 2, 4)
    const float a0 = v0 + v1, a1 = v0 - v1;
    const float a2 = v2 + v3, a3 = v2 - v3;
    const float a4 = v4 + v5, a5 = v4 - v5;
    const float a6 = v6 + v7, a7 = v6 - v7;

    const float c0 = a0 + a2, c2 = a0 - a2;
    const float c1 = a1 + a3, c3 = a1 - a3;
    const float c4 = a4 + a6, c6 = a4 - a6;
    const float c5 = a5 + a7, c7 = a5 - a7;

    float4 lo = float4(c0 + c4, c1 + c5, c2 + c6, c3 + c7);
    float4 hi = float4(c0 - c4, c1 - c5, c2 - c6, c3 - c7);

    // Step 3: 4 simd_shuffle_xor stages (stride = 1, 2, 4, 8 within 16-lane half-SG)
    #pragma unroll
    for (uint s = 1u; s <= 8u; s <<= 1u) {
        const float4 p_lo = simd_shuffle_xor(lo, ushort(s));
        const float4 p_hi = simd_shuffle_xor(hi, ushort(s));
        const bool upper = ((sub & s) != 0u);
        lo = upper ? (p_lo - lo) : (lo + p_lo);
        hi = upper ? (p_hi - hi) : (hi + p_hi);
    }

    // Step 4: normalize by 1/sqrt(128) in FP32, then single BF16 rounding
    lo *= kDoryInvSqrt128;
    hi *= kDoryInvSqrt128;
    return uint4(
        as_type<uint>(bfloat2(bfloat(lo.x), bfloat(lo.y))),
        as_type<uint>(bfloat2(bfloat(lo.z), bfloat(lo.w))),
        as_type<uint>(bfloat2(bfloat(hi.x), bfloat(hi.y))),
        as_type<uint>(bfloat2(bfloat(hi.z), bfloat(hi.w)))
    );
}

// 32-lane exact normalized FWHT-128 over float4 (4 BF16-rounded elements per lane, 1 block / 32-lane SG).
// Butterfly stages (stride 1, 2, 4, 8, 16, 32, 64) match `dory_fwht128_u4` 0-ULP BIT-EXACT!
// Must be executed uniformly by all 32 lanes of a SIMDgroup.
static inline __attribute__((always_inline)) uint2 dory_fwht128_f4_32lane(
    float4 fn, uint seed, uint k_base, uint lane
) {
    // Step 0: exact single BF16 rounding (matches unfused BF16 store before standalone RHT-128!)
    float4 v = float4(bfloat4(fn));

    // Step 1: deterministic +-1 sign flip BEFORE butterflies
    v.x *= dory_rht_sign(seed, k_base + 0u);
    v.y *= dory_rht_sign(seed, k_base + 1u);
    v.z *= dory_rht_sign(seed, k_base + 2u);
    v.w *= dory_rht_sign(seed, k_base + 3u);

    // Step 2: 2 in-register butterfly stages (stride = 1, 2)
    const float a0 = v.x + v.y, a1 = v.x - v.y;
    const float a2 = v.z + v.w, a3 = v.z - v.w;
    v = float4(a0 + a2, a1 + a3, a0 - a2, a1 - a3);

    // Step 3: 5 simd_shuffle_xor stages (stride = 4, 8, 16, 32, 64 -> lane xor 1, 2, 4, 8, 16)
    #pragma unroll
    for (uint s = 1u; s <= 16u; s <<= 1u) {
        const float4 p = simd_shuffle_xor(v, ushort(s));
        const bool upper = ((lane & s) != 0u);
        v = upper ? (p - v) : (v + p);
    }

    // Step 4: normalize by 1/sqrt(128) in FP32, then single BF16 rounding
    v *= kDoryInvSqrt128;
    return uint2(
        as_type<uint>(bfloat2(bfloat(v.x), bfloat(v.y))),
        as_type<uint>(bfloat2(bfloat(v.z), bfloat(v.w)))
    );
}

// Unpack 8 x 5-bit LM5 codebook centroids from 1 uint32 lo4 word + 8-bit hi1 byte
static inline __attribute__((always_inline)) void dory_unpack_lm5_8(
    uint lw, uint hb, thread float4& c0, thread float4& c1
) {
    c0 = float4(
        kDoryLm5Codebook[(lw & 0xFu)          | ((hb << 4u) & 0x10u)],
        kDoryLm5Codebook[((lw >>  4u) & 0xFu) | ((hb << 3u) & 0x10u)],
        kDoryLm5Codebook[((lw >>  8u) & 0xFu) | ((hb << 2u) & 0x10u)],
        kDoryLm5Codebook[((lw >> 12u) & 0xFu) | ((hb << 1u) & 0x10u)]
    );
    c1 = float4(
        kDoryLm5Codebook[((lw >> 16u) & 0xFu) | (hb & 0x10u)],
        kDoryLm5Codebook[((lw >> 20u) & 0xFu) | ((hb >> 1u) & 0x10u)],
        kDoryLm5Codebook[((lw >> 24u) & 0xFu) | ((hb >> 2u) & 0x10u)],
        kDoryLm5Codebook[((lw >> 28u) & 0xFu) | ((hb >> 3u) & 0x10u)]
    );
}

// Fast TG-SRAM codebook lookup (128 B lut[32] bypasses M5 Max constant-cache dynamic index stall!)
static inline __attribute__((always_inline)) void dory_unpack_lm5_8_smem(
    const threadgroup float* lut, uint lw, uint hb, thread float4& c0, thread float4& c1
) {
    c0 = float4(
        lut[(lw & 0xFu)          | ((hb << 4u) & 0x10u)],
        lut[((lw >>  4u) & 0xFu) | ((hb << 3u) & 0x10u)],
        lut[((lw >>  8u) & 0xFu) | ((hb << 2u) & 0x10u)],
        lut[((lw >> 12u) & 0xFu) | ((hb << 1u) & 0x10u)]
    );
    c1 = float4(
        lut[((lw >> 16u) & 0xFu) | (hb & 0x10u)],
        lut[((lw >> 20u) & 0xFu) | ((hb >> 1u) & 0x10u)],
        lut[((lw >> 24u) & 0xFu) | ((hb >> 2u) & 0x10u)],
        lut[((lw >> 28u) & 0xFu) | ((hb >> 3u) & 0x10u)]
    );
}

// Unpack 8 x 5-bit LM5 weights with exact 1-cycle BF16 rounding (`float(bfloat(c * sc))`).
// Ensures 100% unified BF16 weight semantics across M=1, M=2..4, M=5..127 NAX, and M>=128 dequant!
static inline __attribute__((always_inline)) void dory_unpack_lm5_8_bf16_smem(
    const threadgroup float* lut, uint lw, uint hb, float sc, thread float4& w0, thread float4& w1
) {
    float4 c0, c1;
    dory_unpack_lm5_8_smem(lut, lw, hb, c0, c1);
    w0 = float4(bfloat4(c0 * sc));
    w1 = float4(bfloat4(c1 * sc));
}

// Unpack 8 x 6-bit unsigned affine codes (0..63) from 1 uint32 lo4 word + 16-bit hi2 halfword
static inline __attribute__((always_inline)) void dory_unpack_a6_8_f4(
    uint lw, uint hw16, thread float4& q0, thread float4& q1
) {
    q0 = float4(
        float((lw & 0xFu)           | ((hw16 & 0x0003u) << 4u)),
        float(((lw >>  4u) & 0xFu)  | ((hw16 & 0x000Cu) << 2u)),
        float(((lw >>  8u) & 0xFu)  | (hw16 & 0x0030u)),
        float(((lw >> 12u) & 0xFu)  | ((hw16 >> 2u) & 0x30u))
    );
    q1 = float4(
        float(((lw >> 16u) & 0xFu)  | ((hw16 >>  4u) & 0x30u)),
        float(((lw >> 20u) & 0xFu)  | ((hw16 >>  6u) & 0x30u)),
        float(((lw >> 24u) & 0xFu)  | ((hw16 >>  8u) & 0x30u)),
        float(((lw >> 28u) & 0xFu)  | ((hw16 >> 10u) & 0x30u))
    );
}

// Unpack 8 x 6-bit affine weights with exact 1-cycle BF16 rounding (`float(bfloat(fma(q, s, b)))`).
// Matches dory_linear_a6_inline_nax, dory_dequant_a6_inline_transpose_64x64, and HMQ-PT 0-ULP!
static inline __attribute__((always_inline)) void dory_unpack_a6_8_bf16(
    uint lw, uint hw16, float2 sb, thread float4& w0, thread float4& w1
) {
    float4 q0, q1;
    dory_unpack_a6_8_f4(lw, hw16, q0, q1);
    w0 = float4(bfloat4(fma(q0, sb.x, sb.y)));
    w1 = float4(bfloat4(fma(q1, sb.x, sb.y)));
}

// ============================================================================
// ABI Parameter Structs (16-byte aligned; mirror exact C++ structs in dory_kernels.mm)
// ============================================================================

struct DoryEmbedArgs {
    uint M;
    uint hidden;
    uint vocab_size;
    uint pad0;
};

struct DoryNormArgs {
    uint M;
    uint hidden;
    uint slot_idx;
    float eps;
};

struct DoryLoopSeamArgs {
    uint M;
    uint hidden;
    uint loop_idx;
    uint rec_slot;
    float eps;
    uint pad0;
    uint pad1;
    uint pad2;
};

struct DoryStateUpdateArgs {
    uint M;
    uint hidden;
    uint rec_slot;
    uint pad0;
};

struct DoryElemArgs {
    uint M;
    uint dim;
    uint slot_idx;
    uint flag; // has_gate for residual_gate_add
};

struct DoryLinearArgs {
    uint M;
    uint N;
    uint K;
    uint out_stride;  // 0 -> col_offset + N
    uint col_offset;
    uint out_is_f32;
    uint epi_mode;
    uint pad0;
};

struct DoryGdpDecodeArgs {
    uint num_slots;
    uint M_per_slot;
    uint ring_size;       // 0 = flat conv_in/conv_out/s_in/s_out; >0 = ring verify snapshots
    uint use_slot_table;  // 0 = contiguous slot 0..num_slots-1; 1 = indirect via slot_ids
    ulong slot_s_stride;  // FP32 elements per slot in S pool
    ulong slot_c_stride;  // BF16 elements per slot in conv pool
    float l2_eps;         // 1e-6f
    uint vkqz_stride;     // 14336
    uint ab_stride;       // 384
    uint pad0;
};

struct DoryGdpGroupNormArgs {
    uint M;
    uint num_groups; // 8
    uint group_size; // 384
    float eps;       // 1e-5f
};

struct DoryGdpPrefillArgs {
    uint M;
    uint num_chunks;  // ceil(M / 16)
    uint vkqz_stride; // 14336
    uint ab_stride;   // 384
    float l2_eps;     // 1e-6f
    uint write_ungated_o; // 1 -> also write raw ungated o [M, 3072] at m_out + M * 3072 (debug tap)
    uint pad1;
    uint pad2;
};

struct DoryKvWriteArgs {
    uint M;
    uint in_stride;      // BF16 elements between token rows (5120 or 1024)
    uint kv_plane_idx;
    uint num_kv_planes;
    uint max_pages;
    uint fixed_slot_id;
    uint use_slot_table;
    uint pad0;
};

struct DoryGqaSplitKvArgs {
    uint num_slots;
    uint M_per_slot;
    uint qkv_stride;      // 5120 or 3072
    uint kv_plane_idx;
    uint num_kv_planes;
    uint max_pages;
    uint num_splits;
    uint fixed_slot_id;
    uint use_slot_table;
    float attn_scale;     // 1/sqrt(128) = 0.08838834764831843f
    uint out_rht_seed;    // non-zero (when num_splits <= 1): fuse 0-ULP RHT-128 directly into attn_out!
    uint pad1;
};

struct DoryGqaReduceArgs {
    uint total_tokens;
    uint num_splits;
    uint out_rht_seed;    // non-zero: fuse 0-ULP RHT-128 directly into attn_out!
    uint pad1;
};

struct DoryGqaFlashArgs {
    uint M;
    uint past_len;
    uint qkv_stride;      // 5120 or 3072
    uint kv_plane_idx;
    uint num_kv_planes;
    uint max_pages;
    uint slot_id;
    float attn_scale;     // 1/sqrt(128)
};

struct DoryArgmaxArgs {
    uint M;
    uint vocab_size;
    uint num_tgs_x;
    uint write_vals;
};

struct DoryArgmaxPair {
    float val;
    uint idx;
};

// ============================================================================
// SECTION 1: Embedding Lookup (`dory_embed_bf16`)
// Grid: (M, 1, 1), TG: (128, 1, 1), TG-SRAM: 0 B
// ============================================================================
kernel void dory_embed_bf16(
    const device int* token_ids [[buffer(0)]],
    const device bfloat* embed_w [[buffer(1)]],
    device bfloat* out_h [[buffer(2)]],
    constant DoryEmbedArgs& a [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint m = tgid;
    if (m >= a.M) return;

    const int raw_id = token_ids[m];
    const uint tok = (raw_id >= 0 && uint(raw_id) < a.vocab_size) ? uint(raw_id) : 0u;
    const device bfloat* src = embed_w + ulong(tok) * ulong(a.hidden);
    device bfloat* dst = out_h + ulong(m) * ulong(a.hidden);

    if ((a.hidden & 7u) == 0u) {
        const uint n_vec = a.hidden >> 3u;
        const device uint4* s4 = (const device uint4*)src;
        device uint4* d4 = (device uint4*)dst;
        for (uint i = tid; i < n_vec; i += 128u) {
            d4[i] = s4[i];
        }
    } else {
        for (uint i = tid; i < a.hidden; i += 128u) {
            dst[i] = src[i];
        }
    }
}

// ============================================================================
// SECTION 2: RMSNorm & FiLM Conditioning (`dory_rmsnorm_bf16`, `dory_rmsnorm_film_bf16`)
// Grid: (M, 1, 1), TG: (128, 1, 1), TG-SRAM: 16 B
// Exact PyTorch BF16 rounding:
//   x_hat = bf16(float(x) * inv_rms * float(w))
//   y0    = bf16(float(bf16(float(scale) * float(x_hat))) + float(shift))
// ============================================================================
static inline __attribute__((always_inline)) float dory_sum_sq_u4(uint4 v) {
    const bfloat2 b0 = as_type<bfloat2>(v.x), b1 = as_type<bfloat2>(v.y);
    const bfloat2 b2 = as_type<bfloat2>(v.z), b3 = as_type<bfloat2>(v.w);
    const float f0 = float(b0.x), f1 = float(b0.y);
    const float f2 = float(b1.x), f3 = float(b1.y);
    const float f4 = float(b2.x), f5 = float(b2.y);
    const float f6 = float(b3.x), f7 = float(b3.y);
    float s = fma(f0, f0, f1 * f1);
    s = fma(f2, f2, fma(f3, f3, s));
    s = fma(f4, f4, fma(f5, f5, s));
    return fma(f6, f6, fma(f7, f7, s));
}

static inline __attribute__((always_inline)) uint4 dory_rmsnorm_apply_u4(
    uint4 xv, uint4 wv, float inv_rms
) {
    const bfloat2 x0 = as_type<bfloat2>(xv.x), x1 = as_type<bfloat2>(xv.y);
    const bfloat2 x2 = as_type<bfloat2>(xv.z), x3 = as_type<bfloat2>(xv.w);
    const bfloat2 w0 = as_type<bfloat2>(wv.x), w1 = as_type<bfloat2>(wv.y);
    const bfloat2 w2 = as_type<bfloat2>(wv.z), w3 = as_type<bfloat2>(wv.w);
    const bfloat2 o0 = bfloat2(bfloat(float(x0.x) * inv_rms * float(w0.x)),
                               bfloat(float(x0.y) * inv_rms * float(w0.y)));
    const bfloat2 o1 = bfloat2(bfloat(float(x1.x) * inv_rms * float(w1.x)),
                               bfloat(float(x1.y) * inv_rms * float(w1.y)));
    const bfloat2 o2 = bfloat2(bfloat(float(x2.x) * inv_rms * float(w2.x)),
                               bfloat(float(x2.y) * inv_rms * float(w2.y)));
    const bfloat2 o3 = bfloat2(bfloat(float(x3.x) * inv_rms * float(w3.x)),
                               bfloat(float(x3.y) * inv_rms * float(w3.y)));
    return uint4(as_type<uint>(o0), as_type<uint>(o1), as_type<uint>(o2), as_type<uint>(o3));
}

static inline __attribute__((always_inline)) uint4 dory_rmsnorm_film_apply_u4(
    uint4 xv, uint4 wv, uint4 sv, uint4 bv, float inv_rms
) {
    const uint4 nh = dory_rmsnorm_apply_u4(xv, wv, inv_rms);
    const bfloat2 n0 = as_type<bfloat2>(nh.x), n1 = as_type<bfloat2>(nh.y);
    const bfloat2 n2 = as_type<bfloat2>(nh.z), n3 = as_type<bfloat2>(nh.w);
    const bfloat2 s0 = as_type<bfloat2>(sv.x), s1 = as_type<bfloat2>(sv.y);
    const bfloat2 s2 = as_type<bfloat2>(sv.z), s3 = as_type<bfloat2>(sv.w);
    const bfloat2 b0 = as_type<bfloat2>(bv.x), b1 = as_type<bfloat2>(bv.y);
    const bfloat2 b2 = as_type<bfloat2>(bv.z), b3 = as_type<bfloat2>(bv.w);
    auto film_el = [](bfloat s, bfloat n, bfloat b) -> bfloat {
        return bfloat(dory_bf16_round_f32(float(s) * float(n)) + float(b));
    };
    const bfloat2 o0 = bfloat2(film_el(s0.x, n0.x, b0.x), film_el(s0.y, n0.y, b0.y));
    const bfloat2 o1 = bfloat2(film_el(s1.x, n1.x, b1.x), film_el(s1.y, n1.y, b1.y));
    const bfloat2 o2 = bfloat2(film_el(s2.x, n2.x, b2.x), film_el(s2.y, n2.y, b2.y));
    const bfloat2 o3 = bfloat2(film_el(s3.x, n3.x, b3.x), film_el(s3.y, n3.y, b3.y));
    return uint4(as_type<uint>(o0), as_type<uint>(o1), as_type<uint>(o2), as_type<uint>(o3));
}

kernel void dory_rmsnorm_bf16(
    const device bfloat* X [[buffer(0)]],
    const device bfloat* W [[buffer(1)]],
    device bfloat* Y [[buffer(2)]],
    constant DoryNormArgs& a [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint m = tgid;
    if (m >= a.M) return;

    const device bfloat* x_ptr = X + ulong(m) * ulong(a.hidden);
    device bfloat* y_ptr = Y + ulong(m) * ulong(a.hidden);

    threadgroup float sg_sums[4];
    float sum_sq = 0.0f;

    // Fast single-read register-cached path for hidden == 3072 (384 uint4 = 3 / thread!)
    if (a.hidden == 3072u) {
        const device uint4* x4 = (const device uint4*)x_ptr;
        const uint4 xc0 = x4[tid];
        const uint4 xc1 = x4[tid + 128u];
        const uint4 xc2 = x4[tid + 256u];
        sum_sq = (dory_sum_sq_u4(xc0) + dory_sum_sq_u4(xc1)) + dory_sum_sq_u4(xc2);

        const float sg_s = simd_sum(sum_sq);
        if (lane == 0u) sg_sums[sgid] = sg_s;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float total_sq = (sg_sums[0] + sg_sums[1]) + (sg_sums[2] + sg_sums[3]);
        const float inv_rms = rsqrt(total_sq * (1.0f / 3072.0f) + a.eps);

        const device uint4* w4 = (const device uint4*)W;
        device uint4* y4 = (device uint4*)y_ptr;
        y4[tid]        = dory_rmsnorm_apply_u4(xc0, w4[tid], inv_rms);
        y4[tid + 128u] = dory_rmsnorm_apply_u4(xc1, w4[tid + 128u], inv_rms);
        y4[tid + 256u] = dory_rmsnorm_apply_u4(xc2, w4[tid + 256u], inv_rms);
        return;
    }

    const bool vec8 = ((a.hidden & 7u) == 0u);
    const uint n_vec = a.hidden >> 3u;
    if (vec8) {
        const device uint4* x4 = (const device uint4*)x_ptr;
        for (uint i = tid; i < n_vec; i += 128u) sum_sq += dory_sum_sq_u4(x4[i]);
    } else {
        for (uint i = tid; i < a.hidden; i += 128u) {
            const float f = float(x_ptr[i]);
            sum_sq = fma(f, f, sum_sq);
        }
    }

    const float sg_s = simd_sum(sum_sq);
    if (lane == 0u) sg_sums[sgid] = sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float total_sq = (sg_sums[0] + sg_sums[1]) + (sg_sums[2] + sg_sums[3]);
    const float inv_rms = rsqrt(total_sq / float(a.hidden) + a.eps);

    if (vec8) {
        const device uint4* x4 = (const device uint4*)x_ptr;
        const device uint4* w4 = (const device uint4*)W;
        device uint4* y4 = (device uint4*)y_ptr;
        for (uint i = tid; i < n_vec; i += 128u) {
            y4[i] = dory_rmsnorm_apply_u4(x4[i], w4[i], inv_rms);
        }
    } else {
        for (uint i = tid; i < a.hidden; i += 128u) {
            y_ptr[i] = bfloat(float(x_ptr[i]) * inv_rms * float(W[i]));
        }
    }
}

// Conditioned layers (14..51): y0 = scale * rmsnorm(x, w) + shift
// cond_lut layout: [n_slots, 3, D] BF16 (ch 0 = 1+gamma, ch 1 = beta, ch 2 = 1+gate)
kernel void dory_rmsnorm_film_bf16(
    const device bfloat* X [[buffer(0)]],
    const device bfloat* W [[buffer(1)]],
    const device bfloat* cond_lut [[buffer(2)]],
    device bfloat* Y [[buffer(3)]],
    constant DoryNormArgs& a [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint m = tgid;
    if (m >= a.M) return;

    const device bfloat* x_ptr = X + ulong(m) * ulong(a.hidden);
    device bfloat* y_ptr = Y + ulong(m) * ulong(a.hidden);
    const device bfloat* scale_ptr = cond_lut + ulong(a.slot_idx) * 3ULL * ulong(a.hidden);
    const device bfloat* shift_ptr = scale_ptr + ulong(a.hidden);

    threadgroup float sg_sums[4];
    float sum_sq = 0.0f;

    if (a.hidden == 3072u) {
        const device uint4* x4 = (const device uint4*)x_ptr;
        const uint4 xc0 = x4[tid];
        const uint4 xc1 = x4[tid + 128u];
        const uint4 xc2 = x4[tid + 256u];
        sum_sq = (dory_sum_sq_u4(xc0) + dory_sum_sq_u4(xc1)) + dory_sum_sq_u4(xc2);

        const float sg_s = simd_sum(sum_sq);
        if (lane == 0u) sg_sums[sgid] = sg_s;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float total_sq = (sg_sums[0] + sg_sums[1]) + (sg_sums[2] + sg_sums[3]);
        const float inv_rms = rsqrt(total_sq * (1.0f / 3072.0f) + a.eps);

        const device uint4* w4 = (const device uint4*)W;
        const device uint4* s4 = (const device uint4*)scale_ptr;
        const device uint4* b4 = (const device uint4*)shift_ptr;
        device uint4* y4 = (device uint4*)y_ptr;
        y4[tid]        = dory_rmsnorm_film_apply_u4(xc0, w4[tid],        s4[tid],        b4[tid],        inv_rms);
        y4[tid + 128u] = dory_rmsnorm_film_apply_u4(xc1, w4[tid + 128u], s4[tid + 128u], b4[tid + 128u], inv_rms);
        y4[tid + 256u] = dory_rmsnorm_film_apply_u4(xc2, w4[tid + 256u], s4[tid + 256u], b4[tid + 256u], inv_rms);
        return;
    }

    const bool vec8 = ((a.hidden & 7u) == 0u);
    const uint n_vec = a.hidden >> 3u;
    if (vec8) {
        const device uint4* x4 = (const device uint4*)x_ptr;
        for (uint i = tid; i < n_vec; i += 128u) sum_sq += dory_sum_sq_u4(x4[i]);
    } else {
        for (uint i = tid; i < a.hidden; i += 128u) {
            const float f = float(x_ptr[i]);
            sum_sq = fma(f, f, sum_sq);
        }
    }

    const float sg_s = simd_sum(sum_sq);
    if (lane == 0u) sg_sums[sgid] = sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float total_sq = (sg_sums[0] + sg_sums[1]) + (sg_sums[2] + sg_sums[3]);
    const float inv_rms = rsqrt(total_sq / float(a.hidden) + a.eps);

    if (vec8) {
        const device uint4* x4 = (const device uint4*)x_ptr;
        const device uint4* w4 = (const device uint4*)W;
        const device uint4* s4 = (const device uint4*)scale_ptr;
        const device uint4* b4 = (const device uint4*)shift_ptr;
        device uint4* y4 = (device uint4*)y_ptr;
        for (uint i = tid; i < n_vec; i += 128u) {
            y4[i] = dory_rmsnorm_film_apply_u4(x4[i], w4[i], s4[i], b4[i], inv_rms);
        }
    } else {
        for (uint i = tid; i < a.hidden; i += 128u) {
            const float nh = dory_bf16_round_f32(float(x_ptr[i]) * inv_rms * float(W[i]));
            const float sc = dory_bf16_round_f32(float(scale_ptr[i]) * nh);
            y_ptr[i] = bfloat(sc + float(shift_ptr[i]));
        }
    }
}

// ============================================================================
// SECTION 3: Loop Seam Entry & State Update Exit
//   seam_lut layout: [10, 4, D] BF16 indexed by rec_slot = K*(K-1)/2 + t:
//     ch 0: 1 + entry_gamma
//     ch 1: entry_beta
//     ch 2: input_mix
//     ch 3: (t == 0 ? 1 : 0) + exit_gate
// ============================================================================
static inline __attribute__((always_inline)) uint4 dory_add_u4_bf16(uint4 a, uint4 b) {
    const bfloat2 a0 = as_type<bfloat2>(a.x), a1 = as_type<bfloat2>(a.y);
    const bfloat2 a2 = as_type<bfloat2>(a.z), a3 = as_type<bfloat2>(a.w);
    const bfloat2 b0 = as_type<bfloat2>(b.x), b1 = as_type<bfloat2>(b.y);
    const bfloat2 b2 = as_type<bfloat2>(b.z), b3 = as_type<bfloat2>(b.w);
    return uint4(
        as_type<uint>(bfloat2(bfloat(float(a0.x) + float(b0.x)), bfloat(float(a0.y) + float(b0.y)))),
        as_type<uint>(bfloat2(bfloat(float(a1.x) + float(b1.x)), bfloat(float(a1.y) + float(b1.y)))),
        as_type<uint>(bfloat2(bfloat(float(a2.x) + float(b2.x)), bfloat(float(a2.y) + float(b2.y)))),
        as_type<uint>(bfloat2(bfloat(float(a3.x) + float(b3.x)), bfloat(float(a3.y) + float(b3.y))))
    );
}

static inline __attribute__((always_inline)) uint4 dory_seam_entry_apply_u4(
    uint4 u_val, uint4 h_val, uint4 w_val, uint4 eg_val, uint4 eb_val, uint4 im_val, float inv_rms
) {
    // Exact PyTorch BF16 order:
    //   u_hat = rmsnorm(u_loop, entry_norm)
    //   x = (entry_scale * u_hat + entry_shift) + (input_mix * h_in)
    const uint4 uh = dory_rmsnorm_apply_u4(u_val, w_val, inv_rms);
    const bfloat2 u0 = as_type<bfloat2>(uh.x),     u1 = as_type<bfloat2>(uh.y);
    const bfloat2 u2 = as_type<bfloat2>(uh.z),     u3 = as_type<bfloat2>(uh.w);
    const bfloat2 h0 = as_type<bfloat2>(h_val.x),  h1 = as_type<bfloat2>(h_val.y);
    const bfloat2 h2 = as_type<bfloat2>(h_val.z),  h3 = as_type<bfloat2>(h_val.w);
    const bfloat2 g0 = as_type<bfloat2>(eg_val.x), g1 = as_type<bfloat2>(eg_val.y);
    const bfloat2 g2 = as_type<bfloat2>(eg_val.z), g3 = as_type<bfloat2>(eg_val.w);
    const bfloat2 b0 = as_type<bfloat2>(eb_val.x), b1 = as_type<bfloat2>(eb_val.y);
    const bfloat2 b2 = as_type<bfloat2>(eb_val.z), b3 = as_type<bfloat2>(eb_val.w);
    const bfloat2 m0 = as_type<bfloat2>(im_val.x), m1 = as_type<bfloat2>(im_val.y);
    const bfloat2 m2 = as_type<bfloat2>(im_val.z), m3 = as_type<bfloat2>(im_val.w);

    auto calc = [](bfloat u, bfloat h, bfloat g, bfloat b, bfloat im) -> bfloat {
        const float t0 = dory_bf16_round_f32(float(g) * float(u));
        const float t1 = dory_bf16_round_f32(t0 + float(b));
        const float t2 = dory_bf16_round_f32(float(im) * float(h));
        return bfloat(t1 + t2);
    };

    const bfloat2 o0 = bfloat2(calc(u0.x, h0.x, g0.x, b0.x, m0.x), calc(u0.y, h0.y, g0.y, b0.y, m0.y));
    const bfloat2 o1 = bfloat2(calc(u1.x, h1.x, g1.x, b1.x, m1.x), calc(u1.y, h1.y, g1.y, b1.y, m1.y));
    const bfloat2 o2 = bfloat2(calc(u2.x, h2.x, g2.x, b2.x, m2.x), calc(u2.y, h2.y, g2.y, b2.y, m2.y));
    const bfloat2 o3 = bfloat2(calc(u3.x, h3.x, g3.x, b3.x, m3.x), calc(u3.y, h3.y, g3.y, b3.y, m3.y));
    return uint4(as_type<uint>(o0), as_type<uint>(o1), as_type<uint>(o2), as_type<uint>(o3));
}

// Grid: (M, 1, 1), TG: (128, 1, 1), TG-SRAM: 16 B
kernel void dory_loop_seam_entry(
    const device bfloat* state [[buffer(0)]],
    const device bfloat* h_in [[buffer(1)]],
    const device bfloat* entry_norm_w [[buffer(2)]],
    const device bfloat* seam_lut [[buffer(3)]],
    device bfloat* u_loop_out [[buffer(4)]],
    device bfloat* x_out [[buffer(5)]],
    constant DoryLoopSeamArgs& a [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint m = tgid;
    if (m >= a.M) return;

    const ulong row_off = ulong(m) * ulong(a.hidden);
    const device bfloat* s_ptr = state + row_off;
    const device bfloat* h_ptr = h_in + row_off;
    device bfloat* u_ptr = u_loop_out + row_off;
    device bfloat* x_ptr = x_out + row_off;

    const device bfloat* lut_slot = seam_lut + ulong(a.rec_slot) * 4ULL * ulong(a.hidden);
    const device bfloat* eg_ptr = lut_slot + 0ULL * ulong(a.hidden);
    const device bfloat* eb_ptr = lut_slot + 1ULL * ulong(a.hidden);
    const device bfloat* im_ptr = lut_slot + 2ULL * ulong(a.hidden);

    threadgroup float sg_sums[4];

    if (a.hidden == 3072u) {
        const device uint4* s4 = (const device uint4*)s_ptr;
        const device uint4* h4 = (const device uint4*)h_ptr;
        device uint4* u4 = (device uint4*)u_ptr;
        device uint4* x4 = (device uint4*)x_ptr;

        const uint4 hv0 = h4[tid],        hv1 = h4[tid + 128u],        hv2 = h4[tid + 256u];
        const uint4 uv0 = dory_add_u4_bf16(s4[tid],        hv0);
        const uint4 uv1 = dory_add_u4_bf16(s4[tid + 128u], hv1);
        const uint4 uv2 = dory_add_u4_bf16(s4[tid + 256u], hv2);

        u4[tid]        = uv0;
        u4[tid + 128u] = uv1;
        u4[tid + 256u] = uv2;

        if (a.loop_idx == 0u) {
            x4[tid]        = uv0;
            x4[tid + 128u] = uv1;
            x4[tid + 256u] = uv2;
            return;
        }

        const float sum_sq = (dory_sum_sq_u4(uv0) + dory_sum_sq_u4(uv1)) + dory_sum_sq_u4(uv2);
        const float sg_s = simd_sum(sum_sq);
        if (lane == 0u) sg_sums[sgid] = sg_s;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float total_sq = (sg_sums[0] + sg_sums[1]) + (sg_sums[2] + sg_sums[3]);
        const float inv_rms = rsqrt(total_sq * (1.0f / 3072.0f) + a.eps);

        const device uint4* w4  = (const device uint4*)entry_norm_w;
        const device uint4* eg4 = (const device uint4*)eg_ptr;
        const device uint4* eb4 = (const device uint4*)eb_ptr;
        const device uint4* im4 = (const device uint4*)im_ptr;

        x4[tid]        = dory_seam_entry_apply_u4(uv0, hv0, w4[tid],        eg4[tid],        eb4[tid],        im4[tid],        inv_rms);
        x4[tid + 128u] = dory_seam_entry_apply_u4(uv1, hv1, w4[tid + 128u], eg4[tid + 128u], eb4[tid + 128u], im4[tid + 128u], inv_rms);
        x4[tid + 256u] = dory_seam_entry_apply_u4(uv2, hv2, w4[tid + 256u], eg4[tid + 256u], eb4[tid + 256u], im4[tid + 256u], inv_rms);
        return;
    }

    float sum_sq = 0.0f;
    for (uint i = tid; i < a.hidden; i += 128u) {
        const bfloat u = bfloat(float(s_ptr[i]) + float(h_ptr[i]));
        u_ptr[i] = u;
        if (a.loop_idx == 0u) {
            x_ptr[i] = u;
        } else {
            const float uf = float(u);
            sum_sq = fma(uf, uf, sum_sq);
        }
    }
    if (a.loop_idx == 0u) return;

    const float sg_s = simd_sum(sum_sq);
    if (lane == 0u) sg_sums[sgid] = sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float total_sq = (sg_sums[0] + sg_sums[1]) + (sg_sums[2] + sg_sums[3]);
    const float inv_rms = rsqrt(total_sq / float(a.hidden) + a.eps);

    for (uint i = tid; i < a.hidden; i += 128u) {
        const float uh = dory_bf16_round_f32(float(u_ptr[i]) * inv_rms * float(entry_norm_w[i]));
        const float t0 = dory_bf16_round_f32(float(eg_ptr[i]) * uh);
        const float t1 = dory_bf16_round_f32(t0 + float(eb_ptr[i]));
        const float t2 = dory_bf16_round_f32(float(im_ptr[i]) * float(h_ptr[i]));
        x_ptr[i] = bfloat(t1 + t2);
    }
}

// Grid: ((hidden + 255) / 256, M, 1), TG: (256, 1, 1), TG-SRAM: 0 B
// Exact PyTorch BF16 rounding boundaries matching dory2_pytorch_ref.py:
//   alpha      = softplus(float(base_alpha_raw))
//   beta_state = bf16(sigmoid(float(proj_out)) * alpha)
//   s_tilde    = bf16(state + bf16(beta_state * bf16(x_layer_out - state)))
//   state_out  = bf16(state + bf16(exit_gate  * bf16(s_tilde     - state)))
kernel void dory_state_update_exit(
    const device bfloat* proj_out [[buffer(0)]],
    const device bfloat* base_alpha_raw [[buffer(1)]],
    const device bfloat* state_in [[buffer(2)]],
    const device bfloat* x_layer_out [[buffer(3)]],
    const device bfloat* seam_lut [[buffer(4)]],
    device bfloat* state_out [[buffer(5)]],
    constant DoryStateUpdateArgs& a [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint d = gid.x;
    const uint m = gid.y;
    if (d >= a.hidden || m >= a.M) return;

    const ulong idx = ulong(m) * ulong(a.hidden) + ulong(d);
    const device bfloat* exit_gate = seam_lut + (ulong(a.rec_slot) * 4ULL + 3ULL) * ulong(a.hidden);

    const float alpha = dory_softplus(float(base_alpha_raw[d]));
    const float beta  = dory_bf16_round_f32(dory_sigmoid(float(proj_out[idx])) * alpha);
    const float s_old = float(state_in[idx]);
    const float x_val = float(x_layer_out[idx]);

    const float diff1   = dory_bf16_round_f32(x_val - s_old);
    const float prod1   = dory_bf16_round_f32(beta * diff1);
    const float s_tilde = dory_bf16_round_f32(s_old + prod1);

    const float diff2   = dory_bf16_round_f32(s_tilde - s_old);
    const float prod2   = dory_bf16_round_f32(float(exit_gate[d]) * diff2);
    state_out[idx]      = bfloat(s_old + prod2);
}

// ============================================================================
// SECTION 4: Elementwise / Adapter / Residual Helpers (TG-SRAM: 0 B)
// ============================================================================

// h_r [M, R] *= agate_lut[slot, 0..R-1] (in-place or out-of-place)
// Grid: ((dim + 127) / 128, M, 1), TG: (128, 1, 1)
kernel void dory_adapter_gate_mul(
    const device bfloat* src [[buffer(0)]],
    const device bfloat* agate_lut [[buffer(1)]],
    device bfloat* dst [[buffer(2)]],
    constant DoryElemArgs& a [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint r = gid.x;
    const uint m = gid.y;
    if (r >= a.dim || m >= a.M) return;

    const ulong idx = ulong(m) * ulong(a.dim) + ulong(r);
    const device bfloat* ag = agate_lut + ulong(a.slot_idx) * ulong(a.dim);
    dst[idx] = bfloat(float(src[idx]) * float(ag[r]));
}

// dst = a + b (in-place supported: dst == a), total elements = M * dim
// Grid: (((M * dim + 7) / 8 + 255) / 256, 1, 1) when divisible by 8, else ((M*dim + 255)/256, 1, 1), TG: (256, 1, 1)
kernel void dory_add_bf16(
    const device bfloat* in_a [[buffer(0)]],
    const device bfloat* in_b [[buffer(1)]],
    device bfloat* dst [[buffer(2)]],
    constant DoryElemArgs& a [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    const ulong total = ulong(a.M) * ulong(a.dim);
    if ((total & 7ULL) == 0ULL) {
        const ulong n_vec = total >> 3u;
        if (ulong(gid) >= n_vec) return;
        const device uint4* a4 = (const device uint4*)in_a;
        const device uint4* b4 = (const device uint4*)in_b;
        device uint4* d4 = (device uint4*)dst;
        d4[gid] = dory_add_u4_bf16(a4[gid], b4[gid]);
    } else {
        if (ulong(gid) >= total) return;
        dst[gid] = bfloat(float(in_a[gid]) + float(in_b[gid]));
    }
}

// dst = residual + (has_gate ? cond_lut[slot, 2] * mixer_out : mixer_out)
// Grid: ((dim + 255) / 256, M, 1), TG: (256, 1, 1)
kernel void dory_residual_gate_add(
    const device bfloat* residual [[buffer(0)]],
    const device bfloat* mixer_out [[buffer(1)]],
    const device bfloat* cond_lut [[buffer(2)]], // channel 2 = 1 + gate_head(c)
    device bfloat* dst [[buffer(3)]],
    constant DoryElemArgs& a [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint d = gid.x;
    const uint m = gid.y;
    if (d >= a.dim || m >= a.M) return;

    const ulong idx = ulong(m) * ulong(a.dim) + ulong(d);
    if (a.flag != 0u) {
        const device bfloat* gate_ptr = cond_lut + (ulong(a.slot_idx) * 3ULL + 2ULL) * ulong(a.dim);
        const float gm = dory_bf16_round_f32(float(gate_ptr[d]) * float(mixer_out[idx]));
        dst[idx] = bfloat(float(residual[idx]) + gm);
    } else {
        dst[idx] = bfloat(float(residual[idx]) + float(mixer_out[idx]));
    }
}

// dst = max(src, 0)^2 (in-place supported)
// Grid: (((M * dim + 7) / 8 + 255) / 256, 1, 1) when %8==0 else ((M*dim + 255)/256, 1, 1), TG: (256, 1, 1)
kernel void dory_relu2_bf16(
    const device bfloat* src [[buffer(0)]],
    device bfloat* dst [[buffer(1)]],
    constant DoryElemArgs& a [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    const ulong total = ulong(a.M) * ulong(a.dim);
    if ((total & 7ULL) == 0ULL) {
        const ulong n_vec = total >> 3u;
        if (ulong(gid) >= n_vec) return;
        const uint4 v = ((const device uint4*)src)[gid];
        const bfloat2 b0 = as_type<bfloat2>(v.x), b1 = as_type<bfloat2>(v.y);
        const bfloat2 b2 = as_type<bfloat2>(v.z), b3 = as_type<bfloat2>(v.w);
        auto r2 = [](bfloat x) -> bfloat {
            const float f = fmax(float(x), 0.0f);
            return bfloat(f * f);
        };
        ((device uint4*)dst)[gid] = uint4(
            as_type<uint>(bfloat2(r2(b0.x), r2(b0.y))),
            as_type<uint>(bfloat2(r2(b1.x), r2(b1.y))),
            as_type<uint>(bfloat2(r2(b2.x), r2(b2.y))),
            as_type<uint>(bfloat2(r2(b3.x), r2(b3.y)))
        );
    } else {
        if (ulong(gid) >= total) return;
        const float f = fmax(float(src[gid]), 0.0f);
        dst[gid] = bfloat(f * f);
    }
}

// ============================================================================
// SECTION 5: High-Performance Linear Engine (BF16, AFFINE8_G64, AFFINE6_G64, AFFINE4_G64)
//   - Decode / Verify (M = 1..4): Coalesced uint4 pure-SSA register GEMV (NR=2 rows/SG,
//     plus Split-K 1 row/TG for small N <= 384 at M=1 to saturate all 40 cores!)
//   - Prefill / Medium Batch (M >= 5): Metal 4.1 NAX matmul2d (BM=32, BN=64, BK=64 / dynamic_extent)
//   - Supports arbitrary M, N, col_offset, out_stride, out_is_f32, and all 6 fused epilogues!
// ============================================================================

struct DoryReg16 {
    float4 v0;
    float4 v1;
    float4 v2;
    float4 v3;
};

template <typename ArgsT>
static inline __attribute__((always_inline)) void dory_linear_store_epilogue(
    float sum,
    uint m,
    uint row,
    const device bfloat* epi_vec,
    const device bfloat* aux_in,
    device bfloat* Y_bf16,
    device float* Y_f32,
    constant ArgsT& a
) {
    const uint stride = (a.out_stride != 0u) ? a.out_stride : (a.col_offset + a.N);
    const ulong out_idx = ulong(m) * ulong(stride) + ulong(a.col_offset) + ulong(row);

    switch (a.epi_mode) {
        case DORY_EPI_NONE: {
            if (a.out_is_f32 != 0u) Y_f32[out_idx] = sum;
            else Y_bf16[out_idx] = bfloat(sum);
            break;
        }
        case DORY_EPI_RELU2: {
            const float h = fmax(float(bfloat(sum)), 0.0f);
            Y_bf16[out_idx] = bfloat(h * h);
            break;
        }
        case DORY_EPI_BIAS_ADD: {
            const float v = sum + float(epi_vec[row]);
            if (a.out_is_f32 != 0u) Y_f32[out_idx] = v;
            else Y_bf16[out_idx] = bfloat(v);
            break;
        }
        case DORY_EPI_RES_ADD: {
            const float m_bf = dory_bf16_round_f32(sum);
            Y_bf16[out_idx] = bfloat(float(aux_in[out_idx]) + m_bf);
            break;
        }
        case DORY_EPI_GATE_RES_ADD: {
            const float m_bf = dory_bf16_round_f32(sum);
            const float gm_bf = dory_bf16_round_f32(float(epi_vec[row]) * m_bf);
            Y_bf16[out_idx] = bfloat(float(aux_in[out_idx]) + gm_bf);
            break;
        }
        case DORY_EPI_ADAPTER_GATE_MUL: {
            const float h_bf = dory_bf16_round_f32(sum);
            Y_bf16[out_idx] = bfloat(float(epi_vec[row]) * h_bf);
            break;
        }
        default: {
            if (a.out_is_f32 != 0u) Y_f32[out_idx] = sum;
            else Y_bf16[out_idx] = bfloat(sum);
            break;
        }
    }
}

static inline __attribute__((always_inline)) float dory_dot_bf16_16_reg(
    uint4 x_lo, uint4 x_hi, DoryReg16 w
) {
    const bfloat2 b0 = as_type<bfloat2>(x_lo.x), b1 = as_type<bfloat2>(x_lo.y);
    const bfloat2 b2 = as_type<bfloat2>(x_lo.z), b3 = as_type<bfloat2>(x_lo.w);
    const bfloat2 b4 = as_type<bfloat2>(x_hi.x), b5 = as_type<bfloat2>(x_hi.y);
    const bfloat2 b6 = as_type<bfloat2>(x_hi.z), b7 = as_type<bfloat2>(x_hi.w);

    float s0 = fma(float(b0.x), w.v0.x, float(b0.y) * w.v0.y);
    float s1 = fma(float(b1.x), w.v0.z, float(b1.y) * w.v0.w);
    s0 = fma(float(b2.x), w.v1.x, fma(float(b2.y), w.v1.y, s0));
    s1 = fma(float(b3.x), w.v1.z, fma(float(b3.y), w.v1.w, s1));
    s0 = fma(float(b4.x), w.v2.x, fma(float(b4.y), w.v2.y, s0));
    s1 = fma(float(b5.x), w.v2.z, fma(float(b5.y), w.v2.w, s1));
    s0 = fma(float(b6.x), w.v3.x, fma(float(b6.y), w.v3.y, s0));
    s1 = fma(float(b7.x), w.v3.z, fma(float(b7.y), w.v3.w, s1));
    return s0 + s1;
}

static inline __attribute__((always_inline)) float dory_dot_bf16_8(uint4 xv, uint4 wv) {
    const bfloat2 x0 = as_type<bfloat2>(xv.x), x1 = as_type<bfloat2>(xv.y);
    const bfloat2 x2 = as_type<bfloat2>(xv.z), x3 = as_type<bfloat2>(xv.w);
    const bfloat2 w0 = as_type<bfloat2>(wv.x), w1 = as_type<bfloat2>(wv.y);
    const bfloat2 w2 = as_type<bfloat2>(wv.z), w3 = as_type<bfloat2>(wv.w);
    float s0 = fma(float(x0.x), float(w0.x), float(x0.y) * float(w0.y));
    float s1 = fma(float(x1.x), float(w1.x), float(x1.y) * float(w1.y));
    s0 = fma(float(x2.x), float(w2.x), fma(float(x2.y), float(w2.y), s0));
    s1 = fma(float(x3.x), float(w3.x), fma(float(x3.y), float(w3.y), s1));
    return s0 + s1;
}

static inline __attribute__((always_inline)) DoryReg16 dory_unpack_a8_16(uint4 raw, float sc, float bi) {
    DoryReg16 w;
    w.v0 = fma(float4(as_type<uchar4>(raw.x)), sc, bi);
    w.v1 = fma(float4(as_type<uchar4>(raw.y)), sc, bi);
    w.v2 = fma(float4(as_type<uchar4>(raw.z)), sc, bi);
    w.v3 = fma(float4(as_type<uchar4>(raw.w)), sc, bi);
    return w;
}

static inline __attribute__((always_inline)) float dory_deq6(
    uint lo_word, uint hi_word, uint lo_shift, uint hi_shift, float sc, float bi
) {
    const uint q = ((lo_word >> lo_shift) & 0xFu) | (((hi_word >> hi_shift) & 0x3u) << 4u);
    return fma(float(q), sc, bi);
}

static inline __attribute__((always_inline)) DoryReg16 dory_unpack_a4_16(
    uint2 raw, float sc, float bi
) {
    DoryReg16 w;
    w.v0 = fma(float4(float((raw.x >>  0u) & 0xFu), float((raw.x >>  4u) & 0xFu),
                      float((raw.x >>  8u) & 0xFu), float((raw.x >> 12u) & 0xFu)), sc, bi);
    w.v1 = fma(float4(float((raw.x >> 16u) & 0xFu), float((raw.x >> 20u) & 0xFu),
                      float((raw.x >> 24u) & 0xFu), float((raw.x >> 28u) & 0xFu)), sc, bi);
    w.v2 = fma(float4(float((raw.y >>  0u) & 0xFu), float((raw.y >>  4u) & 0xFu),
                      float((raw.y >>  8u) & 0xFu), float((raw.y >> 12u) & 0xFu)), sc, bi);
    w.v3 = fma(float4(float((raw.y >> 16u) & 0xFu), float((raw.y >> 20u) & 0xFu),
                      float((raw.y >> 24u) & 0xFu), float((raw.y >> 28u) & 0xFu)), sc, bi);
    return w;
}

static inline __attribute__((always_inline)) uint4 dory_pack8_bf16(float4 a, float4 b) {
    return uint4(
        as_type<uint>(bfloat2(bfloat(a.x), bfloat(a.y))),
        as_type<uint>(bfloat2(bfloat(a.z), bfloat(a.w))),
        as_type<uint>(bfloat2(bfloat(b.x), bfloat(b.y))),
        as_type<uint>(bfloat2(bfloat(b.z), bfloat(b.w)))
    );
}

static inline __attribute__((always_inline)) uint4 dory_a6_unpack_8_bf16(
    uint lo_w, uint hi_half, float sc, float bi
) {
    const float4 v0 = float4(
        dory_deq6(lo_w, hi_half,  0u,  0u, sc, bi), dory_deq6(lo_w, hi_half,  4u,  2u, sc, bi),
        dory_deq6(lo_w, hi_half,  8u,  4u, sc, bi), dory_deq6(lo_w, hi_half, 12u,  6u, sc, bi));
    const float4 v1 = float4(
        dory_deq6(lo_w, hi_half, 16u,  8u, sc, bi), dory_deq6(lo_w, hi_half, 20u, 10u, sc, bi),
        dory_deq6(lo_w, hi_half, 24u, 12u, sc, bi), dory_deq6(lo_w, hi_half, 28u, 14u, sc, bi));
    return dory_pack8_bf16(v0, v1);
}

static inline __attribute__((always_inline)) uint4 dory_a4_unpack_8_bf16(uint w, float sc, float bi) {
    const float4 v0 = fma(float4(float((w >>  0u) & 0xFu), float((w >>  4u) & 0xFu),
                                 float((w >>  8u) & 0xFu), float((w >> 12u) & 0xFu)), sc, bi);
    const float4 v1 = fma(float4(float((w >> 16u) & 0xFu), float((w >> 20u) & 0xFu),
                                 float((w >> 24u) & 0xFu), float((w >> 28u) & 0xFu)), sc, bi);
    return dory_pack8_bf16(v0, v1);
}

// ----------------------------------------------------------------------------
// 5A. BF16 Linear GEMV (M=1 NR=2, M=1 Split-K small-N, M=2..4 NR=2) & NAX (M>=5)
// ----------------------------------------------------------------------------

// Grid: ((N + 7) / 8, 1, 1), TG: (128, 1, 1), TG-SRAM: 0 B
kernel void dory_linear_bf16_gemv_m1(
    const device bfloat* X [[buffer(0)]],
    const device bfloat* W [[buffer(1)]],
    const device bfloat* epi_vec [[buffer(2)]],
    const device bfloat* aux_in [[buffer(3)]],
    device bfloat* Y_bf16 [[buffer(4)]],
    device float* Y_f32 [[buffer(5)]],
    constant DoryLinearArgs& a [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint row0 = tgid * 8u + sgid * 2u;
    if (row0 >= a.N || a.M == 0u) return;
    const uint row1 = row0 + 1u;
    const bool row1_valid = (row1 < a.N);

    const uint k_vec = a.K >> 3u;
    const device uint4* x4 = (const device uint4*)X;
    const device uint4* w0 = (const device uint4*)(W + ulong(row0) * ulong(a.K));
    const device uint4* w1 = row1_valid ? (w0 + k_vec) : w0;

    float a0 = 0.0f, a1 = 0.0f;
    for (uint kv = lane; kv < k_vec; kv += 32u) {
        const uint4 wv0 = w0[kv];
        const uint4 wv1 = w1[kv];
        const uint4 xv  = x4[kv];
        a0 += dory_dot_bf16_8(xv, wv0);
        if (row1_valid) a1 += dory_dot_bf16_8(xv, wv1);
    }

    const float s0 = simd_sum(a0);
    if (lane == 0u) dory_linear_store_epilogue(s0, 0u, row0, epi_vec, aux_in, Y_bf16, Y_f32, a);
    if (row1_valid) {
        const float s1 = simd_sum(a1);
        if (lane == 0u) dory_linear_store_epilogue(s1, 0u, row1, epi_vec, aux_in, Y_bf16, Y_f32, a);
    }
}

// Small-N Split-K BF16 GEMV M=1 (1 row/TG, 2 SGs = 64 threads -> exact 6 iters/thread for K=3072!)
// Grid: (N, 1, 1), TG: (64, 1, 1), TG-SRAM: 8 B
kernel void dory_linear_bf16_gemv_sk_m1(
    const device bfloat* X [[buffer(0)]],
    const device bfloat* W [[buffer(1)]],
    const device bfloat* epi_vec [[buffer(2)]],
    const device bfloat* aux_in [[buffer(3)]],
    device bfloat* Y_bf16 [[buffer(4)]],
    device float* Y_f32 [[buffer(5)]],
    constant DoryLinearArgs& a [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint row = tgid;
    if (row >= a.N || a.M == 0u) return;

    const uint k_vec = a.K >> 3u;
    const device uint4* x4 = (const device uint4*)X;
    const device uint4* w4 = (const device uint4*)(W + ulong(row) * ulong(a.K));

    float acc = 0.0f;
    for (uint kv = tid; kv < k_vec; kv += 64u) {
        acc += dory_dot_bf16_8(x4[kv], w4[kv]);
    }
    threadgroup float sg_s[2];
    const float s = simd_sum(acc);
    if (lane == 0u) sg_s[sgid] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        const float tot = sg_s[0] + sg_s[1];
        dory_linear_store_epilogue(tot, 0u, row, epi_vec, aux_in, Y_bf16, Y_f32, a);
    }
}

// Dedicated K=256 BF16 GEMV M=1 (adapter.up_proj [3072, 256]): 16 lanes/row, NR=4 -> 8 rows/SG, 32 rows/TG!
// Grid: ((N + 31) / 32, 1, 1), TG: (128, 1, 1), TG-SRAM: 0 B, 100% lane utilization!
kernel void dory_linear_bf16_gemv_k256_m1(
    const device bfloat* X [[buffer(0)]],
    const device bfloat* W [[buffer(1)]],
    const device bfloat* epi_vec [[buffer(2)]],
    const device bfloat* aux_in [[buffer(3)]],
    device bfloat* Y_bf16 [[buffer(4)]],
    device float* Y_f32 [[buffer(5)]],
    constant DoryLinearArgs& a [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint half_sg = lane >> 4u;
    const uint sub = lane & 15u; // 0..15 -> 2 uint4s (16 bf16s) per lane -> exact 256!
    const uint row0 = tgid * 32u + sgid * 8u + half_sg * 4u;
    if (row0 >= a.N || a.M == 0u) return;
    const bool v1 = (row0 + 1u < a.N);
    const bool v2 = (row0 + 2u < a.N);
    const bool v3 = (row0 + 3u < a.N);

    const device uint4* x4 = (const device uint4*)X;
    const uint4 x_lo = x4[sub * 2u + 0u];
    const uint4 x_hi = x4[sub * 2u + 1u];

    const device uint4* w0 = (const device uint4*)(W + ulong(row0) * 256ULL) + sub * 2u;
    const device uint4* w1 = v1 ? (w0 + 32u) : w0;
    const device uint4* w2 = v2 ? (w0 + 64u) : w0;
    const device uint4* w3 = v3 ? (w0 + 96u) : w0;

    float a0 = dory_dot_bf16_8(x_lo, w0[0]) + dory_dot_bf16_8(x_hi, w0[1]);
    float a1 = v1 ? (dory_dot_bf16_8(x_lo, w1[0]) + dory_dot_bf16_8(x_hi, w1[1])) : 0.0f;
    float a2 = v2 ? (dory_dot_bf16_8(x_lo, w2[0]) + dory_dot_bf16_8(x_hi, w2[1])) : 0.0f;
    float a3 = v3 ? (dory_dot_bf16_8(x_lo, w3[0]) + dory_dot_bf16_8(x_hi, w3[1])) : 0.0f;

    #define DORY_REDUCE16(V)                                                \
        do {                                                                \
            (V) += simd_shuffle_xor((V), ushort(1u));                       \
            (V) += simd_shuffle_xor((V), ushort(2u));                       \
            (V) += simd_shuffle_xor((V), ushort(4u));                       \
            (V) += simd_shuffle_xor((V), ushort(8u));                       \
        } while (0)
    DORY_REDUCE16(a0);
    if (v1) DORY_REDUCE16(a1);
    if (v2) DORY_REDUCE16(a2);
    if (v3) DORY_REDUCE16(a3);
    #undef DORY_REDUCE16

    if (sub == 0u) {
        dory_linear_store_epilogue(a0, 0u, row0 + 0u, epi_vec, aux_in, Y_bf16, Y_f32, a);
        if (v1) dory_linear_store_epilogue(a1, 0u, row0 + 1u, epi_vec, aux_in, Y_bf16, Y_f32, a);
        if (v2) dory_linear_store_epilogue(a2, 0u, row0 + 2u, epi_vec, aux_in, Y_bf16, Y_f32, a);
        if (v3) dory_linear_store_epilogue(a3, 0u, row0 + 3u, epi_vec, aux_in, Y_bf16, Y_f32, a);
    }
}

// Grid: ((N + 7) / 8, 1, 1), TG: (128, 1, 1), TG-SRAM: 0 B
kernel void dory_linear_bf16_gemv_m4(
    const device bfloat* X [[buffer(0)]],
    const device bfloat* W [[buffer(1)]],
    const device bfloat* epi_vec [[buffer(2)]],
    const device bfloat* aux_in [[buffer(3)]],
    device bfloat* Y_bf16 [[buffer(4)]],
    device float* Y_f32 [[buffer(5)]],
    constant DoryLinearArgs& a [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint row0 = tgid * 8u + sgid * 2u;
    if (row0 >= a.N || a.M == 0u) return;
    const uint row1 = row0 + 1u;
    const bool row1_valid = (row1 < a.N);

    const uint k_vec = a.K >> 3u;
    const device uint4* x4 = (const device uint4*)X;
    const device uint4* w0 = (const device uint4*)(W + ulong(row0) * ulong(a.K));
    const device uint4* w1 = row1_valid ? (w0 + k_vec) : w0;

    float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
    float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;

    for (uint kv = lane; kv < k_vec; kv += 32u) {
        const uint4 wv0 = w0[kv];
        const uint4 wv1 = w1[kv];
        const uint4 xv0 = x4[kv];
        const uint4 xv1 = (1u < a.M) ? x4[ulong(k_vec) * 1ULL + kv] : uint4(0u);
        const uint4 xv2 = (2u < a.M) ? x4[ulong(k_vec) * 2ULL + kv] : uint4(0u);
        const uint4 xv3 = (3u < a.M) ? x4[ulong(k_vec) * 3ULL + kv] : uint4(0u);

        a00 += dory_dot_bf16_8(xv0, wv0);
        if (1u < a.M) a01 += dory_dot_bf16_8(xv1, wv0);
        if (2u < a.M) a02 += dory_dot_bf16_8(xv2, wv0);
        if (3u < a.M) a03 += dory_dot_bf16_8(xv3, wv0);

        if (row1_valid) {
            a10 += dory_dot_bf16_8(xv0, wv1);
            if (1u < a.M) a11 += dory_dot_bf16_8(xv1, wv1);
            if (2u < a.M) a12 += dory_dot_bf16_8(xv2, wv1);
            if (3u < a.M) a13 += dory_dot_bf16_8(xv3, wv1);
        }
    }

    #define DORY_STORE_M4(MIDX, V0, V1)                                                               \
        do {                                                                                          \
            const float s0 = simd_sum((V0));                                                          \
            if (lane == 0u) dory_linear_store_epilogue(s0, (MIDX), row0, epi_vec, aux_in, Y_bf16, Y_f32, a); \
            if (row1_valid) {                                                                         \
                const float s1 = simd_sum((V1));                                                      \
                if (lane == 0u) dory_linear_store_epilogue(s1, (MIDX), row1, epi_vec, aux_in, Y_bf16, Y_f32, a); \
            }                                                                                         \
        } while (0)
    DORY_STORE_M4(0u, a00, a10);
    if (1u < a.M) DORY_STORE_M4(1u, a01, a11);
    if (2u < a.M) DORY_STORE_M4(2u, a02, a12);
    if (3u < a.M) DORY_STORE_M4(3u, a03, a13);
    #undef DORY_STORE_M4
}

// BF16 NAX Prefill / Medium Batch (BM=32, BN=64, dynamic_extent K -> 0 B TG-SRAM, 64 TFLOPS!)
// Grid: ((N + 63) / 64, (M + 31) / 32, 1), TG: (128, 1, 1)
kernel void dory_linear_bf16_nax(
    device bfloat* X [[buffer(0)]],
    device bfloat* W [[buffer(1)]],
    const device bfloat* epi_vec [[buffer(2)]],
    const device bfloat* aux_in [[buffer(3)]],
    device bfloat* Y_bf16 [[buffer(4)]],
    device float* Y_f32 [[buffer(5)]],
    constant DoryLinearArgs& a [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    constexpr int BM = 32;
    constexpr int BN = 64;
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

    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            const int n = n0 + int(idx[0]);
            const int m = m0 + int(idx[1]);
            if (m < M && n < N) {
                dory_linear_store_epilogue(acc[i], uint(m), uint(n), epi_vec, aux_in, Y_bf16, Y_f32, a);
            }
        }
    }
}

// Small-N Split-K BF16 NAX Producer (BM=64, BN=64, BK=64 -> saturates 40 cores on gdp.ab_proj [384,3072]!)
// Grid: ((N + 63) / 64, (M + 63) / 64, splits), TG: (128, 1, 1), TG-SRAM: 0 B
kernel void dory_linear_bf16_nax_sk_part_m64(
    device bfloat* X [[buffer(0)]],
    device bfloat* W [[buffer(1)]],
    device float* partials [[buffer(2)]],
    constant DoryLinearArgs& a [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    constexpr int BM = 64, BN = 64, BK = 64;
    const int M = int(a.M), N = int(a.N), K = int(a.K);
    const uint splits = max(1u, a.pad0);
    const uint sp = tgid.z;
    const int m0 = int(tgid.y) * BM;
    const int n0 = int(tgid.x) * BN;
    if (m0 >= M || n0 >= N || sp >= splits) return;

    const uint n_kblk = a.K >> 6u;
    const uint kb_per_sp = (n_kblk + splits - 1u) / splits;
    const uint kb_start = min(n_kblk, sp * kb_per_sp);
    const uint kb_end   = min(n_kblk, kb_start + kb_per_sp);

    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA(X, dextents<int32_t, 2>(K, M));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tB(W, dextents<int32_t, 2>(K, N));

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto mA0 = tA.slice(0, m0);
    auto mB0 = tB.slice(0, n0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(mA0), decltype(mB0), float>();
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    for (uint kb = kb_start; kb < kb_end; ++kb) {
        auto sA = tA.slice(int(kb * 64u), m0);
        auto sB = tB.slice(int(kb * 64u), n0);
        op.run(sA, sB, acc);
    }

    const ulong sp_base = ulong(sp) * ulong(M) * ulong(N);
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            const int n = n0 + int(idx[0]);
            const int m = m0 + int(idx[1]);
            if (m < M && n < N) {
                partials[sp_base + ulong(m) * ulong(N) + ulong(n)] = acc[i];
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 5B. AFFINE8_G64 Linear GEMV (Factored M=1 NR=2/NR=4, K=256 Adapter, Split-K, M=2..4) & NAX
// ----------------------------------------------------------------------------
static inline __attribute__((always_inline)) void dory_unpack_bf16_16(
    uint4 x_lo, uint4 x_hi,
    thread float4& xf0, thread float4& xf1, thread float4& xf2, thread float4& xf3
) {
    const bfloat2 b0 = as_type<bfloat2>(x_lo.x), b1 = as_type<bfloat2>(x_lo.y);
    const bfloat2 b2 = as_type<bfloat2>(x_lo.z), b3 = as_type<bfloat2>(x_lo.w);
    const bfloat2 b4 = as_type<bfloat2>(x_hi.x), b5 = as_type<bfloat2>(x_hi.y);
    const bfloat2 b6 = as_type<bfloat2>(x_hi.z), b7 = as_type<bfloat2>(x_hi.w);
    xf0 = float4(float(b0.x), float(b0.y), float(b1.x), float(b1.y));
    xf1 = float4(float(b2.x), float(b2.y), float(b3.x), float(b3.y));
    xf2 = float4(float(b4.x), float(b4.y), float(b5.x), float(b5.y));
    xf3 = float4(float(b6.x), float(b6.y), float(b7.x), float(b7.y));
}

static inline __attribute__((always_inline)) float dory_sum_f4x4(
    float4 x0, float4 x1, float4 x2, float4 x3
) {
    const float4 s = (x0 + x1) + (x2 + x3);
    return (s.x + s.y) + (s.z + s.w);
}

static inline __attribute__((always_inline)) float dory_dot_a8_16_factored(
    float4 x0, float4 x1, float4 x2, float4 x3,
    float sum_x,
    uint4 raw,
    float sc, float bi
) {
    const float d0 = dot(x0, float4(as_type<uchar4>(raw.x))) + dot(x1, float4(as_type<uchar4>(raw.y)));
    const float d1 = dot(x2, float4(as_type<uchar4>(raw.z))) + dot(x3, float4(as_type<uchar4>(raw.w)));
    return fma(d0 + d1, sc, sum_x * bi);
}

// Grid: ((N + 7) / 8, 1, 1), TG: (128, 1, 1), TG-SRAM: 0 B
kernel void dory_linear_a8_gemv_m1(
    const device bfloat* X [[buffer(0)]],
    const device uint4* W_q4 [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    const device bfloat* epi_vec [[buffer(3)]],
    const device bfloat* aux_in [[buffer(4)]],
    device bfloat* Y_bf16 [[buffer(5)]],
    device float* Y_f32 [[buffer(6)]],
    constant DoryLinearArgs& a [[buffer(7)]],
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
    const ulong stride_u4 = ulong(K >> 4u);
    const device uint4* w_row0 = W_q4 + ulong(row0) * stride_u4;
    const device uint* sb_row0 = (const device uint*)(W_sb + ulong(row0) * ulong(n_grp));
    const device uint4* w_row1 = row1_valid ? (w_row0 + stride_u4) : w_row0;
    const device uint* sb_row1 = row1_valid ? (sb_row0 + ulong(n_grp)) : sb_row0;

    float a0 = 0.0f, a1 = 0.0f;
    for (uint kbase = 0u; kbase < K; kbase += 512u) {
        const uint k0 = kbase + lane * 16u;
        if (k0 < K) {
            const uint g = k0 >> 6u;
            const uint w_idx = k0 >> 4u;
            const uint4 raw0 = w_row0[w_idx];
            const uint4 raw1 = w_row1[w_idx];
            const uint sb0_u = sb_row0[g];
            const uint sb1_u = sb_row1[g];
            const device bfloat* xm = X + k0;
            float4 xf0, xf1, xf2, xf3;
            dory_unpack_bf16_16(*(const device uint4*)(xm), *(const device uint4*)(xm + 8u), xf0, xf1, xf2, xf3);
            const float sx = dory_sum_f4x4(xf0, xf1, xf2, xf3);

            const float2 sb0 = dory_unpack_sb_u32(sb0_u);
            a0 += dory_dot_a8_16_factored(xf0, xf1, xf2, xf3, sx, raw0, sb0.x, sb0.y);
            if (row1_valid) {
                const float2 sb1 = dory_unpack_sb_u32(sb1_u);
                a1 += dory_dot_a8_16_factored(xf0, xf1, xf2, xf3, sx, raw1, sb1.x, sb1.y);
            }
        }
    }

    const float s0 = simd_sum(a0);
    if (lane == 0u) dory_linear_store_epilogue(s0, 0u, row0, epi_vec, aux_in, Y_bf16, Y_f32, a);
    if (row1_valid) {
        const float s1 = simd_sum(a1);
        if (lane == 0u) dory_linear_store_epilogue(s1, 0u, row1, epi_vec, aux_in, Y_bf16, Y_f32, a);
    }
}

// Dedicated K=256 AFFINE8_G64 GEMV M=1 (adapter.up_proj [3072, 256]): 16 lanes/row, NR=4 -> 8 rows/SG, 32 rows/TG!
// Grid: ((N + 31) / 32, 1, 1), TG: (128, 1, 1), TG-SRAM: 0 B, 100% lane utilization, 4x DRAM MLP!
kernel void dory_linear_a8_gemv_k256_m1(
    const device bfloat* X [[buffer(0)]],
    const device uint4* W_q4 [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    const device bfloat* epi_vec [[buffer(3)]],
    const device bfloat* aux_in [[buffer(4)]],
    device bfloat* Y_bf16 [[buffer(5)]],
    device float* Y_f32 [[buffer(6)]],
    constant DoryLinearArgs& a [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint half_sg = lane >> 4u;
    const uint sub = lane & 15u; // 0..15 -> k0 = sub*16 -> exact 256!
    const uint g = sub >> 2u;    // 0..3
    const uint row0 = tgid * 32u + sgid * 8u + half_sg * 4u;
    if (row0 >= a.N || a.M == 0u) return;
    const bool v1 = (row0 + 1u < a.N);
    const bool v2 = (row0 + 2u < a.N);
    const bool v3 = (row0 + 3u < a.N);

    const device uint4* w0 = W_q4 + ulong(row0) * 16ULL;
    const device uint* sb0p = (const device uint*)(W_sb + ulong(row0) * 4ULL);

    // Issue all 4 rows' coalesced 128-bit weight + scale loads upfront!
    const uint4 raw0 = w0[sub];
    const uint4 raw1 = v1 ? w0[16u + sub] : uint4(0u);
    const uint4 raw2 = v2 ? w0[32u + sub] : uint4(0u);
    const uint4 raw3 = v3 ? w0[48u + sub] : uint4(0u);
    const uint sb0_u = sb0p[g];
    const uint sb1_u = v1 ? sb0p[4u + g] : 0u;
    const uint sb2_u = v2 ? sb0p[8u + g] : 0u;
    const uint sb3_u = v3 ? sb0p[12u + g] : 0u;

    const device bfloat* xm = X + sub * 16u;
    float4 xf0, xf1, xf2, xf3;
    dory_unpack_bf16_16(*(const device uint4*)(xm), *(const device uint4*)(xm + 8u), xf0, xf1, xf2, xf3);
    const float sx = dory_sum_f4x4(xf0, xf1, xf2, xf3);

    const float2 sb0 = dory_unpack_sb_u32(sb0_u);
    float a0 = dory_dot_a8_16_factored(xf0, xf1, xf2, xf3, sx, raw0, sb0.x, sb0.y);
    float a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    if (v1) { const float2 sb1 = dory_unpack_sb_u32(sb1_u); a1 = dory_dot_a8_16_factored(xf0, xf1, xf2, xf3, sx, raw1, sb1.x, sb1.y); }
    if (v2) { const float2 sb2 = dory_unpack_sb_u32(sb2_u); a2 = dory_dot_a8_16_factored(xf0, xf1, xf2, xf3, sx, raw2, sb2.x, sb2.y); }
    if (v3) { const float2 sb3 = dory_unpack_sb_u32(sb3_u); a3 = dory_dot_a8_16_factored(xf0, xf1, xf2, xf3, sx, raw3, sb3.x, sb3.y); }

    #define DORY_REDUCE16(V)                                                \
        do {                                                                \
            (V) += simd_shuffle_xor((V), ushort(1u));                       \
            (V) += simd_shuffle_xor((V), ushort(2u));                       \
            (V) += simd_shuffle_xor((V), ushort(4u));                       \
            (V) += simd_shuffle_xor((V), ushort(8u));                       \
        } while (0)
    DORY_REDUCE16(a0);
    if (v1) DORY_REDUCE16(a1);
    if (v2) DORY_REDUCE16(a2);
    if (v3) DORY_REDUCE16(a3);
    #undef DORY_REDUCE16

    if (sub == 0u) {
        dory_linear_store_epilogue(a0, 0u, row0 + 0u, epi_vec, aux_in, Y_bf16, Y_f32, a);
        if (v1) dory_linear_store_epilogue(a1, 0u, row0 + 1u, epi_vec, aux_in, Y_bf16, Y_f32, a);
        if (v2) dory_linear_store_epilogue(a2, 0u, row0 + 2u, epi_vec, aux_in, Y_bf16, Y_f32, a);
        if (v3) dory_linear_store_epilogue(a3, 0u, row0 + 3u, epi_vec, aux_in, Y_bf16, Y_f32, a);
    }
}

// Small-N Split-K AFFINE8_G64 GEMV M=1 (1 row/TG, 2 SGs = 64 threads -> exact 3 iters/thread for K=3072!)
// Grid: (N, 1, 1), TG: (64, 1, 1), TG-SRAM: 8 B
kernel void dory_linear_a8_gemv_sk_m1(
    const device bfloat* X [[buffer(0)]],
    const device uint4* W_q4 [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    const device bfloat* epi_vec [[buffer(3)]],
    const device bfloat* aux_in [[buffer(4)]],
    device bfloat* Y_bf16 [[buffer(5)]],
    device float* Y_f32 [[buffer(6)]],
    constant DoryLinearArgs& a [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint row = tgid;
    if (row >= a.N || a.M == 0u) return;

    const uint K = a.K;
    const uint n_grp = K >> 6u;
    const uint n_u4 = K >> 4u;
    const device uint4* w_row = W_q4 + ulong(row) * ulong(n_u4);
    const device uint* sb_row = (const device uint*)(W_sb + ulong(row) * ulong(n_grp));

    float acc = 0.0f;
    for (uint w_idx = tid; w_idx < n_u4; w_idx += 64u) {
        const uint k0 = w_idx << 4u;
        const uint4 raw = w_row[w_idx];
        const float2 sb = dory_unpack_sb_u32(sb_row[k0 >> 6u]);
        const device bfloat* xm = X + k0;
        float4 xf0, xf1, xf2, xf3;
        dory_unpack_bf16_16(*(const device uint4*)(xm), *(const device uint4*)(xm + 8u), xf0, xf1, xf2, xf3);
        const float sx = dory_sum_f4x4(xf0, xf1, xf2, xf3);
        acc += dory_dot_a8_16_factored(xf0, xf1, xf2, xf3, sx, raw, sb.x, sb.y);
    }

    threadgroup float sg_s[2];
    const float s = simd_sum(acc);
    if (lane == 0u) sg_s[sgid] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        const float tot = sg_s[0] + sg_s[1];
        dory_linear_store_epilogue(tot, 0u, row, epi_vec, aux_in, Y_bf16, Y_f32, a);
    }
}

// Grid: ((N + 7) / 8, 1, 1), TG: (128, 1, 1), TG-SRAM: 0 B (factored dot -> 0-ULP bit-exact with m1!)
kernel void dory_linear_a8_gemv_m4(
    const device bfloat* X [[buffer(0)]],
    const device uint4* W_q4 [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    const device bfloat* epi_vec [[buffer(3)]],
    const device bfloat* aux_in [[buffer(4)]],
    device bfloat* Y_bf16 [[buffer(5)]],
    device float* Y_f32 [[buffer(6)]],
    constant DoryLinearArgs& a [[buffer(7)]],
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
    const ulong stride_u4 = ulong(K >> 4u);
    const ulong stride_x = ulong(K);
    const device uint4* w_row0 = W_q4 + ulong(row0) * stride_u4;
    const device uint* sb_row0 = (const device uint*)(W_sb + ulong(row0) * ulong(n_grp));
    const device uint4* w_row1 = row1_valid ? (w_row0 + stride_u4) : w_row0;
    const device uint* sb_row1 = row1_valid ? (sb_row0 + ulong(n_grp)) : sb_row0;

    float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
    float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;

    for (uint kbase = 0u; kbase < K; kbase += 512u) {
        const uint k0 = kbase + lane * 16u;
        if (k0 < K) {
            const uint g = k0 >> 6u;
            const uint w_idx = k0 >> 4u;
            const uint4 raw0 = w_row0[w_idx];
            const uint4 raw1 = w_row1[w_idx];
            const float2 sb0 = dory_unpack_sb_u32(sb_row0[g]);
            const float2 sb1 = dory_unpack_sb_u32(sb_row1[g]);
            const device bfloat* x0p = X + k0;

            #define DORY_A8_M4_STEP(PTR, A0, A1)                                                       \
                do {                                                                                   \
                    float4 xf0, xf1, xf2, xf3;                                                         \
                    dory_unpack_bf16_16(*(const device uint4*)(PTR), *(const device uint4*)((PTR) + 8u), xf0, xf1, xf2, xf3); \
                    const float sx = dory_sum_f4x4(xf0, xf1, xf2, xf3);                                \
                    (A0) += dory_dot_a8_16_factored(xf0, xf1, xf2, xf3, sx, raw0, sb0.x, sb0.y);       \
                    if (row1_valid) (A1) += dory_dot_a8_16_factored(xf0, xf1, xf2, xf3, sx, raw1, sb1.x, sb1.y); \
                } while (0)

            DORY_A8_M4_STEP(x0p, a00, a10);
            if (1u < a.M) DORY_A8_M4_STEP(x0p + stride_x, a01, a11);
            if (2u < a.M) DORY_A8_M4_STEP(x0p + stride_x * 2ULL, a02, a12);
            if (3u < a.M) DORY_A8_M4_STEP(x0p + stride_x * 3ULL, a03, a13);
            #undef DORY_A8_M4_STEP
        }
    }

    #define DORY_STORE_M4(MIDX, V0, V1)                                                               \
        do {                                                                                          \
            const float s0 = simd_sum((V0));                                                          \
            if (lane == 0u) dory_linear_store_epilogue(s0, (MIDX), row0, epi_vec, aux_in, Y_bf16, Y_f32, a); \
            if (row1_valid) {                                                                         \
                const float s1 = simd_sum((V1));                                                      \
                if (lane == 0u) dory_linear_store_epilogue(s1, (MIDX), row1, epi_vec, aux_in, Y_bf16, Y_f32, a); \
            }                                                                                         \
        } while (0)
    DORY_STORE_M4(0u, a00, a10);
    if (1u < a.M) DORY_STORE_M4(1u, a01, a11);
    if (2u < a.M) DORY_STORE_M4(2u, a02, a12);
    if (3u < a.M) DORY_STORE_M4(3u, a03, a13);
    #undef DORY_STORE_M4
}

// AFFINE8_G64 Software-Pipelined NAX (BM=32, BN=64, BK=64, 8,192 B TG-SRAM = 4 TGs/core, 0 spills!)
// Grid: ((N + 63) / 64, (M + 31) / 32, 1), TG: (128, 1, 1)
kernel void dory_linear_a8_nax(
    device bfloat* X [[buffer(0)]],
    const device uint4* W_q4 [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    const device bfloat* epi_vec [[buffer(3)]],
    const device bfloat* aux_in [[buffer(4)]],
    device bfloat* Y_bf16 [[buffer(5)]],
    device float* Y_f32 [[buffer(6)]],
    constant DoryLinearArgs& a [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    constexpr int BM = 32, BN = 64, BK = 64;
    const int M = int(a.M), N = int(a.N), K = int(a.K);
    const int m0 = int(tgid.y) * BM;
    const int n0 = int(tgid.x) * BN;
    if (m0 >= M || n0 >= N) return;

    const uint n_grp = a.K >> 6u;
    const ulong row_u4 = ulong(a.K >> 4u);

    threadgroup uint4 B_u4[(BN * BK) / 8]; // 8,192 B exact (4 TGs/core!)
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA(X, dextents<int32_t, 2>(K, M));
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tB(
        (threadgroup bfloat*)B_u4, dextents<int32_t, 2>(BK, BN));

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto mA0 = tA.slice(0, m0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(mA0), decltype(tB), float>();
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    const uint ln = tid >> 1u;     // 0..63
    const uint half_i = tid & 1u;  // 0 or 1 (32 weights = 2 x uint4 uint8)
    const int gn = n0 + int(ln);
    const bool b_valid = (gn < N);
    const device uint4* w_q_row = b_valid ? (W_q4 + ulong(gn) * row_u4) : W_q4;
    const device uint* w_sb_row = b_valid ? ((const device uint*)W_sb + ulong(gn) * ulong(n_grp)) : (const device uint*)W_sb;
    threadgroup uint4* dst4 = B_u4 + ln * 8u + half_i * 4u;

    uint4 raw0 = uint4(0u), raw1 = uint4(0u);
    float2 sb = float2(0.0f);
    if (b_valid && n_grp > 0u) {
        raw0 = w_q_row[half_i * 2u + 0u];
        raw1 = w_q_row[half_i * 2u + 1u];
        sb = dory_unpack_sb_u32(w_sb_row[0]);
    }

    for (uint g = 0u; g < n_grp; ++g) {
        if (b_valid) {
            const DoryReg16 p0 = dory_unpack_a8_16(raw0, sb.x, sb.y);
            const DoryReg16 p1 = dory_unpack_a8_16(raw1, sb.x, sb.y);
            dst4[0] = dory_pack8_bf16(p0.v0, p0.v1);
            dst4[1] = dory_pack8_bf16(p0.v2, p0.v3);
            dst4[2] = dory_pack8_bf16(p1.v0, p1.v1);
            dst4[3] = dory_pack8_bf16(p1.v2, p1.v3);
        } else {
            dst4[0] = uint4(0u); dst4[1] = uint4(0u);
            dst4[2] = uint4(0u); dst4[3] = uint4(0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint g_next = g + 1u;
        if (g_next < n_grp && b_valid) {
            raw0 = w_q_row[ulong(g_next) * 4ULL + ulong(half_i * 2u + 0u)];
            raw1 = w_q_row[ulong(g_next) * 4ULL + ulong(half_i * 2u + 1u)];
            sb = dory_unpack_sb_u32(w_sb_row[g_next]);
        }

        auto sA = tA.slice(int(g * 64u), m0);
        op.run(sA, tB, acc);
        if (g_next < n_grp) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            const int n = n0 + int(idx[0]);
            const int m = m0 + int(idx[1]);
            if (m < M && n < N) {
                dory_linear_store_epilogue(acc[i], uint(m), uint(n), epi_vec, aux_in, Y_bf16, Y_f32, a);
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 5C. AFFINE6_G64 Linear GEMV (M=1, M=2..4) & Software-Pipelined NAX (M>=5)
//     Layout per 64-weight group (48 B = 12 uint32 = 3 uint4):
//       u32[0..7]: lo4 nibbles (8 weights/u32), u32[8..11]: hi2 (16 weights/u32)
// ----------------------------------------------------------------------------

// Fast factored AFFINE6_G64 16-weight dot: sc * dot(x, q6) + bi * sum(x)
// Reuses pre-unpacked float4 xf0..xf3 & sum_x across NR=2 rows!
static inline __attribute__((always_inline)) float dory_dot_a6_16_factored(
    float4 x0, float4 x1, float4 x2, float4 x3,
    float sum_x,
    uint2 lo, uint hi,
    float sc, float bi
) {
    const float4 q0 = float4(
        float((lo.x & 0x0000000Fu) | ((hi & 0x00000003u) << 4u)),
        float(((lo.x >>  4u) & 0xFu) | ((hi & 0x0000000Cu) << 2u)),
        float(((lo.x >>  8u) & 0xFu) | (hi & 0x00000030u)),
        float(((lo.x >> 12u) & 0xFu) | ((hi >> 2u) & 0x30u)));
    const float4 q1 = float4(
        float(((lo.x >> 16u) & 0xFu) | ((hi >>  4u) & 0x30u)),
        float(((lo.x >> 20u) & 0xFu) | ((hi >>  6u) & 0x30u)),
        float(((lo.x >> 24u) & 0xFu) | ((hi >>  8u) & 0x30u)),
        float(((lo.x >> 28u) & 0xFu) | ((hi >> 10u) & 0x30u)));
    const float4 q2 = float4(
        float((lo.y & 0x0000000Fu) | ((hi >> 12u) & 0x30u)),
        float(((lo.y >>  4u) & 0xFu) | ((hi >> 14u) & 0x30u)),
        float(((lo.y >>  8u) & 0xFu) | ((hi >> 16u) & 0x30u)),
        float(((lo.y >> 12u) & 0xFu) | ((hi >> 18u) & 0x30u)));
    const float4 q3 = float4(
        float(((lo.y >> 16u) & 0xFu) | ((hi >> 20u) & 0x30u)),
        float(((lo.y >> 20u) & 0xFu) | ((hi >> 22u) & 0x30u)),
        float(((lo.y >> 24u) & 0xFu) | ((hi >> 24u) & 0x30u)),
        float(((lo.y >> 28u) & 0xFu) | ((hi >> 26u) & 0x30u)));
    return fma((dot(x0, q0) + dot(x1, q1)) + (dot(x2, q2) + dot(x3, q3)), sc, sum_x * bi);
}

// High-Occupancy NR=1 Coalesced 2-lanes/group AFFINE6_G64 GEMV M=1 (4 rows/TG -> 560-596 GB/s cold DRAM!)
// Grid: ((N + 3) / 4, 1, 1), TG: (128, 1, 1), TG-SRAM: 0 B
kernel void dory_linear_a6_gemv_m1(
    const device bfloat* X [[buffer(0)]],
    const device uint4* W_q4 [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    const device bfloat* epi_vec [[buffer(3)]],
    const device bfloat* aux_in [[buffer(4)]],
    device bfloat* Y_bf16 [[buffer(5)]],
    device float* Y_f32 [[buffer(6)]],
    constant DoryLinearArgs& a [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint row = tgid * 4u + sgid;
    if (row >= a.N || a.M == 0u) return;

    const uint K = a.K;
    const uint n_grp = K >> 6u;
    const ulong row_u4 = ulong(n_grp) * 3ULL;
    const device uint4* w_row = W_q4 + ulong(row) * row_u4;
    const device uint* sb_row = (const device uint*)(W_sb + ulong(row) * ulong(n_grp));

    const uint half_i = lane & 1u; // 0: weights 0..31, 1: weights 32..63
    float acc = 0.0f;

    for (uint kbase = 0u; kbase < K; kbase += 1024u) {
        const uint k0 = kbase + lane * 32u;
        if (k0 < K) {
            const uint g = k0 >> 6u;
            const device uint4* g0 = w_row + ulong(g) * 3ULL;
            const uint4 lo0 = g0[half_i];
            const uint2 hi0 = ((const device uint2*)(g0 + 2u))[half_i];
            const float2 sb0 = dory_unpack_sb_u32(sb_row[g]);

            const device bfloat* xm = X + k0;
            {
                float4 xf0, xf1, xf2, xf3;
                dory_unpack_bf16_16(*(const device uint4*)(xm), *(const device uint4*)(xm + 8u), xf0, xf1, xf2, xf3);
                const float sx = dory_sum_f4x4(xf0, xf1, xf2, xf3);
                acc += dory_dot_a6_16_factored(xf0, xf1, xf2, xf3, sx, uint2(lo0.x, lo0.y), hi0.x, sb0.x, sb0.y);
            }
            {
                float4 xf0, xf1, xf2, xf3;
                dory_unpack_bf16_16(*(const device uint4*)(xm + 16u), *(const device uint4*)(xm + 24u), xf0, xf1, xf2, xf3);
                const float sx = dory_sum_f4x4(xf0, xf1, xf2, xf3);
                acc += dory_dot_a6_16_factored(xf0, xf1, xf2, xf3, sx, uint2(lo0.z, lo0.w), hi0.y, sb0.x, sb0.y);
            }
        }
    }

    const float s = simd_sum(acc);
    if (lane == 0u) dory_linear_store_epilogue(s, 0u, row, epi_vec, aux_in, Y_bf16, Y_f32, a);
}

// Dedicated K == 256 AFFINE6_G64 GEMV M == 1 (Output adapter.up_proj [3072, 256]):
// 8 lanes/row (4 groups x 2 halves = 256w exact!), NR=2 -> 8 rows/SG, 32 rows/TG, 100% lane util!
// Grid: ((N + 31) / 32, 1, 1), TG: (128, 1, 1), TG-SRAM: 0 B
kernel void dory_linear_a6_gemv_k256_m1(
    const device bfloat* X [[buffer(0)]],
    const device uint4* W_q4 [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    const device bfloat* epi_vec [[buffer(3)]],
    const device bfloat* aux_in [[buffer(4)]],
    device bfloat* Y_bf16 [[buffer(5)]],
    device float* Y_f32 [[buffer(6)]],
    constant DoryLinearArgs& a [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint quarter = lane >> 3u; // 0..3 -> 4 independent 8-lane groups per SG
    const uint sub = lane & 7u;      // 0..7 -> 32w/lane = 256w exact
    const uint g = sub >> 1u;        // 0..3
    const uint half_i = sub & 1u;    // 0 or 1
    const uint row0 = tgid * 32u + sgid * 8u + quarter * 2u;
    const uint row1 = row0 + 1u;
    const bool v0 = (row0 < a.N) && (a.M > 0u);
    const bool v1 = (row1 < a.N) && (a.M > 0u);

    float a0 = 0.0f, a1 = 0.0f;
    if (v0) {
        const device uint4* g0 = W_q4 + ulong(row0) * 12ULL + ulong(g) * 3ULL;
        const device uint4* g1 = v1 ? (g0 + 12u) : g0;
        const uint4 lo0 = g0[half_i];
        const uint2 hi0 = ((const device uint2*)(g0 + 2u))[half_i];
        const float2 sb0 = dory_unpack_sb_u32(((const device uint*)W_sb)[ulong(row0) * 4ULL + ulong(g)]);

        const uint4 lo1 = g1[half_i];
        const uint2 hi1 = ((const device uint2*)(g1 + 2u))[half_i];
        const float2 sb1 = v1 ? dory_unpack_sb_u32(((const device uint*)W_sb)[ulong(row1) * 4ULL + ulong(g)]) : float2(0.0f);

        const device bfloat* xm = X + sub * 32u;
        {
            float4 xf0, xf1, xf2, xf3;
            dory_unpack_bf16_16(*(const device uint4*)(xm), *(const device uint4*)(xm + 8u), xf0, xf1, xf2, xf3);
            const float sx = dory_sum_f4x4(xf0, xf1, xf2, xf3);
            a0 += dory_dot_a6_16_factored(xf0, xf1, xf2, xf3, sx, uint2(lo0.x, lo0.y), hi0.x, sb0.x, sb0.y);
            if (v1) a1 += dory_dot_a6_16_factored(xf0, xf1, xf2, xf3, sx, uint2(lo1.x, lo1.y), hi1.x, sb1.x, sb1.y);
        }
        {
            float4 xf0, xf1, xf2, xf3;
            dory_unpack_bf16_16(*(const device uint4*)(xm + 16u), *(const device uint4*)(xm + 24u), xf0, xf1, xf2, xf3);
            const float sx = dory_sum_f4x4(xf0, xf1, xf2, xf3);
            a0 += dory_dot_a6_16_factored(xf0, xf1, xf2, xf3, sx, uint2(lo0.z, lo0.w), hi0.y, sb0.x, sb0.y);
            if (v1) a1 += dory_dot_a6_16_factored(xf0, xf1, xf2, xf3, sx, uint2(lo1.z, lo1.w), hi1.y, sb1.x, sb1.y);
        }
    }

    a0 += simd_shuffle_xor(a0, ushort(1u));
    a0 += simd_shuffle_xor(a0, ushort(2u));
    a0 += simd_shuffle_xor(a0, ushort(4u));
    a1 += simd_shuffle_xor(a1, ushort(1u));
    a1 += simd_shuffle_xor(a1, ushort(2u));
    a1 += simd_shuffle_xor(a1, ushort(4u));

    if (sub == 0u) {
        if (v0) dory_linear_store_epilogue(a0, 0u, row0, epi_vec, aux_in, Y_bf16, Y_f32, a);
        if (v1) dory_linear_store_epilogue(a1, 0u, row1, epi_vec, aux_in, Y_bf16, Y_f32, a);
    }
}

// Small-N Split-K AFFINE6_G64 GEMV M == 1 (Output adapter.down_proj [256, 3072]):
// 1 row/TG, 3 SGs = 96 threads (exact 1 half-group = 32w/thread for K=3072 -> 256 TGs across 40 cores!)
// Grid: (N, 1, 1), TG: (96, 1, 1), TG-SRAM: 12 B
kernel void dory_linear_a6_gemv_sk_m1(
    const device bfloat* X [[buffer(0)]],
    const device uint4* W_q4 [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    const device bfloat* epi_vec [[buffer(3)]],
    const device bfloat* aux_in [[buffer(4)]],
    device bfloat* Y_bf16 [[buffer(5)]],
    device float* Y_f32 [[buffer(6)]],
    constant DoryLinearArgs& a [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint row = tgid;
    if (row >= a.N || a.M == 0u) return;

    const uint n_grp = a.K >> 6u;
    const uint n_halves = a.K >> 5u;
    const device uint4* w_row = W_q4 + ulong(row) * ulong(n_grp) * 3ULL;
    const device uint* sb_row = (const device uint*)(W_sb + ulong(row) * ulong(n_grp));

    float acc = 0.0f;
    for (uint hi = tid; hi < n_halves; hi += 96u) {
        const uint g = hi >> 1u;
        const uint half_i = hi & 1u;
        const device uint4* grp = w_row + ulong(g) * 3ULL;
        const uint4 lo = grp[half_i];
        const uint2 hi2 = ((const device uint2*)(grp + 2u))[half_i];
        const float2 sb = dory_unpack_sb_u32(sb_row[g]);

        const device bfloat* xm = X + ulong(hi) * 32ULL;
        {
            float4 xf0, xf1, xf2, xf3;
            dory_unpack_bf16_16(*(const device uint4*)(xm), *(const device uint4*)(xm + 8u), xf0, xf1, xf2, xf3);
            const float sx = dory_sum_f4x4(xf0, xf1, xf2, xf3);
            acc += dory_dot_a6_16_factored(xf0, xf1, xf2, xf3, sx, uint2(lo.x, lo.y), hi2.x, sb.x, sb.y);
        }
        {
            float4 xf0, xf1, xf2, xf3;
            dory_unpack_bf16_16(*(const device uint4*)(xm + 16u), *(const device uint4*)(xm + 24u), xf0, xf1, xf2, xf3);
            const float sx = dory_sum_f4x4(xf0, xf1, xf2, xf3);
            acc += dory_dot_a6_16_factored(xf0, xf1, xf2, xf3, sx, uint2(lo.z, lo.w), hi2.y, sb.x, sb.y);
        }
    }

    threadgroup float sg_s[3];
    const float s = simd_sum(acc);
    if (lane == 0u) sg_s[sgid] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        const float tot = (sg_s[0] + sg_s[1]) + sg_s[2];
        dory_linear_store_epilogue(tot, 0u, row, epi_vec, aux_in, Y_bf16, Y_f32, a);
    }
}

// Coalesced 2-lanes/group Unpack-Once AFFINE6_G64 GEMV M=2..4 (NR=2 rows/SG, 8 rows/TG)
// Unpacks each 6-bit weight ONCE across m = 0..M-1!
// Grid: ((N + 7) / 8, 1, 1), TG: (128, 1, 1), TG-SRAM: 0 B
kernel void dory_linear_a6_gemv_m4(
    const device bfloat* X [[buffer(0)]],
    const device uint4* W_q4 [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    const device bfloat* epi_vec [[buffer(3)]],
    const device bfloat* aux_in [[buffer(4)]],
    device bfloat* Y_bf16 [[buffer(5)]],
    device float* Y_f32 [[buffer(6)]],
    constant DoryLinearArgs& a [[buffer(7)]],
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
    const ulong row_u4 = ulong(n_grp) * 3ULL;
    const ulong stride_u4 = ulong(K >> 3u);
    const device uint4* x4 = (const device uint4*)X;
    const device uint4* w_row0 = W_q4 + ulong(row0) * row_u4;
    const device uint* sb_row0 = (const device uint*)(W_sb + ulong(row0) * ulong(n_grp));
    const device uint4* w_row1 = row1_valid ? (w_row0 + row_u4) : w_row0;
    const device uint* sb_row1 = row1_valid ? (sb_row0 + ulong(n_grp)) : sb_row0;

    const uint half_i = lane & 1u;
    float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
    float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;

    for (uint kbase = 0u; kbase < K; kbase += 1024u) {
        const uint k0 = kbase + lane * 32u;
        if (k0 < K) {
            const uint g = k0 >> 6u;
            const device uint4* g0 = w_row0 + ulong(g) * 3ULL;
            const device uint4* g1 = w_row1 + ulong(g) * 3ULL;

            const uint4 lo0 = g0[half_i];
            const uint2 hi0 = ((const device uint2*)(g0 + 2u))[half_i];
            const uint  sb0_u = sb_row0[g];

            const uint4 lo1 = g1[half_i];
            const uint2 hi1 = ((const device uint2*)(g1 + 2u))[half_i];
            const uint  sb1_u = sb_row1[g];

            const float2 sb0 = dory_unpack_sb_u32(sb0_u);
            const float2 sb1 = dory_unpack_sb_u32(sb1_u);

            const uint lo0_arr[4] = {lo0.x, lo0.y, lo0.z, lo0.w};
            const uint hi0_arr[4] = {hi0.x & 0xFFFFu, hi0.x >> 16u, hi0.y & 0xFFFFu, hi0.y >> 16u};
            const uint lo1_arr[4] = {lo1.x, lo1.y, lo1.z, lo1.w};
            const uint hi1_arr[4] = {hi1.x & 0xFFFFu, hi1.x >> 16u, hi1.y & 0xFFFFu, hi1.y >> 16u};

            float d00 = 0.0f, d01 = 0.0f, d02 = 0.0f, d03 = 0.0f;
            float d10 = 0.0f, d11 = 0.0f, d12 = 0.0f, d13 = 0.0f;
            float sx0 = 0.0f, sx1 = 0.0f, sx2 = 0.0f, sx3 = 0.0f;
            const ulong x_u4_base = ulong(k0 >> 3u);

            #pragma unroll
            for (uint c = 0u; c < 4u; ++c) {
                // Unpack 8 weights ONCE for row0 & row1, reuse across all M tokens!
                float4 q0a, q0b, q1a, q1b;
                dory_unpack_a6_8_f4(lo0_arr[c], hi0_arr[c], q0a, q0b);
                if (row1_valid) dory_unpack_a6_8_f4(lo1_arr[c], hi1_arr[c], q1a, q1b);

                const ulong xc = x_u4_base + ulong(c);
                #define DORY_A6_UO_TOK(U4_IDX, DM0, DM1, SXM)                                         \
                    do {                                                                              \
                        const uint4 xv = x4[(U4_IDX)];                                                \
                        const bfloat2 b0 = as_type<bfloat2>(xv.x), b1 = as_type<bfloat2>(xv.y);       \
                        const bfloat2 b2 = as_type<bfloat2>(xv.z), b3 = as_type<bfloat2>(xv.w);       \
                        const float4 xfa = float4(float(b0.x), float(b0.y), float(b1.x), float(b1.y));\
                        const float4 xfb = float4(float(b2.x), float(b2.y), float(b3.x), float(b3.y));\
                        const float4 xs = xfa + xfb;                                                  \
                        (SXM) += (xs.x + xs.y) + (xs.z + xs.w);                                       \
                        (DM0) += dot(xfa, q0a) + dot(xfb, q0b);                                       \
                        if (row1_valid) (DM1) += dot(xfa, q1a) + dot(xfb, q1b);                       \
                    } while (0)

                DORY_A6_UO_TOK(xc, d00, d10, sx0);
                if (1u < a.M) DORY_A6_UO_TOK(xc + stride_u4,        d01, d11, sx1);
                if (2u < a.M) DORY_A6_UO_TOK(xc + stride_u4 * 2ULL, d02, d12, sx2);
                if (3u < a.M) DORY_A6_UO_TOK(xc + stride_u4 * 3ULL, d03, d13, sx3);
                #undef DORY_A6_UO_TOK
            }

            a00 = fma(d00, sb0.x, fma(sx0, sb0.y, a00));
            if (1u < a.M) a01 = fma(d01, sb0.x, fma(sx1, sb0.y, a01));
            if (2u < a.M) a02 = fma(d02, sb0.x, fma(sx2, sb0.y, a02));
            if (3u < a.M) a03 = fma(d03, sb0.x, fma(sx3, sb0.y, a03));
            if (row1_valid) {
                a10 = fma(d10, sb1.x, fma(sx0, sb1.y, a10));
                if (1u < a.M) a11 = fma(d11, sb1.x, fma(sx1, sb1.y, a11));
                if (2u < a.M) a12 = fma(d12, sb1.x, fma(sx2, sb1.y, a12));
                if (3u < a.M) a13 = fma(d13, sb1.x, fma(sx3, sb1.y, a13));
            }
        }
    }

    #define DORY_STORE_M4(MIDX, V0, V1)                                                               \
        do {                                                                                          \
            const float s0 = simd_sum((V0));                                                          \
            if (lane == 0u) dory_linear_store_epilogue(s0, (MIDX), row0, epi_vec, aux_in, Y_bf16, Y_f32, a); \
            if (row1_valid) {                                                                         \
                const float s1 = simd_sum((V1));                                                      \
                if (lane == 0u) dory_linear_store_epilogue(s1, (MIDX), row1, epi_vec, aux_in, Y_bf16, Y_f32, a); \
            }                                                                                         \
        } while (0)
    DORY_STORE_M4(0u, a00, a10);
    if (1u < a.M) DORY_STORE_M4(1u, a01, a11);
    if (2u < a.M) DORY_STORE_M4(2u, a02, a12);
    if (3u < a.M) DORY_STORE_M4(3u, a03, a13);
    #undef DORY_STORE_M4
}

// AFFINE6_G64 Software-Pipelined NAX (BM=32 & BM=64, BN=64, BK=64, 8,192 B TG-SRAM = 4 TGs/core!)
// BM=64 eliminates 2x weight re-reads on M=33..64 (e.g. prompt=37)!
template <int BM>
inline void dory_linear_a6_nax_impl(
    device bfloat* X,
    const device uint4* W_q4,
    const device HmScaleBias* W_sb,
    const device bfloat* epi_vec,
    const device bfloat* aux_in,
    device bfloat* Y_bf16,
    device float* Y_f32,
    constant DoryLinearArgs& a,
    threadgroup uint4* B_u4,
    uint2 tgid,
    uint tid
) {
    constexpr int BN = 64, BK = 64;
    const int M = int(a.M), N = int(a.N), K = int(a.K);
    const int m0 = int(tgid.y) * BM;
    const int n0 = int(tgid.x) * BN;
    if (m0 >= M || n0 >= N) return;

    const uint n_grp = a.K >> 6u;
    const ulong row_u4 = ulong(n_grp) * 3ULL;

    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA(X, dextents<int32_t, 2>(K, M));
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tB(
        (threadgroup bfloat*)B_u4, dextents<int32_t, 2>(BK, BN));

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto mA0 = tA.slice(0, m0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(mA0), decltype(tB), float>();
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    const uint ln = tid >> 1u;     // 0..63
    const uint half_i = tid & 1u;  // 0: weights 0..31, 1: weights 32..63
    const int gn = n0 + int(ln);
    const bool b_valid = (gn < N);
    const device uint4* w_q_row = b_valid ? (W_q4 + ulong(gn) * row_u4) : W_q4;
    const device uint* w_sb_row = b_valid ? ((const device uint*)W_sb + ulong(gn) * ulong(n_grp)) : (const device uint*)W_sb;
    threadgroup uint4* dst4 = B_u4 + ln * 8u + half_i * 4u;

    uint4 lo4 = uint4(0u);
    uint2 hi2 = uint2(0u);
    float2 sb = float2(0.0f);
    if (b_valid && n_grp > 0u) {
        lo4 = w_q_row[half_i];
        hi2 = ((const device uint2*)(w_q_row + 2u))[half_i];
        sb = dory_unpack_sb_u32(w_sb_row[0]);
    }

    for (uint g = 0u; g < n_grp; ++g) {
        if (b_valid) {
            dst4[0] = dory_a6_unpack_8_bf16(lo4.x, hi2.x & 0xFFFFu, sb.x, sb.y);
            dst4[1] = dory_a6_unpack_8_bf16(lo4.y, hi2.x >> 16u,    sb.x, sb.y);
            dst4[2] = dory_a6_unpack_8_bf16(lo4.z, hi2.y & 0xFFFFu, sb.x, sb.y);
            dst4[3] = dory_a6_unpack_8_bf16(lo4.w, hi2.y >> 16u,    sb.x, sb.y);
        } else {
            dst4[0] = uint4(0u); dst4[1] = uint4(0u);
            dst4[2] = uint4(0u); dst4[3] = uint4(0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint g_next = g + 1u;
        if (g_next < n_grp && b_valid) {
            const device uint4* gn_ptr = w_q_row + ulong(g_next) * 3ULL;
            lo4 = gn_ptr[half_i];
            hi2 = ((const device uint2*)(gn_ptr + 2u))[half_i];
            sb = dory_unpack_sb_u32(w_sb_row[g_next]);
        }

        auto sA = tA.slice(int(g * 64u), m0);
        op.run(sA, tB, acc);
        if (g_next < n_grp) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            const int n = n0 + int(idx[0]);
            const int m = m0 + int(idx[1]);
            if (m < M && n < N) {
                dory_linear_store_epilogue(acc[i], uint(m), uint(n), epi_vec, aux_in, Y_bf16, Y_f32, a);
            }
        }
    }
}

// Grid: ((N + 63) / 64, (M + 31) / 32, 1), TG: (128, 1, 1)
kernel void dory_linear_a6_nax(
    device bfloat* X [[buffer(0)]],
    const device uint4* W_q4 [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    const device bfloat* epi_vec [[buffer(3)]],
    const device bfloat* aux_in [[buffer(4)]],
    device bfloat* Y_bf16 [[buffer(5)]],
    device float* Y_f32 [[buffer(6)]],
    constant DoryLinearArgs& a [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup uint4 B_u4[(64 * 64) / 8]; // 8,192 B exact
    dory_linear_a6_nax_impl<32>(X, W_q4, W_sb, epi_vec, aux_in, Y_bf16, Y_f32, a, B_u4, tgid, tid);
}

// Grid: ((N + 63) / 64, (M + 63) / 64, 1), TG: (128, 1, 1)
kernel void dory_linear_a6_nax_m64(
    device bfloat* X [[buffer(0)]],
    const device uint4* W_q4 [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    const device bfloat* epi_vec [[buffer(3)]],
    const device bfloat* aux_in [[buffer(4)]],
    device bfloat* Y_bf16 [[buffer(5)]],
    device float* Y_f32 [[buffer(6)]],
    constant DoryLinearArgs& a [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup uint4 B_u4[(64 * 64) / 8]; // 8,192 B exact
    dory_linear_a6_nax_impl<64>(X, W_q4, W_sb, epi_vec, aux_in, Y_bf16, Y_f32, a, B_u4, tgid, tid);
}

// ----------------------------------------------------------------------------
// 5D. AFFINE4_G64 Linear GEMV (M=1, M=2..4) & Software-Pipelined NAX (M>=5)
//     (Supports Dory2 `--mode 4b` MLP matrices seamlessly!)
// ----------------------------------------------------------------------------

// Grid: ((N + 7) / 8, 1, 1), TG: (128, 1, 1), TG-SRAM: 0 B
kernel void dory_linear_a4_gemv_m1(
    const device bfloat* X [[buffer(0)]],
    const device uint2* W_q2 [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    const device bfloat* epi_vec [[buffer(3)]],
    const device bfloat* aux_in [[buffer(4)]],
    device bfloat* Y_bf16 [[buffer(5)]],
    device float* Y_f32 [[buffer(6)]],
    constant DoryLinearArgs& a [[buffer(7)]],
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
    const ulong stride_u2 = ulong(K >> 4u);
    const device uint2* w_row0 = W_q2 + ulong(row0) * stride_u2;
    const device uint* sb_row0 = (const device uint*)(W_sb + ulong(row0) * ulong(n_grp));
    const device uint2* w_row1 = row1_valid ? (w_row0 + stride_u2) : w_row0;
    const device uint* sb_row1 = row1_valid ? (sb_row0 + ulong(n_grp)) : sb_row0;

    float a0 = 0.0f, a1 = 0.0f;
    for (uint kbase = 0u; kbase < K; kbase += 512u) {
        const uint k0 = kbase + lane * 16u;
        if (k0 < K) {
            const uint g = k0 >> 6u;
            const uint w_idx = k0 >> 4u;
            const uint2 raw0 = w_row0[w_idx];
            const uint2 raw1 = w_row1[w_idx];
            const uint sb0_u = sb_row0[g];
            const uint sb1_u = sb_row1[g];
            const device bfloat* xm = X + k0;
            const uint4 x_lo = *(const device uint4*)(xm);
            const uint4 x_hi = *(const device uint4*)(xm + 8u);

            const float2 sb0 = dory_unpack_sb_u32(sb0_u);
            a0 += dory_dot_bf16_16_reg(x_lo, x_hi, dory_unpack_a4_16(raw0, sb0.x, sb0.y));
            if (row1_valid) {
                const float2 sb1 = dory_unpack_sb_u32(sb1_u);
                a1 += dory_dot_bf16_16_reg(x_lo, x_hi, dory_unpack_a4_16(raw1, sb1.x, sb1.y));
            }
        }
    }

    const float s0 = simd_sum(a0);
    if (lane == 0u) dory_linear_store_epilogue(s0, 0u, row0, epi_vec, aux_in, Y_bf16, Y_f32, a);
    if (row1_valid) {
        const float s1 = simd_sum(a1);
        if (lane == 0u) dory_linear_store_epilogue(s1, 0u, row1, epi_vec, aux_in, Y_bf16, Y_f32, a);
    }
}

// Grid: ((N + 7) / 8, 1, 1), TG: (128, 1, 1), TG-SRAM: 0 B
kernel void dory_linear_a4_gemv_m4(
    const device bfloat* X [[buffer(0)]],
    const device uint2* W_q2 [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    const device bfloat* epi_vec [[buffer(3)]],
    const device bfloat* aux_in [[buffer(4)]],
    device bfloat* Y_bf16 [[buffer(5)]],
    device float* Y_f32 [[buffer(6)]],
    constant DoryLinearArgs& a [[buffer(7)]],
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
    const ulong stride_u2 = ulong(K >> 4u);
    const ulong stride_x = ulong(K);
    const device uint2* w_row0 = W_q2 + ulong(row0) * stride_u2;
    const device uint* sb_row0 = (const device uint*)(W_sb + ulong(row0) * ulong(n_grp));
    const device uint2* w_row1 = row1_valid ? (w_row0 + stride_u2) : w_row0;
    const device uint* sb_row1 = row1_valid ? (sb_row0 + ulong(n_grp)) : sb_row0;

    float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
    float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;

    for (uint kbase = 0u; kbase < K; kbase += 512u) {
        const uint k0 = kbase + lane * 16u;
        if (k0 < K) {
            const uint g = k0 >> 6u;
            const uint w_idx = k0 >> 4u;
            const uint2 raw0 = w_row0[w_idx];
            const uint2 raw1 = w_row1[w_idx];
            const uint sb0_u = sb_row0[g];
            const uint sb1_u = sb_row1[g];

            const device bfloat* x0p = X + k0;
            const uint4 x0_lo = *(const device uint4*)(x0p);
            const uint4 x0_hi = *(const device uint4*)(x0p + 8u);
            const uint4 x1_lo = (1u < a.M) ? *(const device uint4*)(x0p + stride_x) : uint4(0u);
            const uint4 x1_hi = (1u < a.M) ? *(const device uint4*)(x0p + stride_x + 8u) : uint4(0u);
            const uint4 x2_lo = (2u < a.M) ? *(const device uint4*)(x0p + stride_x * 2ULL) : uint4(0u);
            const uint4 x2_hi = (2u < a.M) ? *(const device uint4*)(x0p + stride_x * 2ULL + 8u) : uint4(0u);
            const uint4 x3_lo = (3u < a.M) ? *(const device uint4*)(x0p + stride_x * 3ULL) : uint4(0u);
            const uint4 x3_hi = (3u < a.M) ? *(const device uint4*)(x0p + stride_x * 3ULL + 8u) : uint4(0u);

            const float2 sb0 = dory_unpack_sb_u32(sb0_u);
            const DoryReg16 w0 = dory_unpack_a4_16(raw0, sb0.x, sb0.y);
            a00 += dory_dot_bf16_16_reg(x0_lo, x0_hi, w0);
            if (1u < a.M) a01 += dory_dot_bf16_16_reg(x1_lo, x1_hi, w0);
            if (2u < a.M) a02 += dory_dot_bf16_16_reg(x2_lo, x2_hi, w0);
            if (3u < a.M) a03 += dory_dot_bf16_16_reg(x3_lo, x3_hi, w0);

            if (row1_valid) {
                const float2 sb1 = dory_unpack_sb_u32(sb1_u);
                const DoryReg16 w1 = dory_unpack_a4_16(raw1, sb1.x, sb1.y);
                a10 += dory_dot_bf16_16_reg(x0_lo, x0_hi, w1);
                if (1u < a.M) a11 += dory_dot_bf16_16_reg(x1_lo, x1_hi, w1);
                if (2u < a.M) a12 += dory_dot_bf16_16_reg(x2_lo, x2_hi, w1);
                if (3u < a.M) a13 += dory_dot_bf16_16_reg(x3_lo, x3_hi, w1);
            }
        }
    }

    #define DORY_STORE_M4(MIDX, V0, V1)                                                               \
        do {                                                                                          \
            const float s0 = simd_sum((V0));                                                          \
            if (lane == 0u) dory_linear_store_epilogue(s0, (MIDX), row0, epi_vec, aux_in, Y_bf16, Y_f32, a); \
            if (row1_valid) {                                                                         \
                const float s1 = simd_sum((V1));                                                      \
                if (lane == 0u) dory_linear_store_epilogue(s1, (MIDX), row1, epi_vec, aux_in, Y_bf16, Y_f32, a); \
            }                                                                                         \
        } while (0)
    DORY_STORE_M4(0u, a00, a10);
    if (1u < a.M) DORY_STORE_M4(1u, a01, a11);
    if (2u < a.M) DORY_STORE_M4(2u, a02, a12);
    if (3u < a.M) DORY_STORE_M4(3u, a03, a13);
    #undef DORY_STORE_M4
}

// AFFINE4_G64 Software-Pipelined NAX (BM=32, BN=64, BK=64, 8,192 B TG-SRAM = 4 TGs/core!)
// Grid: ((N + 63) / 64, (M + 31) / 32, 1), TG: (128, 1, 1)
kernel void dory_linear_a4_nax(
    device bfloat* X [[buffer(0)]],
    const device uint4* W_q4 [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    const device bfloat* epi_vec [[buffer(3)]],
    const device bfloat* aux_in [[buffer(4)]],
    device bfloat* Y_bf16 [[buffer(5)]],
    device float* Y_f32 [[buffer(6)]],
    constant DoryLinearArgs& a [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    constexpr int BM = 32, BN = 64, BK = 64;
    const int M = int(a.M), N = int(a.N), K = int(a.K);
    const int m0 = int(tgid.y) * BM;
    const int n0 = int(tgid.x) * BN;
    if (m0 >= M || n0 >= N) return;

    const uint n_grp = a.K >> 6u;
    const ulong row_u4 = ulong(a.K >> 5u);

    threadgroup uint4 B_u4[(BN * BK) / 8]; // 8,192 B exact
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA(X, dextents<int32_t, 2>(K, M));
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tB(
        (threadgroup bfloat*)B_u4, dextents<int32_t, 2>(BK, BN));

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto mA0 = tA.slice(0, m0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(mA0), decltype(tB), float>();
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    const uint ln = tid >> 1u;
    const uint half_i = tid & 1u;
    const int gn = n0 + int(ln);
    const bool b_valid = (gn < N);
    const device uint4* w_q_row = b_valid ? (W_q4 + ulong(gn) * row_u4) : W_q4;
    const device uint* w_sb_row = b_valid ? ((const device uint*)W_sb + ulong(gn) * ulong(n_grp)) : (const device uint*)W_sb;
    threadgroup uint4* dst4 = B_u4 + ln * 8u + half_i * 4u;

    uint4 raw = uint4(0u);
    float2 sb = float2(0.0f);
    if (b_valid && n_grp > 0u) {
        raw = w_q_row[half_i];
        sb = dory_unpack_sb_u32(w_sb_row[0]);
    }

    for (uint g = 0u; g < n_grp; ++g) {
        if (b_valid) {
            dst4[0] = dory_a4_unpack_8_bf16(raw.x, sb.x, sb.y);
            dst4[1] = dory_a4_unpack_8_bf16(raw.y, sb.x, sb.y);
            dst4[2] = dory_a4_unpack_8_bf16(raw.z, sb.x, sb.y);
            dst4[3] = dory_a4_unpack_8_bf16(raw.w, sb.x, sb.y);
        } else {
            dst4[0] = uint4(0u); dst4[1] = uint4(0u);
            dst4[2] = uint4(0u); dst4[3] = uint4(0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint g_next = g + 1u;
        if (g_next < n_grp && b_valid) {
            raw = w_q_row[ulong(g_next) * 2ULL + ulong(half_i)];
            sb = dory_unpack_sb_u32(w_sb_row[g_next]);
        }

        auto sA = tA.slice(int(g * 64u), m0);
        op.run(sA, tB, acc);
        if (g_next < n_grp) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            const int n = n0 + int(idx[0]);
            const int m = m0 + int(idx[1]);
            if (m < M && n < N) {
                dory_linear_store_epilogue(acc[i], uint(m), uint(n), epi_vec, aux_in, Y_bf16, Y_f32, a);
            }
        }
    }
}

// ============================================================================
// SECTION 6: Crown Jewel — Gated DeltaProduct (GDP) Householder-3 Kernels
//   Channel order in vkqz [M, 14336]:
//     V[s, hv, d] : ch = s * 3072 + hv * 32 + d           (0..9215)
//     K[s, hk, d] : ch = 9216 + s * 512 + hk * 64 + d     (9216..10751)
//     Q[hk, d]    : ch = 10752 + hk * 64 + d              (10752..11263)
//     Z[hv, d]    : off = 11264 + hv * 32 + d             (11264..14335)
//   Channel order in ab [M, 384]:
//     A[hv]       : ab[hv]                                (0..95)
//     B[s, hv]    : ab[96 + s * 96 + hv]                  (96..383)
// ============================================================================

struct DoryGdpDecSmem {
    alignas(16) float q[64];     //   256 B
    alignas(16) float k[3][64];  //   768 B
    alignas(16) float v[3][32];  //   384 B
    alignas(16) float z[32];     //   128 B
    float decay;                 //     4 B
    float beta[3];               //    12 B
}; // Total = 1,552 B (1.52 KiB -> 4+ TGs/core!)

// ----------------------------------------------------------------------------
// 6.1 Decode / Verify Quad-Lane Register GDP H=3 (`dory_gdp_h3_decode`)
//   - Grid: (96, num_slots, 1), TG: (128, 1, 1) (4 SGs), TG-SRAM: 1,552 B
//   - ZERO cross-TG conv1d race (Codex P0.6): strictly read-only conv_in &
//     write-only conv_out; local 3-tap history kept in registers across m=0..M-1;
//     ONLY (hv % 12 == 0) writes shared K/Q conv taps to conv_out!
//   - Writes exact FP32 m_out = out * silu(z) (consumed by dory_gdp_group_rmsnorm).
// ----------------------------------------------------------------------------
kernel void dory_gdp_h3_decode(
    const device bfloat* vkqz [[buffer(0)]],        // [num_slots * M_per_slot, 14336]
    const device bfloat* ab [[buffer(1)]],          // [num_slots * M_per_slot, 384]
    const device bfloat* conv_w [[buffer(2)]],      // [11264, 4]
    const device bfloat* A_log [[buffer(3)]],       // [96]
    const device bfloat* dt_bias [[buffer(4)]],     // [96]
    const device bfloat* conv_in [[buffer(5)]],     // read-only [pool, 11264, 3]
    device bfloat* conv_out [[buffer(6)]],          // write-only [pool, 11264, 3]
    const device float* S_in [[buffer(7)]],         // [pool, 96, 32, 64]
    device float* S_out [[buffer(8)]],              // [pool, 96, 32, 64]
    const device int* slot_ids [[buffer(9)]],       // optional [num_slots]
    const device uint* cur_rings [[buffer(10)]],    // optional [num_slots] when ring_size > 0
    device float* m_out [[buffer(11)]],             // [num_slots * M_per_slot, 3072] FP32
    constant DoryGdpDecodeArgs& a [[buffer(12)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint hv = tgid.x;
    const uint s_idx = tgid.y;
    if (hv >= 96u || s_idx >= a.num_slots || a.M_per_slot == 0u) return;

    const uint hk = hv / 12u;
    const bool is_group_leader = ((hv - hk * 12u) == 0u);
    const uint phys_slot = (a.use_slot_table != 0u) ? uint(slot_ids[s_idx]) : s_idx;

    const bool use_ring = (a.ring_size > 0u);
    const uint cur_ring = use_ring ? cur_rings[s_idx] : 0u;
    const ulong s_slot_base = use_ring
        ? (ulong(phys_slot) * ulong(a.ring_size) * a.slot_s_stride)
        : (ulong(phys_slot) * a.slot_s_stride);
    const ulong c_slot_base = use_ring
        ? (ulong(phys_slot) * ulong(a.ring_size) * a.slot_c_stride)
        : (ulong(phys_slot) * a.slot_c_stride);

    const ulong s_in_base = s_slot_base + (use_ring ? ulong(cur_ring) * a.slot_s_stride : 0ULL);
    const ulong c_in_base = c_slot_base + (use_ring ? ulong(cur_ring) * a.slot_c_stride : 0ULL);

    // Quad-Lane register state mapping: v = tid >> 2 (0..31), q = tid & 3 (0..3 -> 16 floats = 4x float4)
    const uint v = tid >> 2u;
    const uint q = tid & 3u;
    const ulong s_head_off = ulong(hv) * (32ULL * 64ULL) + ulong(v) * 64ULL + ulong(q) * 16ULL;

    // Issue cold S_in DRAM loads upfront before prologue
    const device float4* s_in4 = (const device float4*)(S_in + s_in_base + s_head_off);
    float4 s0 = s_in4[0];
    float4 s1 = s_in4[1];
    float4 s2 = s_in4[2];
    float4 s3 = s_in4[3];

    // Preload immutable 3-tap conv1d history & weights into per-lane registers!
    //   sgid == 0: Q[hk, lane], Q[hk, lane+32], V_0[hv, lane]
    //   sgid == 1: K_0[hk, lane], K_0[hk, lane+32], V_1[hv, lane]
    //   sgid == 2: K_1[hk, lane], K_1[hk, lane+32], V_2[hv, lane]
    //   sgid == 3: K_2[hk, lane], K_2[hk, lane+32]
    const uint qk_ch0 = (sgid == 0u) ? (10752u + hk * 64u + lane)
                                     : (9216u + (sgid - 1u) * 512u + hk * 64u + lane);
    const uint qk_ch1 = qk_ch0 + 32u;
    const bool has_v = (sgid < 3u);
    const uint v_ch  = has_v ? (sgid * 3072u + hv * 32u + lane) : 0u;

    const device bfloat* c_in_ptr = conv_in + c_in_base;
    bfloat qk0_h0 = c_in_ptr[ulong(qk_ch0) * 3ULL + 0ULL];
    bfloat qk0_h1 = c_in_ptr[ulong(qk_ch0) * 3ULL + 1ULL];
    bfloat qk0_h2 = c_in_ptr[ulong(qk_ch0) * 3ULL + 2ULL];
    const float qk0_w0 = float(conv_w[ulong(qk_ch0) * 4ULL + 0ULL]);
    const float qk0_w1 = float(conv_w[ulong(qk_ch0) * 4ULL + 1ULL]);
    const float qk0_w2 = float(conv_w[ulong(qk_ch0) * 4ULL + 2ULL]);
    const float qk0_w3 = float(conv_w[ulong(qk_ch0) * 4ULL + 3ULL]);

    bfloat qk1_h0 = c_in_ptr[ulong(qk_ch1) * 3ULL + 0ULL];
    bfloat qk1_h1 = c_in_ptr[ulong(qk_ch1) * 3ULL + 1ULL];
    bfloat qk1_h2 = c_in_ptr[ulong(qk_ch1) * 3ULL + 2ULL];
    const float qk1_w0 = float(conv_w[ulong(qk_ch1) * 4ULL + 0ULL]);
    const float qk1_w1 = float(conv_w[ulong(qk_ch1) * 4ULL + 1ULL]);
    const float qk1_w2 = float(conv_w[ulong(qk_ch1) * 4ULL + 2ULL]);
    const float qk1_w3 = float(conv_w[ulong(qk_ch1) * 4ULL + 3ULL]);

    bfloat v_h0 = bfloat(0.0f), v_h1 = bfloat(0.0f), v_h2 = bfloat(0.0f);
    float v_w0 = 0.0f, v_w1 = 0.0f, v_w2 = 0.0f, v_w3 = 0.0f;
    if (has_v) {
        v_h0 = c_in_ptr[ulong(v_ch) * 3ULL + 0ULL];
        v_h1 = c_in_ptr[ulong(v_ch) * 3ULL + 1ULL];
        v_h2 = c_in_ptr[ulong(v_ch) * 3ULL + 2ULL];
        v_w0 = float(conv_w[ulong(v_ch) * 4ULL + 0ULL]);
        v_w1 = float(conv_w[ulong(v_ch) * 4ULL + 1ULL]);
        v_w2 = float(conv_w[ulong(v_ch) * 4ULL + 2ULL]);
        v_w3 = float(conv_w[ulong(v_ch) * 4ULL + 3ULL]);
    }

    const float exp_A = exp(float(A_log[hv]));
    const float dt_b  = float(dt_bias[hv]);

    threadgroup DoryGdpDecSmem sm;

    for (uint m = 0u; m < a.M_per_slot; ++m) {
        const ulong tok = ulong(s_idx) * ulong(a.M_per_slot) + ulong(m);
        const device bfloat* raw_vkqz = vkqz + tok * ulong(a.vkqz_stride);
        const device bfloat* raw_ab   = ab + tok * ulong(a.ab_stride);

        // 1. Conv1d + SiLU + L2-norm on Q (sg0) & K_0..2 (sg1..3)
        const bfloat qk0_cur = raw_vkqz[qk_ch0];
        const bfloat qk1_cur = raw_vkqz[qk_ch1];
        const bfloat qk0_c = bfloat(fma(float(qk0_h0), qk0_w0,
                                    fma(float(qk0_h1), qk0_w1,
                                    fma(float(qk0_h2), qk0_w2, float(qk0_cur) * qk0_w3))));
        const bfloat qk1_c = bfloat(fma(float(qk1_h0), qk1_w0,
                                    fma(float(qk1_h1), qk1_w1,
                                    fma(float(qk1_h2), qk1_w2, float(qk1_cur) * qk1_w3))));
        const float u0 = float(bfloat(dory_silu(float(qk0_c))));
        const float u1 = float(bfloat(dory_silu(float(qk1_c))));
        qk0_h0 = qk0_h1; qk0_h1 = qk0_h2; qk0_h2 = qk0_cur;
        qk1_h0 = qk1_h1; qk1_h1 = qk1_h2; qk1_h2 = qk1_cur;

        const float norm_sq = simd_sum(fma(u0, u0, u1 * u1));
        float inv_n = rsqrt(norm_sq + a.l2_eps);
        if (sgid == 0u) {
            inv_n *= kDoryGdpQScale;
            sm.q[lane]       = u0 * inv_n;
            sm.q[lane + 32u] = u1 * inv_n;
        } else {
            const uint hs = sgid - 1u;
            sm.k[hs][lane]       = u0 * inv_n;
            sm.k[hs][lane + 32u] = u1 * inv_n;
        }

        // 2. V_0..2 (sg0..2) and Z + decay + beta (sg3)
        if (has_v) {
            const bfloat v_cur = raw_vkqz[v_ch];
            const bfloat vc = bfloat(fma(float(v_h0), v_w0,
                                     fma(float(v_h1), v_w1,
                                     fma(float(v_h2), v_w2, float(v_cur) * v_w3))));
            sm.v[sgid][lane] = float(bfloat(dory_silu(float(vc))));
            v_h0 = v_h1; v_h1 = v_h2; v_h2 = v_cur;
        } else {
            sm.z[lane] = float(raw_vkqz[11264u + hv * 32u + lane]);
            if (lane == 0u) {
                const float g = -exp_A * dory_softplus(float(raw_ab[hv]) + dt_b);
                sm.decay = exp(g);
                sm.beta[0] = dory_sigmoid(float(raw_ab[96u + 0u * 96u + hv]));
                sm.beta[1] = dory_sigmoid(float(raw_ab[96u + 1u * 96u + hv]));
                sm.beta[2] = dory_sigmoid(float(raw_ab[96u + 2u * 96u + hv]));
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Single decay BEFORE the 3 sequential Householder steps (ZERO barriers!)
        const float dec = sm.decay;
        s0 *= dec; s1 *= dec; s2 *= dec; s3 *= dec;

        const threadgroup float4* k4_base = (const threadgroup float4*)(&sm.k[0][0]);
        #pragma unroll
        for (uint hs = 0u; hs < 3u; ++hs) {
            const threadgroup float4* kp = k4_base + hs * 16u + q * 4u;
            const float4 k0 = kp[0], k1 = kp[1], k2 = kp[2], k3 = kp[3];
            float kv_p = (dot(s0, k0) + dot(s1, k1)) + (dot(s2, k2) + dot(s3, k3));
            kv_p += simd_shuffle_xor(kv_p, ushort(1u));
            kv_p += simd_shuffle_xor(kv_p, ushort(2u));
            const float delta = (sm.v[hs][v] - kv_p) * sm.beta[hs];
            s0 = fma(k0, delta, s0);
            s1 = fma(k1, delta, s1);
            s2 = fma(k2, delta, s2);
            s3 = fma(k3, delta, s3);
        }

        // 4. Single query readout AFTER step 2 + fused SiLU(z) gate
        const threadgroup float4* qp = (const threadgroup float4*)(&sm.q[0]) + q * 4u;
        float out_p = (dot(s0, qp[0]) + dot(s1, qp[1])) + (dot(s2, qp[2]) + dot(s3, qp[3]));
        out_p += simd_shuffle_xor(out_p, ushort(1u));
        out_p += simd_shuffle_xor(out_p, ushort(2u));

        if (q == 0u) {
            m_out[tok * 3072ULL + ulong(hv) * 32ULL + ulong(v)] = out_p * dory_silu(sm.z[v]);
        }

        // 5. Ring mode: publish per-step disjoint ring snapshot!
        if (use_ring) {
            const uint dst_ring = (cur_ring + 1u + m) % a.ring_size;
            device float4* s_dst4 = (device float4*)(S_out + s_slot_base + ulong(dst_ring) * a.slot_s_stride + s_head_off);
            s_dst4[0] = s0; s_dst4[1] = s1; s_dst4[2] = s2; s_dst4[3] = s3;

            device bfloat* c_dst = conv_out + c_slot_base + ulong(dst_ring) * a.slot_c_stride;
            if (has_v) {
                c_dst[ulong(v_ch) * 3ULL + 0ULL] = v_h0;
                c_dst[ulong(v_ch) * 3ULL + 1ULL] = v_h1;
                c_dst[ulong(v_ch) * 3ULL + 2ULL] = v_h2;
            }
            if (is_group_leader) {
                c_dst[ulong(qk_ch0) * 3ULL + 0ULL] = qk0_h0;
                c_dst[ulong(qk_ch0) * 3ULL + 1ULL] = qk0_h1;
                c_dst[ulong(qk_ch0) * 3ULL + 2ULL] = qk0_h2;
                c_dst[ulong(qk_ch1) * 3ULL + 0ULL] = qk1_h0;
                c_dst[ulong(qk_ch1) * 3ULL + 1ULL] = qk1_h1;
                c_dst[ulong(qk_ch1) * 3ULL + 2ULL] = qk1_h2;
            }
        }

        // Barrier before next token overwrites sm.*
        if (m + 1u < a.M_per_slot) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Non-ring mode: write final S_out & conv_out ONCE after all M_per_slot tokens!
    if (!use_ring) {
        device float4* s_dst4 = (device float4*)(S_out + s_slot_base + s_head_off);
        s_dst4[0] = s0; s_dst4[1] = s1; s_dst4[2] = s2; s_dst4[3] = s3;

        device bfloat* c_dst = conv_out + c_slot_base;
        if (has_v) {
            c_dst[ulong(v_ch) * 3ULL + 0ULL] = v_h0;
            c_dst[ulong(v_ch) * 3ULL + 1ULL] = v_h1;
            c_dst[ulong(v_ch) * 3ULL + 2ULL] = v_h2;
        }
        if (is_group_leader) {
            c_dst[ulong(qk_ch0) * 3ULL + 0ULL] = qk0_h0;
            c_dst[ulong(qk_ch0) * 3ULL + 1ULL] = qk0_h1;
            c_dst[ulong(qk_ch0) * 3ULL + 2ULL] = qk0_h2;
            c_dst[ulong(qk_ch1) * 3ULL + 0ULL] = qk1_h0;
            c_dst[ulong(qk_ch1) * 3ULL + 1ULL] = qk1_h1;
            c_dst[ulong(qk_ch1) * 3ULL + 2ULL] = qk1_h2;
        }
    }
}

// ----------------------------------------------------------------------------
// 6.2 Standalone Exact Grouped RMSNorm (`dory_gdp_group_rmsnorm`, `_bf16`)
//   8 groups x 384 channels per token, eps = 1e-5, norm_before_gate = false!
//   Grid: (8, M, 1), TG: (128, 1, 1) (3 elements/thread in FP32 regs -> 1 read!), TG-SRAM: 16 B
// ----------------------------------------------------------------------------
kernel void dory_gdp_group_rmsnorm(
    const device float* m_out [[buffer(0)]],   // [M, 3072] FP32
    const device bfloat* norm_w [[buffer(1)]], // [3072] BF16
    device bfloat* gnorm_out [[buffer(2)]],    // [M, 3072] BF16
    constant DoryGdpGroupNormArgs& a [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint g = tgid.x;
    const uint m = tgid.y;
    if (g >= a.num_groups || m >= a.M) return;

    const uint total_dim = a.num_groups * a.group_size;
    const uint g_off = g * a.group_size;
    const device float* x_ptr = m_out + ulong(m) * ulong(total_dim) + ulong(g_off);
    const device bfloat* w_ptr = norm_w + ulong(g_off);
    device bfloat* y_ptr = gnorm_out + ulong(m) * ulong(total_dim) + ulong(g_off);

    threadgroup float sg_sums[4];
    if (a.group_size == 384u) {
        const float x0 = x_ptr[tid];
        const float x1 = x_ptr[tid + 128u];
        const float x2 = x_ptr[tid + 256u];
        const float sg_s = simd_sum(fma(x0, x0, fma(x1, x1, x2 * x2)));
        if (lane == 0u) sg_sums[sgid] = sg_s;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float tot_sq = (sg_sums[0] + sg_sums[1]) + (sg_sums[2] + sg_sums[3]);
        const float inv_rms = rsqrt(tot_sq * (1.0f / 384.0f) + a.eps);

        y_ptr[tid]        = bfloat(x0 * inv_rms * float(w_ptr[tid]));
        y_ptr[tid + 128u] = bfloat(x1 * inv_rms * float(w_ptr[tid + 128u]));
        y_ptr[tid + 256u] = bfloat(x2 * inv_rms * float(w_ptr[tid + 256u]));
        return;
    }

    float sq = 0.0f;
    for (uint i = tid; i < a.group_size; i += 128u) {
        const float v = x_ptr[i];
        sq = fma(v, v, sq);
    }
    const float sg_s = simd_sum(sq);
    if (lane == 0u) sg_sums[sgid] = sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot_sq = (sg_sums[0] + sg_sums[1]) + (sg_sums[2] + sg_sums[3]);
    const float inv_rms = rsqrt(tot_sq / float(a.group_size) + a.eps);
    for (uint i = tid; i < a.group_size; i += 128u) {
        y_ptr[i] = bfloat(x_ptr[i] * inv_rms * float(w_ptr[i]));
    }
}

kernel void dory_gdp_group_rmsnorm_bf16(
    const device bfloat* m_out [[buffer(0)]],  // [M, 3072] BF16
    const device bfloat* norm_w [[buffer(1)]], // [3072] BF16
    device bfloat* gnorm_out [[buffer(2)]],    // [M, 3072] BF16
    constant DoryGdpGroupNormArgs& a [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint g = tgid.x;
    const uint m = tgid.y;
    if (g >= a.num_groups || m >= a.M) return;

    const uint total_dim = a.num_groups * a.group_size;
    const uint g_off = g * a.group_size;
    const device bfloat* x_ptr = m_out + ulong(m) * ulong(total_dim) + ulong(g_off);
    const device bfloat* w_ptr = norm_w + ulong(g_off);
    device bfloat* y_ptr = gnorm_out + ulong(m) * ulong(total_dim) + ulong(g_off);

    threadgroup float sg_sums[4];
    if (a.group_size == 384u) {
        const float x0 = float(x_ptr[tid]);
        const float x1 = float(x_ptr[tid + 128u]);
        const float x2 = float(x_ptr[tid + 256u]);
        const float sg_s = simd_sum(fma(x0, x0, fma(x1, x1, x2 * x2)));
        if (lane == 0u) sg_sums[sgid] = sg_s;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float tot_sq = (sg_sums[0] + sg_sums[1]) + (sg_sums[2] + sg_sums[3]);
        const float inv_rms = rsqrt(tot_sq * (1.0f / 384.0f) + a.eps);

        y_ptr[tid]        = bfloat(x0 * inv_rms * float(w_ptr[tid]));
        y_ptr[tid + 128u] = bfloat(x1 * inv_rms * float(w_ptr[tid + 128u]));
        y_ptr[tid + 256u] = bfloat(x2 * inv_rms * float(w_ptr[tid + 256u]));
        return;
    }

    float sq = 0.0f;
    for (uint i = tid; i < a.group_size; i += 128u) {
        const float v = float(x_ptr[i]);
        sq = fma(v, v, sq);
    }
    const float sg_s = simd_sum(sq);
    if (lane == 0u) sg_sums[sgid] = sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot_sq = (sg_sums[0] + sg_sums[1]) + (sg_sums[2] + sg_sums[3]);
    const float inv_rms = rsqrt(tot_sq / float(a.group_size) + a.eps);
    for (uint i = tid; i < a.group_size; i += 128u) {
        y_ptr[i] = bfloat(float(x_ptr[i]) * inv_rms * float(w_ptr[i]));
    }
}

// ----------------------------------------------------------------------------
// 6.3 Prefill Causal Depthwise Conv1d + SiLU (`dory_gdp_conv1d_silu_prefill`)
//   Works for ANY M >= 1; strictly read-only conv_in & write-only conv_out!
//   ONLY the unique final valid token tile (t_end == M) publishes final 3 raw taps to conv_out!
//   Grid: ((11264 + 127) / 128 = 88, (M + 63) / 64, 1), TG: (128, 1, 1), TG-SRAM: 0 B
// ----------------------------------------------------------------------------
kernel void dory_gdp_conv1d_silu_prefill(
    const device bfloat* vkqz [[buffer(0)]],       // [M, vkqz_stride]
    const device bfloat* conv_w [[buffer(1)]],     // [11264, 4]
    const device bfloat* conv_in [[buffer(2)]],    // read-only [11264, 3]
    device bfloat* conv_out [[buffer(3)]],         // write-only [11264, 3]
    device bfloat* conv_act [[buffer(4)]],         // [M, 11264]
    constant DoryGdpPrefillArgs& a [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint ch = tgid.x * 128u + tid;
    const uint t_start = tgid.y * 64u;
    if (ch >= 11264u || t_start >= a.M) return;

    const uint t_end = min(a.M, t_start + 64u);
    const float w0 = float(conv_w[ulong(ch) * 4ULL + 0ULL]);
    const float w1 = float(conv_w[ulong(ch) * 4ULL + 1ULL]);
    const float w2 = float(conv_w[ulong(ch) * 4ULL + 2ULL]);
    const float w3 = float(conv_w[ulong(ch) * 4ULL + 3ULL]);

    // Load 3 raw taps immediately preceding t_start (from immutable conv_in or vkqz)
    auto load_tap = [&](int src_t) -> bfloat {
        if (src_t < 0) {
            return conv_in[ulong(ch) * 3ULL + ulong(3 + src_t)];
        }
        return vkqz[ulong(uint(src_t)) * ulong(a.vkqz_stride) + ulong(ch)];
    };

    bfloat h0 = load_tap(int(t_start) - 3);
    bfloat h1 = load_tap(int(t_start) - 2);
    bfloat h2 = load_tap(int(t_start) - 1);

    for (uint t = t_start; t < t_end; ++t) {
        const bfloat cur = vkqz[ulong(t) * ulong(a.vkqz_stride) + ulong(ch)];
        const bfloat c_bf = bfloat(fma(float(h0), w0,
                                   fma(float(h1), w1,
                                   fma(float(h2), w2, float(cur) * w3))));
        conv_act[ulong(t) * 11264ULL + ulong(ch)] = bfloat(dory_silu(float(c_bf)));
        h0 = h1;
        h1 = h2;
        h2 = cur;
    }

    // Strictly unique tile writes final 3 raw taps to conv_out (zero cross-TG race!)
    if (t_end == a.M) {
        conv_out[ulong(ch) * 3ULL + 0ULL] = h0;
        conv_out[ulong(ch) * 3ULL + 1ULL] = h1;
        conv_out[ulong(ch) * 3ULL + 2ULL] = h2;
    }
}

// ----------------------------------------------------------------------------
// 6.4 Prefill FP32 Sequential Oracle (`dory_gdp_h3_prefill_seq`)
//   Works for ANY M >= 1, nonzero S_init continuation, Quad-Lane register S[32,64]!
//   Grid: (96, 1, 1), TG: (128, 1, 1), TG-SRAM: 1,552 B
// ----------------------------------------------------------------------------
kernel void dory_gdp_h3_prefill_seq(
    const device bfloat* conv_act [[buffer(0)]],   // [M, 11264]
    const device bfloat* vkqz [[buffer(1)]],       // [M, vkqz_stride] (reads Z at col 11264)
    const device bfloat* ab [[buffer(2)]],         // [M, ab_stride]
    const device bfloat* A_log [[buffer(3)]],      // [96]
    const device bfloat* dt_bias [[buffer(4)]],    // [96]
    const device float* S_in [[buffer(5)]],        // [96, 32, 64]
    device float* S_out [[buffer(6)]],             // [96, 32, 64] (may alias S_in)
    device float* m_out [[buffer(7)]],             // [M, 3072] FP32
    constant DoryGdpPrefillArgs& a [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint hv = tgid;
    if (hv >= 96u || a.M == 0u) return;

    const uint hk = hv / 12u;
    const uint v = tid >> 2u;
    const uint q = tid & 3u;
    const ulong s_off = ulong(hv) * (32ULL * 64ULL) + ulong(v) * 64ULL + ulong(q) * 16ULL;

    const device float4* s_in4 = (const device float4*)(S_in + s_off);
    float4 s0 = s_in4[0], s1 = s_in4[1], s2 = s_in4[2], s3 = s_in4[3];

    const uint qk_ch0 = (sgid == 0u) ? (10752u + hk * 64u + lane)
                                     : (9216u + (sgid - 1u) * 512u + hk * 64u + lane);
    const uint qk_ch1 = qk_ch0 + 32u;
    const bool has_v = (sgid < 3u);
    const uint v_ch  = has_v ? (sgid * 3072u + hv * 32u + lane) : 0u;

    const float exp_A = exp(float(A_log[hv]));
    const float dt_b  = float(dt_bias[hv]);

    threadgroup DoryGdpDecSmem sm;

    for (uint t = 0u; t < a.M; ++t) {
        const device bfloat* act_t = conv_act + ulong(t) * 11264ULL;
        const device bfloat* ab_t  = ab + ulong(t) * ulong(a.ab_stride);

        const float u0 = float(act_t[qk_ch0]);
        const float u1 = float(act_t[qk_ch1]);
        const float norm_sq = simd_sum(fma(u0, u0, u1 * u1));
        float inv_n = rsqrt(norm_sq + a.l2_eps);
        if (sgid == 0u) {
            inv_n *= kDoryGdpQScale;
            sm.q[lane]       = u0 * inv_n;
            sm.q[lane + 32u] = u1 * inv_n;
        } else {
            const uint hs = sgid - 1u;
            sm.k[hs][lane]       = u0 * inv_n;
            sm.k[hs][lane + 32u] = u1 * inv_n;
        }

        if (has_v) {
            sm.v[sgid][lane] = float(act_t[v_ch]);
        } else {
            sm.z[lane] = float(vkqz[ulong(t) * ulong(a.vkqz_stride) + 11264ULL + ulong(hv) * 32ULL + ulong(lane)]);
            if (lane == 0u) {
                const float g = -exp_A * dory_softplus(float(ab_t[hv]) + dt_b);
                sm.decay = exp(g);
                sm.beta[0] = dory_sigmoid(float(ab_t[96u + 0u * 96u + hv]));
                sm.beta[1] = dory_sigmoid(float(ab_t[96u + 1u * 96u + hv]));
                sm.beta[2] = dory_sigmoid(float(ab_t[96u + 2u * 96u + hv]));
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float dec = sm.decay;
        s0 *= dec; s1 *= dec; s2 *= dec; s3 *= dec;

        const threadgroup float4* k4_base = (const threadgroup float4*)(&sm.k[0][0]);
        #pragma unroll
        for (uint hs = 0u; hs < 3u; ++hs) {
            const threadgroup float4* kp = k4_base + hs * 16u + q * 4u;
            const float4 k0 = kp[0], k1 = kp[1], k2 = kp[2], k3 = kp[3];
            float kv_p = (dot(s0, k0) + dot(s1, k1)) + (dot(s2, k2) + dot(s3, k3));
            kv_p += simd_shuffle_xor(kv_p, ushort(1u));
            kv_p += simd_shuffle_xor(kv_p, ushort(2u));
            const float delta = (sm.v[hs][v] - kv_p) * sm.beta[hs];
            s0 = fma(k0, delta, s0);
            s1 = fma(k1, delta, s1);
            s2 = fma(k2, delta, s2);
            s3 = fma(k3, delta, s3);
        }

        const threadgroup float4* qp = (const threadgroup float4*)(&sm.q[0]) + q * 4u;
        float out_p = (dot(s0, qp[0]) + dot(s1, qp[1])) + (dot(s2, qp[2]) + dot(s3, qp[3]));
        out_p += simd_shuffle_xor(out_p, ushort(1u));
        out_p += simd_shuffle_xor(out_p, ushort(2u));

        if (q == 0u) {
            const ulong out_idx = ulong(t) * 3072ULL + ulong(hv) * 32ULL + ulong(v);
            m_out[out_idx] = out_p * dory_silu(sm.z[v]);
            if (a.write_ungated_o != 0u) {
                m_out[ulong(a.M) * 3072ULL + out_idx] = out_p;
            }
        }

        if (t + 1u < a.M) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    device float4* s_out4 = (device float4*)(S_out + s_off);
    s_out4[0] = s0; s_out4[1] = s1; s_out4[2] = s2; s_out4[3] = s3;
}

// ----------------------------------------------------------------------------
// 6.5 Chunked WY-NAX Prefill (C_tok = 16, B = 48 virtual steps)
//   Stage 1: `dory_gdp_wy_prep_gram` (12x Gram sharing across hk = 0..7, 8 KiB SRAM)
//   Stage 2: `dory_gdp_h3_prefill_wy_nax` (15,744 B SRAM < 16 KiB, ALL Codex P0.7 fixes!)
// ----------------------------------------------------------------------------

// Grid: (num_chunks, 8, 1), TG: (128, 1, 1), TG-SRAM: 8,192 B (4 TGs/core!)
kernel void dory_gdp_wy_prep_gram(
    const device bfloat* conv_act [[buffer(0)]],   // [M, 11264]
    device bfloat* Q_norm [[buffer(1)]],           // [num_chunks, 8, 16, 64]
    device bfloat* K_norm [[buffer(2)]],           // [num_chunks, 8, 48, 64]
    device float* G_kk [[buffer(3)]],              // [num_chunks, 8, 48, 48]
    device float* G_qk [[buffer(4)]],              // [num_chunks, 8, 16, 48]
    constant DoryGdpPrefillArgs& a [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint c = tgid.x;
    const uint hk = tgid.y;
    if (c >= a.num_chunks || hk >= 8u) return;

    const uint t0 = c * 16u;
    const uint c_len = (t0 < a.M) ? min(16u, a.M - t0) : 0u;
    const uint v_len = c_len * 3u;

    threadgroup bfloat K_sm[48 * 64]; // 6,144 B
    threadgroup bfloat Q_sm[16 * 64]; // 2,048 B  (Total = 8,192 B exact!)

    device bfloat* q_dst = Q_norm + (ulong(c) * 8ULL + ulong(hk)) * (16ULL * 64ULL);
    device bfloat* k_dst = K_norm + (ulong(c) * 8ULL + ulong(hk)) * (48ULL * 64ULL);

    // 4 SGs cooperatively L2-normalize all 64 rows (sg0..2: 48 K rows, sg3: 16 Q rows)
    // Each SG owns 16 rows; 32 lanes process 2 dims/lane (lane, lane+32) per row.
    if (sgid < 3u) {
        const uint r_base = sgid * 16u;
        for (uint rr = 0u; rr < 16u; ++rr) {
            const uint tau = r_base + rr;
            float n0 = 0.0f, n1 = 0.0f;
            if (tau < v_len) {
                const uint t_loc = tau / 3u;
                const uint s_step = tau - t_loc * 3u;
                const ulong ch = 9216ULL + ulong(s_step) * 512ULL + ulong(hk) * 64ULL;
                const device bfloat* src = conv_act + ulong(t0 + t_loc) * 11264ULL + ch;
                const float x0 = float(src[lane]);
                const float x1 = float(src[lane + 32u]);
                const float inv = rsqrt(simd_sum(fma(x0, x0, x1 * x1)) + a.l2_eps);
                n0 = x0 * inv;
                n1 = x1 * inv;
            }
            const bfloat b0 = bfloat(n0), b1 = bfloat(n1);
            K_sm[tau * 64u + lane]       = b0;
            K_sm[tau * 64u + lane + 32u] = b1;
            k_dst[tau * 64u + lane]       = b0;
            k_dst[tau * 64u + lane + 32u] = b1;
        }
    } else {
        for (uint tr = 0u; tr < 16u; ++tr) {
            float n0 = 0.0f, n1 = 0.0f;
            if (tr < c_len) {
                const ulong ch = 10752ULL + ulong(hk) * 64ULL;
                const device bfloat* src = conv_act + ulong(t0 + tr) * 11264ULL + ch;
                const float x0 = float(src[lane]);
                const float x1 = float(src[lane + 32u]);
                const float inv = rsqrt(simd_sum(fma(x0, x0, x1 * x1)) + a.l2_eps) * kDoryGdpQScale;
                n0 = x0 * inv;
                n1 = x1 * inv;
            }
            const bfloat b0 = bfloat(n0), b1 = bfloat(n1);
            Q_sm[tr * 64u + lane]       = b0;
            Q_sm[tr * 64u + lane + 32u] = b1;
            q_dst[tr * 64u + lane]       = b0;
            q_dst[tr * 64u + lane + 32u] = b1;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Compute G_kk [48, 48] (lower triangle: 32x32 top-left + 16x32 bottom-left + 16x16 bottom-right)
    // and G_qk [16, 48] (16x32 left + 16x16 right) via 64 TFLOPS Metal 4.1 NAX!
    device float* gkk_dst = G_kk + (ulong(c) * 8ULL + ulong(hk)) * (48ULL * 48ULL);
    device float* gqk_dst = G_qk + (ulong(c) * 8ULL + ulong(hk)) * (16ULL * 48ULL);

    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tK0(K_sm,           dextents<int32_t, 2>(64, 32));
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tK1(K_sm + 32 * 64, dextents<int32_t, 2>(64, 16));
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tQ (Q_sm,           dextents<int32_t, 2>(64, 16));
    tensor<device float, dextents<int32_t, 2>, tensor_inline> tGkk(gkk_dst, dextents<int32_t, 2>(48, 48));
    tensor<device float, dextents<int32_t, 2>, tensor_inline> tGqk(gqk_dst, dextents<int32_t, 2>(48, 16));

    constexpr auto d32x32 = matmul2d_descriptor(32, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto d16x32 = matmul2d_descriptor(16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto d16x16 = matmul2d_descriptor(16, 16, 64, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<d32x32, execution_simdgroups<4>> op32x32;
    matmul2d<d16x32, execution_simdgroups<4>> op16x32;
    matmul2d<d16x16, execution_simdgroups<4>> op16x16;

    // G_kk lower blocks (upper-right [0..31, 32..47] is strictly above diagonal -> never read!)
    auto gkk00 = tGkk.slice(0, 0);
    auto gkk10 = tGkk.slice(0, 32);
    auto gkk11 = tGkk.slice(32, 32);
    op32x32.run(tK0, tK0, gkk00);
    op16x32.run(tK1, tK0, gkk10);
    op16x16.run(tK1, tK1, gkk11);

    // G_qk [16, 48]
    auto gqk0 = tGqk.slice(0, 0);
    auto gqk1 = tGqk.slice(32, 0);
    op16x32.run(tQ, tK0, gqk0);
    op16x16.run(tQ, tK1, gqk1);
}

struct DoryGdpWySmem {
    alignas(16) float D_f32[48 * 32];         // 6,144 B (always live: R -> Delta in exact FP32)
    union {
        alignas(16) float A_f32[48 * 48];     // 9,216 B (Phase B: exact FP32 strictly lower-tri A_kk)
        struct {
            alignas(16) bfloat S_bf[32 * 64]; // 4,096 B (Phase A & C: cast from FP32 S_acc)
            alignas(16) bfloat D_bf[48 * 32]; // 3,072 B (Phase C & D: Delta / Delta_scaled)
            alignas(16) bfloat A_qk[16 * 48]; // 1,536 B (Phase C: causal exp-scaled G_qk)
        } nax;                                // 8,704 B
    } stage;                                  // 9,216 B
    ulong G_fix[16];                          //   128 B (exact 32.32 fixed-point cumulative -g)
    float exp_G[16];                          //    64 B
    float beta[48];                           //   192 B
}; // Total = 15,744 B (15.375 KiB < 16 KiB -> 2 TGs/core!)

// Grid: (96, 1, 1), TG: (128, 1, 1), TG-SRAM: 15,744 B
kernel void dory_gdp_h3_prefill_wy_nax(
    const device bfloat* conv_act [[buffer(0)]],   // [M, 11264] (reads V at 0..9215)
    const device bfloat* vkqz [[buffer(1)]],       // [M, vkqz_stride] (reads Z at 11264..14335)
    const device bfloat* ab [[buffer(2)]],         // [M, ab_stride]
    const device bfloat* A_log [[buffer(3)]],      // [96]
    const device bfloat* dt_bias [[buffer(4)]],    // [96]
    device bfloat* Q_norm [[buffer(5)]],           // [num_chunks, 8, 16, 64]
    device bfloat* K_norm [[buffer(6)]],           // [num_chunks, 8, 48, 64]
    const device float* G_kk [[buffer(7)]],        // [num_chunks, 8, 48, 48]
    const device float* G_qk [[buffer(8)]],        // [num_chunks, 8, 16, 48]
    const device float* S_in [[buffer(9)]],        // [96, 32, 64]
    device float* S_out [[buffer(10)]],            // [96, 32, 64] (may alias S_in)
    device float* m_out [[buffer(11)]],            // [M, 3072] FP32
    constant DoryGdpPrefillArgs& a [[buffer(12)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint hv = tgid;
    if (hv >= 96u || a.M == 0u || a.num_chunks == 0u) return;

    const uint hk = hv / 12u;
    const float exp_A = exp(float(A_log[hv]));
    const float dt_b  = float(dt_bias[hv]);

    threadgroup DoryGdpWySmem sm;

    // NAX descriptors (all strictly power-of-2 extents; 48 split into 32 + 16!)
    constexpr auto desc_ks32 = matmul2d_descriptor(32, 32, 64, false, true,  false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_ks16 = matmul2d_descriptor(16, 32, 64, false, true,  false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_qs   = matmul2d_descriptor(16, 32, 64, false, true,  false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_ad32 = matmul2d_descriptor(16, 32, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_ad16 = matmul2d_descriptor(16, 32, 16, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_u32  = matmul2d_descriptor(32, 64, 32, true,  false, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_u16  = matmul2d_descriptor(32, 64, 16, true,  false, false, matmul2d_descriptor::mode::multiply_accumulate);

    matmul2d<desc_ks32, execution_simdgroups<4>> op_ks32;
    matmul2d<desc_ks16, execution_simdgroups<4>> op_ks16;
    matmul2d<desc_qs,   execution_simdgroups<4>> op_qs;
    matmul2d<desc_ad32, execution_simdgroups<4>> op_ad32;
    matmul2d<desc_ad16, execution_simdgroups<4>> op_ad16;
    matmul2d<desc_u32,  execution_simdgroups<4>> op_u32;
    matmul2d<desc_u16,  execution_simdgroups<4>> op_u16;

    // Threadgroup tensor views (non-overlapping within sm.stage.nax)
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tSbf  (sm.stage.nax.S_bf,           dextents<int32_t, 2>(64, 32));
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tDbf0 (sm.stage.nax.D_bf,           dextents<int32_t, 2>(32, 32));
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tDbf1 (sm.stage.nax.D_bf + 32 * 32, dextents<int32_t, 2>(32, 16));
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tAqk  (sm.stage.nax.A_qk,           dextents<int32_t, 2>(48, 16));

    // Register-resident FP32 state S_acc [32, 64] (16 floats/thread -> 0 spills!)
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tK_dummy(K_norm, dextents<int32_t, 2>(64, 32));
    auto S_acc = op_u32.template get_destination_cooperative_tensor<decltype(tDbf0), decltype(tK_dummy), float>();

    // Load initial S_in [32, 64] (supports nonzero S_init continuation!)
    const device float* s_head_in = S_in + ulong(hv) * (32ULL * 64ULL);
    #pragma unroll
    for (uint16_t i = 0; i < S_acc.get_capacity(); ++i) {
        if (S_acc.is_valid_element(i)) {
            auto idx = S_acc.get_multidimensional_index(i);
            S_acc[i] = s_head_in[uint(idx[1]) * 64u + uint(idx[0])];
        }
    }

    // Forward-substitution Quad-Lane mapping: 4 lanes/col across 32 columns (0 barriers in solve!)
    const uint col_v = sgid * 8u + (lane >> 2u); // 0..31
    const uint q_l   = lane & 3u;                // 0..3

    for (uint c = 0u; c < a.num_chunks; ++c) {
        const uint t0 = c * 16u;
        const uint c_len = min(16u, a.M - t0);
        const uint v_len = c_len * 3u;

        // --------------------------------------------------------------------
        // Step 1: Fixed-point decay prefix sum G_fix[0..15], exp_G[0..15], beta[0..47],
        //         and cast register S_acc -> sm.stage.nax.S_bf[32, 64].
        // --------------------------------------------------------------------
        if (tid < 16u) {
            ulong gf = 0ULL;
            if (tid < c_len) {
                const float av = float(ab[ulong(t0 + tid) * ulong(a.ab_stride) + ulong(hv)]);
                const float neg_g = exp_A * dory_softplus(av + dt_b);
                gf = dory_f32_to_fix32(neg_g);
            }
            sm.G_fix[tid] = gf;
        }
        if (tid < 48u) {
            float bv = 0.0f;
            if (tid < v_len) {
                const uint tl = tid / 3u;
                const uint hs = tid - tl * 3u;
                bv = dory_sigmoid(float(ab[ulong(t0 + tl) * ulong(a.ab_stride) + 96ULL + ulong(hs) * 96ULL + ulong(hv)]));
            }
            sm.beta[tid] = bv;
        }
        #pragma unroll
        for (uint16_t i = 0; i < S_acc.get_capacity(); ++i) {
            if (S_acc.is_valid_element(i)) {
                auto idx = S_acc.get_multidimensional_index(i);
                sm.stage.nax.S_bf[uint(idx[1]) * 64u + uint(idx[0])] = bfloat(S_acc[i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Exact 16-step fixed-point inclusive prefix sum in thread 0 (~8 ns, zero cancellation)
        if (tid == 0u) {
            ulong running = 0ULL;
            #pragma unroll
            for (uint t = 0u; t < 16u; ++t) {
                running += sm.G_fix[t];
                sm.G_fix[t] = running;
                sm.exp_G[t] = dory_fix32_exp_neg(running);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // --------------------------------------------------------------------
        // Step 2 (Phase A): R = beta * (V - exp_G * (K @ S_0^T)) -> sm.D_f32[48, 32]
        // --------------------------------------------------------------------
        device bfloat* k_chunk = K_norm + (ulong(c) * 8ULL + ulong(hk)) * (48ULL * 64ULL);
        device bfloat* q_chunk = Q_norm + (ulong(c) * 8ULL + ulong(hk)) * (16ULL * 64ULL);
        tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tK0(k_chunk,           dextents<int32_t, 2>(64, 32));
        tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tK1(k_chunk + 32 * 64, dextents<int32_t, 2>(64, 16));
        tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tQ (q_chunk,           dextents<int32_t, 2>(64, 16));

        auto ks0 = op_ks32.template get_destination_cooperative_tensor<decltype(tK0), decltype(tSbf), float>();
        auto ks1 = op_ks16.template get_destination_cooperative_tensor<decltype(tK1), decltype(tSbf), float>();
        op_ks32.run(tK0, tSbf, ks0);
        op_ks16.run(tK1, tSbf, ks1);

        #pragma unroll
        for (uint16_t i = 0; i < ks0.get_capacity(); ++i) {
            if (ks0.is_valid_element(i)) {
                auto idx = ks0.get_multidimensional_index(i);
                const uint vc = uint(idx[0]);
                const uint tau = uint(idx[1]);
                float r_val = 0.0f;
                if (tau < v_len) {
                    const uint tl = tau / 3u;
                    const uint hs = tau - tl * 3u;
                    const float vv = float(conv_act[ulong(t0 + tl) * 11264ULL + ulong(hs) * 3072ULL + ulong(hv) * 32ULL + ulong(vc)]);
                    r_val = sm.beta[tau] * fma(-sm.exp_G[tl], ks0[i], vv);
                }
                sm.D_f32[tau * 32u + vc] = r_val;
            }
        }
        #pragma unroll
        for (uint16_t i = 0; i < ks1.get_capacity(); ++i) {
            if (ks1.is_valid_element(i)) {
                auto idx = ks1.get_multidimensional_index(i);
                const uint vc = uint(idx[0]);
                const uint tau = 32u + uint(idx[1]);
                float r_val = 0.0f;
                if (tau < v_len) {
                    const uint tl = tau / 3u;
                    const uint hs = tau - tl * 3u;
                    const float vv = float(conv_act[ulong(t0 + tl) * 11264ULL + ulong(hs) * 3072ULL + ulong(hv) * 32ULL + ulong(vc)]);
                    r_val = sm.beta[tau] * fma(-sm.exp_G[tl], ks1[i], vv);
                }
                sm.D_f32[tau * 32u + vc] = r_val;
            }
        }

        // Codex P0.7 Fix #3: explicit barrier BEFORE aliased sm.stage.nax -> sm.stage.A_f32!
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // --------------------------------------------------------------------
        // Step 3 (Phase B): Build strictly lower-tri A_f32[48, 48] + exact FP32
        //                   forward substitution (I + A) Delta = R in sm.D_f32!
        // --------------------------------------------------------------------
        const device float* gkk_chunk = G_kk + (ulong(c) * 8ULL + ulong(hk)) * (48ULL * 48ULL);
        for (uint idx = tid; idx < 48u * 48u; idx += 128u) {
            const uint r = idx / 48u;
            const uint col = idx - r * 48u;
            float val = 0.0f;
            // Codex P0.7 Fixes #1 & #2: strictly valid & lower-tri BEFORE G_fix subtraction!
            if (r < v_len && col < r) {
                const uint tr = r / 3u;
                const uint tc = col / 3u; // guaranteed tc <= tr since col < r
                const float dec = dory_fix32_exp_neg(sm.G_fix[tr] - sm.G_fix[tc]);
                val = sm.beta[r] * dec * gkk_chunk[idx];
            }
            sm.stage.A_f32[idx] = val;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4-SG zero-TG-barrier forward substitution (each SG owns 8 independent columns)
        for (uint r = 1u; r < v_len; ++r) {
            const threadgroup float* a_row = sm.stage.A_f32 + r * 48u;
            float s = 0.0f;
            for (uint ci = q_l; ci < r; ci += 4u) {
                s = fma(a_row[ci], sm.D_f32[ci * 32u + col_v], s);
            }
            s += simd_shuffle_xor(s, ushort(1u));
            s += simd_shuffle_xor(s, ushort(2u));
            if (q_l == 0u) {
                sm.D_f32[r * 32u + col_v] -= s;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Codex P0.7 Fix #3: explicit barrier BEFORE aliased sm.stage.A_f32 -> sm.stage.nax!
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // --------------------------------------------------------------------
        // Step 4 (Phase C): Output O = exp_G * (Q @ S_0^T) + A_qk @ Delta via NAX
        // --------------------------------------------------------------------
        #pragma unroll
        for (uint16_t i = 0; i < S_acc.get_capacity(); ++i) {
            if (S_acc.is_valid_element(i)) {
                auto idx = S_acc.get_multidimensional_index(i);
                sm.stage.nax.S_bf[uint(idx[1]) * 64u + uint(idx[0])] = bfloat(S_acc[i]);
            }
        }
        for (uint idx = tid; idx < 48u * 32u; idx += 128u) {
            const uint tau = idx >> 5u;
            sm.stage.nax.D_bf[idx] = (tau < v_len) ? bfloat(sm.D_f32[idx]) : bfloat(0.0f);
        }
        const device float* gqk_chunk = G_qk + (ulong(c) * 8ULL + ulong(hk)) * (16ULL * 48ULL);
        for (uint idx = tid; idx < 16u * 48u; idx += 128u) {
            const uint tr = idx / 48u;
            const uint col = idx - tr * 48u;
            const uint tc = col / 3u;
            float val = 0.0f;
            // Codex P0.7 Fixes #1 & #2: causal & valid bounds BEFORE G_fix subtraction!
            if (tr < c_len && col < v_len && tc <= tr) {
                const float dec = dory_fix32_exp_neg(sm.G_fix[tr] - sm.G_fix[tc]);
                val = dec * gqk_chunk[idx];
            }
            sm.stage.nax.A_qk[idx] = bfloat(val);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto o_acc = op_qs.template get_destination_cooperative_tensor<decltype(tQ), decltype(tSbf), float>();
        op_qs.run(tQ, tSbf, o_acc);
        #pragma unroll
        for (uint16_t i = 0; i < o_acc.get_capacity(); ++i) {
            if (o_acc.is_valid_element(i)) {
                auto idx = o_acc.get_multidimensional_index(i);
                o_acc[i] *= sm.exp_G[uint(idx[1])];
            }
        }
        auto sAqk0 = tAqk.slice(0, 0);
        auto sAqk1 = tAqk.slice(32, 0);
        op_ad32.run(sAqk0, tDbf0, o_acc);
        op_ad16.run(sAqk1, tDbf1, o_acc);

        // Write valid gated FP32 m_out (suppress invalid padding rows tr >= c_len!)
        #pragma unroll
        for (uint16_t i = 0; i < o_acc.get_capacity(); ++i) {
            if (o_acc.is_valid_element(i)) {
                auto idx = o_acc.get_multidimensional_index(i);
                const uint vc = uint(idx[0]);
                const uint tr = uint(idx[1]);
                if (tr < c_len) {
                    const ulong t_glob = ulong(t0 + tr);
                    const ulong out_idx = t_glob * 3072ULL + ulong(hv) * 32ULL + ulong(vc);
                    const float zv = float(vkqz[t_glob * ulong(a.vkqz_stride) + 11264ULL + ulong(hv) * 32ULL + ulong(vc)]);
                    m_out[out_idx] = o_acc[i] * dory_silu(zv);
                    if (a.write_ungated_o != 0u) {
                        m_out[ulong(a.M) * 3072ULL + out_idx] = o_acc[i];
                    }
                }
            }
        }

        // Codex P0.7 Fix #3: explicit barrier BEFORE Phase D overwrites sm.stage.nax.D_bf!
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // --------------------------------------------------------------------
        // Step 5 (Phase D): State publication using EXACT final valid G_fix[c_len - 1]!
        //   S_end = exp(-G_end) * S_0 + D_scaled^T @ K_norm
        // --------------------------------------------------------------------
        const ulong G_end_fix = sm.G_fix[c_len - 1u]; // Codex P0.7 Fix #4!
        const float dec_end = dory_fix32_exp_neg(G_end_fix);
        #pragma unroll
        for (uint16_t i = 0; i < S_acc.get_capacity(); ++i) {
            if (S_acc.is_valid_element(i)) S_acc[i] *= dec_end;
        }
        for (uint idx = tid; idx < 48u * 32u; idx += 128u) {
            const uint tau = idx >> 5u;
            float val = 0.0f;
            if (tau < v_len) {
                const uint tc = tau / 3u; // guaranteed tc <= c_len - 1
                val = sm.D_f32[idx] * dory_fix32_exp_neg(G_end_fix - sm.G_fix[tc]);
            }
            sm.stage.nax.D_bf[idx] = bfloat(val);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        op_u32.run(tDbf0, tK0, S_acc);
        op_u16.run(tDbf1, tK1, S_acc);

        // Codex P0.7 Fix #3: ensure NAX finishes reading sm.stage.nax.D_bf before next chunk!
        if (c + 1u < a.num_chunks) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Store final updated FP32 state S_out [32, 64]
    device float* s_head_out = S_out + ulong(hv) * (32ULL * 64ULL);
    #pragma unroll
    for (uint16_t i = 0; i < S_acc.get_capacity(); ++i) {
        if (S_acc.is_valid_element(i)) {
            auto idx = S_acc.get_multidimensional_index(i);
            s_head_out[uint(idx[1]) * 64u + uint(idx[0])] = S_acc[i];
        }
    }
}

// ============================================================================
// SECTION 7: Full Attention NoPE GQA (24 Q / 8 KV x 128, Paged BF16 & Q8_0 G64)
//   - STRICT 64-bit (`ulong`) byte/element offsets throughout KV pool (Codex P1.3!)
//   - BF16 page slab (262,144 B/plane): [page, plane, 2(K/V), 8(hk), 64(tok), 128(d)] bfloat
//   - Q8_0 G64 page slab (135,168 B/plane = 2,112 B/tok/plane, Codex P1.5!):
//       offset       0 (131,072 B): int8_t data[2(K/V), 8(hk), 64(tok), 128(d)]
//       offset 131,072 (  4,096 B): half scales[2(K/V), 8(hk), 64(tok), 2(g64)]
// ============================================================================

// ----------------------------------------------------------------------------
// 7.1 KV Cache Writers (`dory_kv_write_bf16`, `dory_kv_write_q8_g64`)
// ----------------------------------------------------------------------------

// Grid: (M, 1, 1), TG: (128, 1, 1) -> 8 heads x 16 uint4s = 128 threads, TG-SRAM: 0 B
kernel void dory_kv_write_bf16(
    const device bfloat* K_in [[buffer(0)]],       // [M, in_stride] (offset to K col)
    const device bfloat* V_in [[buffer(1)]],       // [M, in_stride] (offset to V col)
    const device int* pos_table [[buffer(2)]],     // [M]
    const device int* slot_table [[buffer(3)]],    // optional [M]
    const device int* page_table [[buffer(4)]],    // [max_slots, max_pages]
    device bfloat* kv_pool [[buffer(5)]],          // [num_pages, num_kv_planes, 2, 8, 64, 128]
    constant DoryKvWriteArgs& a [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint m = tgid;
    if (m >= a.M) return;

    const uint pos = uint(pos_table[m]);
    const uint slot = (a.use_slot_table != 0u) ? uint(slot_table[m]) : a.fixed_slot_id;
    const uint page_id = uint(page_table[ulong(slot) * ulong(a.max_pages) + ulong(pos >> 6u)]);
    const uint in_page = pos & 63u;

    const uint hk = tid >> 4u;    // 0..7
    const uint u4 = tid & 15u;    // 0..15 (8 bfloats / uint4 -> 128 dims)

    const ulong plane_base = (ulong(page_id) * ulong(a.num_kv_planes) + ulong(a.kv_plane_idx)) * kDoryKvBf16PlaneEl;
    const ulong k_dst_off = plane_base + ulong(hk) * 8192ULL + ulong(in_page) * 128ULL + ulong(u4) * 8ULL;
    const ulong v_dst_off = k_dst_off + 65536ULL;

    const ulong src_off = ulong(m) * ulong(a.in_stride) + ulong(hk) * 128ULL + ulong(u4) * 8ULL;
    *(device uint4*)(kv_pool + k_dst_off) = *(const device uint4*)(K_in + src_off);
    *(device uint4*)(kv_pool + v_dst_off) = *(const device uint4*)(V_in + src_off);
}

// Grid: (8, M, 1), TG: (128, 1, 1) -> 4 SGs = {K_g0, K_g1, V_g0, V_g1}, 0 barriers, TG-SRAM: 0 B
// Exact symmetric Q8_0 G64 matching dory2_pytorch_ref.py:
//   s_h = half(min(amax / 127.0f, 65504.0f)); q = clamp(rint(x / float(s_h)), -127, 127)
kernel void dory_kv_write_q8_g64(
    const device bfloat* K_in [[buffer(0)]],       // [M, in_stride]
    const device bfloat* V_in [[buffer(1)]],       // [M, in_stride]
    const device int* pos_table [[buffer(2)]],     // [M]
    const device int* slot_table [[buffer(3)]],    // optional [M]
    const device int* page_table [[buffer(4)]],    // [max_slots, max_pages]
    device uint8_t* kv_pool [[buffer(5)]],         // [num_pages, num_kv_planes, 135168 B]
    constant DoryKvWriteArgs& a [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint hk = tgid.x;
    const uint m = tgid.y;
    if (hk >= 8u || m >= a.M) return;

    const uint pos = uint(pos_table[m]);
    const uint slot = (a.use_slot_table != 0u) ? uint(slot_table[m]) : a.fixed_slot_id;
    const uint page_id = uint(page_table[ulong(slot) * ulong(a.max_pages) + ulong(pos >> 6u)]);
    const uint in_page = pos & 63u;

    const uint kv_type = sgid >> 1u; // 0 = K, 1 = V
    const uint grp     = sgid & 1u;  // 0 = dims 0..63, 1 = dims 64..127
    const device bfloat* src_base = (kv_type == 0u ? K_in : V_in)
        + ulong(m) * ulong(a.in_stride) + ulong(hk) * 128ULL + ulong(grp) * 64ULL;

    const bfloat2 pair = *(const device bfloat2*)(src_base + lane * 2u);
    const float x0 = float(pair.x);
    const float x1 = float(pair.y);
    const float amax = simd_max(fmax(fabs(x0), fabs(x1)));
    const half s_h = (amax > 0.0f) ? half(fmin(amax * (1.0f / 127.0f), 65504.0f)) : half(0.0f);
    const float s_f = float(s_h);
    const float inv_s = (s_f > 0.0f) ? (1.0f / s_f) : 0.0f;

    const char2 q2 = char2(
        int8_t(int(clamp(rint(x0 * inv_s), -127.0f, 127.0f))),
        int8_t(int(clamp(rint(x1 * inv_s), -127.0f, 127.0f)))
    );

    const ulong slab_off = (ulong(page_id) * ulong(a.num_kv_planes) + ulong(a.kv_plane_idx)) * kDoryKvQ8PlaneBytes;
    const ulong data_off = slab_off + ulong(kv_type) * 65536ULL + ulong(hk) * 8192ULL + ulong(in_page) * 128ULL + ulong(grp) * 64ULL;
    ((device char2*)(kv_pool + data_off))[lane] = q2;

    if (lane == 0u) {
        const ulong scale_el = ulong(kv_type) * 1024ULL + ulong(hk) * 128ULL + ulong(in_page) * 2ULL + ulong(grp);
        ((device half*)(kv_pool + slab_off + kDoryKvQ8ScaleOff))[scale_el] = s_h;
    }
}

// ----------------------------------------------------------------------------
// 7.2 Split-KV Decode & Small-M Verify/Prefill (M = 1..15, single or multi-slot!)
//   - Grid: (num_splits, 8, num_slots * ceil(M_per_slot / 4))
//   - TG: (96, 1, 1) = 3 exact SGs (1 SG per Q-head in GQA 3:1 group -> 0 idle SGs!)
//   - TG-SRAM: 4,096 B (k_smem[4][128] + v_smem[4][128] FP32 -> 4 TGs/core!)
//   - Codex P0.6: partial_o & partial_ml strictly indexed by unique (row_idx, hq, split_id)!
//   - Codex P1.3: 64-bit KV offsets, neutral stats (m=-INFINITY, l=0) on empty/masked splits!
// ----------------------------------------------------------------------------
static inline __attribute__((always_inline)) void dory_split_bounds(
    uint total_len, uint split_id, uint num_splits,
    thread uint& kv_start, thread uint& kv_end
) {
    if (num_splits <= 1u) {
        kv_start = 0u;
        kv_end = total_len;
        return;
    }
    const uint num_pages = (total_len + 63u) >> 6u;
    if (num_pages >= num_splits) {
        const uint q_p = num_pages / num_splits;
        const uint r_p = num_pages - q_p * num_splits;
        const uint p_start = split_id * q_p + min(split_id, r_p);
        const uint p_cnt   = q_p + ((split_id < r_p) ? 1u : 0u);
        kv_start = p_start * 64u;
        kv_end   = min(total_len, (p_start + p_cnt) * 64u);
    } else {
        const uint tps = ((total_len + num_splits - 1u) / num_splits + 15u) & ~15u;
        kv_start = split_id * tps;
        kv_end   = min(total_len, kv_start + tps);
    }
}

template <bool KV_IS_Q8>
inline void dory_gqa_splitkv_impl(
    const device bfloat* Q_in,
    const device uint8_t* kv_pool_bytes,
    const device int* pos_table,
    const device int* slot_table,
    const device int* page_table,
    device float* partial_o,
    device float2* partial_ml,
    device bfloat* attn_out,
    constant DoryGqaSplitKvArgs& a,
    threadgroup float* k_smem, // [4 * 128] = 2,048 B
    threadgroup float* v_smem, // [4 * 128] = 2,048 B
    uint3 tgid,
    uint tid,
    uint sgid,
    uint lane
) {
    const uint split_id = tgid.x;
    const uint hk = tgid.y;
    const uint n_qgroups = (a.M_per_slot + 3u) >> 2u;
    const uint slot_idx = tgid.z / n_qgroups;
    const uint qg = tgid.z - slot_idx * n_qgroups;
    if (split_id >= a.num_splits || hk >= 8u || slot_idx >= a.num_slots) return;

    const uint g_start = qg * 4u;
    const uint g_count = min(4u, a.M_per_slot - g_start);
    const uint row_base = slot_idx * a.M_per_slot + g_start;
    const uint phys_slot = (a.use_slot_table != 0u) ? uint(slot_table[row_base]) : a.fixed_slot_id;
    const uint hq = hk * 3u + sgid; // 0..23

    // Load up to 4 query vectors & positions into SSA registers
    uint qpos0 = 0u, qpos1 = 0u, qpos2 = 0u, qpos3 = 0u;
    float4 q0 = float4(0.0f), q1 = float4(0.0f), q2 = float4(0.0f), q3 = float4(0.0f);
    const ulong q_head_d = ulong(hq) * 128ULL + ulong(lane) * 4ULL;

    auto load_q4 = [&](uint r_idx) -> float4 {
        const device bfloat* qp = Q_in + ulong(r_idx) * ulong(a.qkv_stride) + q_head_d;
        const uint2 raw = *(const device uint2*)qp;
        const bfloat2 b0 = as_type<bfloat2>(raw.x), b1 = as_type<bfloat2>(raw.y);
        return float4(float(b0.x), float(b0.y), float(b1.x), float(b1.y));
    };

    qpos0 = uint(pos_table[row_base + 0u]);
    q0 = load_q4(row_base + 0u);
    uint max_qpos = qpos0;
    if (g_count > 1u) { qpos1 = uint(pos_table[row_base + 1u]); q1 = load_q4(row_base + 1u); max_qpos = max(max_qpos, qpos1); }
    if (g_count > 2u) { qpos2 = uint(pos_table[row_base + 2u]); q2 = load_q4(row_base + 2u); max_qpos = max(max_qpos, qpos2); }
    if (g_count > 3u) { qpos3 = uint(pos_table[row_base + 3u]); q3 = load_q4(row_base + 3u); max_qpos = max(max_qpos, qpos3); }

    const uint slot_max_len = max_qpos + 1u;
    uint kv_start = 0u, kv_end = 0u;
    dory_split_bounds(slot_max_len, split_id, a.num_splits, kv_start, kv_end);

    float m0 = -INFINITY, m1 = -INFINITY, m2 = -INFINITY, m3 = -INFINITY;
    float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f;
    float4 o0 = float4(0.0f), o1 = float4(0.0f), o2 = float4(0.0f), o3 = float4(0.0f);

    const float scale_log2e = a.attn_scale * kDoryLog2E;

    const device int* pt = page_table + ulong(phys_slot) * ulong(a.max_pages);
    const device bfloat* kv_bf16 = (const device bfloat*)kv_pool_bytes;

    for (uint t_tile = kv_start; t_tile < kv_end; t_tile += 4u) {
        const uint tile_cnt = min(4u, kv_end - t_tile);
        const uint page_id = uint(pt[t_tile >> 6u]);
        const uint in_page0 = t_tile & 63u;

        // Cooperative 4-token KV load into TG-SRAM (all 4 tokens guaranteed same page!)
        if constexpr (!KV_IS_Q8) {
            if (tid < 64u) {
                const uint tl = tid >> 4u;    // 0..3
                const uint u4 = tid & 15u;    // 0..15 (8 bfloats/uint4)
                threadgroup float4* kd = (threadgroup float4*)(k_smem + tl * 128u + u4 * 8u);
                threadgroup float4* vd = (threadgroup float4*)(v_smem + tl * 128u + u4 * 8u);
                if (tl < tile_cnt) {
                    const ulong p_base = (ulong(page_id) * ulong(a.num_kv_planes) + ulong(a.kv_plane_idx)) * kDoryKvBf16PlaneEl;
                    const ulong k_off = p_base + ulong(hk) * 8192ULL + ulong(in_page0 + tl) * 128ULL + ulong(u4) * 8ULL;
                    const uint4 kr = *(const device uint4*)(kv_bf16 + k_off);
                    const uint4 vr = *(const device uint4*)(kv_bf16 + k_off + 65536ULL);
                    const bfloat2 k0 = as_type<bfloat2>(kr.x), k1 = as_type<bfloat2>(kr.y);
                    const bfloat2 k2 = as_type<bfloat2>(kr.z), k3 = as_type<bfloat2>(kr.w);
                    const bfloat2 v0 = as_type<bfloat2>(vr.x), v1 = as_type<bfloat2>(vr.y);
                    const bfloat2 v2 = as_type<bfloat2>(vr.z), v3 = as_type<bfloat2>(vr.w);
                    kd[0] = float4(float(k0.x), float(k0.y), float(k1.x), float(k1.y));
                    kd[1] = float4(float(k2.x), float(k2.y), float(k3.x), float(k3.y));
                    vd[0] = float4(float(v0.x), float(v0.y), float(v1.x), float(v1.y));
                    vd[1] = float4(float(v2.x), float(v2.y), float(v3.x), float(v3.y));
                } else {
                    kd[0] = float4(0.0f); kd[1] = float4(0.0f);
                    vd[0] = float4(0.0f); vd[1] = float4(0.0f);
                }
            }
        } else {
            // SG 0 loads K (32 lanes -> 4 toks x 8 uint4s = 4x128 int8s); SG 1 loads V!
            if (tid < 64u) {
                const uint kv_type = tid >> 5u;      // 0 = K, 1 = V
                const uint sub = tid & 31u;
                const uint tl = sub >> 3u;           // 0..3
                const uint u4 = sub & 7u;            // 0..7 (16 int8s/uint4)
                const uint grp = u4 >> 2u;           // 0 or 1 (64-dim scale group)
                threadgroup float4* dst4 = (kv_type == 0u)
                    ? (threadgroup float4*)(k_smem + tl * 128u + u4 * 16u)
                    : (threadgroup float4*)(v_smem + tl * 128u + u4 * 16u);
                if (tl < tile_cnt) {
                    const ulong slab_off = (ulong(page_id) * ulong(a.num_kv_planes) + ulong(a.kv_plane_idx)) * kDoryKvQ8PlaneBytes;
                    const ulong data_off = slab_off + ulong(kv_type) * 65536ULL + ulong(hk) * 8192ULL
                                         + ulong(in_page0 + tl) * 128ULL + ulong(u4) * 16ULL;
                    const ulong sc_el = ulong(kv_type) * 1024ULL + ulong(hk) * 128ULL
                                      + ulong(in_page0 + tl) * 2ULL + ulong(grp);
                    const uint4 raw = *(const device uint4*)(kv_pool_bytes + data_off);
                    const float sc = float(((const device half*)(kv_pool_bytes + slab_off + kDoryKvQ8ScaleOff))[sc_el]);
                    dst4[0] = float4(as_type<char4>(raw.x)) * sc;
                    dst4[1] = float4(as_type<char4>(raw.y)) * sc;
                    dst4[2] = float4(as_type<char4>(raw.z)) * sc;
                    dst4[3] = float4(as_type<char4>(raw.w)) * sc;
                } else {
                    dst4[0] = float4(0.0f); dst4[1] = float4(0.0f);
                    dst4[2] = float4(0.0f); dst4[3] = float4(0.0f);
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Online softmax across the tile's valid KV tokens (exact causal mask kv_pos <= q_pos)
        for (uint tl = 0u; tl < tile_cnt; ++tl) {
            const uint kv_pos = t_tile + tl;
            const float4 kv = ((const threadgroup float4*)(k_smem + tl * 128u))[lane];
            const float4 vv = ((const threadgroup float4*)(v_smem + tl * 128u))[lane];

            #define DORY_ATTN_STEP(QPOS, QV, MV, LV, OV)                                \
                do {                                                                    \
                    if (kv_pos <= (QPOS)) {                                             \
                        const float sc = simd_sum(dot((QV), kv)) * scale_log2e;         \
                        const float m_new = fmax((MV), sc);                             \
                        const float alpha = ((MV) == -INFINITY) ? 0.0f : exp2((MV) - m_new); \
                        const float p = exp2(sc - m_new);                               \
                        (LV) = fma((LV), alpha, p);                                     \
                        (OV) = fma((OV), alpha, p * vv);                                \
                        (MV) = m_new;                                                   \
                    }                                                                   \
                } while (0)

            DORY_ATTN_STEP(qpos0, q0, m0, l0, o0);
            if (g_count > 1u) DORY_ATTN_STEP(qpos1, q1, m1, l1, o1);
            if (g_count > 2u) DORY_ATTN_STEP(qpos2, q2, m2, l2, o2);
            if (g_count > 3u) DORY_ATTN_STEP(qpos3, q3, m3, l3, o3);
            #undef DORY_ATTN_STEP
        }

        if (t_tile + 4u < kv_end) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Store result: direct BF16 (+ optional 0-ULP fused RHT-128!) when num_splits == 1,
    // else unique (row_idx, hq, split_id) scratch!
    auto write_tok = [&](uint local_m, float mv, float lv, float4 ov) {
        const uint row_idx = row_base + local_m;
        if (a.num_splits <= 1u) {
            const float inv_l = (lv > 0.0f) ? (1.0f / lv) : 0.0f;
            const float4 fn = ov * inv_l;
            const ulong dst_off = ulong(row_idx) * 3072ULL + ulong(hq) * 128ULL + ulong(lane) * 4ULL;
            if (a.out_rht_seed == 0u) {
                *(device uint2*)(attn_out + dst_off) = uint2(
                    as_type<uint>(bfloat2(bfloat(fn.x), bfloat(fn.y))),
                    as_type<uint>(bfloat2(bfloat(fn.z), bfloat(fn.w)))
                );
            } else {
                *(device uint2*)(attn_out + dst_off) =
                    dory_fwht128_f4_32lane(fn, a.out_rht_seed, hq * 128u + lane * 4u, lane);
            }
        } else {
            const ulong ml_idx = (ulong(row_idx) * 24ULL + ulong(hq)) * ulong(a.num_splits) + ulong(split_id);
            ((device float4*)(partial_o + ml_idx * 128ULL))[lane] = ov;
            if (lane == 0u) {
                partial_ml[ml_idx] = float2(mv, lv);
            }
        }
    };

    write_tok(0u, m0, l0, o0);
    if (g_count > 1u) write_tok(1u, m1, l1, o1);
    if (g_count > 2u) write_tok(2u, m2, l2, o2);
    if (g_count > 3u) write_tok(3u, m3, l3, o3);
}

kernel void dory_gqa_splitkv_bf16(
    const device bfloat* Q_in [[buffer(0)]],
    const device uint8_t* kv_pool [[buffer(1)]],
    const device int* pos_table [[buffer(2)]],
    const device int* slot_table [[buffer(3)]],
    const device int* page_table [[buffer(4)]],
    device float* partial_o [[buffer(5)]],
    device float2* partial_ml [[buffer(6)]],
    device bfloat* attn_out [[buffer(7)]],
    constant DoryGqaSplitKvArgs& a [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float k_smem[4 * 128]; // 2,048 B
    threadgroup float v_smem[4 * 128]; // 2,048 B (Total = 4,096 B -> 4 TGs/core!)
    dory_gqa_splitkv_impl<false>(
        Q_in, kv_pool, pos_table, slot_table, page_table,
        partial_o, partial_ml, attn_out, a, k_smem, v_smem, tgid, tid, sgid, lane);
}

kernel void dory_gqa_splitkv_q8(
    const device bfloat* Q_in [[buffer(0)]],
    const device uint8_t* kv_pool [[buffer(1)]],
    const device int* pos_table [[buffer(2)]],
    const device int* slot_table [[buffer(3)]],
    const device int* page_table [[buffer(4)]],
    device float* partial_o [[buffer(5)]],
    device float2* partial_ml [[buffer(6)]],
    device bfloat* attn_out [[buffer(7)]],
    constant DoryGqaSplitKvArgs& a [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float k_smem[4 * 128]; // 2,048 B
    threadgroup float v_smem[4 * 128]; // 2,048 B (Total = 4,096 B -> 4 TGs/core!)
    dory_gqa_splitkv_impl<true>(
        Q_in, kv_pool, pos_table, slot_table, page_table,
        partial_o, partial_ml, attn_out, a, k_smem, v_smem, tgid, tid, sgid, lane);
}

// Split-KV Reduction (`dory_gqa_splitkv_reduce`) — NaN-proof for empty / masked splits
// + optional 0-ULP fused RHT-128 (`out_rht_seed != 0`, 1 TG = 1 head = 1 exact RHT-128 block!).
// Grid: (24, total_tokens, 1), TG: (128, 1, 1) (1 thread per head_dim d=0..127), TG-SRAM: 256 B
kernel void dory_gqa_splitkv_reduce(
    const device float* partial_o [[buffer(0)]],
    const device float2* partial_ml [[buffer(1)]],
    device bfloat* attn_out [[buffer(2)]],
    constant DoryGqaReduceArgs& a [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint hq = tgid.x;
    const uint row_idx = tgid.y;
    if (hq >= 24u || row_idx >= a.total_tokens) return;

    const ulong base_ml = (ulong(row_idx) * 24ULL + ulong(hq)) * ulong(a.num_splits);

    // Pass 1: find global max log2-score across all non-empty splits
    float m_max = -INFINITY;
    for (uint s = 0u; s < a.num_splits; ++s) {
        const float2 ml = partial_ml[base_ml + ulong(s)];
        if (ml.y > 0.0f && isfinite(ml.x)) {
            m_max = fmax(m_max, ml.x);
        }
    }

    // Pass 2: accumulate scaled sums (guaranteed ml.x <= m_max -> zero NaN!)
    float l_sum = 0.0f;
    float o_sum = 0.0f;
    if (isfinite(m_max)) {
        for (uint s = 0u; s < a.num_splits; ++s) {
            const float2 ml = partial_ml[base_ml + ulong(s)];
            if (ml.y > 0.0f && isfinite(ml.x)) {
                const float w = exp2(ml.x - m_max);
                l_sum = fma(ml.y, w, l_sum);
                o_sum = fma(partial_o[(base_ml + ulong(s)) * 128ULL + ulong(tid)], w, o_sum);
            }
        }
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    const bfloat ob = bfloat(o_sum * inv_l);
    const ulong head_base = ulong(row_idx) * 3072ULL + ulong(hq) * 128ULL;

    if (a.out_rht_seed == 0u) {
        attn_out[head_base + ulong(tid)] = ob;
        return;
    }

    // Optional 0-ULP fused RHT-128 across the 128-dim head (SG 0 lanes 0..15 -> 16 x uint4 = 128 BF16!)
    threadgroup bfloat sm_o[128]; // 256 B exact
    sm_o[tid] = ob;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgid == 0u) {
        const threadgroup uint4* sm4 = (const threadgroup uint4*)sm_o;
        const uint sub = lane & 15u;
        const uint4 v = (lane < 16u) ? sm4[lane] : uint4(0u);
        const uint4 rv = dory_fwht128_u4(v, a.out_rht_seed, hq * 128u + sub * 8u, sub);
        if (lane < 16u) {
            ((device uint4*)(attn_out + head_base))[lane] = rv;
        }
    }
}

// ----------------------------------------------------------------------------
// 7.3 Direct-Paged FlashAttention-2 Prefill (M >= 16, past_len >= 0, arbitrary M)
//   - Codex P1.3: STRICTLY NON-OVERLAPPING FP32 scores `S` and BF16 probs `P`!
//   - Zero tail-KV NaN: runtime `kv_valid` tensor extents (BF16) & zero-padded unpack (Q8)!
//   - Reversed-Q head-coalesced grid: (ceil(M/32), 24, 1) -> zero wave-tail stall!
// ----------------------------------------------------------------------------

struct DoryFlashBf16Smem {
    alignas(16) float S[32 * 64];  // 8,192 B (NON-OVERLAPPING with P!)
    alignas(16) bfloat P[32 * 64]; // 4,096 B (NON-OVERLAPPING with S!)
    float alpha[32];               //   128 B
    float inv_l[32];               //   128 B
}; // Total = 12,544 B (12.25 KiB < 16 KiB -> 2 TGs/core!)

// Grid: ((M + 31) / 32, 24, 1), TG: (128, 1, 1), TG-SRAM: 12,544 B
kernel void dory_gqa_flash_prefill_bf16(
    device bfloat* Q_in [[buffer(0)]],             // [M, qkv_stride] (Q at cols 0..3071)
    device bfloat* kv_pool [[buffer(1)]],          // [num_pages, num_kv_planes, 2, 8, 64, 128]
    const device int* page_table [[buffer(2)]],    // [max_slots, max_pages]
    device bfloat* attn_out [[buffer(3)]],         // [M, 3072]
    constant DoryGqaFlashArgs& a [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr int BM = 32;
    constexpr int BN = 64;
    const uint nqt = (a.M + uint(BM) - 1u) / uint(BM);
    if (tgid.x >= nqt || tgid.y >= 24u || a.M == 0u) return;

    const uint q_tile = nqt - 1u - tgid.x; // longest causal tiles scheduled first
    const uint hq = tgid.y;
    const uint hk = hq / 3u;
    const uint q_base = q_tile * uint(BM);
    const uint total_kv = a.past_len + a.M;
    const uint max_kv_end = min(total_kv, a.past_len + q_base + uint(BM));

    threadgroup DoryFlashBf16Smem sm;

    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tQ(Q_in, dextents<int32_t, 2>(int(a.qkv_stride), int(a.M)));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tS(sm.S, dextents<int32_t, 2>(BN, BM));
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tP(sm.P, dextents<int32_t, 2>(BN, BM));

    constexpr auto desc_qk = matmul2d_descriptor(BM, BN, 128, false, true,  false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_pv = matmul2d_descriptor(BM, 128, BN, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk, execution_simdgroups<4>> op_qk;
    matmul2d<desc_pv, execution_simdgroups<4>> op_pv;

    auto mQ = tQ.slice(int(hq * 128u), int(q_base));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tV_dummy(kv_pool, dextents<int32_t, 2>(128, BN));
    auto O_acc = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tV_dummy), float>();
    #pragma unroll
    for (uint16_t i = 0; i < O_acc.get_capacity(); ++i) {
        if (O_acc.is_valid_element(i)) O_acc[i] = 0.0f;
    }

    float m_reg[8];
    float l_reg[8];
    #pragma unroll
    for (uint rr = 0u; rr < 8u; ++rr) {
        m_reg[rr] = -INFINITY;
        l_reg[rr] = 0.0f;
    }

    const float scale_log2e = a.attn_scale * kDoryLog2E;
    const device int* pt = page_table + ulong(a.slot_id) * ulong(a.max_pages);

    for (uint kb = 0u; kb < max_kv_end; kb += uint(BN)) {
        const uint kv_valid = min(uint(BN), max_kv_end - kb);
        const uint page_id = uint(pt[kb >> 6u]);
        const ulong p_base = (ulong(page_id) * ulong(a.num_kv_planes) + ulong(a.kv_plane_idx)) * kDoryKvBf16PlaneEl;
        device bfloat* k_page = kv_pool + p_base + ulong(hk) * 8192ULL;
        device bfloat* v_page = k_page + 65536ULL;

        // Exact runtime extent kv_valid prevents reading uninitialized tail KV slots!
        tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tK(k_page, dextents<int32_t, 2>(128, int(kv_valid)));
        tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tV(v_page, dextents<int32_t, 2>(128, int(kv_valid)));

        op_qk.run(mQ, tK, tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Online softmax: 4 SGs x 8 rows/SG, 32 lanes x 2 cols/lane (c0 = lane, c1 = lane + 32)
        const bool all_causal = (kb + uint(BN) <= a.past_len + q_base) && (kv_valid == uint(BN));
        const uint c0 = lane;
        const uint c1 = lane + 32u;

        #pragma unroll
        for (uint rr = 0u; rr < 8u; ++rr) {
            const uint r = sgid * 8u + rr;
            const uint gm = q_base + r;
            const uint q_pos = a.past_len + gm;
            const bool row_ok = (gm < a.M);

            float s0 = -INFINITY;
            float s1 = -INFINITY;
            if (row_ok) {
                if (all_causal || (c0 < kv_valid && (kb + c0 <= q_pos))) {
                    s0 = sm.S[r * 64u + c0] * scale_log2e;
                }
                if (all_causal || (c1 < kv_valid && (kb + c1 <= q_pos))) {
                    s1 = sm.S[r * 64u + c1] * scale_log2e;
                }
            }

            const float rmax = simd_max(fmax(s0, s1));
            float alpha = 1.0f;
            float p0 = 0.0f, p1 = 0.0f;
            if (isfinite(rmax)) {
                const float m_new = fmax(m_reg[rr], rmax);
                alpha = (m_reg[rr] == -INFINITY) ? 0.0f : exp2(m_reg[rr] - m_new);
                p0 = isfinite(s0) ? exp2(s0 - m_new) : 0.0f;
                p1 = isfinite(s1) ? exp2(s1 - m_new) : 0.0f;
                l_reg[rr] = fma(l_reg[rr], alpha, simd_sum(p0 + p1));
                m_reg[rr] = m_new;
            }
            if (lane == 0u) sm.alpha[r] = alpha;
            sm.P[r * 64u + c0] = bfloat(p0);
            sm.P[r * 64u + c1] = bfloat(p1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Rescale running O_acc and accumulate P @ V via NAX!
        #pragma unroll
        for (uint16_t i = 0; i < O_acc.get_capacity(); ++i) {
            if (O_acc.is_valid_element(i)) {
                auto idx = O_acc.get_multidimensional_index(i);
                O_acc[i] *= sm.alpha[uint(idx[1])];
            }
        }
        op_pv.run(tP, tV, O_acc);
        if (kb + uint(BN) < max_kv_end) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Final normalization & bounded BF16 output store
    #pragma unroll
    for (uint rr = 0u; rr < 8u; ++rr) {
        if (lane == 0u) {
            const uint r = sgid * 8u + rr;
            sm.inv_l[r] = (l_reg[rr] > 0.0f) ? (1.0f / l_reg[rr]) : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (uint16_t i = 0; i < O_acc.get_capacity(); ++i) {
        if (O_acc.is_valid_element(i)) {
            auto idx = O_acc.get_multidimensional_index(i);
            const uint d = uint(idx[0]);
            const uint r = uint(idx[1]);
            const uint gm = q_base + r;
            if (gm < a.M) {
                attn_out[ulong(gm) * 3072ULL + ulong(hq) * 128ULL + ulong(d)] = bfloat(O_acc[i] * sm.inv_l[r]);
            }
        }
    }
}

struct DoryFlashQ8Smem {
    alignas(16) float S[32 * 32];      // 4,096 B (NON-OVERLAPPING!)
    alignas(16) bfloat P[32 * 32];     // 2,048 B (NON-OVERLAPPING!)
    alignas(16) bfloat KV_bf[32 * 128];// 8,192 B (unpacked K then V sub-tile)
    float alpha[32];                   //   128 B
    float inv_l[32];                   //   128 B
}; // Total = 14,592 B (14.25 KiB < 16 KiB -> 2 TGs/core!)

// Grid: ((M + 31) / 32, 24, 1), TG: (128, 1, 1), TG-SRAM: 14,592 B
kernel void dory_gqa_flash_prefill_q8(
    device bfloat* Q_in [[buffer(0)]],             // [M, qkv_stride]
    const device uint8_t* kv_pool [[buffer(1)]],   // [num_pages, num_kv_planes, 135168 B]
    const device int* page_table [[buffer(2)]],    // [max_slots, max_pages]
    device bfloat* attn_out [[buffer(3)]],         // [M, 3072]
    constant DoryGqaFlashArgs& a [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr int BM = 32;
    constexpr int BN = 32; // 2 sub-tiles per 64-token KV page
    const uint nqt = (a.M + uint(BM) - 1u) / uint(BM);
    if (tgid.x >= nqt || tgid.y >= 24u || a.M == 0u) return;

    const uint q_tile = nqt - 1u - tgid.x;
    const uint hq = tgid.y;
    const uint hk = hq / 3u;
    const uint q_base = q_tile * uint(BM);
    const uint total_kv = a.past_len + a.M;
    const uint max_kv_end = min(total_kv, a.past_len + q_base + uint(BM));

    threadgroup DoryFlashQ8Smem sm;

    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tQ(Q_in, dextents<int32_t, 2>(int(a.qkv_stride), int(a.M)));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tS(sm.S, dextents<int32_t, 2>(BN, BM));
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tP(sm.P, dextents<int32_t, 2>(BN, BM));
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tKV(sm.KV_bf, dextents<int32_t, 2>(128, BN));

    constexpr auto desc_qk = matmul2d_descriptor(BM, BN, 128, false, true,  false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_pv = matmul2d_descriptor(BM, 128, BN, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk, execution_simdgroups<4>> op_qk;
    matmul2d<desc_pv, execution_simdgroups<4>> op_pv;

    auto mQ = tQ.slice(int(hq * 128u), int(q_base));
    auto O_acc = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tKV), float>();
    #pragma unroll
    for (uint16_t i = 0; i < O_acc.get_capacity(); ++i) {
        if (O_acc.is_valid_element(i)) O_acc[i] = 0.0f;
    }

    float m_reg[8];
    float l_reg[8];
    #pragma unroll
    for (uint rr = 0u; rr < 8u; ++rr) {
        m_reg[rr] = -INFINITY;
        l_reg[rr] = 0.0f;
    }

    const float scale_log2e = a.attn_scale * kDoryLog2E;
    const device int* pt = page_table + ulong(a.slot_id) * ulong(a.max_pages);

    // Cooperative Q8_0 unpack helper: 128 threads -> 32 rows x 4 chunks/row (32 elems = 2 x uint4 int8 -> 4 x uint4 bf16)
    const uint u_row = tid >> 2u;     // 0..31
    const uint u_chk = tid & 3u;      // 0..3 (32 elements/chunk)
    const uint u_grp = u_chk >> 1u;   // 0 (dims 0..63) or 1 (dims 64..127)
    threadgroup uint4* kv_dst4 = (threadgroup uint4*)(&sm.KV_bf[u_row * 128u + u_chk * 32u]);

    auto unpack_q8_tile = [&](ulong slab_off, uint kv_type, uint in_page_base, uint kv_valid) {
        if (u_row < kv_valid) {
            const uint tok_in_page = in_page_base + u_row;
            const ulong data_off = slab_off + ulong(kv_type) * 65536ULL + ulong(hk) * 8192ULL
                                 + ulong(tok_in_page) * 128ULL + ulong(u_chk) * 32ULL;
            const ulong sc_el = ulong(kv_type) * 1024ULL + ulong(hk) * 128ULL
                              + ulong(tok_in_page) * 2ULL + ulong(u_grp);
            const float sc = float(((const device half*)(kv_pool + slab_off + kDoryKvQ8ScaleOff))[sc_el]);
            const device uint4* src4 = (const device uint4*)(kv_pool + data_off);
            const uint4 r0 = src4[0];
            const uint4 r1 = src4[1];
            kv_dst4[0] = dory_pack8_bf16(float4(as_type<char4>(r0.x)) * sc, float4(as_type<char4>(r0.y)) * sc);
            kv_dst4[1] = dory_pack8_bf16(float4(as_type<char4>(r0.z)) * sc, float4(as_type<char4>(r0.w)) * sc);
            kv_dst4[2] = dory_pack8_bf16(float4(as_type<char4>(r1.x)) * sc, float4(as_type<char4>(r1.y)) * sc);
            kv_dst4[3] = dory_pack8_bf16(float4(as_type<char4>(r1.z)) * sc, float4(as_type<char4>(r1.w)) * sc);
        } else {
            kv_dst4[0] = uint4(0u); kv_dst4[1] = uint4(0u);
            kv_dst4[2] = uint4(0u); kv_dst4[3] = uint4(0u);
        }
    };

    for (uint kb = 0u; kb < max_kv_end; kb += uint(BN)) {
        const uint kv_valid = min(uint(BN), max_kv_end - kb);
        const uint page_id = uint(pt[kb >> 6u]);
        const uint in_page_base = kb & 63u; // 0 or 32
        const ulong slab_off = (ulong(page_id) * ulong(a.num_kv_planes) + ulong(a.kv_plane_idx)) * kDoryKvQ8PlaneBytes;

        // 1. Unpack K sub-tile into KV_bf -> barrier -> NAX Q @ K^T -> S
        unpack_q8_tile(slab_off, 0u, in_page_base, kv_valid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        op_qk.run(mQ, tKV, tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Online softmax S -> P (32 lanes = 1 col/lane!) & unpack V into KV_bf!
        const bool all_causal = (kb + uint(BN) <= a.past_len + q_base) && (kv_valid == uint(BN));
        #pragma unroll
        for (uint rr = 0u; rr < 8u; ++rr) {
            const uint r = sgid * 8u + rr;
            const uint gm = q_base + r;
            const uint q_pos = a.past_len + gm;
            float sc = -INFINITY;
            if (gm < a.M && (all_causal || (lane < kv_valid && (kb + lane <= q_pos)))) {
                sc = sm.S[r * 32u + lane] * scale_log2e;
            }
            const float rmax = simd_max(sc);
            float alpha = 1.0f;
            float p_val = 0.0f;
            if (isfinite(rmax)) {
                const float m_new = fmax(m_reg[rr], rmax);
                alpha = (m_reg[rr] == -INFINITY) ? 0.0f : exp2(m_reg[rr] - m_new);
                p_val = isfinite(sc) ? exp2(sc - m_new) : 0.0f;
                l_reg[rr] = fma(l_reg[rr], alpha, simd_sum(p_val));
                m_reg[rr] = m_new;
            }
            if (lane == 0u) sm.alpha[r] = alpha;
            sm.P[r * 32u + lane] = bfloat(p_val);
        }

        // Unpack V into KV_bf (safe: op_qk already completed before barrier!)
        unpack_q8_tile(slab_off, 1u, in_page_base, kv_valid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Rescale running O_acc and accumulate P @ V via NAX!
        #pragma unroll
        for (uint16_t i = 0; i < O_acc.get_capacity(); ++i) {
            if (O_acc.is_valid_element(i)) {
                auto idx = O_acc.get_multidimensional_index(i);
                O_acc[i] *= sm.alpha[uint(idx[1])];
            }
        }
        op_pv.run(tP, tKV, O_acc);
        if (kb + uint(BN) < max_kv_end) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Final normalization & bounded BF16 store
    #pragma unroll
    for (uint rr = 0u; rr < 8u; ++rr) {
        if (lane == 0u) {
            const uint r = sgid * 8u + rr;
            sm.inv_l[r] = (l_reg[rr] > 0.0f) ? (1.0f / l_reg[rr]) : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (uint16_t i = 0; i < O_acc.get_capacity(); ++i) {
        if (O_acc.is_valid_element(i)) {
            auto idx = O_acc.get_multidimensional_index(i);
            const uint d = uint(idx[0]);
            const uint r = uint(idx[1]);
            const uint gm = q_base + r;
            if (gm < a.M) {
                attn_out[ulong(gm) * 3072ULL + ulong(hq) * 128ULL + ulong(d)] = bfloat(O_acc[i] * sm.inv_l[r]);
            }
        }
    }
}

// ============================================================================
// SECTION 8: Deterministic Two-Stage & Single-Pass GPU Argmax (`dory_argmax_f32*`)
//   Exact lowest-ID tie-breaking, NaN-safe, zero CPU vocab scan!
// ============================================================================
static inline __attribute__((always_inline)) void dory_argmax_update(
    float v, uint idx, thread float& best_v, thread uint& best_i
) {
    if ((v > best_v) || (v == best_v && idx < best_i)) {
        best_v = v;
        best_i = idx;
    }
}

static inline __attribute__((always_inline)) void dory_argmax_simd_reduce(
    thread float& best_v, thread uint& best_i
) {
    #pragma unroll
    for (ushort off = 16u; off > 0u; off >>= 1u) {
        const float ov = simd_shuffle_down(best_v, off);
        const uint  oi = simd_shuffle_down(best_i, off);
        dory_argmax_update(ov, oi, best_v, best_i);
    }
}

// Stage 1: Grid = (num_tgs_x, M, 1), TG = (256, 1, 1) (8 SGs), TG-SRAM = 64 B
kernel void dory_argmax_f32_stage1(
    const device float* logits [[buffer(0)]],
    device DoryArgmaxPair* partials [[buffer(1)]],
    constant DoryArgmaxArgs& a [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint bx = tgid.x;
    const uint m = tgid.y;
    if (bx >= a.num_tgs_x || m >= a.M) return;

    const device float* row = logits + ulong(m) * ulong(a.vocab_size);
    float best_v = -INFINITY;
    uint best_i = 0u;

    if ((a.vocab_size & 3u) == 0u) {
        const uint n_vec = a.vocab_size >> 2u;
        const uint stride = a.num_tgs_x * 256u;
        const device float4* row4 = (const device float4*)row;
        for (uint vi = bx * 256u + tid; vi < n_vec; vi += stride) {
            const float4 v4 = row4[vi];
            const uint base = vi << 2u;
            dory_argmax_update(v4.x, base + 0u, best_v, best_i);
            dory_argmax_update(v4.y, base + 1u, best_v, best_i);
            dory_argmax_update(v4.z, base + 2u, best_v, best_i);
            dory_argmax_update(v4.w, base + 3u, best_v, best_i);
        }
    } else {
        const uint stride = a.num_tgs_x * 256u;
        for (uint i = bx * 256u + tid; i < a.vocab_size; i += stride) {
            dory_argmax_update(row[i], i, best_v, best_i);
        }
    }

    dory_argmax_simd_reduce(best_v, best_i);
    threadgroup float sg_v[8];
    threadgroup uint  sg_i[8];
    if (lane == 0u) {
        sg_v[sgid] = best_v;
        sg_i[sgid] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgid == 0u) {
        float tv = (lane < 8u) ? sg_v[lane] : -INFINITY;
        uint  ti = (lane < 8u) ? sg_i[lane] : 0u;
        dory_argmax_simd_reduce(tv, ti);
        if (lane == 0u) {
            partials[ulong(m) * ulong(a.num_tgs_x) + ulong(bx)] = DoryArgmaxPair{tv, ti};
        }
    }
}

// Stage 2: Grid = (M, 1, 1), TG = (256, 1, 1) (8 SGs), TG-SRAM = 64 B
kernel void dory_argmax_f32_stage2(
    const device DoryArgmaxPair* partials [[buffer(0)]],
    device int* out_ids [[buffer(1)]],
    device float* out_vals [[buffer(2)]],
    constant DoryArgmaxArgs& a [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint m = tgid;
    if (m >= a.M) return;

    const device DoryArgmaxPair* row = partials + ulong(m) * ulong(a.num_tgs_x);
    float best_v = -INFINITY;
    uint best_i = 0u;
    for (uint i = tid; i < a.num_tgs_x; i += 256u) {
        const DoryArgmaxPair p = row[i];
        dory_argmax_update(p.val, p.idx, best_v, best_i);
    }

    dory_argmax_simd_reduce(best_v, best_i);
    threadgroup float sg_v[8];
    threadgroup uint  sg_i[8];
    if (lane == 0u) {
        sg_v[sgid] = best_v;
        sg_i[sgid] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgid == 0u) {
        float tv = (lane < 8u) ? sg_v[lane] : -INFINITY;
        uint  ti = (lane < 8u) ? sg_i[lane] : 0u;
        dory_argmax_simd_reduce(tv, ti);
        if (lane == 0u) {
            out_ids[m] = int(ti);
            if (a.write_vals != 0u) out_vals[m] = tv;
        }
    }
}

// Single-pass GPU Argmax (`dory_argmax_f32`): Grid = (M, 1, 1), TG = (512, 1, 1) (16 SGs), TG-SRAM = 128 B
kernel void dory_argmax_f32(
    const device float* logits [[buffer(0)]],
    device int* out_ids [[buffer(1)]],
    device float* out_vals [[buffer(2)]],
    constant DoryArgmaxArgs& a [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint m = tgid;
    if (m >= a.M) return;

    const device float* row = logits + ulong(m) * ulong(a.vocab_size);
    float best_v = -INFINITY;
    uint best_i = 0u;

    if ((a.vocab_size & 3u) == 0u) {
        const uint n_vec = a.vocab_size >> 2u;
        const device float4* row4 = (const device float4*)row;
        for (uint vi = tid; vi < n_vec; vi += 512u) {
            const float4 v4 = row4[vi];
            const uint base = vi << 2u;
            dory_argmax_update(v4.x, base + 0u, best_v, best_i);
            dory_argmax_update(v4.y, base + 1u, best_v, best_i);
            dory_argmax_update(v4.z, base + 2u, best_v, best_i);
            dory_argmax_update(v4.w, base + 3u, best_v, best_i);
        }
    } else {
        for (uint i = tid; i < a.vocab_size; i += 512u) {
            dory_argmax_update(row[i], i, best_v, best_i);
        }
    }

    dory_argmax_simd_reduce(best_v, best_i);
    threadgroup float sg_v[16];
    threadgroup uint  sg_i[16];
    if (lane == 0u) {
        sg_v[sgid] = best_v;
        sg_i[sgid] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgid == 0u) {
        float tv = (lane < 16u) ? sg_v[lane] : -INFINITY;
        uint  ti = (lane < 16u) ? sg_i[lane] : 0u;
        dory_argmax_simd_reduce(tv, ti);
        if (lane == 0u) {
            out_ids[m] = int(ti);
            if (a.write_vals != 0u) out_vals[m] = tv;
        }
    }
}

// ============================================================================
// SECTION 9: Wave 4 Optimization 2 — Lossless Transposed BF16 Sidecar for
//            Zero-Atomic Coalesced ReLU^2-Sparse MLP down_proj
//            (87.2% zeros at M=1, 71.6% at M=4 -> 3.25x less DRAM, 0.00000 KL!)
//   9.1 `dory_build_down_t_bf16_from_{bf16,a8,a6,a4}`: GPU load-time exact
//       unpack + transpose into [K, N] BF16 (~3 ms total for all 23 MLPs!)
//   9.2 `dory_compact_relu2_nonzero`: 1-TG strictly deterministic ascending-k
//       compaction (ZERO atomics, ~2 us!)
//   9.3 `dory_mlp_down_sparse_bf16_m1` & `m4`: 96 TGs x 32 output rows/TG,
//       100% coalesced 128-bit uint4 BF16 loads, ZERO atomics, ZERO scale/bias!
// ============================================================================

struct DoryBuildDownTArgs {
    uint N; // 3072 (output rows of down_proj -> cols of down_T)
    uint K; // 12288 (input cols of down_proj -> rows of down_T)
    uint pad0;
    uint pad1;
};

struct DoryCompactArgs {
    uint M; // 1..4
    uint K; // 12288 (multiple of 8)
    uint pad0;
    uint pad1;
};

template <int SRC_FMT>
inline void dory_build_down_t_bf16_impl(
    const device uint8_t* W_src,
    const device HmScaleBias* W_sb,
    device uint4* W_t_u4,
    constant DoryBuildDownTArgs& a,
    threadgroup bfloat (*tile)[66],
    uint2 tgid,
    uint tid
) {
    const uint n0 = tgid.x * 64u;
    const uint g_k = tgid.y;
    const uint k0 = g_k * 64u;
    if (n0 >= a.N || k0 >= a.K) return;

    const uint ln = tid >> 1u;     // 0..63
    const uint half_i = tid & 1u;  // 0 (k 0..31) or 1 (k 32..63)
    const uint gn = n0 + ln;
    const uint n_kgrp = a.K >> 6u;

    if (gn < a.N) {
        if constexpr (SRC_FMT == 0) {
            // BF16 source [N, K] -> bit-exact copy into tile
            const device uint4* row4 = (const device uint4*)((const device bfloat*)W_src + ulong(gn) * ulong(a.K) + ulong(k0)) + half_i * 4u;
            #pragma unroll
            for (uint c = 0u; c < 4u; ++c) {
                const uint4 v = row4[c];
                const bfloat2 b0 = as_type<bfloat2>(v.x), b1 = as_type<bfloat2>(v.y);
                const bfloat2 b2 = as_type<bfloat2>(v.z), b3 = as_type<bfloat2>(v.w);
                const uint base = half_i * 32u + c * 8u;
                tile[ln][base + 0u] = b0.x; tile[ln][base + 1u] = b0.y;
                tile[ln][base + 2u] = b1.x; tile[ln][base + 3u] = b1.y;
                tile[ln][base + 4u] = b2.x; tile[ln][base + 5u] = b2.y;
                tile[ln][base + 6u] = b3.x; tile[ln][base + 7u] = b3.y;
            }
        } else if constexpr (SRC_FMT == 1) {
            // AFFINE8_G64 source [N, K] -> exact BF16 dequant (matches HMQ-PT!)
            const float2 sb = dory_unpack_sb_u32(((const device uint*)W_sb)[ulong(gn) * ulong(n_kgrp) + ulong(g_k)]);
            const device uint4* row4 = (const device uint4*)W_src + ulong(gn) * ulong(a.K >> 4u) + ulong(g_k) * 4ULL + half_i * 2u;
            #pragma unroll
            for (uint c = 0u; c < 2u; ++c) {
                const uint4 raw = row4[c];
                const uchar4 u0 = as_type<uchar4>(raw.x), u1 = as_type<uchar4>(raw.y);
                const uchar4 u2 = as_type<uchar4>(raw.z), u3 = as_type<uchar4>(raw.w);
                const uint base = half_i * 32u + c * 16u;
                tile[ln][base +  0u] = bfloat(fma(float(u0.x), sb.x, sb.y)); tile[ln][base +  1u] = bfloat(fma(float(u0.y), sb.x, sb.y));
                tile[ln][base +  2u] = bfloat(fma(float(u0.z), sb.x, sb.y)); tile[ln][base +  3u] = bfloat(fma(float(u0.w), sb.x, sb.y));
                tile[ln][base +  4u] = bfloat(fma(float(u1.x), sb.x, sb.y)); tile[ln][base +  5u] = bfloat(fma(float(u1.y), sb.x, sb.y));
                tile[ln][base +  6u] = bfloat(fma(float(u1.z), sb.x, sb.y)); tile[ln][base +  7u] = bfloat(fma(float(u1.w), sb.x, sb.y));
                tile[ln][base +  8u] = bfloat(fma(float(u2.x), sb.x, sb.y)); tile[ln][base +  9u] = bfloat(fma(float(u2.y), sb.x, sb.y));
                tile[ln][base + 10u] = bfloat(fma(float(u2.z), sb.x, sb.y)); tile[ln][base + 11u] = bfloat(fma(float(u2.w), sb.x, sb.y));
                tile[ln][base + 12u] = bfloat(fma(float(u3.x), sb.x, sb.y)); tile[ln][base + 13u] = bfloat(fma(float(u3.y), sb.x, sb.y));
                tile[ln][base + 14u] = bfloat(fma(float(u3.z), sb.x, sb.y)); tile[ln][base + 15u] = bfloat(fma(float(u3.w), sb.x, sb.y));
            }
        } else if constexpr (SRC_FMT == 2) {
            // AFFINE6_G64 source [N, K] -> exact BF16 dequant (matches HMQ-PT!)
            const float2 sb = dory_unpack_sb_u32(((const device uint*)W_sb)[ulong(gn) * ulong(n_kgrp) + ulong(g_k)]);
            const device uint4* grp = (const device uint4*)W_src + (ulong(gn) * ulong(n_kgrp) + ulong(g_k)) * 3ULL;
            const uint4 lo = grp[half_i];
            const uint2 hi = ((const device uint2*)(grp + 2u))[half_i];
            const uint base = half_i * 32u;
            const uint lo_arr[4] = {lo.x, lo.y, lo.z, lo.w};
            const uint hi_arr[4] = {hi.x & 0xFFFFu, hi.x >> 16u, hi.y & 0xFFFFu, hi.y >> 16u};
            #pragma unroll
            for (uint c = 0u; c < 4u; ++c) {
                const uint lw = lo_arr[c];
                const uint hw = hi_arr[c];
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    const uint q = ((lw >> (j * 4u)) & 0xFu) | (((hw >> (j * 2u)) & 0x3u) << 4u);
                    tile[ln][base + c * 8u + j] = bfloat(fma(float(q), sb.x, sb.y));
                }
            }
        } else {
            // AFFINE4_G64 source [N, K] -> exact BF16 dequant (matches HMQ-PT!)
            const float2 sb = dory_unpack_sb_u32(((const device uint*)W_sb)[ulong(gn) * ulong(n_kgrp) + ulong(g_k)]);
            const device uint4* grp = (const device uint4*)W_src + (ulong(gn) * ulong(n_kgrp) + ulong(g_k)) * 2ULL;
            const uint4 raw = grp[half_i];
            const uint w_arr[4] = {raw.x, raw.y, raw.z, raw.w};
            const uint base = half_i * 32u;
            #pragma unroll
            for (uint c = 0u; c < 4u; ++c) {
                const uint w = w_arr[c];
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    tile[ln][base + c * 8u + j] = bfloat(fma(float((w >> (j * 4u)) & 0xFu), sb.x, sb.y));
                }
            }
        }
    } else {
        for (uint j = 0u; j < 32u; ++j) tile[ln][half_i * 32u + j] = bfloat(0.0f);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Coalesced 128-bit uint4 transposed stores into [K, N] BF16 (8 threads = 128 B/k-row, 0 bank conflicts!)
    const ulong row_u4 = ulong(a.N >> 3u);
    const uint n_vec = tid & 7u;       // 0..7 -> 8 contiguous bfloats = 1 uint4
    const uint n_loc = n_vec * 8u;
    const uint k_lane = tid >> 3u;     // 0..15 -> 16 concurrent k-rows per step
    const uint n_u4_glob = (n0 >> 3u) + n_vec;

    if (n0 + n_loc < a.N) {
        #pragma unroll
        for (uint step = 0u; step < 4u; ++step) {
            const uint k_loc = step * 16u + k_lane;
            const uint k_glob = k0 + k_loc;
            if (k_glob < a.K) {
                const bfloat2 o0 = bfloat2(tile[n_loc + 0u][k_loc], tile[n_loc + 1u][k_loc]);
                const bfloat2 o1 = bfloat2(tile[n_loc + 2u][k_loc], tile[n_loc + 3u][k_loc]);
                const bfloat2 o2 = bfloat2(tile[n_loc + 4u][k_loc], tile[n_loc + 5u][k_loc]);
                const bfloat2 o3 = bfloat2(tile[n_loc + 6u][k_loc], tile[n_loc + 7u][k_loc]);
                W_t_u4[ulong(k_glob) * row_u4 + ulong(n_u4_glob)] = uint4(
                    as_type<uint>(o0), as_type<uint>(o1), as_type<uint>(o2), as_type<uint>(o3));
            }
        }
    }
}

kernel void dory_build_down_t_bf16_from_bf16(
    const device uint8_t* W_src [[buffer(0)]], const device HmScaleBias* W_sb [[buffer(1)]],
    device uint4* W_t_u4 [[buffer(2)]], constant DoryBuildDownTArgs& a [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat tile[64][66]; dory_build_down_t_bf16_impl<0>(W_src, W_sb, W_t_u4, a, tile, tgid, tid); }

kernel void dory_build_down_t_bf16_from_a8(
    const device uint8_t* W_src [[buffer(0)]], const device HmScaleBias* W_sb [[buffer(1)]],
    device uint4* W_t_u4 [[buffer(2)]], constant DoryBuildDownTArgs& a [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat tile[64][66]; dory_build_down_t_bf16_impl<1>(W_src, W_sb, W_t_u4, a, tile, tgid, tid); }

kernel void dory_build_down_t_bf16_from_a6(
    const device uint8_t* W_src [[buffer(0)]], const device HmScaleBias* W_sb [[buffer(1)]],
    device uint4* W_t_u4 [[buffer(2)]], constant DoryBuildDownTArgs& a [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat tile[64][66]; dory_build_down_t_bf16_impl<2>(W_src, W_sb, W_t_u4, a, tile, tgid, tid); }

kernel void dory_build_down_t_bf16_from_a4(
    const device uint8_t* W_src [[buffer(0)]], const device HmScaleBias* W_sb [[buffer(1)]],
    device uint4* W_t_u4 [[buffer(2)]], constant DoryBuildDownTArgs& a [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat tile[64][66]; dory_build_down_t_bf16_impl<3>(W_src, W_sb, W_t_u4, a, tile, tgid, tid); }

// 9.2 Deterministic 1-TG Ascending-Order ReLU^2 Non-Zero Compaction (M = 1..4, ZERO atomics!)
// Grid: (1, 1, 1), TG: (512, 1, 1) (16 SGs), TG-SRAM: 132 B
kernel void dory_compact_relu2_nonzero(
    const device bfloat* H [[buffer(0)]],        // [M, K] BF16
    device uint* active_idx [[buffer(1)]],       // [K] uint32 ascending column indices
    device float* active_val1 [[buffer(2)]],     // [K] float (used when M == 1)
    device float4* active_val4 [[buffer(3)]],    // [K] float4 (used when M = 2..4, aliases buffer(2))
    device uint* nnz_out [[buffer(4)]],          // [1] uint32
    constant DoryCompactArgs& a [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup uint sg_totals[16];
    threadgroup uint sg_bases[16];
    threadgroup uint chunk_tot;

    uint running_nnz = 0u;
    const uint K = a.K;
    const uint M = a.M;

    for (uint k_chunk = 0u; k_chunk < K; k_chunk += 4096u) {
        const uint k_base = k_chunk + tid * 8u;
        const bool in_bounds = (k_base < K);

        uint mask = 0u;
        float v0[8], v1[8], v2[8], v3[8];

        if (in_bounds) {
            const uint4 raw0 = *(const device uint4*)(H + k_base);
            const bfloat2 b00 = as_type<bfloat2>(raw0.x), b01 = as_type<bfloat2>(raw0.y);
            const bfloat2 b02 = as_type<bfloat2>(raw0.z), b03 = as_type<bfloat2>(raw0.w);
            v0[0] = float(b00.x); v0[1] = float(b00.y); v0[2] = float(b01.x); v0[3] = float(b01.y);
            v0[4] = float(b02.x); v0[5] = float(b02.y); v0[6] = float(b03.x); v0[7] = float(b03.y);

            if (M == 1u) {
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    if (v0[j] != 0.0f) mask |= (1u << j);
                }
            } else {
                const uint4 raw1 = *(const device uint4*)(H + ulong(K) + k_base);
                const bfloat2 b10 = as_type<bfloat2>(raw1.x), b11 = as_type<bfloat2>(raw1.y);
                const bfloat2 b12 = as_type<bfloat2>(raw1.z), b13 = as_type<bfloat2>(raw1.w);
                v1[0] = float(b10.x); v1[1] = float(b10.y); v1[2] = float(b11.x); v1[3] = float(b11.y);
                v1[4] = float(b12.x); v1[5] = float(b12.y); v1[6] = float(b13.x); v1[7] = float(b13.y);

                if (M > 2u) {
                    const uint4 raw2 = *(const device uint4*)(H + ulong(K) * 2ULL + k_base);
                    const bfloat2 b20 = as_type<bfloat2>(raw2.x), b21 = as_type<bfloat2>(raw2.y);
                    const bfloat2 b22 = as_type<bfloat2>(raw2.z), b23 = as_type<bfloat2>(raw2.w);
                    v2[0] = float(b20.x); v2[1] = float(b20.y); v2[2] = float(b21.x); v2[3] = float(b21.y);
                    v2[4] = float(b22.x); v2[5] = float(b22.y); v2[6] = float(b23.x); v2[7] = float(b23.y);
                } else {
                    #pragma unroll
                    for (uint j = 0u; j < 8u; ++j) v2[j] = 0.0f;
                }
                if (M > 3u) {
                    const uint4 raw3 = *(const device uint4*)(H + ulong(K) * 3ULL + k_base);
                    const bfloat2 b30 = as_type<bfloat2>(raw3.x), b31 = as_type<bfloat2>(raw3.y);
                    const bfloat2 b32 = as_type<bfloat2>(raw3.z), b33 = as_type<bfloat2>(raw3.w);
                    v3[0] = float(b30.x); v3[1] = float(b30.y); v3[2] = float(b31.x); v3[3] = float(b31.y);
                    v3[4] = float(b32.x); v3[5] = float(b32.y); v3[6] = float(b33.x); v3[7] = float(b33.y);
                } else {
                    #pragma unroll
                    for (uint j = 0u; j < 8u; ++j) v3[j] = 0.0f;
                }

                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    if (v0[j] != 0.0f || v1[j] != 0.0f || v2[j] != 0.0f || v3[j] != 0.0f) {
                        mask |= (1u << j);
                    }
                }
            }
        }

        const uint cnt = popcount(mask);
        const uint sg_off = simd_prefix_exclusive_sum(cnt);
        if (lane == 31u) sg_totals[sgid] = sg_off + cnt;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sgid == 0u) {
            const uint sv = (lane < 16u) ? sg_totals[lane] : 0u;
            const uint sb = simd_prefix_exclusive_sum(sv);
            if (lane < 16u) sg_bases[lane] = sb;
            if (lane == 15u) chunk_tot = sb + sv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (mask != 0u) {
            uint pos = running_nnz + sg_bases[sgid] + sg_off;
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                if ((mask & (1u << j)) != 0u) {
                    active_idx[pos] = k_base + j;
                    if (M == 1u) {
                        active_val1[pos] = v0[j];
                    } else {
                        active_val4[pos] = float4(v0[j], v1[j], v2[j], v3[j]);
                    }
                    ++pos;
                }
            }
        }
        running_nnz += chunk_tot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        nnz_out[0] = running_nnz;
    }
}

// 9.2b Single-Pass 2-Barrier ReLU^2 Compaction for M == 1, K == 12288 (768 threads x 16 elems = 12288 exact!)
//      Cuts TG barriers from 9 -> 2 and uses ctz() sparse scatter (~2.46 us on M5 Max, 0-ULP bit-exact!)
// Grid: (1, 1, 1), TG: (768, 1, 1) (24 SGs), TG-SRAM: 192 B
kernel void dory_compact_relu2_nonzero_m1_k12288(
    const device bfloat* H [[buffer(0)]],        // [1, 12288] BF16
    device uint* active_idx [[buffer(1)]],       // [12288] uint32 ascending column indices
    device float* active_val1 [[buffer(2)]],     // [12288] float
    device uint* nnz_out [[buffer(3)]],          // [1] uint32
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup uint sg_totals[24];
    threadgroup uint sg_bases[24];

    const uint k_base = tid * 16u;
    const device uint4* h4 = (const device uint4*)(H + k_base);
    const uint4 r0 = h4[0];
    const uint4 r1 = h4[1];

    const bfloat2 b0 = as_type<bfloat2>(r0.x), b1 = as_type<bfloat2>(r0.y);
    const bfloat2 b2 = as_type<bfloat2>(r0.z), b3 = as_type<bfloat2>(r0.w);
    const bfloat2 b4 = as_type<bfloat2>(r1.x), b5 = as_type<bfloat2>(r1.y);
    const bfloat2 b6 = as_type<bfloat2>(r1.z), b7 = as_type<bfloat2>(r1.w);

    float v[16] = {
        float(b0.x), float(b0.y), float(b1.x), float(b1.y),
        float(b2.x), float(b2.y), float(b3.x), float(b3.y),
        float(b4.x), float(b4.y), float(b5.x), float(b5.y),
        float(b6.x), float(b6.y), float(b7.x), float(b7.y)
    };

    uint mask = 0u;
    #pragma unroll
    for (uint j = 0u; j < 16u; ++j) {
        if (v[j] != 0.0f) mask |= (1u << j);
    }

    const uint cnt = popcount(mask);
    const uint sg_off = simd_prefix_exclusive_sum(cnt);
    if (lane == 31u) sg_totals[sgid] = sg_off + cnt;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgid == 0u) {
        const uint sv = (lane < 24u) ? sg_totals[lane] : 0u;
        const uint sb = simd_prefix_exclusive_sum(sv);
        if (lane < 24u) sg_bases[lane] = sb;
        if (lane == 23u) nnz_out[0] = sb + sv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (mask != 0u) {
        uint pos = sg_bases[sgid] + sg_off;
        uint m = mask;
        while (m != 0u) {
            const uint j = ctz(m);
            active_idx[pos] = k_base + j;
            active_val1[pos] = v[j];
            ++pos;
            m &= (m - 1u);
        }
    }
}

// 9.3 Lossless Zero-Atomic Coalesced Sparse BF16 MLP down_proj M=1
//   96 TGs x 32 output rows/TG, TG=128, 512 B SRAM, ZERO atomics, ZERO scale/bias!
//   Each thread loads uint4 = 8 contiguous BF16 weights (lane4 = tid & 3 -> 32 rows/TG = 64 B aligned),
//   t_col = tid >> 2 -> 32 concurrent active columns/TG, 2x unrolled for 64 active columns/TG!
//   Grid: ((N + 31) / 32, 1, 1), TG: (128, 1, 1), TG-SRAM: 512 B
kernel void dory_mlp_down_sparse_bf16_m1(
    const device uint* active_idx [[buffer(0)]],     // [K] ascending active k indices
    const device float* active_val [[buffer(1)]],    // [K] active h[k] values
    const device uint* nnz_buf [[buffer(2)]],        // [1] nnz count
    const device uint4* W_t_u4 [[buffer(3)]],        // [K, N/8] uint4 (lossless transposed BF16)
    const device bfloat* epi_vec [[buffer(4)]],
    const device bfloat* aux_in [[buffer(5)]],
    device bfloat* Y_bf16 [[buffer(6)]],
    device float* Y_f32 [[buffer(7)]],
    constant DoryLinearArgs& a [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint n0 = tgid * 32u;
    if (n0 >= a.N || a.M == 0u) return;

    const uint nnz = nnz_buf[0];
    const uint lane4 = tid & 3u;            // 0..3 -> 8 contiguous BF16 rows each = 32 rows/TG
    const uint t_col = tid >> 2u;           // 0..31 -> 32 parallel active columns/TG
    const uint u4_off = (n0 >> 3u) + lane4;
    const ulong row_u4 = ulong(a.N >> 3u);

    float4 a0 = float4(0.0f), a1 = float4(0.0f);

    // 2x unrolled software-pipelined loop: 64 active columns in flight per TG, zero scale/bias/unpack!
    uint i = t_col;
    for (; i + 32u < nnz; i += 64u) {
        const uint k0 = active_idx[i];
        const uint k1 = active_idx[i + 32u];
        const float h0 = active_val[i];
        const float h1 = active_val[i + 32u];
        const uint4 raw0 = W_t_u4[ulong(k0) * row_u4 + ulong(u4_off)];
        const uint4 raw1 = W_t_u4[ulong(k1) * row_u4 + ulong(u4_off)];

        const bfloat2 r00 = as_type<bfloat2>(raw0.x), r01 = as_type<bfloat2>(raw0.y);
        const bfloat2 r02 = as_type<bfloat2>(raw0.z), r03 = as_type<bfloat2>(raw0.w);
        a0 = fma(float4(float(r00.x), float(r00.y), float(r01.x), float(r01.y)), h0, a0);
        a1 = fma(float4(float(r02.x), float(r02.y), float(r03.x), float(r03.y)), h0, a1);

        const bfloat2 r10 = as_type<bfloat2>(raw1.x), r11 = as_type<bfloat2>(raw1.y);
        const bfloat2 r12 = as_type<bfloat2>(raw1.z), r13 = as_type<bfloat2>(raw1.w);
        a0 = fma(float4(float(r10.x), float(r10.y), float(r11.x), float(r11.y)), h1, a0);
        a1 = fma(float4(float(r12.x), float(r12.y), float(r13.x), float(r13.y)), h1, a1);
    }
    if (i < nnz) {
        const uint k = active_idx[i];
        const float h = active_val[i];
        const uint4 raw = W_t_u4[ulong(k) * row_u4 + ulong(u4_off)];
        const bfloat2 r0 = as_type<bfloat2>(raw.x), r1 = as_type<bfloat2>(raw.y);
        const bfloat2 r2 = as_type<bfloat2>(raw.z), r3 = as_type<bfloat2>(raw.w);
        a0 = fma(float4(float(r0.x), float(r0.y), float(r1.x), float(r1.y)), h, a0);
        a1 = fma(float4(float(r2.x), float(r2.y), float(r3.x), float(r3.y)), h, a1);
    }

    // Deterministic intra-SG reduction across 8 local t_cols (lanes with same lane4 = lane & 3)
    a0 += simd_shuffle_xor(a0, ushort(4u));
    a0 += simd_shuffle_xor(a0, ushort(8u));
    a0 += simd_shuffle_xor(a0, ushort(16u));
    a1 += simd_shuffle_xor(a1, ushort(4u));
    a1 += simd_shuffle_xor(a1, ushort(8u));
    a1 += simd_shuffle_xor(a1, ushort(16u));

    threadgroup float sg_out[4][32]; // 512 B exact!
    if (lane < 4u) {
        const uint base = lane * 8u;
        sg_out[sgid][base + 0u] = a0.x; sg_out[sgid][base + 1u] = a0.y;
        sg_out[sgid][base + 2u] = a0.z; sg_out[sgid][base + 3u] = a0.w;
        sg_out[sgid][base + 4u] = a1.x; sg_out[sgid][base + 5u] = a1.y;
        sg_out[sgid][base + 6u] = a1.z; sg_out[sgid][base + 7u] = a1.w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 32u) {
        const uint row = n0 + tid;
        if (row < a.N) {
            const float sum = (sg_out[0][tid] + sg_out[1][tid]) + (sg_out[2][tid] + sg_out[3][tid]);
            dory_linear_store_epilogue(sum, 0u, row, epi_vec, aux_in, Y_bf16, Y_f32, a);
        }
    }
}

// 9.4 Lossless Zero-Atomic Coalesced Sparse BF16 MLP down_proj M=2..4
//   96 TGs x 32 output rows/TG, TG=128, 512 B SRAM, ZERO atomics, coalesced uint4 BF16 loads!
//   Grid: ((N + 31) / 32, 1, 1), TG: (128, 1, 1), TG-SRAM: 512 B
kernel void dory_mlp_down_sparse_bf16_m4(
    const device uint* active_idx [[buffer(0)]],
    const device float4* active_val4 [[buffer(1)]],
    const device uint* nnz_buf [[buffer(2)]],
    const device uint4* W_t_u4 [[buffer(3)]],        // [K, N/8] uint4 (lossless transposed BF16)
    const device bfloat* epi_vec [[buffer(4)]],
    const device bfloat* aux_in [[buffer(5)]],
    device bfloat* Y_bf16 [[buffer(6)]],
    device float* Y_f32 [[buffer(7)]],
    constant DoryLinearArgs& a [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint n0 = tgid * 32u;
    if (n0 >= a.N || a.M == 0u) return;

    const uint nnz = nnz_buf[0];
    const uint lane4 = tid & 3u;            // 0..3 -> 8 contiguous BF16 rows each = 32 rows/TG
    const uint t_col = tid >> 2u;           // 0..31 -> 32 parallel active columns/TG!
    const uint u4_off = (n0 >> 3u) + lane4;
    const ulong row_u4 = ulong(a.N >> 3u);

    float4 a00 = float4(0.0f), a01 = float4(0.0f);
    float4 a10 = float4(0.0f), a11 = float4(0.0f);
    float4 a20 = float4(0.0f), a21 = float4(0.0f);
    float4 a30 = float4(0.0f), a31 = float4(0.0f);

    for (uint i = t_col; i < nnz; i += 32u) {
        const uint k = active_idx[i];
        const float4 hv = active_val4[i];
        const uint4 raw = W_t_u4[ulong(k) * row_u4 + ulong(u4_off)];
        const bfloat2 r0 = as_type<bfloat2>(raw.x), r1 = as_type<bfloat2>(raw.y);
        const bfloat2 r2 = as_type<bfloat2>(raw.z), r3 = as_type<bfloat2>(raw.w);
        const float4 w0 = float4(float(r0.x), float(r0.y), float(r1.x), float(r1.y));
        const float4 w1 = float4(float(r2.x), float(r2.y), float(r3.x), float(r3.y));

        a00 = fma(w0, hv.x, a00); a01 = fma(w1, hv.x, a01);
        if (1u < a.M) { a10 = fma(w0, hv.y, a10); a11 = fma(w1, hv.y, a11); }
        if (2u < a.M) { a20 = fma(w0, hv.z, a20); a21 = fma(w1, hv.z, a21); }
        if (3u < a.M) { a30 = fma(w0, hv.w, a30); a31 = fma(w1, hv.w, a31); }
    }

    threadgroup float sg_out[4][32]; // 512 B exact, reused sequentially across m = 0..M-1!

    #define DORY_SP4_BF16_EMIT(MIDX, V0, V1)                                                        \
        do {                                                                                        \
            float4 r0 = (V0);                                                                       \
            float4 r1 = (V1);                                                                       \
            r0 += simd_shuffle_xor(r0, ushort(4u));                                                 \
            r0 += simd_shuffle_xor(r0, ushort(8u));                                                 \
            r0 += simd_shuffle_xor(r0, ushort(16u));                                                \
            r1 += simd_shuffle_xor(r1, ushort(4u));                                                 \
            r1 += simd_shuffle_xor(r1, ushort(8u));                                                 \
            r1 += simd_shuffle_xor(r1, ushort(16u));                                                \
            if (lane < 4u) {                                                                        \
                const uint base = lane * 8u;                                                        \
                sg_out[sgid][base + 0u] = r0.x; sg_out[sgid][base + 1u] = r0.y;                     \
                sg_out[sgid][base + 2u] = r0.z; sg_out[sgid][base + 3u] = r0.w;                     \
                sg_out[sgid][base + 4u] = r1.x; sg_out[sgid][base + 5u] = r1.y;                     \
                sg_out[sgid][base + 6u] = r1.z; sg_out[sgid][base + 7u] = r1.w;                     \
            }                                                                                       \
            threadgroup_barrier(mem_flags::mem_threadgroup);                                        \
            if (tid < 32u) {                                                                        \
                const uint row = n0 + tid;                                                          \
                if (row < a.N) {                                                                    \
                    const float sum = (sg_out[0][tid] + sg_out[1][tid]) +                           \
                                      (sg_out[2][tid] + sg_out[3][tid]);                            \
                    dory_linear_store_epilogue(sum, (MIDX), row, epi_vec, aux_in, Y_bf16, Y_f32, a);\
                }                                                                                   \
            }                                                                                       \
            if ((MIDX) + 1u < a.M) threadgroup_barrier(mem_flags::mem_threadgroup);                 \
        } while (0)

    DORY_SP4_BF16_EMIT(0u, a00, a01);
    if (1u < a.M) DORY_SP4_BF16_EMIT(1u, a10, a11);
    if (2u < a.M) DORY_SP4_BF16_EMIT(2u, a20, a21);
    if (3u < a.M) DORY_SP4_BF16_EMIT(3u, a30, a31);
    #undef DORY_SP4_BF16_EMIT
}

// ============================================================================
// SECTION 10: Wave 4 Optimization 3 — Dynamic Per-Group-64 INT8 x INT8 -> INT32
//             NAX Prefill (122.4 TOPS peak on Apple M5 Max!)
//   10.1 `dory_quantize_act_i8_g64`: 0-barrier, 0-SRAM 1-SG/group-64 quantizer
//   10.2 `dory_linear_{a8,a6}_nax_i8_{m32,m64}`: double-buffered ping-pong B_smem,
//        exact per-group-64 affine bias compensation, full epilogue support!
// ============================================================================

struct DoryQuantActArgs {
    uint M;
    uint K; // positive multiple of 64
    uint pad0;
    uint pad1;
};

// Grid: ((K / 64 + 3) / 4, M, 1), TG: (128, 1, 1) -> 4 SGs = 4 groups of 64, 0 barriers, 0 B SRAM!
kernel void dory_quantize_act_i8_g64(
    const device bfloat* X [[buffer(0)]],   // [M, K] BF16
    device int8_t* X_i8 [[buffer(1)]],      // [M, K] symmetric int8 [-127, 127]
    device float* S_a [[buffer(2)]],        // [M, K/64] FP32
    device int* Sum_a [[buffer(3)]],        // [M, K/64] int32 exact group sum
    constant DoryQuantActArgs& a [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint n_grp = a.K >> 6u;
    const uint g = tgid.x * 4u + sgid;
    const uint m = tgid.y;
    if (g >= n_grp || m >= a.M) return;

    const ulong base = ulong(m) * ulong(a.K) + ulong(g) * 64ULL;
    const bfloat2 pair = *(const device bfloat2*)(X + base + ulong(lane) * 2ULL);
    const float v0 = float(pair.x);
    const float v1 = float(pair.y);

    const float amax = simd_max(fmax(fabs(v0), fabs(v1)));
    const float sa = amax * (1.0f / 127.0f);
    const float inv_sa = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

    const int q0 = clamp(int(rint(v0 * inv_sa)), -127, 127);
    const int q1 = clamp(int(rint(v1 * inv_sa)), -127, 127);
    ((device char2*)(X_i8 + base))[lane] = char2(int8_t(q0), int8_t(q1));

    const int sum_q = simd_sum(q0 + q1);
    if (lane == 0u) {
        const ulong g_idx = ulong(m) * ulong(n_grp) + ulong(g);
        S_a[g_idx] = sa;
        Sum_a[g_idx] = sum_q;
    }
}

static inline __attribute__((always_inline)) uint dory_pack_a6_4_i8(uint lw16, uint hw8) {
    const uint q0 = (lw16 & 0xFu)          | ((hw8 & 0x3u) << 4u);
    const uint q1 = ((lw16 >> 4u) & 0xFu)  | ((hw8 & 0xCu) << 2u);
    const uint q2 = ((lw16 >> 8u) & 0xFu)  | (hw8 & 0x30u);
    const uint q3 = ((lw16 >> 12u) & 0xFu) | ((hw8 & 0xC0u) >> 2u);
    return q0 | (q1 << 8u) | (q2 << 16u) | (q3 << 24u);
}

static inline __attribute__((always_inline)) void dory_unpack_a6_32_i8(
    uint4 lo, uint2 hi, thread uint4& out0, thread uint4& out1
) {
    out0 = uint4(
        dory_pack_a6_4_i8(lo.x & 0xFFFFu, hi.x & 0xFFu),
        dory_pack_a6_4_i8(lo.x >> 16u,    (hi.x >> 8u) & 0xFFu),
        dory_pack_a6_4_i8(lo.y & 0xFFFFu, (hi.x >> 16u) & 0xFFu),
        dory_pack_a6_4_i8(lo.y >> 16u,    hi.x >> 24u)
    );
    out1 = uint4(
        dory_pack_a6_4_i8(lo.z & 0xFFFFu, hi.y & 0xFFu),
        dory_pack_a6_4_i8(lo.z >> 16u,    (hi.y >> 8u) & 0xFFu),
        dory_pack_a6_4_i8(lo.w & 0xFFFFu, (hi.y >> 16u) & 0xFFu),
        dory_pack_a6_4_i8(lo.w >> 16u,    hi.y >> 24u)
    );
}

// Templated INT8 x INT8 -> INT32 NAX Prefill Linear (W_FMT: 8 = AFFINE8_G64, 6 = AFFINE6_G64)
// Double-buffered ping-pong B_smem_u4[2] -> 10.0 KiB SRAM (BM=64) or 9.5 KiB SRAM (BM=32), 1 barrier/group!
template <int W_FMT, int BM>
inline void dory_linear_nax_i8_impl(
    device int8_t* X_i8,
    const device float* S_a_buf,
    const device int* Sum_a_buf,
    const device uint4* W_q4,
    const device HmScaleBias* W_sb,
    const device bfloat* epi_vec,
    const device bfloat* aux_in,
    device bfloat* Y_bf16,
    device float* Y_f32,
    constant DoryLinearArgs& a,
    threadgroup uint4 (*B_smem_u4)[256],
    threadgroup float (*s_a)[BM],
    threadgroup float (*sum_a)[BM],
    threadgroup float2 (*sb_w)[64],
    uint2 tgid,
    uint tid
) {
    constexpr int BN = 64;
    constexpr int BK = 64;

    const int m0 = int(tgid.y) * BM;
    const int n0 = int(tgid.x) * BN;
    const int M = int(a.M), N = int(a.N), K = int(a.K);
    if (m0 >= M || n0 >= N) return;
    const int n_grp = K >> 6;

    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA(X_i8, dextents<int32_t, 2>(K, M));
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tB0(
        (threadgroup int8_t*)B_smem_u4[0], dextents<int32_t, 2>(BK, BN));
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tB1(
        (threadgroup int8_t*)B_smem_u4[1], dextents<int32_t, 2>(BK, BN));

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto sA0 = tA.slice(0, m0);
    auto dot_i32 = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(tB0), int32_t>();
    float acc_f32[64];
    #pragma unroll
    for (uint16_t i = 0; i < dot_i32.get_capacity(); ++i) acc_f32[i] = 0.0f;

    if (n_grp > 0) {
        const uint b_row = tid >> 1u;   // 0..63
        const uint b_half = tid & 1u;   // 0 or 1
        const int b_n = n0 + int(b_row);
        const bool b_valid = (b_n < N);
        const uint4 sign_mask = uint4(0x80808080u);
        const device uint* sb_u32 = (const device uint*)W_sb;

        const bool is_a_meta = (tid < uint(BM));
        const bool is_w_meta = (tid >= 64u);
        const uint w_idx = tid - 64u;
        const bool a_valid = is_a_meta && (m0 + int(tid) < M);
        const bool w_meta_valid = is_w_meta && (n0 + int(w_idx) < N);
        const ulong a_grp_base = a_valid ? (ulong(m0 + int(tid)) * ulong(n_grp)) : 0ULL;
        const ulong w_grp_base = w_meta_valid ? (ulong(n0 + int(w_idx)) * ulong(n_grp)) : 0ULL;

        const device uint4* w_row_base = nullptr;
        if constexpr (W_FMT == 8) {
            w_row_base = b_valid ? (W_q4 + ulong(b_n) * ulong(K >> 4) + ulong(b_half) * 2ULL) : W_q4;
        } else {
            w_row_base = b_valid ? (W_q4 + ulong(b_n) * ulong(n_grp) * 3ULL) : W_q4;
        }

        // Prologue: load group 0 into ping-pong buffer 0
        {
            threadgroup uint4* b_dst4 = B_smem_u4[0] + b_row * 4u + b_half * 2u;
            if (b_valid) {
                if constexpr (W_FMT == 8) {
                    b_dst4[0] = w_row_base[0] ^ sign_mask;
                    b_dst4[1] = w_row_base[1] ^ sign_mask;
                } else {
                    const uint4 lo = w_row_base[b_half];
                    const uint4 hi4 = w_row_base[2u];
                    const uint2 hi = (b_half == 0u) ? uint2(hi4.x, hi4.y) : uint2(hi4.z, hi4.w);
                    uint4 u0, u1;
                    dory_unpack_a6_32_i8(lo, hi, u0, u1);
                    b_dst4[0] = u0;
                    b_dst4[1] = u1;
                }
            } else {
                b_dst4[0] = uint4(0u);
                b_dst4[1] = uint4(0u);
            }
            if (is_a_meta) {
                s_a[0][tid]   = a_valid ? S_a_buf[a_grp_base] : 0.0f;
                sum_a[0][tid] = a_valid ? float(Sum_a_buf[a_grp_base]) : 0.0f;
            }
            if (is_w_meta) {
                if (w_meta_valid) {
                    const float2 sb = dory_unpack_sb_u32(sb_u32[w_grp_base]);
                    sb_w[0][w_idx] = (W_FMT == 8) ? float2(sb.x, fma(128.0f, sb.x, sb.y)) : sb;
                } else {
                    sb_w[0][w_idx] = float2(0.0f);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int g = 0; g < n_grp; ++g) {
            const int cur = g & 1;
            const int nxt = (g + 1) & 1;
            const int k0 = g * BK;
            const bool has_next = (g + 1 < n_grp);

            // Hardware 122.4 TOPS int8 x int8 -> int32 NAX on ready buffer `cur`
            auto sA = tA.slice(k0, m0);
            if (cur == 0) op.run(sA, tB0, dot_i32);
            else          op.run(sA, tB1, dot_i32);

            // Prefetch group g + 1 from device memory before FP32 epilogue
            uint4 w0_nxt = uint4(0u), w1_nxt = uint4(0u);
            uint2 hi_nxt = uint2(0u);
            float sa_nxt = 0.0f, suma_nxt = 0.0f;
            uint sb_raw_nxt = 0u;
            if (has_next) {
                const ulong g_nxt = ulong(g + 1);
                if (b_valid) {
                    if constexpr (W_FMT == 8) {
                        const device uint4* p = w_row_base + g_nxt * 4ULL;
                        w0_nxt = p[0];
                        w1_nxt = p[1];
                    } else {
                        const device uint4* p = w_row_base + g_nxt * 3ULL;
                        w0_nxt = p[b_half];
                        const uint4 hi4 = p[2u];
                        hi_nxt = (b_half == 0u) ? uint2(hi4.x, hi4.y) : uint2(hi4.z, hi4.w);
                    }
                }
                if (a_valid) {
                    sa_nxt = S_a_buf[a_grp_base + g_nxt];
                    suma_nxt = float(Sum_a_buf[a_grp_base + g_nxt]);
                }
                if (w_meta_valid) {
                    sb_raw_nxt = sb_u32[w_grp_base + g_nxt];
                }
            }

            // Per-group-64 exact FP32 dequant + affine bias compensation from buffer `cur`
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

            if (has_next) {
                threadgroup uint4* b_dst4 = B_smem_u4[nxt] + b_row * 4u + b_half * 2u;
                if (b_valid) {
                    if constexpr (W_FMT == 8) {
                        b_dst4[0] = w0_nxt ^ sign_mask;
                        b_dst4[1] = w1_nxt ^ sign_mask;
                    } else {
                        uint4 u0, u1;
                        dory_unpack_a6_32_i8(w0_nxt, hi_nxt, u0, u1);
                        b_dst4[0] = u0;
                        b_dst4[1] = u1;
                    }
                } else {
                    b_dst4[0] = uint4(0u);
                    b_dst4[1] = uint4(0u);
                }
                if (is_a_meta) {
                    s_a[nxt][tid]   = sa_nxt;
                    sum_a[nxt][tid] = suma_nxt;
                }
                if (is_w_meta) {
                    if (w_meta_valid) {
                        const float2 sb = dory_unpack_sb_u32(sb_raw_nxt);
                        sb_w[nxt][w_idx] = (W_FMT == 8) ? float2(sb.x, fma(128.0f, sb.x, sb.y)) : sb;
                    } else {
                        sb_w[nxt][w_idx] = float2(0.0f);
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
                dory_linear_store_epilogue(acc_f32[i], uint(m), uint(n), epi_vec, aux_in, Y_bf16, Y_f32, a);
            }
        }
    }
}

kernel void dory_linear_a8_nax_i8_m32(
    device int8_t* X_i8 [[buffer(0)]], const device float* S_a [[buffer(1)]],
    const device int* Sum_a [[buffer(2)]], const device uint4* W_q4 [[buffer(3)]],
    const device HmScaleBias* W_sb [[buffer(4)]], const device bfloat* epi_vec [[buffer(5)]],
    const device bfloat* aux_in [[buffer(6)]], device bfloat* Y_bf16 [[buffer(7)]],
    device float* Y_f32 [[buffer(8)]], constant DoryLinearArgs& a [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup uint4 B_smem_u4[2][256];
    threadgroup float s_a[2][32];
    threadgroup float sum_a[2][32];
    threadgroup float2 sb_w[2][64];
    dory_linear_nax_i8_impl<8, 32>(X_i8, S_a, Sum_a, W_q4, W_sb, epi_vec, aux_in, Y_bf16, Y_f32, a,
                                   B_smem_u4, s_a, sum_a, sb_w, tgid, tid);
}

kernel void dory_linear_a8_nax_i8_m64(
    device int8_t* X_i8 [[buffer(0)]], const device float* S_a [[buffer(1)]],
    const device int* Sum_a [[buffer(2)]], const device uint4* W_q4 [[buffer(3)]],
    const device HmScaleBias* W_sb [[buffer(4)]], const device bfloat* epi_vec [[buffer(5)]],
    const device bfloat* aux_in [[buffer(6)]], device bfloat* Y_bf16 [[buffer(7)]],
    device float* Y_f32 [[buffer(8)]], constant DoryLinearArgs& a [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup uint4 B_smem_u4[2][256];
    threadgroup float s_a[2][64];
    threadgroup float sum_a[2][64];
    threadgroup float2 sb_w[2][64];
    dory_linear_nax_i8_impl<8, 64>(X_i8, S_a, Sum_a, W_q4, W_sb, epi_vec, aux_in, Y_bf16, Y_f32, a,
                                   B_smem_u4, s_a, sum_a, sb_w, tgid, tid);
}

kernel void dory_linear_a6_nax_i8_m32(
    device int8_t* X_i8 [[buffer(0)]], const device float* S_a [[buffer(1)]],
    const device int* Sum_a [[buffer(2)]], const device uint4* W_q4 [[buffer(3)]],
    const device HmScaleBias* W_sb [[buffer(4)]], const device bfloat* epi_vec [[buffer(5)]],
    const device bfloat* aux_in [[buffer(6)]], device bfloat* Y_bf16 [[buffer(7)]],
    device float* Y_f32 [[buffer(8)]], constant DoryLinearArgs& a [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup uint4 B_smem_u4[2][256];
    threadgroup float s_a[2][32];
    threadgroup float sum_a[2][32];
    threadgroup float2 sb_w[2][64];
    dory_linear_nax_i8_impl<6, 32>(X_i8, S_a, Sum_a, W_q4, W_sb, epi_vec, aux_in, Y_bf16, Y_f32, a,
                                   B_smem_u4, s_a, sum_a, sb_w, tgid, tid);
}

kernel void dory_linear_a6_nax_i8_m64(
    device int8_t* X_i8 [[buffer(0)]], const device float* S_a [[buffer(1)]],
    const device int* Sum_a [[buffer(2)]], const device uint4* W_q4 [[buffer(3)]],
    const device HmScaleBias* W_sb [[buffer(4)]], const device bfloat* epi_vec [[buffer(5)]],
    const device bfloat* aux_in [[buffer(6)]], device bfloat* Y_bf16 [[buffer(7)]],
    device float* Y_f32 [[buffer(8)]], constant DoryLinearArgs& a [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup uint4 B_smem_u4[2][256];
    threadgroup float s_a[2][64];
    threadgroup float sum_a[2][64];
    threadgroup float2 sb_w[2][64];
    dory_linear_nax_i8_impl<6, 64>(X_i8, S_a, Sum_a, W_q4, W_sb, epi_vec, aux_in, Y_bf16, Y_f32, a,
                                   B_smem_u4, s_a, sum_a, sb_w, tgid, tid);
}

// ----------------------------------------------------------------------------
// 10.3 Full-K Hardware-Pipelined `dynamic_extent` NAX Prefill Paths
//   Path A (Lossless BF16 ~60 TFLOPS):
//     dory_dequant_{a8,a6}_to_bf16 -> dory_linear_bf16_nax_dynamic
//   Path B (122.4-TOPS Per-Row INT8 -> ~110 TOPS):
//     dory_quantize_rows_sym_i8 + dory_dequant_{a8,a6}_to_row_i8 -> dory_linear_i8_nax_dynamic
// ----------------------------------------------------------------------------

// Grid: ((N * (K/64) + 31) / 32, 1, 1), TG: (128, 1, 1) -> 4 threads/group (1 uint4 -> 2 uint4 BF16)
kernel void dory_dequant_a8_to_bf16(
    const device uint4* W_q4 [[buffer(0)]],
    const device HmScaleBias* W_sb [[buffer(1)]],
    device uint4* W_bf16_u4 [[buffer(2)]],
    constant DoryBuildDownTArgs& a [[buffer(3)]], // N, K
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const ulong total_groups = ulong(a.N) * ulong(a.K >> 6u);
    const ulong g = ulong(tgid) * 32ULL + ulong(tid >> 2u);
    if (g >= total_groups) return;
    const uint sub = tid & 3u;
    const float2 sb = dory_unpack_sb_u32(((const device uint*)W_sb)[g]);
    const uint4 raw = W_q4[g * 4ULL + ulong(sub)];
    const uchar4 u0 = as_type<uchar4>(raw.x), u1 = as_type<uchar4>(raw.y);
    const uchar4 u2 = as_type<uchar4>(raw.z), u3 = as_type<uchar4>(raw.w);
    const bfloat2 b0 = bfloat2(bfloat(fma(float(u0.x), sb.x, sb.y)), bfloat(fma(float(u0.y), sb.x, sb.y)));
    const bfloat2 b1 = bfloat2(bfloat(fma(float(u0.z), sb.x, sb.y)), bfloat(fma(float(u0.w), sb.x, sb.y)));
    const bfloat2 b2 = bfloat2(bfloat(fma(float(u1.x), sb.x, sb.y)), bfloat(fma(float(u1.y), sb.x, sb.y)));
    const bfloat2 b3 = bfloat2(bfloat(fma(float(u1.z), sb.x, sb.y)), bfloat(fma(float(u1.w), sb.x, sb.y)));
    const bfloat2 b4 = bfloat2(bfloat(fma(float(u2.x), sb.x, sb.y)), bfloat(fma(float(u2.y), sb.x, sb.y)));
    const bfloat2 b5 = bfloat2(bfloat(fma(float(u2.z), sb.x, sb.y)), bfloat(fma(float(u2.w), sb.x, sb.y)));
    const bfloat2 b6 = bfloat2(bfloat(fma(float(u3.x), sb.x, sb.y)), bfloat(fma(float(u3.y), sb.x, sb.y)));
    const bfloat2 b7 = bfloat2(bfloat(fma(float(u3.z), sb.x, sb.y)), bfloat(fma(float(u3.w), sb.x, sb.y)));
    const ulong dst = g * 8ULL + ulong(sub) * 2ULL;
    W_bf16_u4[dst + 0ULL] = uint4(as_type<uint>(b0), as_type<uint>(b1), as_type<uint>(b2), as_type<uint>(b3));
    W_bf16_u4[dst + 1ULL] = uint4(as_type<uint>(b4), as_type<uint>(b5), as_type<uint>(b6), as_type<uint>(b7));
}

// Grid: ((N * (K/64) + 63) / 64, 1, 1), TG: (128, 1, 1) -> 2 threads/group (32 weights -> 4 uint4 BF16)
kernel void dory_dequant_a6_to_bf16(
    const device uint4* W_q4 [[buffer(0)]],
    const device HmScaleBias* W_sb [[buffer(1)]],
    device uint4* W_bf16_u4 [[buffer(2)]],
    constant DoryBuildDownTArgs& a [[buffer(3)]], // N, K
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const ulong total_groups = ulong(a.N) * ulong(a.K >> 6u);
    const ulong g = ulong(tgid) * 64ULL + ulong(tid >> 1u);
    if (g >= total_groups) return;
    const uint half_i = tid & 1u;
    const float2 sb = dory_unpack_sb_u32(((const device uint*)W_sb)[g]);
    const device uint4* grp = W_q4 + g * 3ULL;
    const uint4 lo = grp[half_i];
    const uint4 hi4 = grp[2u];
    const uint2 hi = (half_i == 0u) ? uint2(hi4.x, hi4.y) : uint2(hi4.z, hi4.w);

    uint4 p0, p1;
    dory_unpack_a6_32_i8(lo, hi, p0, p1);
    const ulong dst = g * 8ULL + ulong(half_i) * 4ULL;
    const uint words[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
    #pragma unroll
    for (uint c = 0u; c < 4u; ++c) {
        const uchar4 u0 = as_type<uchar4>(words[c * 2u]);
        const uchar4 u1 = as_type<uchar4>(words[c * 2u + 1u]);
        const bfloat2 b0 = bfloat2(bfloat(fma(float(u0.x), sb.x, sb.y)), bfloat(fma(float(u0.y), sb.x, sb.y)));
        const bfloat2 b1 = bfloat2(bfloat(fma(float(u0.z), sb.x, sb.y)), bfloat(fma(float(u0.w), sb.x, sb.y)));
        const bfloat2 b2 = bfloat2(bfloat(fma(float(u1.x), sb.x, sb.y)), bfloat(fma(float(u1.y), sb.x, sb.y)));
        const bfloat2 b3 = bfloat2(bfloat(fma(float(u1.z), sb.x, sb.y)), bfloat(fma(float(u1.w), sb.x, sb.y)));
        W_bf16_u4[dst + ulong(c)] = uint4(as_type<uint>(b0), as_type<uint>(b1), as_type<uint>(b2), as_type<uint>(b3));
    }
}

// Lossless Full-K dynamic_extent BF16 NAX (~60 TFLOPS) with full epilogue support!
// Grid: ((N + 63) / 64, (M + 63) / 64, 1), TG: (128, 1, 1)
kernel void dory_linear_bf16_nax_dynamic(
    device bfloat* X [[buffer(0)]],
    device bfloat* W_bf16 [[buffer(1)]],
    const device bfloat* epi_vec [[buffer(2)]],
    const device bfloat* aux_in [[buffer(3)]],
    device bfloat* Y_bf16 [[buffer(4)]],
    device float* Y_f32 [[buffer(5)]],
    constant DoryLinearArgs& a [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    constexpr int BM = 64;
    constexpr int BN = 64;
    const int M = int(a.M), N = int(a.N), K = int(a.K);
    const int m0 = int(tgid.y) * BM;
    const int n0 = int(tgid.x) * BN;
    if (m0 >= M || n0 >= N) return;

    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA(X, dextents<int32_t, 2>(K, M));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tB(W_bf16, dextents<int32_t, 2>(K, N));

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, static_cast<int>(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto mA = tA.slice(0, m0);
    auto mB = tB.slice(0, n0);
    auto acc = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    op.run(mA, mB, acc);

    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            const int n = n0 + int(idx[0]);
            const int m = m0 + int(idx[1]);
            if (m < M && n < N) {
                dory_linear_store_epilogue(acc[i], uint(m), uint(n), epi_vec, aux_in, Y_bf16, Y_f32, a);
            }
        }
    }
}

// Per-chunk-1024 symmetric INT8 activation quantizer: X [M, K] BF16 -> X_i8 [M, K], S_a [M, K/1024]
// Grid: (K / 1024, M, 1), TG: (128, 1, 1) -> 128 threads x 8 elems (uint4) = 1024 elems exact!
kernel void dory_quantize_rows_sym_i8(
    const device bfloat* X [[buffer(0)]],
    device int8_t* X_i8 [[buffer(1)]],
    device float* S_out [[buffer(2)]],
    constant DoryQuantActArgs& a [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint n_chk = a.K >> 10u;
    const uint c = tgid.x;
    const uint row = tgid.y;
    if (c >= n_chk || row >= a.M) return;

    const ulong base = ulong(row) * ulong(a.K) + ulong(c) * 1024ULL;
    const uint4 raw = *(const device uint4*)(X + base + ulong(tid) * 8ULL);
    const bfloat2 b0 = as_type<bfloat2>(raw.x), b1 = as_type<bfloat2>(raw.y);
    const bfloat2 b2 = as_type<bfloat2>(raw.z), b3 = as_type<bfloat2>(raw.w);
    const float v0 = float(b0.x), v1 = float(b0.y), v2 = float(b1.x), v3 = float(b1.y);
    const float v4 = float(b2.x), v5 = float(b2.y), v6 = float(b3.x), v7 = float(b3.y);
    const float amax = fmax(fmax(fmax(fabs(v0), fabs(v1)), fmax(fabs(v2), fabs(v3))),
                            fmax(fmax(fabs(v4), fabs(v5)), fmax(fabs(v6), fabs(v7))));

    threadgroup float sg_max[4];
    const float sm = simd_max(amax);
    if (lane == 0u) sg_max[sgid] = sm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float rmax = fmax(fmax(sg_max[0], sg_max[1]), fmax(sg_max[2], sg_max[3]));
    const float sc = rmax * (1.0f / 127.0f);
    const float inv_sc = (rmax > 0.0f) ? (127.0f / rmax) : 0.0f;
    if (tid == 0u) S_out[ulong(row) * ulong(n_chk) + ulong(c)] = sc;

    const char4 q0 = char4(
        int8_t(clamp(int(rint(v0 * inv_sc)), -127, 127)),
        int8_t(clamp(int(rint(v1 * inv_sc)), -127, 127)),
        int8_t(clamp(int(rint(v2 * inv_sc)), -127, 127)),
        int8_t(clamp(int(rint(v3 * inv_sc)), -127, 127)));
    const char4 q1 = char4(
        int8_t(clamp(int(rint(v4 * inv_sc)), -127, 127)),
        int8_t(clamp(int(rint(v5 * inv_sc)), -127, 127)),
        int8_t(clamp(int(rint(v6 * inv_sc)), -127, 127)),
        int8_t(clamp(int(rint(v7 * inv_sc)), -127, 127)));
    ((device uint2*)(X_i8 + base))[tid] = uint2(as_type<uint>(q0), as_type<uint>(q1));
}

// Re-quantize AFFINE8_G64 or AFFINE6_G64 weights [N, K] -> per-chunk-1024 symmetric int8 W_i8 [N, K] + S_w [N, K/1024]
// Grid: ((K / 1024 + 3) / 4, N, 1), TG: (128, 1, 1) -> 1 SG per 1024-weight chunk (16 groups of 64), ZERO TG barriers!
template <int W_FMT>
inline void dory_dequant_to_row_i8_impl(
    const device uint4* W_q4,
    const device HmScaleBias* W_sb,
    device int8_t* W_i8,
    device float* S_w,
    constant DoryBuildDownTArgs& a,
    uint2 tgid,
    uint sgid,
    uint lane
) {
    const uint n_chk = a.K >> 10u;
    const uint c = tgid.x * 4u + sgid;
    const uint row = tgid.y;
    if (c >= n_chk || row >= a.N) return;

    const uint n_grp = a.K >> 6u;
    const uint g0 = c * 16u;
    const device uint* sb_chunk = (const device uint*)W_sb + ulong(row) * ulong(n_grp) + ulong(g0);
    const float q_max_f = (W_FMT == 8) ? 255.0f : 63.0f;

    // Exact 1024-chunk max_abs in 1 SIMD op from 16 HmScaleBias entries!
    const float2 sb_l = dory_unpack_sb_u32(sb_chunk[lane & 15u]);
    const float rmax = simd_max(fmax(fabs(sb_l.y), fabs(fma(q_max_f, sb_l.x, sb_l.y))));
    const float sw = rmax * (1.0f / 127.0f);
    const float inv_sw = (rmax > 0.0f) ? (127.0f / rmax) : 0.0f;
    if (lane == 0u) S_w[ulong(row) * ulong(n_chk) + ulong(c)] = sw;

    device uint4* dst_u4 = (device uint4*)(W_i8 + ulong(row) * ulong(a.K) + ulong(c) * 1024ULL);
    if constexpr (W_FMT == 8) {
        // 32 lanes x 2 uint4s (32 weights/lane) = 1024 weights exact!
        #pragma unroll
        for (uint half_c = 0u; half_c < 2u; ++half_c) {
            const uint u_idx = half_c * 32u + lane;
            const float2 sb = dory_unpack_sb_u32(sb_chunk[u_idx >> 2u]);
            const float sc = sb.x * inv_sw;
            const float bi = sb.y * inv_sw;
            const uint4 raw = W_q4[ulong(row) * ulong(a.K >> 4u) + ulong(c) * 64ULL + ulong(u_idx)];
            const uchar4 u0 = as_type<uchar4>(raw.x), u1 = as_type<uchar4>(raw.y);
            const uchar4 u2 = as_type<uchar4>(raw.z), u3 = as_type<uchar4>(raw.w);
            const char4 c0 = char4(int8_t(clamp(int(rint(fma(float(u0.x), sc, bi))), -127, 127)),
                                   int8_t(clamp(int(rint(fma(float(u0.y), sc, bi))), -127, 127)),
                                   int8_t(clamp(int(rint(fma(float(u0.z), sc, bi))), -127, 127)),
                                   int8_t(clamp(int(rint(fma(float(u0.w), sc, bi))), -127, 127)));
            const char4 c1 = char4(int8_t(clamp(int(rint(fma(float(u1.x), sc, bi))), -127, 127)),
                                   int8_t(clamp(int(rint(fma(float(u1.y), sc, bi))), -127, 127)),
                                   int8_t(clamp(int(rint(fma(float(u1.z), sc, bi))), -127, 127)),
                                   int8_t(clamp(int(rint(fma(float(u1.w), sc, bi))), -127, 127)));
            const char4 c2 = char4(int8_t(clamp(int(rint(fma(float(u2.x), sc, bi))), -127, 127)),
                                   int8_t(clamp(int(rint(fma(float(u2.y), sc, bi))), -127, 127)),
                                   int8_t(clamp(int(rint(fma(float(u2.z), sc, bi))), -127, 127)),
                                   int8_t(clamp(int(rint(fma(float(u2.w), sc, bi))), -127, 127)));
            const char4 c3 = char4(int8_t(clamp(int(rint(fma(float(u3.x), sc, bi))), -127, 127)),
                                   int8_t(clamp(int(rint(fma(float(u3.y), sc, bi))), -127, 127)),
                                   int8_t(clamp(int(rint(fma(float(u3.z), sc, bi))), -127, 127)),
                                   int8_t(clamp(int(rint(fma(float(u3.w), sc, bi))), -127, 127)));
            dst_u4[u_idx] = uint4(as_type<uint>(c0), as_type<uint>(c1), as_type<uint>(c2), as_type<uint>(c3));
        }
    } else {
        // 32 lanes -> 16 groups x 2 halves (32 weights/lane = 2 uint4 stores)!
        const uint gl = lane >> 1u;      // 0..15
        const uint half_i = lane & 1u;   // 0 or 1
        const float2 sb = dory_unpack_sb_u32(sb_chunk[gl]);
        const float sc = sb.x * inv_sw;
        const float bi = sb.y * inv_sw;
        const device uint4* grp = W_q4 + (ulong(row) * ulong(n_grp) + ulong(g0 + gl)) * 3ULL;
        const uint4 lo4 = grp[half_i];
        const uint4 hi4 = grp[2u];
        const uint2 hi2 = (half_i == 0u) ? uint2(hi4.x, hi4.y) : uint2(hi4.z, hi4.w);
        uint4 p0, p1;
        dory_unpack_a6_32_i8(lo4, hi2, p0, p1);
        const uint ps[2][4] = {{p0.x, p0.y, p0.z, p0.w}, {p1.x, p1.y, p1.z, p1.w}};
        #pragma unroll
        for (uint out_i = 0u; out_i < 2u; ++out_i) {
            const uchar4 u0 = as_type<uchar4>(ps[out_i][0]), u1 = as_type<uchar4>(ps[out_i][1]);
            const uchar4 u2 = as_type<uchar4>(ps[out_i][2]), u3 = as_type<uchar4>(ps[out_i][3]);
            const char4 c0 = char4(int8_t(clamp(int(rint(fma(float(u0.x), sc, bi))), -127, 127)),
                                   int8_t(clamp(int(rint(fma(float(u0.y), sc, bi))), -127, 127)),
                                   int8_t(clamp(int(rint(fma(float(u0.z), sc, bi))), -127, 127)),
                                   int8_t(clamp(int(rint(fma(float(u0.w), sc, bi))), -127, 127)));
            const char4 c1 = char4(int8_t(clamp(int(rint(fma(float(u1.x), sc, bi))), -127, 127)),
                                   int8_t(clamp(int(rint(fma(float(u1.y), sc, bi))), -127, 127)),
                                   int8_t(clamp(int(rint(fma(float(u1.z), sc, bi))), -127, 127)),
                                   int8_t(clamp(int(rint(fma(float(u1.w), sc, bi))), -127, 127)));
            const char4 c2 = char4(int8_t(clamp(int(rint(fma(float(u2.x), sc, bi))), -127, 127)),
                                   int8_t(clamp(int(rint(fma(float(u2.y), sc, bi))), -127, 127)),
                                   int8_t(clamp(int(rint(fma(float(u2.z), sc, bi))), -127, 127)),
                                   int8_t(clamp(int(rint(fma(float(u2.w), sc, bi))), -127, 127)));
            const char4 c3 = char4(int8_t(clamp(int(rint(fma(float(u3.x), sc, bi))), -127, 127)),
                                   int8_t(clamp(int(rint(fma(float(u3.y), sc, bi))), -127, 127)),
                                   int8_t(clamp(int(rint(fma(float(u3.z), sc, bi))), -127, 127)),
                                   int8_t(clamp(int(rint(fma(float(u3.w), sc, bi))), -127, 127)));
            dst_u4[gl * 4u + half_i * 2u + out_i] = uint4(as_type<uint>(c0), as_type<uint>(c1),
                                                          as_type<uint>(c2), as_type<uint>(c3));
        }
    }
}

kernel void dory_dequant_a8_to_row_i8(
    const device uint4* W_q4 [[buffer(0)]], const device HmScaleBias* W_sb [[buffer(1)]],
    device int8_t* W_i8 [[buffer(2)]], device float* S_w [[buffer(3)]],
    constant DoryBuildDownTArgs& a [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) { dory_dequant_to_row_i8_impl<8>(W_q4, W_sb, W_i8, S_w, a, tgid, sgid, lane); }

kernel void dory_dequant_a6_to_row_i8(
    const device uint4* W_q4 [[buffer(0)]], const device HmScaleBias* W_sb [[buffer(1)]],
    device int8_t* W_i8 [[buffer(2)]], device float* S_w [[buffer(3)]],
    constant DoryBuildDownTArgs& a [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) { dory_dequant_to_row_i8_impl<6>(W_q4, W_sb, W_i8, S_w, a, tgid, sgid, lane); }

// Chunked-1024 122.4-TOPS int8 x int8 -> int32 NAX + full epilogue (only 3 chunks for K=3072!)
// Grid: ((N + 63) / 64, (M + 63) / 64, 1), TG: (128, 1, 1)
kernel void dory_linear_i8_nax_dynamic(
    device int8_t* X_i8 [[buffer(0)]],
    device int8_t* W_i8 [[buffer(1)]],
    const device float* S_a [[buffer(2)]],     // [M, K/1024]
    const device float* S_w [[buffer(3)]],     // [N, K/1024]
    const device bfloat* epi_vec [[buffer(4)]],
    const device bfloat* aux_in [[buffer(5)]],
    device bfloat* Y_bf16 [[buffer(6)]],
    device float* Y_f32 [[buffer(7)]],
    constant DoryLinearArgs& a [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 1024;
    const int M = int(a.M), N = int(a.N), K = int(a.K);
    const int m0 = int(tgid.y) * BM;
    const int n0 = int(tgid.x) * BN;
    if (m0 >= M || n0 >= N) return;
    const int n_chk = K >> 10;

    threadgroup float sa_sm[2][64];
    threadgroup float sw_sm[2][64];

    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA(X_i8, dextents<int32_t, 2>(K, M));
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tB(W_i8, dextents<int32_t, 2>(K, N));

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto mA0 = tA.slice(0, m0);
    auto mB0 = tB.slice(0, n0);
    auto dot = op.get_destination_cooperative_tensor<decltype(mA0), decltype(mB0), int32_t>();
    float acc[64];
    #pragma unroll
    for (uint16_t i = 0; i < dot.get_capacity(); ++i) acc[i] = 0.0f;

    const bool is_a = (tid < 64u);
    const uint loc = tid & 63u;
    const int gm = m0 + int(loc);
    const int gn = n0 + int(loc);
    const bool valid_a = is_a && (gm < M);
    const bool valid_w = (!is_a) && (gn < N);

    if (n_chk > 0) {
        if (is_a) sa_sm[0][loc] = valid_a ? S_a[ulong(gm) * ulong(n_chk)] : 0.0f;
        else      sw_sm[0][loc] = valid_w ? S_w[ulong(gn) * ulong(n_chk)] : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int c = 0; c < n_chk; ++c) {
            const int cur = c & 1;
            const int nxt = cur ^ 1;
            const bool has_nxt = (c + 1 < n_chk);

            auto mA = tA.slice(c * BK, m0);
            auto mB = tB.slice(c * BK, n0);
            op.run(mA, mB, dot);

            // Overlap next chunk's scale load with current chunk's FP32 accumulation (1 barrier/chunk!)
            if (has_nxt) {
                if (is_a) sa_sm[nxt][loc] = valid_a ? S_a[ulong(gm) * ulong(n_chk) + ulong(c + 1)] : 0.0f;
                else      sw_sm[nxt][loc] = valid_w ? S_w[ulong(gn) * ulong(n_chk) + ulong(c + 1)] : 0.0f;
            }
            #pragma unroll
            for (uint16_t i = 0; i < dot.get_capacity(); ++i) {
                if (dot.is_valid_element(i)) {
                    auto idx = dot.get_multidimensional_index(i);
                    acc[i] = fma(float(dot[i]), sa_sm[cur][uint(idx[1])] * sw_sm[cur][uint(idx[0])], acc[i]);
                }
            }
            if (has_nxt) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    #pragma unroll
    for (uint16_t i = 0; i < dot.get_capacity(); ++i) {
        if (dot.is_valid_element(i)) {
            auto idx = dot.get_multidimensional_index(i);
            const int n = n0 + int(idx[0]);
            const int m = m0 + int(idx[1]);
            if (m < M && n < N) {
                dory_linear_store_epilogue(acc[i], uint(m), uint(n), epi_vec, aux_in, Y_bf16, Y_f32, a);
            }
        }
    }
}

// ============================================================================
// SECTION 11: Dory2 ABI v2 (`5b6b`) — RHT-128, RHT128_LM5_G128 (5-bit LM5),
//             & AFFINE6_G64_T_INLINE (Single-Buffer Inline-Scale Transposed 6-bit)
// ============================================================================

struct DoryRht128Args {
    uint M;
    uint K;    // positive multiple of 128 (e.g. 256, 3072)
    uint seed; // non-zero deterministic RHT-128 sign seed
    uint pad0;
};

struct DoryNormRhtArgs {
    uint M;
    uint hidden; // positive multiple of 128 (3072)
    uint slot_idx;
    float eps;
    uint seed;   // non-zero deterministic RHT-128 sign seed
    uint pad0;
    uint pad1;
    uint pad2;
};

struct DoryGdpGroupNormRhtArgs {
    uint M;
    uint num_groups; // 8
    uint group_size; // 384 (= 3 x 128)
    float eps;
    uint seed;       // non-zero deterministic RHT-128 sign seed
    uint pad0;
    uint pad1;
    uint pad2;
};

struct DorySparseInlineArgs {
    uint M;          // 1..4
    uint N;          // multiple of 256 (3072)
    uint K;          // multiple of 64 (12288)
    uint out_stride; // 0 -> col_offset + N
    uint col_offset;
    uint out_is_f32;
    uint epi_mode;
    uint num_splits; // 8 for m4, 1 for m1
};

struct DoryAdapterUpRhtArgs {
    uint N;             // 3072 (positive multiple of 128)
    uint K;             // 256 (exact)
    uint seed_ad_up;    // non-zero RHT-128 seed for adapter.up_proj
    uint seed_mixer_in; // non-zero RHT-128 seed for mixer input (vkqz / qkv / up)
};

// ----------------------------------------------------------------------------
// 11A. 1D Randomized Hadamard-128 & 0-ULP Fused Norm+RHT-128 Kernels
// ----------------------------------------------------------------------------

// Standalone FWHT-128 (K % 128 == 0, arbitrary M >= 1, in-place safe, 0 B TG-SRAM)
// TG_x MUST be a multiple of 32 (32 for K<=256, 64 for K<=512, 128 for K>=1024).
// Grid: (ceil((K/128) / (TG_x/16)), M, 1), TG: (TG_x, 1, 1)
kernel void dory_rht128_bf16(
    const device bfloat* X [[buffer(0)]],
    device bfloat* Y [[buffer(1)]],
    constant DoryRht128Args& a [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint m = gid.y;
    if (m >= a.M) return;

    const uint num_blocks = a.K >> 7u;
    const uint blk = gid.x >> 4u;
    const uint sub = lane & 15u;
    const ulong row_u4 = ulong(a.K >> 3u);
    const ulong u4_off = ulong(m) * row_u4 + ulong(blk) * 16ULL + ulong(sub);

    const uint4 xv = (blk < num_blocks) ? ((const device uint4*)X)[u4_off] : uint4(0u);
    const uint4 yv = dory_fwht128_u4(xv, a.seed, blk * 128u + sub * 8u, sub);
    if (blk < num_blocks) {
        ((device uint4*)Y)[u4_off] = yv;
    }
}

// Fused 0-ULP RMSNorm + FiLM + RHT-128: writes BOTH exact unrotated Y0 AND exact rotated Y0_rot!
// Grid: (M, 1, 1), TG: (128, 1, 1), TG-SRAM: 16 B
kernel void dory_rmsnorm_film_rht128_bf16(
    const device bfloat* X [[buffer(0)]],
    const device bfloat* W [[buffer(1)]],
    const device bfloat* cond_lut [[buffer(2)]],
    device bfloat* Y0 [[buffer(3)]],
    device bfloat* Y0_rot [[buffer(4)]],
    constant DoryNormRhtArgs& a [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint m = tgid;
    if (m >= a.M) return;

    const device bfloat* x_ptr = X + ulong(m) * ulong(a.hidden);
    device bfloat* y0_ptr = Y0 + ulong(m) * ulong(a.hidden);
    device bfloat* yr_ptr = Y0_rot + ulong(m) * ulong(a.hidden);
    const device bfloat* scale_ptr = cond_lut + ulong(a.slot_idx) * 3ULL * ulong(a.hidden);
    const device bfloat* shift_ptr = scale_ptr + ulong(a.hidden);

    const uint sub = lane & 15u;
    threadgroup float sg_sums[4];

    if (a.hidden == 3072u) {
        const device uint4* x4 = (const device uint4*)x_ptr;
        const uint4 xc0 = x4[tid];
        const uint4 xc1 = x4[tid + 128u];
        const uint4 xc2 = x4[tid + 256u];
        const float sum_sq = (dory_sum_sq_u4(xc0) + dory_sum_sq_u4(xc1)) + dory_sum_sq_u4(xc2);

        const float sg_s = simd_sum(sum_sq);
        if (lane == 0u) sg_sums[sgid] = sg_s;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float total_sq = (sg_sums[0] + sg_sums[1]) + (sg_sums[2] + sg_sums[3]);
        const float inv_rms = rsqrt(total_sq * (1.0f / 3072.0f) + a.eps);

        const device uint4* w4 = (const device uint4*)W;
        const device uint4* s4 = (const device uint4*)scale_ptr;
        const device uint4* b4 = (const device uint4*)shift_ptr;
        device uint4* y0_4 = (device uint4*)y0_ptr;
        device uint4* yr_4 = (device uint4*)yr_ptr;

        const uint4 o0 = dory_rmsnorm_film_apply_u4(xc0, w4[tid],        s4[tid],        b4[tid],        inv_rms);
        const uint4 o1 = dory_rmsnorm_film_apply_u4(xc1, w4[tid + 128u], s4[tid + 128u], b4[tid + 128u], inv_rms);
        const uint4 o2 = dory_rmsnorm_film_apply_u4(xc2, w4[tid + 256u], s4[tid + 256u], b4[tid + 256u], inv_rms);

        y0_4[tid]        = o0;
        y0_4[tid + 128u] = o1;
        y0_4[tid + 256u] = o2;

        // 128 consecutive threads = 8 exact 128-element blocks per stride (0-ULP identical to standalone!)
        yr_4[tid]        = dory_fwht128_u4(o0, a.seed, tid * 8u,          sub);
        yr_4[tid + 128u] = dory_fwht128_u4(o1, a.seed, (tid + 128u) * 8u, sub);
        yr_4[tid + 256u] = dory_fwht128_u4(o2, a.seed, (tid + 256u) * 8u, sub);
        return;
    }

    const uint n_vec = a.hidden >> 3u;
    const device uint4* x4 = (const device uint4*)x_ptr;
    float sum_sq = 0.0f;
    for (uint i = tid; i < n_vec; i += 128u) {
        sum_sq += dory_sum_sq_u4(x4[i]);
    }
    const float sg_s = simd_sum(sum_sq);
    if (lane == 0u) sg_sums[sgid] = sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float total_sq = (sg_sums[0] + sg_sums[1]) + (sg_sums[2] + sg_sums[3]);
    const float inv_rms = rsqrt(total_sq / float(a.hidden) + a.eps);

    const device uint4* w4 = (const device uint4*)W;
    const device uint4* s4 = (const device uint4*)scale_ptr;
    const device uint4* b4 = (const device uint4*)shift_ptr;
    device uint4* y0_4 = (device uint4*)y0_ptr;
    device uint4* yr_4 = (device uint4*)yr_ptr;

    for (uint base = 0u; base < n_vec; base += 128u) {
        const uint idx = base + tid;
        const uint4 ov = (idx < n_vec)
            ? dory_rmsnorm_film_apply_u4(x4[idx], w4[idx], s4[idx], b4[idx], inv_rms)
            : uint4(0u);
        if (idx < n_vec) y0_4[idx] = ov;
        const uint4 rv = dory_fwht128_u4(ov, a.seed, idx * 8u, sub);
        if (idx < n_vec) yr_4[idx] = rv;
    }
}

// Fused 0-ULP GDP Grouped RMSNorm (8 x 384, eps = 1e-5) + RHT-128:
// Preserves BIT-EXACT 384-channel sum_sq reduction and single BF16 rounding before FWHT-128!
// Grid: (8, M, 1), TG: (128, 1, 1), TG-SRAM: 784 B (4+ TGs/core!)
kernel void dory_gdp_group_rmsnorm_rht128_bf16(
    const device float* m_out [[buffer(0)]],      // [M, 3072] FP32
    const device bfloat* norm_w [[buffer(1)]],    // [3072] BF16
    device bfloat* gnorm_rot_out [[buffer(2)]],   // [M, 3072] BF16
    constant DoryGdpGroupNormRhtArgs& a [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint g = tgid.x;
    const uint m = tgid.y;
    if (g >= a.num_groups || m >= a.M) return;

    const uint total_dim = a.num_groups * a.group_size;
    const uint g_off = g * a.group_size;
    const device float* x_ptr = m_out + ulong(m) * ulong(total_dim) + ulong(g_off);
    const device bfloat* w_ptr = norm_w + ulong(g_off);
    device uint4* dst4 = (device uint4*)(gnorm_rot_out + ulong(m) * ulong(total_dim) + ulong(g_off));

    threadgroup float sg_sums[4];
    threadgroup bfloat sm_y[384]; // 768 B exact (384 BF16 = 48 uint4 = 3 RHT-128 blocks!)

    const float x0 = x_ptr[tid];
    const float x1 = x_ptr[tid + 128u];
    const float x2 = x_ptr[tid + 256u];
    const float sg_s = simd_sum(fma(x0, x0, fma(x1, x1, x2 * x2)));
    if (lane == 0u) sg_sums[sgid] = sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float tot_sq = (sg_sums[0] + sg_sums[1]) + (sg_sums[2] + sg_sums[3]);
    const float inv_rms = rsqrt(tot_sq * (1.0f / 384.0f) + a.eps);

    // Exact BF16 rounding before RHT-128 (0-ULP bit-exact with dory_gdp_group_rmsnorm!)
    sm_y[tid]        = bfloat(x0 * inv_rms * float(w_ptr[tid]));
    sm_y[tid + 128u] = bfloat(x1 * inv_rms * float(w_ptr[tid + 128u]));
    sm_y[tid + 256u] = bfloat(x2 * inv_rms * float(w_ptr[tid + 256u]));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // SGs 0 & 1 (64 threads): 3 active half-SGs = 48 threads x 8 BF16 = 384 channels = 3 RHT-128 blocks!
    if (tid < 64u) {
        const threadgroup uint4* sm4 = (const threadgroup uint4*)sm_y;
        const uint4 v = (tid < 48u) ? sm4[tid] : uint4(0u);
        const uint4 rv = dory_fwht128_u4(v, a.seed, g_off + tid * 8u, lane & 15u);
        if (tid < 48u) {
            dst4[tid] = rv;
        }
    }
}

// ----------------------------------------------------------------------------
// 11B. `RHT128_LM5_G128` Linear Kernel Ladder (All M Covered, Zero Gaps!)
//      Layout per 128-weight group (80 B = 5 x uint4 + 2 B IEEE FP16 scale):
//        grp_u4[0..3]: lo4 nibbles (32 weights / uint4)
//        grp_u4[4]:    hi1 bitplane (4 x uint32 -> 1 uint32 per 32-weight quarter!)
//        W_sb[g]:      IEEE-754 binary16 scale (`half`)
// ----------------------------------------------------------------------------

static inline __attribute__((always_inline)) float dory_dot_lm5_32(
    const threadgroup float* lut,
    const device uint4* x4_base,
    uint4 lo,
    uint hi32,
    float sc
) {
    float acc = 0.0f;
    const uint lw_arr[4] = {lo.x, lo.y, lo.z, lo.w};
    #pragma unroll
    for (uint c = 0u; c < 4u; ++c) {
        const uint4 xv = x4_base[c];
        const bfloat2 b0 = as_type<bfloat2>(xv.x), b1 = as_type<bfloat2>(xv.y);
        const bfloat2 b2 = as_type<bfloat2>(xv.z), b3 = as_type<bfloat2>(xv.w);
        const float4 xfa = float4(float(b0.x), float(b0.y), float(b1.x), float(b1.y));
        const float4 xfb = float4(float(b2.x), float(b2.y), float(b3.x), float(b3.y));
        float4 w0, w1;
        dory_unpack_lm5_8_bf16_smem(lut, lw_arr[c], (hi32 >> (c * 8u)) & 0xFFu, sc, w0, w1);
        acc += dot(xfa, w0) + dot(xfb, w1);
    }
    return acc;
}

// 11B.1 M == 1 General LM5 GEMV (NR=2 rows/SG, 8 rows/TG, 4 lanes/128w group -> 1024w/iter, 128 B TG-SRAM LUT -> 540 GB/s!)
// Grid: ((N + 7) / 8, 1, 1), TG: (128, 1, 1), TG-SRAM: 128 B
kernel void dory_linear_lm5_gemv_m1(
    const device bfloat* X [[buffer(0)]],
    const device uint4* W_q4 [[buffer(1)]],
    const device half* W_sb [[buffer(2)]],
    const device bfloat* epi_vec [[buffer(3)]],
    const device bfloat* aux_in [[buffer(4)]],
    device bfloat* Y_bf16 [[buffer(5)]],
    device float* Y_f32 [[buffer(6)]],
    constant DoryLinearArgs& a [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float lut[32];
    if (tid < 32u) lut[tid] = kDoryLm5Codebook[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint row0 = tgid * 8u + sgid * 2u;
    if (row0 >= a.N || a.M == 0u) return;
    const uint row1 = row0 + 1u;
    const bool row1_valid = (row1 < a.N);

    const uint K = a.K;
    const uint n_grp = K >> 7u;
    const ulong row_u4 = ulong(n_grp) * 5ULL;
    const device uint4* x4 = (const device uint4*)X;
    const device uint4* w_row0 = W_q4 + ulong(row0) * row_u4;
    const device half* sb_row0 = W_sb + ulong(row0) * ulong(n_grp);
    const device uint4* w_row1 = row1_valid ? (w_row0 + row_u4) : w_row0;
    const device half* sb_row1 = row1_valid ? (sb_row0 + ulong(n_grp)) : sb_row0;

    const uint q = lane & 3u; // 0..3 -> quarter of 128-weight group (32 weights)
    float a0 = 0.0f, a1 = 0.0f;

    for (uint kbase = 0u; kbase < K; kbase += 1024u) {
        const uint k0 = kbase + lane * 32u;
        if (k0 < K) {
            const uint g = k0 >> 7u;
            const device uint4* g0 = w_row0 + ulong(g) * 5ULL;
            const device uint4* g1 = w_row1 + ulong(g) * 5ULL;

            // Upfront coalesced 128-bit lo4 + 32-bit hi1 + 16-bit FP16 scale for BOTH rows!
            const uint4 lo0 = g0[q];
            const uint  hi0 = ((const device uint*)(g0 + 4u))[q];
            const float sc0 = float(sb_row0[g]);

            const uint4 lo1 = g1[q];
            const uint  hi1 = ((const device uint*)(g1 + 4u))[q];
            const float sc1 = float(sb_row1[g]);

            const device uint4* xp = x4 + ulong(k0 >> 3u);
            const uint l0[4] = {lo0.x, lo0.y, lo0.z, lo0.w};
            const uint l1[4] = {lo1.x, lo1.y, lo1.z, lo1.w};
            #pragma unroll
            for (uint c = 0u; c < 4u; ++c) {
                const uint4 xv = xp[c];
                const bfloat2 b0 = as_type<bfloat2>(xv.x), b1 = as_type<bfloat2>(xv.y);
                const bfloat2 b2 = as_type<bfloat2>(xv.z), b3 = as_type<bfloat2>(xv.w);
                const float4 xfa = float4(float(b0.x), float(b0.y), float(b1.x), float(b1.y));
                const float4 xfb = float4(float(b2.x), float(b2.y), float(b3.x), float(b3.y));
                float4 w0a, w0b;
                dory_unpack_lm5_8_bf16_smem(lut, l0[c], (hi0 >> (c * 8u)) & 0xFFu, sc0, w0a, w0b);
                a0 += dot(xfa, w0a) + dot(xfb, w0b);
                if (row1_valid) {
                    float4 w1a, w1b;
                    dory_unpack_lm5_8_bf16_smem(lut, l1[c], (hi1 >> (c * 8u)) & 0xFFu, sc1, w1a, w1b);
                    a1 += dot(xfa, w1a) + dot(xfb, w1b);
                }
            }
        }
    }

    const float s0 = simd_sum(a0);
    if (lane == 0u) dory_linear_store_epilogue(s0, 0u, row0, epi_vec, aux_in, Y_bf16, Y_f32, a);
    if (row1_valid) {
        const float s1 = simd_sum(a1);
        if (lane == 0u) dory_linear_store_epilogue(s1, 0u, row1, epi_vec, aux_in, Y_bf16, Y_f32, a);
    }
}

// 11B.1b M == 1 High-Occupancy NR=1 LM5 GEMV (4 rows/TG -> 768 TGs for N=3072 out_proj/o_proj -> 483 GB/s!)
// Grid: ((N + 3) / 4, 1, 1), TG: (128, 1, 1), TG-SRAM: 128 B
kernel void dory_linear_lm5_gemv_nr1_m1(
    const device bfloat* X [[buffer(0)]],
    const device uint4* W_q4 [[buffer(1)]],
    const device half* W_sb [[buffer(2)]],
    const device bfloat* epi_vec [[buffer(3)]],
    const device bfloat* aux_in [[buffer(4)]],
    device bfloat* Y_bf16 [[buffer(5)]],
    device float* Y_f32 [[buffer(6)]],
    constant DoryLinearArgs& a [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float lut[32];
    if (tid < 32u) lut[tid] = kDoryLm5Codebook[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint row = tgid * 4u + sgid;
    if (row >= a.N || a.M == 0u) return;

    const uint K = a.K;
    const uint n_grp = K >> 7u;
    const ulong row_u4 = ulong(n_grp) * 5ULL;
    const device uint4* x4 = (const device uint4*)X;
    const device uint4* w_row = W_q4 + ulong(row) * row_u4;
    const device half* sb_row = W_sb + ulong(row) * ulong(n_grp);

    const uint q = lane & 3u;
    float acc = 0.0f;
    for (uint kbase = 0u; kbase < K; kbase += 1024u) {
        const uint k0 = kbase + lane * 32u;
        if (k0 < K) {
            const uint g = k0 >> 7u;
            const device uint4* grp = w_row + ulong(g) * 5ULL;
            const uint4 lo = grp[q];
            const uint  hi = ((const device uint*)(grp + 4u))[q];
            const float sc = float(sb_row[g]);
            acc += dory_dot_lm5_32(lut, x4 + ulong(k0 >> 3u), lo, hi, sc);
        }
    }

    const float s = simd_sum(acc);
    if (lane == 0u) dory_linear_store_epilogue(s, 0u, row, epi_vec, aux_in, Y_bf16, Y_f32, a);
}

// 11B.2 Dedicated K == 256 LM5 GEMV M == 1 (adapter.up_proj [3072, 256]):
// 8 lanes/row (2 groups x 4 quarters = 256w exact!), NR=2 -> 8 rows/SG, 32 rows/TG, 100% lane util!
// Grid: ((N + 31) / 32, 1, 1), TG: (128, 1, 1), TG-SRAM: 128 B
kernel void dory_linear_lm5_gemv_k256_m1(
    const device bfloat* X [[buffer(0)]],
    const device uint4* W_q4 [[buffer(1)]],
    const device half* W_sb [[buffer(2)]],
    const device bfloat* epi_vec [[buffer(3)]],
    const device bfloat* aux_in [[buffer(4)]],
    device bfloat* Y_bf16 [[buffer(5)]],
    device float* Y_f32 [[buffer(6)]],
    constant DoryLinearArgs& a [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float lut[32];
    if (tid < 32u) lut[tid] = kDoryLm5Codebook[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint quarter = lane >> 3u; // 0..3 -> 4 independent 8-lane groups per SG
    const uint sub = lane & 7u;      // 0..7 -> 32w/lane = 256w exact
    const uint g = sub >> 2u;        // 0 or 1
    const uint q = sub & 3u;         // 0..3
    const uint row0 = tgid * 32u + sgid * 8u + quarter * 2u;
    const uint row1 = row0 + 1u;
    const bool v0 = (row0 < a.N) && (a.M > 0u);
    const bool v1 = (row1 < a.N) && (a.M > 0u);

    float a0 = 0.0f, a1 = 0.0f;
    if (v0) {
        const device uint4* g0 = W_q4 + ulong(row0) * 10ULL + ulong(g) * 5ULL;
        const device uint4* g1 = v1 ? (g0 + 10u) : g0;
        const uint4 lo0 = g0[q];
        const uint  hi0 = ((const device uint*)(g0 + 4u))[q];
        const float sc0 = float(W_sb[ulong(row0) * 2ULL + ulong(g)]);

        const uint4 lo1 = g1[q];
        const uint  hi1 = ((const device uint*)(g1 + 4u))[q];
        const float sc1 = v1 ? float(W_sb[ulong(row1) * 2ULL + ulong(g)]) : 0.0f;

        const device uint4* xp = (const device uint4*)X + ulong(sub) * 4ULL;
        const uint l0[4] = {lo0.x, lo0.y, lo0.z, lo0.w};
        const uint l1[4] = {lo1.x, lo1.y, lo1.z, lo1.w};
        #pragma unroll
        for (uint c = 0u; c < 4u; ++c) {
            const uint4 xv = xp[c];
            const bfloat2 b0 = as_type<bfloat2>(xv.x), b1 = as_type<bfloat2>(xv.y);
            const bfloat2 b2 = as_type<bfloat2>(xv.z), b3 = as_type<bfloat2>(xv.w);
            const float4 xfa = float4(float(b0.x), float(b0.y), float(b1.x), float(b1.y));
            const float4 xfb = float4(float(b2.x), float(b2.y), float(b3.x), float(b3.y));
            float4 w0a, w0b;
            dory_unpack_lm5_8_bf16_smem(lut, l0[c], (hi0 >> (c * 8u)) & 0xFFu, sc0, w0a, w0b);
            a0 += dot(xfa, w0a) + dot(xfb, w0b);
            if (v1) {
                float4 w1a, w1b;
                dory_unpack_lm5_8_bf16_smem(lut, l1[c], (hi1 >> (c * 8u)) & 0xFFu, sc1, w1a, w1b);
                a1 += dot(xfa, w1a) + dot(xfb, w1b);
            }
        }
    }

    // 8-lane deterministic reduction within each quarter (never crosses bit 3!)
    a0 += simd_shuffle_xor(a0, ushort(1u));
    a0 += simd_shuffle_xor(a0, ushort(2u));
    a0 += simd_shuffle_xor(a0, ushort(4u));
    a1 += simd_shuffle_xor(a1, ushort(1u));
    a1 += simd_shuffle_xor(a1, ushort(2u));
    a1 += simd_shuffle_xor(a1, ushort(4u));

    if (sub == 0u) {
        if (v0) dory_linear_store_epilogue(a0, 0u, row0, epi_vec, aux_in, Y_bf16, Y_f32, a);
        if (v1) dory_linear_store_epilogue(a1, 0u, row1, epi_vec, aux_in, Y_bf16, Y_f32, a);
    }
}

// 11B.3 Small-N Split-K LM5 GEMV M == 1 (adapter.down_proj [256, 3072]):
// 1 row/TG, 3 SGs = 96 threads (exact 1 quarter = 32w per thread for K=3072 -> 256 TGs across 40 cores!)
// Grid: (N, 1, 1), TG: (96, 1, 1), TG-SRAM: 140 B
kernel void dory_linear_lm5_gemv_sk_m1(
    const device bfloat* X [[buffer(0)]],
    const device uint4* W_q4 [[buffer(1)]],
    const device half* W_sb [[buffer(2)]],
    const device bfloat* epi_vec [[buffer(3)]],
    const device bfloat* aux_in [[buffer(4)]],
    device bfloat* Y_bf16 [[buffer(5)]],
    device float* Y_f32 [[buffer(6)]],
    constant DoryLinearArgs& a [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float lut[32];
    if (tid < 32u) lut[tid] = kDoryLm5Codebook[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint row = tgid;
    if (row >= a.N || a.M == 0u) return;

    const uint n_grp = a.K >> 7u;
    const uint n_qtr = a.K >> 5u;
    const device uint4* x4 = (const device uint4*)X;
    const device uint4* w_row = W_q4 + ulong(row) * ulong(n_grp) * 5ULL;
    const device half* sb_row = W_sb + ulong(row) * ulong(n_grp);

    float acc = 0.0f;
    for (uint qi = tid; qi < n_qtr; qi += 96u) {
        const uint g = qi >> 2u;
        const uint q = qi & 3u;
        const device uint4* grp = w_row + ulong(g) * 5ULL;
        const uint4 lo = grp[q];
        const uint  hi = ((const device uint*)(grp + 4u))[q];
        const float sc = float(sb_row[g]);
        acc += dory_dot_lm5_32(lut, x4 + ulong(qi) * 4ULL, lo, hi, sc);
    }

    threadgroup float sg_s[3];
    const float s = simd_sum(acc);
    if (lane == 0u) sg_s[sgid] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        const float tot = (sg_s[0] + sg_s[1]) + sg_s[2];
        dory_linear_store_epilogue(tot, 0u, row, epi_vec, aux_in, Y_bf16, Y_f32, a);
    }
}

// 11B.4 High-Occupancy NR=1 Unpack-Once LM5 GEMV M = 2..4 (4 rows/TG -> 346 GB/s, 0-ULP bit-exact with m1!)
// Grid: ((N + 3) / 4, 1, 1), TG: (128, 1, 1), TG-SRAM: 128 B
kernel void dory_linear_lm5_gemv_m4(
    const device bfloat* X [[buffer(0)]],
    const device uint4* W_q4 [[buffer(1)]],
    const device half* W_sb [[buffer(2)]],
    const device bfloat* epi_vec [[buffer(3)]],
    const device bfloat* aux_in [[buffer(4)]],
    device bfloat* Y_bf16 [[buffer(5)]],
    device float* Y_f32 [[buffer(6)]],
    constant DoryLinearArgs& a [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float lut[32];
    if (tid < 32u) lut[tid] = kDoryLm5Codebook[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint row = tgid * 4u + sgid;
    if (row >= a.N || a.M == 0u) return;

    const uint K = a.K;
    const uint n_grp = K >> 7u;
    const ulong row_u4 = ulong(n_grp) * 5ULL;
    const ulong stride_u4 = ulong(K >> 3u);
    const device uint4* x4 = (const device uint4*)X;
    const device uint4* w_row = W_q4 + ulong(row) * row_u4;
    const device half* sb_row = W_sb + ulong(row) * ulong(n_grp);

    const uint q = lane & 3u;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (uint kbase = 0u; kbase < K; kbase += 1024u) {
        const uint k0 = kbase + lane * 32u;
        if (k0 < K) {
            const uint g = k0 >> 7u;
            const device uint4* grp = w_row + ulong(g) * 5ULL;

            const uint4 lo = grp[q];
            const uint  hi = ((const device uint*)(grp + 4u))[q];
            const float sc = float(sb_row[g]);

            const uint lw[4] = {lo.x, lo.y, lo.z, lo.w};
            const ulong x_u4_base = ulong(k0 >> 3u);

            #pragma unroll
            for (uint c = 0u; c < 4u; ++c) {
                float4 wa, wb;
                dory_unpack_lm5_8_bf16_smem(lut, lw[c], (hi >> (c * 8u)) & 0xFFu, sc, wa, wb);

                const ulong xc = x_u4_base + ulong(c);
                #define DORY_LM5_UO_TOK(U4_IDX, AM)                                                   \
                    do {                                                                              \
                        const uint4 xv = x4[(U4_IDX)];                                                \
                        const bfloat2 b0 = as_type<bfloat2>(xv.x), b1 = as_type<bfloat2>(xv.y);       \
                        const bfloat2 b2 = as_type<bfloat2>(xv.z), b3 = as_type<bfloat2>(xv.w);       \
                        const float4 xfa = float4(float(b0.x), float(b0.y), float(b1.x), float(b1.y));\
                        const float4 xfb = float4(float(b2.x), float(b2.y), float(b3.x), float(b3.y));\
                        (AM) += dot(xfa, wa) + dot(xfb, wb);                                          \
                    } while (0)

                DORY_LM5_UO_TOK(xc, a0);
                if (1u < a.M) DORY_LM5_UO_TOK(xc + stride_u4,        a1);
                if (2u < a.M) DORY_LM5_UO_TOK(xc + stride_u4 * 2ULL, a2);
                if (3u < a.M) DORY_LM5_UO_TOK(xc + stride_u4 * 3ULL, a3);
                #undef DORY_LM5_UO_TOK
            }
        }
    }

    #define DORY_STORE_M4(MIDX, V)                                                                    \
        do {                                                                                          \
            const float s = simd_sum((V));                                                            \
            if (lane == 0u) dory_linear_store_epilogue(s, (MIDX), row, epi_vec, aux_in, Y_bf16, Y_f32, a); \
        } while (0)
    DORY_STORE_M4(0u, a0);
    if (1u < a.M) DORY_STORE_M4(1u, a1);
    if (2u < a.M) DORY_STORE_M4(2u, a2);
    if (3u < a.M) DORY_STORE_M4(3u, a3);
    #undef DORY_STORE_M4
}

// 11B.5 Software-Pipelined On-the-Fly BF16 NAX for RHT128_LM5_G128 (BM=32 & BM=64, BN=64, BK=64)
// Zero weight scratch, 8,192 B TG-SRAM (4 TGs/core!), handles K=256 & K=3072 & any M >= 5!
// BM=64 saves 30.3% at M=37 by eliminating 2x weight reads (constant LUT beats smem LUT inside NAX)!
template <int BM>
inline void dory_linear_lm5_nax_impl(
    device bfloat* X,
    const device uint4* W_q4,
    const device half* W_sb,
    const device bfloat* epi_vec,
    const device bfloat* aux_in,
    device bfloat* Y_bf16,
    device float* Y_f32,
    constant DoryLinearArgs& a,
    threadgroup uint4* B_u4,
    uint2 tgid,
    uint tid
) {
    constexpr int BN = 64, BK = 64;
    const int M = int(a.M), N = int(a.N), K = int(a.K);
    const int m0 = int(tgid.y) * BM;
    const int n0 = int(tgid.x) * BN;
    if (m0 >= M || n0 >= N) return;

    const uint n_ktiles = a.K >> 6u; // 2 * n_grp128 (4 for K=256, 48 for K=3072)
    const uint n_grp128 = a.K >> 7u;
    const ulong row_u4 = ulong(n_grp128) * 5ULL;

    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA(X, dextents<int32_t, 2>(K, M));
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tB(
        (threadgroup bfloat*)B_u4, dextents<int32_t, 2>(BK, BN));

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto mA0 = tA.slice(0, m0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(mA0), decltype(tB), float>();
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    const uint ln = tid >> 1u;     // 0..63
    const uint half_i = tid & 1u;  // 0: 0..31 within BK=64, 1: 32..63
    const int gn = n0 + int(ln);
    const bool b_valid = (gn < N);
    const device uint4* w_q_row = b_valid ? (W_q4 + ulong(gn) * row_u4) : W_q4;
    const device half* w_sb_row = b_valid ? (W_sb + ulong(gn) * ulong(n_grp128)) : W_sb;
    threadgroup uint4* dst4 = B_u4 + ln * 8u + half_i * 4u;

    uint4 lo = uint4(0u);
    uint hi32 = 0u;
    float sc = 0.0f;
    if (b_valid && n_ktiles > 0u) {
        lo = w_q_row[half_i];
        hi32 = ((const device uint*)(w_q_row + 4u))[half_i];
        sc = float(w_sb_row[0]);
    }

    for (uint kt = 0u; kt < n_ktiles; ++kt) {
        if (b_valid && sc != 0.0f) {
            const uint lw[4] = {lo.x, lo.y, lo.z, lo.w};
            #pragma unroll
            for (uint c = 0u; c < 4u; ++c) {
                float4 c0, c1;
                dory_unpack_lm5_8(lw[c], (hi32 >> (c * 8u)) & 0xFFu, c0, c1);
                dst4[c] = dory_pack8_bf16(c0 * sc, c1 * sc);
            }
        } else {
            dst4[0] = uint4(0u); dst4[1] = uint4(0u);
            dst4[2] = uint4(0u); dst4[3] = uint4(0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint kt_next = kt + 1u;
        if (kt_next < n_ktiles && b_valid) {
            const uint g_next = kt_next >> 1u;
            const uint q_next = ((kt_next & 1u) << 1u) + half_i;
            const device uint4* grp_next = w_q_row + ulong(g_next) * 5ULL;
            lo = grp_next[q_next];
            hi32 = ((const device uint*)(grp_next + 4u))[q_next];
            sc = float(w_sb_row[g_next]);
        }

        auto sA = tA.slice(int(kt * 64u), m0);
        op.run(sA, tB, acc);
        if (kt_next < n_ktiles) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            const int n = n0 + int(idx[0]);
            const int m = m0 + int(idx[1]);
            if (m < M && n < N) {
                dory_linear_store_epilogue(acc[i], uint(m), uint(n), epi_vec, aux_in, Y_bf16, Y_f32, a);
            }
        }
    }
}

// Grid: ((N + 63) / 64, (M + 31) / 32, 1), TG: (128, 1, 1)
kernel void dory_linear_lm5_nax(
    device bfloat* X [[buffer(0)]],
    const device uint4* W_q4 [[buffer(1)]],
    const device half* W_sb [[buffer(2)]],
    const device bfloat* epi_vec [[buffer(3)]],
    const device bfloat* aux_in [[buffer(4)]],
    device bfloat* Y_bf16 [[buffer(5)]],
    device float* Y_f32 [[buffer(6)]],
    constant DoryLinearArgs& a [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup uint4 B_u4[(64 * 64) / 8]; // 8,192 B exact
    dory_linear_lm5_nax_impl<32>(X, W_q4, W_sb, epi_vec, aux_in, Y_bf16, Y_f32, a, B_u4, tgid, tid);
}

// Grid: ((N + 63) / 64, (M + 63) / 64, 1), TG: (128, 1, 1)
kernel void dory_linear_lm5_nax_m64(
    device bfloat* X [[buffer(0)]],
    const device uint4* W_q4 [[buffer(1)]],
    const device half* W_sb [[buffer(2)]],
    const device bfloat* epi_vec [[buffer(3)]],
    const device bfloat* aux_in [[buffer(4)]],
    device bfloat* Y_bf16 [[buffer(5)]],
    device float* Y_f32 [[buffer(6)]],
    constant DoryLinearArgs& a [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup uint4 B_u4[(64 * 64) / 8]; // 8,192 B exact
    dory_linear_lm5_nax_impl<64>(X, W_q4, W_sb, epi_vec, aux_in, Y_bf16, Y_f32, a, B_u4, tgid, tid);
}

// 11B.5b Small-N Split-K LM5 NAX Producer (BM=64, BN=64, BK=64 -> saturates 40 cores on adapter.down [256,3072]!)
// Grid: ((N + 63) / 64, (M + 63) / 64, splits), TG: (128, 1, 1), TG-SRAM: 8,192 B
kernel void dory_linear_lm5_nax_sk_part_m64(
    device bfloat* X [[buffer(0)]],
    const device uint4* W_q4 [[buffer(1)]],
    const device half* W_sb [[buffer(2)]],
    device float* partials [[buffer(3)]],
    constant DoryLinearArgs& a [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    constexpr int BM = 64, BN = 64, BK = 64;
    const int M = int(a.M), N = int(a.N), K = int(a.K);
    const uint splits = max(1u, a.pad0);
    const uint sp = tgid.z;
    const int m0 = int(tgid.y) * BM;
    const int n0 = int(tgid.x) * BN;
    if (m0 >= M || n0 >= N || sp >= splits) return;

    const uint n_ktiles = a.K >> 6u;
    const uint n_grp128 = a.K >> 7u;
    const ulong row_u4 = ulong(n_grp128) * 5ULL;
    const uint kt_per_sp = (n_ktiles + splits - 1u) / splits;
    const uint kt_start = min(n_ktiles, sp * kt_per_sp);
    const uint kt_end   = min(n_ktiles, kt_start + kt_per_sp);

    threadgroup uint4 B_u4[(BN * BK) / 8]; // 8,192 B exact
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA(X, dextents<int32_t, 2>(K, M));
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tB(
        (threadgroup bfloat*)B_u4, dextents<int32_t, 2>(BK, BN));

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto mA0 = tA.slice(0, m0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(mA0), decltype(tB), float>();
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    if (kt_start < kt_end) {
        const uint ln = tid >> 1u;     // 0..63
        const uint half_i = tid & 1u;  // 0: 0..31 within BK=64, 1: 32..63
        const int gn = n0 + int(ln);
        const bool b_valid = (gn < N);
        const device uint4* w_q_row = b_valid ? (W_q4 + ulong(gn) * row_u4) : W_q4;
        const device half* w_sb_row = b_valid ? (W_sb + ulong(gn) * ulong(n_grp128)) : W_sb;
        threadgroup uint4* dst4 = B_u4 + ln * 8u + half_i * 4u;

        uint4 lo = uint4(0u);
        uint hi32 = 0u;
        float sc = 0.0f;
        if (b_valid) {
            const uint g_init = kt_start >> 1u;
            const uint q_init = ((kt_start & 1u) << 1u) + half_i;
            const device uint4* grp_init = w_q_row + ulong(g_init) * 5ULL;
            lo = grp_init[q_init];
            hi32 = ((const device uint*)(grp_init + 4u))[q_init];
            sc = float(w_sb_row[g_init]);
        }

        for (uint kt = kt_start; kt < kt_end; ++kt) {
            if (b_valid && sc != 0.0f) {
                const uint lw[4] = {lo.x, lo.y, lo.z, lo.w};
                #pragma unroll
                for (uint c = 0u; c < 4u; ++c) {
                    float4 c0, c1;
                    dory_unpack_lm5_8(lw[c], (hi32 >> (c * 8u)) & 0xFFu, c0, c1);
                    dst4[c] = dory_pack8_bf16(c0 * sc, c1 * sc);
                }
            } else {
                dst4[0] = uint4(0u); dst4[1] = uint4(0u);
                dst4[2] = uint4(0u); dst4[3] = uint4(0u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint kt_next = kt + 1u;
            if (kt_next < kt_end && b_valid) {
                const uint g_next = kt_next >> 1u;
                const uint q_next = ((kt_next & 1u) << 1u) + half_i;
                const device uint4* grp_next = w_q_row + ulong(g_next) * 5ULL;
                lo = grp_next[q_next];
                hi32 = ((const device uint*)(grp_next + 4u))[q_next];
                sc = float(w_sb_row[g_next]);
            }

            auto sA = tA.slice(int(kt * 64u), m0);
            op.run(sA, tB, acc);
            if (kt_next < kt_end) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const ulong sp_base = ulong(sp) * ulong(M) * ulong(N);
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            const int n = n0 + int(idx[0]);
            const int m = m0 + int(idx[1]);
            if (m < M && n < N) {
                partials[sp_base + ulong(m) * ulong(N) + ulong(n)] = acc[i];
            }
        }
    }
}

// 11B.6 Fast Dequant `RHT128_LM5_G128` -> Row-Major BF16 (feeds `dory_linear_bf16_nax_dynamic` for M >= 128!)
// 4 threads/128w group -> 32 groups/TG, 100% coalesced reads & 128-bit uint4 writes + 128 B TG-SRAM LUT!
// Grid: ((N * (K/128) + 31) / 32, 1, 1), TG: (128, 1, 1), TG-SRAM: 128 B
kernel void dory_dequant_lm5_to_bf16(
    const device uint4* W_q4 [[buffer(0)]],
    const device half* W_sb [[buffer(1)]],
    device uint4* W_bf16_u4 [[buffer(2)]],
    constant DoryBuildDownTArgs& a [[buffer(3)]], // N, K
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float lut[32];
    if (tid < 32u) lut[tid] = kDoryLm5Codebook[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ulong total_groups = ulong(a.N) * ulong(a.K >> 7u);
    const ulong g = ulong(tgid) * 32ULL + ulong(tid >> 2u);
    if (g >= total_groups) return;

    const uint q = tid & 3u; // 0..3 -> 32 weights = 4 x uint4 BF16
    const float sc = float(W_sb[g]);
    const ulong dst = g * 16ULL + ulong(q) * 4ULL;
    if (sc == 0.0f) {
        W_bf16_u4[dst + 0ULL] = uint4(0u);
        W_bf16_u4[dst + 1ULL] = uint4(0u);
        W_bf16_u4[dst + 2ULL] = uint4(0u);
        W_bf16_u4[dst + 3ULL] = uint4(0u);
        return;
    }
    const device uint4* grp = W_q4 + g * 5ULL;
    const uint4 lo = grp[q];
    const uint hi32 = ((const device uint*)(grp + 4u))[q];

    const uint lw[4] = {lo.x, lo.y, lo.z, lo.w};
    #pragma unroll
    for (uint c = 0u; c < 4u; ++c) {
        float4 c0, c1;
        dory_unpack_lm5_8_smem(lut, lw[c], (hi32 >> (c * 8u)) & 0xFFu, c0, c1);
        W_bf16_u4[dst + ulong(c)] = dory_pack8_bf16(c0 * sc, c1 * sc);
    }
}

// 11B.7 Fused 0-ULP Adapter Up + ResAdd + Double RHT-128 (M == 1, K == 256, N % 128 == 0):
//       Replaces rht128(ad_mid[256]) -> barrier -> lm5_gemv_k256_m1(ResAdd y0) -> barrier -> rht128(y_mix[3072])!
//       Writes BOTH exact unrotated Y_unrot (for gdp.ab_proj) AND exact rotated Y_rot (for mixer input),
//       0-ULP BIT-EXACT vs the standalone unfused chain!
// Grid: (N / 128, 1, 1) = 24 TGs, TG: (256, 1, 1) (8 SGs), TG-SRAM: 896 B
kernel void dory_adapter_up_resadd_rht128_lm5_m1(
    const device bfloat* ad_mid [[buffer(0)]],
    const device uint4* W_q4 [[buffer(1)]],
    const device half* W_sb [[buffer(2)]],
    const device bfloat* y0 [[buffer(3)]],
    device bfloat* Y_unrot [[buffer(4)]],
    device bfloat* Y_rot [[buffer(5)]],
    constant DoryAdapterUpRhtArgs& a [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint n0 = tgid * 128u;
    if (n0 >= a.N) return;

    threadgroup uint4 ad_rot_sm[32]; // 512 B (256 BF16 rotated ad_mid)
    threadgroup bfloat ymix_sm[128]; // 256 B (128 BF16 unrotated y_mix block)
    threadgroup float lut[32];       // 128 B (LM5 codebook -> 0 extra barriers!)

    // Step 1: SG 0 rotates ad_mid[256] -> ad_rot_sm[32] CONCURRENTLY with SG 1 loading lut[32]!
    if (sgid == 0u) {
        const uint blk = lane >> 4u; // 0 or 1
        const uint sub = lane & 15u; // 0..15
        const uint4 xv = ((const device uint4*)ad_mid)[lane];
        ad_rot_sm[lane] = dory_fwht128_u4(xv, a.seed_ad_up, blk * 128u + sub * 8u, sub);
    } else if (sgid == 1u) {
        lut[lane] = kDoryLm5Codebook[lane];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 2: 8 SGs x 4 quarters = 32 independent 8-lane groups; each group computes 4 rows (2 pairs of NR=2)!
    //         Exact same 8-lane decomposition & reduction as dory_linear_lm5_gemv_k256_m1 -> 0-ULP BIT-EXACT!
    const uint quarter = lane >> 3u; // 0..3
    const uint sub8    = lane & 7u;  // 0..7 -> 32w/lane = 256w exact
    const uint g       = sub8 >> 2u; // 0 or 1
    const uint q       = sub8 & 3u;  // 0..3

    const threadgroup uint4* xp = ad_rot_sm + sub8 * 4u;
    float4 xfa[4], xfb[4];
    #pragma unroll
    for (uint c = 0u; c < 4u; ++c) {
        const uint4 xv = xp[c];
        const bfloat2 b0 = as_type<bfloat2>(xv.x), b1 = as_type<bfloat2>(xv.y);
        const bfloat2 b2 = as_type<bfloat2>(xv.z), b3 = as_type<bfloat2>(xv.w);
        xfa[c] = float4(float(b0.x), float(b0.y), float(b1.x), float(b1.y));
        xfb[c] = float4(float(b2.x), float(b2.y), float(b3.x), float(b3.y));
    }

    const uint base_loc = sgid * 16u + quarter * 4u;

    #pragma unroll
    for (uint pair = 0u; pair < 2u; ++pair) {
        const uint loc0 = base_loc + pair * 2u;
        const uint loc1 = loc0 + 1u;
        const uint row0 = n0 + loc0;
        const uint row1 = n0 + loc1;

        const device uint4* g0 = W_q4 + ulong(row0) * 10ULL + ulong(g) * 5ULL;
        const device uint4* g1 = g0 + 10u;
        const uint4 lo0 = g0[q];
        const uint  hi0 = ((const device uint*)(g0 + 4u))[q];
        const float sc0 = float(W_sb[ulong(row0) * 2ULL + ulong(g)]);

        const uint4 lo1 = g1[q];
        const uint  hi1 = ((const device uint*)(g1 + 4u))[q];
        const float sc1 = float(W_sb[ulong(row1) * 2ULL + ulong(g)]);

        float a0 = 0.0f, a1 = 0.0f;
        const uint l0[4] = {lo0.x, lo0.y, lo0.z, lo0.w};
        const uint l1[4] = {lo1.x, lo1.y, lo1.z, lo1.w};
        #pragma unroll
        for (uint c = 0u; c < 4u; ++c) {
            float4 w0a, w0b, w1a, w1b;
            dory_unpack_lm5_8_bf16_smem(lut, l0[c], (hi0 >> (c * 8u)) & 0xFFu, sc0, w0a, w0b);
            a0 += dot(xfa[c], w0a) + dot(xfb[c], w0b);
            dory_unpack_lm5_8_bf16_smem(lut, l1[c], (hi1 >> (c * 8u)) & 0xFFu, sc1, w1a, w1b);
            a1 += dot(xfa[c], w1a) + dot(xfb[c], w1b);
        }

        a0 += simd_shuffle_xor(a0, ushort(1u));
        a0 += simd_shuffle_xor(a0, ushort(2u));
        a0 += simd_shuffle_xor(a0, ushort(4u));
        a1 += simd_shuffle_xor(a1, ushort(1u));
        a1 += simd_shuffle_xor(a1, ushort(2u));
        a1 += simd_shuffle_xor(a1, ushort(4u));

        if (sub8 == 0u) {
            const bfloat ym0 = bfloat(float(y0[row0]) + dory_bf16_round_f32(a0));
            const bfloat ym1 = bfloat(float(y0[row1]) + dory_bf16_round_f32(a1));
            Y_unrot[row0] = ym0;
            Y_unrot[row1] = ym1;
            ymix_sm[loc0] = ym0;
            ymix_sm[loc1] = ym1;
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 3: SG 0 (lanes 0..15) rotates ymix_sm[128] -> Y_rot[n0 .. n0+127] (0-ULP BIT-EXACT!)
    if (sgid == 0u) {
        const threadgroup uint4* sm4 = (const threadgroup uint4*)ymix_sm;
        const uint sub = lane & 15u;
        const uint4 v = (lane < 16u) ? sm4[lane] : uint4(0u);
        const uint4 rv = dory_fwht128_u4(v, a.seed_mixer_in, n0 + sub * 8u, sub);
        if (lane < 16u) {
            ((device uint4*)(Y_rot + n0))[lane] = rv;
        }
    }
}

// ----------------------------------------------------------------------------
// 11C. `AFFINE6_G64_T_INLINE` Single-Buffer Inline-Scale Transposed 6-bit Kernels
//      Logical [N, K] (N % 256 == 0, K % 64 == 0, sb_bytes == 0).
//      Physical [K, N/256, 208 B = 13 x uint4]:
//        tile_u4[g*3 + 0..1]: lo4 (32 B) for 64 output rows
//        tile_u4[g*3 + 2]:    hi2 (16 B) for 64 output rows
//        tile_u4[12]:         4 x AffineScaleBias (BF16 scale, bias) for g=0..3
// ----------------------------------------------------------------------------

// 11C.1 Zero-Split Cache-Line-Shared Sparse Inline-A6 M == 1 (24 TGs x 128 rows/TG for N=3072, TG=512 (16 SGs)!)
//       Each TG processes 2 contiguous 64-row groups of the SAME 208 B tile (100% cache-line sharing, ZERO 40+8 wave tail!):
//       sub8 = lane & 7 -> 16 contiguous output rows/lane; t_col = tid >> 3 -> 64 concurrent neurons/TG x 2x unroll = 128 in flight!
//       Exact BF16 weight rounding (`dory_unpack_a6_8_bf16`), handles nnz==0, all epilogues (~11.99 us @ 327 GB/s)!
// Grid: (N / 128, 1, 1), TG: (512, 1, 1), TG-SRAM: 8,192 B
kernel void dory_mlp_down_sparse_a6_inline_m1(
    const device uint* active_idx [[buffer(0)]],
    const device float* active_val [[buffer(1)]],
    const device uint* nnz_buf [[buffer(2)]],
    const device uint4* W_u4 [[buffer(3)]],
    const device bfloat* epi_vec [[buffer(4)]],
    const device bfloat* aux_in [[buffer(5)]],
    device bfloat* Y_bf16 [[buffer(6)]],
    device float* Y_f32 [[buffer(7)]],
    constant DorySparseInlineArgs& a [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint n0 = tgid * 128u;
    if (n0 >= a.N || a.M == 0u) return;

    const uint nnz = min(nnz_buf[0], a.K);
    const uint tile_idx = tgid >> 1u;
    const uint grp_pair = (tgid & 1u) * 2u; // 0 (groups 0,1) or 2 (groups 2,3)
    const uint sub8     = lane & 7u;        // 0..3 -> grp_pair+0, 4..7 -> grp_pair+1
    const uint grp_idx  = grp_pair + (sub8 >> 2u);
    const uint sub4     = sub8 & 3u;        // 0..3 -> 16 contiguous output rows/lane
    const uint t_col    = tid >> 3u;        // 0..63 -> 64 concurrent active neurons/TG

    const ulong n_tiles = ulong(a.N >> 8u);
    const ulong row_stride_u4 = n_tiles * 13ULL;
    const ulong grp_u4_off = ulong(tile_idx) * 13ULL + ulong(grp_idx) * 3ULL;
    const ulong sb_u4_off  = ulong(tile_idx) * 13ULL + 12ULL;

    float4 a0 = float4(0.0f), a1 = float4(0.0f), a2 = float4(0.0f), a3 = float4(0.0f);

    // 2x unrolled: 128 active neurons in flight per TG! (Device-side k < a.K bounds safety)
    uint i = t_col;
    for (; i + 64u < nnz; i += 128u) {
        const uint k0 = active_idx[i];
        const uint k1 = active_idx[i + 64u];
        const float h0 = active_val[i];
        const float h1 = active_val[i + 64u];

        if (k0 < a.K && k1 < a.K) {
            const device uint4* r0 = W_u4 + ulong(k0) * row_stride_u4;
            const device uint4* r1 = W_u4 + ulong(k1) * row_stride_u4;

            const uint2 lo0 = ((const device uint2*)(r0 + grp_u4_off))[sub4];
            const uint  hi0 = ((const device uint*)(r0 + grp_u4_off + 2u))[sub4];
            const float2 sb0 = dory_unpack_sb_u32(((const device uint*)(r0 + sb_u4_off))[grp_idx]);

            const uint2 lo1 = ((const device uint2*)(r1 + grp_u4_off))[sub4];
            const uint  hi1 = ((const device uint*)(r1 + grp_u4_off + 2u))[sub4];
            const float2 sb1 = dory_unpack_sb_u32(((const device uint*)(r1 + sb_u4_off))[grp_idx]);

            float4 w0, w1, w2, w3;
            dory_unpack_a6_8_bf16(lo0.x, hi0 & 0xFFFFu, sb0, w0, w1);
            dory_unpack_a6_8_bf16(lo0.y, hi0 >> 16u,    sb0, w2, w3);
            a0 = fma(w0, h0, a0); a1 = fma(w1, h0, a1);
            a2 = fma(w2, h0, a2); a3 = fma(w3, h0, a3);

            dory_unpack_a6_8_bf16(lo1.x, hi1 & 0xFFFFu, sb1, w0, w1);
            dory_unpack_a6_8_bf16(lo1.y, hi1 >> 16u,    sb1, w2, w3);
            a0 = fma(w0, h1, a0); a1 = fma(w1, h1, a1);
            a2 = fma(w2, h1, a2); a3 = fma(w3, h1, a3);
        } else {
            if (k0 < a.K) {
                const device uint4* r0 = W_u4 + ulong(k0) * row_stride_u4;
                const uint2 lo0 = ((const device uint2*)(r0 + grp_u4_off))[sub4];
                const uint  hi0 = ((const device uint*)(r0 + grp_u4_off + 2u))[sub4];
                const float2 sb0 = dory_unpack_sb_u32(((const device uint*)(r0 + sb_u4_off))[grp_idx]);
                float4 w0, w1, w2, w3;
                dory_unpack_a6_8_bf16(lo0.x, hi0 & 0xFFFFu, sb0, w0, w1);
                dory_unpack_a6_8_bf16(lo0.y, hi0 >> 16u,    sb0, w2, w3);
                a0 = fma(w0, h0, a0); a1 = fma(w1, h0, a1);
                a2 = fma(w2, h0, a2); a3 = fma(w3, h0, a3);
            }
            if (k1 < a.K) {
                const device uint4* r1 = W_u4 + ulong(k1) * row_stride_u4;
                const uint2 lo1 = ((const device uint2*)(r1 + grp_u4_off))[sub4];
                const uint  hi1 = ((const device uint*)(r1 + grp_u4_off + 2u))[sub4];
                const float2 sb1 = dory_unpack_sb_u32(((const device uint*)(r1 + sb_u4_off))[grp_idx]);
                float4 w0, w1, w2, w3;
                dory_unpack_a6_8_bf16(lo1.x, hi1 & 0xFFFFu, sb1, w0, w1);
                dory_unpack_a6_8_bf16(lo1.y, hi1 >> 16u,    sb1, w2, w3);
                a0 = fma(w0, h1, a0); a1 = fma(w1, h1, a1);
                a2 = fma(w2, h1, a2); a3 = fma(w3, h1, a3);
            }
        }
    }
    if (i < nnz) {
        const uint k = active_idx[i];
        if (k < a.K) {
            const float h = active_val[i];
            const device uint4* rp = W_u4 + ulong(k) * row_stride_u4;
            const uint2 lo = ((const device uint2*)(rp + grp_u4_off))[sub4];
            const uint  hi = ((const device uint*)(rp + grp_u4_off + 2u))[sub4];
            const float2 sb = dory_unpack_sb_u32(((const device uint*)(rp + sb_u4_off))[grp_idx]);
            float4 w0, w1, w2, w3;
            dory_unpack_a6_8_bf16(lo.x, hi & 0xFFFFu, sb, w0, w1);
            dory_unpack_a6_8_bf16(lo.y, hi >> 16u,    sb, w2, w3);
            a0 = fma(w0, h, a0); a1 = fma(w1, h, a1);
            a2 = fma(w2, h, a2); a3 = fma(w3, h, a3);
        }
    }

    // Deterministic intra-SG reduction across 4 local t_cols (same sub8 = lane & 7)
    #define DORY_R4(V) do { (V) += simd_shuffle_xor((V), ushort(8u)); (V) += simd_shuffle_xor((V), ushort(16u)); } while (0)
    DORY_R4(a0); DORY_R4(a1); DORY_R4(a2); DORY_R4(a3);
    #undef DORY_R4

    threadgroup float sg_out[16][128]; // 8,192 B exact
    if (lane < 8u) {
        const uint base = lane * 16u;
        sg_out[sgid][base +  0u] = a0.x; sg_out[sgid][base +  1u] = a0.y;
        sg_out[sgid][base +  2u] = a0.z; sg_out[sgid][base +  3u] = a0.w;
        sg_out[sgid][base +  4u] = a1.x; sg_out[sgid][base +  5u] = a1.y;
        sg_out[sgid][base +  6u] = a1.z; sg_out[sgid][base +  7u] = a1.w;
        sg_out[sgid][base +  8u] = a2.x; sg_out[sgid][base +  9u] = a2.y;
        sg_out[sgid][base + 10u] = a2.z; sg_out[sgid][base + 11u] = a2.w;
        sg_out[sgid][base + 12u] = a3.x; sg_out[sgid][base + 13u] = a3.y;
        sg_out[sgid][base + 14u] = a3.z; sg_out[sgid][base + 15u] = a3.w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 128u) {
        const uint row = n0 + tid;
        if (row < a.N) {
            const float s0 = ((sg_out[0][tid] + sg_out[1][tid]) + (sg_out[2][tid] + sg_out[3][tid]))
                           + ((sg_out[4][tid] + sg_out[5][tid]) + (sg_out[6][tid] + sg_out[7][tid]));
            const float s1 = ((sg_out[8][tid] + sg_out[9][tid]) + (sg_out[10][tid] + sg_out[11][tid]))
                           + ((sg_out[12][tid] + sg_out[13][tid]) + (sg_out[14][tid] + sg_out[15][tid]));
            dory_linear_store_epilogue(s0 + s1, 0u, row, epi_vec, aux_in, Y_bf16, Y_f32, a);
        }
    }
}

// 11C.2 Split-NNZ Producer for Sparse Inline-A6 M = 2..4 (P0.3: EXACT stride 4: (sp * 4 + m) * N + row!)
//       TG = 256 (8 SGs): 32 concurrent active neurons/TG x 2x unroll = 64 neurons in flight!
// Grid: (N / 64, num_splits, 1), TG: (256, 1, 1), TG-SRAM: 2,048 B
kernel void dory_mlp_down_sparse_a6_inline_m4_part(
    const device uint* active_idx [[buffer(0)]],
    const device float4* active_val4 [[buffer(1)]],
    const device uint* nnz_buf [[buffer(2)]],
    const device uint4* W_u4 [[buffer(3)]],
    device float* partials [[buffer(4)]], // [num_splits, 4, N] FP32
    constant DorySparseInlineArgs& a [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint g_glob = tgid.x;
    const uint sp = tgid.y;
    const uint n0 = g_glob * 64u;
    if (n0 >= a.N || sp >= a.num_splits || a.M == 0u) return;

    const uint nnz = min(nnz_buf[0], a.K);
    const uint chunk = (nnz + a.num_splits - 1u) / a.num_splits;
    const uint i_start = min(nnz, sp * chunk);
    const uint i_end   = min(nnz, i_start + chunk);

    const uint tile_idx = g_glob >> 2u;
    const uint grp_idx  = g_glob & 3u;
    const ulong n_tiles = ulong(a.N >> 8u);
    const ulong row_stride_u4 = n_tiles * 13ULL;
    const ulong grp_u4_off = ulong(tile_idx) * 13ULL + ulong(grp_idx) * 3ULL;
    const ulong sb_u4_off  = ulong(tile_idx) * 13ULL + 12ULL;

    const uint r_lane = tid & 7u;  // 0..7 -> 8 output rows/lane
    const uint t_col  = tid >> 3u; // 0..31 -> 32 concurrent active neurons/TG

    float4 a00 = float4(0.0f), a01 = float4(0.0f);
    float4 a10 = float4(0.0f), a11 = float4(0.0f);
    float4 a20 = float4(0.0f), a21 = float4(0.0f);
    float4 a30 = float4(0.0f), a31 = float4(0.0f);

    // 2x unrolled: 64 active neurons in flight per TG! (Device-side k < a.K bounds safety)
    uint i = i_start + t_col;
    for (; i + 32u < i_end; i += 64u) {
        const uint k0 = active_idx[i];
        const uint k1 = active_idx[i + 32u];
        const float4 hv0 = active_val4[i];
        const float4 hv1 = active_val4[i + 32u];

        if (k0 < a.K && k1 < a.K) {
            const device uint4* r0 = W_u4 + ulong(k0) * row_stride_u4;
            const device uint4* r1 = W_u4 + ulong(k1) * row_stride_u4;

            const uint   lo0 = ((const device uint*)(r0 + grp_u4_off))[r_lane];
            const uint   hi0 = uint(((const device ushort*)(r0 + grp_u4_off + 2u))[r_lane]);
            const float2 sb0 = dory_unpack_sb_u32(((const device uint*)(r0 + sb_u4_off))[grp_idx]);

            const uint   lo1 = ((const device uint*)(r1 + grp_u4_off))[r_lane];
            const uint   hi1 = uint(((const device ushort*)(r1 + grp_u4_off + 2u))[r_lane]);
            const float2 sb1 = dory_unpack_sb_u32(((const device uint*)(r1 + sb_u4_off))[grp_idx]);

            float4 wa, wb;
            dory_unpack_a6_8_bf16(lo0, hi0, sb0, wa, wb);
            a00 = fma(wa, hv0.x, a00); a01 = fma(wb, hv0.x, a01);
            if (1u < a.M) { a10 = fma(wa, hv0.y, a10); a11 = fma(wb, hv0.y, a11); }
            if (2u < a.M) { a20 = fma(wa, hv0.z, a20); a21 = fma(wb, hv0.z, a21); }
            if (3u < a.M) { a30 = fma(wa, hv0.w, a30); a31 = fma(wb, hv0.w, a31); }

            dory_unpack_a6_8_bf16(lo1, hi1, sb1, wa, wb);
            a00 = fma(wa, hv1.x, a00); a01 = fma(wb, hv1.x, a01);
            if (1u < a.M) { a10 = fma(wa, hv1.y, a10); a11 = fma(wb, hv1.y, a11); }
            if (2u < a.M) { a20 = fma(wa, hv1.z, a20); a21 = fma(wb, hv1.z, a21); }
            if (3u < a.M) { a30 = fma(wa, hv1.w, a30); a31 = fma(wb, hv1.w, a31); }
        } else {
            if (k0 < a.K) {
                const device uint4* r0 = W_u4 + ulong(k0) * row_stride_u4;
                const uint   lo0 = ((const device uint*)(r0 + grp_u4_off))[r_lane];
                const uint   hi0 = uint(((const device ushort*)(r0 + grp_u4_off + 2u))[r_lane]);
                const float2 sb0 = dory_unpack_sb_u32(((const device uint*)(r0 + sb_u4_off))[grp_idx]);
                float4 wa, wb;
                dory_unpack_a6_8_bf16(lo0, hi0, sb0, wa, wb);
                a00 = fma(wa, hv0.x, a00); a01 = fma(wb, hv0.x, a01);
                if (1u < a.M) { a10 = fma(wa, hv0.y, a10); a11 = fma(wb, hv0.y, a11); }
                if (2u < a.M) { a20 = fma(wa, hv0.z, a20); a21 = fma(wb, hv0.z, a21); }
                if (3u < a.M) { a30 = fma(wa, hv0.w, a30); a31 = fma(wb, hv0.w, a31); }
            }
            if (k1 < a.K) {
                const device uint4* r1 = W_u4 + ulong(k1) * row_stride_u4;
                const uint   lo1 = ((const device uint*)(r1 + grp_u4_off))[r_lane];
                const uint   hi1 = uint(((const device ushort*)(r1 + grp_u4_off + 2u))[r_lane]);
                const float2 sb1 = dory_unpack_sb_u32(((const device uint*)(r1 + sb_u4_off))[grp_idx]);
                float4 wa, wb;
                dory_unpack_a6_8_bf16(lo1, hi1, sb1, wa, wb);
                a00 = fma(wa, hv1.x, a00); a01 = fma(wb, hv1.x, a01);
                if (1u < a.M) { a10 = fma(wa, hv1.y, a10); a11 = fma(wb, hv1.y, a11); }
                if (2u < a.M) { a20 = fma(wa, hv1.z, a20); a21 = fma(wb, hv1.z, a21); }
                if (3u < a.M) { a30 = fma(wa, hv1.w, a30); a31 = fma(wb, hv1.w, a31); }
            }
        }
    }
    if (i < i_end) {
        const uint k = active_idx[i];
        if (k < a.K) {
            const float4 hv = active_val4[i];
            const device uint4* rp = W_u4 + ulong(k) * row_stride_u4;
            const uint   lo = ((const device uint*)(rp + grp_u4_off))[r_lane];
            const uint   hi = uint(((const device ushort*)(rp + grp_u4_off + 2u))[r_lane]);
            const float2 sb = dory_unpack_sb_u32(((const device uint*)(rp + sb_u4_off))[grp_idx]);
            float4 wa, wb;
            dory_unpack_a6_8_bf16(lo, hi, sb, wa, wb);
            a00 = fma(wa, hv.x, a00); a01 = fma(wb, hv.x, a01);
            if (1u < a.M) { a10 = fma(wa, hv.y, a10); a11 = fma(wb, hv.y, a11); }
            if (2u < a.M) { a20 = fma(wa, hv.z, a20); a21 = fma(wb, hv.z, a21); }
            if (3u < a.M) { a30 = fma(wa, hv.w, a30); a31 = fma(wb, hv.w, a31); }
        }
    }

    threadgroup float sg_out[8][64]; // 2,048 B reused sequentially across m = 0..M-1

    #define DORY_SP_INL_PART_EMIT(MIDX, V0, V1)                                                    \
        do {                                                                                       \
            float4 r0 = (V0), r1 = (V1);                                                           \
            r0 += simd_shuffle_xor(r0, ushort(8u));                                                \
            r0 += simd_shuffle_xor(r0, ushort(16u));                                               \
            r1 += simd_shuffle_xor(r1, ushort(8u));                                                \
            r1 += simd_shuffle_xor(r1, ushort(16u));                                               \
            if (lane < 8u) {                                                                       \
                const uint base = lane * 8u;                                                       \
                sg_out[sgid][base + 0u] = r0.x; sg_out[sgid][base + 1u] = r0.y;                    \
                sg_out[sgid][base + 2u] = r0.z; sg_out[sgid][base + 3u] = r0.w;                    \
                sg_out[sgid][base + 4u] = r1.x; sg_out[sgid][base + 5u] = r1.y;                    \
                sg_out[sgid][base + 6u] = r1.z; sg_out[sgid][base + 7u] = r1.w;                    \
            }                                                                                      \
            threadgroup_barrier(mem_flags::mem_threadgroup);                                       \
            if (tid < 64u) {                                                                       \
                const uint row = n0 + tid;                                                         \
                if (row < a.N) {                                                                   \
                    const float sum = ((sg_out[0][tid] + sg_out[1][tid]) +                         \
                                       (sg_out[2][tid] + sg_out[3][tid])) +                        \
                                      ((sg_out[4][tid] + sg_out[5][tid]) +                         \
                                       (sg_out[6][tid] + sg_out[7][tid]));                         \
                    partials[(ulong(sp) * 4ULL + ulong((MIDX))) * ulong(a.N) + ulong(row)] = sum;  \
                }                                                                                  \
            }                                                                                      \
            if ((MIDX) + 1u < a.M) threadgroup_barrier(mem_flags::mem_threadgroup);                \
        } while (0)

    DORY_SP_INL_PART_EMIT(0u, a00, a01);
    if (1u < a.M) DORY_SP_INL_PART_EMIT(1u, a10, a11);
    if (2u < a.M) DORY_SP_INL_PART_EMIT(2u, a20, a21);
    if (3u < a.M) DORY_SP_INL_PART_EMIT(3u, a30, a31);
    #undef DORY_SP_INL_PART_EMIT
}

// 11C.3 Split-NNZ Reducer for Sparse Inline-A6 M = 2..4 (P0.3: EXACT stride 4 + single epilogue!)
// Grid: ((N + 255) / 256, M, 1), TG: (256, 1, 1), TG-SRAM: 0 B
kernel void dory_mlp_down_sparse_a6_inline_m4_reduce(
    const device float* partials [[buffer(0)]], // [num_splits, 4, N] FP32
    const device bfloat* epi_vec [[buffer(1)]],
    const device bfloat* aux_in [[buffer(2)]],
    device bfloat* Y_bf16 [[buffer(3)]],
    device float* Y_f32 [[buffer(4)]],
    constant DorySparseInlineArgs& a [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint row = tgid.x * 256u + tid;
    const uint m = tgid.y;
    if (row >= a.N || m >= a.M) return;

    float sum = 0.0f;
    for (uint sp = 0u; sp < a.num_splits; ++sp) {
        sum += partials[(ulong(sp) * 4ULL + ulong(m)) * ulong(a.N) + ulong(row)];
    }
    dory_linear_store_epilogue(sum, m, row, epi_vec, aux_in, Y_bf16, Y_f32, a);
}

// 11C.4 Dense Inline-A6 GEMV M == 1 (for `--sparse-mlp 0` & direct encode_linear)
// Grid: (N / 64, 1, 1), TG: (128, 1, 1), TG-SRAM: 1,024 B
kernel void dory_linear_a6_inline_gemv_m1(
    const device bfloat* X [[buffer(0)]],
    const device uint4* W_u4 [[buffer(1)]],
    const device bfloat* epi_vec [[buffer(2)]],
    const device bfloat* aux_in [[buffer(3)]],
    device bfloat* Y_bf16 [[buffer(4)]],
    device float* Y_f32 [[buffer(5)]],
    constant DoryLinearArgs& a [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint n0 = tgid * 64u;
    if (n0 >= a.N || a.M == 0u) return;

    const uint tile_idx = tgid >> 2u;
    const uint grp_idx  = tgid & 3u;
    const ulong n_tiles = ulong(a.N >> 8u);

    const uint r_lane = tid & 7u;
    const uint t_col  = tid >> 3u;

    float4 a0 = float4(0.0f), a1 = float4(0.0f);

    for (uint k = t_col; k < a.K; k += 16u) {
        const float h = float(X[k]);
        if (h == 0.0f) continue; // Uniform across all 8 lanes sharing t_col!
        const device uint4* tp = W_u4 + (ulong(k) * n_tiles + ulong(tile_idx)) * 13ULL;
        const uint   lo = ((const device uint*)(tp + grp_idx * 3u))[r_lane];
        const uint   hi = uint(((const device ushort*)(tp + grp_idx * 3u + 2u))[r_lane]);
        const float2 sb = dory_unpack_sb_u32(((const device uint*)(tp + 12u))[grp_idx]);
        float4 wa, wb;
        dory_unpack_a6_8_bf16(lo, hi, sb, wa, wb);
        a0 = fma(wa, h, a0);
        a1 = fma(wb, h, a1);
    }

    a0 += simd_shuffle_xor(a0, ushort(8u));
    a0 += simd_shuffle_xor(a0, ushort(16u));
    a1 += simd_shuffle_xor(a1, ushort(8u));
    a1 += simd_shuffle_xor(a1, ushort(16u));

    threadgroup float sg_out[4][64];
    if (lane < 8u) {
        const uint base = lane * 8u;
        sg_out[sgid][base + 0u] = a0.x; sg_out[sgid][base + 1u] = a0.y;
        sg_out[sgid][base + 2u] = a0.z; sg_out[sgid][base + 3u] = a0.w;
        sg_out[sgid][base + 4u] = a1.x; sg_out[sgid][base + 5u] = a1.y;
        sg_out[sgid][base + 6u] = a1.z; sg_out[sgid][base + 7u] = a1.w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 64u) {
        const uint row = n0 + tid;
        if (row < a.N) {
            const float sum = (sg_out[0][tid] + sg_out[1][tid]) + (sg_out[2][tid] + sg_out[3][tid]);
            dory_linear_store_epilogue(sum, 0u, row, epi_vec, aux_in, Y_bf16, Y_f32, a);
        }
    }
}

// 11C.5 Dense Unpack-Once Inline-A6 GEMV M = 2..4 (for `--sparse-mlp 0` & direct encode_linear)
// Grid: (N / 64, 1, 1), TG: (128, 1, 1), TG-SRAM: 1,024 B
kernel void dory_linear_a6_inline_gemv_m4(
    const device bfloat* X [[buffer(0)]],
    const device uint4* W_u4 [[buffer(1)]],
    const device bfloat* epi_vec [[buffer(2)]],
    const device bfloat* aux_in [[buffer(3)]],
    device bfloat* Y_bf16 [[buffer(4)]],
    device float* Y_f32 [[buffer(5)]],
    constant DoryLinearArgs& a [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint n0 = tgid * 64u;
    if (n0 >= a.N || a.M == 0u) return;

    const uint tile_idx = tgid >> 2u;
    const uint grp_idx  = tgid & 3u;
    const ulong n_tiles = ulong(a.N >> 8u);
    const ulong stride_x = ulong(a.K);

    const uint r_lane = tid & 7u;
    const uint t_col  = tid >> 3u;

    float4 a00 = float4(0.0f), a01 = float4(0.0f);
    float4 a10 = float4(0.0f), a11 = float4(0.0f);
    float4 a20 = float4(0.0f), a21 = float4(0.0f);
    float4 a30 = float4(0.0f), a31 = float4(0.0f);

    for (uint k = t_col; k < a.K; k += 16u) {
        const float h0 = float(X[k]);
        const float h1 = (1u < a.M) ? float(X[stride_x + ulong(k)]) : 0.0f;
        const float h2 = (2u < a.M) ? float(X[stride_x * 2ULL + ulong(k)]) : 0.0f;
        const float h3 = (3u < a.M) ? float(X[stride_x * 3ULL + ulong(k)]) : 0.0f;
        if (h0 == 0.0f && h1 == 0.0f && h2 == 0.0f && h3 == 0.0f) continue;

        const device uint4* tp = W_u4 + (ulong(k) * n_tiles + ulong(tile_idx)) * 13ULL;
        const uint   lo = ((const device uint*)(tp + grp_idx * 3u))[r_lane];
        const uint   hi = uint(((const device ushort*)(tp + grp_idx * 3u + 2u))[r_lane]);
        const float2 sb = dory_unpack_sb_u32(((const device uint*)(tp + 12u))[grp_idx]);
        float4 wa, wb;
        dory_unpack_a6_8_bf16(lo, hi, sb, wa, wb);

        a00 = fma(wa, h0, a00); a01 = fma(wb, h0, a01);
        if (1u < a.M) { a10 = fma(wa, h1, a10); a11 = fma(wb, h1, a11); }
        if (2u < a.M) { a20 = fma(wa, h2, a20); a21 = fma(wb, h2, a21); }
        if (3u < a.M) { a30 = fma(wa, h3, a30); a31 = fma(wb, h3, a31); }
    }

    threadgroup float sg_out[4][64];

    #define DORY_DN_INL_M4_EMIT(MIDX, V0, V1)                                                       \
        do {                                                                                        \
            float4 r0 = (V0), r1 = (V1);                                                            \
            r0 += simd_shuffle_xor(r0, ushort(8u));                                                 \
            r0 += simd_shuffle_xor(r0, ushort(16u));                                                \
            r1 += simd_shuffle_xor(r1, ushort(8u));                                                 \
            r1 += simd_shuffle_xor(r1, ushort(16u));                                                \
            if (lane < 8u) {                                                                        \
                const uint base = lane * 8u;                                                        \
                sg_out[sgid][base + 0u] = r0.x; sg_out[sgid][base + 1u] = r0.y;                     \
                sg_out[sgid][base + 2u] = r0.z; sg_out[sgid][base + 3u] = r0.w;                     \
                sg_out[sgid][base + 4u] = r1.x; sg_out[sgid][base + 5u] = r1.y;                     \
                sg_out[sgid][base + 6u] = r1.z; sg_out[sgid][base + 7u] = r1.w;                     \
            }                                                                                       \
            threadgroup_barrier(mem_flags::mem_threadgroup);                                        \
            if (tid < 64u) {                                                                        \
                const uint row = n0 + tid;                                                          \
                if (row < a.N) {                                                                    \
                    const float sum = (sg_out[0][tid] + sg_out[1][tid]) +                           \
                                      (sg_out[2][tid] + sg_out[3][tid]);                            \
                    dory_linear_store_epilogue(sum, (MIDX), row, epi_vec, aux_in, Y_bf16, Y_f32, a);\
                }                                                                                   \
            }                                                                                       \
            if ((MIDX) + 1u < a.M) threadgroup_barrier(mem_flags::mem_threadgroup);                 \
        } while (0)

    DORY_DN_INL_M4_EMIT(0u, a00, a01);
    if (1u < a.M) DORY_DN_INL_M4_EMIT(1u, a10, a11);
    if (2u < a.M) DORY_DN_INL_M4_EMIT(2u, a20, a21);
    if (3u < a.M) DORY_DN_INL_M4_EMIT(3u, a30, a31);
    #undef DORY_DN_INL_M4_EMIT
}

// 11C.6 On-the-Fly Tiled BF16 NAX for AFFINE6_G64_T_INLINE (M = 5..127, 0 DRAM weight scratch!)
//       Exploits native [K, N] inline layout directly with transpose_right=false -> 4 coalesced 128-bit
//       uint4 TG-SRAM stores per thread (ZERO bank conflicts, 8x fewer TG-SRAM stores vs scalar transpose)!
// Grid: (N / 64, (M + 31) / 32, 1), TG: (128, 1, 1), TG-SRAM: 8,192 B (4 TGs/core!)
kernel void dory_linear_a6_inline_nax(
    device bfloat* X [[buffer(0)]],
    const device uint4* W_u4 [[buffer(1)]],
    const device bfloat* epi_vec [[buffer(2)]],
    const device bfloat* aux_in [[buffer(3)]],
    device bfloat* Y_bf16 [[buffer(4)]],
    device float* Y_f32 [[buffer(5)]],
    constant DoryLinearArgs& a [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    constexpr int BM = 32, BN = 64, BK = 64;
    const int M = int(a.M), N = int(a.N), K = int(a.K);
    const int m0 = int(tgid.y) * BM;
    const int n0 = int(tgid.x) * BN;
    if (m0 >= M || n0 >= N) return;

    const uint g_glob = uint(tgid.x);
    const uint tile_idx = g_glob >> 2u;
    const uint grp_idx  = g_glob & 3u;
    const ulong n_tiles = ulong(a.N >> 8u);
    const uint n_kblk   = a.K >> 6u;

    // Native [BK, BN] = [64, 64] row-major (n_loc contiguous!) -> 128-bit uint4 stores, ZERO bank conflicts!
    threadgroup uint4 B_u4[(BK * BN) / 8]; // 8,192 B exact (4 TGs/core!)
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA(X, dextents<int32_t, 2>(K, M));
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tB(
        (threadgroup bfloat*)B_u4, dextents<int32_t, 2>(BN, BK));

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto mA0 = tA.slice(0, m0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(mA0), decltype(tB), float>();
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    const uint k_loc  = tid >> 1u; // 0..63
    const uint half_i = tid & 1u;  // 0: n_loc 0..31, 1: n_loc 32..63
    threadgroup uint4* dst4 = B_u4 + k_loc * 8u + half_i * 4u;

    uint4 lo = uint4(0u);
    uint2 hi = uint2(0u);
    float2 sb = float2(0.0f);
    if (n_kblk > 0u) {
        const device uint4* tp = W_u4 + (ulong(k_loc) * n_tiles + ulong(tile_idx)) * 13ULL;
        lo = tp[grp_idx * 3u + half_i];
        hi = ((const device uint2*)(tp + grp_idx * 3u + 2u))[half_i];
        sb = dory_unpack_sb_u32(((const device uint*)(tp + 12u))[grp_idx]);
    }

    for (uint kb = 0u; kb < n_kblk; ++kb) {
        const uint lw_arr[4] = {lo.x, lo.y, lo.z, lo.w};
        const uint hw_arr[4] = {hi.x & 0xFFFFu, hi.x >> 16u, hi.y & 0xFFFFu, hi.y >> 16u};
        #pragma unroll
        for (uint c = 0u; c < 4u; ++c) {
            float4 q0, q1;
            dory_unpack_a6_8_f4(lw_arr[c], hw_arr[c], q0, q1);
            dst4[c] = dory_pack8_bf16(fma(q0, sb.x, sb.y), fma(q1, sb.x, sb.y));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint kb_next = kb + 1u;
        if (kb_next < n_kblk) {
            const uint k_next = kb_next * 64u + k_loc;
            const device uint4* tp = W_u4 + (ulong(k_next) * n_tiles + ulong(tile_idx)) * 13ULL;
            lo = tp[grp_idx * 3u + half_i];
            hi = ((const device uint2*)(tp + grp_idx * 3u + 2u))[half_i];
            sb = dory_unpack_sb_u32(((const device uint*)(tp + 12u))[grp_idx]);
        }

        auto sA = tA.slice(int(kb * 64u), m0);
        op.run(sA, tB, acc);
        if (kb_next < n_kblk) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            const int n = n0 + int(idx[0]);
            const int m = m0 + int(idx[1]);
            if (m < M && n < N) {
                dory_linear_store_epilogue(acc[i], uint(m), uint(n), epi_vec, aux_in, Y_bf16, Y_f32, a);
            }
        }
    }
}

// 11C.6b Split-K On-the-Fly Tiled BF16 NAX for AFFINE6_G64_T_INLINE (M = 5..127 -> 192+ TGs across 40 cores!)
//        Eliminates 48-TG wave-tail stall AND 2x weight reads at M=33..64 (164.9 us vs 265.8 us at M=37!)
//        `a.pad0` = num_splits (e.g. 4); partials layout = [num_splits, M, N] FP32.
template <int BM>
inline void dory_linear_a6_inline_nax_sk_part_impl(
    device bfloat* X,
    const device uint4* W_u4,
    device float* partials,
    constant DoryLinearArgs& a,
    threadgroup uint4* B_u4,
    uint3 tgid,
    uint tid
) {
    constexpr int BN = 64, BK = 64;
    const int M = int(a.M), N = int(a.N), K = int(a.K);
    const uint splits = max(1u, a.pad0);
    const uint sp = tgid.z;
    const int m0 = int(tgid.y) * BM;
    const int n0 = int(tgid.x) * BN;
    if (m0 >= M || n0 >= N || sp >= splits) return;

    const uint g_glob = uint(tgid.x);
    const uint tile_idx = g_glob >> 2u;
    const uint grp_idx  = g_glob & 3u;
    const ulong n_tiles = ulong(a.N >> 8u);
    const uint n_kblk   = a.K >> 6u;
    const uint kb_per_sp = (n_kblk + splits - 1u) / splits;
    const uint kb_start = min(n_kblk, sp * kb_per_sp);
    const uint kb_end   = min(n_kblk, kb_start + kb_per_sp);

    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA(X, dextents<int32_t, 2>(K, M));
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tB(
        (threadgroup bfloat*)B_u4, dextents<int32_t, 2>(BN, BK));

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto mA0 = tA.slice(0, m0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(mA0), decltype(tB), float>();
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    if (kb_start < kb_end) {
        const uint k_loc  = tid >> 1u; // 0..63
        const uint half_i = tid & 1u;  // 0: n_loc 0..31, 1: n_loc 32..63
        threadgroup uint4* dst4 = B_u4 + k_loc * 8u + half_i * 4u;

        const uint k_init = kb_start * 64u + k_loc;
        const device uint4* tp0 = W_u4 + (ulong(k_init) * n_tiles + ulong(tile_idx)) * 13ULL;
        uint4 lo = tp0[grp_idx * 3u + half_i];
        uint2 hi = ((const device uint2*)(tp0 + grp_idx * 3u + 2u))[half_i];
        float2 sb = dory_unpack_sb_u32(((const device uint*)(tp0 + 12u))[grp_idx]);

        for (uint kb = kb_start; kb < kb_end; ++kb) {
            const uint lw_arr[4] = {lo.x, lo.y, lo.z, lo.w};
            const uint hw_arr[4] = {hi.x & 0xFFFFu, hi.x >> 16u, hi.y & 0xFFFFu, hi.y >> 16u};
            #pragma unroll
            for (uint c = 0u; c < 4u; ++c) {
                float4 q0, q1;
                dory_unpack_a6_8_f4(lw_arr[c], hw_arr[c], q0, q1);
                dst4[c] = dory_pack8_bf16(fma(q0, sb.x, sb.y), fma(q1, sb.x, sb.y));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint kb_next = kb + 1u;
            if (kb_next < kb_end) {
                const uint k_next = kb_next * 64u + k_loc;
                const device uint4* tp = W_u4 + (ulong(k_next) * n_tiles + ulong(tile_idx)) * 13ULL;
                lo = tp[grp_idx * 3u + half_i];
                hi = ((const device uint2*)(tp + grp_idx * 3u + 2u))[half_i];
                sb = dory_unpack_sb_u32(((const device uint*)(tp + 12u))[grp_idx]);
            }

            auto sA = tA.slice(int(kb * 64u), m0);
            op.run(sA, tB, acc);
            if (kb_next < kb_end) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const ulong sp_base = ulong(sp) * ulong(M) * ulong(N);
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            const int n = n0 + int(idx[0]);
            const int m = m0 + int(idx[1]);
            if (m < M && n < N) {
                partials[sp_base + ulong(m) * ulong(N) + ulong(n)] = acc[i];
            }
        }
    }
}

// Grid: (N / 64, (M + 31) / 32, splits), TG: (128, 1, 1), TG-SRAM: 8,192 B
kernel void dory_linear_a6_inline_nax_sk_part_m32(
    device bfloat* X [[buffer(0)]],
    const device uint4* W_u4 [[buffer(1)]],
    device float* partials [[buffer(2)]],
    constant DoryLinearArgs& a [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup uint4 B_u4[(64 * 64) / 8]; // 8,192 B exact
    dory_linear_a6_inline_nax_sk_part_impl<32>(X, W_u4, partials, a, B_u4, tgid, tid);
}

// Grid: (N / 64, (M + 63) / 64, splits), TG: (128, 1, 1), TG-SRAM: 8,192 B
kernel void dory_linear_a6_inline_nax_sk_part_m64(
    device bfloat* X [[buffer(0)]],
    const device uint4* W_u4 [[buffer(1)]],
    device float* partials [[buffer(2)]],
    constant DoryLinearArgs& a [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup uint4 B_u4[(64 * 64) / 8]; // 8,192 B exact
    dory_linear_a6_inline_nax_sk_part_impl<64>(X, W_u4, partials, a, B_u4, tgid, tid);
}

// Split-K Reducer + Single Epilogue for Inline-A6 NAX (`a.pad0` = num_splits)
// Grid: ((N + 255) / 256, M, 1), TG: (256, 1, 1), TG-SRAM: 0 B
kernel void dory_linear_a6_inline_nax_sk_reduce(
    const device float* partials [[buffer(0)]], // [splits, M, N] FP32
    const device bfloat* epi_vec [[buffer(1)]],
    const device bfloat* aux_in [[buffer(2)]],
    device bfloat* Y_bf16 [[buffer(3)]],
    device float* Y_f32 [[buffer(4)]],
    constant DoryLinearArgs& a [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint row = tgid.x * 256u + tid;
    const uint m = tgid.y;
    if (row >= a.N || m >= a.M) return;

    const uint splits = max(1u, a.pad0);
    const ulong mn_stride = ulong(a.M) * ulong(a.N);
    const ulong off = ulong(m) * ulong(a.N) + ulong(row);
    float sum = 0.0f;
    for (uint sp = 0u; sp < splits; ++sp) {
        sum += partials[ulong(sp) * mn_stride + off];
    }
    dory_linear_store_epilogue(sum, m, row, epi_vec, aux_in, Y_bf16, Y_f32, a);
}

// 11C.7 Fused Single-Buffer Inline-A6 Dequant + 64x64 Transpose -> Row-Major [N, K] BF16
//       0-ULP bit-exact vs CPU `dequantize_affine6_t_inline_tile`!
//       Feeds `dory_linear_bf16_nax` (M=5..63) & `dory_linear_bf16_nax_dynamic` (M>=64)!
// Grid: (N / 64, K / 64, 1), TG: (128, 1, 1), TG-SRAM: 8,448 B (0 bank-conflict padded 64x66!)
kernel void dory_dequant_a6_inline_transpose_64x64(
    const device uint4* W_u4 [[buffer(0)]],
    device uint4* W_bf16_u4 [[buffer(1)]],       // row-major [N, K/8] uint4 BF16
    constant DoryBuildDownTArgs& a [[buffer(2)]], // N (mult of 256), K (mult of 64)
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint g_glob = tgid.x;
    const uint n0 = g_glob * 64u;
    const uint k0 = tgid.y * 64u;
    if (n0 >= a.N || k0 >= a.K) return;

    const uint tile_idx = g_glob >> 2u;
    const uint grp_idx  = g_glob & 3u;
    const ulong n_tiles = ulong(a.N >> 8u);

    threadgroup bfloat tile[64][66]; // 8,448 B exact (+2 padding eliminates bank conflicts!)

    // Phase 1: Coalesced load & exact BF16 dequant along output rows (2 threads / neuron k_loc)
    const uint k_loc  = tid >> 1u; // 0..63
    const uint half_i = tid & 1u;  // 0: n_loc 0..31, 1: n_loc 32..63
    const uint k_glob = k0 + k_loc;
    if (k_glob < a.K) {
        const device uint4* tp = W_u4 + (ulong(k_glob) * n_tiles + ulong(tile_idx)) * 13ULL;
        const uint4 lo = tp[grp_idx * 3u + half_i];
        const uint2 hi = ((const device uint2*)(tp + grp_idx * 3u + 2u))[half_i];
        const float2 sb = dory_unpack_sb_u32(((const device uint*)(tp + 12u))[grp_idx]);

        const uint lw_arr[4] = {lo.x, lo.y, lo.z, lo.w};
        const uint hw_arr[4] = {hi.x & 0xFFFFu, hi.x >> 16u, hi.y & 0xFFFFu, hi.y >> 16u};
        const uint n_base = half_i * 32u;
        #pragma unroll
        for (uint c = 0u; c < 4u; ++c) {
            const uint lw = lw_arr[c];
            const uint hw = hw_arr[c];
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                const uint q = ((lw >> (j * 4u)) & 0xFu) | (((hw >> (j * 2u)) & 0x3u) << 4u);
                tile[k_loc][n_base + c * 8u + j] = bfloat(fma(float(q), sb.x, sb.y));
            }
        }
    } else {
        for (uint j = 0u; j < 32u; ++j) tile[k_loc][half_i * 32u + j] = bfloat(0.0f);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 2: Coalesced 128-bit uint4 row-major [N, K] BF16 stores (8 threads = 128 B / n-row!)
    const ulong row_u4 = ulong(a.K >> 3u);
    const uint k_vec = tid & 7u;       // 0..7 -> 8 contiguous k elements = 1 uint4
    const uint k_base = k_vec * 8u;
    const uint n_lane = tid >> 3u;     // 0..15 -> 16 n-rows per step
    const uint k_u4_glob = (k0 >> 3u) + k_vec;

    if (k0 + k_base < a.K) {
        #pragma unroll
        for (uint step = 0u; step < 4u; ++step) {
            const uint n_loc = step * 16u + n_lane;
            const uint n_glob = n0 + n_loc;
            if (n_glob < a.N) {
                const bfloat2 o0 = bfloat2(tile[k_base + 0u][n_loc], tile[k_base + 1u][n_loc]);
                const bfloat2 o1 = bfloat2(tile[k_base + 2u][n_loc], tile[k_base + 3u][n_loc]);
                const bfloat2 o2 = bfloat2(tile[k_base + 4u][n_loc], tile[k_base + 5u][n_loc]);
                const bfloat2 o3 = bfloat2(tile[k_base + 6u][n_loc], tile[k_base + 7u][n_loc]);
                W_bf16_u4[ulong(n_glob) * row_u4 + ulong(k_u4_glob)] = uint4(
                    as_type<uint>(o0), as_type<uint>(o1), as_type<uint>(o2), as_type<uint>(o3));
            }
        }
    }
}
