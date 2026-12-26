#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "common.metal"

using namespace metal;
using namespace mpp::tensor_ops;

// ============================================================================
// HeavyMetal Engine 8 — Mistral 5 Nano (`NemoChonk-Nano-95B-A7B`) Metal 4.1 Suite
// Target: Apple M5 Max (40 cores, 574.8 GB/s DRAM, 32 KiB TG-SRAM, NAX 64 TF)
//
// Architecture Constants:
//   D = 3072, num_streams = 3, max_forget = 0.1, rms_eps = 1e-5, V = 262144
//   GDP (32 blocks):  n_heads = 24, d_k = 128, d_v = 64, H = 3 (HEAD-MAJOR [24, 3, d]!),
//                     conv_k = 4, conv_dim = 16896 ([Q(3072)|K(9216)|V(4608)]),
//                     wqkv_gate = 18432 ([Q|K|V|Gate(1536)]), w_decay_beta = 96 ([decay(24)|beta(72)]),
//                     S [24, 64, 128] FP32, conv_state [16896, 3] BF16,
//                     o_norm = RMSNormGated(norm_before_gate=False, silu, group_size=64, eps=1e-5)
//   DSA (8+1 blocks): H_q = 16, H_kv = 1, head_dim = 256, NoPE, scale = 1/16 = 0.0625, topk = 2048;
//                     Lightning Indexer: H_idx = 4, d_idx = 128, LayerNorm(1e-6),
//                     weights_scale = 128^-0.5 * 4^-0.5 = 0.044194173824159216;
//                     KV Cache Formats: BF16 (64 KiB/page), Q8_0_G64 (33,792 B/page),
//                                       Trellis-KV 4-bit L=12 128-state (16,896 B/page)
//   DenseFFN (4L):    hidden_dim = 12288, clamped_relu2(16.0) FP32->BF16 (`mlp.py`)
//   Shortcut MoE (28+1L): E = 512, top_k = 10, routed_scale = 3.16, latent_dim = 768,
//                     expert_hidden = 4096, shared_hidden = 4096, NORMALIZED_SIGMOID + score-space bias,
//                     native MXFP4_G32 w1 + bit-exact transposed MXFP4_G32_T sparse w2,
//                     routed clamped_relu2(16.0) BF16-before-relu^2 (`moe.py`, 86.85% zeros)
//   MTP (1L, d=1..3): mtp_norm_e(e) | mtp_norm_h(h) -> [6144] -> mtp_linear -> DSA + Shortcut MoE
//   Pixtral Vision:   30L BF16, patch 14x14 (588), D=2048, 16H x 128D, 2D interleaved RoPE theta=10000,
//                     SwiGLU 6144, channel-major F.unfold 2x2 patch_merger [D, 4], GELU(tanh) adapter
// ============================================================================

constant float kNcLog2E            = 1.44269504088896340736f;
constant float kNcFixInv2p32       = 2.32830643653869628906e-10f; // 2^-32 exact
constant float kNcInvSqrt128       = 0.08838834764831845f;        // 1 / sqrt(128)
constant float kNcClampScale       = 16.0f;
constant float kNcInvClampScale    = 0.0625f;

// Paged KV cache geometry (page_size = 64 tokens, H_kv = 1, head_dim = 256)
constant ulong kNcKvBf16PlaneEl    = 32768ULL; // 2 * 64 * 256 bfloats = 65,536 B
constant ulong kNcKvQ8PlaneBytes   = 33792ULL; // 32,768 B int8 + 1,024 B half scales (264 B/vec)
constant ulong kNcKvQ8ScaleOff     = 32768ULL;
constant uint  kNcTkvVecU32        = 33u;      // 1 u32 header + 32 u32 payload = 132 B/vec
constant ulong kNcKvTkvPlaneU32    = 4224ULL;  // 2 * 64 * 33 u32 = 16,896 B/page
constant ulong kNcIdxPageBytes     = 8448ULL;  // 64 * 128 B data + 64 * 4 B fp32 scale = 132 B/tok
constant ulong kNcIdxScaleOff      = 8192ULL;

// Exact 32-entry 5-bit Gaussian Lloyd-Max codebook (`lm5_v1`, verbatim from hm::kLm5Codebook[32])
constant float kNcLm5Codebook[32] = {
    -3.260731936f, -2.691118956f, -2.317738771f, -2.028727770f,
    -1.787232518f, -1.576227427f, -1.386339664f, -1.211803675f,
    -1.048782706f, -0.894564569f, -0.747135222f, -0.604933202f,
    -0.466699183f, -0.331378073f, -0.198051676f, -0.065889612f,
    +0.065889612f, +0.198051676f, +0.331378073f, +0.466699183f,
    +0.604933202f, +0.747135222f, +0.894564569f, +1.048782706f,
    +1.211803675f, +1.386339664f, +1.576227427f, +1.787232518f,
    +2.028727770f, +2.317738771f, +2.691118956f, +3.260731936f,
};

// Exact 16-entry OCP MXFP4 E2M1 constant-cache LUT (64 B in constant cache -> 0 TG-SRAM, 0 bank conflicts!)
constant float kNcE2m1F32[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
   -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

// Exact deterministic 256-bit Trellis-KV SHA-256 IV sign mask (bit-exact with trellis_kv.metal)
constant uint kNcTkvSignMask[8] = {
    0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
    0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
};

// Linear epilogue modes (must match hm::NcLinearEpilogue in nemochonk_kernels.hpp; 0u = None)
constant uint NC_EPI_BIAS_ADD         = 1u;
constant uint NC_EPI_RES_ADD          = 2u;
constant uint NC_EPI_CLAMPED_RELU2    = 3u; // mlp.py: bf16(relu(16*tanh(bf16(sum)/16))^2)
constant uint NC_EPI_GELU_TANH        = 4u; // pixtral adapter: bf16(gelu_tanh(sum))

// ----------------------------------------------------------------------------
// Shared Inline Math, RHT-128, FWHT-256 & Quantization Helpers
// ----------------------------------------------------------------------------
static inline __attribute__((always_inline)) float nc_bf16_round_f32(float f) {
    return float(bfloat(f));
}

static inline __attribute__((always_inline)) float nc_sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

static inline __attribute__((always_inline)) float nc_silu(float x) {
    return x / (1.0f + exp(-x));
}

static inline __attribute__((always_inline)) float nc_softplus(float x) {
    return (x > 20.0f) ? x : log(1.0f + exp(x));
}

static inline __attribute__((always_inline)) float nc_gelu_tanh(float x) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    const float inner = kSqrt2OverPi * fma(0.044715f, x * x * x, x);
    return 0.5f * x * (1.0f + tanh(clamp(inner, -15.0f, 15.0f)));
}

// Exact mlp.py clamped_relu2(16.0) (DenseFFN & Shared): FP32 relu(16*tanh(x/16))^2 -> BF16
// Early branch skips tanh() on ~72.1% negative neurons (100% mathematically identical!)
static inline __attribute__((always_inline)) float nc_clamped_relu2_mlp_f32(float x, float clamp_scale, float inv_scale) {
    if (x <= 0.0f) return 0.0f;
    const float c = clamp_scale * tanh(fmin(x * inv_scale, 20.0f));
    return c * c;
}

// Exact moe.py clamped_relu2(16.0) (Routed Experts): casts 16*tanh(x/16) to BF16 BEFORE relu().square()!
// Early branch skips tanh() on ~86.85% negative neurons (100% bit-exact!)
static inline __attribute__((always_inline)) float nc_clamped_relu2_moe_f32(float x_bf16, float clamp_scale, float inv_scale) {
    if (x_bf16 <= 0.0f) return 0.0f;
    const float c = float(bfloat(clamp_scale * tanh(fmin(x_bf16 * inv_scale, 20.0f))));
    return (c > 0.0f) ? float(bfloat(c * c)) : 0.0f;
}

// Native OCP E8M0 scale -> FP32 (exact power-of-two 2^(e-127) for 1..254, 2^-127 for 0 matching float8_e8m0fnu!)
static inline __attribute__((always_inline)) float nc_e8m0_to_f32(uint e8m0) {
    return select(as_type<float>(e8m0 << 23u), as_type<float>(0x00400000u), e8m0 == 0u);
}

static inline __attribute__((always_inline)) float2 nc_unpack_sb_u32(uint packed) {
    return float2(as_type<float>((packed & 0xFFFFu) << 16u),
                  as_type<float>(packed & 0xFFFF0000u));
}

static inline __attribute__((always_inline)) uint4 nc_pack8_bf16(float4 a, float4 b) {
    return uint4(
        as_type<uint>(bfloat2(bfloat(a.x), bfloat(a.y))),
        as_type<uint>(bfloat2(bfloat(a.z), bfloat(a.w))),
        as_type<uint>(bfloat2(bfloat(b.x), bfloat(b.y))),
        as_type<uint>(bfloat2(bfloat(b.z), bfloat(b.w)))
    );
}

static inline __attribute__((always_inline)) float nc_sum_sq_u4(uint4 v) {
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

static inline __attribute__((always_inline)) uint4 nc_rmsnorm_apply_u4(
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

static inline __attribute__((always_inline)) float nc_dot_bf16_8(uint4 xv, uint4 wv) {
    const bfloat2 x0 = as_type<bfloat2>(xv.x), x1 = as_type<bfloat2>(xv.y);
    const bfloat2 x2 = as_type<bfloat2>(xv.z), x3 = as_type<bfloat2>(xv.w);
    const bfloat2 w0 = as_type<bfloat2>(wv.x), w1 = as_type<bfloat2>(wv.y);
    const bfloat2 w2 = as_type<bfloat2>(wv.z), w3 = as_type<bfloat2>(wv.w);
    const float4 xf0 = float4(float(x0.x), float(x0.y), float(x1.x), float(x1.y));
    const float4 xf1 = float4(float(x2.x), float(x2.y), float(x3.x), float(x3.y));
    const float4 wf0 = float4(float(w0.x), float(w0.y), float(w1.x), float(w1.y));
    const float4 wf1 = float4(float(w2.x), float(w2.y), float(w3.x), float(w3.y));
    return dot(xf0, wf0) + dot(xf1, wf1);
}

static inline __attribute__((always_inline)) void nc_unpack_bf16_16(
    uint4 a, uint4 b,
    thread float4& f0, thread float4& f1, thread float4& f2, thread float4& f3
) {
    const bfloat2 a0 = as_type<bfloat2>(a.x), a1 = as_type<bfloat2>(a.y);
    const bfloat2 a2 = as_type<bfloat2>(a.z), a3 = as_type<bfloat2>(a.w);
    const bfloat2 b0 = as_type<bfloat2>(b.x), b1 = as_type<bfloat2>(b.y);
    const bfloat2 b2 = as_type<bfloat2>(b.z), b3 = as_type<bfloat2>(b.w);
    f0 = float4(float(a0.x), float(a0.y), float(a1.x), float(a1.y));
    f1 = float4(float(a2.x), float(a2.y), float(a3.x), float(a3.y));
    f2 = float4(float(b0.x), float(b0.y), float(b1.x), float(b1.y));
    f3 = float4(float(b2.x), float(b2.y), float(b3.x), float(b3.y));
}

static inline __attribute__((always_inline)) float nc_sum_f4x4(
    float4 a, float4 b, float4 c, float4 d
) {
    const float4 s = (a + b) + (c + d);
    return (s.x + s.y) + (s.z + s.w);
}

static inline __attribute__((always_inline)) ulong nc_f32_to_fix32(float neg_g) {
    const float c = clamp(neg_g, 0.0f, 104.0f);
    const float ip = floor(c);
    const float fp = c - ip;
    return (ulong(uint(ip)) << 32u) + ulong(rint(fp * 4294967296.0f));
}

static inline __attribute__((always_inline)) float nc_fix32_exp_neg(ulong diff_fix) {
    const float d = float(diff_fix >> 32u) + float(uint(diff_fix & 0xFFFFFFFFu)) * kNcFixInv2p32;
    return (d >= 104.0f) ? 0.0f : exp(-d);
}

// Deterministic per-column +-1 sign matching hm::rht_sign(seed, k) bit-for-bit (`hm_rht_sign_v1`)
static inline __attribute__((always_inline)) float nc_rht_sign(uint seed, uint k) {
    uint h = (seed ^ (k * 0x9E3779B9u)) * 0x85EBCA6Bu;
    h = (h ^ (h >> 13u)) * 0xC2B2AE35u;
    return ((h ^ (h >> 16u)) & 1u) ? 1.0f : -1.0f;
}

// 16-lane exact normalized FWHT-128 over 1 uint4 (8 BF16 elements/lane, 2 blocks / 32-lane SG)
static inline __attribute__((always_inline)) uint4 nc_fwht128_u4(
    uint4 xv, uint seed, uint k_base, uint sub
) {
    const bfloat2 b0 = as_type<bfloat2>(xv.x), b1 = as_type<bfloat2>(xv.y);
    const bfloat2 b2 = as_type<bfloat2>(xv.z), b3 = as_type<bfloat2>(xv.w);

    const float v0 = float(b0.x) * nc_rht_sign(seed, k_base + 0u);
    const float v1 = float(b0.y) * nc_rht_sign(seed, k_base + 1u);
    const float v2 = float(b1.x) * nc_rht_sign(seed, k_base + 2u);
    const float v3 = float(b1.y) * nc_rht_sign(seed, k_base + 3u);
    const float v4 = float(b2.x) * nc_rht_sign(seed, k_base + 4u);
    const float v5 = float(b2.y) * nc_rht_sign(seed, k_base + 5u);
    const float v6 = float(b3.x) * nc_rht_sign(seed, k_base + 6u);
    const float v7 = float(b3.y) * nc_rht_sign(seed, k_base + 7u);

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

    #pragma unroll
    for (uint s = 1u; s <= 8u; s <<= 1u) {
        const float4 p_lo = simd_shuffle_xor(lo, ushort(s));
        const float4 p_hi = simd_shuffle_xor(hi, ushort(s));
        const bool upper = ((sub & s) != 0u);
        lo = upper ? (p_lo - lo) : (lo + p_lo);
        hi = upper ? (p_hi - hi) : (hi + p_hi);
    }

    lo *= kNcInvSqrt128;
    hi *= kNcInvSqrt128;
    return nc_pack8_bf16(lo, hi);
}

// 32-lane exact normalized FWHT-128 over float4 (4 BF16-rounded elements/lane, 0-ULP bit-exact!)
static inline __attribute__((always_inline)) uint2 nc_fwht128_f4_32lane(
    float4 fn, uint seed, uint k_base, uint lane
) {
    float4 v = float4(bfloat4(fn));
    v.x *= nc_rht_sign(seed, k_base + 0u);
    v.y *= nc_rht_sign(seed, k_base + 1u);
    v.z *= nc_rht_sign(seed, k_base + 2u);
    v.w *= nc_rht_sign(seed, k_base + 3u);

    const float a0 = v.x + v.y, a1 = v.x - v.y;
    const float a2 = v.z + v.w, a3 = v.z - v.w;
    v = float4(a0 + a2, a1 + a3, a0 - a2, a1 - a3);

    #pragma unroll
    for (uint s = 1u; s <= 16u; s <<= 1u) {
        const float4 p = simd_shuffle_xor(v, ushort(s));
        const bool upper = ((lane & s) != 0u);
        v = upper ? (p - v) : (v + p);
    }

    v *= kNcInvSqrt128;
    return uint2(
        as_type<uint>(bfloat2(bfloat(v.x), bfloat(v.y))),
        as_type<uint>(bfloat2(bfloat(v.z), bfloat(v.w)))
    );
}

// Pure-ALU half2 OCP E2M1 decode for 8 nibbles in uint32 `w` -> two float4s scaled by 2^-14 (ZERO LUT / ZERO memory!)
// Every nibble nib=[s:1][e:2][m:1] maps bit-exact to half ((nib&8)<<12)|((nib&7)<<9) = e2m1(nib) * 2^-14 (incl. 0.5 subnormal!)
static inline __attribute__((always_inline)) void nc_e2m1_u32_f4x2_scaled(
    uint w, thread float4& lo, thread float4& hi
) {
    const float2 f04 = float2(as_type<half2>(((w & 0x00080008u) << 12u) | ((w & 0x00070007u) << 9u)));
    const float2 f15 = float2(as_type<half2>(((w & 0x00800080u) <<  8u) | ((w & 0x00700070u) << 5u)));
    const float2 f26 = float2(as_type<half2>(((w & 0x08000800u) <<  4u) | ((w & 0x07000700u) << 1u)));
    const float2 f37 = float2(as_type<half2>(((w & 0x80008000u)       ) | ((w & 0x70007000u) >> 3u)));
    lo = float4(f04.x, f15.x, f26.x, f37.x);
    hi = float4(f04.y, f15.y, f26.y, f37.y);
}

// Constant-cache OCP E2M1 4-bit FP decode -> exact FP32 (for standalone u16 callers)
static inline __attribute__((always_inline)) float4 nc_e2m1_u16_f4(uint u16) {
    return float4(kNcE2m1F32[u16 & 0xFu], kNcE2m1F32[(u16 >> 4u) & 0xFu],
                  kNcE2m1F32[(u16 >> 8u) & 0xFu], kNcE2m1F32[(u16 >> 12u) & 0xFu]);
}

// Pure-ALU Dot 32 OCP E2M1 weights (1 uint4 = 16 bytes) against 32 FP32 activations (8 float4s) — ZERO LUT, ZERO bank conflicts!
static inline __attribute__((always_inline)) float nc_mxfp4_dot32_alu(
    uint4 qw, const threadgroup float4* xp
) {
    float4 w0, w1, w2, w3, w4, w5, w6, w7;
    nc_e2m1_u32_f4x2_scaled(qw.x, w0, w1);
    nc_e2m1_u32_f4x2_scaled(qw.y, w2, w3);
    nc_e2m1_u32_f4x2_scaled(qw.z, w4, w5);
    nc_e2m1_u32_f4x2_scaled(qw.w, w6, w7);
    const float s = ((dot(xp[0], w0) + dot(xp[1], w1)) + (dot(xp[2], w2) + dot(xp[3], w3)))
                  + ((dot(xp[4], w4) + dot(xp[5], w5)) + (dot(xp[6], w6) + dot(xp[7], w7)));
    return s * 16384.0f;
}

// Exact OCP FP8 E4M3FN decode & RNE encode
static inline float nc_fp8_e4m3fn_decode_u8(uint b) {
    const uint s = b & 0x80u;
    const uint e = (b >> 3u) & 0x0Fu;
    const uint m = b & 0x07u;
    if (e == 15u && m == 7u) return NAN;
    const float val = (e == 0u)
        ? (float(m) * (1.0f / 512.0f))
        : ldexp(1.0f + float(m) * 0.125f, int(e) - 7);
    return (s != 0u) ? -val : val;
}

static inline uchar nc_fp8_e4m3fn_encode(float x) {
    x = clamp(x, -448.0f, 448.0f);
    const uint u = as_type<uint>(x);
    const uint sign = (u >> 24u) & 0x80u;
    const uint abs_u = u & 0x7FFFFFFFu;
    if (abs_u == 0u) return uchar(sign);
    const int exp_f = int((abs_u >> 23u) & 0xFFu) - 127;
    const uint frac = abs_u & 0x007FFFFFu;
    if (exp_f < -9) {
        if (exp_f == -10 && frac > 0u) return uchar(sign | 1u);
        return uchar(sign);
    }
    if (exp_f < -6) {
        const uint full = 0x00800000u | frac;
        const uint shift = uint(-6 - exp_f + 20);
        const uint half_b = 1u << (shift - 1u);
        const uint rem = full & ((1u << shift) - 1u);
        uint m = full >> shift;
        if (rem > half_b || (rem == half_b && (m & 1u) != 0u)) ++m;
        return uchar(sign | m);
    }
    uint e8 = uint(exp_f + 7);
    uint m = frac >> 20u;
    const uint rem = frac & 0x000FFFFFu;
    if (rem > 0x00080000u || (rem == 0x00080000u && (m & 1u) != 0u)) {
        ++m;
        if (m == 8u) { m = 0u; ++e8; }
    }
    if (e8 >= 15u && m >= 7u) { e8 = 15u; m = 6u; }
    return uchar(sign | (e8 << 3u) | m);
}

static inline __attribute__((always_inline)) float nc_ue8m0_ceil_scale(float amax, float amax_floor) {
    const float a = fmax(amax, amax_floor);
    const float sc = a * (1.0f / 448.0f);
    const uint bits = as_type<uint>(sc);
    const uint rounded = (bits + 0x007FFFFFu) & 0x7F800000u;
    return as_type<float>(rounded);
}

// Exact Trellis-KV FWHT-256 primitives (bit-exact with trellis_kv.metal)
struct NcTkvFloat8 {
    float4 lo;
    float4 hi;
};

static inline __attribute__((always_inline)) float4 nc_tkv_sign4(uint base) {
    const uint word = kNcTkvSignMask[base >> 5u];
    const uint shift = base & 31u;
    return float4(
        (((word >> (shift + 0u)) & 1u) != 0u) ? -1.0f : 1.0f,
        (((word >> (shift + 1u)) & 1u) != 0u) ? -1.0f : 1.0f,
        (((word >> (shift + 2u)) & 1u) != 0u) ? -1.0f : 1.0f,
        (((word >> (shift + 3u)) & 1u) != 0u) ? -1.0f : 1.0f
    );
}

static inline __attribute__((always_inline)) NcTkvFloat8 nc_tkv_hadamard256_sg(NcTkvFloat8 v, uint lane) {
    {
        const float4 a = float4(v.lo.x + v.lo.y, v.lo.x - v.lo.y, v.lo.z + v.lo.w, v.lo.z - v.lo.w);
        const float4 b = float4(v.hi.x + v.hi.y, v.hi.x - v.hi.y, v.hi.z + v.hi.w, v.hi.z - v.hi.w);
        v.lo = a; v.hi = b;
    }
    {
        const float4 a = float4(v.lo.x + v.lo.z, v.lo.y + v.lo.w, v.lo.x - v.lo.z, v.lo.y - v.lo.w);
        const float4 b = float4(v.hi.x + v.hi.z, v.hi.y + v.hi.w, v.hi.x - v.hi.z, v.hi.y - v.hi.w);
        v.lo = a; v.hi = b;
    }
    {
        const float4 a = v.lo + v.hi;
        const float4 b = v.lo - v.hi;
        v.lo = a; v.hi = b;
    }
    #pragma unroll
    for (uint mask = 1u; mask <= 16u; mask <<= 1u) {
        const bool upper = (lane & mask) != 0u;
        const float4 o_lo = simd_shuffle_xor(v.lo, ushort(mask));
        const float4 o_hi = simd_shuffle_xor(v.hi, ushort(mask));
        v.lo = upper ? (o_lo - v.lo) : (v.lo + o_lo);
        v.hi = upper ? (o_hi - v.hi) : (v.hi + o_hi);
    }
    v.lo *= 0.0625f;
    v.hi *= 0.0625f;
    return v;
}

static inline __attribute__((always_inline)) NcTkvFloat8 nc_tkv_fwht256_fwd_sg(NcTkvFloat8 v, uint lane) {
    const uint base = lane * 8u;
    v.lo *= nc_tkv_sign4(base);
    v.hi *= nc_tkv_sign4(base + 4u);
    return nc_tkv_hadamard256_sg(v, lane);
}

static inline __attribute__((always_inline)) NcTkvFloat8 nc_tkv_fwht256_inv_sg(NcTkvFloat8 v, uint lane) {
    v = nc_tkv_hadamard256_sg(v, lane);
    const uint base = lane * 8u;
    v.lo *= nc_tkv_sign4(base);
    v.hi *= nc_tkv_sign4(base + 4u);
    return v;
}

static inline __attribute__((always_inline)) NcTkvFloat8 nc_tkv_load_bf16_8(const device bfloat* ptr, uint lane) {
    const uint4 v4 = ((const device uint4*)ptr)[lane];
    const bfloat2 b0 = as_type<bfloat2>(v4.x), b1 = as_type<bfloat2>(v4.y);
    const bfloat2 b2 = as_type<bfloat2>(v4.z), b3 = as_type<bfloat2>(v4.w);
    return NcTkvFloat8{
        float4(float(b0.x), float(b0.y), float(b1.x), float(b1.y)),
        float4(float(b2.x), float(b2.y), float(b3.x), float(b3.y))
    };
}

// LM5 & AFFINE6 unpackers (exact ABI v2 matching engine7_dory.metal)
static inline __attribute__((always_inline)) void nc_unpack_lm5_8(
    uint lw, uint hb, thread float4& c0, thread float4& c1
) {
    c0 = float4(
        kNcLm5Codebook[(lw & 0xFu)          | ((hb << 4u) & 0x10u)],
        kNcLm5Codebook[((lw >>  4u) & 0xFu) | ((hb << 3u) & 0x10u)],
        kNcLm5Codebook[((lw >>  8u) & 0xFu) | ((hb << 2u) & 0x10u)],
        kNcLm5Codebook[((lw >> 12u) & 0xFu) | ((hb << 1u) & 0x10u)]
    );
    c1 = float4(
        kNcLm5Codebook[((lw >> 16u) & 0xFu) | (hb & 0x10u)],
        kNcLm5Codebook[((lw >> 20u) & 0xFu) | ((hb >> 1u) & 0x10u)],
        kNcLm5Codebook[((lw >> 24u) & 0xFu) | ((hb >> 2u) & 0x10u)],
        kNcLm5Codebook[((lw >> 28u) & 0xFu) | ((hb >> 3u) & 0x10u)]
    );
}

static inline __attribute__((always_inline)) void nc_unpack_lm5_8_bf16_smem(
    const threadgroup float* lut, uint lw, uint hb, float sc, thread float4& w0, thread float4& w1
) {
    const float4 c0 = float4(
        lut[(lw & 0xFu)          | ((hb << 4u) & 0x10u)],
        lut[((lw >>  4u) & 0xFu) | ((hb << 3u) & 0x10u)],
        lut[((lw >>  8u) & 0xFu) | ((hb << 2u) & 0x10u)],
        lut[((lw >> 12u) & 0xFu) | ((hb << 1u) & 0x10u)]
    );
    const float4 c1 = float4(
        lut[((lw >> 16u) & 0xFu) | (hb & 0x10u)],
        lut[((lw >> 20u) & 0xFu) | ((hb >> 1u) & 0x10u)],
        lut[((lw >> 24u) & 0xFu) | ((hb >> 2u) & 0x10u)],
        lut[((lw >> 28u) & 0xFu) | ((hb >> 3u) & 0x10u)]
    );
    w0 = float4(bfloat4(c0 * sc));
    w1 = float4(bfloat4(c1 * sc));
}

static inline __attribute__((always_inline)) void nc_unpack_a6_8_f4(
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

static inline __attribute__((always_inline)) void nc_unpack_a6_8_bf16(
    uint lw, uint hw16, float2 sb, thread float4& w0, thread float4& w1
) {
    float4 q0, q1;
    nc_unpack_a6_8_f4(lw, hw16, q0, q1);
    w0 = float4(bfloat4(fma(q0, sb.x, sb.y)));
    w1 = float4(bfloat4(fma(q1, sb.x, sb.y)));
}

static inline __attribute__((always_inline)) float nc_deq6(
    uint lo_w, uint hi_h, uint ls, uint hs, float sc, float bi
) {
    const uint q = ((lo_w >> ls) & 0xFu) | (((hi_h >> hs) & 0x3u) << 4u);
    return fma(float(q), sc, bi);
}

static inline __attribute__((always_inline)) uint4 nc_a6_unpack_8_bf16(
    uint lo_w, uint hi_h, float sc, float bi
) {
    const float4 v0 = float4(
        nc_deq6(lo_w, hi_h,  0u,  0u, sc, bi), nc_deq6(lo_w, hi_h,  4u,  2u, sc, bi),
        nc_deq6(lo_w, hi_h,  8u,  4u, sc, bi), nc_deq6(lo_w, hi_h, 12u,  6u, sc, bi));
    const float4 v1 = float4(
        nc_deq6(lo_w, hi_h, 16u,  8u, sc, bi), nc_deq6(lo_w, hi_h, 20u, 10u, sc, bi),
        nc_deq6(lo_w, hi_h, 24u, 12u, sc, bi), nc_deq6(lo_w, hi_h, 28u, 14u, sc, bi));
    return nc_pack8_bf16(v0, v1);
}

static inline __attribute__((always_inline)) uint4 nc_a4_unpack_8_bf16(uint w, float sc, float bi) {
    const float4 v0 = fma(float4(float((w >>  0u) & 0xFu), float((w >>  4u) & 0xFu),
                                 float((w >>  8u) & 0xFu), float((w >> 12u) & 0xFu)), sc, bi);
    const float4 v1 = fma(float4(float((w >> 16u) & 0xFu), float((w >> 20u) & 0xFu),
                                 float((w >> 24u) & 0xFu), float((w >> 28u) & 0xFu)), sc, bi);
    return nc_pack8_bf16(v0, v1);
}

// ============================================================================
// ABI Parameter Structs (16-byte aligned; mirrored verbatim in nemochonk_kernels.mm)
// ============================================================================

struct NcEmbedArgs {
    uint M;
    uint hidden;
    uint vocab_size;
    uint pad0;
};

struct NcWideInitArgs {
    uint M;
    uint hidden;
    uint num_streams; // 3
    uint pad0;
};

struct NcWideFusedArgs {
    uint M;
    uint hidden;
    uint flags;        // bit 0: has_write, bit 1: has_extra_update, bit 2: write_out1_plain,
                       // bit 3: has_read2, bit 4: write_out2_plain
    float max_forget;  // 0.1f
    float eps;         // 1e-5f
    uint rht_seed1;    // non-zero -> fuse RHT-128 into out1_rht
    uint rht_seed2;    // non-zero -> fuse RHT-128 into out2_rht
    uint pad0;
};

struct NcNormArgs {
    uint M;
    uint dim;
    float eps;
    uint rht_seed;     // non-zero -> fuse RHT-128 into out_rht
    uint write_plain;  // 1 -> write plain output to Y
    uint pad0;
    uint pad1;
    uint pad2;
};

struct NcRht128Args {
    uint M;
    uint K;
    uint seed;
    uint pad0;
};

struct NcElemArgs {
    uint M;
    uint dim;
    float param0;
    uint in_stride; // 0 -> dim (supports fused [S, 2*dim] W13 for Pixtral SwiGLU!)
};

struct NcLinearArgs {
    uint M;
    uint N;
    uint K;
    uint out_stride;   // 0 -> col_offset + N
    uint col_offset;
    uint out_is_f32;
    uint epi_mode;
    uint num_splits;   // used by split-NNZ / split-K
};

struct NcArgmaxArgs {
    uint M;
    uint vocab_size;
    uint num_tgs_x;
    uint write_vals;
};

struct NcArgmaxPair {
    float val;
    uint idx;
};

struct NcClampCompactArgs {
    uint M;            // 1..4
    uint K;            // multiple of 8 (4096 or 12288)
    uint write_dense;  // 1 -> also write dense BF16 output
    float clamp_scale; // 16.0f
};

// Shared linear epilogue helper
template <typename ArgsT>
static inline __attribute__((always_inline)) void nc_linear_store_epilogue(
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
    const ulong dst_idx = ulong(m) * ulong(stride) + ulong(a.col_offset + row);

    float out_v = sum;
    if (a.epi_mode == NC_EPI_BIAS_ADD) {
        out_v = sum + float(epi_vec[row]);
    } else if (a.epi_mode == NC_EPI_RES_ADD) {
        out_v = float(aux_in[dst_idx]) + float(bfloat(sum));
    } else if (a.epi_mode == NC_EPI_CLAMPED_RELU2) {
        out_v = nc_clamped_relu2_mlp_f32(float(bfloat(sum)), kNcClampScale, kNcInvClampScale);
    } else if (a.epi_mode == NC_EPI_GELU_TANH) {
        out_v = nc_gelu_tanh(sum);
    }

    if (a.out_is_f32 != 0u) {
        Y_f32[dst_idx] = out_v;
    } else {
        Y_bf16[dst_idx] = bfloat(out_v);
    }
}

// ============================================================================
// SECTION 1: Embedding, Wide-Residual (3-stream), Norms & RHT-128
// ============================================================================

// 1.1 Embedding Lookup: token_ids [M] -> out_h [M, hidden] BF16
// Grid: (M, 1, 1), TG: (128, 1, 1), TG-SRAM: 0 B
kernel void nc_embed_bf16(
    const device int* token_ids [[buffer(0)]],
    const device bfloat* embed_w [[buffer(1)]],
    device bfloat* out_h [[buffer(2)]],
    constant NcEmbedArgs& a [[buffer(3)]],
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
        for (uint i = tid; i < n_vec; i += 128u) d4[i] = s4[i];
    } else {
        for (uint i = tid; i < a.hidden; i += 128u) dst[i] = src[i];
    }
}

// 1.2 Wide-Residual Init: embed [M, D] -> streams [M, 3, D] BF16
// Grid: (M, 1, 1), TG: (128, 1, 1), TG-SRAM: 0 B
kernel void nc_wide_init(
    const device bfloat* embed [[buffer(0)]],
    device bfloat* streams [[buffer(1)]],
    constant NcWideInitArgs& a [[buffer(2)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint m = tgid;
    if (m >= a.M) return;

    const ulong D = ulong(a.hidden);
    const ulong S = ulong(a.num_streams);
    const device bfloat* src = embed + ulong(m) * D;
    device bfloat* dst_base = streams + ulong(m) * S * D;

    if ((a.hidden & 7u) == 0u) {
        const uint n_vec = a.hidden >> 3u;
        const device uint4* s4 = (const device uint4*)src;
        for (uint i = tid; i < n_vec; i += 128u) {
            const uint4 v = s4[i];
            for (uint s = 0u; s < a.num_streams; ++s) {
                ((device uint4*)(dst_base + ulong(s) * D))[i] = v;
            }
        }
    } else {
        for (uint i = tid; i < a.hidden; i += 128u) {
            const bfloat v = src[i];
            for (uint s = 0u; s < a.num_streams; ++s) {
                dst_base[ulong(s) * D + ulong(i)] = v;
            }
        }
    }
}

// Helper: combine 3 BF16 stream uint4s with BF16-rounded read factors -> BF16 uint4
static inline __attribute__((always_inline)) uint4 nc_wide_read3_u4(
    uint4 s0, uint4 s1, uint4 s2, float f0, float f1, float f2
) {
    const bfloat2 a0 = as_type<bfloat2>(s0.x), a1 = as_type<bfloat2>(s0.y), a2 = as_type<bfloat2>(s0.z), a3 = as_type<bfloat2>(s0.w);
    const bfloat2 b0 = as_type<bfloat2>(s1.x), b1 = as_type<bfloat2>(s1.y), b2 = as_type<bfloat2>(s1.z), b3 = as_type<bfloat2>(s1.w);
    const bfloat2 c0 = as_type<bfloat2>(s2.x), c1 = as_type<bfloat2>(s2.y), c2 = as_type<bfloat2>(s2.z), c3 = as_type<bfloat2>(s2.w);
    auto comb = [&](bfloat x, bfloat y, bfloat z) -> bfloat {
        return bfloat(fma(float(x), f0, fma(float(y), f1, float(z) * f2)));
    };
    return uint4(
        as_type<uint>(bfloat2(comb(a0.x, b0.x, c0.x), comb(a0.y, b0.y, c0.y))),
        as_type<uint>(bfloat2(comb(a1.x, b1.x, c1.x), comb(a1.y, b1.y, c1.y))),
        as_type<uint>(bfloat2(comb(a2.x, b2.x, c2.x), comb(a2.y, b2.y, c2.y))),
        as_type<uint>(bfloat2(comb(a3.x, b3.x, c3.x), comb(a3.y, b3.y, c3.y)))
    );
}

static inline __attribute__((always_inline)) uint4 nc_wide_write1_u4(
    uint4 st, uint4 upd, float r_f, float w_f
) {
    const bfloat2 s0 = as_type<bfloat2>(st.x), s1 = as_type<bfloat2>(st.y), s2 = as_type<bfloat2>(st.z), s3 = as_type<bfloat2>(st.w);
    const bfloat2 u0 = as_type<bfloat2>(upd.x), u1 = as_type<bfloat2>(upd.y), u2 = as_type<bfloat2>(upd.z), u3 = as_type<bfloat2>(upd.w);
    return uint4(
        as_type<uint>(bfloat2(bfloat(fma(float(s0.x), r_f, float(u0.x) * w_f)), bfloat(fma(float(s0.y), r_f, float(u0.y) * w_f)))),
        as_type<uint>(bfloat2(bfloat(fma(float(s1.x), r_f, float(u1.x) * w_f)), bfloat(fma(float(s1.y), r_f, float(u1.y) * w_f)))),
        as_type<uint>(bfloat2(bfloat(fma(float(s2.x), r_f, float(u2.x) * w_f)), bfloat(fma(float(s2.y), r_f, float(u2.y) * w_f)))),
        as_type<uint>(bfloat2(bfloat(fma(float(s3.x), r_f, float(u3.x) * w_f)), bfloat(fma(float(s3.y), r_f, float(u3.y) * w_f))))
    );
}

static inline __attribute__((always_inline)) uint4 nc_add_u4_bf16(uint4 a, uint4 b) {
    const bfloat2 a0 = as_type<bfloat2>(a.x), a1 = as_type<bfloat2>(a.y), a2 = as_type<bfloat2>(a.z), a3 = as_type<bfloat2>(a.w);
    const bfloat2 b0 = as_type<bfloat2>(b.x), b1 = as_type<bfloat2>(b.y), b2 = as_type<bfloat2>(b.z), b3 = as_type<bfloat2>(b.w);
    return uint4(
        as_type<uint>(bfloat2(bfloat(float(a0.x) + float(b0.x)), bfloat(float(a0.y) + float(b0.y)))),
        as_type<uint>(bfloat2(bfloat(float(a1.x) + float(b1.x)), bfloat(float(a1.y) + float(b1.y)))),
        as_type<uint>(bfloat2(bfloat(float(a2.x) + float(b2.x)), bfloat(float(a2.y) + float(b2.y)))),
        as_type<uint>(bfloat2(bfloat(float(a3.x) + float(b3.x)), bfloat(float(a3.y) + float(b3.y))))
    );
}

// 1.3 Fused Wide-Residual Write (optional, + optional extra_update) + 1 or 2 Reads + RMSNorm + optional RHT-128!
//   Exact wide_residual.py rounding:
//     w_s = float(bfloat(2.0f * sigmoid(float(write_logit[s]))))
//     r_s = float(bfloat(1.0f - max_forget * sigmoid(-float(retention_logit[s]))))
//     rf_s = float(bfloat(sigmoid(float(read_logit[s]))))
//   streams layout: [M, 3, D] BF16 (in-place safe!)
//   Grid: (M, 1, 1), TG: (128, 1, 1), TG-SRAM: 32 B
kernel void nc_wide_write_read_rmsnorm(
    device bfloat* streams [[buffer(0)]],                // [M, 3, D] BF16 (read/write in-place)
    const device bfloat* update_in [[buffer(1)]],        // [M, D] BF16 (if has_write)
    const device bfloat* extra_update [[buffer(2)]],     // [M, D] BF16 (if has_extra_update)
    const device float* write_logit [[buffer(3)]],       // [3] FP32 (zero-copy from attn_conn.logits/ffn_conn.logits!)
    const device float* retention_logit [[buffer(4)]],   // [3] FP32
    const device float* read_logit1 [[buffer(5)]],       // [3] FP32
    const device bfloat* norm_w1 [[buffer(6)]],          // [D] BF16
    device bfloat* out1 [[buffer(7)]],                   // [M, D] BF16 (if write_out1_plain)
    device bfloat* out1_rht [[buffer(8)]],               // [M, D] BF16 (if rht_seed1 != 0)
    const device float* read_logit2 [[buffer(9)]],       // [3] FP32 (if has_read2)
    const device bfloat* norm_w2 [[buffer(10)]],         // [D] BF16 (if has_read2)
    device bfloat* out2 [[buffer(11)]],                  // [M, D] BF16 (if has_read2 && write_out2_plain)
    device bfloat* out2_rht [[buffer(12)]],              // [M, D] BF16 (if has_read2 && rht_seed2 != 0)
    constant NcWideFusedArgs& a [[buffer(13)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint m = tgid;
    if (m >= a.M) return;

    const bool has_write = (a.flags & 1u) != 0u;
    const bool has_extra = (a.flags & 2u) != 0u;
    const bool write_p1  = (a.flags & 4u) != 0u;
    const bool has_r2    = (a.flags & 8u) != 0u;
    const bool write_p2  = (a.flags & 16u) != 0u;
    const uint sub = lane & 15u;

    // Exact BF16-rounded WideResidual scalar factors
    float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f;
    float r0 = 1.0f, r1 = 1.0f, r2 = 1.0f;
    if (has_write) {
        w0 = nc_bf16_round_f32(2.0f * nc_sigmoid(write_logit[0]));
        w1 = nc_bf16_round_f32(2.0f * nc_sigmoid(write_logit[1]));
        w2 = nc_bf16_round_f32(2.0f * nc_sigmoid(write_logit[2]));
        r0 = nc_bf16_round_f32(1.0f - a.max_forget * nc_sigmoid(-retention_logit[0]));
        r1 = nc_bf16_round_f32(1.0f - a.max_forget * nc_sigmoid(-retention_logit[1]));
        r2 = nc_bf16_round_f32(1.0f - a.max_forget * nc_sigmoid(-retention_logit[2]));
    }

    const float rf1_0 = nc_bf16_round_f32(nc_sigmoid(read_logit1[0]));
    const float rf1_1 = nc_bf16_round_f32(nc_sigmoid(read_logit1[1]));
    const float rf1_2 = nc_bf16_round_f32(nc_sigmoid(read_logit1[2]));

    float rf2_0 = 0.0f, rf2_1 = 0.0f, rf2_2 = 0.0f;
    if (has_r2) {
        rf2_0 = nc_bf16_round_f32(nc_sigmoid(read_logit2[0]));
        rf2_1 = nc_bf16_round_f32(nc_sigmoid(read_logit2[1]));
        rf2_2 = nc_bf16_round_f32(nc_sigmoid(read_logit2[2]));
    }

    const ulong D = ulong(a.hidden);
    const ulong n_vec = D >> 3u;
    device uint4* st0 = (device uint4*)(streams + ulong(m) * 3ULL * D);
    device uint4* st1 = st0 + n_vec;
    device uint4* st2 = st1 + n_vec;
    const device uint4* u4 = (const device uint4*)(update_in + ulong(m) * D);
    const device uint4* e4 = (const device uint4*)(extra_update + ulong(m) * D);
    const device uint4* nw1 = (const device uint4*)norm_w1;
    const device uint4* nw2 = (const device uint4*)norm_w2;
    device uint4* o1_4  = (device uint4*)(out1 + ulong(m) * D);
    device uint4* o1r_4 = (device uint4*)(out1_rht + ulong(m) * D);
    device uint4* o2_4  = (device uint4*)(out2 + ulong(m) * D);
    device uint4* o2r_4 = (device uint4*)(out2_rht + ulong(m) * D);

    threadgroup float sg_sq1[4];
    threadgroup float sg_sq2[4];

    // Fast single-read register-cached path for D == 3072 (384 uint4s = 3/thread exact!)
    if (a.hidden == 3072u) {
        uint4 rd1_c[3];
        uint4 rd2_c[3];
        float sq1 = 0.0f;
        float sq2 = 0.0f;

        #pragma unroll
        for (uint c = 0u; c < 3u; ++c) {
            const uint idx = tid + c * 128u;
            uint4 v0 = st0[idx];
            uint4 v1 = st1[idx];
            uint4 v2 = st2[idx];
            if (has_write) {
                uint4 uv = u4[idx];
                if (has_extra) uv = nc_add_u4_bf16(uv, e4[idx]);
                v0 = nc_wide_write1_u4(v0, uv, r0, w0);
                v1 = nc_wide_write1_u4(v1, uv, r1, w1);
                v2 = nc_wide_write1_u4(v2, uv, r2, w2);
                st0[idx] = v0;
                st1[idx] = v1;
                st2[idx] = v2;
            }
            rd1_c[c] = nc_wide_read3_u4(v0, v1, v2, rf1_0, rf1_1, rf1_2);
            sq1 += nc_sum_sq_u4(rd1_c[c]);
            if (has_r2) {
                rd2_c[c] = nc_wide_read3_u4(v0, v1, v2, rf2_0, rf2_1, rf2_2);
                sq2 += nc_sum_sq_u4(rd2_c[c]);
            }
        }

        const float s1 = simd_sum(sq1);
        const float s2 = has_r2 ? simd_sum(sq2) : 0.0f;
        if (lane == 0u) {
            sg_sq1[sgid] = s1;
            sg_sq2[sgid] = s2;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float inv1 = rsqrt(((sg_sq1[0] + sg_sq1[1]) + (sg_sq1[2] + sg_sq1[3])) * (1.0f / 3072.0f) + a.eps);
        const float inv2 = has_r2
            ? rsqrt(((sg_sq2[0] + sg_sq2[1]) + (sg_sq2[2] + sg_sq2[3])) * (1.0f / 3072.0f) + a.eps)
            : 0.0f;

        #pragma unroll
        for (uint c = 0u; c < 3u; ++c) {
            const uint idx = tid + c * 128u;
            const uint4 y1 = nc_rmsnorm_apply_u4(rd1_c[c], nw1[idx], inv1);
            if (write_p1) o1_4[idx] = y1;
            if (a.rht_seed1 != 0u) {
                o1r_4[idx] = nc_fwht128_u4(y1, a.rht_seed1, idx * 8u, sub);
            }
            if (has_r2) {
                const uint4 y2 = nc_rmsnorm_apply_u4(rd2_c[c], nw2[idx], inv2);
                if (write_p2) o2_4[idx] = y2;
                if (a.rht_seed2 != 0u) {
                    o2r_4[idx] = nc_fwht128_u4(y2, a.rht_seed2, idx * 8u, sub);
                }
            }
        }
        return;
    }

    // General path for arbitrary D (multiple of 8; multiple of 128 if RHT-128 enabled)
    float sq1 = 0.0f;
    float sq2 = 0.0f;
    for (uint i = tid; i < uint(n_vec); i += 128u) {
        uint4 v0 = st0[i];
        uint4 v1 = st1[i];
        uint4 v2 = st2[i];
        if (has_write) {
            uint4 uv = u4[i];
            if (has_extra) uv = nc_add_u4_bf16(uv, e4[i]);
            v0 = nc_wide_write1_u4(v0, uv, r0, w0);
            v1 = nc_wide_write1_u4(v1, uv, r1, w1);
            v2 = nc_wide_write1_u4(v2, uv, r2, w2);
            st0[i] = v0;
            st1[i] = v1;
            st2[i] = v2;
        }
        const uint4 rd1 = nc_wide_read3_u4(v0, v1, v2, rf1_0, rf1_1, rf1_2);
        sq1 += nc_sum_sq_u4(rd1);
        if (has_r2) {
            const uint4 rd2 = nc_wide_read3_u4(v0, v1, v2, rf2_0, rf2_1, rf2_2);
            sq2 += nc_sum_sq_u4(rd2);
        }
    }

    const float s1 = simd_sum(sq1);
    const float s2 = has_r2 ? simd_sum(sq2) : 0.0f;
    if (lane == 0u) {
        sg_sq1[sgid] = s1;
        sg_sq2[sgid] = s2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv1 = rsqrt(((sg_sq1[0] + sg_sq1[1]) + (sg_sq1[2] + sg_sq1[3])) / float(a.hidden) + a.eps);
    const float inv2 = has_r2
        ? rsqrt(((sg_sq2[0] + sg_sq2[1]) + (sg_sq2[2] + sg_sq2[3])) / float(a.hidden) + a.eps)
        : 0.0f;

    const uint nv = uint(n_vec);
    for (uint base = 0u; base < nv; base += 128u) {
        const uint idx = base + tid;
        const bool in_b = (idx < nv);
        uint4 y1 = uint4(0u);
        uint4 y2 = uint4(0u);
        if (in_b) {
            const uint4 v0 = st0[idx], v1 = st1[idx], v2 = st2[idx];
            const uint4 rd1 = nc_wide_read3_u4(v0, v1, v2, rf1_0, rf1_1, rf1_2);
            y1 = nc_rmsnorm_apply_u4(rd1, nw1[idx], inv1);
            if (write_p1) o1_4[idx] = y1;
            if (has_r2) {
                const uint4 rd2 = nc_wide_read3_u4(v0, v1, v2, rf2_0, rf2_1, rf2_2);
                y2 = nc_rmsnorm_apply_u4(rd2, nw2[idx], inv2);
                if (write_p2) o2_4[idx] = y2;
            }
        }
        if (a.rht_seed1 != 0u) {
            const uint4 r1v = nc_fwht128_u4(y1, a.rht_seed1, idx * 8u, sub);
            if (in_b) o1r_4[idx] = r1v;
        }
        if (has_r2 && a.rht_seed2 != 0u) {
            const uint4 r2v = nc_fwht128_u4(y2, a.rht_seed2, idx * 8u, sub);
            if (in_b) o2r_4[idx] = r2v;
        }
    }
}

// 1.4 Final Wide-Residual Readout + RMSNorm (+ optional fused RHT-128)
// Grid: (M, 1, 1), TG: (128, 1, 1), TG-SRAM: 16 B
kernel void nc_wide_readout_rmsnorm(
    const device bfloat* streams [[buffer(0)]],     // [M, 3, D] BF16
    const device float* read_logit [[buffer(1)]],   // [3] FP32 (zero-copy from wide_residual_readout.read_logit!)
    const device bfloat* norm_w [[buffer(2)]],      // [D] BF16
    device bfloat* out_y [[buffer(3)]],             // [M, D] BF16
    device bfloat* out_rht [[buffer(4)]],           // [M, D] BF16 (if rht_seed != 0)
    constant NcNormArgs& a [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint m = tgid;
    if (m >= a.M) return;

    const float rf0 = nc_bf16_round_f32(nc_sigmoid(read_logit[0]));
    const float rf1 = nc_bf16_round_f32(nc_sigmoid(read_logit[1]));
    const float rf2 = nc_bf16_round_f32(nc_sigmoid(read_logit[2]));

    const ulong D = ulong(a.dim);
    const uint nv = a.dim >> 3u;
    const device uint4* st0 = (const device uint4*)(streams + ulong(m) * 3ULL * D);
    const device uint4* st1 = st0 + nv;
    const device uint4* st2 = st1 + nv;
    const device uint4* w4 = (const device uint4*)norm_w;
    device uint4* y4 = (device uint4*)(out_y + ulong(m) * D);
    device uint4* yr4 = (device uint4*)(out_rht + ulong(m) * D);
    const uint sub = lane & 15u;

    threadgroup float sg_sq[4];

    if (a.dim == 3072u) {
        const uint4 r0 = nc_wide_read3_u4(st0[tid],        st1[tid],        st2[tid],        rf0, rf1, rf2);
        const uint4 r1 = nc_wide_read3_u4(st0[tid + 128u], st1[tid + 128u], st2[tid + 128u], rf0, rf1, rf2);
        const uint4 r2 = nc_wide_read3_u4(st0[tid + 256u], st1[tid + 256u], st2[tid + 256u], rf0, rf1, rf2);
        const float sg_s = simd_sum((nc_sum_sq_u4(r0) + nc_sum_sq_u4(r1)) + nc_sum_sq_u4(r2));
        if (lane == 0u) sg_sq[sgid] = sg_s;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float inv = rsqrt(((sg_sq[0] + sg_sq[1]) + (sg_sq[2] + sg_sq[3])) * (1.0f / 3072.0f) + a.eps);
        const uint4 o0 = nc_rmsnorm_apply_u4(r0, w4[tid],        inv);
        const uint4 o1 = nc_rmsnorm_apply_u4(r1, w4[tid + 128u], inv);
        const uint4 o2 = nc_rmsnorm_apply_u4(r2, w4[tid + 256u], inv);
        if (a.write_plain != 0u) {
            y4[tid] = o0; y4[tid + 128u] = o1; y4[tid + 256u] = o2;
        }
        if (a.rht_seed != 0u) {
            yr4[tid]        = nc_fwht128_u4(o0, a.rht_seed, tid * 8u,          sub);
            yr4[tid + 128u] = nc_fwht128_u4(o1, a.rht_seed, (tid + 128u) * 8u, sub);
            yr4[tid + 256u] = nc_fwht128_u4(o2, a.rht_seed, (tid + 256u) * 8u, sub);
        }
        return;
    }

    float sq = 0.0f;
    for (uint i = tid; i < nv; i += 128u) {
        sq += nc_sum_sq_u4(nc_wide_read3_u4(st0[i], st1[i], st2[i], rf0, rf1, rf2));
    }
    const float sg_s = simd_sum(sq);
    if (lane == 0u) sg_sq[sgid] = sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = rsqrt(((sg_sq[0] + sg_sq[1]) + (sg_sq[2] + sg_sq[3])) / float(a.dim) + a.eps);

    for (uint base = 0u; base < nv; base += 128u) {
        const uint idx = base + tid;
        const bool in_b = (idx < nv);
        const uint4 ov = in_b
            ? nc_rmsnorm_apply_u4(nc_wide_read3_u4(st0[idx], st1[idx], st2[idx], rf0, rf1, rf2), w4[idx], inv)
            : uint4(0u);
        if (in_b && a.write_plain != 0u) y4[idx] = ov;
        if (a.rht_seed != 0u) {
            const uint4 rv = nc_fwht128_u4(ov, a.rht_seed, idx * 8u, sub);
            if (in_b) yr4[idx] = rv;
        }
    }
}

// 1.5 Standalone RMSNorm (latent_norm 768, vision 2048, trunk/MTP 3072, arbitrary D) + optional RHT-128
// Grid: (M, 1, 1), TG: (128, 1, 1), TG-SRAM: 16 B
kernel void nc_rmsnorm(
    const device bfloat* X [[buffer(0)]],
    const device bfloat* W [[buffer(1)]],
    device bfloat* Y [[buffer(2)]],
    device bfloat* Y_rht [[buffer(3)]],
    constant NcNormArgs& a [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint m = tgid;
    if (m >= a.M) return;

    const device bfloat* x_ptr = X + ulong(m) * ulong(a.dim);
    device bfloat* y_ptr = Y + ulong(m) * ulong(a.dim);
    device bfloat* yr_ptr = Y_rht + ulong(m) * ulong(a.dim);
    const uint sub = lane & 15u;
    threadgroup float sg_sq[4];

    if (a.dim == 3072u) {
        const device uint4* x4 = (const device uint4*)x_ptr;
        const device uint4* w4 = (const device uint4*)W;
        device uint4* y4 = (device uint4*)y_ptr;
        device uint4* yr4 = (device uint4*)yr_ptr;
        const uint4 xc0 = x4[tid], xc1 = x4[tid + 128u], xc2 = x4[tid + 256u];
        const float sg_s = simd_sum((nc_sum_sq_u4(xc0) + nc_sum_sq_u4(xc1)) + nc_sum_sq_u4(xc2));
        if (lane == 0u) sg_sq[sgid] = sg_s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv = rsqrt(((sg_sq[0] + sg_sq[1]) + (sg_sq[2] + sg_sq[3])) * (1.0f / 3072.0f) + a.eps);
        const uint4 o0 = nc_rmsnorm_apply_u4(xc0, w4[tid],        inv);
        const uint4 o1 = nc_rmsnorm_apply_u4(xc1, w4[tid + 128u], inv);
        const uint4 o2 = nc_rmsnorm_apply_u4(xc2, w4[tid + 256u], inv);
        if (a.write_plain != 0u) { y4[tid] = o0; y4[tid + 128u] = o1; y4[tid + 256u] = o2; }
        if (a.rht_seed != 0u) {
            yr4[tid]        = nc_fwht128_u4(o0, a.rht_seed, tid * 8u,          sub);
            yr4[tid + 128u] = nc_fwht128_u4(o1, a.rht_seed, (tid + 128u) * 8u, sub);
            yr4[tid + 256u] = nc_fwht128_u4(o2, a.rht_seed, (tid + 256u) * 8u, sub);
        }
        return;
    }
    if (a.dim == 2048u) {
        const device uint4* x4 = (const device uint4*)x_ptr;
        const device uint4* w4 = (const device uint4*)W;
        device uint4* y4 = (device uint4*)y_ptr;
        device uint4* yr4 = (device uint4*)yr_ptr;
        const uint4 xc0 = x4[tid], xc1 = x4[tid + 128u];
        const float sg_s = simd_sum(nc_sum_sq_u4(xc0) + nc_sum_sq_u4(xc1));
        if (lane == 0u) sg_sq[sgid] = sg_s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv = rsqrt(((sg_sq[0] + sg_sq[1]) + (sg_sq[2] + sg_sq[3])) * (1.0f / 2048.0f) + a.eps);
        const uint4 o0 = nc_rmsnorm_apply_u4(xc0, w4[tid],        inv);
        const uint4 o1 = nc_rmsnorm_apply_u4(xc1, w4[tid + 128u], inv);
        if (a.write_plain != 0u) { y4[tid] = o0; y4[tid + 128u] = o1; }
        if (a.rht_seed != 0u) {
            yr4[tid]        = nc_fwht128_u4(o0, a.rht_seed, tid * 8u,          sub);
            yr4[tid + 128u] = nc_fwht128_u4(o1, a.rht_seed, (tid + 128u) * 8u, sub);
        }
        return;
    }
    if (a.dim == 768u) {
        const device uint4* x4 = (const device uint4*)x_ptr;
        const device uint4* w4 = (const device uint4*)W;
        device uint4* y4 = (device uint4*)y_ptr;
        device uint4* yr4 = (device uint4*)yr_ptr;
        const bool in_b = (tid < 96u);
        const uint4 xc = in_b ? x4[tid] : uint4(0u);
        const float sg_s = simd_sum(in_b ? nc_sum_sq_u4(xc) : 0.0f);
        if (lane == 0u) sg_sq[sgid] = sg_s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv = rsqrt(((sg_sq[0] + sg_sq[1]) + (sg_sq[2] + sg_sq[3])) * (1.0f / 768.0f) + a.eps);
        const uint4 ov = in_b ? nc_rmsnorm_apply_u4(xc, w4[tid], inv) : uint4(0u);
        if (in_b && a.write_plain != 0u) y4[tid] = ov;
        if (a.rht_seed != 0u) {
            const uint4 rv = nc_fwht128_u4(ov, a.rht_seed, tid * 8u, sub);
            if (in_b) yr4[tid] = rv;
        }
        return;
    }

    const bool vec8 = ((a.dim & 7u) == 0u);
    const uint nv = a.dim >> 3u;
    float sq = 0.0f;
    if (vec8) {
        const device uint4* x4 = (const device uint4*)x_ptr;
        for (uint i = tid; i < nv; i += 128u) sq += nc_sum_sq_u4(x4[i]);
    } else {
        for (uint i = tid; i < a.dim; i += 128u) {
            const float f = float(x_ptr[i]);
            sq = fma(f, f, sq);
        }
    }
    const float sg_s = simd_sum(sq);
    if (lane == 0u) sg_sq[sgid] = sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = rsqrt(((sg_sq[0] + sg_sq[1]) + (sg_sq[2] + sg_sq[3])) / float(a.dim) + a.eps);

    if (vec8) {
        const device uint4* x4 = (const device uint4*)x_ptr;
        const device uint4* w4 = (const device uint4*)W;
        device uint4* y4 = (device uint4*)y_ptr;
        device uint4* yr4 = (device uint4*)yr_ptr;
        for (uint base = 0u; base < nv; base += 128u) {
            const uint idx = base + tid;
            const bool in_b = (idx < nv);
            const uint4 ov = in_b ? nc_rmsnorm_apply_u4(x4[idx], w4[idx], inv) : uint4(0u);
            if (in_b && a.write_plain != 0u) y4[idx] = ov;
            if (a.rht_seed != 0u) {
                const uint4 rv = nc_fwht128_u4(ov, a.rht_seed, idx * 8u, sub);
                if (in_b) yr4[idx] = rv;
            }
        }
    } else {
        for (uint i = tid; i < a.dim; i += 128u) {
            y_ptr[i] = bfloat(float(x_ptr[i]) * inv * float(W[i]));
        }
    }
}

// 1.6 Exact FP32 LayerNorm (eps=1e-6) with weight & bias (for DSA indexer q_input_norm [3072] & k_norm [128])
//     + optional fused RHT-128!
// Grid: (M, 1, 1), TG: (128, 1, 1), TG-SRAM: 32 B
kernel void nc_layernorm(
    const device bfloat* X [[buffer(0)]],
    const device bfloat* W [[buffer(1)]],
    const device bfloat* B [[buffer(2)]],
    device bfloat* Y [[buffer(3)]],
    device bfloat* Y_rht [[buffer(4)]],
    constant NcNormArgs& a [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint m = tgid;
    if (m >= a.M) return;

    const device bfloat* x_ptr = X + ulong(m) * ulong(a.dim);
    device bfloat* y_ptr = Y + ulong(m) * ulong(a.dim);
    device bfloat* yr_ptr = Y_rht + ulong(m) * ulong(a.dim);
    const uint sub = lane & 15u;
    threadgroup float sg_buf[8];

    // Ultra-fast zero-TG-barrier path for D == 128 (k_norm): SG 0 handles all 128 dims (4/lane)!
    if (a.dim == 128u) {
        if (sgid != 0u) return;
        const uint2 raw = ((const device uint2*)x_ptr)[lane];
        const bfloat2 b0 = as_type<bfloat2>(raw.x), b1 = as_type<bfloat2>(raw.y);
        const float4 xf = float4(float(b0.x), float(b0.y), float(b1.x), float(b1.y));
        const float mean = simd_sum((xf.x + xf.y) + (xf.z + xf.w)) * (1.0f / 128.0f);
        const float4 df = xf - mean;
        const float inv_std = rsqrt(simd_sum(dot(df, df)) * (1.0f / 128.0f) + a.eps);

        const uint2 wr = ((const device uint2*)W)[lane];
        const uint2 br = ((const device uint2*)B)[lane];
        const bfloat2 w0 = as_type<bfloat2>(wr.x), w1 = as_type<bfloat2>(wr.y);
        const bfloat2 bi0 = as_type<bfloat2>(br.x), bi1 = as_type<bfloat2>(br.y);
        const float4 wf = float4(float(w0.x), float(w0.y), float(w1.x), float(w1.y));
        const float4 bf = float4(float(bi0.x), float(bi0.y), float(bi1.x), float(bi1.y));
        const float4 yf = fma(df * inv_std, wf, bf);

        if (a.write_plain != 0u) {
            ((device uint2*)y_ptr)[lane] = uint2(
                as_type<uint>(bfloat2(bfloat(yf.x), bfloat(yf.y))),
                as_type<uint>(bfloat2(bfloat(yf.z), bfloat(yf.w)))
            );
        }
        if (a.rht_seed != 0u) {
            ((device uint2*)yr_ptr)[lane] = nc_fwht128_f4_32lane(yf, a.rht_seed, lane * 4u, lane);
        }
        return;
    }

    // Fast single-read path for D == 3072 (q_input_norm: 384 uint4 = 3/thread!)
    if (a.dim == 3072u) {
        const device uint4* x4 = (const device uint4*)x_ptr;
        const device uint4* w4 = (const device uint4*)W;
        const device uint4* b4 = (const device uint4*)B;
        device uint4* y4 = (device uint4*)y_ptr;
        device uint4* yr4 = (device uint4*)yr_ptr;

        float4 xf[6];
        float sum = 0.0f;
        #pragma unroll
        for (uint c = 0u; c < 3u; ++c) {
            const uint4 xv = x4[tid + c * 128u];
            const bfloat2 p0 = as_type<bfloat2>(xv.x), p1 = as_type<bfloat2>(xv.y);
            const bfloat2 p2 = as_type<bfloat2>(xv.z), p3 = as_type<bfloat2>(xv.w);
            const float4 lo = float4(float(p0.x), float(p0.y), float(p1.x), float(p1.y));
            const float4 hi = float4(float(p2.x), float(p2.y), float(p3.x), float(p3.y));
            xf[c * 2u] = lo;
            xf[c * 2u + 1u] = hi;
            const float4 s = lo + hi;
            sum += (s.x + s.y) + (s.z + s.w);
        }
        const float sg_s = simd_sum(sum);
        if (lane == 0u) sg_buf[sgid] = sg_s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float mean = ((sg_buf[0] + sg_buf[1]) + (sg_buf[2] + sg_buf[3])) * (1.0f / 3072.0f);

        float vsq = 0.0f;
        #pragma unroll
        for (uint c = 0u; c < 6u; ++c) {
            xf[c] -= mean;
            vsq += dot(xf[c], xf[c]);
        }
        const float sg_v = simd_sum(vsq);
        if (lane == 0u) sg_buf[4u + sgid] = sg_v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv_std = rsqrt(((sg_buf[4] + sg_buf[5]) + (sg_buf[6] + sg_buf[7])) * (1.0f / 3072.0f) + a.eps);

        #pragma unroll
        for (uint c = 0u; c < 3u; ++c) {
            const uint idx = tid + c * 128u;
            const uint4 wv = w4[idx], bv = b4[idx];
            const bfloat2 w0 = as_type<bfloat2>(wv.x), w1 = as_type<bfloat2>(wv.y), w2 = as_type<bfloat2>(wv.z), w3 = as_type<bfloat2>(wv.w);
            const bfloat2 bi0 = as_type<bfloat2>(bv.x), bi1 = as_type<bfloat2>(bv.y), bi2 = as_type<bfloat2>(bv.z), bi3 = as_type<bfloat2>(bv.w);
            const float4 wf0 = float4(float(w0.x), float(w0.y), float(w1.x), float(w1.y));
            const float4 wf1 = float4(float(w2.x), float(w2.y), float(w3.x), float(w3.y));
            const float4 bf0 = float4(float(bi0.x), float(bi0.y), float(bi1.x), float(bi1.y));
            const float4 bf1 = float4(float(bi2.x), float(bi2.y), float(bi3.x), float(bi3.y));
            const uint4 ov = nc_pack8_bf16(fma(xf[c * 2u] * inv_std, wf0, bf0),
                                           fma(xf[c * 2u + 1u] * inv_std, wf1, bf1));
            if (a.write_plain != 0u) y4[idx] = ov;
            if (a.rht_seed != 0u) yr4[idx] = nc_fwht128_u4(ov, a.rht_seed, idx * 8u, sub);
        }
        return;
    }

    // General path for arbitrary D
    float sum = 0.0f;
    for (uint i = tid; i < a.dim; i += 128u) sum += float(x_ptr[i]);
    const float sg_s = simd_sum(sum);
    if (lane == 0u) sg_buf[sgid] = sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mean = ((sg_buf[0] + sg_buf[1]) + (sg_buf[2] + sg_buf[3])) / float(a.dim);

    float vsq = 0.0f;
    for (uint i = tid; i < a.dim; i += 128u) {
        const float d = float(x_ptr[i]) - mean;
        vsq = fma(d, d, vsq);
    }
    const float sg_v = simd_sum(vsq);
    if (lane == 0u) sg_buf[4u + sgid] = sg_v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_std = rsqrt(((sg_buf[4] + sg_buf[5]) + (sg_buf[6] + sg_buf[7])) / float(a.dim) + a.eps);

    if ((a.dim & 7u) == 0u && a.rht_seed != 0u) {
        const uint nv = a.dim >> 3u;
        const device uint4* x4 = (const device uint4*)x_ptr;
        const device uint4* w4 = (const device uint4*)W;
        const device uint4* b4 = (const device uint4*)B;
        device uint4* y4 = (device uint4*)y_ptr;
        device uint4* yr4 = (device uint4*)yr_ptr;
        for (uint base = 0u; base < nv; base += 128u) {
            const uint idx = base + tid;
            const bool in_b = (idx < nv);
            uint4 ov = uint4(0u);
            if (in_b) {
                const uint4 xv = x4[idx], wv = w4[idx], bv = b4[idx];
                const bfloat2 p0 = as_type<bfloat2>(xv.x), p1 = as_type<bfloat2>(xv.y), p2 = as_type<bfloat2>(xv.z), p3 = as_type<bfloat2>(xv.w);
                const bfloat2 w0 = as_type<bfloat2>(wv.x), w1 = as_type<bfloat2>(wv.y), w2 = as_type<bfloat2>(wv.z), w3 = as_type<bfloat2>(wv.w);
                const bfloat2 bi0 = as_type<bfloat2>(bv.x), bi1 = as_type<bfloat2>(bv.y), bi2 = as_type<bfloat2>(bv.z), bi3 = as_type<bfloat2>(bv.w);
                const float4 d0 = float4(float(p0.x), float(p0.y), float(p1.x), float(p1.y)) - mean;
                const float4 d1 = float4(float(p2.x), float(p2.y), float(p3.x), float(p3.y)) - mean;
                const float4 wf0 = float4(float(w0.x), float(w0.y), float(w1.x), float(w1.y));
                const float4 wf1 = float4(float(w2.x), float(w2.y), float(w3.x), float(w3.y));
                const float4 bf0 = float4(float(bi0.x), float(bi0.y), float(bi1.x), float(bi1.y));
                const float4 bf1 = float4(float(bi2.x), float(bi2.y), float(bi3.x), float(bi3.y));
                ov = nc_pack8_bf16(fma(d0 * inv_std, wf0, bf0), fma(d1 * inv_std, wf1, bf1));
                if (a.write_plain != 0u) y4[idx] = ov;
            }
            const uint4 rv = nc_fwht128_u4(ov, a.rht_seed, idx * 8u, sub);
            if (in_b) yr4[idx] = rv;
        }
    } else {
        for (uint i = tid; i < a.dim; i += 128u) {
            y_ptr[i] = bfloat(fma((float(x_ptr[i]) - mean) * inv_std, float(W[i]), float(B[i])));
        }
    }
}

// 1.7 Standalone 1D Randomized Hadamard-128 (K % 128 == 0, arbitrary M >= 1, in-place safe)
// Grid: (ceil((K/128) / (TG_x/16)), M, 1), TG: (TG_x, 1, 1) (TG_x multiple of 32)
kernel void nc_rht128_transform(
    const device bfloat* X [[buffer(0)]],
    device bfloat* Y [[buffer(1)]],
    constant NcRht128Args& a [[buffer(2)]],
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
    const uint4 yv = nc_fwht128_u4(xv, a.seed, blk * 128u + sub * 8u, sub);
    if (blk < num_blocks) {
        ((device uint4*)Y)[u4_off] = yv;
    }
}

// 1.8 Elementwise BF16 Residual Add: dst = bf16(float(a) + float(b))
// Grid: ((M * dim / 8 + 255) / 256, 1, 1), TG: (256, 1, 1)
kernel void nc_add_bf16(
    const device bfloat* A [[buffer(0)]],
    const device bfloat* B [[buffer(1)]],
    device bfloat* Dst [[buffer(2)]],
    constant NcElemArgs& a [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    const ulong total = ulong(a.M) * ulong(a.dim);
    if ((a.dim & 7u) == 0u) {
        const ulong n_vec = total >> 3u;
        if (ulong(gid) >= n_vec) return;
        ((device uint4*)Dst)[gid] = nc_add_u4_bf16(((const device uint4*)A)[gid],
                                                   ((const device uint4*)B)[gid]);
    } else {
        if (ulong(gid) >= total) return;
        Dst[gid] = bfloat(float(A[gid]) + float(B[gid]));
    }
}

// ============================================================================
// SECTION 2: Dense Trunk Linear Kernels
//   2A. BF16 (arbitrary K incl. Pixtral K=588, M=1, M=2..4, NAX M>=5)
//   2B. RHT128_LM5_G128 (M=1 NR=2/NR=1/Split-K, M=2..4, NAX M>=5)
//   2C. AFFINE6_G64 / AFFINE8_G64 / AFFINE4_G64 (M=1..4 + NAX + lm_head FP32 & fused argmax)
//   2D. ClampedReLU2 MLP + Compaction + AFFINE6_G64_T_INLINE (sparse decode + dense NAX prefill)
//   2E. Deterministic GPU Argmax (2-stage + single-pass)
// ============================================================================

// --- 2A. BF16 Linear ---

// Grid: ((N + 7) / 8, 1, 1), TG: (128, 1, 1), TG-SRAM: 0 B
kernel void nc_linear_bf16_gemv_m1(
    const device bfloat* X [[buffer(0)]],
    const device bfloat* W [[buffer(1)]],
    const device bfloat* epi_vec [[buffer(2)]],
    const device bfloat* aux_in [[buffer(3)]],
    device bfloat* Y_bf16 [[buffer(4)]],
    device float* Y_f32 [[buffer(5)]],
    constant NcLinearArgs& a [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint row0 = tgid * 8u + sgid * 2u;
    if (row0 >= a.N || a.M == 0u) return;
    const uint row1 = row0 + 1u;
    const bool row1_valid = (row1 < a.N);

    const device bfloat* w0_b = W + ulong(row0) * ulong(a.K);
    const device bfloat* w1_b = row1_valid ? (w0_b + ulong(a.K)) : w0_b;

    float a0 = 0.0f, a1 = 0.0f;
    if ((a.K & 7u) == 0u) {
        const uint k_vec = a.K >> 3u;
        const device uint4* x4 = (const device uint4*)X;
        const device uint4* w0 = (const device uint4*)w0_b;
        const device uint4* w1 = (const device uint4*)w1_b;
        for (uint kv = lane; kv < k_vec; kv += 32u) {
            const uint4 xv = x4[kv];
            a0 += nc_dot_bf16_8(xv, w0[kv]);
            if (row1_valid) a1 += nc_dot_bf16_8(xv, w1[kv]);
        }
    } else {
        for (uint k = lane; k < a.K; k += 32u) {
            const float xv = float(X[k]);
            a0 = fma(xv, float(w0_b[k]), a0);
            if (row1_valid) a1 = fma(xv, float(w1_b[k]), a1);
        }
    }

    const float s0 = simd_sum(a0);
    if (lane == 0u) nc_linear_store_epilogue(s0, 0u, row0, epi_vec, aux_in, Y_bf16, Y_f32, a);
    if (row1_valid) {
        const float s1 = simd_sum(a1);
        if (lane == 0u) nc_linear_store_epilogue(s1, 0u, row1, epi_vec, aux_in, Y_bf16, Y_f32, a);
    }
}

// Small-N Split-K BF16 GEMV M=1..4 (for N <= 512: w_decay_beta [96, 3072], idx_wk [132, 3072], router [512, 3072])
// 0-ULP bit-exact identical between M=1 and M=2..4 AND high occupancy (N TGs instead of N/8)!
// Grid: (N, 1, 1), TG: (128, 1, 1), TG-SRAM: 16 B
kernel void nc_linear_bf16_gemv_sk_m1(
    const device bfloat* X [[buffer(0)]],
    const device bfloat* W [[buffer(1)]],
    const device bfloat* epi_vec [[buffer(2)]],
    const device bfloat* aux_in [[buffer(3)]],
    device bfloat* Y_bf16 [[buffer(4)]],
    device float* Y_f32 [[buffer(5)]],
    constant NcLinearArgs& a [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint row = tgid;
    if (row >= a.N || a.M == 0u) return;

    const device bfloat* w_b = W + ulong(row) * ulong(a.K);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    if ((a.K & 7u) == 0u) {
        const uint k_vec = a.K >> 3u;
        const ulong stride_u4 = ulong(k_vec);
        const device uint4* x4 = (const device uint4*)X;
        const device uint4* w4 = (const device uint4*)w_b;
        for (uint kv = tid; kv < k_vec; kv += 128u) {
            const uint4 wv = w4[kv];
            a0 += nc_dot_bf16_8(x4[kv], wv);
            if (1u < a.M) a1 += nc_dot_bf16_8(x4[stride_u4 + ulong(kv)], wv);
            if (2u < a.M) a2 += nc_dot_bf16_8(x4[stride_u4 * 2ULL + ulong(kv)], wv);
            if (3u < a.M) a3 += nc_dot_bf16_8(x4[stride_u4 * 3ULL + ulong(kv)], wv);
        }
    } else {
        const ulong stride_k = ulong(a.K);
        for (uint k = tid; k < a.K; k += 128u) {
            const float wv = float(w_b[k]);
            a0 = fma(float(X[k]), wv, a0);
            if (1u < a.M) a1 = fma(float(X[stride_k + ulong(k)]), wv, a1);
            if (2u < a.M) a2 = fma(float(X[stride_k * 2ULL + ulong(k)]), wv, a2);
            if (3u < a.M) a3 = fma(float(X[stride_k * 3ULL + ulong(k)]), wv, a3);
        }
    }

    threadgroup float sg_s[4];
    #define NC_BF16_SK_EMIT(MIDX, V)                                                                  \
        do {                                                                                          \
            const float s = simd_sum((V));                                                            \
            if (lane == 0u) sg_s[sgid] = s;                                                           \
            threadgroup_barrier(mem_flags::mem_threadgroup);                                          \
            if (tid == 0u) {                                                                          \
                nc_linear_store_epilogue((sg_s[0] + sg_s[1]) + (sg_s[2] + sg_s[3]), (MIDX), row,      \
                                         epi_vec, aux_in, Y_bf16, Y_f32, a);                          \
            }                                                                                         \
            if ((MIDX) + 1u < a.M) threadgroup_barrier(mem_flags::mem_threadgroup);                   \
        } while (0)
    NC_BF16_SK_EMIT(0u, a0);
    if (1u < a.M) NC_BF16_SK_EMIT(1u, a1);
    if (2u < a.M) NC_BF16_SK_EMIT(2u, a2);
    if (3u < a.M) NC_BF16_SK_EMIT(3u, a3);
    #undef NC_BF16_SK_EMIT
}

// Grid: ((N + 7) / 8, 1, 1), TG: (128, 1, 1), TG-SRAM: 0 B
kernel void nc_linear_bf16_gemv_m4(
    const device bfloat* X [[buffer(0)]],
    const device bfloat* W [[buffer(1)]],
    const device bfloat* epi_vec [[buffer(2)]],
    const device bfloat* aux_in [[buffer(3)]],
    device bfloat* Y_bf16 [[buffer(4)]],
    device float* Y_f32 [[buffer(5)]],
    constant NcLinearArgs& a [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint row0 = tgid * 8u + sgid * 2u;
    if (row0 >= a.N || a.M == 0u) return;
    const uint row1 = row0 + 1u;
    const bool row1_valid = (row1 < a.N);

    const device bfloat* w0_b = W + ulong(row0) * ulong(a.K);
    const device bfloat* w1_b = row1_valid ? (w0_b + ulong(a.K)) : w0_b;

    float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
    float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;

    if ((a.K & 7u) == 0u) {
        const uint k_vec = a.K >> 3u;
        const device uint4* x4 = (const device uint4*)X;
        const device uint4* w0 = (const device uint4*)w0_b;
        const device uint4* w1 = (const device uint4*)w1_b;
        for (uint kv = lane; kv < k_vec; kv += 32u) {
            const uint4 wv0 = w0[kv];
            const uint4 wv1 = w1[kv];
            const uint4 xv0 = x4[kv];
            const uint4 xv1 = (1u < a.M) ? x4[ulong(k_vec) * 1ULL + kv] : uint4(0u);
            const uint4 xv2 = (2u < a.M) ? x4[ulong(k_vec) * 2ULL + kv] : uint4(0u);
            const uint4 xv3 = (3u < a.M) ? x4[ulong(k_vec) * 3ULL + kv] : uint4(0u);
            a00 += nc_dot_bf16_8(xv0, wv0);
            if (1u < a.M) a01 += nc_dot_bf16_8(xv1, wv0);
            if (2u < a.M) a02 += nc_dot_bf16_8(xv2, wv0);
            if (3u < a.M) a03 += nc_dot_bf16_8(xv3, wv0);
            if (row1_valid) {
                a10 += nc_dot_bf16_8(xv0, wv1);
                if (1u < a.M) a11 += nc_dot_bf16_8(xv1, wv1);
                if (2u < a.M) a12 += nc_dot_bf16_8(xv2, wv1);
                if (3u < a.M) a13 += nc_dot_bf16_8(xv3, wv1);
            }
        }
    } else {
        for (uint k = lane; k < a.K; k += 32u) {
            const float wv0 = float(w0_b[k]);
            const float wv1 = float(w1_b[k]);
            const float xv0 = float(X[k]);
            const float xv1 = (1u < a.M) ? float(X[ulong(a.K) * 1ULL + k]) : 0.0f;
            const float xv2 = (2u < a.M) ? float(X[ulong(a.K) * 2ULL + k]) : 0.0f;
            const float xv3 = (3u < a.M) ? float(X[ulong(a.K) * 3ULL + k]) : 0.0f;
            a00 = fma(xv0, wv0, a00);
            if (1u < a.M) a01 = fma(xv1, wv0, a01);
            if (2u < a.M) a02 = fma(xv2, wv0, a02);
            if (3u < a.M) a03 = fma(xv3, wv0, a03);
            if (row1_valid) {
                a10 = fma(xv0, wv1, a10);
                if (1u < a.M) a11 = fma(xv1, wv1, a11);
                if (2u < a.M) a12 = fma(xv2, wv1, a12);
                if (3u < a.M) a13 = fma(xv3, wv1, a13);
            }
        }
    }

    #define NC_STORE_M4(MIDX, V0, V1)                                                                \
        do {                                                                                         \
            const float s0 = simd_sum((V0));                                                         \
            if (lane == 0u) nc_linear_store_epilogue(s0, (MIDX), row0, epi_vec, aux_in, Y_bf16, Y_f32, a); \
            if (row1_valid) {                                                                        \
                const float s1 = simd_sum((V1));                                                     \
                if (lane == 0u) nc_linear_store_epilogue(s1, (MIDX), row1, epi_vec, aux_in, Y_bf16, Y_f32, a); \
            }                                                                                        \
        } while (0)
    NC_STORE_M4(0u, a00, a10);
    if (1u < a.M) NC_STORE_M4(1u, a01, a11);
    if (2u < a.M) NC_STORE_M4(2u, a02, a12);
    if (3u < a.M) NC_STORE_M4(3u, a03, a13);
    #undef NC_STORE_M4
}

template <int BM>
inline void nc_linear_bf16_nax_impl(
    device bfloat* X,
    device bfloat* W,
    const device bfloat* epi_vec,
    const device bfloat* aux_in,
    device bfloat* Y_bf16,
    device float* Y_f32,
    constant NcLinearArgs& a,
    uint2 tgid
) {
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
                nc_linear_store_epilogue(acc[i], uint(m), uint(n), epi_vec, aux_in, Y_bf16, Y_f32, a);
            }
        }
    }
}

kernel void nc_linear_bf16_nax_m32(
    device bfloat* X [[buffer(0)]], device bfloat* W [[buffer(1)]],
    const device bfloat* epi_vec [[buffer(2)]], const device bfloat* aux_in [[buffer(3)]],
    device bfloat* Y_bf16 [[buffer(4)]], device float* Y_f32 [[buffer(5)]],
    constant NcLinearArgs& a [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]]
) { nc_linear_bf16_nax_impl<32>(X, W, epi_vec, aux_in, Y_bf16, Y_f32, a, tgid); }

kernel void nc_linear_bf16_nax_m64(
    device bfloat* X [[buffer(0)]], device bfloat* W [[buffer(1)]],
    const device bfloat* epi_vec [[buffer(2)]], const device bfloat* aux_in [[buffer(3)]],
    device bfloat* Y_bf16 [[buffer(4)]], device float* Y_f32 [[buffer(5)]],
    constant NcLinearArgs& a [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]]
) { nc_linear_bf16_nax_impl<64>(X, W, epi_vec, aux_in, Y_bf16, Y_f32, a, tgid); }

// --- 2B. RHT128_LM5_G128 Linear (exact Engine 7 ABI v2) ---

static inline __attribute__((always_inline)) float nc_dot_lm5_32(
    const threadgroup float* lut, const device uint4* x4_base, uint4 lo, uint hi32, float sc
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
        nc_unpack_lm5_8_bf16_smem(lut, lw_arr[c], (hi32 >> (c * 8u)) & 0xFFu, sc, w0, w1);
        acc += dot(xfa, w0) + dot(xfb, w1);
    }
    return acc;
}

// Grid: ((N + 7) / 8, 1, 1), TG: (128, 1, 1), TG-SRAM: 128 B
kernel void nc_linear_lm5_gemv_m1(
    const device bfloat* X [[buffer(0)]],
    const device uint4* W_q4 [[buffer(1)]],
    const device half* W_sb [[buffer(2)]],
    const device bfloat* epi_vec [[buffer(3)]],
    const device bfloat* aux_in [[buffer(4)]],
    device bfloat* Y_bf16 [[buffer(5)]],
    device float* Y_f32 [[buffer(6)]],
    constant NcLinearArgs& a [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float lut[32];
    if (tid < 32u) lut[tid] = kNcLm5Codebook[tid];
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

    const uint q = lane & 3u;
    float a0 = 0.0f, a1 = 0.0f;

    for (uint kbase = 0u; kbase < K; kbase += 1024u) {
        const uint k0 = kbase + lane * 32u;
        if (k0 < K) {
            const uint g = k0 >> 7u;
            const device uint4* g0 = w_row0 + ulong(g) * 5ULL;
            const device uint4* g1 = w_row1 + ulong(g) * 5ULL;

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
                nc_unpack_lm5_8_bf16_smem(lut, l0[c], (hi0 >> (c * 8u)) & 0xFFu, sc0, w0a, w0b);
                a0 += dot(xfa, w0a) + dot(xfb, w0b);
                if (row1_valid) {
                    float4 w1a, w1b;
                    nc_unpack_lm5_8_bf16_smem(lut, l1[c], (hi1 >> (c * 8u)) & 0xFFu, sc1, w1a, w1b);
                    a1 += dot(xfa, w1a) + dot(xfb, w1b);
                }
            }
        }
    }

    const float s0 = simd_sum(a0);
    if (lane == 0u) nc_linear_store_epilogue(s0, 0u, row0, epi_vec, aux_in, Y_bf16, Y_f32, a);
    if (row1_valid) {
        const float s1 = simd_sum(a1);
        if (lane == 0u) nc_linear_store_epilogue(s1, 0u, row1, epi_vec, aux_in, Y_bf16, Y_f32, a);
    }
}

// High-occupancy NR=1 LM5 GEMV M=1 (4 rows/TG -> 768 TGs for N=3072)
// Grid: ((N + 3) / 4, 1, 1), TG: (128, 1, 1), TG-SRAM: 128 B
kernel void nc_linear_lm5_gemv_nr1_m1(
    const device bfloat* X [[buffer(0)]],
    const device uint4* W_q4 [[buffer(1)]],
    const device half* W_sb [[buffer(2)]],
    const device bfloat* epi_vec [[buffer(3)]],
    const device bfloat* aux_in [[buffer(4)]],
    device bfloat* Y_bf16 [[buffer(5)]],
    device float* Y_f32 [[buffer(6)]],
    constant NcLinearArgs& a [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float lut[32];
    if (tid < 32u) lut[tid] = kNcLm5Codebook[tid];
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
            acc += nc_dot_lm5_32(lut, x4 + ulong(k0 >> 3u), grp[q],
                                 ((const device uint*)(grp + 4u))[q], float(sb_row[g]));
        }
    }
    const float s = simd_sum(acc);
    if (lane == 0u) nc_linear_store_epilogue(s, 0u, row, epi_vec, aux_in, Y_bf16, Y_f32, a);
}

// Small-N Split-K LM5 GEMV M=1..4 (for N <= 768, e.g. routed_expert_down_proj [768, 3072], idx.wq_b [512, 3072])
// 0-ULP bit-exact identical between M=1 and M=2..4 AND unpacks weights once across M=1..4!
// Grid: (N, 1, 1), TG: (96, 1, 1), TG-SRAM: 140 B
kernel void nc_linear_lm5_gemv_sk_m1(
    const device bfloat* X [[buffer(0)]],
    const device uint4* W_q4 [[buffer(1)]],
    const device half* W_sb [[buffer(2)]],
    const device bfloat* epi_vec [[buffer(3)]],
    const device bfloat* aux_in [[buffer(4)]],
    device bfloat* Y_bf16 [[buffer(5)]],
    device float* Y_f32 [[buffer(6)]],
    constant NcLinearArgs& a [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float lut[32];
    if (tid < 32u) lut[tid] = kNcLm5Codebook[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint row = tgid;
    if (row >= a.N || a.M == 0u) return;

    const uint n_grp = a.K >> 7u;
    const uint n_qtr = a.K >> 5u;
    const ulong stride_u4 = ulong(a.K >> 3u);
    const device uint4* x4 = (const device uint4*)X;
    const device uint4* w_row = W_q4 + ulong(row) * ulong(n_grp) * 5ULL;
    const device half* sb_row = W_sb + ulong(row) * ulong(n_grp);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint qi = tid; qi < n_qtr; qi += 96u) {
        const uint g = qi >> 2u;
        const uint q = qi & 3u;
        const device uint4* grp = w_row + ulong(g) * 5ULL;
        const uint4 lo = grp[q];
        const uint  hi = ((const device uint*)(grp + 4u))[q];
        const float sc = float(sb_row[g]);
        const uint lw[4] = {lo.x, lo.y, lo.z, lo.w};
        const ulong x_u4_base = ulong(qi) * 4ULL;
        #pragma unroll
        for (uint c = 0u; c < 4u; ++c) {
            float4 wa, wb;
            nc_unpack_lm5_8_bf16_smem(lut, lw[c], (hi >> (c * 8u)) & 0xFFu, sc, wa, wb);
            const ulong xc = x_u4_base + ulong(c);
            #define NC_LM5_SK_TOK(U4_IDX, AM)                                                        \
                do {                                                                                 \
                    const uint4 xv = x4[(U4_IDX)];                                                   \
                    const bfloat2 b0 = as_type<bfloat2>(xv.x), b1 = as_type<bfloat2>(xv.y);          \
                    const bfloat2 b2 = as_type<bfloat2>(xv.z), b3 = as_type<bfloat2>(xv.w);          \
                    const float4 xfa = float4(float(b0.x), float(b0.y), float(b1.x), float(b1.y));   \
                    const float4 xfb = float4(float(b2.x), float(b2.y), float(b3.x), float(b3.y));   \
                    (AM) += dot(xfa, wa) + dot(xfb, wb);                                             \
                } while (0)
            NC_LM5_SK_TOK(xc, a0);
            if (1u < a.M) NC_LM5_SK_TOK(xc + stride_u4,        a1);
            if (2u < a.M) NC_LM5_SK_TOK(xc + stride_u4 * 2ULL, a2);
            if (3u < a.M) NC_LM5_SK_TOK(xc + stride_u4 * 3ULL, a3);
            #undef NC_LM5_SK_TOK
        }
    }

    threadgroup float sg_s[3];
    #define NC_LM5_SK_EMIT(MIDX, V)                                                                   \
        do {                                                                                          \
            const float s = simd_sum((V));                                                            \
            if (lane == 0u) sg_s[sgid] = s;                                                           \
            threadgroup_barrier(mem_flags::mem_threadgroup);                                          \
            if (tid == 0u) {                                                                          \
                nc_linear_store_epilogue((sg_s[0] + sg_s[1]) + sg_s[2], (MIDX), row,                  \
                                         epi_vec, aux_in, Y_bf16, Y_f32, a);                          \
            }                                                                                         \
            if ((MIDX) + 1u < a.M) threadgroup_barrier(mem_flags::mem_threadgroup);                   \
        } while (0)
    NC_LM5_SK_EMIT(0u, a0);
    if (1u < a.M) NC_LM5_SK_EMIT(1u, a1);
    if (2u < a.M) NC_LM5_SK_EMIT(2u, a2);
    if (3u < a.M) NC_LM5_SK_EMIT(3u, a3);
    #undef NC_LM5_SK_EMIT
}

// Unpack-once LM5 GEMV M=2..4 (1 row/SG -> lowest register pressure & fastest on M5 Max!)
// 0-ULP bit-exact identical to nc_linear_lm5_gemv_m1 / nr1_m1!
// Grid: ((N + 3) / 4, 1, 1), TG: (128, 1, 1), TG-SRAM: 128 B
kernel void nc_linear_lm5_gemv_m4(
    const device bfloat* X [[buffer(0)]],
    const device uint4* W_q4 [[buffer(1)]],
    const device half* W_sb [[buffer(2)]],
    const device bfloat* epi_vec [[buffer(3)]],
    const device bfloat* aux_in [[buffer(4)]],
    device bfloat* Y_bf16 [[buffer(5)]],
    device float* Y_f32 [[buffer(6)]],
    constant NcLinearArgs& a [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float lut[32];
    if (tid < 32u) lut[tid] = kNcLm5Codebook[tid];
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
                nc_unpack_lm5_8_bf16_smem(lut, lw[c], (hi >> (c * 8u)) & 0xFFu, sc, wa, wb);
                const ulong xc = x_u4_base + ulong(c);
                #define NC_LM5_UO_TOK(U4_IDX, AM)                                                    \
                    do {                                                                             \
                        const uint4 xv = x4[(U4_IDX)];                                               \
                        const bfloat2 b0 = as_type<bfloat2>(xv.x), b1 = as_type<bfloat2>(xv.y);      \
                        const bfloat2 b2 = as_type<bfloat2>(xv.z), b3 = as_type<bfloat2>(xv.w);      \
                        const float4 xfa = float4(float(b0.x), float(b0.y), float(b1.x), float(b1.y)); \
                        const float4 xfb = float4(float(b2.x), float(b2.y), float(b3.x), float(b3.y)); \
                        (AM) += dot(xfa, wa) + dot(xfb, wb);                                         \
                    } while (0)
                NC_LM5_UO_TOK(xc, a0);
                if (1u < a.M) NC_LM5_UO_TOK(xc + stride_u4,        a1);
                if (2u < a.M) NC_LM5_UO_TOK(xc + stride_u4 * 2ULL, a2);
                if (3u < a.M) NC_LM5_UO_TOK(xc + stride_u4 * 3ULL, a3);
                #undef NC_LM5_UO_TOK
            }
        }
    }

    #define NC_LM5_STORE(MIDX, V) \
        do { const float s = simd_sum((V)); if (lane == 0u) nc_linear_store_epilogue(s, (MIDX), row, epi_vec, aux_in, Y_bf16, Y_f32, a); } while (0)
    NC_LM5_STORE(0u, a0);
    if (1u < a.M) NC_LM5_STORE(1u, a1);
    if (2u < a.M) NC_LM5_STORE(2u, a2);
    if (3u < a.M) NC_LM5_STORE(3u, a3);
    #undef NC_LM5_STORE
}

// Software-pipelined on-the-fly BF16 NAX for RHT128_LM5_G128 (BM=32/64, BN=64, BK=64, 8 KiB TG-SRAM)
template <int BM>
inline void nc_linear_lm5_nax_impl(
    device bfloat* X,
    const device uint4* W_q4,
    const device half* W_sb,
    const device bfloat* epi_vec,
    const device bfloat* aux_in,
    device bfloat* Y_bf16,
    device float* Y_f32,
    constant NcLinearArgs& a,
    threadgroup uint4* B_u4,
    uint2 tgid,
    uint tid
) {
    constexpr int BN = 64, BK = 64;
    const int M = int(a.M), N = int(a.N), K = int(a.K);
    const int m0 = int(tgid.y) * BM;
    const int n0 = int(tgid.x) * BN;
    if (m0 >= M || n0 >= N) return;

    const uint n_ktiles = a.K >> 6u;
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

    const uint ln = tid >> 1u;
    const uint half_i = tid & 1u;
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
                nc_unpack_lm5_8(lw[c], (hi32 >> (c * 8u)) & 0xFFu, c0, c1);
                dst4[c] = nc_pack8_bf16(c0 * sc, c1 * sc);
            }
        } else {
            dst4[0] = uint4(0u); dst4[1] = uint4(0u); dst4[2] = uint4(0u); dst4[3] = uint4(0u);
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
                nc_linear_store_epilogue(acc[i], uint(m), uint(n), epi_vec, aux_in, Y_bf16, Y_f32, a);
            }
        }
    }
}

kernel void nc_linear_lm5_nax_m32(
    device bfloat* X [[buffer(0)]], const device uint4* W_q4 [[buffer(1)]], const device half* W_sb [[buffer(2)]],
    const device bfloat* epi_vec [[buffer(3)]], const device bfloat* aux_in [[buffer(4)]],
    device bfloat* Y_bf16 [[buffer(5)]], device float* Y_f32 [[buffer(6)]],
    constant NcLinearArgs& a [[buffer(7)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup uint4 B_u4[(64 * 64) / 8]; nc_linear_lm5_nax_impl<32>(X, W_q4, W_sb, epi_vec, aux_in, Y_bf16, Y_f32, a, B_u4, tgid, tid); }

kernel void nc_linear_lm5_nax_m64(
    device bfloat* X [[buffer(0)]], const device uint4* W_q4 [[buffer(1)]], const device half* W_sb [[buffer(2)]],
    const device bfloat* epi_vec [[buffer(3)]], const device bfloat* aux_in [[buffer(4)]],
    device bfloat* Y_bf16 [[buffer(5)]], device float* Y_f32 [[buffer(6)]],
    constant NcLinearArgs& a [[buffer(7)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup uint4 B_u4[(64 * 64) / 8]; nc_linear_lm5_nax_impl<64>(X, W_q4, W_sb, epi_vec, aux_in, Y_bf16, Y_f32, a, B_u4, tgid, tid); }

// --- 2C. AFFINE6_G64 / AFFINE8_G64 / AFFINE4_G64 Linear & Fused lm_head Argmax ---

// High-occupancy NR=1 AFFINE6_G64 GEMV M=1 (4 rows/TG -> 560+ GB/s on lm_head [262144, 3072]!)
// Matches nc_linear_a6_gemv_m4 32-element d/sx accumulation bit-for-bit!
// Grid: ((N + 3) / 4, 1, 1), TG: (128, 1, 1), TG-SRAM: 0 B
kernel void nc_linear_a6_gemv_m1(
    const device bfloat* X [[buffer(0)]],
    const device uint4* W_q4 [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    const device bfloat* epi_vec [[buffer(3)]],
    const device bfloat* aux_in [[buffer(4)]],
    device bfloat* Y_bf16 [[buffer(5)]],
    device float* Y_f32 [[buffer(6)]],
    constant NcLinearArgs& a [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint row = tgid * 4u + sgid;
    if (row >= a.N || a.M == 0u) return;

    const uint K = a.K;
    const uint n_grp = K >> 6u;
    const ulong row_u4 = ulong(n_grp) * 3ULL;
    const device uint4* x4 = (const device uint4*)X;
    const device uint4* w_row = W_q4 + ulong(row) * row_u4;
    const device uint* sb_row = (const device uint*)(W_sb + ulong(row) * ulong(n_grp));

    const uint half_i = lane & 1u;
    float acc = 0.0f;

    for (uint kbase = 0u; kbase < K; kbase += 1024u) {
        const uint k0 = kbase + lane * 32u;
        if (k0 < K) {
            const uint g = k0 >> 6u;
            const device uint4* g0 = w_row + ulong(g) * 3ULL;
            const uint4 lo0 = g0[half_i];
            const uint2 hi0 = ((const device uint2*)(g0 + 2u))[half_i];
            const float2 sb0 = nc_unpack_sb_u32(sb_row[g]);

            const uint lo_arr[4] = {lo0.x, lo0.y, lo0.z, lo0.w};
            const uint hi_arr[4] = {hi0.x & 0xFFFFu, hi0.x >> 16u, hi0.y & 0xFFFFu, hi0.y >> 16u};
            const ulong x_u4_base = ulong(k0 >> 3u);
            float d0 = 0.0f, sx0 = 0.0f;
            #pragma unroll
            for (uint c = 0u; c < 4u; ++c) {
                float4 qa, qb;
                nc_unpack_a6_8_f4(lo_arr[c], hi_arr[c], qa, qb);
                const uint4 xv = x4[x_u4_base + ulong(c)];
                const bfloat2 b0 = as_type<bfloat2>(xv.x), b1 = as_type<bfloat2>(xv.y);
                const bfloat2 b2 = as_type<bfloat2>(xv.z), b3 = as_type<bfloat2>(xv.w);
                const float4 xfa = float4(float(b0.x), float(b0.y), float(b1.x), float(b1.y));
                const float4 xfb = float4(float(b2.x), float(b2.y), float(b3.x), float(b3.y));
                const float4 xs = xfa + xfb;
                sx0 += (xs.x + xs.y) + (xs.z + xs.w);
                d0  += dot(xfa, qa) + dot(xfb, qb);
            }
            acc = fma(d0, sb0.x, fma(sx0, sb0.y, acc));
        }
    }
    const float s = simd_sum(acc);
    if (lane == 0u) nc_linear_store_epilogue(s, 0u, row, epi_vec, aux_in, Y_bf16, Y_f32, a);
}

// Fused AFFINE6_G64 lm_head + Stage-1 Argmax (M == 1): matches nc_linear_a6_gemv_m4 0-ULP!
// Grid: ((N + 63) / 64, 1, 1), TG: (128, 1, 1), TG-SRAM: 32 B
kernel void nc_lm_head_a6_argmax_stage1_m1(
    const device bfloat* X [[buffer(0)]],
    const device uint4* W_q4 [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    device NcArgmaxPair* partials [[buffer(3)]],
    constant NcLinearArgs& a [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint K = a.K;
    const uint n_grp = K >> 6u;
    const ulong row_u4 = ulong(n_grp) * 3ULL;
    const device uint4* x4 = (const device uint4*)X;
    const uint half_i = lane & 1u;

    float best_v = -INFINITY;
    uint best_i = 0u;

    for (uint r_iter = 0u; r_iter < 16u; ++r_iter) {
        const uint row = tgid * 64u + r_iter * 4u + sgid;
        if (row >= a.N) break;
        const device uint4* w_row = W_q4 + ulong(row) * row_u4;
        const device uint* sb_row = (const device uint*)(W_sb + ulong(row) * ulong(n_grp));
        float acc = 0.0f;
        for (uint kbase = 0u; kbase < K; kbase += 1024u) {
            const uint k0 = kbase + lane * 32u;
            if (k0 < K) {
                const uint g = k0 >> 6u;
                const device uint4* g0 = w_row + ulong(g) * 3ULL;
                const uint4 lo0 = g0[half_i];
                const uint2 hi0 = ((const device uint2*)(g0 + 2u))[half_i];
                const float2 sb0 = nc_unpack_sb_u32(sb_row[g]);
                const uint lo_arr[4] = {lo0.x, lo0.y, lo0.z, lo0.w};
                const uint hi_arr[4] = {hi0.x & 0xFFFFu, hi0.x >> 16u, hi0.y & 0xFFFFu, hi0.y >> 16u};
                const ulong x_u4_base = ulong(k0 >> 3u);
                float d0 = 0.0f, sx0 = 0.0f;
                #pragma unroll
                for (uint c = 0u; c < 4u; ++c) {
                    float4 qa, qb;
                    nc_unpack_a6_8_f4(lo_arr[c], hi_arr[c], qa, qb);
                    const uint4 xv = x4[x_u4_base + ulong(c)];
                    const bfloat2 b0 = as_type<bfloat2>(xv.x), b1 = as_type<bfloat2>(xv.y);
                    const bfloat2 b2 = as_type<bfloat2>(xv.z), b3 = as_type<bfloat2>(xv.w);
                    const float4 xfa = float4(float(b0.x), float(b0.y), float(b1.x), float(b1.y));
                    const float4 xfb = float4(float(b2.x), float(b2.y), float(b3.x), float(b3.y));
                    const float4 xs = xfa + xfb;
                    sx0 += (xs.x + xs.y) + (xs.z + xs.w);
                    d0  += dot(xfa, qa) + dot(xfb, qb);
                }
                acc = fma(d0, sb0.x, fma(sx0, sb0.y, acc));
            }
        }
        const float s = simd_sum(acc);
        if (lane == 0u && (s > best_v || (s == best_v && row < best_i))) {
            best_v = s;
            best_i = row;
        }
    }

    threadgroup float sg_v[4];
    threadgroup uint  sg_i[4];
    if (lane == 0u) {
        sg_v[sgid] = best_v;
        sg_i[sgid] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0u && lane == 0u) {
        float tv = sg_v[0];
        uint ti = sg_i[0];
        for (uint g = 1u; g < 4u; ++g) {
            if (sg_v[g] > tv || (sg_v[g] == tv && sg_i[g] < ti)) {
                tv = sg_v[g];
                ti = sg_i[g];
            }
        }
        partials[tgid] = NcArgmaxPair{tv, ti};
    }
}

// Fused AFFINE6_G64 lm_head + Stage-1 Argmax (M = 1..4): 1 row/SG, 0 register spill, ZERO 4 MiB logits DRAM write!
// Matches nc_linear_a6_gemv_m1 & nc_linear_a6_gemv_m4 0-ULP!
// partials layout: [M, num_tgs_x] NcArgmaxPair (consumed directly by nc_argmax_f32_stage2!)
// Grid: ((N + 63) / 64, 1, 1), TG: (128, 1, 1), TG-SRAM: 32 B
kernel void nc_lm_head_a6_argmax_stage1_m4(
    const device bfloat* X [[buffer(0)]],
    const device uint4* W_q4 [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    device NcArgmaxPair* partials [[buffer(3)]],
    constant NcLinearArgs& a [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint K = a.K;
    const uint M = a.M;
    const uint n_grp = K >> 6u;
    const ulong row_u4 = ulong(n_grp) * 3ULL;
    const ulong stride_u4 = ulong(K >> 3u);
    const device uint4* x4 = (const device uint4*)X;
    const uint half_i = lane & 1u;
    const uint num_tgs = (a.N + 63u) >> 6u;

    float bv0 = -INFINITY, bv1 = -INFINITY, bv2 = -INFINITY, bv3 = -INFINITY;
    uint  bi0 = 0u,        bi1 = 0u,        bi2 = 0u,        bi3 = 0u;

    for (uint r_iter = 0u; r_iter < 16u; ++r_iter) {
        const uint row = tgid * 64u + r_iter * 4u + sgid;
        if (row >= a.N) break;
        const device uint4* w_row = W_q4 + ulong(row) * row_u4;
        const device uint* sb_row = (const device uint*)(W_sb + ulong(row) * ulong(n_grp));
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint kbase = 0u; kbase < K; kbase += 1024u) {
            const uint k0 = kbase + lane * 32u;
            if (k0 < K) {
                const uint g = k0 >> 6u;
                const device uint4* g0 = w_row + ulong(g) * 3ULL;
                const uint4 lo0 = g0[half_i];
                const uint2 hi0 = ((const device uint2*)(g0 + 2u))[half_i];
                const float2 sb0 = nc_unpack_sb_u32(sb_row[g]);
                const uint lo_arr[4] = {lo0.x, lo0.y, lo0.z, lo0.w};
                const uint hi_arr[4] = {hi0.x & 0xFFFFu, hi0.x >> 16u, hi0.y & 0xFFFFu, hi0.y >> 16u};
                const ulong x_u4_base = ulong(k0 >> 3u);
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                #pragma unroll
                for (uint c = 0u; c < 4u; ++c) {
                    float4 qa, qb;
                    nc_unpack_a6_8_f4(lo_arr[c], hi_arr[c], qa, qb);
                    const ulong xc = x_u4_base + ulong(c);
                    #define NC_LMH_TOK(U4_IDX, DM, SM)                                               \
                        do {                                                                         \
                            const uint4 xv = x4[(U4_IDX)];                                           \
                            const bfloat2 b0 = as_type<bfloat2>(xv.x), b1 = as_type<bfloat2>(xv.y);  \
                            const bfloat2 b2 = as_type<bfloat2>(xv.z), b3 = as_type<bfloat2>(xv.w);  \
                            const float4 xfa = float4(float(b0.x), float(b0.y), float(b1.x), float(b1.y)); \
                            const float4 xfb = float4(float(b2.x), float(b2.y), float(b3.x), float(b3.y)); \
                            const float4 xs = xfa + xfb;                                             \
                            (SM) += (xs.x + xs.y) + (xs.z + xs.w);                                   \
                            (DM) += dot(xfa, qa) + dot(xfb, qb);                                     \
                        } while (0)
                    NC_LMH_TOK(xc, d0, s0);
                    if (1u < M) NC_LMH_TOK(xc + stride_u4,        d1, s1);
                    if (2u < M) NC_LMH_TOK(xc + stride_u4 * 2ULL, d2, s2);
                    if (3u < M) NC_LMH_TOK(xc + stride_u4 * 3ULL, d3, s3);
                    #undef NC_LMH_TOK
                }
                a0 = fma(d0, sb0.x, fma(s0, sb0.y, a0));
                if (1u < M) a1 = fma(d1, sb0.x, fma(s1, sb0.y, a1));
                if (2u < M) a2 = fma(d2, sb0.x, fma(s2, sb0.y, a2));
                if (3u < M) a3 = fma(d3, sb0.x, fma(s3, sb0.y, a3));
            }
        }
        #define NC_LMH_UPD(V, BV, BI) do { \
            const float s = simd_sum((V)); \
            if (lane == 0u && (s > (BV) || (s == (BV) && row < (BI)))) { (BV) = s; (BI) = row; } \
        } while (0)
        NC_LMH_UPD(a0, bv0, bi0);
        if (1u < M) NC_LMH_UPD(a1, bv1, bi1);
        if (2u < M) NC_LMH_UPD(a2, bv2, bi2);
        if (3u < M) NC_LMH_UPD(a3, bv3, bi3);
        #undef NC_LMH_UPD
    }

    threadgroup float sg_v[4];
    threadgroup uint  sg_i[4];
    #define NC_LMH_EMIT(MIDX, BV, BI)                                                                \
        do {                                                                                         \
            if (lane == 0u) { sg_v[sgid] = (BV); sg_i[sgid] = (BI); }                                \
            threadgroup_barrier(mem_flags::mem_threadgroup);                                         \
            if (sgid == 0u && lane == 0u) {                                                          \
                float tv = sg_v[0]; uint ti = sg_i[0];                                               \
                for (uint g = 1u; g < 4u; ++g) {                                                     \
                    if (sg_v[g] > tv || (sg_v[g] == tv && sg_i[g] < ti)) { tv = sg_v[g]; ti = sg_i[g]; } \
                }                                                                                    \
                partials[ulong((MIDX)) * ulong(num_tgs) + ulong(tgid)] = NcArgmaxPair{tv, ti};       \
            }                                                                                        \
            if ((MIDX) + 1u < M) threadgroup_barrier(mem_flags::mem_threadgroup);                    \
        } while (0)
    NC_LMH_EMIT(0u, bv0, bi0);
    if (1u < M) NC_LMH_EMIT(1u, bv1, bi1);
    if (2u < M) NC_LMH_EMIT(2u, bv2, bi2);
    if (3u < M) NC_LMH_EMIT(3u, bv3, bi3);
    #undef NC_LMH_EMIT
}

// Small-N Split-K AFFINE6_G64 GEMV M=1..4 (0-ULP identical across M=1..4!)
// Grid: (N, 1, 1), TG: (96, 1, 1), TG-SRAM: 12 B
kernel void nc_linear_a6_gemv_sk_m1(
    const device bfloat* X [[buffer(0)]],
    const device uint4* W_q4 [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    const device bfloat* epi_vec [[buffer(3)]],
    const device bfloat* aux_in [[buffer(4)]],
    device bfloat* Y_bf16 [[buffer(5)]],
    device float* Y_f32 [[buffer(6)]],
    constant NcLinearArgs& a [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint row = tgid;
    if (row >= a.N || a.M == 0u) return;
    const uint n_grp = a.K >> 6u;
    const uint n_halves = a.K >> 5u;
    const ulong stride_u4 = ulong(a.K >> 3u);
    const device uint4* x4 = (const device uint4*)X;
    const device uint4* w_row = W_q4 + ulong(row) * ulong(n_grp) * 3ULL;
    const device uint* sb_row = (const device uint*)(W_sb + ulong(row) * ulong(n_grp));

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint hi = tid; hi < n_halves; hi += 96u) {
        const uint g = hi >> 1u;
        const uint half_i = hi & 1u;
        const device uint4* grp = w_row + ulong(g) * 3ULL;
        const uint4 lo = grp[half_i];
        const uint2 hi2 = ((const device uint2*)(grp + 2u))[half_i];
        const float2 sb = nc_unpack_sb_u32(sb_row[g]);
        const uint lo_arr[4] = {lo.x, lo.y, lo.z, lo.w};
        const uint hi_arr[4] = {hi2.x & 0xFFFFu, hi2.x >> 16u, hi2.y & 0xFFFFu, hi2.y >> 16u};
        const ulong x_u4_base = ulong(hi) * 4ULL;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        #pragma unroll
        for (uint c = 0u; c < 4u; ++c) {
            float4 qa, qb;
            nc_unpack_a6_8_f4(lo_arr[c], hi_arr[c], qa, qb);
            const ulong xc = x_u4_base + ulong(c);
            #define NC_A6_SK_TOK(U4_IDX, DM, SM)                                                     \
                do {                                                                                 \
                    const uint4 xv = x4[(U4_IDX)];                                                   \
                    const bfloat2 b0 = as_type<bfloat2>(xv.x), b1 = as_type<bfloat2>(xv.y);          \
                    const bfloat2 b2 = as_type<bfloat2>(xv.z), b3 = as_type<bfloat2>(xv.w);          \
                    const float4 xfa = float4(float(b0.x), float(b0.y), float(b1.x), float(b1.y));   \
                    const float4 xfb = float4(float(b2.x), float(b2.y), float(b3.x), float(b3.y));   \
                    const float4 xs = xfa + xfb;                                                     \
                    (SM) += (xs.x + xs.y) + (xs.z + xs.w);                                           \
                    (DM) += dot(xfa, qa) + dot(xfb, qb);                                             \
                } while (0)
            NC_A6_SK_TOK(xc, d0, s0);
            if (1u < a.M) NC_A6_SK_TOK(xc + stride_u4,        d1, s1);
            if (2u < a.M) NC_A6_SK_TOK(xc + stride_u4 * 2ULL, d2, s2);
            if (3u < a.M) NC_A6_SK_TOK(xc + stride_u4 * 3ULL, d3, s3);
            #undef NC_A6_SK_TOK
        }
        a0 = fma(d0, sb.x, fma(s0, sb.y, a0));
        if (1u < a.M) a1 = fma(d1, sb.x, fma(s1, sb.y, a1));
        if (2u < a.M) a2 = fma(d2, sb.x, fma(s2, sb.y, a2));
        if (3u < a.M) a3 = fma(d3, sb.x, fma(s3, sb.y, a3));
    }
    threadgroup float sg_s[3];
    #define NC_A6_SK_EMIT(MIDX, V)                                                                    \
        do {                                                                                          \
            const float s = simd_sum((V));                                                            \
            if (lane == 0u) sg_s[sgid] = s;                                                           \
            threadgroup_barrier(mem_flags::mem_threadgroup);                                          \
            if (tid == 0u) {                                                                          \
                nc_linear_store_epilogue((sg_s[0] + sg_s[1]) + sg_s[2], (MIDX), row,                  \
                                         epi_vec, aux_in, Y_bf16, Y_f32, a);                          \
            }                                                                                         \
            if ((MIDX) + 1u < a.M) threadgroup_barrier(mem_flags::mem_threadgroup);                   \
        } while (0)
    NC_A6_SK_EMIT(0u, a0);
    if (1u < a.M) NC_A6_SK_EMIT(1u, a1);
    if (2u < a.M) NC_A6_SK_EMIT(2u, a2);
    if (3u < a.M) NC_A6_SK_EMIT(3u, a3);
    #undef NC_A6_SK_EMIT
}

// Unpack-once AFFINE6_G64 GEMV M=2..4
// Grid: ((N + 7) / 8, 1, 1), TG: (128, 1, 1), TG-SRAM: 0 B
kernel void nc_linear_a6_gemv_m4(
    const device bfloat* X [[buffer(0)]],
    const device uint4* W_q4 [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    const device bfloat* epi_vec [[buffer(3)]],
    const device bfloat* aux_in [[buffer(4)]],
    device bfloat* Y_bf16 [[buffer(5)]],
    device float* Y_f32 [[buffer(6)]],
    constant NcLinearArgs& a [[buffer(7)]],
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
            const uint4 lo0 = g0[half_i], lo1 = g1[half_i];
            const uint2 hi0 = ((const device uint2*)(g0 + 2u))[half_i];
            const uint2 hi1 = ((const device uint2*)(g1 + 2u))[half_i];
            const float2 sb0 = nc_unpack_sb_u32(sb_row0[g]);
            const float2 sb1 = nc_unpack_sb_u32(sb_row1[g]);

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
                float4 q0a, q0b, q1a, q1b;
                nc_unpack_a6_8_f4(lo0_arr[c], hi0_arr[c], q0a, q0b);
                if (row1_valid) nc_unpack_a6_8_f4(lo1_arr[c], hi1_arr[c], q1a, q1b);
                const ulong xc = x_u4_base + ulong(c);
                #define NC_A6_UO_TOK(U4_IDX, DM0, DM1, SXM)                                          \
                    do {                                                                             \
                        const uint4 xv = x4[(U4_IDX)];                                               \
                        const bfloat2 b0 = as_type<bfloat2>(xv.x), b1 = as_type<bfloat2>(xv.y);      \
                        const bfloat2 b2 = as_type<bfloat2>(xv.z), b3 = as_type<bfloat2>(xv.w);      \
                        const float4 xfa = float4(float(b0.x), float(b0.y), float(b1.x), float(b1.y)); \
                        const float4 xfb = float4(float(b2.x), float(b2.y), float(b3.x), float(b3.y)); \
                        const float4 xs = xfa + xfb;                                                 \
                        (SXM) += (xs.x + xs.y) + (xs.z + xs.w);                                      \
                        (DM0) += dot(xfa, q0a) + dot(xfb, q0b);                                      \
                        if (row1_valid) (DM1) += dot(xfa, q1a) + dot(xfb, q1b);                      \
                    } while (0)
                NC_A6_UO_TOK(xc, d00, d10, sx0);
                if (1u < a.M) NC_A6_UO_TOK(xc + stride_u4,        d01, d11, sx1);
                if (2u < a.M) NC_A6_UO_TOK(xc + stride_u4 * 2ULL, d02, d12, sx2);
                if (3u < a.M) NC_A6_UO_TOK(xc + stride_u4 * 3ULL, d03, d13, sx3);
                #undef NC_A6_UO_TOK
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

    #define NC_STORE_M4(MIDX, V0, V1)                                                                \
        do {                                                                                         \
            const float s0 = simd_sum((V0));                                                         \
            if (lane == 0u) nc_linear_store_epilogue(s0, (MIDX), row0, epi_vec, aux_in, Y_bf16, Y_f32, a); \
            if (row1_valid) {                                                                        \
                const float s1 = simd_sum((V1));                                                     \
                if (lane == 0u) nc_linear_store_epilogue(s1, (MIDX), row1, epi_vec, aux_in, Y_bf16, Y_f32, a); \
            }                                                                                        \
        } while (0)
    NC_STORE_M4(0u, a00, a10);
    if (1u < a.M) NC_STORE_M4(1u, a01, a11);
    if (2u < a.M) NC_STORE_M4(2u, a02, a12);
    if (3u < a.M) NC_STORE_M4(3u, a03, a13);
    #undef NC_STORE_M4
}

template <int BM>
inline void nc_linear_a6_nax_impl(
    device bfloat* X,
    const device uint4* W_q4,
    const device HmScaleBias* W_sb,
    const device bfloat* epi_vec,
    const device bfloat* aux_in,
    device bfloat* Y_bf16,
    device float* Y_f32,
    constant NcLinearArgs& a,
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

    const uint ln = tid >> 1u;
    const uint half_i = tid & 1u;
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
        sb = nc_unpack_sb_u32(w_sb_row[0]);
    }

    for (uint g = 0u; g < n_grp; ++g) {
        if (b_valid) {
            dst4[0] = nc_a6_unpack_8_bf16(lo4.x, hi2.x & 0xFFFFu, sb.x, sb.y);
            dst4[1] = nc_a6_unpack_8_bf16(lo4.y, hi2.x >> 16u,    sb.x, sb.y);
            dst4[2] = nc_a6_unpack_8_bf16(lo4.z, hi2.y & 0xFFFFu, sb.x, sb.y);
            dst4[3] = nc_a6_unpack_8_bf16(lo4.w, hi2.y >> 16u,    sb.x, sb.y);
        } else {
            dst4[0] = uint4(0u); dst4[1] = uint4(0u); dst4[2] = uint4(0u); dst4[3] = uint4(0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint g_next = g + 1u;
        if (g_next < n_grp && b_valid) {
            const device uint4* gn_ptr = w_q_row + ulong(g_next) * 3ULL;
            lo4 = gn_ptr[half_i];
            hi2 = ((const device uint2*)(gn_ptr + 2u))[half_i];
            sb = nc_unpack_sb_u32(w_sb_row[g_next]);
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
                nc_linear_store_epilogue(acc[i], uint(m), uint(n), epi_vec, aux_in, Y_bf16, Y_f32, a);
            }
        }
    }
}

kernel void nc_linear_a6_nax_m32(
    device bfloat* X [[buffer(0)]], const device uint4* W_q4 [[buffer(1)]], const device HmScaleBias* W_sb [[buffer(2)]],
    const device bfloat* epi_vec [[buffer(3)]], const device bfloat* aux_in [[buffer(4)]],
    device bfloat* Y_bf16 [[buffer(5)]], device float* Y_f32 [[buffer(6)]],
    constant NcLinearArgs& a [[buffer(7)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup uint4 B_u4[(64 * 64) / 8]; nc_linear_a6_nax_impl<32>(X, W_q4, W_sb, epi_vec, aux_in, Y_bf16, Y_f32, a, B_u4, tgid, tid); }

kernel void nc_linear_a6_nax_m64(
    device bfloat* X [[buffer(0)]], const device uint4* W_q4 [[buffer(1)]], const device HmScaleBias* W_sb [[buffer(2)]],
    const device bfloat* epi_vec [[buffer(3)]], const device bfloat* aux_in [[buffer(4)]],
    device bfloat* Y_bf16 [[buffer(5)]], device float* Y_f32 [[buffer(6)]],
    constant NcLinearArgs& a [[buffer(7)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup uint4 B_u4[(64 * 64) / 8]; nc_linear_a6_nax_impl<64>(X, W_q4, W_sb, epi_vec, aux_in, Y_bf16, Y_f32, a, B_u4, tgid, tid); }

// AFFINE8_G64 GEMV (M=1, M=2..4) & NAX (M>=5) for optional 8-bit lm_head / trunk support
kernel void nc_linear_a8_gemv_m1(
    const device bfloat* X [[buffer(0)]],
    const device uint4* W_q4 [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    const device bfloat* epi_vec [[buffer(3)]],
    const device bfloat* aux_in [[buffer(4)]],
    device bfloat* Y_bf16 [[buffer(5)]],
    device float* Y_f32 [[buffer(6)]],
    constant NcLinearArgs& a [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint row = tgid * 4u + sgid;
    if (row >= a.N || a.M == 0u) return;
    const uint n_grp = a.K >> 6u;
    const device uint4* w_row = W_q4 + ulong(row) * ulong(n_grp) * 4ULL;
    const device uint* sb_row = (const device uint*)(W_sb + ulong(row) * ulong(n_grp));
    const uint half_i = lane & 1u;
    float acc = 0.0f;
    for (uint kbase = 0u; kbase < a.K; kbase += 1024u) {
        const uint k0 = kbase + lane * 32u;
        if (k0 < a.K) {
            const uint g = k0 >> 6u;
            const device uint4* grp = w_row + ulong(g) * 4ULL + half_i * 2u;
            const float2 sb = nc_unpack_sb_u32(sb_row[g]);
            const device bfloat* xm = X + k0;
            #pragma unroll
            for (uint c = 0u; c < 2u; ++c) {
                const uint4 raw = grp[c];
                float4 xf0, xf1, xf2, xf3;
                nc_unpack_bf16_16(*(const device uint4*)(xm + c * 16u), *(const device uint4*)(xm + c * 16u + 8u), xf0, xf1, xf2, xf3);
                const float d = (dot(xf0, float4(as_type<uchar4>(raw.x))) + dot(xf1, float4(as_type<uchar4>(raw.y))))
                              + (dot(xf2, float4(as_type<uchar4>(raw.z))) + dot(xf3, float4(as_type<uchar4>(raw.w))));
                acc += fma(d, sb.x, nc_sum_f4x4(xf0, xf1, xf2, xf3) * sb.y);
            }
        }
    }
    const float s = simd_sum(acc);
    if (lane == 0u) nc_linear_store_epilogue(s, 0u, row, epi_vec, aux_in, Y_bf16, Y_f32, a);
}

kernel void nc_linear_a8_gemv_m4(
    const device bfloat* X [[buffer(0)]],
    const device uint4* W_q4 [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    const device bfloat* epi_vec [[buffer(3)]],
    const device bfloat* aux_in [[buffer(4)]],
    device bfloat* Y_bf16 [[buffer(5)]],
    device float* Y_f32 [[buffer(6)]],
    constant NcLinearArgs& a [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint row = tgid * 4u + sgid;
    if (row >= a.N || a.M == 0u) return;
    const uint n_grp = a.K >> 6u;
    const ulong stride_u4 = ulong(a.K >> 3u);
    const device uint4* x4 = (const device uint4*)X;
    const device uint4* w_row = W_q4 + ulong(row) * ulong(n_grp) * 4ULL;
    const device uint* sb_row = (const device uint*)(W_sb + ulong(row) * ulong(n_grp));
    const uint half_i = lane & 1u;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint kbase = 0u; kbase < a.K; kbase += 1024u) {
        const uint k0 = kbase + lane * 32u;
        if (k0 < a.K) {
            const uint g = k0 >> 6u;
            const device uint4* grp = w_row + ulong(g) * 4ULL + half_i * 2u;
            const float2 sb = nc_unpack_sb_u32(sb_row[g]);
            #pragma unroll
            for (uint c = 0u; c < 2u; ++c) {
                const uint4 raw = grp[c];
                const float4 w0 = fma(float4(as_type<uchar4>(raw.x)), sb.x, sb.y);
                const float4 w1 = fma(float4(as_type<uchar4>(raw.y)), sb.x, sb.y);
                const float4 w2 = fma(float4(as_type<uchar4>(raw.z)), sb.x, sb.y);
                const float4 w3 = fma(float4(as_type<uchar4>(raw.w)), sb.x, sb.y);
                const ulong xc = ulong((k0 + c * 16u) >> 3u);
                #define NC_A8_TOK(OFF, ACC) do { \
                    float4 xf0, xf1, xf2, xf3; \
                    nc_unpack_bf16_16(x4[(OFF)], x4[(OFF) + 1u], xf0, xf1, xf2, xf3); \
                    (ACC) += (dot(xf0, w0) + dot(xf1, w1)) + (dot(xf2, w2) + dot(xf3, w3)); \
                } while (0)
                NC_A8_TOK(xc, a0);
                if (1u < a.M) NC_A8_TOK(xc + stride_u4,        a1);
                if (2u < a.M) NC_A8_TOK(xc + stride_u4 * 2ULL, a2);
                if (3u < a.M) NC_A8_TOK(xc + stride_u4 * 3ULL, a3);
                #undef NC_A8_TOK
            }
        }
    }
    #define NC_A8_ST(MIDX, V) do { const float s = simd_sum((V)); if (lane == 0u) nc_linear_store_epilogue(s, (MIDX), row, epi_vec, aux_in, Y_bf16, Y_f32, a); } while (0)
    NC_A8_ST(0u, a0);
    if (1u < a.M) NC_A8_ST(1u, a1);
    if (2u < a.M) NC_A8_ST(2u, a2);
    if (3u < a.M) NC_A8_ST(3u, a3);
    #undef NC_A8_ST
}

kernel void nc_linear_a8_nax_m32(
    device bfloat* X [[buffer(0)]], const device uint4* W_q4 [[buffer(1)]], const device HmScaleBias* W_sb [[buffer(2)]],
    const device bfloat* epi_vec [[buffer(3)]], const device bfloat* aux_in [[buffer(4)]],
    device bfloat* Y_bf16 [[buffer(5)]], device float* Y_f32 [[buffer(6)]],
    constant NcLinearArgs& a [[buffer(7)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    constexpr int BM = 32, BN = 64, BK = 64;
    const int M = int(a.M), N = int(a.N), K = int(a.K);
    const int m0 = int(tgid.y) * BM, n0 = int(tgid.x) * BN;
    if (m0 >= M || n0 >= N) return;
    const uint n_grp = a.K >> 6u;
    threadgroup uint4 B_u4[(BN * BK) / 8];
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA(X, dextents<int32_t, 2>(K, M));
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tB((threadgroup bfloat*)B_u4, dextents<int32_t, 2>(BK, BN));
    constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mA0 = tA.slice(0, m0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(mA0), decltype(tB), float>();
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;

    const uint ln = tid >> 1u, half_i = tid & 1u;
    const int gn = n0 + int(ln);
    const bool b_valid = (gn < N);
    const device uint4* w_q_row = b_valid ? (W_q4 + ulong(gn) * ulong(n_grp) * 4ULL) : W_q4;
    const device uint* w_sb_row = b_valid ? ((const device uint*)W_sb + ulong(gn) * ulong(n_grp)) : (const device uint*)W_sb;
    threadgroup uint4* dst4 = B_u4 + ln * 8u + half_i * 4u;

    for (uint g = 0u; g < n_grp; ++g) {
        if (b_valid) {
            const float2 sb = nc_unpack_sb_u32(w_sb_row[g]);
            const device uint4* grp = w_q_row + ulong(g) * 4ULL + half_i * 2u;
            const uint4 r0 = grp[0], r1 = grp[1];
            dst4[0] = nc_pack8_bf16(fma(float4(as_type<uchar4>(r0.x)), sb.x, sb.y), fma(float4(as_type<uchar4>(r0.y)), sb.x, sb.y));
            dst4[1] = nc_pack8_bf16(fma(float4(as_type<uchar4>(r0.z)), sb.x, sb.y), fma(float4(as_type<uchar4>(r0.w)), sb.x, sb.y));
            dst4[2] = nc_pack8_bf16(fma(float4(as_type<uchar4>(r1.x)), sb.x, sb.y), fma(float4(as_type<uchar4>(r1.y)), sb.x, sb.y));
            dst4[3] = nc_pack8_bf16(fma(float4(as_type<uchar4>(r1.z)), sb.x, sb.y), fma(float4(as_type<uchar4>(r1.w)), sb.x, sb.y));
        } else {
            dst4[0] = uint4(0u); dst4[1] = uint4(0u); dst4[2] = uint4(0u); dst4[3] = uint4(0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sA = tA.slice(int(g * 64u), m0);
        op.run(sA, tB, acc);
        if (g + 1u < n_grp) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            const int n = n0 + int(idx[0]), m = m0 + int(idx[1]);
            if (m < M && n < N) nc_linear_store_epilogue(acc[i], uint(m), uint(n), epi_vec, aux_in, Y_bf16, Y_f32, a);
        }
    }
}

// AFFINE4_G64 GEMV (M=1, M=2..4) & NAX (M>=5)
kernel void nc_linear_a4_gemv_m1(
    const device bfloat* X [[buffer(0)]],
    const device uint4* W_q4 [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    const device bfloat* epi_vec [[buffer(3)]],
    const device bfloat* aux_in [[buffer(4)]],
    device bfloat* Y_bf16 [[buffer(5)]],
    device float* Y_f32 [[buffer(6)]],
    constant NcLinearArgs& a [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint row = tgid * 4u + sgid;
    if (row >= a.N || a.M == 0u) return;
    const uint n_grp = a.K >> 6u;
    const device uint4* w_row = W_q4 + ulong(row) * ulong(n_grp) * 2ULL;
    const device uint* sb_row = (const device uint*)(W_sb + ulong(row) * ulong(n_grp));
    const uint half_i = lane & 1u;
    float acc = 0.0f;
    for (uint kbase = 0u; kbase < a.K; kbase += 1024u) {
        const uint k0 = kbase + lane * 32u;
        if (k0 < a.K) {
            const uint g = k0 >> 6u;
            const uint4 raw = w_row[ulong(g) * 2ULL + ulong(half_i)];
            const float2 sb = nc_unpack_sb_u32(sb_row[g]);
            const uint words[4] = {raw.x, raw.y, raw.z, raw.w};
            const device uint4* xp = (const device uint4*)(X + k0);
            float d = 0.0f, sx = 0.0f;
            #pragma unroll
            for (uint c = 0u; c < 4u; ++c) {
                const uint w = words[c];
                const float4 q0 = float4(float(w & 0xFu), float((w >> 4u) & 0xFu), float((w >> 8u) & 0xFu), float((w >> 12u) & 0xFu));
                const float4 q1 = float4(float((w >> 16u) & 0xFu), float((w >> 20u) & 0xFu), float((w >> 24u) & 0xFu), float((w >> 28u) & 0xFu));
                const uint4 xv = xp[c];
                const bfloat2 b0 = as_type<bfloat2>(xv.x), b1 = as_type<bfloat2>(xv.y);
                const bfloat2 b2 = as_type<bfloat2>(xv.z), b3 = as_type<bfloat2>(xv.w);
                const float4 xf0 = float4(float(b0.x), float(b0.y), float(b1.x), float(b1.y));
                const float4 xf1 = float4(float(b2.x), float(b2.y), float(b3.x), float(b3.y));
                const float4 xs = xf0 + xf1;
                sx += (xs.x + xs.y) + (xs.z + xs.w);
                d += dot(xf0, q0) + dot(xf1, q1);
            }
            acc += fma(d, sb.x, sx * sb.y);
        }
    }
    const float s = simd_sum(acc);
    if (lane == 0u) nc_linear_store_epilogue(s, 0u, row, epi_vec, aux_in, Y_bf16, Y_f32, a);
}

kernel void nc_linear_a4_nax_m32(
    device bfloat* X [[buffer(0)]], const device uint4* W_q4 [[buffer(1)]], const device HmScaleBias* W_sb [[buffer(2)]],
    const device bfloat* epi_vec [[buffer(3)]], const device bfloat* aux_in [[buffer(4)]],
    device bfloat* Y_bf16 [[buffer(5)]], device float* Y_f32 [[buffer(6)]],
    constant NcLinearArgs& a [[buffer(7)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    constexpr int BM = 32, BN = 64, BK = 64;
    const int M = int(a.M), N = int(a.N), K = int(a.K);
    const int m0 = int(tgid.y) * BM, n0 = int(tgid.x) * BN;
    if (m0 >= M || n0 >= N) return;
    const uint n_grp = a.K >> 6u;
    threadgroup uint4 B_u4[(BN * BK) / 8];
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA(X, dextents<int32_t, 2>(K, M));
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tB((threadgroup bfloat*)B_u4, dextents<int32_t, 2>(BK, BN));
    constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mA0 = tA.slice(0, m0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(mA0), decltype(tB), float>();
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;

    const uint ln = tid >> 1u, half_i = tid & 1u;
    const int gn = n0 + int(ln);
    const bool b_valid = (gn < N);
    const device uint4* w_q_row = b_valid ? (W_q4 + ulong(gn) * ulong(n_grp) * 2ULL) : W_q4;
    const device uint* w_sb_row = b_valid ? ((const device uint*)W_sb + ulong(gn) * ulong(n_grp)) : (const device uint*)W_sb;
    threadgroup uint4* dst4 = B_u4 + ln * 8u + half_i * 4u;

    for (uint g = 0u; g < n_grp; ++g) {
        if (b_valid) {
            const float2 sb = nc_unpack_sb_u32(w_sb_row[g]);
            const uint4 raw = w_q_row[ulong(g) * 2ULL + ulong(half_i)];
            dst4[0] = nc_a4_unpack_8_bf16(raw.x, sb.x, sb.y);
            dst4[1] = nc_a4_unpack_8_bf16(raw.y, sb.x, sb.y);
            dst4[2] = nc_a4_unpack_8_bf16(raw.z, sb.x, sb.y);
            dst4[3] = nc_a4_unpack_8_bf16(raw.w, sb.x, sb.y);
        } else {
            dst4[0] = uint4(0u); dst4[1] = uint4(0u); dst4[2] = uint4(0u); dst4[3] = uint4(0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sA = tA.slice(int(g * 64u), m0);
        op.run(sA, tB, acc);
        if (g + 1u < n_grp) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            const int n = n0 + int(idx[0]), m = m0 + int(idx[1]);
            if (m < M && n < N) nc_linear_store_epilogue(acc[i], uint(m), uint(n), epi_vec, aux_in, Y_bf16, Y_f32, a);
        }
    }
}

// --- 2D. ClampedReLU2 MLP + Compaction + AFFINE6_G64_T_INLINE (Sparse Decode & NAX Prefill) ---

// Dense elementwise ClampedReLU2 MLP (for prefill M >= 5)
// Grid: ((M * K / 8 + 255) / 256, 1, 1), TG: (256, 1, 1)
kernel void nc_clamped_relu2_mlp_bf16(
    const device bfloat* X [[buffer(0)]],
    device bfloat* Y [[buffer(1)]],
    constant NcElemArgs& a [[buffer(2)]], // param0 = clamp_scale (16.0f)
    uint gid [[thread_position_in_grid]]
) {
    const float cs = a.param0;
    const float inv_cs = 1.0f / cs;
    const ulong total = ulong(a.M) * ulong(a.dim);
    if ((a.dim & 7u) == 0u) {
        const ulong n_vec = total >> 3u;
        if (ulong(gid) >= n_vec) return;
        const uint4 xv = ((const device uint4*)X)[gid];
        const bfloat2 b0 = as_type<bfloat2>(xv.x), b1 = as_type<bfloat2>(xv.y);
        const bfloat2 b2 = as_type<bfloat2>(xv.z), b3 = as_type<bfloat2>(xv.w);
        const float4 o0 = float4(
            nc_clamped_relu2_mlp_f32(float(b0.x), cs, inv_cs), nc_clamped_relu2_mlp_f32(float(b0.y), cs, inv_cs),
            nc_clamped_relu2_mlp_f32(float(b1.x), cs, inv_cs), nc_clamped_relu2_mlp_f32(float(b1.y), cs, inv_cs));
        const float4 o1 = float4(
            nc_clamped_relu2_mlp_f32(float(b2.x), cs, inv_cs), nc_clamped_relu2_mlp_f32(float(b2.y), cs, inv_cs),
            nc_clamped_relu2_mlp_f32(float(b3.x), cs, inv_cs), nc_clamped_relu2_mlp_f32(float(b3.y), cs, inv_cs));
        ((device uint4*)Y)[gid] = nc_pack8_bf16(o0, o1);
    } else {
        if (ulong(gid) >= total) return;
        Y[gid] = bfloat(nc_clamped_relu2_mlp_f32(float(X[gid]), cs, inv_cs));
    }
}

// Fused ClampedReLU2 MLP + Deterministic Ascending Non-Zero Compaction (M = 1..4, ZERO atomics!)
// Emits exact BF16-rounded values into dense_out (if write_dense != 0) AND compacted (nz_idx, nz_val, nnz)!
// Grid: (1, 1, 1), TG: (512, 1, 1) (16 SGs), TG-SRAM: 132 B
kernel void nc_clamped_relu2_mlp_compact(
    const device bfloat* X [[buffer(0)]],        // [M, K] BF16 (pre-activation w1 output)
    device bfloat* dense_out [[buffer(1)]],      // [M, K] BF16 (optional when write_dense != 0)
    device uint* active_idx [[buffer(2)]],       // [K] uint32 ascending column indices
    device float* active_val1 [[buffer(3)]],     // [K] float (M == 1)
    device float4* active_val4 [[buffer(4)]],    // [K] float4 (M = 2..4, aliases buffer(3))
    device uint* nnz_out [[buffer(5)]],          // [1] uint32
    constant NcClampCompactArgs& a [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup uint sg_totals[16];
    threadgroup uint sg_bases[16];
    threadgroup uint chunk_tot;

    const float cs = a.clamp_scale;
    const float inv_cs = 1.0f / cs;
    const uint K = a.K;
    const uint M = a.M;
    uint running_nnz = 0u;

    auto eval8 = [&](uint4 raw, thread float out8[8]) -> uint4 {
        const bfloat2 b0 = as_type<bfloat2>(raw.x), b1 = as_type<bfloat2>(raw.y);
        const bfloat2 b2 = as_type<bfloat2>(raw.z), b3 = as_type<bfloat2>(raw.w);
        const bfloat y0 = bfloat(nc_clamped_relu2_mlp_f32(float(b0.x), cs, inv_cs));
        const bfloat y1 = bfloat(nc_clamped_relu2_mlp_f32(float(b0.y), cs, inv_cs));
        const bfloat y2 = bfloat(nc_clamped_relu2_mlp_f32(float(b1.x), cs, inv_cs));
        const bfloat y3 = bfloat(nc_clamped_relu2_mlp_f32(float(b1.y), cs, inv_cs));
        const bfloat y4 = bfloat(nc_clamped_relu2_mlp_f32(float(b2.x), cs, inv_cs));
        const bfloat y5 = bfloat(nc_clamped_relu2_mlp_f32(float(b2.y), cs, inv_cs));
        const bfloat y6 = bfloat(nc_clamped_relu2_mlp_f32(float(b3.x), cs, inv_cs));
        const bfloat y7 = bfloat(nc_clamped_relu2_mlp_f32(float(b3.y), cs, inv_cs));
        out8[0] = float(y0); out8[1] = float(y1); out8[2] = float(y2); out8[3] = float(y3);
        out8[4] = float(y4); out8[5] = float(y5); out8[6] = float(y6); out8[7] = float(y7);
        return uint4(
            as_type<uint>(bfloat2(y0, y1)), as_type<uint>(bfloat2(y2, y3)),
            as_type<uint>(bfloat2(y4, y5)), as_type<uint>(bfloat2(y6, y7)));
    };

    for (uint k_chunk = 0u; k_chunk < K; k_chunk += 4096u) {
        const uint k_base = k_chunk + tid * 8u;
        const bool in_b = (k_base < K);
        uint mask = 0u;
        float v0[8], v1[8], v2[8], v3[8];

        if (in_b) {
            const uint4 d0 = eval8(*(const device uint4*)(X + k_base), v0);
            if (a.write_dense != 0u) *(device uint4*)(dense_out + k_base) = d0;

            if (M == 1u) {
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) if (v0[j] != 0.0f) mask |= (1u << j);
            } else {
                const uint4 d1 = eval8(*(const device uint4*)(X + ulong(K) + k_base), v1);
                if (a.write_dense != 0u) *(device uint4*)(dense_out + ulong(K) + k_base) = d1;
                if (M > 2u) {
                    const uint4 d2 = eval8(*(const device uint4*)(X + ulong(K) * 2ULL + k_base), v2);
                    if (a.write_dense != 0u) *(device uint4*)(dense_out + ulong(K) * 2ULL + k_base) = d2;
                } else {
                    #pragma unroll
                    for (uint j = 0u; j < 8u; ++j) v2[j] = 0.0f;
                }
                if (M > 3u) {
                    const uint4 d3 = eval8(*(const device uint4*)(X + ulong(K) * 3ULL + k_base), v3);
                    if (a.write_dense != 0u) *(device uint4*)(dense_out + ulong(K) * 3ULL + k_base) = d3;
                } else {
                    #pragma unroll
                    for (uint j = 0u; j < 8u; ++j) v3[j] = 0.0f;
                }
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    if (v0[j] != 0.0f || v1[j] != 0.0f || v2[j] != 0.0f || v3[j] != 0.0f) mask |= (1u << j);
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
            uint m_bits = mask;
            while (m_bits != 0u) {
                const uint j = ctz(m_bits);
                active_idx[pos] = k_base + j;
                if (M == 1u) active_val1[pos] = v0[j];
                else         active_val4[pos] = float4(v0[j], v1[j], v2[j], v3[j]);
                ++pos;
                m_bits &= (m_bits - 1u);
            }
        }
        running_nnz += chunk_tot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) nnz_out[0] = running_nnz;
}

// Sparse AFFINE6_G64_T_INLINE M == 1 (Cache-line-shared 128 rows/TG, TG=512, ZERO atomics!)
// Grid: (N / 128, 1, 1), TG: (512, 1, 1), TG-SRAM: 8,192 B
kernel void nc_linear_a6_inline_sparse_m1(
    const device uint* active_idx [[buffer(0)]],
    const device float* active_val [[buffer(1)]],
    const device uint* nnz_buf [[buffer(2)]],
    const device uint4* W_u4 [[buffer(3)]],
    const device bfloat* epi_vec [[buffer(4)]],
    const device bfloat* aux_in [[buffer(5)]],
    device bfloat* Y_bf16 [[buffer(6)]],
    device float* Y_f32 [[buffer(7)]],
    constant NcLinearArgs& a [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint n0 = tgid * 128u;
    if (n0 >= a.N || a.M == 0u) return;

    const uint nnz = min(nnz_buf[0], a.K);
    const uint tile_idx = tgid >> 1u;
    const uint grp_pair = (tgid & 1u) * 2u;
    const uint sub8     = lane & 7u;
    const uint grp_idx  = grp_pair + (sub8 >> 2u);
    const uint sub4     = sub8 & 3u;
    const uint t_col    = tid >> 3u; // 0..63 -> 64 concurrent active neurons/TG

    const ulong n_tiles = ulong(a.N >> 8u);
    const ulong row_stride_u4 = n_tiles * 13ULL;
    const ulong grp_u4_off = ulong(tile_idx) * 13ULL + ulong(grp_idx) * 3ULL;
    const ulong sb_u4_off  = ulong(tile_idx) * 13ULL + 12ULL;

    float4 a0 = float4(0.0f), a1 = float4(0.0f), a2 = float4(0.0f), a3 = float4(0.0f);

    uint i = t_col;
    for (; i + 64u < nnz; i += 128u) {
        const uint k0 = active_idx[i];
        const uint k1 = active_idx[i + 64u];
        const float h0 = active_val[i];
        const float h1 = active_val[i + 64u];
        if (k0 < a.K) {
            const device uint4* r0 = W_u4 + ulong(k0) * row_stride_u4;
            const uint2 lo0 = ((const device uint2*)(r0 + grp_u4_off))[sub4];
            const uint  hi0 = ((const device uint*)(r0 + grp_u4_off + 2u))[sub4];
            const float2 sb0 = nc_unpack_sb_u32(((const device uint*)(r0 + sb_u4_off))[grp_idx]);
            float4 w0, w1, w2, w3;
            nc_unpack_a6_8_bf16(lo0.x, hi0 & 0xFFFFu, sb0, w0, w1);
            nc_unpack_a6_8_bf16(lo0.y, hi0 >> 16u,    sb0, w2, w3);
            a0 = fma(w0, h0, a0); a1 = fma(w1, h0, a1); a2 = fma(w2, h0, a2); a3 = fma(w3, h0, a3);
        }
        if (k1 < a.K) {
            const device uint4* r1 = W_u4 + ulong(k1) * row_stride_u4;
            const uint2 lo1 = ((const device uint2*)(r1 + grp_u4_off))[sub4];
            const uint  hi1 = ((const device uint*)(r1 + grp_u4_off + 2u))[sub4];
            const float2 sb1 = nc_unpack_sb_u32(((const device uint*)(r1 + sb_u4_off))[grp_idx]);
            float4 w0, w1, w2, w3;
            nc_unpack_a6_8_bf16(lo1.x, hi1 & 0xFFFFu, sb1, w0, w1);
            nc_unpack_a6_8_bf16(lo1.y, hi1 >> 16u,    sb1, w2, w3);
            a0 = fma(w0, h1, a0); a1 = fma(w1, h1, a1); a2 = fma(w2, h1, a2); a3 = fma(w3, h1, a3);
        }
    }
    if (i < nnz) {
        const uint k = active_idx[i];
        if (k < a.K) {
            const float h = active_val[i];
            const device uint4* rp = W_u4 + ulong(k) * row_stride_u4;
            const uint2 lo = ((const device uint2*)(rp + grp_u4_off))[sub4];
            const uint  hi = ((const device uint*)(rp + grp_u4_off + 2u))[sub4];
            const float2 sb = nc_unpack_sb_u32(((const device uint*)(rp + sb_u4_off))[grp_idx]);
            float4 w0, w1, w2, w3;
            nc_unpack_a6_8_bf16(lo.x, hi & 0xFFFFu, sb, w0, w1);
            nc_unpack_a6_8_bf16(lo.y, hi >> 16u,    sb, w2, w3);
            a0 = fma(w0, h, a0); a1 = fma(w1, h, a1); a2 = fma(w2, h, a2); a3 = fma(w3, h, a3);
        }
    }

    #define NC_R4(V) do { (V) += simd_shuffle_xor((V), ushort(8u)); (V) += simd_shuffle_xor((V), ushort(16u)); } while (0)
    NC_R4(a0); NC_R4(a1); NC_R4(a2); NC_R4(a3);
    #undef NC_R4

    threadgroup float sg_out[16][128];
    if (lane < 8u) {
        const uint base = lane * 16u;
        sg_out[sgid][base +  0u] = a0.x; sg_out[sgid][base +  1u] = a0.y; sg_out[sgid][base +  2u] = a0.z; sg_out[sgid][base +  3u] = a0.w;
        sg_out[sgid][base +  4u] = a1.x; sg_out[sgid][base +  5u] = a1.y; sg_out[sgid][base +  6u] = a1.z; sg_out[sgid][base +  7u] = a1.w;
        sg_out[sgid][base +  8u] = a2.x; sg_out[sgid][base +  9u] = a2.y; sg_out[sgid][base + 10u] = a2.z; sg_out[sgid][base + 11u] = a2.w;
        sg_out[sgid][base + 12u] = a3.x; sg_out[sgid][base + 13u] = a3.y; sg_out[sgid][base + 14u] = a3.z; sg_out[sgid][base + 15u] = a3.w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 128u) {
        const uint row = n0 + tid;
        if (row < a.N) {
            const float s0 = ((sg_out[0][tid] + sg_out[1][tid]) + (sg_out[2][tid] + sg_out[3][tid]))
                           + ((sg_out[4][tid] + sg_out[5][tid]) + (sg_out[6][tid] + sg_out[7][tid]));
            const float s1 = ((sg_out[8][tid] + sg_out[9][tid]) + (sg_out[10][tid] + sg_out[11][tid]))
                           + ((sg_out[12][tid] + sg_out[13][tid]) + (sg_out[14][tid] + sg_out[15][tid]));
            nc_linear_store_epilogue(s0 + s1, 0u, row, epi_vec, aux_in, Y_bf16, Y_f32, a);
        }
    }
}

// Sparse AFFINE6_G64_T_INLINE M = 2..4 Split-NNZ Producer (partials: [num_splits, 4, N] FP32)
// Grid: (N / 64, num_splits, 1), TG: (256, 1, 1), TG-SRAM: 2,048 B
kernel void nc_linear_a6_inline_sparse_m4_part(
    const device uint* active_idx [[buffer(0)]],
    const device float4* active_val4 [[buffer(1)]],
    const device uint* nnz_buf [[buffer(2)]],
    const device uint4* W_u4 [[buffer(3)]],
    device float* partials [[buffer(4)]],
    constant NcLinearArgs& a [[buffer(5)]],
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

    const uint r_lane = tid & 7u;
    const uint t_col  = tid >> 3u;

    float4 a00 = float4(0.0f), a01 = float4(0.0f);
    float4 a10 = float4(0.0f), a11 = float4(0.0f);
    float4 a20 = float4(0.0f), a21 = float4(0.0f);
    float4 a30 = float4(0.0f), a31 = float4(0.0f);

    for (uint i = i_start + t_col; i < i_end; i += 32u) {
        const uint k = active_idx[i];
        if (k < a.K) {
            const float4 hv = active_val4[i];
            const device uint4* rp = W_u4 + ulong(k) * row_stride_u4;
            const uint lo = ((const device uint*)(rp + grp_u4_off))[r_lane];
            const uint hi = uint(((const device ushort*)(rp + grp_u4_off + 2u))[r_lane]);
            const float2 sb = nc_unpack_sb_u32(((const device uint*)(rp + sb_u4_off))[grp_idx]);
            float4 wa, wb;
            nc_unpack_a6_8_bf16(lo, hi, sb, wa, wb);
            a00 = fma(wa, hv.x, a00); a01 = fma(wb, hv.x, a01);
            if (1u < a.M) { a10 = fma(wa, hv.y, a10); a11 = fma(wb, hv.y, a11); }
            if (2u < a.M) { a20 = fma(wa, hv.z, a20); a21 = fma(wb, hv.z, a21); }
            if (3u < a.M) { a30 = fma(wa, hv.w, a30); a31 = fma(wb, hv.w, a31); }
        }
    }

    threadgroup float sg_out[8][64];
    #define NC_SP_PART_EMIT(MIDX, V0, V1)                                                            \
        do {                                                                                         \
            float4 r0 = (V0), r1 = (V1);                                                             \
            r0 += simd_shuffle_xor(r0, ushort(8u)); r0 += simd_shuffle_xor(r0, ushort(16u));         \
            r1 += simd_shuffle_xor(r1, ushort(8u)); r1 += simd_shuffle_xor(r1, ushort(16u));         \
            if (lane < 8u) {                                                                         \
                const uint base = lane * 8u;                                                         \
                sg_out[sgid][base + 0u] = r0.x; sg_out[sgid][base + 1u] = r0.y;                      \
                sg_out[sgid][base + 2u] = r0.z; sg_out[sgid][base + 3u] = r0.w;                      \
                sg_out[sgid][base + 4u] = r1.x; sg_out[sgid][base + 5u] = r1.y;                      \
                sg_out[sgid][base + 6u] = r1.z; sg_out[sgid][base + 7u] = r1.w;                      \
            }                                                                                        \
            threadgroup_barrier(mem_flags::mem_threadgroup);                                         \
            if (tid < 64u) {                                                                         \
                const uint row = n0 + tid;                                                           \
                if (row < a.N) {                                                                     \
                    const float sum = ((sg_out[0][tid] + sg_out[1][tid]) + (sg_out[2][tid] + sg_out[3][tid])) \
                                    + ((sg_out[4][tid] + sg_out[5][tid]) + (sg_out[6][tid] + sg_out[7][tid])); \
                    partials[(ulong(sp) * 4ULL + ulong((MIDX))) * ulong(a.N) + ulong(row)] = sum;    \
                }                                                                                    \
            }                                                                                        \
            if ((MIDX) + 1u < a.M) threadgroup_barrier(mem_flags::mem_threadgroup);                  \
        } while (0)
    NC_SP_PART_EMIT(0u, a00, a01);
    if (1u < a.M) NC_SP_PART_EMIT(1u, a10, a11);
    if (2u < a.M) NC_SP_PART_EMIT(2u, a20, a21);
    if (3u < a.M) NC_SP_PART_EMIT(3u, a30, a31);
    #undef NC_SP_PART_EMIT
}

// Grid: ((N + 255) / 256, M, 1), TG: (256, 1, 1), TG-SRAM: 0 B
kernel void nc_linear_a6_inline_sparse_m4_reduce(
    const device float* partials [[buffer(0)]],
    const device bfloat* epi_vec [[buffer(1)]],
    const device bfloat* aux_in [[buffer(2)]],
    device bfloat* Y_bf16 [[buffer(3)]],
    device float* Y_f32 [[buffer(4)]],
    constant NcLinearArgs& a [[buffer(5)]],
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
    nc_linear_store_epilogue(sum, m, row, epi_vec, aux_in, Y_bf16, Y_f32, a);
}

// High-Occupancy 96-TG Uniform-SG Zero-Skipping AFFINE6_G64_T_INLINE Producer (M = 1..4)
//   - 1 FULL 256-row tile (208 B) per TG: all 32 lanes of each SG share the EXACT same `k` ->
//     100% SIMDGROUP-UNIFORM zero skip (0% warp divergence!), 100% tile efficiency, 0 intra-SG shuffles!
//   - Grid: (N / 256 = 12, num_splits = 8, 1) = 96 TGs (2.4 full waves on 40-core M5 Max!)
//   - 0-ULP BIT-EXACT IDENTICAL between M=1, M=2, M=3, M=4 (fixed k -> (sp, sgid) + h != 0 guard!)
//   - Outputs partials [num_splits, 4, N] FP32 consumed directly by nc_linear_a6_inline_sparse_m4_reduce!
// Grid: (N / 256, num_splits, 1), TG: (256, 1, 1) (8 SGs), TG-SRAM: 8,192 B
kernel void nc_linear_a6_inline_sk_m4_part(
    const device bfloat* X [[buffer(0)]],
    const device uint4* W_u4 [[buffer(1)]],
    device float* partials [[buffer(2)]],
    constant NcLinearArgs& a [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint tile_idx = tgid.x;
    const uint sp = tgid.y;
    const uint n0 = tile_idx * 256u;
    if (n0 >= a.N || sp >= a.num_splits || a.M == 0u) return;

    const uint chunk   = (a.K + a.num_splits - 1u) / a.num_splits;
    const uint k_start = min(a.K, sp * chunk);
    const uint k_end   = min(a.K, k_start + chunk);

    // 32 lanes cover ALL 256 rows of the tile (4 groups x 8 lanes x 8 rows = 256 exact!)
    const uint grp_idx = lane >> 3u; // 0..3
    const uint r_lane  = lane & 7u;  // 0..7
    const ulong n_tiles       = ulong(a.N >> 8u);
    const ulong row_stride_u4 = n_tiles * 13ULL;
    const ulong tile_u4_off   = ulong(tile_idx) * 13ULL;
    const ulong grp_u4_off    = tile_u4_off + ulong(grp_idx) * 3ULL;
    const ulong sb_u4_off     = tile_u4_off + 12ULL;
    const ulong stride_x      = ulong(a.K);

    threadgroup float sg_out[8][256];

    if (a.M == 1u) {
        float4 a0 = float4(0.0f), a1 = float4(0.0f);
        uint k = k_start + sgid;
        for (; k + 8u < k_end; k += 16u) {
            const float h0 = float(X[k]);
            const float h1 = float(X[k + 8u]);
            const bool v0 = (h0 != 0.0f);
            const bool v1 = (h1 != 0.0f);
            if (!v0 && !v1) continue; // 100% SIMDGROUP-UNIFORM SKIP!
            uint lo0 = 0u, hi0 = 0u, sb0_u = 0u;
            uint lo1 = 0u, hi1 = 0u, sb1_u = 0u;
            if (v0) {
                const device uint4* rp = W_u4 + ulong(k) * row_stride_u4;
                lo0 = ((const device uint*)(rp + grp_u4_off))[r_lane];
                hi0 = uint(((const device ushort*)(rp + grp_u4_off + 2u))[r_lane]);
                sb0_u = ((const device uint*)(rp + sb_u4_off))[grp_idx];
            }
            if (v1) {
                const device uint4* rp = W_u4 + ulong(k + 8u) * row_stride_u4;
                lo1 = ((const device uint*)(rp + grp_u4_off))[r_lane];
                hi1 = uint(((const device ushort*)(rp + grp_u4_off + 2u))[r_lane]);
                sb1_u = ((const device uint*)(rp + sb_u4_off))[grp_idx];
            }
            if (v0) {
                float4 wa, wb;
                nc_unpack_a6_8_bf16(lo0, hi0, nc_unpack_sb_u32(sb0_u), wa, wb);
                a0 = fma(wa, h0, a0);
                a1 = fma(wb, h0, a1);
            }
            if (v1) {
                float4 wa, wb;
                nc_unpack_a6_8_bf16(lo1, hi1, nc_unpack_sb_u32(sb1_u), wa, wb);
                a0 = fma(wa, h1, a0);
                a1 = fma(wb, h1, a1);
            }
        }
        if (k < k_end) {
            const float h0 = float(X[k]);
            if (h0 != 0.0f) {
                const device uint4* rp = W_u4 + ulong(k) * row_stride_u4;
                const uint lo = ((const device uint*)(rp + grp_u4_off))[r_lane];
                const uint hi = uint(((const device ushort*)(rp + grp_u4_off + 2u))[r_lane]);
                const float2 sb = nc_unpack_sb_u32(((const device uint*)(rp + sb_u4_off))[grp_idx]);
                float4 wa, wb;
                nc_unpack_a6_8_bf16(lo, hi, sb, wa, wb);
                a0 = fma(wa, h0, a0);
                a1 = fma(wb, h0, a1);
            }
        }
        const uint b = lane * 8u;
        sg_out[sgid][b + 0u] = a0.x; sg_out[sgid][b + 1u] = a0.y;
        sg_out[sgid][b + 2u] = a0.z; sg_out[sgid][b + 3u] = a0.w;
        sg_out[sgid][b + 4u] = a1.x; sg_out[sgid][b + 5u] = a1.y;
        sg_out[sgid][b + 6u] = a1.z; sg_out[sgid][b + 7u] = a1.w;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (n0 + tid < a.N) {
            const float sum = ((sg_out[0][tid] + sg_out[1][tid]) + (sg_out[2][tid] + sg_out[3][tid]))
                            + ((sg_out[4][tid] + sg_out[5][tid]) + (sg_out[6][tid] + sg_out[7][tid]));
            partials[(ulong(sp) * 4ULL) * ulong(a.N) + ulong(n0 + tid)] = sum;
        }
        return;
    }

    float4 a00 = float4(0.0f), a01 = float4(0.0f);
    float4 a10 = float4(0.0f), a11 = float4(0.0f);
    float4 a20 = float4(0.0f), a21 = float4(0.0f);
    float4 a30 = float4(0.0f), a31 = float4(0.0f);

    for (uint k = k_start + sgid; k < k_end; k += 8u) {
        const float h0 = float(X[k]);
        const float h1 = (1u < a.M) ? float(X[stride_x + ulong(k)]) : 0.0f;
        const float h2 = (2u < a.M) ? float(X[stride_x * 2ULL + ulong(k)]) : 0.0f;
        const float h3 = (3u < a.M) ? float(X[stride_x * 3ULL + ulong(k)]) : 0.0f;
        if (h0 == 0.0f && h1 == 0.0f && h2 == 0.0f && h3 == 0.0f) continue; // 100% SIMDGROUP-UNIFORM SKIP!

        const device uint4* rp = W_u4 + ulong(k) * row_stride_u4;
        const uint lo = ((const device uint*)(rp + grp_u4_off))[r_lane];
        const uint hi = uint(((const device ushort*)(rp + grp_u4_off + 2u))[r_lane]);
        const float2 sb = nc_unpack_sb_u32(((const device uint*)(rp + sb_u4_off))[grp_idx]);
        float4 wa, wb;
        nc_unpack_a6_8_bf16(lo, hi, sb, wa, wb);
        if (h0 != 0.0f) { a00 = fma(wa, h0, a00); a01 = fma(wb, h0, a01); }
        if (h1 != 0.0f) { a10 = fma(wa, h1, a10); a11 = fma(wb, h1, a11); }
        if (h2 != 0.0f) { a20 = fma(wa, h2, a20); a21 = fma(wb, h2, a21); }
        if (h3 != 0.0f) { a30 = fma(wa, h3, a30); a31 = fma(wb, h3, a31); }
    }

    #define NC_SK_INL_EMIT(MIDX, V0, V1)                                                             \
        do {                                                                                         \
            const uint b = lane * 8u;                                                                \
            sg_out[sgid][b + 0u] = (V0).x; sg_out[sgid][b + 1u] = (V0).y;                            \
            sg_out[sgid][b + 2u] = (V0).z; sg_out[sgid][b + 3u] = (V0).w;                            \
            sg_out[sgid][b + 4u] = (V1).x; sg_out[sgid][b + 5u] = (V1).y;                            \
            sg_out[sgid][b + 6u] = (V1).z; sg_out[sgid][b + 7u] = (V1).w;                            \
            threadgroup_barrier(mem_flags::mem_threadgroup);                                         \
            if (n0 + tid < a.N) {                                                                    \
                const float sum = ((sg_out[0][tid] + sg_out[1][tid]) + (sg_out[2][tid] + sg_out[3][tid])) \
                                + ((sg_out[4][tid] + sg_out[5][tid]) + (sg_out[6][tid] + sg_out[7][tid])); \
                partials[(ulong(sp) * 4ULL + ulong((MIDX))) * ulong(a.N) + ulong(n0 + tid)] = sum;   \
            }                                                                                        \
            if ((MIDX) + 1u < a.M) threadgroup_barrier(mem_flags::mem_threadgroup);                  \
        } while (0)
    NC_SK_INL_EMIT(0u, a00, a01);
    if (1u < a.M) NC_SK_INL_EMIT(1u, a10, a11);
    if (2u < a.M) NC_SK_INL_EMIT(2u, a20, a21);
    if (3u < a.M) NC_SK_INL_EMIT(3u, a30, a31);
    #undef NC_SK_INL_EMIT
}

// Dense inline-A6 GEMV M=1..4 (also skips exact zero columns in-place!)
// Grid: (N / 64, 1, 1), TG: (128, 1, 1), TG-SRAM: 1,024 B
kernel void nc_linear_a6_inline_gemv_m4(
    const device bfloat* X [[buffer(0)]],
    const device uint4* W_u4 [[buffer(1)]],
    const device bfloat* epi_vec [[buffer(2)]],
    const device bfloat* aux_in [[buffer(3)]],
    device bfloat* Y_bf16 [[buffer(4)]],
    device float* Y_f32 [[buffer(5)]],
    constant NcLinearArgs& a [[buffer(6)]],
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
        const uint lo = ((const device uint*)(tp + grp_idx * 3u))[r_lane];
        const uint hi = uint(((const device ushort*)(tp + grp_idx * 3u + 2u))[r_lane]);
        const float2 sb = nc_unpack_sb_u32(((const device uint*)(tp + 12u))[grp_idx]);
        float4 wa, wb;
        nc_unpack_a6_8_bf16(lo, hi, sb, wa, wb);
        a00 = fma(wa, h0, a00); a01 = fma(wb, h0, a01);
        if (1u < a.M) { a10 = fma(wa, h1, a10); a11 = fma(wb, h1, a11); }
        if (2u < a.M) { a20 = fma(wa, h2, a20); a21 = fma(wb, h2, a21); }
        if (3u < a.M) { a30 = fma(wa, h3, a30); a31 = fma(wb, h3, a31); }
    }

    threadgroup float sg_out[4][64];
    #define NC_DN_INL_EMIT(MIDX, V0, V1)                                                            \
        do {                                                                                        \
            float4 r0 = (V0), r1 = (V1);                                                            \
            r0 += simd_shuffle_xor(r0, ushort(8u)); r0 += simd_shuffle_xor(r0, ushort(16u));        \
            r1 += simd_shuffle_xor(r1, ushort(8u)); r1 += simd_shuffle_xor(r1, ushort(16u));        \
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
                    const float sum = (sg_out[0][tid] + sg_out[1][tid]) + (sg_out[2][tid] + sg_out[3][tid]); \
                    nc_linear_store_epilogue(sum, (MIDX), row, epi_vec, aux_in, Y_bf16, Y_f32, a);  \
                }                                                                                   \
            }                                                                                       \
            if ((MIDX) + 1u < a.M) threadgroup_barrier(mem_flags::mem_threadgroup);                 \
        } while (0)
    NC_DN_INL_EMIT(0u, a00, a01);
    if (1u < a.M) NC_DN_INL_EMIT(1u, a10, a11);
    if (2u < a.M) NC_DN_INL_EMIT(2u, a20, a21);
    if (3u < a.M) NC_DN_INL_EMIT(3u, a30, a31);
    #undef NC_DN_INL_EMIT
}

// On-the-fly BF16 NAX for AFFINE6_G64_T_INLINE (BM=32/64, BN=64, BK=64, transpose_right=false, 8 KiB SRAM)
template <int BM>
inline void nc_linear_a6_inline_nax_impl(
    device bfloat* X,
    const device uint4* W_u4,
    const device bfloat* epi_vec,
    const device bfloat* aux_in,
    device bfloat* Y_bf16,
    device float* Y_f32,
    constant NcLinearArgs& a,
    threadgroup uint4* B_u4,
    uint2 tgid,
    uint tid
) {
    constexpr int BN = 64, BK = 64;
    const int M = int(a.M), N = int(a.N), K = int(a.K);
    const int m0 = int(tgid.y) * BM, n0 = int(tgid.x) * BN;
    if (m0 >= M || n0 >= N) return;

    const uint g_glob = uint(tgid.x);
    const uint tile_idx = g_glob >> 2u;
    const uint grp_idx  = g_glob & 3u;
    const ulong n_tiles = ulong(a.N >> 8u);
    const uint n_kblk   = a.K >> 6u;

    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA(X, dextents<int32_t, 2>(K, M));
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tB(
        (threadgroup bfloat*)B_u4, dextents<int32_t, 2>(BN, BK));

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto mA0 = tA.slice(0, m0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(mA0), decltype(tB), float>();
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;

    const uint k_loc = tid >> 1u, half_i = tid & 1u;
    threadgroup uint4* dst4 = B_u4 + k_loc * 8u + half_i * 4u;

    uint4 lo = uint4(0u);
    uint2 hi = uint2(0u);
    float2 sb = float2(0.0f);
    if (n_kblk > 0u) {
        const device uint4* tp = W_u4 + (ulong(k_loc) * n_tiles + ulong(tile_idx)) * 13ULL;
        lo = tp[grp_idx * 3u + half_i];
        hi = ((const device uint2*)(tp + grp_idx * 3u + 2u))[half_i];
        sb = nc_unpack_sb_u32(((const device uint*)(tp + 12u))[grp_idx]);
    }

    for (uint kb = 0u; kb < n_kblk; ++kb) {
        const uint lw_arr[4] = {lo.x, lo.y, lo.z, lo.w};
        const uint hw_arr[4] = {hi.x & 0xFFFFu, hi.x >> 16u, hi.y & 0xFFFFu, hi.y >> 16u};
        #pragma unroll
        for (uint c = 0u; c < 4u; ++c) {
            float4 q0, q1;
            nc_unpack_a6_8_f4(lw_arr[c], hw_arr[c], q0, q1);
            dst4[c] = nc_pack8_bf16(fma(q0, sb.x, sb.y), fma(q1, sb.x, sb.y));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint kb_next = kb + 1u;
        if (kb_next < n_kblk) {
            const uint k_next = kb_next * 64u + k_loc;
            const device uint4* tp = W_u4 + (ulong(k_next) * n_tiles + ulong(tile_idx)) * 13ULL;
            lo = tp[grp_idx * 3u + half_i];
            hi = ((const device uint2*)(tp + grp_idx * 3u + 2u))[half_i];
            sb = nc_unpack_sb_u32(((const device uint*)(tp + 12u))[grp_idx]);
        }

        auto sA = tA.slice(int(kb * 64u), m0);
        op.run(sA, tB, acc);
        if (kb_next < n_kblk) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            const int n = n0 + int(idx[0]), m = m0 + int(idx[1]);
            if (m < M && n < N) nc_linear_store_epilogue(acc[i], uint(m), uint(n), epi_vec, aux_in, Y_bf16, Y_f32, a);
        }
    }
}

kernel void nc_linear_a6_inline_nax_m32(
    device bfloat* X [[buffer(0)]], const device uint4* W_u4 [[buffer(1)]],
    const device bfloat* epi_vec [[buffer(2)]], const device bfloat* aux_in [[buffer(3)]],
    device bfloat* Y_bf16 [[buffer(4)]], device float* Y_f32 [[buffer(5)]],
    constant NcLinearArgs& a [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup uint4 B_u4[(64 * 64) / 8]; nc_linear_a6_inline_nax_impl<32>(X, W_u4, epi_vec, aux_in, Y_bf16, Y_f32, a, B_u4, tgid, tid); }

kernel void nc_linear_a6_inline_nax_m64(
    device bfloat* X [[buffer(0)]], const device uint4* W_u4 [[buffer(1)]],
    const device bfloat* epi_vec [[buffer(2)]], const device bfloat* aux_in [[buffer(3)]],
    device bfloat* Y_bf16 [[buffer(4)]], device float* Y_f32 [[buffer(5)]],
    constant NcLinearArgs& a [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup uint4 B_u4[(64 * 64) / 8]; nc_linear_a6_inline_nax_impl<64>(X, W_u4, epi_vec, aux_in, Y_bf16, Y_f32, a, B_u4, tgid, tid); }

// --- 2E. Deterministic GPU Argmax (lowest-ID tie-break) ---

static inline __attribute__((always_inline)) void nc_argmax_update(
    float v, uint i, thread float& best_v, thread uint& best_i
) {
    if (v > best_v || (v == best_v && i < best_i)) { best_v = v; best_i = i; }
}

static inline __attribute__((always_inline)) void nc_argmax_simd_reduce(
    thread float& best_v, thread uint& best_i
) {
    #pragma unroll
    for (ushort off = 16u; off > 0u; off >>= 1u) {
        const float ov = simd_shuffle_down(best_v, off);
        const uint oi = simd_shuffle_down(best_i, off);
        nc_argmax_update(ov, oi, best_v, best_i);
    }
}

kernel void nc_argmax_f32_stage1(
    const device float* logits [[buffer(0)]],
    device NcArgmaxPair* partials [[buffer(1)]],
    constant NcArgmaxArgs& a [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint bx = tgid.x, m = tgid.y;
    if (bx >= a.num_tgs_x || m >= a.M) return;

    const device float* row = logits + ulong(m) * ulong(a.vocab_size);
    float best_v = -INFINITY;
    uint best_i = 0u;
    const uint stride = a.num_tgs_x * 256u;

    if ((a.vocab_size & 3u) == 0u) {
        const uint n_vec = a.vocab_size >> 2u;
        const device float4* row4 = (const device float4*)row;
        for (uint vi = bx * 256u + tid; vi < n_vec; vi += stride) {
            const float4 v4 = row4[vi];
            const uint base = vi << 2u;
            nc_argmax_update(v4.x, base + 0u, best_v, best_i);
            nc_argmax_update(v4.y, base + 1u, best_v, best_i);
            nc_argmax_update(v4.z, base + 2u, best_v, best_i);
            nc_argmax_update(v4.w, base + 3u, best_v, best_i);
        }
    } else {
        for (uint i = bx * 256u + tid; i < a.vocab_size; i += stride) {
            nc_argmax_update(row[i], i, best_v, best_i);
        }
    }

    nc_argmax_simd_reduce(best_v, best_i);
    threadgroup float sg_v[8];
    threadgroup uint  sg_i[8];
    if (lane == 0u) { sg_v[sgid] = best_v; sg_i[sgid] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgid == 0u) {
        float tv = (lane < 8u) ? sg_v[lane] : -INFINITY;
        uint  ti = (lane < 8u) ? sg_i[lane] : 0u;
        nc_argmax_simd_reduce(tv, ti);
        if (lane == 0u) partials[ulong(m) * ulong(a.num_tgs_x) + ulong(bx)] = NcArgmaxPair{tv, ti};
    }
}

kernel void nc_argmax_f32_stage2(
    const device NcArgmaxPair* partials [[buffer(0)]],
    device int* out_ids [[buffer(1)]],
    device float* out_vals [[buffer(2)]],
    constant NcArgmaxArgs& a [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint m = tgid;
    if (m >= a.M) return;

    const device NcArgmaxPair* row = partials + ulong(m) * ulong(a.num_tgs_x);
    float best_v = -INFINITY;
    uint best_i = 0u;
    for (uint i = tid; i < a.num_tgs_x; i += 256u) {
        const NcArgmaxPair p = row[i];
        nc_argmax_update(p.val, p.idx, best_v, best_i);
    }

    nc_argmax_simd_reduce(best_v, best_i);
    threadgroup float sg_v[8];
    threadgroup uint  sg_i[8];
    if (lane == 0u) { sg_v[sgid] = best_v; sg_i[sgid] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgid == 0u) {
        float tv = (lane < 8u) ? sg_v[lane] : -INFINITY;
        uint  ti = (lane < 8u) ? sg_i[lane] : 0u;
        nc_argmax_simd_reduce(tv, ti);
        if (lane == 0u) {
            out_ids[m] = int(ti);
            if (a.write_vals != 0u) out_vals[m] = tv;
        }
    }
}

kernel void nc_argmax_f32(
    const device float* logits [[buffer(0)]],
    device int* out_ids [[buffer(1)]],
    device float* out_vals [[buffer(2)]],
    constant NcArgmaxArgs& a [[buffer(3)]],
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
            nc_argmax_update(v4.x, base + 0u, best_v, best_i);
            nc_argmax_update(v4.y, base + 1u, best_v, best_i);
            nc_argmax_update(v4.z, base + 2u, best_v, best_i);
            nc_argmax_update(v4.w, base + 3u, best_v, best_i);
        }
    } else {
        for (uint i = tid; i < a.vocab_size; i += 512u) nc_argmax_update(row[i], i, best_v, best_i);
    }

    nc_argmax_simd_reduce(best_v, best_i);
    threadgroup float sg_v[16];
    threadgroup uint  sg_i[16];
    if (lane == 0u) { sg_v[sgid] = best_v; sg_i[sgid] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0u) {
        float tv = (lane < 16u) ? sg_v[lane] : -INFINITY;
        uint  ti = (lane < 16u) ? sg_i[lane] : 0u;
        nc_argmax_simd_reduce(tv, ti);
        if (lane == 0u) {
            out_ids[m] = int(ti);
            if (a.write_vals != 0u) out_vals[m] = tv;
        }
    }
}

// ============================================================================
// SECTION 3: Native OCP `MXFP4_G32` + 87%-Sparse `MXFP4_G32_T` Shortcut Latent MoE
//   3A. `nc_moe_router_topk_from_logits` (FP32 NORMALIZED_SIGMOID + score-space bias,
//       exact lowest-ID tie-break top-10, renormalize * 3.16f + zero nnz counter!)
//   3B. Decode (M=1..4): `nc_mxfp4_w1_clamped_relu2_compact` -> compacted (nz_idx, nz_val, nnz)
//   3C. Decode (M=1..4): `nc_mxfp4_w2_t_sparse_part` + `nc_mxfp4_w2_t_sparse_reduce`
//       AND 0-scratch single-kernel `nc_mxfp4_w2_t_sparse_accum` (both ZERO atomics!)
//   3D. Prefill (M>=8): `nc_moe_bucket_sort` + `nc_mxfp4_w1_grouped_nax` +
//       `nc_mxfp4_w2_t_grouped_nax` + `nc_moe_scatter_accum` (ZERO atomics!)
//   3E. Standalone dense `nc_mxfp4_linear_nax` & `nc_mxfp4_t_linear_nax`
// ============================================================================

struct NcMoeRouterArgs {
    uint M;
    uint num_experts;   // 512
    uint top_k;         // 10
    uint bias_in_logit; // 0 = score space (default Mistral 5 Nano), 1 = logit space
    float routed_scale; // 3.16f
    uint zero_nnz;      // 1 -> also zero nnz[M * top_k] buffer
    uint pad0;
    uint pad1;
};

struct NcMxfp4MoeArgs {
    uint M;
    uint num_experts;   // 512
    uint top_k;         // 10
    uint latent_dim;    // 768
    uint expert_hidden; // 4096
    float clamp_scale;  // 16.0f
    uint write_dense_h; // 1 -> also write dense [M, top_k, expert_hidden] BF16 (debug)
    uint out_is_f32;    // 0 -> BF16 latent_out, 1 -> FP32
};

struct NcMoeBucketArgs {
    uint M;
    uint num_experts;   // <= 512
    uint top_k;         // 10
    uint pad0;
};

// 3A. Exact Router Top-K from FP32 logits [M, E] + FP32 router_biases [E]
// Grid: (M, 1, 1), TG: (128, 1, 1), TG-SRAM: 4,160 B
kernel void nc_moe_router_topk_from_logits(
    const device float* logits [[buffer(0)]],        // [M, E] FP32
    const device float* router_biases [[buffer(1)]], // [E] FP32
    device int* topk_ids [[buffer(2)]],              // [M, top_k] int32
    device float* topk_weights [[buffer(3)]],        // [M, top_k] FP32
    device uint* nnz_buf [[buffer(4)]],              // optional [M * top_k] uint32 (zeroed if zero_nnz)
    constant NcMoeRouterArgs& a [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint m = tgid;
    if (m >= a.M) return;

    const uint E = a.num_experts;
    const uint K_top = a.top_k;
    const device float* row_l = logits + ulong(m) * ulong(E);

    threadgroup float sm_key[512];
    threadgroup float sm_score[512];
    threadgroup float sg_bv[4];
    threadgroup uint  sg_bi[4];

    // Load logits + biases, compute sigmoid scores & selection keys
    for (uint e = tid; e < E; e += 128u) {
        const float lg = row_l[e];
        const float sc = nc_sigmoid(lg);
        const float b = router_biases[e];
        sm_score[e] = sc;
        sm_key[e] = (a.bias_in_logit != 0u) ? (lg + b) : (sc + b);
    }
    for (uint e = E + tid; e < 512u; e += 128u) {
        sm_score[e] = 0.0f;
        sm_key[e] = -INFINITY;
    }
    if (a.zero_nnz != 0u && tid < K_top) {
        nnz_buf[ulong(m) * ulong(K_top) + ulong(tid)] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float sel_w[16];
    uint  sel_id[16];
    float sum_w = 0.0f;

    // Exact deterministic top-K (lowest-ID tie-break)
    for (uint k = 0u; k < K_top; ++k) {
        float bv = -INFINITY;
        uint bi = 0xFFFFFFFFu;
        #pragma unroll
        for (uint c = 0u; c < 4u; ++c) {
            const uint e = tid + c * 128u;
            const float v = sm_key[e];
            if (v > bv || (v == bv && e < bi)) { bv = v; bi = e; }
        }
        nc_argmax_simd_reduce(bv, bi);
        if (lane == 0u) { sg_bv[sgid] = bv; sg_bi[sgid] = bi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float best_v = sg_bv[0];
            uint  best_i = sg_bi[0];
            for (uint g = 1u; g < 4u; ++g) {
                if (sg_bv[g] > best_v || (sg_bv[g] == best_v && sg_bi[g] < best_i)) {
                    best_v = sg_bv[g];
                    best_i = sg_bi[g];
                }
            }
            sel_id[k] = best_i;
            const float sw = sm_score[best_i];
            sel_w[k] = sw;
            sum_w += sw;
            sm_key[best_i] = -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        const float scale = (sum_w > 0.0f) ? (a.routed_scale / sum_w) : 0.0f;
        const ulong base = ulong(m) * ulong(K_top);
        for (uint k = 0u; k < K_top; ++k) {
            topk_ids[base + ulong(k)] = int(sel_id[k]);
            topk_weights[base + ulong(k)] = sel_w[k] * scale;
        }
    }
}

// 3B. Decode (M=1..4): Zero-Atomic Pure-ALU MXFP4_G32 w1 GEMV (768 -> 4096) + exact moe.py clamped_relu2(16.0)
//     Emits 32-neuron MXFP4-group bitmask into nz_mask (buffer 4, 512 B/slot) AND L2-resident dense BF16 into
//     h_dense (buffer 5, 8 KiB/slot)! ZERO atomics, ZERO prefix-scan contention, 100.000% deterministic!
// Grid: ((expert_hidden + 63) / 64, top_k, M), TG: (128, 1, 1) (4 SGs), TG-SRAM: 4,352 B
kernel void nc_mxfp4_w1_clamped_relu2_compact(
    const device bfloat* latent_in [[buffer(0)]],   // [M, K=768] BF16
    const device uint4* W1_q4 [[buffer(1)]],        // [E, N=4096, K/32] uint4 (= 16 B/grp)
    const device uchar* W1_s [[buffer(2)]],         // [E, N=4096, K/32] E8M0 uint8
    const device int* topk_ids [[buffer(3)]],       // [M, top_k] int32
    device uint* nz_mask [[buffer(4)]],             // [M * top_k, N/32] uint32 bitmask (512 B/slot)
    device bfloat* h_dense [[buffer(5)]],           // [M * top_k, N] BF16 (8 KiB/slot, L2-resident!)
    device atomic_uint* nnz_buf [[buffer(6)]],      // unused (kept in ABI for compatibility)
    device bfloat* dense_h_out [[buffer(7)]],       // optional [M, top_k, N] BF16 (if write_dense_h)
    constant NcMxfp4MoeArgs& a [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    (void)nnz_buf;
    const uint n_tile_base = tgid.x * 64u;
    const uint slot = tgid.y;
    const uint tok = tgid.z;
    if (n_tile_base >= a.expert_hidden || slot >= a.top_k || tok >= a.M) return;

    const uint K = a.latent_dim;
    const uint N = a.expert_hidden;
    const uint n_grp = K >> 5u; // 24 for K=768
    const uint slot_flat = tok * a.top_k + slot;
    const uint e_id = uint(topk_ids[slot_flat]);

    // TG-SRAM: 4,096 B (x_smem up to K=1024) + 256 B (tg_h) = 4,352 B
    threadgroup float x_smem[1024];
    threadgroup float tg_h[64];

    // Preload latent_in[tok, 0..K-1] into TG-SRAM when K <= 1024 (always true for K=768!)
    const device bfloat* x_row = latent_in + ulong(tok) * ulong(K);
    const bool x_cached = (K <= 1024u);
    if (x_cached) {
        for (uint k = tid; k < K; k += 128u) {
            x_smem[k] = float(x_row[k]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const threadgroup float4* x_smem4 = (const threadgroup float4*)x_smem;
    const ulong exp_base = ulong(e_id) * ulong(N) * ulong(n_grp);
    const device uint4* w1_q_e = W1_q4 + exp_base;
    const device uchar* w1_s_e = W1_s + exp_base;

    const uint row_in_sg = lane >> 3u; // 0..3 -> 4 rows/SG -> 16 rows/iter across 4 SGs -> 4 iters = 64 rows!
    const uint sub = lane & 7u;        // 0..7 -> 8 lanes/row (for K=768: 3 groups/lane exact!)
    const float cs = a.clamp_scale;
    const float inv_cs = 1.0f / cs;

    #pragma unroll
    for (uint iter = 0u; iter < 4u; ++iter) {
        const uint local_r = iter * 16u + sgid * 4u + row_in_sg;
        const uint row = n_tile_base + local_r;
        float acc = 0.0f;
        if (row < N) {
            const device uint4* wr_q = w1_q_e + ulong(row) * ulong(n_grp);
            const device uchar* wr_s = w1_s_e + ulong(row) * ulong(n_grp);
            if (x_cached && n_grp == 24u) {
                // Fast unrolled K=768 path: issue all 3 cache lines up front to hide DRAM latency!
                const uint4 q0 = wr_q[sub];
                const uint4 q1 = wr_q[sub + 8u];
                const uint4 q2 = wr_q[sub + 16u];
                const float s0 = nc_e8m0_to_f32(uint(wr_s[sub]));
                const float s1 = nc_e8m0_to_f32(uint(wr_s[sub + 8u]));
                const float s2 = nc_e8m0_to_f32(uint(wr_s[sub + 16u]));
                acc = fma(nc_mxfp4_dot32_alu(q0, x_smem4 + sub * 8u), s0, acc);
                acc = fma(nc_mxfp4_dot32_alu(q1, x_smem4 + (sub + 8u) * 8u), s1, acc);
                acc = fma(nc_mxfp4_dot32_alu(q2, x_smem4 + (sub + 16u) * 8u), s2, acc);
            } else if (x_cached) {
                for (uint g = sub; g < n_grp; g += 8u) {
                    const uint4 qw = wr_q[g];
                    const float sc = nc_e8m0_to_f32(uint(wr_s[g]));
                    acc = fma(nc_mxfp4_dot32_alu(qw, x_smem4 + g * 8u), sc, acc);
                }
            } else {
                for (uint g = sub; g < n_grp; g += 8u) {
                    const uint4 qw = wr_q[g];
                    const float sc = nc_e8m0_to_f32(uint(wr_s[g]));
                    const device uint4* xp = (const device uint4*)(x_row + g * 32u);
                    float gd = 0.0f;
                    const uint words[4] = {qw.x, qw.y, qw.z, qw.w};
                    #pragma unroll
                    for (uint c = 0u; c < 4u; ++c) {
                        float4 wa, wb;
                        nc_e2m1_u32_f4x2_scaled(words[c], wa, wb);
                        const uint4 xv = xp[c];
                        const bfloat2 b0 = as_type<bfloat2>(xv.x), b1 = as_type<bfloat2>(xv.y);
                        const bfloat2 b2 = as_type<bfloat2>(xv.z), b3 = as_type<bfloat2>(xv.w);
                        gd += dot(float4(float(b0.x), float(b0.y), float(b1.x), float(b1.y)), wa)
                            + dot(float4(float(b2.x), float(b2.y), float(b3.x), float(b3.y)), wb);
                    }
                    acc = fma(gd * 16384.0f, sc, acc);
                }
            }
        }

        // Exact 8-lane reduction within sub-group
        acc += simd_shuffle_xor(acc, ushort(1u));
        acc += simd_shuffle_xor(acc, ushort(2u));
        acc += simd_shuffle_xor(acc, ushort(4u));

        if (sub == 0u) {
            float hv = 0.0f;
            if (row < N) {
                // Exact moe.py rounding: F.linear BF16 -> 16*tanh(x/16) -> BF16 -> relu^2 -> BF16!
                hv = nc_clamped_relu2_moe_f32(float(bfloat(acc)), cs, inv_cs);
            }
            tg_h[local_r] = hv;
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Zero-atomic 1-cycle simd_or 32-bit group bitmask + coalesced L2 dense BF16 write!
    if (tid < 64u) {
        const uint row = n_tile_base + tid;
        const float hv = tg_h[tid];
        const bfloat hbf = bfloat(hv);
        if (row < N) {
            const ulong dst_off = ulong(slot_flat) * ulong(N) + ulong(row);
            h_dense[dst_off] = hbf;
            if (a.write_dense_h != 0u) dense_h_out[dst_off] = hbf;
        }
        const uint mask32 = simd_or((hv != 0.0f) ? (1u << lane) : 0u);
        if (lane == 0u) {
            const uint n_kgrp = (N + 31u) >> 5u;
            const uint grp_id = tgid.x * 2u + sgid;
            if (grp_id < n_kgrp) {
                nz_mask[ulong(slot_flat) * ulong(n_kgrp) + ulong(grp_id)] = mask32;
            }
        }
    }
}

// 3C.1 Decode (M=1..4) Bitmask-Grouped 100%-Coalesced Sparse MXFP4_G32_T w2 Producer (ZERO atomics!)
//      - 256 output dims/TG (32 lanes x 8 dims = 128 B W2_q = 1.0 FULL cache line, 256 B W2_s = 2.0 FULL cache lines!)
//      - 8 SGs (256 threads), num_splits=4 -> 120 TGs (3.0 full waves on M5 Max!), low register pressure,
//        hoists W2_s scale ONCE per non-empty 32-neuron group, pure-ALU half2 E2M1, 100.000% deterministic!
// Grid: ((latent_dim + 255) / 256, num_splits, M * top_k), TG: (256, 1, 1) (8 SGs), TG-SRAM: 8,192 B
kernel void nc_mxfp4_w2_t_sparse_part(
    const device uint* nz_mask [[buffer(0)]],       // [M * top_k, K/32] uint32 bitmask
    const device bfloat* h_dense [[buffer(1)]],     // [M * top_k, K] BF16 (L2-resident!)
    const device uint* nnz_buf [[buffer(2)]],       // unused (kept in ABI)
    const device uchar* W2_q [[buffer(3)]],         // [E, K=4096, N/2=384] packed E2M1 uint8
    const device uchar* W2_s [[buffer(4)]],         // [E, K/32=128, N=768] E8M0 uint8
    const device int* topk_ids [[buffer(5)]],       // [M, top_k] int32
    const device float* topk_weights [[buffer(6)]], // [M, top_k] FP32
    device float* partials [[buffer(7)]],           // [M * top_k * num_splits, N=768] FP32
    constant NcMxfp4MoeArgs& a [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    (void)nnz_buf;
    const uint n0 = tgid.x * 256u;
    const uint sp = tgid.y;
    const uint slot_flat = tgid.z;
    const uint N = a.latent_dim;
    const uint K = a.expert_hidden;
    const uint num_splits = max(1u, (a.out_is_f32 >> 8u) & 0xFFu);
    if (n0 >= N || sp >= num_splits || slot_flat >= a.M * a.top_k) return;

    const uint n_kgrp = K >> 5u; // 128 for K=4096
    const uint g_chunk = (n_kgrp + num_splits - 1u) / num_splits;
    const uint g_start = min(n_kgrp, sp * g_chunk);
    const uint g_end   = min(n_kgrp, g_start + g_chunk);

    const uint e_id = uint(topk_ids[slot_flat]);
    const float rw = topk_weights[slot_flat];

    const device uint* mask_row = nz_mask + ulong(slot_flat) * ulong(n_kgrp);
    const device bfloat* h_row  = h_dense + ulong(slot_flat) * ulong(K);

    const ulong half_N    = ulong(N >> 1u);
    const ulong q_row_u32 = ulong(N >> 3u); // 1 uint32 = 8 nibbles = 8 output dims
    const ulong s_row_u2  = ulong(N >> 3u); // 1 uint2  = 8 scale bytes = 8 output dims
    const device uint*  w2q_e = (const device uint*)(W2_q + ulong(e_id) * ulong(K) * half_N);
    const device uint2* w2s_e = (const device uint2*)(W2_s + ulong(e_id) * ulong(n_kgrp) * ulong(N));

    const ulong n_u_off = ulong((n0 >> 3u) + lane);
    const bool lane_valid = (n0 + lane * 8u < N);

    float4 a0 = float4(0.0f), a1 = float4(0.0f);

    if (lane_valid && rw != 0.0f) {
        for (uint g = g_start + sgid; g < g_end; g += 8u) {
            uint mask = mask_row[g];
            if (mask == 0u) continue;

            // Load W2_s ONCE for all active neurons in this 32-neuron MXFP4 group (256 B coalesced!)
            const uint2 sw = w2s_e[ulong(g) * s_row_u2 + n_u_off];
            const float4 s0 = float4(nc_e8m0_to_f32(sw.x & 0xFFu), nc_e8m0_to_f32((sw.x >> 8u) & 0xFFu),
                                     nc_e8m0_to_f32((sw.x >> 16u) & 0xFFu), nc_e8m0_to_f32(sw.x >> 24u)) * 16384.0f;
            const float4 s1 = float4(nc_e8m0_to_f32(sw.y & 0xFFu), nc_e8m0_to_f32((sw.y >> 8u) & 0xFFu),
                                     nc_e8m0_to_f32((sw.y >> 16u) & 0xFFu), nc_e8m0_to_f32(sw.y >> 24u)) * 16384.0f;

            float4 ga0 = float4(0.0f), ga1 = float4(0.0f);
            const uint k_base = g << 5u;
            while (mask != 0u) {
                const uint k0 = k_base + ctz(mask); mask &= (mask - 1u);
                const float h0 = float(h_row[k0]);
                const uint qw0 = w2q_e[ulong(k0) * q_row_u32 + n_u_off];
                const bool v1 = (mask != 0u);
                uint qw1 = 0u; float h1 = 0.0f;
                if (v1) { const uint k1 = k_base + ctz(mask); mask &= (mask - 1u); h1 = float(h_row[k1]); qw1 = w2q_e[ulong(k1) * q_row_u32 + n_u_off]; }
                const bool v2 = (mask != 0u);
                uint qw2 = 0u; float h2 = 0.0f;
                if (v2) { const uint k2 = k_base + ctz(mask); mask &= (mask - 1u); h2 = float(h_row[k2]); qw2 = w2q_e[ulong(k2) * q_row_u32 + n_u_off]; }
                const bool v3 = (mask != 0u);
                uint qw3 = 0u; float h3 = 0.0f;
                if (v3) { const uint k3 = k_base + ctz(mask); mask &= (mask - 1u); h3 = float(h_row[k3]); qw3 = w2q_e[ulong(k3) * q_row_u32 + n_u_off]; }

                { float4 wa, wb; nc_e2m1_u32_f4x2_scaled(qw0, wa, wb); ga0 = fma(wa, h0, ga0); ga1 = fma(wb, h0, ga1); }
                if (v1) { float4 wa, wb; nc_e2m1_u32_f4x2_scaled(qw1, wa, wb); ga0 = fma(wa, h1, ga0); ga1 = fma(wb, h1, ga1); }
                if (v2) { float4 wa, wb; nc_e2m1_u32_f4x2_scaled(qw2, wa, wb); ga0 = fma(wa, h2, ga0); ga1 = fma(wb, h2, ga1); }
                if (v3) { float4 wa, wb; nc_e2m1_u32_f4x2_scaled(qw3, wa, wb); ga0 = fma(wa, h3, ga0); ga1 = fma(wb, h3, ga1); }
            }
            a0 = fma(ga0, s0, a0);
            a1 = fma(ga1, s1, a1);
        }
    }

    threadgroup float sg_out[8][256]; // 8,192 B (0 shuffles needed!)
    const uint b = lane * 8u;
    sg_out[sgid][b + 0u] = a0.x; sg_out[sgid][b + 1u] = a0.y;
    sg_out[sgid][b + 2u] = a0.z; sg_out[sgid][b + 3u] = a0.w;
    sg_out[sgid][b + 4u] = a1.x; sg_out[sgid][b + 5u] = a1.y;
    sg_out[sgid][b + 6u] = a1.z; sg_out[sgid][b + 7u] = a1.w;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (n0 + tid < N) {
        const float sum = ((sg_out[0][tid] + sg_out[1][tid]) + (sg_out[2][tid] + sg_out[3][tid]))
                        + ((sg_out[4][tid] + sg_out[5][tid]) + (sg_out[6][tid] + sg_out[7][tid]));
        partials[(ulong(slot_flat) * ulong(num_splits) + ulong(sp)) * ulong(N) + ulong(n0 + tid)] = sum * rw;
    }
}

// 3C.2 Decode (M=1..4) Sparse MXFP4_G32_T Reducer (L2-resident -> latent_out [M, 768] BF16/FP32!)
// Grid: (M, 1, 1), TG: (256, 1, 1), TG-SRAM: 0 B
kernel void nc_mxfp4_w2_t_sparse_reduce(
    const device float* partials [[buffer(0)]], // [M, top_k * num_splits, N] FP32
    device bfloat* out_bf16 [[buffer(1)]],      // [M, N] BF16
    device float* out_f32 [[buffer(2)]],        // [M, N] FP32 (if out_is_f32 & 1)
    constant NcMxfp4MoeArgs& a [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint tok = tgid;
    if (tok >= a.M) return;
    const uint N = a.latent_dim;
    const uint num_splits = max(1u, (a.out_is_f32 >> 8u) & 0xFFu);
    const uint total_parts = a.top_k * num_splits;
    const ulong tok_base = ulong(tok) * ulong(total_parts) * ulong(N);
    const bool is_f32 = (a.out_is_f32 & 1u) != 0u;
    for (uint n = tid; n < N; n += 256u) {
        float acc = 0.0f;
        for (uint s = 0u; s < total_parts; ++s) {
            acc += partials[tok_base + ulong(s) * ulong(N) + ulong(n)];
        }
        const ulong dst = ulong(tok) * ulong(N) + ulong(n);
        if (is_f32) out_f32[dst] = acc;
        else        out_bf16[dst] = bfloat(acc);
    }
}

// 3C.2b Fused MXFP4_G32_T Reducer + RMSNorm(D=768) + optional RHT-128 (0-ULP bit-exact, eliminates 28 barriers!)
// Grid: (M, 1, 1), TG: (128, 1, 1), TG-SRAM: 16 B
struct NcMxfp4ReduceNormArgs {
    uint M;
    uint total_parts; // top_k * num_splits
    uint dim;         // 768
    float eps;        // 1e-5f
    uint rht_seed;    // non-zero -> fuse RHT-128 into out_y
    uint pad0;
    uint pad1;
    uint pad2;
};

kernel void nc_mxfp4_w2_t_reduce_rmsnorm(
    const device float* partials [[buffer(0)]], // [M, total_parts, 768] FP32
    const device bfloat* norm_w [[buffer(1)]],  // [768] BF16
    device bfloat* out_y [[buffer(2)]],         // [M, 768] BF16 (plain or RHT-128!)
    constant NcMxfp4ReduceNormArgs& a [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint tok = tgid;
    if (tok >= a.M) return;

    const uint nv = a.dim >> 3u; // 96 for dim=768
    const bool in_b = (tid < nv);
    const ulong tok_base = ulong(tok) * ulong(a.total_parts) * ulong(a.dim);
    const uint d0 = tid * 8u;

    uint4 xc = uint4(0u);
    if (in_b) {
        float4 v0 = float4(0.0f), v1 = float4(0.0f);
        for (uint s = 0u; s < a.total_parts; ++s) {
            const device float4* p4 = (const device float4*)(partials + tok_base + ulong(s) * ulong(a.dim) + ulong(d0));
            v0 += p4[0];
            v1 += p4[1];
        }
        // Exact BF16 intermediate rounding matching separate reduce -> rmsnorm 0-ULP!
        xc = nc_pack8_bf16(v0, v1);
    }

    threadgroup float sg_sq[4];
    const float sg_s = simd_sum(in_b ? nc_sum_sq_u4(xc) : 0.0f);
    if (lane == 0u) sg_sq[sgid] = sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = rsqrt(((sg_sq[0] + sg_sq[1]) + (sg_sq[2] + sg_sq[3])) / float(a.dim) + a.eps);

    const device uint4* w4 = (const device uint4*)norm_w;
    device uint4* y4 = (device uint4*)(out_y + ulong(tok) * ulong(a.dim));
    const uint4 ov = in_b ? nc_rmsnorm_apply_u4(xc, w4[tid], inv) : uint4(0u);
    if (a.rht_seed != 0u) {
        const uint4 rv = nc_fwht128_u4(ov, a.rht_seed, d0, lane & 15u);
        if (in_b) y4[tid] = rv;
    } else if (in_b) {
        y4[tid] = ov;
    }
}

// 3C.3 Single-Kernel 0-Scratch Zero-Atomic Bitmask-Grouped Sparse MXFP4_G32_T Accumulate
// Grid: ((latent_dim + 63) / 64, M, 1), TG: (256, 1, 1) (8 SGs), TG-SRAM: 2,048 B
kernel void nc_mxfp4_w2_t_sparse_accum(
    const device uint* nz_mask [[buffer(0)]],
    const device bfloat* h_dense [[buffer(1)]],
    const device uint* nnz_buf [[buffer(2)]],
    const device uchar* W2_q [[buffer(3)]],
    const device uchar* W2_s [[buffer(4)]],
    const device int* topk_ids [[buffer(5)]],
    const device float* topk_weights [[buffer(6)]],
    device bfloat* out_bf16 [[buffer(7)]],
    device float* out_f32 [[buffer(8)]],
    constant NcMxfp4MoeArgs& a [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    (void)nnz_buf;
    const uint n0 = tgid.x * 64u;
    const uint tok = tgid.y;
    const uint N = a.latent_dim;
    const uint K = a.expert_hidden;
    if (n0 >= N || tok >= a.M) return;

    const uint n_kgrp = K >> 5u;
    const uint n_lane = lane & 7u;      // 0..7 -> 8 output dims/lane -> 64 dims exact!
    const uint t_grp  = (sgid << 2u) | (lane >> 3u); // 0..31 -> 32 concurrent groups!
    const ulong half_N    = ulong(N >> 1u);
    const ulong q_row_u32 = ulong(N >> 3u);
    const ulong s_row_u2  = ulong(N >> 3u);
    const ulong n_u_off   = ulong((n0 >> 3u) + n_lane);
    const bool lane_valid = (n0 + n_lane * 8u < N);

    float4 tot0 = float4(0.0f), tot1 = float4(0.0f);

    for (uint slot = 0u; slot < a.top_k; ++slot) {
        const uint slot_flat = tok * a.top_k + slot;
        const uint e_id = uint(topk_ids[slot_flat]);
        const float rw = topk_weights[slot_flat];
        if (rw == 0.0f) continue;

        const device uint* mask_row = nz_mask + ulong(slot_flat) * ulong(n_kgrp);
        const device bfloat* h_row  = h_dense + ulong(slot_flat) * ulong(K);
        const device uint*  w2q_e = (const device uint*)(W2_q + ulong(e_id) * ulong(K) * half_N);
        const device uint2* w2s_e = (const device uint2*)(W2_s + ulong(e_id) * ulong(n_kgrp) * ulong(N));

        float4 e0 = float4(0.0f), e1 = float4(0.0f);
        if (lane_valid) {
            for (uint g = t_grp; g < n_kgrp; g += 32u) {
                uint mask = mask_row[g];
                if (mask == 0u) continue;
                const uint2 sw = w2s_e[ulong(g) * s_row_u2 + n_u_off];
                const float4 s0 = float4(nc_e8m0_to_f32(sw.x & 0xFFu), nc_e8m0_to_f32((sw.x >> 8u) & 0xFFu),
                                         nc_e8m0_to_f32((sw.x >> 16u) & 0xFFu), nc_e8m0_to_f32(sw.x >> 24u)) * 16384.0f;
                const float4 s1 = float4(nc_e8m0_to_f32(sw.y & 0xFFu), nc_e8m0_to_f32((sw.y >> 8u) & 0xFFu),
                                         nc_e8m0_to_f32((sw.y >> 16u) & 0xFFu), nc_e8m0_to_f32(sw.y >> 24u)) * 16384.0f;
                float4 ga0 = float4(0.0f), ga1 = float4(0.0f);
                const uint k_base = g << 5u;
                while (mask != 0u) {
                    const uint bit = ctz(mask);
                    mask &= (mask - 1u);
                    const uint k = k_base + bit;
                    const float h = float(h_row[k]);
                    const uint qw = w2q_e[ulong(k) * q_row_u32 + n_u_off];
                    float4 w0, w1;
                    nc_e2m1_u32_f4x2_scaled(qw, w0, w1);
                    ga0 = fma(w0, h, ga0);
                    ga1 = fma(w1, h, ga1);
                }
                e0 = fma(ga0, s0, e0);
                e1 = fma(ga1, s1, e1);
            }
        }
        tot0 = fma(e0, rw, tot0);
        tot1 = fma(e1, rw, tot1);
    }

    tot0 += simd_shuffle_xor(tot0, ushort(8u)); tot0 += simd_shuffle_xor(tot0, ushort(16u));
    tot1 += simd_shuffle_xor(tot1, ushort(8u)); tot1 += simd_shuffle_xor(tot1, ushort(16u));

    threadgroup float sg_out[8][64];
    if (lane < 8u) {
        const uint b = lane * 8u;
        sg_out[sgid][b + 0u] = tot0.x; sg_out[sgid][b + 1u] = tot0.y;
        sg_out[sgid][b + 2u] = tot0.z; sg_out[sgid][b + 3u] = tot0.w;
        sg_out[sgid][b + 4u] = tot1.x; sg_out[sgid][b + 5u] = tot1.y;
        sg_out[sgid][b + 6u] = tot1.z; sg_out[sgid][b + 7u] = tot1.w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 64u && n0 + tid < N) {
        const float sum = ((sg_out[0][tid] + sg_out[1][tid]) + (sg_out[2][tid] + sg_out[3][tid]))
                        + ((sg_out[4][tid] + sg_out[5][tid]) + (sg_out[6][tid] + sg_out[7][tid]));
        const ulong dst = ulong(tok) * ulong(N) + ulong(n0 + tid);
        if ((a.out_is_f32 & 1u) != 0u) out_f32[dst] = sum;
        else                           out_bf16[dst] = bfloat(sum);
    }
}

// 3D.1 Prefill GPU Bucket Sort + BM=32 Tile Map + Deterministic Inverse Slot Map (1 TG, 0 CPU sync!)
//      tile_meta[t] = uint4(expert_id, sorted_row_start, tile_m_count, 0)
// Grid: (1, 1, 1), TG: (512, 1, 1) (16 SGs), TG-SRAM: 6,272 B
kernel void nc_moe_bucket_sort(
    const device int* topk_ids [[buffer(0)]],       // [M * top_k]
    const device float* topk_weights [[buffer(1)]], // [M * top_k]
    device uint* sorted_tok_ids [[buffer(2)]],      // [M * top_k]
    device float* sorted_weights [[buffer(3)]],     // [M * top_k]
    device uint* inv_slot_map [[buffer(4)]],        // [M * top_k] (tok*top_k+slot -> sorted_row)
    device uint4* tile_meta [[buffer(5)]],          // [max_tiles]
    device uint* total_tiles [[buffer(6)]],         // [1]
    constant NcMoeBucketArgs& a [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup atomic_uint sm_cnt[512];
    threadgroup uint sm_off[512];
    threadgroup uint sm_tile_base[512];
    threadgroup uint sg_c_tot[16];
    threadgroup uint sg_t_tot[16];

    const uint E = a.num_experts;
    const uint total = a.M * a.top_k;

    atomic_store_explicit(&sm_cnt[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 1. Histogram assignments per expert
    for (uint idx = tid; idx < total; idx += 512u) {
        const uint e = uint(topk_ids[idx]);
        if (e < E) atomic_fetch_add_explicit(&sm_cnt[e], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Exclusive prefix sums for sorted offsets AND BM=32 tile counts
    const uint my_cnt = (tid < E) ? atomic_load_explicit(&sm_cnt[tid], memory_order_relaxed) : 0u;
    const uint my_tiles = (my_cnt + 31u) >> 5u;

    const uint c_in_sg = simd_prefix_exclusive_sum(my_cnt);
    const uint t_in_sg = simd_prefix_exclusive_sum(my_tiles);
    if (lane == 31u) {
        sg_c_tot[sgid] = c_in_sg + my_cnt;
        sg_t_tot[sgid] = t_in_sg + my_tiles;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgid == 0u) {
        const uint cv = (lane < 16u) ? sg_c_tot[lane] : 0u;
        const uint tv = (lane < 16u) ? sg_t_tot[lane] : 0u;
        const uint cb = simd_prefix_exclusive_sum(cv);
        const uint tb = simd_prefix_exclusive_sum(tv);
        if (lane < 16u) { sg_c_tot[lane] = cb; sg_t_tot[lane] = tb; }
        if (lane == 15u) total_tiles[0] = tb + tv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint my_off = sg_c_tot[sgid] + c_in_sg;
    const uint my_tb  = sg_t_tot[sgid] + t_in_sg;
    sm_off[tid] = my_off;
    sm_tile_base[tid] = my_tb;
    // Reuse sm_cnt[] as write cursor initialized to sm_off[]
    atomic_store_explicit(&sm_cnt[tid], my_off, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Emit BM=32 tile descriptors for all active experts
    if (tid < E && my_tiles > 0u) {
        for (uint t = 0u; t < my_tiles; ++t) {
            const uint r_start = my_off + t * 32u;
            const uint r_cnt = min(32u, my_cnt - t * 32u);
            tile_meta[my_tb + t] = uint4(tid, r_start, r_cnt, 0u);
        }
    }

    // 4. Scatter assignments into expert-contiguous order + record inverse map
    for (uint idx = tid; idx < total; idx += 512u) {
        const uint e = uint(topk_ids[idx]);
        if (e < E) {
            const uint pos = atomic_fetch_add_explicit(&sm_cnt[e], 1u, memory_order_relaxed);
            sorted_tok_ids[pos] = idx / a.top_k;
            sorted_weights[pos] = topk_weights[idx];
            inv_slot_map[idx] = pos;
        }
    }
}

// 3D.2 Prefill Grouped MXFP4_G32 w1 NAX matmul2d (BM=32, BN=64, BK=64) + exact moe.py clamped_relu2(16.0)!
//      On-the-fly token gather into A_sm[32, 64] + on-the-fly MXFP4 dequant into B_sm[64, 64] -> 13.3 KiB TG-SRAM!
// Grid: ((expert_hidden + 63) / 64, max_tiles, 1), TG: (128, 1, 1), TG-SRAM: 13,312 B
kernel void nc_mxfp4_w1_grouped_nax(
    const device bfloat* latent_in [[buffer(0)]],   // [M, K=768] BF16
    const device uint4* W1_q4 [[buffer(1)]],        // [E, N=4096, K/32] uint4
    const device uchar* W1_s [[buffer(2)]],         // [E, N=4096, K/32] E8M0 uint8
    const device uint* sorted_tok_ids [[buffer(3)]],
    const device uint4* tile_meta [[buffer(4)]],
    const device uint* total_tiles [[buffer(5)]],
    device bfloat* H_sorted [[buffer(6)]],          // [M * top_k, N=4096] BF16
    constant NcMxfp4MoeArgs& a [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint tile_idx = tgid.y;
    if (tile_idx >= total_tiles[0]) return;

    const uint4 meta = tile_meta[tile_idx];
    const uint e_id = meta.x;
    const uint r0   = meta.y;
    const uint m_cnt = meta.z;
    const uint n0 = tgid.x * 64u;
    const uint N = a.expert_hidden;
    const uint K = a.latent_dim;
    if (n0 >= N || m_cnt == 0u) return;

    threadgroup uint4 A_u4[(32 * 64) / 8];          // 4,096 B
    threadgroup uint4 B_u4[(64 * 64) / 8];          // 8,192 B  (Total = 12,288 B, 0 LUT bank conflicts!)

    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tA((threadgroup bfloat*)A_u4, dextents<int32_t, 2>(64, 32));
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tB((threadgroup bfloat*)B_u4, dextents<int32_t, 2>(64, 64));

    constexpr auto desc = matmul2d_descriptor(32, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto acc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;

    const uint n_grp = K >> 5u;
    const uint n_kblk = K >> 6u;
    const device uint4* w1q_e = W1_q4 + ulong(e_id) * ulong(N) * ulong(n_grp);
    const device uchar* w1s_e = W1_s  + ulong(e_id) * ulong(N) * ulong(n_grp);

    const uint a_row = tid >> 2u;   // 0..31
    const uint a_col = tid & 3u;    // 0..3 (each thread loads 2 uint4s = 16 bf16s -> 64 exact!)
    const uint a_tok = (a_row < m_cnt) ? sorted_tok_ids[r0 + a_row] : 0u;
    const device uint4* x_tok4 = (const device uint4*)(latent_in + ulong(a_tok) * ulong(K));

    const uint b_ln = tid >> 1u;    // 0..63
    const uint b_half = tid & 1u;   // 0..1 (1 MXFP4 group of 32 weights per thread!)
    const uint b_gn = n0 + b_ln;
    const bool b_valid = (b_gn < N);
    const device uint4* wq_row = b_valid ? (w1q_e + ulong(b_gn) * ulong(n_grp)) : w1q_e;
    const device uchar* ws_row = b_valid ? (w1s_e + ulong(b_gn) * ulong(n_grp)) : w1s_e;
    threadgroup uint4* b_dst4 = B_u4 + b_ln * 8u + b_half * 4u;

    for (uint kb = 0u; kb < n_kblk; ++kb) {
        // Load A_sm[32, 64]
        if (a_row < m_cnt) {
            const ulong x_off = ulong(kb) * 8ULL + ulong(a_col) * 2ULL;
            A_u4[a_row * 8u + a_col * 2u + 0u] = x_tok4[x_off + 0u];
            A_u4[a_row * 8u + a_col * 2u + 1u] = x_tok4[x_off + 1u];
        } else {
            A_u4[a_row * 8u + a_col * 2u + 0u] = uint4(0u);
            A_u4[a_row * 8u + a_col * 2u + 1u] = uint4(0u);
        }

        // Dequantize B_sm[64, 64] from MXFP4_G32
        if (b_valid) {
            const uint g = kb * 2u + b_half;
            const uint4 qw = wq_row[g];
            const float sc = nc_e8m0_to_f32(uint(ws_row[g]));
            const uint words[4] = {qw.x, qw.y, qw.z, qw.w};
            #pragma unroll
            for (uint c = 0u; c < 4u; ++c) {
                const uint w = words[c];
                b_dst4[c] = nc_pack8_bf16(nc_e2m1_u16_f4(w & 0xFFFFu) * sc, nc_e2m1_u16_f4(w >> 16u) * sc);
            }
        } else {
            b_dst4[0] = uint4(0u); b_dst4[1] = uint4(0u); b_dst4[2] = uint4(0u); b_dst4[3] = uint4(0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        op.run(tA, tB, acc);
        if (kb + 1u < n_kblk) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float cs = a.clamp_scale;
    const float inv_cs = 1.0f / cs;
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            const uint ln = uint(idx[0]);
            const uint lm = uint(idx[1]);
            if (lm < m_cnt && n0 + ln < N) {
                const float hv = nc_clamped_relu2_moe_f32(float(bfloat(acc[i])), cs, inv_cs);
                H_sorted[ulong(r0 + lm) * ulong(N) + ulong(n0 + ln)] = bfloat(hv);
            }
        }
    }
}

// 3D.3 Prefill Grouped MXFP4_G32_T w2 NAX matmul2d (BM=32, BN=64, BK=64, transpose_right=false!)
//      Exploits native transposed [E, K=4096, N/2=384] + [E, K/32=128, N=768] directly with ZERO bank conflicts
//      + exact dynamic zero-tile skipping! Multiplies output by sorted_weights[r] -> Y_sorted [M*top_k, N] FP32!
// Grid: ((latent_dim + 63) / 64, max_tiles, 1), TG: (128, 1, 1), TG-SRAM: 13,316 B
kernel void nc_mxfp4_w2_t_grouped_nax(
    const device bfloat* H_sorted [[buffer(0)]],    // [M * top_k, K=4096] BF16
    const device uchar* W2_q [[buffer(1)]],         // [E, K=4096, N/2=384] packed E2M1 uint8
    const device uchar* W2_s [[buffer(2)]],         // [E, K/32=128, N=768] E8M0 uint8
    const device float* sorted_weights [[buffer(3)]],
    const device uint4* tile_meta [[buffer(4)]],
    const device uint* total_tiles [[buffer(5)]],
    device float* Y_sorted [[buffer(6)]],           // [M * top_k, N=768] FP32
    constant NcMxfp4MoeArgs& a [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint tile_idx = tgid.y;
    if (tile_idx >= total_tiles[0]) return;

    const uint4 meta = tile_meta[tile_idx];
    const uint e_id  = meta.x;
    const uint r0    = meta.y;
    const uint m_cnt = meta.z;
    const uint n0 = tgid.x * 64u;
    const uint N = a.latent_dim;
    const uint K = a.expert_hidden;
    if (n0 >= N || m_cnt == 0u) return;

    threadgroup uint4 A_u4[(32 * 64) / 8];          // 4,096 B
    threadgroup uint4 B_u4[(64 * 64) / 8];          // 8,192 B
    threadgroup atomic_uint tile_any_nz;            //     4 B (Total = 12,292 B, 0 LUT bank conflicts!)

    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tA((threadgroup bfloat*)A_u4, dextents<int32_t, 2>(64, 32));
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tB((threadgroup bfloat*)B_u4, dextents<int32_t, 2>(64, 64));

    constexpr auto desc = matmul2d_descriptor(32, 64, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto acc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;

    const uint n_kblk = K >> 6u;
    const ulong half_N = ulong(N >> 1u);
    const device uchar* w2q_e = W2_q + ulong(e_id) * ulong(K) * half_N;
    const device uchar* w2s_e = W2_s + ulong(e_id) * ulong(K >> 5u) * ulong(N);

    const uint a_row = tid >> 2u;   // 0..31
    const uint a_col = tid & 3u;    // 0..3
    const device uint4* h_row4 = (a_row < m_cnt) ? (const device uint4*)(H_sorted + ulong(r0 + a_row) * ulong(K)) : (const device uint4*)H_sorted;

    const uint k_loc = tid >> 1u;   // 0..63
    const uint half_i = tid & 1u;   // 0..1 -> 32 output dims/thread (16 B W2_q + 32 B W2_s!)
    const uint n_sub = n0 + half_i * 32u;
    const bool n_valid = (n_sub < N);
    threadgroup uint4* b_dst4 = B_u4 + k_loc * 8u + half_i * 4u;

    for (uint kb = 0u; kb < n_kblk; ++kb) {
        if (tid == 0u) atomic_store_explicit(&tile_any_nz, 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint nz_bits = 0u;
        if (a_row < m_cnt) {
            const ulong h_off = ulong(kb) * 8ULL + ulong(a_col) * 2ULL;
            const uint4 v0 = h_row4[h_off + 0u];
            const uint4 v1 = h_row4[h_off + 1u];
            A_u4[a_row * 8u + a_col * 2u + 0u] = v0;
            A_u4[a_row * 8u + a_col * 2u + 1u] = v1;
            nz_bits = (v0.x | v0.y | v0.z | v0.w | v1.x | v1.y | v1.z | v1.w);
        } else {
            A_u4[a_row * 8u + a_col * 2u + 0u] = uint4(0u);
            A_u4[a_row * 8u + a_col * 2u + 1u] = uint4(0u);
        }
        if (simd_any(nz_bits != 0u) && (tid & 31u) == 0u) {
            atomic_store_explicit(&tile_any_nz, 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (atomic_load_explicit(&tile_any_nz, memory_order_relaxed) == 0u) continue;

        if (n_valid) {
            const uint k_glob = kb * 64u + k_loc;
            const uint4 qw = *(const device uint4*)(w2q_e + ulong(k_glob) * half_N + ulong(n_sub >> 1u));
            const device uint4* sp = (const device uint4*)(w2s_e + ulong(k_glob >> 5u) * ulong(N) + ulong(n_sub));
            const uint4 sw0 = sp[0], sw1 = sp[1];
            const uint q_arr[4] = {qw.x, qw.y, qw.z, qw.w};
            const uint2 s_arr[4] = {uint2(sw0.x, sw0.y), uint2(sw0.z, sw0.w), uint2(sw1.x, sw1.y), uint2(sw1.z, sw1.w)};
            #pragma unroll
            for (uint c = 0u; c < 4u; ++c) {
                const uint w = q_arr[c];
                const uint2 sw = s_arr[c];
                const float4 sc0 = float4(nc_e8m0_to_f32(sw.x & 0xFFu), nc_e8m0_to_f32((sw.x >> 8u) & 0xFFu),
                                          nc_e8m0_to_f32((sw.x >> 16u) & 0xFFu), nc_e8m0_to_f32(sw.x >> 24u));
                const float4 sc1 = float4(nc_e8m0_to_f32(sw.y & 0xFFu), nc_e8m0_to_f32((sw.y >> 8u) & 0xFFu),
                                          nc_e8m0_to_f32((sw.y >> 16u) & 0xFFu), nc_e8m0_to_f32(sw.y >> 24u));
                b_dst4[c] = nc_pack8_bf16(nc_e2m1_u16_f4(w & 0xFFFFu) * sc0, nc_e2m1_u16_f4(w >> 16u) * sc1);
            }
        } else {
            b_dst4[0] = uint4(0u); b_dst4[1] = uint4(0u); b_dst4[2] = uint4(0u); b_dst4[3] = uint4(0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        op.run(tA, tB, acc);
        if (kb + 1u < n_kblk) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            const uint ln = uint(idx[0]);
            const uint lm = uint(idx[1]);
            if (lm < m_cnt && n0 + ln < N) {
                const uint r_glob = r0 + lm;
                Y_sorted[ulong(r_glob) * ulong(N) + ulong(n0 + ln)] = acc[i] * sorted_weights[r_glob];
            }
        }
    }
}

// 3D.4 Zero-Atomic Deterministic Token Gather-Sum across top_k slots -> latent_out [M, 768] BF16/FP32!
// Grid: (M, 1, 1), TG: (256, 1, 1), TG-SRAM: 0 B
kernel void nc_moe_scatter_accum(
    const device float* Y_sorted [[buffer(0)]],      // [M * top_k, N] FP32
    const device uint* inv_slot_map [[buffer(1)]],   // [M, top_k] uint32
    device bfloat* out_bf16 [[buffer(2)]],           // [M, N] BF16
    device float* out_f32 [[buffer(3)]],             // [M, N] FP32
    constant NcMxfp4MoeArgs& a [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint tok = tgid;
    if (tok >= a.M) return;
    const uint N = a.latent_dim;
    const ulong map_base = ulong(tok) * ulong(a.top_k);
    uint rows[16];
    for (uint s = 0u; s < a.top_k; ++s) rows[s] = inv_slot_map[map_base + ulong(s)];

    for (uint n = tid; n < N; n += 256u) {
        float acc = 0.0f;
        for (uint s = 0u; s < a.top_k; ++s) {
            acc += Y_sorted[ulong(rows[s]) * ulong(N) + ulong(n)];
        }
        const ulong dst = ulong(tok) * ulong(N) + ulong(n);
        if (a.out_is_f32 != 0u) out_f32[dst] = acc;
        else                    out_bf16[dst] = bfloat(acc);
    }
}

// 3E. Standalone Dense MXFP4_G32 & MXFP4_G32_T NAX matmul2d (single matrix [N, K], any M >= 1)
// Grid: ((N + 63) / 64, (M + 31) / 32, 1), TG: (128, 1, 1), TG-SRAM: 9,216 B
kernel void nc_mxfp4_linear_nax(
    device bfloat* X [[buffer(0)]],
    const device uint4* W_q4 [[buffer(1)]],  // [N, K/32] uint4
    const device uchar* W_s [[buffer(2)]],   // [N, K/32] E8M0 uint8
    const device bfloat* epi_vec [[buffer(3)]],
    const device bfloat* aux_in [[buffer(4)]],
    device bfloat* Y_bf16 [[buffer(5)]],
    device float* Y_f32 [[buffer(6)]],
    constant NcLinearArgs& a [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    constexpr int BM = 32, BN = 64, BK = 64;
    const int M = int(a.M), N = int(a.N), K = int(a.K);
    const int m0 = int(tgid.y) * BM, n0 = int(tgid.x) * BN;
    if (m0 >= M || n0 >= N) return;

    threadgroup uint4 B_u4[(BN * BK) / 8];

    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA(X, dextents<int32_t, 2>(K, M));
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tB((threadgroup bfloat*)B_u4, dextents<int32_t, 2>(BK, BN));
    constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mA0 = tA.slice(0, m0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(mA0), decltype(tB), float>();
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;

    const uint n_grp = a.K >> 5u;
    const uint n_kblk = a.K >> 6u;
    const uint ln = tid >> 1u, half_i = tid & 1u;
    const int gn = n0 + int(ln);
    const bool b_valid = (gn < N);
    const device uint4* wq_row = b_valid ? (W_q4 + ulong(gn) * ulong(n_grp)) : W_q4;
    const device uchar* ws_row = b_valid ? (W_s  + ulong(gn) * ulong(n_grp)) : W_s;
    threadgroup uint4* dst4 = B_u4 + ln * 8u + half_i * 4u;

    for (uint kb = 0u; kb < n_kblk; ++kb) {
        if (b_valid) {
            const uint g = kb * 2u + half_i;
            const uint4 qw = wq_row[g];
            const float sc = nc_e8m0_to_f32(uint(ws_row[g]));
            const uint words[4] = {qw.x, qw.y, qw.z, qw.w};
            #pragma unroll
            for (uint c = 0u; c < 4u; ++c) {
                const uint w = words[c];
                dst4[c] = nc_pack8_bf16(nc_e2m1_u16_f4(w & 0xFFFFu) * sc, nc_e2m1_u16_f4(w >> 16u) * sc);
            }
        } else {
            dst4[0] = uint4(0u); dst4[1] = uint4(0u); dst4[2] = uint4(0u); dst4[3] = uint4(0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sA = tA.slice(int(kb * 64u), m0);
        op.run(sA, tB, acc);
        if (kb + 1u < n_kblk) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            const int n = n0 + int(idx[0]), m = m0 + int(idx[1]);
            if (m < M && n < N) nc_linear_store_epilogue(acc[i], uint(m), uint(n), epi_vec, aux_in, Y_bf16, Y_f32, a);
        }
    }
}

kernel void nc_mxfp4_t_linear_nax(
    device bfloat* X [[buffer(0)]],
    const device uchar* W_q [[buffer(1)]],   // [K, N/2] uint8
    const device uchar* W_s [[buffer(2)]],   // [K/32, N] E8M0 uint8
    const device bfloat* epi_vec [[buffer(3)]],
    const device bfloat* aux_in [[buffer(4)]],
    device bfloat* Y_bf16 [[buffer(5)]],
    device float* Y_f32 [[buffer(6)]],
    constant NcLinearArgs& a [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    constexpr int BM = 32, BN = 64, BK = 64;
    const int M = int(a.M), N = int(a.N), K = int(a.K);
    const int m0 = int(tgid.y) * BM, n0 = int(tgid.x) * BN;
    if (m0 >= M || n0 >= N) return;

    threadgroup uint4 B_u4[(BK * BN) / 8];

    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA(X, dextents<int32_t, 2>(K, M));
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tB((threadgroup bfloat*)B_u4, dextents<int32_t, 2>(BN, BK));
    constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mA0 = tA.slice(0, m0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(mA0), decltype(tB), float>();
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;

    const uint n_kblk = a.K >> 6u;
    const ulong half_N = ulong(a.N >> 1u);
    const uint k_loc = tid >> 1u, half_i = tid & 1u;
    const uint n_sub = uint(n0) + half_i * 32u;
    const bool n_valid = (n_sub < a.N);
    threadgroup uint4* dst4 = B_u4 + k_loc * 8u + half_i * 4u;

    for (uint kb = 0u; kb < n_kblk; ++kb) {
        if (n_valid) {
            const uint k_glob = kb * 64u + k_loc;
            const uint4 qw = *(const device uint4*)(W_q + ulong(k_glob) * half_N + ulong(n_sub >> 1u));
            const device uint4* sp = (const device uint4*)(W_s + ulong(k_glob >> 5u) * ulong(a.N) + ulong(n_sub));
            const uint4 sw0 = sp[0], sw1 = sp[1];
            const uint q_arr[4] = {qw.x, qw.y, qw.z, qw.w};
            const uint2 s_arr[4] = {uint2(sw0.x, sw0.y), uint2(sw0.z, sw0.w), uint2(sw1.x, sw1.y), uint2(sw1.z, sw1.w)};
            #pragma unroll
            for (uint c = 0u; c < 4u; ++c) {
                const uint w = q_arr[c];
                const uint2 sw = s_arr[c];
                const float4 sc0 = float4(nc_e8m0_to_f32(sw.x & 0xFFu), nc_e8m0_to_f32((sw.x >> 8u) & 0xFFu),
                                          nc_e8m0_to_f32((sw.x >> 16u) & 0xFFu), nc_e8m0_to_f32(sw.x >> 24u));
                const float4 sc1 = float4(nc_e8m0_to_f32(sw.y & 0xFFu), nc_e8m0_to_f32((sw.y >> 8u) & 0xFFu),
                                          nc_e8m0_to_f32((sw.y >> 16u) & 0xFFu), nc_e8m0_to_f32(sw.y >> 24u));
                dst4[c] = nc_pack8_bf16(nc_e2m1_u16_f4(w & 0xFFFFu) * sc0, nc_e2m1_u16_f4(w >> 16u) * sc1);
            }
        } else {
            dst4[0] = uint4(0u); dst4[1] = uint4(0u); dst4[2] = uint4(0u); dst4[3] = uint4(0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sA = tA.slice(int(kb * 64u), m0);
        op.run(sA, tB, acc);
        if (kb + 1u < n_kblk) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            const int n = n0 + int(idx[0]), m = m0 + int(idx[1]);
            if (m < M && n < N) nc_linear_store_epilogue(acc[i], uint(m), uint(n), epi_vec, aux_in, Y_bf16, Y_f32, a);
        }
    }
}

// ============================================================================
// SECTION 4: Head-Major `H=3` Householder GDP (`n_heads=24, d_k=128, d_v=64, conv_k=4`)
//   Channel layout in `wqkv_gate [M, 18432]` & `conv_act [M, 16896]`:
//     Q:    [    0 ..  3071] -> [h=24, d_k=128]
//     K:    [ 3072 .. 12287] -> HEAD-MAJOR [h=24, hs=3, d_k=128]
//     V:    [12288 .. 16895] -> HEAD-MAJOR [h=24, hs=3, d_v=64]
//     Gate: [16896 .. 18431] -> [h=24, d_v=64]
//   `decay_beta [M, 96]`:
//     decay:       [ 0 .. 23] -> [h=24]
//     beta_logits: [24 .. 95] -> HEAD-MAJOR [h=24, hs=3]
//   State S: [24, 64, 128] FP32 (196,608 floats = 786,432 B); conv_state: [16896, 3] BF16
// ============================================================================

struct NcGdpConvDecodeArgs {
    uint num_slots;
    uint M_per_slot;
    uint ring_size;       // 0 = flat; > M_per_slot = ring snapshots
    uint use_slot_table;
    ulong slot_c_stride;  // BF16 elements per slot in conv pool (16896 * 3 = 50688)
    uint wqkv_stride;     // 18432 (or 16896)
    uint conv_dim;        // 16896
    uint pad0;
    uint pad1;
};

struct NcGdpStepArgs {
    uint num_slots;
    uint M_per_slot;
    uint ring_size;
    uint use_slot_table;
    ulong slot_s_stride;  // FP32 elements per slot in S pool (24 * 64 * 128 = 196608)
    uint decay_beta_stride; // 96
    float l2_eps;         // 1e-6f
    float decay_lb;       // -1e30f (unused unless lower_bound configured)
    uint has_decay_lb;    // 0
};

struct NcGdpPrefillArgs {
    uint M;
    uint num_chunks;      // ceil(M / 16)
    uint wqkv_stride;     // 18432
    uint decay_beta_stride; // 96
    float l2_eps;         // 1e-6f
    float decay_lb;
    uint has_decay_lb;
    uint conv_dim;        // 16896
};

struct NcGdpGatedNormArgs {
    uint M;
    uint gate_stride;     // 18432 (for fused wqkv_gate) or 1536 (standalone gate)
    uint gate_col_offset; // 16896 (for fused wqkv_gate) or 0 (standalone gate)
    float eps;            // 1e-5f
    uint rht_seed;        // non-zero -> 0-ULP fused RHT-128 into out_rht
    uint write_plain;     // 1 -> write plain output to out_y
    uint pad0;
    uint pad1;
};

// 4.1 GDP Causal Depthwise Conv1d (k=4) + SiLU Decode (M_per_slot = 1..4, multi-slot + verify ring!)
// Grid: ((conv_dim + 127) / 128 = 132, num_slots, 1), TG: (128, 1, 1), TG-SRAM: 0 B
kernel void nc_gdp_conv1d_silu_decode(
    const device bfloat* wqkv [[buffer(0)]],       // [num_slots * M_per_slot, wqkv_stride]
    const device bfloat* conv_w [[buffer(1)]],     // [16896, 4]
    const device bfloat* conv_in [[buffer(2)]],    // read-only [pool, 16896, 3]
    device bfloat* conv_out [[buffer(3)]],         // write-only [pool, 16896, 3]
    device bfloat* conv_act [[buffer(4)]],         // [num_slots * M_per_slot, 16896]
    const device int* slot_ids [[buffer(5)]],      // optional [num_slots]
    const device uint* cur_rings [[buffer(6)]],    // optional [num_slots]
    constant NcGdpConvDecodeArgs& a [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint ch = tgid.x * 128u + tid;
    const uint s_idx = tgid.y;
    if (ch >= a.conv_dim || s_idx >= a.num_slots || a.M_per_slot == 0u) return;

    const uint phys_slot = (a.use_slot_table != 0u) ? uint(slot_ids[s_idx]) : s_idx;
    const bool use_ring = (a.ring_size > 0u);
    const uint cur_ring = use_ring ? cur_rings[s_idx] : 0u;
    const ulong c_slot_base = use_ring
        ? (ulong(phys_slot) * ulong(a.ring_size) * a.slot_c_stride)
        : (ulong(phys_slot) * a.slot_c_stride);
    const ulong c_in_off = c_slot_base + (use_ring ? ulong(cur_ring) * a.slot_c_stride : 0ULL) + ulong(ch) * 3ULL;

    bfloat h0 = conv_in[c_in_off + 0ULL];
    bfloat h1 = conv_in[c_in_off + 1ULL];
    bfloat h2 = conv_in[c_in_off + 2ULL];
    const float w0 = float(conv_w[ulong(ch) * 4ULL + 0ULL]);
    const float w1 = float(conv_w[ulong(ch) * 4ULL + 1ULL]);
    const float w2 = float(conv_w[ulong(ch) * 4ULL + 2ULL]);
    const float w3 = float(conv_w[ulong(ch) * 4ULL + 3ULL]);

    for (uint m = 0u; m < a.M_per_slot; ++m) {
        const ulong tok = ulong(s_idx) * ulong(a.M_per_slot) + ulong(m);
        const bfloat cur = wqkv[tok * ulong(a.wqkv_stride) + ulong(ch)];
        const float c_f = fma(float(h0), w0, fma(float(h1), w1, fma(float(h2), w2, float(cur) * w3)));
        conv_act[tok * ulong(a.conv_dim) + ulong(ch)] = bfloat(nc_silu(c_f));
        h0 = h1; h1 = h2; h2 = cur;

        if (use_ring) {
            const uint dst_ring = (cur_ring + 1u + m) % a.ring_size;
            const ulong c_dst_off = c_slot_base + ulong(dst_ring) * a.slot_c_stride + ulong(ch) * 3ULL;
            conv_out[c_dst_off + 0ULL] = h0;
            conv_out[c_dst_off + 1ULL] = h1;
            conv_out[c_dst_off + 2ULL] = h2;
        }
    }

    if (!use_ring) {
        const ulong c_dst_off = c_slot_base + ulong(ch) * 3ULL;
        conv_out[c_dst_off + 0ULL] = h0;
        conv_out[c_dst_off + 1ULL] = h1;
        conv_out[c_dst_off + 2ULL] = h2;
    }
}

// 4.2 GDP Causal Depthwise Conv1d (k=4) + SiLU Prefill (arbitrary M >= 1, zero cross-TG race!)
// Grid: ((conv_dim + 127) / 128 = 132, (M + 63) / 64, 1), TG: (128, 1, 1), TG-SRAM: 0 B
kernel void nc_gdp_conv1d_silu_prefill(
    const device bfloat* wqkv [[buffer(0)]],
    const device bfloat* conv_w [[buffer(1)]],
    const device bfloat* conv_in [[buffer(2)]],
    device bfloat* conv_out [[buffer(3)]],
    device bfloat* conv_act [[buffer(4)]],
    constant NcGdpPrefillArgs& a [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint ch = tgid.x * 128u + tid;
    const uint t_start = tgid.y * 64u;
    if (ch >= a.conv_dim || t_start >= a.M) return;

    const uint t_end = min(a.M, t_start + 64u);
    const float w0 = float(conv_w[ulong(ch) * 4ULL + 0ULL]);
    const float w1 = float(conv_w[ulong(ch) * 4ULL + 1ULL]);
    const float w2 = float(conv_w[ulong(ch) * 4ULL + 2ULL]);
    const float w3 = float(conv_w[ulong(ch) * 4ULL + 3ULL]);

    auto load_tap = [&](int src_t) -> bfloat {
        if (src_t < 0) return conv_in[ulong(ch) * 3ULL + ulong(3 + src_t)];
        return wqkv[ulong(uint(src_t)) * ulong(a.wqkv_stride) + ulong(ch)];
    };

    bfloat h0 = load_tap(int(t_start) - 3);
    bfloat h1 = load_tap(int(t_start) - 2);
    bfloat h2 = load_tap(int(t_start) - 1);

    for (uint t = t_start; t < t_end; ++t) {
        const bfloat cur = wqkv[ulong(t) * ulong(a.wqkv_stride) + ulong(ch)];
        const float c_f = fma(float(h0), w0, fma(float(h1), w1, fma(float(h2), w2, float(cur) * w3)));
        conv_act[ulong(t) * ulong(a.conv_dim) + ulong(ch)] = bfloat(nc_silu(c_f));
        h0 = h1; h1 = h2; h2 = cur;
    }

    if (t_end == a.M) {
        conv_out[ulong(ch) * 3ULL + 0ULL] = h0;
        conv_out[ulong(ch) * 3ULL + 1ULL] = h1;
        conv_out[ulong(ch) * 3ULL + 2ULL] = h2;
    }
}

struct NcGdpStepSmem {
    alignas(16) float q[128];       //   512 B
    alignas(16) float k[3][128];    // 1,536 B
    alignas(16) float v[3][32];     //   384 B (for this v_half)
    float decay;                    //     4 B
    float beta[3];                  //    12 B
};                                  // Total = 2,448 B

// 4.3 Head-Major H=3 GDP Decode Step (48 TGs/slot -> 100% M5 Max saturation, verify ring support!)
//     Exact head-major layout: K[h, hs, 128] at 3072 + (h*3 + hs)*128, V[h, hs, 64] at 12288 + (h*3 + hs)*64,
//     beta[h, hs] at 24 + h*3 + hs! Quad-Lane FP32 state S[24, 64, 128] (8 float4/thread, 100% coalesced!)
// Grid: (24, 2, num_slots), TG: (128, 1, 1) (4 SGs), TG-SRAM: 2,448 B
kernel void nc_gdp_decode_step(
    const device bfloat* conv_act [[buffer(0)]],   // [num_slots * M_per_slot, 16896]
    const device bfloat* decay_beta [[buffer(1)]], // [num_slots * M_per_slot, 96]
    const device float* A_log [[buffer(2)]],       // [24] FP32
    const device float* dt_bias [[buffer(3)]],     // [24] FP32
    const device float* S_in [[buffer(4)]],        // [pool, 24, 64, 128] FP32
    device float* S_out [[buffer(5)]],             // [pool, 24, 64, 128] FP32 (may alias S_in when ring_size==0)
    const device int* slot_ids [[buffer(6)]],      // optional [num_slots]
    const device uint* cur_rings [[buffer(7)]],    // optional [num_slots]
    device bfloat* o_out [[buffer(8)]],            // [num_slots * M_per_slot, 1536] BF16
    constant NcGdpStepArgs& a [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint h = tgid.x;
    const uint v_half = tgid.y;
    const uint s_idx = tgid.z;
    if (h >= 24u || v_half >= 2u || s_idx >= a.num_slots || a.M_per_slot == 0u) return;

    const uint v_base = v_half * 32u;
    const uint phys_slot = (a.use_slot_table != 0u) ? uint(slot_ids[s_idx]) : s_idx;
    const bool use_ring = (a.ring_size > 0u);
    const uint cur_ring = use_ring ? cur_rings[s_idx] : 0u;
    const ulong s_slot_base = use_ring
        ? (ulong(phys_slot) * ulong(a.ring_size) * a.slot_s_stride)
        : (ulong(phys_slot) * a.slot_s_stride);
    const ulong s_in_base = s_slot_base + (use_ring ? ulong(cur_ring) * a.slot_s_stride : 0ULL);

    // Quad-Lane mapping: v_loc = tid >> 2 (0..31), q = tid & 3 (0..3 -> interleaved float4s for 64 B coalescing!)
    const uint v_loc = tid >> 2u;
    const uint q = tid & 3u;
    const ulong s_row_off = ulong(h) * (64ULL * 128ULL) + ulong(v_base + v_loc) * 128ULL;

    const device float4* s_in4 = (const device float4*)(S_in + s_in_base + s_row_off);
    float4 s[8];
    #pragma unroll
    for (uint c = 0u; c < 8u; ++c) s[c] = s_in4[c * 4u + q];

    const float exp_A = exp(float(A_log[h]));
    const float dt_b  = float(dt_bias[h]);
    threadgroup NcGdpStepSmem sm;

    for (uint m = 0u; m < a.M_per_slot; ++m) {
        const ulong tok = ulong(s_idx) * ulong(a.M_per_slot) + ulong(m);
        const device bfloat* act = conv_act + tok * 16896ULL;
        const device bfloat* db  = decay_beta + tok * ulong(a.decay_beta_stride);

        // 4 SGs cooperatively L2-norm Q (sg0) and HEAD-MAJOR K[h, 0..2] (sg1..3): 4 dims/lane = 128 exact!
        const ulong qk_off = (sgid == 0u)
            ? (ulong(h) * 128ULL)
            : (3072ULL + ulong(h * 3u + (sgid - 1u)) * 128ULL);
        const uint2 raw = *(const device uint2*)(act + qk_off + ulong(lane) * 4ULL);
        const bfloat2 b0 = as_type<bfloat2>(raw.x), b1 = as_type<bfloat2>(raw.y);
        const float4 u = float4(float(b0.x), float(b0.y), float(b1.x), float(b1.y));
        float inv_n = rsqrt(simd_sum(dot(u, u)) + a.l2_eps);
        if (sgid == 0u) {
            inv_n *= kNcInvSqrt128;
            ((threadgroup float4*)sm.q)[lane] = u * inv_n;
        } else {
            ((threadgroup float4*)sm.k[sgid - 1u])[lane] = u * inv_n;
        }

        // sg0..2 load HEAD-MAJOR V[h, hs, v_base + lane]; sg3 computes decay & HEAD-MAJOR beta[h, 0..2]
        if (sgid < 3u) {
            const ulong v_off = 12288ULL + ulong(h * 3u + sgid) * 64ULL + ulong(v_base + lane);
            sm.v[sgid][lane] = float(act[v_off]);
        } else if (lane == 0u) {
            float log_d = -exp_A * nc_softplus(float(db[h]) + dt_b);
            if (a.has_decay_lb != 0u) log_d = fmax(log_d, a.decay_lb);
            sm.decay = exp(log_d);
            sm.beta[0] = nc_sigmoid(float(db[24u + h * 3u + 0u]));
            sm.beta[1] = nc_sigmoid(float(db[24u + h * 3u + 1u]));
            sm.beta[2] = nc_sigmoid(float(db[24u + h * 3u + 2u]));
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Single decay BEFORE the 3 sequential Householder steps (ZERO barriers!)
        const float dec = sm.decay;
        #pragma unroll
        for (uint c = 0u; c < 8u; ++c) s[c] *= dec;

        #pragma unroll
        for (uint hs = 0u; hs < 3u; ++hs) {
            const threadgroup float4* k4 = (const threadgroup float4*)sm.k[hs];
            float kv_p = 0.0f;
            float4 kv[8];
            #pragma unroll
            for (uint c = 0u; c < 8u; ++c) {
                kv[c] = k4[c * 4u + q];
                kv_p += dot(s[c], kv[c]);
            }
            kv_p += simd_shuffle_xor(kv_p, ushort(1u));
            kv_p += simd_shuffle_xor(kv_p, ushort(2u));
            const float delta = (sm.v[hs][v_loc] - kv_p) * sm.beta[hs];
            #pragma unroll
            for (uint c = 0u; c < 8u; ++c) s[c] = fma(kv[c], delta, s[c]);
        }

        // Single query readout AFTER step 2
        const threadgroup float4* q4 = (const threadgroup float4*)sm.q;
        float out_p = 0.0f;
        #pragma unroll
        for (uint c = 0u; c < 8u; ++c) out_p += dot(s[c], q4[c * 4u + q]);
        out_p += simd_shuffle_xor(out_p, ushort(1u));
        out_p += simd_shuffle_xor(out_p, ushort(2u));

        if (q == 0u) {
            o_out[tok * 1536ULL + ulong(h) * 64ULL + ulong(v_base + v_loc)] = bfloat(out_p);
        }

        if (use_ring) {
            const uint dst_ring = (cur_ring + 1u + m) % a.ring_size;
            device float4* s_dst4 = (device float4*)(S_out + s_slot_base + ulong(dst_ring) * a.slot_s_stride + s_row_off);
            #pragma unroll
            for (uint c = 0u; c < 8u; ++c) s_dst4[c * 4u + q] = s[c];
        }

        if (m + 1u < a.M_per_slot) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!use_ring) {
        device float4* s_dst4 = (device float4*)(S_out + s_slot_base + s_row_off);
        #pragma unroll
        for (uint c = 0u; c < 8u; ++c) s_dst4[c * 4u + q] = s[c];
    }
}

// 4.4 Exact FP32 Sequential GDP Prefill (works for any M >= 1, nonzero S_in continuation!)
// Grid: (24, 2, 1), TG: (128, 1, 1), TG-SRAM: 2,448 B
kernel void nc_gdp_prefill_seq(
    const device bfloat* conv_act [[buffer(0)]],   // [M, 16896]
    const device bfloat* decay_beta [[buffer(1)]], // [M, 96]
    const device float* A_log [[buffer(2)]],       // [24] FP32
    const device float* dt_bias [[buffer(3)]],     // [24] FP32
    const device float* S_in [[buffer(4)]],        // [24, 64, 128] FP32
    device float* S_out [[buffer(5)]],             // [24, 64, 128] FP32 (may alias S_in)
    device bfloat* o_out [[buffer(6)]],            // [M, 1536] BF16
    constant NcGdpPrefillArgs& a [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint h = tgid.x;
    const uint v_half = tgid.y;
    if (h >= 24u || v_half >= 2u || a.M == 0u) return;

    const uint v_base = v_half * 32u;
    const uint v_loc = tid >> 2u;
    const uint q = tid & 3u;
    const ulong s_row_off = ulong(h) * (64ULL * 128ULL) + ulong(v_base + v_loc) * 128ULL;

    const device float4* s_in4 = (const device float4*)(S_in + s_row_off);
    float4 s[8];
    #pragma unroll
    for (uint c = 0u; c < 8u; ++c) s[c] = s_in4[c * 4u + q];

    const float exp_A = exp(float(A_log[h]));
    const float dt_b  = float(dt_bias[h]);
    threadgroup NcGdpStepSmem sm;

    for (uint t = 0u; t < a.M; ++t) {
        const device bfloat* act = conv_act + ulong(t) * 16896ULL;
        const device bfloat* db  = decay_beta + ulong(t) * ulong(a.decay_beta_stride);

        const ulong qk_off = (sgid == 0u)
            ? (ulong(h) * 128ULL)
            : (3072ULL + ulong(h * 3u + (sgid - 1u)) * 128ULL);
        const uint2 raw = *(const device uint2*)(act + qk_off + ulong(lane) * 4ULL);
        const bfloat2 b0 = as_type<bfloat2>(raw.x), b1 = as_type<bfloat2>(raw.y);
        const float4 u = float4(float(b0.x), float(b0.y), float(b1.x), float(b1.y));
        float inv_n = rsqrt(simd_sum(dot(u, u)) + a.l2_eps);
        if (sgid == 0u) {
            inv_n *= kNcInvSqrt128;
            ((threadgroup float4*)sm.q)[lane] = u * inv_n;
        } else {
            ((threadgroup float4*)sm.k[sgid - 1u])[lane] = u * inv_n;
        }

        if (sgid < 3u) {
            sm.v[sgid][lane] = float(act[12288ULL + ulong(h * 3u + sgid) * 64ULL + ulong(v_base + lane)]);
        } else if (lane == 0u) {
            float log_d = -exp_A * nc_softplus(float(db[h]) + dt_b);
            if (a.has_decay_lb != 0u) log_d = fmax(log_d, a.decay_lb);
            sm.decay = exp(log_d);
            sm.beta[0] = nc_sigmoid(float(db[24u + h * 3u + 0u]));
            sm.beta[1] = nc_sigmoid(float(db[24u + h * 3u + 1u]));
            sm.beta[2] = nc_sigmoid(float(db[24u + h * 3u + 2u]));
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float dec = sm.decay;
        #pragma unroll
        for (uint c = 0u; c < 8u; ++c) s[c] *= dec;

        #pragma unroll
        for (uint hs = 0u; hs < 3u; ++hs) {
            const threadgroup float4* k4 = (const threadgroup float4*)sm.k[hs];
            float kv_p = 0.0f;
            float4 kv[8];
            #pragma unroll
            for (uint c = 0u; c < 8u; ++c) {
                kv[c] = k4[c * 4u + q];
                kv_p += dot(s[c], kv[c]);
            }
            kv_p += simd_shuffle_xor(kv_p, ushort(1u));
            kv_p += simd_shuffle_xor(kv_p, ushort(2u));
            const float delta = (sm.v[hs][v_loc] - kv_p) * sm.beta[hs];
            #pragma unroll
            for (uint c = 0u; c < 8u; ++c) s[c] = fma(kv[c], delta, s[c]);
        }

        const threadgroup float4* q4 = (const threadgroup float4*)sm.q;
        float out_p = 0.0f;
        #pragma unroll
        for (uint c = 0u; c < 8u; ++c) out_p += dot(s[c], q4[c * 4u + q]);
        out_p += simd_shuffle_xor(out_p, ushort(1u));
        out_p += simd_shuffle_xor(out_p, ushort(2u));

        if (q == 0u) o_out[ulong(t) * 1536ULL + ulong(h) * 64ULL + ulong(v_base + v_loc)] = bfloat(out_p);

        if (t + 1u < a.M) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float4* s_out4 = (device float4*)(S_out + s_row_off);
    #pragma unroll
    for (uint c = 0u; c < 8u; ++c) s_out4[c * 4u + q] = s[c];
}

// 4.5 Chunked WY-NAX GDP Prefill (C_tok = 16, B = 48 virtual steps, d_k = 128, d_v = 64 split into 2 x 32!)
// Stage 1: L2-norm + Gram matrices G_kk [nc, 24, 48, 48] & G_qk [nc, 24, 16, 48] via Metal 4.1 NAX!
// Grid: (num_chunks, 24, 1), TG: (128, 1, 1), TG-SRAM: 16,384 B (2 TGs/core!)
kernel void nc_gdp_wy_prep_gram(
    const device bfloat* conv_act [[buffer(0)]],   // [M, 16896]
    device bfloat* Q_norm [[buffer(1)]],           // [num_chunks, 24, 16, 128]
    device bfloat* K_norm [[buffer(2)]],           // [num_chunks, 24, 48, 128]
    device float* G_kk [[buffer(3)]],              // [num_chunks, 24, 48, 48]
    device float* G_qk [[buffer(4)]],              // [num_chunks, 24, 16, 48]
    constant NcGdpPrefillArgs& a [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint c = tgid.x;
    const uint h = tgid.y;
    if (c >= a.num_chunks || h >= 24u) return;

    const uint t0 = c * 16u;
    const uint c_len = (t0 < a.M) ? min(16u, a.M - t0) : 0u;
    const uint v_len = c_len * 3u;

    threadgroup bfloat K_sm[48 * 128]; // 12,288 B
    threadgroup bfloat Q_sm[16 * 128]; //  4,096 B (Total = 16,384 B exact!)

    device bfloat* q_dst = Q_norm + (ulong(c) * 24ULL + ulong(h)) * (16ULL * 128ULL);
    device bfloat* k_dst = K_norm + (ulong(c) * 24ULL + ulong(h)) * (48ULL * 128ULL);

    // 4 SGs cooperatively L2-normalize 48 K rows (sg0..2) & 16 Q rows (sg3), 4 dims/lane = 128 exact!
    if (sgid < 3u) {
        const uint r_base = sgid * 16u;
        for (uint rr = 0u; rr < 16u; ++rr) {
            const uint tau = r_base + rr;
            float4 nf = float4(0.0f);
            if (tau < v_len) {
                const uint t_loc = tau / 3u;
                const uint hs = tau - t_loc * 3u;
                const ulong ch = 3072ULL + ulong(h * 3u + hs) * 128ULL;
                const uint2 raw = *(const device uint2*)(conv_act + ulong(t0 + t_loc) * 16896ULL + ch + ulong(lane) * 4ULL);
                const bfloat2 b0 = as_type<bfloat2>(raw.x), b1 = as_type<bfloat2>(raw.y);
                const float4 u = float4(float(b0.x), float(b0.y), float(b1.x), float(b1.y));
                nf = u * rsqrt(simd_sum(dot(u, u)) + a.l2_eps);
            }
            const uint2 pk = uint2(as_type<uint>(bfloat2(bfloat(nf.x), bfloat(nf.y))),
                                   as_type<uint>(bfloat2(bfloat(nf.z), bfloat(nf.w))));
            ((threadgroup uint2*)(K_sm + tau * 128u))[lane] = pk;
            ((device uint2*)(k_dst + tau * 128u))[lane] = pk;
        }
    } else {
        for (uint tr = 0u; tr < 16u; ++tr) {
            float4 nf = float4(0.0f);
            if (tr < c_len) {
                const ulong ch = ulong(h) * 128ULL;
                const uint2 raw = *(const device uint2*)(conv_act + ulong(t0 + tr) * 16896ULL + ch + ulong(lane) * 4ULL);
                const bfloat2 b0 = as_type<bfloat2>(raw.x), b1 = as_type<bfloat2>(raw.y);
                const float4 u = float4(float(b0.x), float(b0.y), float(b1.x), float(b1.y));
                nf = u * (rsqrt(simd_sum(dot(u, u)) + a.l2_eps) * kNcInvSqrt128);
            }
            const uint2 pk = uint2(as_type<uint>(bfloat2(bfloat(nf.x), bfloat(nf.y))),
                                   as_type<uint>(bfloat2(bfloat(nf.z), bfloat(nf.w))));
            ((threadgroup uint2*)(Q_sm + tr * 128u))[lane] = pk;
            ((device uint2*)(q_dst + tr * 128u))[lane] = pk;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Hardware NAX Gram matrices: G_kk[48,48] = K @ K^T, G_qk[16,48] = Q @ K^T (power-of-2 splits: 32 + 16!)
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tK0(K_sm,           dextents<int32_t, 2>(128, 32));
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tK1(K_sm + 32 * 128, dextents<int32_t, 2>(128, 16));
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tQ (Q_sm,           dextents<int32_t, 2>(128, 16));

    constexpr auto d32x32 = matmul2d_descriptor(32, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto d32x16 = matmul2d_descriptor(32, 16, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto d16x32 = matmul2d_descriptor(16, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto d16x16 = matmul2d_descriptor(16, 16, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<d32x32, execution_simdgroups<4>> op32x32;
    matmul2d<d32x16, execution_simdgroups<4>> op32x16;
    matmul2d<d16x32, execution_simdgroups<4>> op16x32;
    matmul2d<d16x16, execution_simdgroups<4>> op16x16;

    device float* gkk_out = G_kk + (ulong(c) * 24ULL + ulong(h)) * (48ULL * 48ULL);
    device float* gqk_out = G_qk + (ulong(c) * 24ULL + ulong(h)) * (16ULL * 48ULL);

    auto c00 = op32x32.template get_destination_cooperative_tensor<decltype(tK0), decltype(tK0), float>();
    auto c01 = op32x16.template get_destination_cooperative_tensor<decltype(tK0), decltype(tK1), float>();
    auto c10 = op16x32.template get_destination_cooperative_tensor<decltype(tK1), decltype(tK0), float>();
    auto c11 = op16x16.template get_destination_cooperative_tensor<decltype(tK1), decltype(tK1), float>();
    op32x32.run(tK0, tK0, c00); op32x16.run(tK0, tK1, c01);
    op16x32.run(tK1, tK0, c10); op16x16.run(tK1, tK1, c11);

    #define NC_STORE_G(ACC, DST, R_OFF, C_OFF, STRIDE) do { \
        for (uint16_t i = 0; i < (ACC).get_capacity(); ++i) if ((ACC).is_valid_element(i)) { \
            auto idx = (ACC).get_multidimensional_index(i); \
            (DST)[((R_OFF) + uint(idx[1])) * (STRIDE) + ((C_OFF) + uint(idx[0]))] = (ACC)[i]; \
        } \
    } while (0)
    NC_STORE_G(c00, gkk_out,  0u,  0u, 48u);
    NC_STORE_G(c01, gkk_out,  0u, 32u, 48u);
    NC_STORE_G(c10, gkk_out, 32u,  0u, 48u);
    NC_STORE_G(c11, gkk_out, 32u, 32u, 48u);

    auto q0 = op16x32.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK0), float>();
    auto q1 = op16x16.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK1), float>();
    op16x32.run(tQ, tK0, q0);
    op16x16.run(tQ, tK1, q1);
    NC_STORE_G(q0, gqk_out, 0u,  0u, 48u);
    NC_STORE_G(q1, gqk_out, 0u, 32u, 48u);
    #undef NC_STORE_G
}

struct NcGdpWySmem {
    alignas(16) float D_f32[48 * 32];         //  6,144 B
    union {
        alignas(16) float A_f32[48 * 48];     //  9,216 B (Phase B)
        struct {
            alignas(16) bfloat S_bf[32 * 128];//  8,192 B (Phase A & C)
            alignas(16) bfloat D_bf[48 * 32]; //  3,072 B (Phase C & D)
            alignas(16) bfloat A_qk[16 * 48]; //  1,536 B (Phase C)
        } nax;                                // 12,800 B
    } stage;                                  // 12,800 B
    ulong G_fix[16];                          //    128 B
    float exp_G[16];                          //     64 B
    float beta[48];                           //    192 B
};                                            // Total = 19,328 B (18.88 KiB <= 32 KiB!)

// Stage 2: Chunked WY-NAX Prefill (48 TGs across 24 heads x 2 v_halves, 19.3 KiB TG-SRAM!)
// Grid: (24, 2, 1), TG: (128, 1, 1), TG-SRAM: 19,328 B
kernel void nc_gdp_prefill_wy_nax(
    const device bfloat* conv_act [[buffer(0)]],   // [M, 16896] (reads V at 12288)
    const device bfloat* decay_beta [[buffer(1)]], // [M, 96]
    const device float* A_log [[buffer(2)]],       // [24] FP32
    const device float* dt_bias [[buffer(3)]],     // [24] FP32
    device bfloat* Q_norm [[buffer(4)]],           // [num_chunks, 24, 16, 128]
    device bfloat* K_norm [[buffer(5)]],           // [num_chunks, 24, 48, 128]
    const device float* G_kk [[buffer(6)]],        // [num_chunks, 24, 48, 48]
    const device float* G_qk [[buffer(7)]],        // [num_chunks, 24, 16, 48]
    const device float* S_in [[buffer(8)]],        // [24, 64, 128] FP32
    device float* S_out [[buffer(9)]],             // [24, 64, 128] FP32 (may alias S_in)
    device bfloat* o_out [[buffer(10)]],           // [M, 1536] BF16
    constant NcGdpPrefillArgs& a [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint h = tgid.x;
    const uint v_half = tgid.y;
    if (h >= 24u || v_half >= 2u || a.M == 0u || a.num_chunks == 0u) return;

    const uint v_base = v_half * 32u;
    const float exp_A = exp(float(A_log[h]));
    const float dt_b  = float(dt_bias[h]);
    threadgroup NcGdpWySmem sm;

    constexpr auto desc_ks32 = matmul2d_descriptor(32, 32, 128, false, true,  false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_ks16 = matmul2d_descriptor(16, 32, 128, false, true,  false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_qs   = matmul2d_descriptor(16, 32, 128, false, true,  false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_ad32 = matmul2d_descriptor(16, 32,  32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_ad16 = matmul2d_descriptor(16, 32,  16, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_u32  = matmul2d_descriptor(32, 128, 32, true,  false, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_u16  = matmul2d_descriptor(32, 128, 16, true,  false, false, matmul2d_descriptor::mode::multiply_accumulate);

    matmul2d<desc_ks32, execution_simdgroups<4>> op_ks32;
    matmul2d<desc_ks16, execution_simdgroups<4>> op_ks16;
    matmul2d<desc_qs,   execution_simdgroups<4>> op_qs;
    matmul2d<desc_ad32, execution_simdgroups<4>> op_ad32;
    matmul2d<desc_ad16, execution_simdgroups<4>> op_ad16;
    matmul2d<desc_u32,  execution_simdgroups<4>> op_u32;
    matmul2d<desc_u16,  execution_simdgroups<4>> op_u16;

    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tSbf  (sm.stage.nax.S_bf,           dextents<int32_t, 2>(128, 32));
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tDbf0 (sm.stage.nax.D_bf,           dextents<int32_t, 2>(32, 32));
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tDbf1 (sm.stage.nax.D_bf + 32 * 32, dextents<int32_t, 2>(32, 16));
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tAqk  (sm.stage.nax.A_qk,           dextents<int32_t, 2>(48, 16));

    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tK_dummy(K_norm, dextents<int32_t, 2>(128, 32));
    auto S_acc = op_u32.template get_destination_cooperative_tensor<decltype(tDbf0), decltype(tK_dummy), float>();

    const device float* s_head_in = S_in + ulong(h) * (64ULL * 128ULL) + ulong(v_base) * 128ULL;
    #pragma unroll
    for (uint16_t i = 0; i < S_acc.get_capacity(); ++i) {
        if (S_acc.is_valid_element(i)) {
            auto idx = S_acc.get_multidimensional_index(i);
            S_acc[i] = s_head_in[uint(idx[1]) * 128u + uint(idx[0])];
        }
    }

    const uint col_v = sgid * 8u + (lane >> 2u);
    const uint q_l   = lane & 3u;

    for (uint c = 0u; c < a.num_chunks; ++c) {
        const uint t0 = c * 16u;
        const uint c_len = min(16u, a.M - t0);
        const uint v_len = c_len * 3u;

        if (tid < 16u) {
            ulong gf = 0ULL;
            if (tid < c_len) {
                const float av = float(decay_beta[ulong(t0 + tid) * ulong(a.decay_beta_stride) + ulong(h)]);
                float neg_g = exp_A * nc_softplus(av + dt_b);
                if (a.has_decay_lb != 0u) neg_g = fmin(neg_g, -a.decay_lb);
                gf = nc_f32_to_fix32(neg_g);
            }
            sm.G_fix[tid] = gf;
        }
        if (tid < 48u) {
            float bv = 0.0f;
            if (tid < v_len) {
                const uint tl = tid / 3u;
                const uint hs = tid - tl * 3u;
                bv = nc_sigmoid(float(decay_beta[ulong(t0 + tl) * ulong(a.decay_beta_stride) + 24ULL + ulong(h * 3u + hs)]));
            }
            sm.beta[tid] = bv;
        }
        #pragma unroll
        for (uint16_t i = 0; i < S_acc.get_capacity(); ++i) {
            if (S_acc.is_valid_element(i)) {
                auto idx = S_acc.get_multidimensional_index(i);
                sm.stage.nax.S_bf[uint(idx[1]) * 128u + uint(idx[0])] = bfloat(S_acc[i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            ulong running = 0ULL;
            #pragma unroll
            for (uint t = 0u; t < 16u; ++t) {
                running += sm.G_fix[t];
                sm.G_fix[t] = running;
                sm.exp_G[t] = nc_fix32_exp_neg(running);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device bfloat* k_chunk = K_norm + (ulong(c) * 24ULL + ulong(h)) * (48ULL * 128ULL);
        device bfloat* q_chunk = Q_norm + (ulong(c) * 24ULL + ulong(h)) * (16ULL * 128ULL);
        tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tK0(k_chunk,            dextents<int32_t, 2>(128, 32));
        tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tK1(k_chunk + 32 * 128, dextents<int32_t, 2>(128, 16));
        tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tQ (q_chunk,            dextents<int32_t, 2>(128, 16));

        auto ks0 = op_ks32.template get_destination_cooperative_tensor<decltype(tK0), decltype(tSbf), float>();
        auto ks1 = op_ks16.template get_destination_cooperative_tensor<decltype(tK1), decltype(tSbf), float>();
        op_ks32.run(tK0, tSbf, ks0);
        op_ks16.run(tK1, tSbf, ks1);

        #pragma unroll
        for (uint16_t i = 0; i < ks0.get_capacity(); ++i) {
            if (ks0.is_valid_element(i)) {
                auto idx = ks0.get_multidimensional_index(i);
                const uint vc = uint(idx[0]), tau = uint(idx[1]);
                float r_val = 0.0f;
                if (tau < v_len) {
                    const uint tl = tau / 3u, hs = tau - tl * 3u;
                    const float vv = float(conv_act[ulong(t0 + tl) * 16896ULL + 12288ULL + ulong(h * 3u + hs) * 64ULL + ulong(v_base + vc)]);
                    r_val = sm.beta[tau] * fma(-sm.exp_G[tl], ks0[i], vv);
                }
                sm.D_f32[tau * 32u + vc] = r_val;
            }
        }
        #pragma unroll
        for (uint16_t i = 0; i < ks1.get_capacity(); ++i) {
            if (ks1.is_valid_element(i)) {
                auto idx = ks1.get_multidimensional_index(i);
                const uint vc = uint(idx[0]), tau = 32u + uint(idx[1]);
                float r_val = 0.0f;
                if (tau < v_len) {
                    const uint tl = tau / 3u, hs = tau - tl * 3u;
                    const float vv = float(conv_act[ulong(t0 + tl) * 16896ULL + 12288ULL + ulong(h * 3u + hs) * 64ULL + ulong(v_base + vc)]);
                    r_val = sm.beta[tau] * fma(-sm.exp_G[tl], ks1[i], vv);
                }
                sm.D_f32[tau * 32u + vc] = r_val;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const device float* gkk_chunk = G_kk + (ulong(c) * 24ULL + ulong(h)) * (48ULL * 48ULL);
        for (uint idx = tid; idx < 48u * 48u; idx += 128u) {
            const uint r = idx / 48u, col = idx - r * 48u;
            float val = 0.0f;
            if (r < v_len && col < r) {
                const uint tr = r / 3u, tc = col / 3u;
                val = sm.beta[r] * nc_fix32_exp_neg(sm.G_fix[tr] - sm.G_fix[tc]) * gkk_chunk[idx];
            }
            sm.stage.A_f32[idx] = val;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint r = 1u; r < v_len; ++r) {
            const threadgroup float* a_row = sm.stage.A_f32 + r * 48u;
            float s = 0.0f;
            for (uint ci = q_l; ci < r; ci += 4u) s = fma(a_row[ci], sm.D_f32[ci * 32u + col_v], s);
            s += simd_shuffle_xor(s, ushort(1u));
            s += simd_shuffle_xor(s, ushort(2u));
            if (q_l == 0u) sm.D_f32[r * 32u + col_v] -= s;
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint16_t i = 0; i < S_acc.get_capacity(); ++i) {
            if (S_acc.is_valid_element(i)) {
                auto idx = S_acc.get_multidimensional_index(i);
                sm.stage.nax.S_bf[uint(idx[1]) * 128u + uint(idx[0])] = bfloat(S_acc[i]);
            }
        }
        for (uint idx = tid; idx < 48u * 32u; idx += 128u) {
            const uint tau = idx >> 5u;
            sm.stage.nax.D_bf[idx] = (tau < v_len) ? bfloat(sm.D_f32[idx]) : bfloat(0.0f);
        }
        const device float* gqk_chunk = G_qk + (ulong(c) * 24ULL + ulong(h)) * (16ULL * 48ULL);
        for (uint idx = tid; idx < 16u * 48u; idx += 128u) {
            const uint tr = idx / 48u, col = idx - tr * 48u;
            const uint tc = col / 3u;
            float val = 0.0f;
            if (tr < c_len && col < v_len && tc <= tr) {
                val = nc_fix32_exp_neg(sm.G_fix[tr] - sm.G_fix[tc]) * gqk_chunk[idx];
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

        #pragma unroll
        for (uint16_t i = 0; i < o_acc.get_capacity(); ++i) {
            if (o_acc.is_valid_element(i)) {
                auto idx = o_acc.get_multidimensional_index(i);
                const uint vc = uint(idx[0]), tr = uint(idx[1]);
                if (tr < c_len) {
                    o_out[ulong(t0 + tr) * 1536ULL + ulong(h) * 64ULL + ulong(v_base + vc)] = bfloat(o_acc[i]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const ulong G_end_fix = sm.G_fix[c_len - 1u];
        const float dec_end = nc_fix32_exp_neg(G_end_fix);
        #pragma unroll
        for (uint16_t i = 0; i < S_acc.get_capacity(); ++i) if (S_acc.is_valid_element(i)) S_acc[i] *= dec_end;

        for (uint idx = tid; idx < 48u * 32u; idx += 128u) {
            const uint tau = idx >> 5u;
            float val = 0.0f;
            if (tau < v_len) {
                const uint tc = tau / 3u;
                val = sm.D_f32[idx] * nc_fix32_exp_neg(G_end_fix - sm.G_fix[tc]);
            }
            sm.stage.nax.D_bf[idx] = bfloat(val);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        op_u32.run(tDbf0, tK0, S_acc);
        op_u16.run(tDbf1, tK1, S_acc);
        if (c + 1u < a.num_chunks) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float* s_head_out = S_out + ulong(h) * (64ULL * 128ULL) + ulong(v_base) * 128ULL;
    #pragma unroll
    for (uint16_t i = 0; i < S_acc.get_capacity(); ++i) {
        if (S_acc.is_valid_element(i)) {
            auto idx = S_acc.get_multidimensional_index(i);
            s_head_out[uint(idx[1]) * 128u + uint(idx[0])] = S_acc[i];
        }
    }
}

// 4.6 Exact RMSNormGated(norm_before_gate=False, activation="silu", group_size=64, eps=1e-5)
//     + optional 0-ULP fused RHT-128 for wo [3072, 1536]!
//     Each TG = 1 SG (32 lanes) handles 2 adjacent 64-element groups = 1 exact 128-element RHT-128 block!
//     ZERO TG-SRAM, ZERO barriers, 100% coalesced!
// Grid: (12, M, 1), TG: (32, 1, 1), TG-SRAM: 0 B
kernel void nc_gdp_gated_rmsnorm(
    const device bfloat* o_in [[buffer(0)]],      // [M, 1536] BF16
    const device bfloat* gate_in [[buffer(1)]],   // [M, gate_stride] BF16 (at gate_col_offset)
    const device bfloat* norm_w [[buffer(2)]],    // [1536] BF16
    device bfloat* out_y [[buffer(3)]],           // [M, 1536] BF16 (if write_plain)
    device bfloat* out_rht [[buffer(4)]],         // [M, 1536] BF16 (if rht_seed != 0)
    constant NcGdpGatedNormArgs& a [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint blk = tgid.x; // 0..11 -> 12 blocks x 128 = 1536 exact!
    const uint m = tgid.y;
    if (blk >= 12u || m >= a.M) return;

    const uint d_off = blk * 128u + lane * 4u;
    const uint2 oraw = *(const device uint2*)(o_in + ulong(m) * 1536ULL + ulong(d_off));
    const uint2 graw = *(const device uint2*)(gate_in + ulong(m) * ulong(a.gate_stride) + ulong(a.gate_col_offset + d_off));
    const uint2 wraw = *(const device uint2*)(norm_w + ulong(d_off));

    const bfloat2 o0 = as_type<bfloat2>(oraw.x), o1 = as_type<bfloat2>(oraw.y);
    const bfloat2 g0 = as_type<bfloat2>(graw.x), g1 = as_type<bfloat2>(graw.y);
    const bfloat2 w0 = as_type<bfloat2>(wraw.x), w1 = as_type<bfloat2>(wraw.y);

    // norm_before_gate = False: gate FIRST in FP32, then RMSNorm over group_size = 64!
    const float4 xf = float4(
        float(o0.x) * nc_silu(float(g0.x)),
        float(o0.y) * nc_silu(float(g0.y)),
        float(o1.x) * nc_silu(float(g1.x)),
        float(o1.y) * nc_silu(float(g1.y))
    );

    // Exact 16-lane reduction within each half-SG (lane 0..15 = group 2*blk, lane 16..31 = group 2*blk+1)
    float sq = dot(xf, xf);
    sq += simd_shuffle_xor(sq, ushort(1u));
    sq += simd_shuffle_xor(sq, ushort(2u));
    sq += simd_shuffle_xor(sq, ushort(4u));
    sq += simd_shuffle_xor(sq, ushort(8u));
    const float inv_rms = rsqrt(sq * (1.0f / 64.0f) + a.eps);

    const float4 wf = float4(float(w0.x), float(w0.y), float(w1.x), float(w1.y));
    const float4 yf = xf * inv_rms * wf;

    if (a.write_plain != 0u) {
        *(device uint2*)(out_y + ulong(m) * 1536ULL + ulong(d_off)) = uint2(
            as_type<uint>(bfloat2(bfloat(yf.x), bfloat(yf.y))),
            as_type<uint>(bfloat2(bfloat(yf.z), bfloat(yf.w)))
        );
    }
    if (a.rht_seed != 0u) {
        *(device uint2*)(out_rht + ulong(m) * 1536ULL + ulong(d_off)) =
            nc_fwht128_f4_32lane(yf, a.rht_seed, d_off, lane);
    }
}

// ============================================================================
// SECTION 5: DSA Lightning Indexer + Sparse-MQA (`16 Q, 1 KV, d=256, NoPE, topk=2048`)
//   5A. Indexer K Writer (`nc_indexer_k_write`: LayerNorm(1e-6) -> Q8_0 or FP8_UE8M0, 132 B/tok)
//   5B. Indexer Scorer (`nc_indexer_score_pages`: 4H x 128D ReLU-weighted paged scores)
//   5C. Exact Radix Top-K (`nc_indexer_topk_1tg` for <=16K; multi-TG `init/hist/scan/collect` up to 1M)
//   5D. Paged KV Writers (`BF16`, `Q8_0_G64`, `TrellisKv4b` 128-state Viterbi)
//   5E. Sparse-MQA Decode + Split-KV Reduce (`BF16`, `Q8_0_G64`, `TrellisKv4b`) + NAX Flash Prefill
// ============================================================================

struct NcIdxKWriteArgs {
    uint M;
    uint in_stride;      // 128 (or wider fused projection)
    uint kv_plane_idx;
    uint num_kv_planes;
    uint max_pages;
    uint fixed_slot_id;
    uint use_slot_table;
    uint is_fp8;         // 0 = Q8_0 (int8 + fp32 scale), 1 = FP8 E4M3FN + UE8M0 fp32 scale
    float norm_eps;      // 1e-6f
    uint pad0;
    uint pad1;
    uint pad2;
};

struct NcIdxScoreArgs {
    uint M;
    uint max_kv_len;     // total KV length (stride of scores_out per query!)
    uint kv_plane_idx;
    uint num_kv_planes;
    uint max_pages;
    uint fixed_slot_id;
    uint use_slot_table;
    uint is_fp8;         // 0 = Q8_0, 1 = FP8 E4M3FN UE8M0 (quantizes q_idx on the fly too!)
    float weights_scale; // 128^-0.5 * 4^-0.5 = 0.0441941738f
    uint q_stride;       // 512 (4 * 128)
    uint w_stride;       // 4
    uint pad0;
};

struct NcTopkArgs {
    uint M;
    uint kv_len;         // stride of scores_in per query
    uint topk;           // 2048
    uint pass_idx;       // 0 (shift 21, 2048 bins), 1 (shift 10, 2048 bins), 2 (shift 0, 1024 bins)
    uint num_tgs_x;
    uint pad0;
    uint pad1;
    uint pad2;
};

struct NcTopkState {
    uint prefix;
    uint k_rem;
    uint thresh;
    uint strict_gt;
    uint eq_needed;
    uint gt_cursor;
    uint eq_cursor;
    uint valid_len;
};

struct NcDsaKvWriteArgs {
    uint M;
    uint k_stride;       // BF16 stride between K tokens
    uint v_stride;       // BF16 stride between V tokens
    uint kv_plane_idx;
    uint num_kv_planes;
    uint max_pages;
    uint fixed_slot_id;
    uint use_slot_table;
};

struct NcDsaAttnArgs {
    uint M;
    uint q_stride;       // BF16 stride between Q tokens (4096 or 4608)
    uint kv_plane_idx;
    uint num_kv_planes;
    uint max_pages;
    uint num_splits;
    uint fixed_slot_id;
    uint use_slot_table;
    uint kv_len;         // upper bound of valid KV tokens
    uint use_sparse;     // 0 = exact dense causal [0..q_pos], 1 = topk_indices[m, 0..topk-1]
    uint topk;           // 2048
    uint topk_stride;    // stride of topk_indices per query
    float attn_scale;    // 0.0625f = 1/sqrt(256)
    uint out_rht_seed;   // non-zero -> 0-ULP fused RHT-128 into attn_out!
    uint pad0;
    uint pad1;
};

struct NcDsaFlashArgs {
    uint M;
    uint past_len;
    uint q_stride;
    uint kv_plane_idx;
    uint num_kv_planes;
    uint max_pages;
    uint slot_id;
    float attn_scale;
};

// 5A. Fused Indexer K LayerNorm(1e-6) + Quantize -> Paged 132-byte/tok Indexer K Cache
//     Page slab layout (8,448 B): [64, 128] data bytes (8,192 B) + [64] FP32 scales (256 B)
// Grid: (M, 1, 1), TG: (32, 1, 1) (1 SG: 32 lanes x 4 dims = 128 exact, 0 barriers!), TG-SRAM: 0 B
kernel void nc_indexer_k_write(
    const device bfloat* K_raw [[buffer(0)]],      // [M, in_stride] BF16 (128 dims)
    const device bfloat* k_norm_w [[buffer(1)]],   // [128] BF16
    const device bfloat* k_norm_b [[buffer(2)]],   // [128] BF16
    const device int* pos_table [[buffer(3)]],     // [M] int32
    const device int* slot_table [[buffer(4)]],    // optional [M] int32
    const device int* page_table [[buffer(5)]],    // [max_slots, max_pages] int32
    device uchar* idx_k_pool [[buffer(6)]],        // [num_pages, num_kv_planes, 8448 B]
    constant NcIdxKWriteArgs& a [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint m = tgid;
    if (m >= a.M) return;

    const int pos_i = pos_table[m];
    if (pos_i < 0) return;
    const uint pos = uint(pos_i);
    if ((pos >> 6u) >= a.max_pages) return;
    const uint slot = (a.use_slot_table != 0u) ? uint(slot_table[m]) : a.fixed_slot_id;
    const int phys_page = page_table[ulong(slot) * ulong(a.max_pages) + ulong(pos >> 6u)];
    if (phys_page < 0) return;
    const uint in_page = pos & 63u;

    // 1. Exact FP32 LayerNorm (eps=1e-6) -> BF16-rounded k_idx matching indexer.py
    const uint2 raw = *(const device uint2*)(K_raw + ulong(m) * ulong(a.in_stride) + ulong(lane) * 4ULL);
    const uint2 wr  = ((const device uint2*)k_norm_w)[lane];
    const uint2 br  = ((const device uint2*)k_norm_b)[lane];
    const bfloat2 x0 = as_type<bfloat2>(raw.x), x1 = as_type<bfloat2>(raw.y);
    const bfloat2 w0 = as_type<bfloat2>(wr.x),  w1 = as_type<bfloat2>(wr.y);
    const bfloat2 b0 = as_type<bfloat2>(br.x),  b1 = as_type<bfloat2>(br.y);

    const float4 xf = float4(float(x0.x), float(x0.y), float(x1.x), float(x1.y));
    const float mean = simd_sum((xf.x + xf.y) + (xf.z + xf.w)) * (1.0f / 128.0f);
    const float4 df = xf - mean;
    const float inv_std = rsqrt(simd_sum(dot(df, df)) * (1.0f / 128.0f) + a.norm_eps);

    const float4 wf = float4(float(w0.x), float(w0.y), float(w1.x), float(w1.y));
    const float4 bf = float4(float(b0.x), float(b0.y), float(b1.x), float(b1.y));
    const float4 kn = float4(bfloat4(fma(df * inv_std, wf, bf)));

    const float4 ak = fabs(kn);
    const float amax = simd_max(fmax(fmax(ak.x, ak.y), fmax(ak.z, ak.w)));

    const ulong slab_off = (ulong(uint(phys_page)) * ulong(a.num_kv_planes) + ulong(a.kv_plane_idx)) * kNcIdxPageBytes;
    const ulong data_off = slab_off + ulong(in_page) * 128ULL + ulong(lane) * 4ULL;

    float scale_out = 0.0f;
    if (a.is_fp8 != 0u) {
        scale_out = nc_ue8m0_ceil_scale(amax, 1e-10f);
        const float inv_s = (scale_out > 0.0f) ? (1.0f / scale_out) : 0.0f;
        const uchar4 q4 = uchar4(
            nc_fp8_e4m3fn_encode(kn.x * inv_s), nc_fp8_e4m3fn_encode(kn.y * inv_s),
            nc_fp8_e4m3fn_encode(kn.z * inv_s), nc_fp8_e4m3fn_encode(kn.w * inv_s)
        );
        *(device uchar4*)(idx_k_pool + data_off) = q4;
    } else {
        scale_out = amax * (1.0f / 127.0f);
        const float inv_s = (scale_out > 0.0f) ? (1.0f / scale_out) : 0.0f;
        const char4 q4 = char4(
            int8_t(int(clamp(rint(kn.x * inv_s), -127.0f, 127.0f))),
            int8_t(int(clamp(rint(kn.y * inv_s), -127.0f, 127.0f))),
            int8_t(int(clamp(rint(kn.z * inv_s), -127.0f, 127.0f))),
            int8_t(int(clamp(rint(kn.w * inv_s), -127.0f, 127.0f)))
        );
        *(device char4*)(idx_k_pool + data_off) = q4;
    }

    if (lane == 0u) {
        ((device float*)(idx_k_pool + slab_off + kNcIdxScaleOff))[in_page] = scale_out;
    }
}

// 5B. Lightning Indexer Paged Scoring:
//     score[m, s] = sum_{h=0..3} w_eff[m, h] * max(0.0f, dot(q_idx[m, h], k_idx[s]) * k_sc[s])
//     8 lanes/token (16 bytes = 1 uint4/lane -> 128 dims in 1 single load!), 16 tokens/iter x 4 iters = 64-tok page!
// Grid: ((max_kv_len + 63) / 64, M, 1), TG: (128, 1, 1), TG-SRAM: 3,088 B
kernel void nc_indexer_score_pages(
    const device bfloat* Q_idx [[buffer(0)]],      // [M, q_stride] BF16 (4 x 128)
    const device bfloat* W_idx [[buffer(1)]],      // [M, w_stride] BF16 (4 weights)
    const device uchar* idx_k_pool [[buffer(2)]],  // [num_pages, num_kv_planes, 8448 B]
    const device int* pos_table [[buffer(3)]],     // [M] int32 (causal q_pos)
    const device int* slot_table [[buffer(4)]],    // optional [M] int32
    const device int* page_table [[buffer(5)]],    // [max_slots, max_pages] int32
    device float* scores_out [[buffer(6)]],        // [M, max_kv_len] FP32
    constant NcIdxScoreArgs& a [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint page_idx = tgid.x;
    const uint m = tgid.y;
    const uint t0 = page_idx * 64u;
    if (m >= a.M || t0 >= a.max_kv_len) return;

    const int q_pos_i = pos_table[m];
    const uint slot = (a.use_slot_table != 0u) ? uint(slot_table[m]) : a.fixed_slot_id;
    const int phys_page = (page_idx < a.max_pages)
        ? page_table[ulong(slot) * ulong(a.max_pages) + ulong(page_idx)]
        : -1;

    // Early mask for negative q_pos, pages completely past causal boundary, or unmapped/OOB page
    device float* sc_row = scores_out + ulong(m) * ulong(a.max_kv_len);
    if (q_pos_i < 0 || t0 > uint(q_pos_i) || phys_page < 0) {
        if (tid < 64u && t0 + tid < a.max_kv_len) sc_row[t0 + tid] = -INFINITY;
        return;
    }
    const uint q_pos = uint(q_pos_i);

    threadgroup float q_sm[4][128];   // 2,048 B
    threadgroup float fp8_lut[256];   // 1,024 B
    threadgroup float w_eff[4];       //    16 B (Total = 3,088 B!)

    if (a.is_fp8 != 0u) {
        fp8_lut[tid]        = nc_fp8_e4m3fn_decode_u8(tid);
        fp8_lut[tid + 128u] = nc_fp8_e4m3fn_decode_u8(tid + 128u);
    }

    // 4 SGs load the 4 indexer Q heads (4 dims/lane = 128 exact!) + optional FP8 UE8M0 quantization
    {
        const device bfloat* q_src = Q_idx + ulong(m) * ulong(a.q_stride) + ulong(sgid) * 128ULL + ulong(lane) * 4ULL;
        const uint2 raw = *(const device uint2*)q_src;
        const bfloat2 b0 = as_type<bfloat2>(raw.x), b1 = as_type<bfloat2>(raw.y);
        float4 qv = float4(float(b0.x), float(b0.y), float(b1.x), float(b1.y));
        float q_sc = 1.0f;
        if (a.is_fp8 != 0u) {
            const float4 aq = fabs(qv);
            const float amax = simd_max(fmax(fmax(aq.x, aq.y), fmax(aq.z, aq.w)));
            q_sc = nc_ue8m0_ceil_scale(amax, 1e-10f);
            const float inv_s = (q_sc > 0.0f) ? (1.0f / q_sc) : 0.0f;
            qv = float4(
                nc_fp8_e4m3fn_decode_u8(uint(nc_fp8_e4m3fn_encode(qv.x * inv_s))),
                nc_fp8_e4m3fn_decode_u8(uint(nc_fp8_e4m3fn_encode(qv.y * inv_s))),
                nc_fp8_e4m3fn_decode_u8(uint(nc_fp8_e4m3fn_encode(qv.z * inv_s))),
                nc_fp8_e4m3fn_decode_u8(uint(nc_fp8_e4m3fn_encode(qv.w * inv_s)))
            );
        }
        ((threadgroup float4*)q_sm[sgid])[lane] = qv;
        if (lane == 0u) {
            w_eff[sgid] = float(W_idx[ulong(m) * ulong(a.w_stride) + ulong(sgid)]) * q_sc * a.weights_scale;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ulong slab_off = (ulong(uint(phys_page)) * ulong(a.num_kv_planes) + ulong(a.kv_plane_idx)) * kNcIdxPageBytes;
    const device uchar* k_data = idx_k_pool + slab_off;
    const device float* k_scales = (const device float*)(idx_k_pool + slab_off + kNcIdxScaleOff);

    const uint tok_in_batch = tid >> 3u; // 0..15 -> 16 tokens/iter x 4 iters = 64 exact!
    const uint sub = tid & 7u;           // 0..7  -> 16 dims/lane (1 uint4 = 16 bytes!)
    const float we0 = w_eff[0], we1 = w_eff[1], we2 = w_eff[2], we3 = w_eff[3];

    #pragma unroll
    for (uint iter = 0u; iter < 4u; ++iter) {
        const uint in_page = iter * 16u + tok_in_batch;
        const uint kv_pos = t0 + in_page;
        if (kv_pos >= a.max_kv_len) continue;
        if (kv_pos > q_pos) {
            if (sub == 0u) sc_row[kv_pos] = -INFINITY;
            continue;
        }

        const uint4 raw = *(const device uint4*)(k_data + ulong(in_page) * 128ULL + ulong(sub) * 16ULL);
        float4 k0, k1, k2, k3;
        if (a.is_fp8 != 0u) {
            k0 = float4(fp8_lut[raw.x & 0xFFu], fp8_lut[(raw.x >> 8u) & 0xFFu], fp8_lut[(raw.x >> 16u) & 0xFFu], fp8_lut[raw.x >> 24u]);
            k1 = float4(fp8_lut[raw.y & 0xFFu], fp8_lut[(raw.y >> 8u) & 0xFFu], fp8_lut[(raw.y >> 16u) & 0xFFu], fp8_lut[raw.y >> 24u]);
            k2 = float4(fp8_lut[raw.z & 0xFFu], fp8_lut[(raw.z >> 8u) & 0xFFu], fp8_lut[(raw.z >> 16u) & 0xFFu], fp8_lut[raw.z >> 24u]);
            k3 = float4(fp8_lut[raw.w & 0xFFu], fp8_lut[(raw.w >> 8u) & 0xFFu], fp8_lut[(raw.w >> 16u) & 0xFFu], fp8_lut[raw.w >> 24u]);
        } else {
            k0 = float4(as_type<char4>(raw.x));
            k1 = float4(as_type<char4>(raw.y));
            k2 = float4(as_type<char4>(raw.z));
            k3 = float4(as_type<char4>(raw.w));
        }

        const uint q4_off = sub * 4u;
        const threadgroup float4* q0p = (const threadgroup float4*)q_sm[0] + q4_off;
        const threadgroup float4* q1p = (const threadgroup float4*)q_sm[1] + q4_off;
        const threadgroup float4* q2p = (const threadgroup float4*)q_sm[2] + q4_off;
        const threadgroup float4* q3p = (const threadgroup float4*)q_sm[3] + q4_off;

        float d0 = (dot(q0p[0], k0) + dot(q0p[1], k1)) + (dot(q0p[2], k2) + dot(q0p[3], k3));
        float d1 = (dot(q1p[0], k0) + dot(q1p[1], k1)) + (dot(q1p[2], k2) + dot(q1p[3], k3));
        float d2 = (dot(q2p[0], k0) + dot(q2p[1], k1)) + (dot(q2p[2], k2) + dot(q2p[3], k3));
        float d3 = (dot(q3p[0], k0) + dot(q3p[1], k1)) + (dot(q3p[2], k2) + dot(q3p[3], k3));

        #define NC_R8(V) do { (V) += simd_shuffle_xor((V), ushort(1u)); (V) += simd_shuffle_xor((V), ushort(2u)); (V) += simd_shuffle_xor((V), ushort(4u)); } while (0)
        NC_R8(d0); NC_R8(d1); NC_R8(d2); NC_R8(d3);
        #undef NC_R8

        if (sub == 0u) {
            const float ks = k_scales[in_page];
            const float total = fma(fmax(d0 * ks, 0.0f), we0,
                                fma(fmax(d1 * ks, 0.0f), we1,
                                fma(fmax(d2 * ks, 0.0f), we2,
                                    fmax(d3 * ks, 0.0f) * we3)));
            sc_row[kv_pos] = total;
        }
    }
}

// 5C. Exact O(N) Radix Top-K Selection (1-TG fast path <= 16K + Multi-TG up to 1M tokens!)
static inline __attribute__((always_inline)) uint nc_f32_to_ord(float f) {
    if (isnan(f)) return 0u;
    if (f == 0.0f) return 0x80000000u; // canonicalize -0.0f == +0.0f
    const uint u = as_type<uint>(f);
    return ((u & 0x80000000u) != 0u) ? (~u) : (u ^ 0x80000000u);
}

// 1-TG Exact 3-Pass Radix Top-K (0 global atomics, 0 scratch, deterministic ascending ties!)
// Grid: (M, 1, 1), TG: (256, 1, 1), TG-SRAM: 9,280 B
kernel void nc_indexer_topk_1tg(
    const device float* scores [[buffer(0)]],      // [M, kv_len] FP32
    const device int* pos_table [[buffer(1)]],     // [M] int32 (causal q_pos)
    device int* topk_indices [[buffer(2)]],        // [M, topk] int32
    constant NcTopkArgs& a [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint m = tgid;
    if (m >= a.M) return;

    const int q_pos_i = pos_table[m];
    const uint valid_len = (q_pos_i < 0) ? 0u : min(a.kv_len, uint(q_pos_i) + 1u);
    device int* out_row = topk_indices + ulong(m) * ulong(a.topk);

    // Exact dense bypass when valid_len <= topk
    if (valid_len <= a.topk) {
        for (uint i = tid; i < a.topk; i += 256u) {
            out_row[i] = (i < valid_len) ? int(i) : -1;
        }
        return;
    }

    const device float* sc_row = scores + ulong(m) * ulong(a.kv_len);

    threadgroup atomic_uint hist[2048]; // 8,192 B
    threadgroup uint thr_sum[256];      // 1,024 B
    threadgroup uint sg_sum[8];         //    32 B
    threadgroup uint shared_state[4];   //    16 B: [prefix, k_rem, thresh, eq_needed]
    threadgroup uint sg_gt[8];          //    32 B (reused in collect)
    threadgroup uint sg_eq[8];          //    32 B

    if (tid == 0u) {
        shared_state[0] = 0u;
        shared_state[1] = a.topk;
        shared_state[2] = 0u;
        shared_state[3] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3 exact radix passes: 11b (2048) -> 11b (2048) -> 10b (1024)
    const uint shifts[3] = {21u, 10u, 0u};
    const uint masks[3]  = {0x00000000u, 0xFFE00000u, 0xFFFFFC00u};
    const uint bmasks[3] = {0x7FFu, 0x7FFu, 0x3FFu};
    const uint nbins[3]  = {2048u, 2048u, 1024u};

    for (uint p = 0u; p < 3u; ++p) {
        const uint nb = nbins[p];
        const uint sh = shifts[p];
        const uint mp = masks[p];
        const uint bm = bmasks[p];
        const uint pref = shared_state[0];

        for (uint b = tid; b < nb; b += 256u) {
            atomic_store_explicit(&hist[b], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = tid; i < valid_len; i += 256u) {
            const uint ord = nc_f32_to_ord(sc_row[i]);
            if ((ord & mp) == pref) {
                const uint bin = (ord >> sh) & bm;
                atomic_fetch_add_explicit(&hist[bin], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Sum 8 bins/thread (4 bins/thread for p==2) -> 48-step exact descending search on thread 0
        const uint step = nb >> 8u; // 8 for 2048, 4 for 1024
        uint ts = 0u;
        for (uint j = 0u; j < step; ++j) {
            ts += atomic_load_explicit(&hist[tid * step + j], memory_order_relaxed);
        }
        thr_sum[tid] = ts;
        const uint sgs = simd_sum(ts);
        if (lane == 0u) sg_sum[sgid] = sgs;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            const uint k_rem = shared_state[1];
            uint above = 0u;
            uint win_sg = 0u;
            for (int g = 7; g >= 0; --g) {
                const uint v = sg_sum[g];
                if (above + v >= k_rem) { win_sg = uint(g); break; }
                above += v;
            }
            uint win_thr = win_sg * 32u;
            for (int l = 31; l >= 0; --l) {
                const uint v = thr_sum[win_sg * 32u + uint(l)];
                if (above + v >= k_rem) { win_thr = win_sg * 32u + uint(l); break; }
                above += v;
            }
            uint win_bin = win_thr * step;
            for (int j = int(step) - 1; j >= 0; --j) {
                const uint b = win_thr * step + uint(j);
                const uint v = atomic_load_explicit(&hist[b], memory_order_relaxed);
                if (above + v >= k_rem) { win_bin = b; break; }
                above += v;
            }
            const uint new_pref = pref | (win_bin << sh);
            const uint new_krem = k_rem - above;
            shared_state[0] = new_pref;
            shared_state[1] = new_krem;
            if (p == 2u) {
                shared_state[2] = new_pref; // exact 32-bit threshold
                shared_state[3] = new_krem; // exact tie count needed
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Exact deterministic collect pass: strict > thresh into [0 .. topk - eq_needed - 1],
    // equal == thresh into [topk - eq_needed .. topk - 1]
    const uint thresh = shared_state[2];
    const uint eq_needed = shared_state[3];
    const uint strict_total = a.topk - eq_needed;

    uint gt_written = 0u;
    uint eq_written = 0u;

    for (uint base = 0u; base < valid_len; base += 256u) {
        const uint i = base + tid;
        uint is_gt = 0u, is_eq = 0u;
        if (i < valid_len) {
            const uint ord = nc_f32_to_ord(sc_row[i]);
            if (ord > thresh) is_gt = 1u;
            else if (ord == thresh) is_eq = 1u;
        }
        const uint gt_off = simd_prefix_exclusive_sum(is_gt);
        const uint eq_off = simd_prefix_exclusive_sum(is_eq);
        if (lane == 31u) {
            sg_gt[sgid] = gt_off + is_gt;
            sg_eq[sgid] = eq_off + is_eq;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint my_gt_base = gt_written + gt_off;
        uint my_eq_base = eq_written + eq_off;
        for (uint g = 0u; g < sgid; ++g) {
            my_gt_base += sg_gt[g];
            my_eq_base += sg_eq[g];
        }
        uint chunk_gt = 0u, chunk_eq = 0u;
        for (uint g = 0u; g < 8u; ++g) {
            chunk_gt += sg_gt[g];
            chunk_eq += sg_eq[g];
        }

        if (is_gt != 0u && my_gt_base < strict_total) {
            out_row[my_gt_base] = int(i);
        }
        if (is_eq != 0u && my_eq_base < eq_needed) {
            out_row[strict_total + my_eq_base] = int(i);
        }
        gt_written += chunk_gt;
        eq_written += chunk_eq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Multi-TG Exact 3-Pass Radix Top-K (for long context kv_len > 16384 up to 1M+ tokens!)
// Step 0: Initialize state & zero global hist[M, 2048]
// Grid: (M, 1, 1), TG: (256, 1, 1)
kernel void nc_indexer_topk_init(
    const device int* pos_table [[buffer(0)]],
    device NcTopkState* states [[buffer(1)]],
    device uint* global_hist [[buffer(2)]], // [M, 2048]
    constant NcTopkArgs& a [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint m = tgid;
    if (m >= a.M) return;
    for (uint b = tid; b < 2048u; b += 256u) global_hist[ulong(m) * 2048ULL + ulong(b)] = 0u;
    if (tid == 0u) {
        const int q_pos_i = pos_table[m];
        const uint vl = (q_pos_i < 0) ? 0u : min(a.kv_len, uint(q_pos_i) + 1u);
        states[m] = NcTopkState{0u, min(a.topk, vl), 0u, 0u, 0u, 0u, 0u, vl};
    }
}

// Step 1 (pass 0,1,2): Multi-TG local-SRAM histogram -> global atomic add
// Grid: (num_tgs_x, M, 1), TG: (256, 1, 1), TG-SRAM: 8,192 B
kernel void nc_indexer_topk_hist(
    const device float* scores [[buffer(0)]],
    const device NcTopkState* states [[buffer(1)]],
    device atomic_uint* global_hist [[buffer(2)]],
    constant NcTopkArgs& a [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint bx = tgid.x, m = tgid.y;
    if (bx >= a.num_tgs_x || m >= a.M) return;
    const NcTopkState st = states[m];
    if (st.valid_len <= a.topk) return;

    const uint sh = (a.pass_idx == 0u) ? 21u : ((a.pass_idx == 1u) ? 10u : 0u);
    const uint mp = (a.pass_idx == 0u) ? 0x00000000u : ((a.pass_idx == 1u) ? 0xFFE00000u : 0xFFFFFC00u);
    const uint bm = (a.pass_idx == 2u) ? 0x3FFu : 0x7FFu;
    const uint nb = (a.pass_idx == 2u) ? 1024u : 2048u;

    threadgroup atomic_uint local_hist[2048];
    for (uint b = tid; b < nb; b += 256u) atomic_store_explicit(&local_hist[b], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const device float* sc_row = scores + ulong(m) * ulong(a.kv_len);
    const uint stride = a.num_tgs_x * 256u;
    for (uint i = bx * 256u + tid; i < st.valid_len; i += stride) {
        const uint ord = nc_f32_to_ord(sc_row[i]);
        if ((ord & mp) == st.prefix) {
            atomic_fetch_add_explicit(&local_hist[(ord >> sh) & bm], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device atomic_uint* gh_row = global_hist + ulong(m) * 2048ULL;
    for (uint b = tid; b < nb; b += 256u) {
        const uint c = atomic_load_explicit(&local_hist[b], memory_order_relaxed);
        if (c != 0u) atomic_fetch_add_explicit(&gh_row[b], c, memory_order_relaxed);
    }
}

// Step 2 (pass 0,1,2): 1-TG suffix scan over global_hist[m] + clear hist for next pass
// Grid: (M, 1, 1), TG: (256, 1, 1), TG-SRAM: 1,056 B
kernel void nc_indexer_topk_scan(
    device NcTopkState* states [[buffer(0)]],
    device uint* global_hist [[buffer(1)]],
    constant NcTopkArgs& a [[buffer(2)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint m = tgid;
    if (m >= a.M) return;
    if (states[m].valid_len <= a.topk) return;

    const uint sh = (a.pass_idx == 0u) ? 21u : ((a.pass_idx == 1u) ? 10u : 0u);
    const uint nb = (a.pass_idx == 2u) ? 1024u : 2048u;
    const uint step = nb >> 8u;
    device uint* gh = global_hist + ulong(m) * 2048ULL;

    threadgroup uint thr_sum[256];
    threadgroup uint sg_sum[8];

    uint ts = 0u;
    for (uint j = 0u; j < step; ++j) ts += gh[tid * step + j];
    thr_sum[tid] = ts;
    const uint sgs = simd_sum(ts);
    if (lane == 0u) sg_sum[sgid] = sgs;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        NcTopkState st = states[m];
        uint above = 0u, win_sg = 0u;
        for (int g = 7; g >= 0; --g) {
            if (above + sg_sum[g] >= st.k_rem) { win_sg = uint(g); break; }
            above += sg_sum[g];
        }
        uint win_thr = win_sg * 32u;
        for (int l = 31; l >= 0; --l) {
            const uint v = thr_sum[win_sg * 32u + uint(l)];
            if (above + v >= st.k_rem) { win_thr = win_sg * 32u + uint(l); break; }
            above += v;
        }
        uint win_bin = win_thr * step;
        for (int j = int(step) - 1; j >= 0; --j) {
            const uint b = win_thr * step + uint(j);
            if (above + gh[b] >= st.k_rem) { win_bin = b; break; }
            above += gh[b];
        }
        st.prefix |= (win_bin << sh);
        st.k_rem  -= above;
        if (a.pass_idx == 2u) {
            st.thresh = st.prefix;
            st.eq_needed = st.k_rem;
            st.strict_gt = a.topk - st.eq_needed;
        }
        states[m] = st;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Clear global_hist for next pass
    for (uint b = tid; b < nb; b += 256u) gh[b] = 0u;
}

// Step 3: Multi-TG Exact Collect into topk_indices[M, topk]
// Grid: (num_tgs_x, M, 1), TG: (256, 1, 1), TG-SRAM: 80 B
kernel void nc_indexer_topk_collect(
    const device float* scores [[buffer(0)]],
    device NcTopkState* states [[buffer(1)]],
    device int* topk_indices [[buffer(2)]],
    constant NcTopkArgs& a [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint bx = tgid.x, m = tgid.y;
    if (bx >= a.num_tgs_x || m >= a.M) return;

    device int* out_row = topk_indices + ulong(m) * ulong(a.topk);
    const uint vl = states[m].valid_len;
    if (vl <= a.topk) {
        if (bx == 0u) {
            for (uint i = tid; i < a.topk; i += 256u) out_row[i] = (i < vl) ? int(i) : -1;
        }
        return;
    }

    const uint thresh = states[m].thresh;
    const uint strict_gt = states[m].strict_gt;
    const uint eq_needed = states[m].eq_needed;
    const device float* sc_row = scores + ulong(m) * ulong(a.kv_len);
    device atomic_uint* gt_cur = (device atomic_uint*)(&states[m].gt_cursor);
    device atomic_uint* eq_cur = (device atomic_uint*)(&states[m].eq_cursor);

    threadgroup uint sg_gt[8];
    threadgroup uint sg_eq[8];
    threadgroup uint tg_gt_base;
    threadgroup uint tg_eq_base;

    const uint chunk_per_tg = (vl + a.num_tgs_x - 1u) / a.num_tgs_x;
    const uint i_start = min(vl, bx * chunk_per_tg);
    const uint i_end   = min(vl, i_start + chunk_per_tg);

    for (uint base = i_start; base < i_end; base += 256u) {
        const uint i = base + tid;
        uint is_gt = 0u, is_eq = 0u;
        if (i < i_end) {
            const uint ord = nc_f32_to_ord(sc_row[i]);
            if (ord > thresh) is_gt = 1u;
            else if (ord == thresh) is_eq = 1u;
        }
        const uint gt_off = simd_prefix_exclusive_sum(is_gt);
        const uint eq_off = simd_prefix_exclusive_sum(is_eq);
        if (lane == 31u) { sg_gt[sgid] = gt_off + is_gt; sg_eq[sgid] = eq_off + is_eq; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            uint tot_gt = 0u, tot_eq = 0u;
            for (uint g = 0u; g < 8u; ++g) { tot_gt += sg_gt[g]; tot_eq += sg_eq[g]; }
            tg_gt_base = (tot_gt > 0u) ? atomic_fetch_add_explicit(gt_cur, tot_gt, memory_order_relaxed) : 0u;
            tg_eq_base = (tot_eq > 0u) ? atomic_fetch_add_explicit(eq_cur, tot_eq, memory_order_relaxed) : 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (is_gt != 0u || is_eq != 0u) {
            uint sg_g_off = 0u, sg_e_off = 0u;
            for (uint g = 0u; g < sgid; ++g) { sg_g_off += sg_gt[g]; sg_e_off += sg_eq[g]; }
            if (is_gt != 0u) {
                const uint pos = tg_gt_base + sg_g_off + gt_off;
                if (pos < strict_gt) out_row[pos] = int(i);
            } else {
                const uint pos = tg_eq_base + sg_e_off + eq_off;
                if (pos < eq_needed) out_row[strict_gt + pos] = int(i);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// 5D. DSA Paged KV Writers (H_kv = 1, head_dim = 256, page_size = 64)

// 5D.1 BF16 KV Writer (65,536 B/page/plane): Grid: (M, 1, 1), TG: (64, 1, 1), TG-SRAM: 0 B
kernel void nc_dsa_kv_write_bf16(
    const device bfloat* K_in [[buffer(0)]],
    const device bfloat* V_in [[buffer(1)]],
    const device int* pos_table [[buffer(2)]],
    const device int* slot_table [[buffer(3)]],
    const device int* page_table [[buffer(4)]],
    device bfloat* kv_pool [[buffer(5)]],
    constant NcDsaKvWriteArgs& a [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint m = tgid;
    if (m >= a.M) return;

    const int pos_i = pos_table[m];
    if (pos_i < 0) return;
    const uint pos = uint(pos_i);
    if ((pos >> 6u) >= a.max_pages) return;
    const uint slot = (a.use_slot_table != 0u) ? uint(slot_table[m]) : a.fixed_slot_id;
    const int phys_page = page_table[ulong(slot) * ulong(a.max_pages) + ulong(pos >> 6u)];
    if (phys_page < 0) return;
    const uint in_page = pos & 63u;

    const uint is_v = tid >> 5u; // 0 = K, 1 = V
    const uint u4   = tid & 31u; // 32 uint4s x 8 bf16 = 256 exact!
    const ulong plane_base = (ulong(uint(phys_page)) * ulong(a.num_kv_planes) + ulong(a.kv_plane_idx)) * kNcKvBf16PlaneEl;
    const ulong dst_off = plane_base + ulong(is_v) * 16384ULL + ulong(in_page) * 256ULL + ulong(u4) * 8ULL;
    const device bfloat* src = (is_v != 0u)
        ? (V_in + ulong(m) * ulong(a.v_stride) + ulong(u4) * 8ULL)
        : (K_in + ulong(m) * ulong(a.k_stride) + ulong(u4) * 8ULL);
    *(device uint4*)(kv_pool + dst_off) = *(const device uint4*)src;
}

// 5D.2 Q8_0_G64 KV Writer (33,792 B/page/plane = 264 B/vec): Grid: (M, 1, 1), TG: (256, 1, 1) (8 SGs), TG-SRAM: 0 B
kernel void nc_dsa_kv_write_q8(
    const device bfloat* K_in [[buffer(0)]],
    const device bfloat* V_in [[buffer(1)]],
    const device int* pos_table [[buffer(2)]],
    const device int* slot_table [[buffer(3)]],
    const device int* page_table [[buffer(4)]],
    device uchar* kv_pool [[buffer(5)]],
    constant NcDsaKvWriteArgs& a [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint m = tgid;
    if (m >= a.M) return;

    const int pos_i = pos_table[m];
    if (pos_i < 0) return;
    const uint pos = uint(pos_i);
    if ((pos >> 6u) >= a.max_pages) return;
    const uint slot = (a.use_slot_table != 0u) ? uint(slot_table[m]) : a.fixed_slot_id;
    const int phys_page = page_table[ulong(slot) * ulong(a.max_pages) + ulong(pos >> 6u)];
    if (phys_page < 0) return;
    const uint in_page = pos & 63u;

    const uint kv_type = sgid >> 2u; // 0 = K, 1 = V
    const uint grp     = sgid & 3u;  // 0..3 -> 4 groups of 64 dims = 256 exact!
    const device bfloat* src = (kv_type == 0u ? (K_in + ulong(m) * ulong(a.k_stride))
                                              : (V_in + ulong(m) * ulong(a.v_stride)))
                             + ulong(grp) * 64ULL;

    const bfloat2 pair = *(const device bfloat2*)(src + lane * 2u);
    const float x0 = float(pair.x), x1 = float(pair.y);
    const float amax = simd_max(fmax(fabs(x0), fabs(x1)));
    const half s_h = (amax > 0.0f) ? half(fmin(amax * (1.0f / 127.0f), 65504.0f)) : half(0.0h);
    const float s_f = float(s_h);
    const float inv_s = (s_f > 0.0f) ? (1.0f / s_f) : 0.0f;

    const char2 q2 = char2(
        int8_t(int(clamp(rint(x0 * inv_s), -127.0f, 127.0f))),
        int8_t(int(clamp(rint(x1 * inv_s), -127.0f, 127.0f)))
    );

    const ulong slab_off = (ulong(uint(phys_page)) * ulong(a.num_kv_planes) + ulong(a.kv_plane_idx)) * kNcKvQ8PlaneBytes;
    const ulong data_off = slab_off + ulong(kv_type) * 16384ULL + ulong(in_page) * 256ULL + ulong(grp) * 64ULL;
    ((device char2*)(kv_pool + data_off))[lane] = q2;
    if (lane == 0u) {
        const ulong sc_el = ulong(kv_type) * 256ULL + ulong(in_page) * 4ULL + ulong(grp);
        ((device half*)(kv_pool + slab_off + kNcKvQ8ScaleOff))[sc_el] = s_h;
    }
}

// 5D.3 4-bit L=12 (128-state) Trellis-KV Viterbi Writers (bit-exact with trellis_kv.metal!)
//      Page slab (16,896 B = 4,224 u32): [2(K/V), 64(tok), 33(u32)]
// Low-latency 512-thread decode writer (M <= 16): Grid: (2, M, 1), TG: (512, 1, 1), TG-SRAM: 18,608 B
kernel void nc_dsa_kv_write_trellis4b_small(
    const device bfloat* K_in [[buffer(0)]],
    const device bfloat* V_in [[buffer(1)]],
    const device half* lut [[buffer(2)]],          // [2048] fp16 Trellis LUT
    const device int* pos_table [[buffer(3)]],
    const device int* slot_table [[buffer(4)]],
    const device int* page_table [[buffer(5)]],
    device uint* kv_pool [[buffer(6)]],            // [num_pages, num_kv_planes, 4224 u32]
    constant NcDsaKvWriteArgs& a [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint is_v = tgid.x;
    const uint m = tgid.y;
    if (is_v >= 2u || m >= a.M) return;

    const int pos_i = pos_table[m];
    if (pos_i < 0) return;
    const uint pos = uint(pos_i);
    if ((pos >> 6u) >= a.max_pages) return;
    const uint slot = (a.use_slot_table != 0u) ? uint(slot_table[m]) : a.fixed_slot_id;
    const int phys_page = page_table[ulong(slot) * ulong(a.max_pages) + ulong(pos >> 6u)];
    if (phys_page < 0) return;
    const uint in_page = pos & 63u;

    const ulong dst_off = (ulong(uint(phys_page)) * ulong(a.num_kv_planes) + ulong(a.kv_plane_idx)) * kNcKvTkvPlaneU32
                        + ulong(is_v) * (64ULL * ulong(kNcTkvVecU32))
                        + ulong(in_page) * ulong(kNcTkvVecU32);
    device uint* dst = kv_pool + dst_off;

    threadgroup uchar  tg_bp[128u * 128u];
    threadgroup float  tg_x[256u];
    threadgroup float4 tg_cost[2u][32u];
    threadgroup float  tg_min_val[4u];
    threadgroup uint   tg_min_idx[4u];
    threadgroup uint   tg_out[34u];

    const uint sn = tid >> 2u;
    const uint q = tid & 3u;
    const uint p_base = q * 4u;
    const float v0 = float(lut[((p_base + 0u) << 7u) | sn]);
    const float v1 = float(lut[((p_base + 1u) << 7u) | sn]);
    const float v2 = float(lut[((p_base + 2u) << 7u) | sn]);
    const float v3 = float(lut[((p_base + 3u) << 7u) | sn]);

    if (sgid == 0u) {
        const device bfloat* src = (is_v != 0u)
            ? (V_in + ulong(m) * ulong(a.v_stride))
            : (K_in + ulong(m) * ulong(a.k_stride));
        NcTkvFloat8 v = nc_tkv_fwht256_fwd_sg(nc_tkv_load_bf16_8(src, lane), lane);
        const float ss = dot(v.lo, v.lo) + dot(v.hi, v.hi);
        const float total_ss = simd_sum(ss);
        const float rms_f = sqrt(total_ss * (1.0f / 256.0f) + 1e-8f);
        const half rms_h = (total_ss == 0.0f) ? half(0.0h) : half(fmin(rms_f, 65504.0f));
        const float rms_q = float(rms_h);
        const float inv_rms = (rms_q > 0.0f) ? (1.0f / rms_q) : 0.0f;
        if (lane == 0u) tg_out[33u] = uint(as_type<ushort>(rms_h));
        const float4 x_lo = v.lo * inv_rms, x_hi = v.hi * inv_rms;
        const uint base = lane * 8u;
        tg_x[base + 0u] = x_lo.x; tg_x[base + 1u] = x_lo.y; tg_x[base + 2u] = x_lo.z; tg_x[base + 3u] = x_lo.w;
        tg_x[base + 4u] = x_hi.x; tg_x[base + 5u] = x_hi.y; tg_x[base + 6u] = x_hi.z; tg_x[base + 7u] = x_hi.w;
    }

    const uint cost_idx = (sn & 7u) * 16u + (sn >> 3u);
    auto cost_even = (threadgroup float*)tg_cost[0];
    auto cost_odd  = (threadgroup float*)tg_cost[1];
    if (tid < 32u) tg_cost[0][tid] = float4(0.0f);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tg_out[33u] == 0u) {
        if (tid < kNcTkvVecU32) dst[tid] = 0u;
        return;
    }

    const uint base_sp = sn >> 4u;
    const uint sp = base_sp * 4u + q;

    for (uint k = 0u; k < 128u; ++k) {
        const float x0 = tg_x[2u * k];
        float d0 = v0 - x0, d1 = v1 - x0, d2 = v2 - x0, d3 = v3 - x0;
        const float4 pe = tg_cost[0][sp];
        float c0 = fma(d0, d0, pe.x), c1 = fma(d1, d1, pe.y), c2 = fma(d2, d2, pe.z), c3 = fma(d3, d3, pe.w);
        uint p0 = p_base, p2 = p_base + 2u;
        if (c1 < c0) { c0 = c1; p0 = p_base + 1u; }
        if (c3 < c2) { c2 = c3; p2 = p_base + 3u; }
        if (c2 < c0) { c0 = c2; p0 = p2; }
        float oc = simd_shuffle_xor(c0, ushort(1u)); uint op = simd_shuffle_xor(p0, ushort(1u));
        if (oc < c0) { c0 = oc; p0 = op; }
        oc = simd_shuffle_xor(c0, ushort(2u)); op = simd_shuffle_xor(p0, ushort(2u));
        if (oc < c0) { c0 = oc; p0 = op; }
        const uint bp_even = p0;
        if (q == 0u) cost_odd[cost_idx] = c0;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float x1 = tg_x[2u * k + 1u];
        d0 = v0 - x1; d1 = v1 - x1; d2 = v2 - x1; d3 = v3 - x1;
        const float4 po = tg_cost[1][sp];
        c0 = fma(d0, d0, po.x); c1 = fma(d1, d1, po.y); c2 = fma(d2, d2, po.z); c3 = fma(d3, d3, po.w);
        p0 = p_base; p2 = p_base + 2u;
        if (c1 < c0) { c0 = c1; p0 = p_base + 1u; }
        if (c3 < c2) { c2 = c3; p2 = p_base + 3u; }
        if (c2 < c0) { c0 = c2; p0 = p2; }
        oc = simd_shuffle_xor(c0, ushort(1u)); op = simd_shuffle_xor(p0, ushort(1u));
        if (oc < c0) { c0 = oc; p0 = op; }
        oc = simd_shuffle_xor(c0, ushort(2u)); op = simd_shuffle_xor(p0, ushort(2u));
        if (oc < c0) { c0 = oc; p0 = op; }
        if (q == 0u) {
            cost_even[cost_idx] = c0;
            tg_bp[k * 128u + sn] = uchar(bp_even | (p0 << 4u));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid < 128u) {
        float my_c = cost_even[(tid & 7u) * 16u + (tid >> 3u)];
        uint my_idx = tid;
        #pragma unroll
        for (ushort off = 16u; off >= 1u; off >>= 1u) {
            const float oc = simd_shuffle_down(my_c, off);
            const uint  oi = simd_shuffle_down(my_idx, off);
            if (oc < my_c || (oc == my_c && oi < my_idx)) { my_c = oc; my_idx = oi; }
        }
        if (lane == 0u) { tg_min_val[sgid] = my_c; tg_min_idx[sgid] = my_idx; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float best_v = tg_min_val[0];
        uint s = tg_min_idx[0];
        for (uint g = 1u; g < 4u; ++g) {
            if (tg_min_val[g] < best_v || (tg_min_val[g] == best_v && tg_min_idx[g] < s)) {
                best_v = tg_min_val[g]; s = tg_min_idx[g];
            }
        }
        for (int w = 31; w >= 0; --w) {
            uint packed = 0u;
            #pragma unroll
            for (int j = 3; j >= 0; --j) {
                const uint k_pair = uint(w * 4 + j);
                const uint u_odd = s & 0xFu;
                const uint p_odd = (uint(tg_bp[k_pair * 128u + s]) >> 4u) & 0xFu;
                s = (p_odd << 3u) | (s >> 4u);
                const uint u_even = s & 0xFu;
                const uint p_even = uint(tg_bp[k_pair * 128u + s]) & 0xFu;
                s = (p_even << 3u) | (s >> 4u);
                const uint shift = uint(j) * 8u;
                packed |= (u_even << shift) | (u_odd << (shift + 4u));
            }
            tg_out[1u + uint(w)] = packed;
        }
        tg_out[0] = tg_out[33u] | ((s & 0x7Fu) << 16u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < kNcTkvVecU32) dst[tid] = tg_out[tid];
}

// Throughput-optimized 128-thread prefill writer (M > 16): Grid: (2, M, 1), TG: (128, 1, 1), TG-SRAM: 18,608 B
kernel void nc_dsa_kv_write_trellis4b(
    const device bfloat* K_in [[buffer(0)]],
    const device bfloat* V_in [[buffer(1)]],
    const device half* lut [[buffer(2)]],
    const device int* pos_table [[buffer(3)]],
    const device int* slot_table [[buffer(4)]],
    const device int* page_table [[buffer(5)]],
    device uint* kv_pool [[buffer(6)]],
    constant NcDsaKvWriteArgs& a [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint is_v = tgid.x;
    const uint m = tgid.y;
    if (is_v >= 2u || m >= a.M) return;

    const int pos_i = pos_table[m];
    if (pos_i < 0) return;
    const uint pos = uint(pos_i);
    if ((pos >> 6u) >= a.max_pages) return;
    const uint slot = (a.use_slot_table != 0u) ? uint(slot_table[m]) : a.fixed_slot_id;
    const int phys_page = page_table[ulong(slot) * ulong(a.max_pages) + ulong(pos >> 6u)];
    if (phys_page < 0) return;
    const uint in_page = pos & 63u;

    const ulong dst_off = (ulong(uint(phys_page)) * ulong(a.num_kv_planes) + ulong(a.kv_plane_idx)) * kNcKvTkvPlaneU32
                        + ulong(is_v) * (64ULL * ulong(kNcTkvVecU32))
                        + ulong(in_page) * ulong(kNcTkvVecU32);
    device uint* dst = kv_pool + dst_off;

    threadgroup uchar  tg_bp[128u * 128u];
    threadgroup float  tg_x[256u];
    threadgroup float4 tg_cost[2u][32u];
    threadgroup float  tg_min_val[4u];
    threadgroup uint   tg_min_idx[4u];
    threadgroup uint   tg_out[34u];

    const uint sn = tid;
    const float4 mv0 = float4(float(lut[(0u  << 7u) | sn]), float(lut[(1u  << 7u) | sn]), float(lut[(2u  << 7u) | sn]), float(lut[(3u  << 7u) | sn]));
    const float4 mv1 = float4(float(lut[(4u  << 7u) | sn]), float(lut[(5u  << 7u) | sn]), float(lut[(6u  << 7u) | sn]), float(lut[(7u  << 7u) | sn]));
    const float4 mv2 = float4(float(lut[(8u  << 7u) | sn]), float(lut[(9u  << 7u) | sn]), float(lut[(10u << 7u) | sn]), float(lut[(11u << 7u) | sn]));
    const float4 mv3 = float4(float(lut[(12u << 7u) | sn]), float(lut[(13u << 7u) | sn]), float(lut[(14u << 7u) | sn]), float(lut[(15u << 7u) | sn]));

    if (sgid == 0u) {
        const device bfloat* src = (is_v != 0u) ? (V_in + ulong(m) * ulong(a.v_stride)) : (K_in + ulong(m) * ulong(a.k_stride));
        NcTkvFloat8 v = nc_tkv_fwht256_fwd_sg(nc_tkv_load_bf16_8(src, lane), lane);
        const float total_ss = simd_sum(dot(v.lo, v.lo) + dot(v.hi, v.hi));
        const float rms_f = sqrt(total_ss * (1.0f / 256.0f) + 1e-8f);
        const half rms_h = (total_ss == 0.0f) ? half(0.0h) : half(fmin(rms_f, 65504.0f));
        const float rms_q = float(rms_h);
        const float inv_rms = (rms_q > 0.0f) ? (1.0f / rms_q) : 0.0f;
        if (lane == 0u) tg_out[33u] = uint(as_type<ushort>(rms_h));
        const float4 x_lo = v.lo * inv_rms, x_hi = v.hi * inv_rms;
        const uint base = lane * 8u;
        tg_x[base + 0u] = x_lo.x; tg_x[base + 1u] = x_lo.y; tg_x[base + 2u] = x_lo.z; tg_x[base + 3u] = x_lo.w;
        tg_x[base + 4u] = x_hi.x; tg_x[base + 5u] = x_hi.y; tg_x[base + 6u] = x_hi.z; tg_x[base + 7u] = x_hi.w;
    }

    const uint cost_idx = (sn & 7u) * 16u + (sn >> 3u);
    auto cost_even = (threadgroup float*)tg_cost[0];
    auto cost_odd  = (threadgroup float*)tg_cost[1];
    cost_even[cost_idx] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tg_out[33u] == 0u) {
        if (tid < kNcTkvVecU32) dst[tid] = 0u;
        return;
    }

    const uint base_sp = sn >> 4u;
    auto step16 = [&](float x, const threadgroup float4* prev, thread float& out_c, thread uint& out_p) {
        const float4 xv = float4(x);
        const float4 d0 = mv0 - xv, d1 = mv1 - xv, d2 = mv2 - xv, d3 = mv3 - xv;
        const threadgroup float4* p = prev + base_sp * 4u;
        const float4 c0 = fma(d0, d0, p[0]), c1 = fma(d1, d1, p[1]), c2 = fma(d2, d2, p[2]), c3 = fma(d3, d3, p[3]);
        float bc0 = c0.x, bc1 = c1.x, bc2 = c2.x, bc3 = c3.x;
        uint  bp0 = 0u,   bp1 = 4u,   bp2 = 8u,   bp3 = 12u;
        if (c0.y < bc0) { bc0 = c0.y; bp0 = 1u; }  if (c0.z < bc0) { bc0 = c0.z; bp0 = 2u; }  if (c0.w < bc0) { bc0 = c0.w; bp0 = 3u; }
        if (c1.y < bc1) { bc1 = c1.y; bp1 = 5u; }  if (c1.z < bc1) { bc1 = c1.z; bp1 = 6u; }  if (c1.w < bc1) { bc1 = c1.w; bp1 = 7u; }
        if (c2.y < bc2) { bc2 = c2.y; bp2 = 9u; }  if (c2.z < bc2) { bc2 = c2.z; bp2 = 10u; } if (c2.w < bc2) { bc2 = c2.w; bp2 = 11u; }
        if (c3.y < bc3) { bc3 = c3.y; bp3 = 13u; } if (c3.z < bc3) { bc3 = c3.z; bp3 = 14u; } if (c3.w < bc3) { bc3 = c3.w; bp3 = 15u; }
        if (bc1 < bc0) { bc0 = bc1; bp0 = bp1; }
        if (bc3 < bc2) { bc2 = bc3; bp2 = bp3; }
        if (bc2 < bc0) { bc0 = bc2; bp0 = bp2; }
        out_c = bc0; out_p = bp0;
    };

    for (uint k = 0u; k < 128u; ++k) {
        float ce, co; uint pe, po;
        step16(tg_x[2u * k], tg_cost[0], ce, pe);
        cost_odd[cost_idx] = ce;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        step16(tg_x[2u * k + 1u], tg_cost[1], co, po);
        cost_even[cost_idx] = co;
        tg_bp[k * 128u + sn] = uchar(pe | (po << 4u));
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float my_c = cost_even[cost_idx];
    uint my_idx = sn;
    #pragma unroll
    for (ushort off = 16u; off >= 1u; off >>= 1u) {
        const float oc = simd_shuffle_down(my_c, off);
        const uint  oi = simd_shuffle_down(my_idx, off);
        if (oc < my_c || (oc == my_c && oi < my_idx)) { my_c = oc; my_idx = oi; }
    }
    if (lane == 0u) { tg_min_val[sgid] = my_c; tg_min_idx[sgid] = my_idx; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float best_v = tg_min_val[0];
        uint s = tg_min_idx[0];
        for (uint g = 1u; g < 4u; ++g) {
            if (tg_min_val[g] < best_v || (tg_min_val[g] == best_v && tg_min_idx[g] < s)) {
                best_v = tg_min_val[g]; s = tg_min_idx[g];
            }
        }
        for (int w = 31; w >= 0; --w) {
            uint packed = 0u;
            #pragma unroll
            for (int j = 3; j >= 0; --j) {
                const uint k_pair = uint(w * 4 + j);
                const uint u_odd = s & 0xFu;
                const uint p_odd = (uint(tg_bp[k_pair * 128u + s]) >> 4u) & 0xFu;
                s = (p_odd << 3u) | (s >> 4u);
                const uint u_even = s & 0xFu;
                const uint p_even = uint(tg_bp[k_pair * 128u + s]) & 0xFu;
                s = (p_even << 3u) | (s >> 4u);
                const uint shift = uint(j) * 8u;
                packed |= (u_even << shift) | (u_odd << (shift + 4u));
            }
            tg_out[1u + uint(w)] = packed;
        }
        tg_out[0] = tg_out[33u] | ((s & 0x7Fu) << 16u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < kNcTkvVecU32) dst[tid] = tg_out[tid];
}

// 5E. DSA Sparse-MQA Decode & Multi-Token Attention (`BF16`, `Q8_0_G64`, `TrellisKv4b`)
//     ALL 16 Q heads share 1 KV head! TG = 256 (8 SGs): each SG owns 2 Q heads (8 dims/lane = 256 exact!)
//     Supports BOTH exact dense causal (use_sparse==0) AND sparse top-2048 (use_sparse==1) + Split-KV + RHT-128!

template <bool KV_IS_Q8>
inline void nc_dsa_sparse_mqa_decode_impl(
    const device bfloat* Q_in,
    const device uchar* kv_pool_bytes,
    const device int* pos_table,
    const device int* slot_table,
    const device int* page_table,
    const device int* topk_indices,
    device float* partial_o,
    device float2* partial_ml,
    device bfloat* attn_out,
    constant NcDsaAttnArgs& a,
    threadgroup float* k_smem, // [4 * 256] = 4,096 B
    threadgroup float* v_smem, // [4 * 256] = 4,096 B
    uint2 tgid,
    uint sgid,
    uint lane
) {
    const uint split_id = tgid.x;
    const uint m = tgid.y;
    if (split_id >= a.num_splits || m >= a.M) return;

    const int q_pos_i = pos_table[m];
    const uint q_pos = (q_pos_i < 0) ? 0u : uint(q_pos_i);
    const uint slot = (a.use_slot_table != 0u) ? uint(slot_table[m]) : a.fixed_slot_id;
    const device int* pt = page_table + ulong(slot) * ulong(a.max_pages);
    const device bfloat* kv_bf16 = (const device bfloat*)kv_pool_bytes;

    // 8 SGs x 2 Q heads = 16 Q heads exact! 32 lanes x 8 dims = 256 dims exact!
    const uint hq0 = sgid * 2u;
    const uint hq1 = hq0 + 1u;
    const device bfloat* q_base = Q_in + ulong(m) * ulong(a.q_stride);
    const NcTkvFloat8 q0 = nc_tkv_load_bf16_8(q_base + ulong(hq0) * 256ULL, lane);
    const NcTkvFloat8 q1 = nc_tkv_load_bf16_8(q_base + ulong(hq1) * 256ULL, lane);

    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;
    float4 o0_lo = float4(0.0f), o0_hi = float4(0.0f);
    float4 o1_lo = float4(0.0f), o1_hi = float4(0.0f);

    const uint valid_len = (q_pos_i < 0) ? 0u : min(a.kv_len, q_pos + 1u);
    const uint total_items = (q_pos_i < 0) ? 0u : ((a.use_sparse != 0u) ? a.topk : valid_len);
    const uint i_start = (split_id * total_items) / a.num_splits;
    const uint i_end   = ((split_id + 1u) * total_items) / a.num_splits;
    const device int* topk_row = topk_indices + ulong(m) * ulong(a.topk_stride);
    const float scale_log2e = a.attn_scale * kNcLog2E;

    for (uint ib = i_start; ib < i_end; ib += 4u) {
        const uint cnt = min(4u, i_end - ib);
        // Zero-barrier L1-cached index read directly in registers (eliminates Barrier #1!)
        int p4[4];
        int pg4[4];
        #pragma unroll
        for (uint tl = 0u; tl < 4u; ++tl) {
            int p = -1;
            int phys_page = -1;
            if (tl < cnt) {
                p = (a.use_sparse != 0u) ? topk_row[ib + tl] : int(ib + tl);
                if (p < 0 || uint(p) > q_pos || uint(p) >= a.kv_len) {
                    p = -1;
                } else {
                    const uint page_idx = uint(p) >> 6u;
                    phys_page = (page_idx < a.max_pages) ? pt[page_idx] : -1;
                    if (phys_page < 0) p = -1;
                }
            }
            p4[tl] = p;
            pg4[tl] = phys_page;
        }

        // Cooperative 256-thread load of 4 K + 4 V vectors (8 SGs: SG 0..3 -> K[0..3], SG 4..7 -> V[0..3]!)
        {
            const uint is_v = sgid >> 2u;
            const uint tl   = sgid & 3u;
            const int p = p4[tl];
            threadgroup float4* dst4 = (threadgroup float4*)((is_v != 0u ? v_smem : k_smem) + tl * 256u + lane * 8u);
            if (p >= 0) {
                const uint up = uint(p);
                const int phys_page = pg4[tl];
                const uint in_page = up & 63u;
                if constexpr (!KV_IS_Q8) {
                    const ulong p_base = (ulong(uint(phys_page)) * ulong(a.num_kv_planes) + ulong(a.kv_plane_idx)) * kNcKvBf16PlaneEl;
                    const ulong off = p_base + ulong(is_v) * 16384ULL + ulong(in_page) * 256ULL + ulong(lane) * 8ULL;
                    const uint4 raw = *(const device uint4*)(kv_bf16 + off);
                    const bfloat2 b0 = as_type<bfloat2>(raw.x), b1 = as_type<bfloat2>(raw.y);
                    const bfloat2 b2 = as_type<bfloat2>(raw.z), b3 = as_type<bfloat2>(raw.w);
                    dst4[0] = float4(float(b0.x), float(b0.y), float(b1.x), float(b1.y));
                    dst4[1] = float4(float(b2.x), float(b2.y), float(b3.x), float(b3.y));
                } else {
                    const ulong slab_off = (ulong(uint(phys_page)) * ulong(a.num_kv_planes) + ulong(a.kv_plane_idx)) * kNcKvQ8PlaneBytes;
                    const ulong d_off = slab_off + ulong(is_v) * 16384ULL + ulong(in_page) * 256ULL + ulong(lane) * 8ULL;
                    const uint grp = lane >> 3u; // 0..3 (8 lanes x 8 dims = 64 dims/group!)
                    const ulong sc_el = ulong(is_v) * 256ULL + ulong(in_page) * 4ULL + ulong(grp);
                    const float sc = float(((const device half*)(kv_pool_bytes + slab_off + kNcKvQ8ScaleOff))[sc_el]);
                    const uint2 raw = *(const device uint2*)(kv_pool_bytes + d_off);
                    dst4[0] = float4(as_type<char4>(raw.x)) * sc;
                    dst4[1] = float4(as_type<char4>(raw.y)) * sc;
                }
            } else {
                dst4[0] = float4(0.0f); dst4[1] = float4(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Block-level online softmax across the 4 cached KV vectors (cuts exp2 rescaling 4x!)
        float4 sw0 = float4(-INFINITY), sw1 = float4(-INFINITY);
        #pragma unroll
        for (uint tl = 0u; tl < 4u; ++tl) {
            if (p4[tl] >= 0) {
                const threadgroup float4* kp = (const threadgroup float4*)(k_smem + tl * 256u + lane * 8u);
                const float4 k_lo = kp[0], k_hi = kp[1];
                const float s0 = simd_sum(dot(q0.lo, k_lo) + dot(q0.hi, k_hi)) * scale_log2e;
                const float s1 = simd_sum(dot(q1.lo, k_lo) + dot(q1.hi, k_hi)) * scale_log2e;
                if (tl == 0u) { sw0.x = s0; sw1.x = s1; }
                else if (tl == 1u) { sw0.y = s0; sw1.y = s1; }
                else if (tl == 2u) { sw0.z = s0; sw1.z = s1; }
                else               { sw0.w = s0; sw1.w = s1; }
            }
        }
        auto blk_sm = [&](float4 sw, thread float& mv, thread float& lv, thread float4& ol, thread float4& oh) -> float4 {
            const float mb = fmax(fmax(sw.x, sw.y), fmax(sw.z, sw.w));
            if (mb == -INFINITY) return float4(0.0f);
            const float mn = fmax(mv, mb);
            if (mv != -INFINITY) {
                const float alpha = exp2(mv - mn);
                lv *= alpha; ol *= alpha; oh *= alpha;
            }
            mv = mn;
            const float p0 = (sw.x != -INFINITY) ? exp2(sw.x - mn) : 0.0f;
            const float p1 = (sw.y != -INFINITY) ? exp2(sw.y - mn) : 0.0f;
            const float p2 = (sw.z != -INFINITY) ? exp2(sw.z - mn) : 0.0f;
            const float p3 = (sw.w != -INFINITY) ? exp2(sw.w - mn) : 0.0f;
            lv += (p0 + p1) + (p2 + p3);
            return float4(p0, p1, p2, p3);
        };
        const float4 w0 = blk_sm(sw0, m0, l0, o0_lo, o0_hi);
        const float4 w1 = blk_sm(sw1, m1, l1, o1_lo, o1_hi);

        #pragma unroll
        for (uint tl = 0u; tl < 4u; ++tl) {
            if (p4[tl] >= 0) {
                const float wt0 = (tl == 0u) ? w0.x : ((tl == 1u) ? w0.y : ((tl == 2u) ? w0.z : w0.w));
                const float wt1 = (tl == 0u) ? w1.x : ((tl == 1u) ? w1.y : ((tl == 2u) ? w1.z : w1.w));
                if (wt0 != 0.0f || wt1 != 0.0f) {
                    const threadgroup float4* vp = (const threadgroup float4*)(v_smem + tl * 256u + lane * 8u);
                    const float4 v_lo = vp[0], v_hi = vp[1];
                    o0_lo = fma(wt0, v_lo, o0_lo); o0_hi = fma(wt0, v_hi, o0_hi);
                    o1_lo = fma(wt1, v_lo, o1_lo); o1_hi = fma(wt1, v_hi, o1_hi);
                }
            }
        }
        if (ib + 4u < i_end) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto emit_head = [&](uint hq, float mv, float lv, float4 o_lo, float4 o_hi) {
        if (a.num_splits <= 1u) {
            const float inv_l = (lv > 0.0f) ? (1.0f / lv) : 0.0f;
            const uint4 pk = nc_pack8_bf16(o_lo * inv_l, o_hi * inv_l);
            device uint4* dst4 = (device uint4*)(attn_out + ulong(m) * 4096ULL + ulong(hq) * 256ULL);
            if (a.out_rht_seed == 0u) {
                dst4[lane] = pk;
            } else {
                dst4[lane] = nc_fwht128_u4(pk, a.out_rht_seed, hq * 256u + lane * 8u, lane & 15u);
            }
        } else {
            const ulong ml_idx = (ulong(m) * 16ULL + ulong(hq)) * ulong(a.num_splits) + ulong(split_id);
            device float4* po4 = (device float4*)(partial_o + ml_idx * 256ULL + ulong(lane) * 8ULL);
            po4[0] = o_lo;
            po4[1] = o_hi;
            if (lane == 0u) partial_ml[ml_idx] = float2(mv, lv);
        }
    };
    emit_head(hq0, m0, l0, o0_lo, o0_hi);
    emit_head(hq1, m1, l1, o1_lo, o1_hi);
}

// Grid: (num_splits, M, 1), TG: (256, 1, 1), TG-SRAM: 8,192 B
kernel void nc_dsa_sparse_mqa_decode_bf16(
    const device bfloat* Q_in [[buffer(0)]],
    const device uchar* kv_pool [[buffer(1)]],
    const device int* pos_table [[buffer(2)]],
    const device int* slot_table [[buffer(3)]],
    const device int* page_table [[buffer(4)]],
    const device int* topk_indices [[buffer(5)]],
    device float* partial_o [[buffer(6)]],
    device float2* partial_ml [[buffer(7)]],
    device bfloat* attn_out [[buffer(8)]],
    constant NcDsaAttnArgs& a [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float k_smem[4 * 256];
    threadgroup float v_smem[4 * 256];
    nc_dsa_sparse_mqa_decode_impl<false>(
        Q_in, kv_pool, pos_table, slot_table, page_table, topk_indices,
        partial_o, partial_ml, attn_out, a, k_smem, v_smem, tgid, sgid, lane);
}

kernel void nc_dsa_sparse_mqa_decode_q8(
    const device bfloat* Q_in [[buffer(0)]],
    const device uchar* kv_pool [[buffer(1)]],
    const device int* pos_table [[buffer(2)]],
    const device int* slot_table [[buffer(3)]],
    const device int* page_table [[buffer(4)]],
    const device int* topk_indices [[buffer(5)]],
    device float* partial_o [[buffer(6)]],
    device float2* partial_ml [[buffer(7)]],
    device bfloat* attn_out [[buffer(8)]],
    constant NcDsaAttnArgs& a [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float k_smem[4 * 256];
    threadgroup float v_smem[4 * 256];
    nc_dsa_sparse_mqa_decode_impl<true>(
        Q_in, kv_pool, pos_table, slot_table, page_table, topk_indices,
        partial_o, partial_ml, attn_out, a, k_smem, v_smem, tgid, sgid, lane);
}

// 5E.3 DSA Sparse-MQA Decode on 4-bit L=12 Trellis-KV (132 B/vec -> 1M ctx in 2.06 GiB!)
//      Operates directly in rotated FWHT-256 basis: 8 SGs decode 4 K + 4 V vectors in O(1) directly from paged cache,
//      ALL 16 Q heads share decoded K & V, ONE inverse FWHT-256 per head (+ optional 0-ULP fused RHT-128!)
// Grid: (num_splits, M, 1), TG: (256, 1, 1), TG-SRAM: 8,240 B (4 TGs/core!)
struct NcDsaTkvSmem {
    uint4 lut_u4[256u];  // 4,096 B (2048 fp16 LUT in 1-cycle TG-SRAM)
    half4 k4[4u][64u];   // 2,048 B
    half4 v4[4u][64u];   // 2,048 B
    float rms_k[4u];     //    16 B
    float rms_v[4u];     //    16 B
    int   pos[4u];       //    16 B
};                       // Total = 8,240 B

kernel void nc_dsa_sparse_mqa_decode_trellis4b(
    const device bfloat* Q_in [[buffer(0)]],
    const device uint* kv_pool [[buffer(1)]],      // [num_pages, num_kv_planes, 4224 u32]
    const device half* lut [[buffer(2)]],          // [2048] fp16 Trellis LUT
    const device int* pos_table [[buffer(3)]],
    const device int* slot_table [[buffer(4)]],
    const device int* page_table [[buffer(5)]],
    const device int* topk_indices [[buffer(6)]],
    device float* partial_o [[buffer(7)]],         // [M, 16, num_splits, 256] FP32 (rotated!)
    device float2* partial_ml [[buffer(8)]],       // [M, 16, num_splits] float2
    device bfloat* attn_out [[buffer(9)]],         // [M, 4096] BF16
    constant NcDsaAttnArgs& a [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint split_id = tgid.x;
    const uint m = tgid.y;
    if (split_id >= a.num_splits || m >= a.M) return;

    threadgroup NcDsaTkvSmem sm;
    sm.lut_u4[tid] = ((const device uint4*)lut)[tid];
    const threadgroup half* tg_lut = (const threadgroup half*)sm.lut_u4;

    const int q_pos_i = pos_table[m];
    const uint q_pos = (q_pos_i < 0) ? 0u : uint(q_pos_i);
    const uint slot = (a.use_slot_table != 0u) ? uint(slot_table[m]) : a.fixed_slot_id;
    const device int* pt = page_table + ulong(slot) * ulong(a.max_pages);

    const uint hq0 = sgid * 2u;
    const uint hq1 = hq0 + 1u;
    const device bfloat* q_base = Q_in + ulong(m) * ulong(a.q_stride);
    NcTkvFloat8 q0f = nc_tkv_fwht256_fwd_sg(nc_tkv_load_bf16_8(q_base + ulong(hq0) * 256ULL, lane), lane);
    NcTkvFloat8 q1f = nc_tkv_fwht256_fwd_sg(nc_tkv_load_bf16_8(q_base + ulong(hq1) * 256ULL, lane), lane);
    const half4 q0_a = half4(q0f.lo * a.attn_scale), q0_b = half4(q0f.hi * a.attn_scale);
    const half4 q1_a = half4(q1f.lo * a.attn_scale), q1_b = half4(q1f.hi * a.attn_scale);

    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;
    float4 o0_lo = float4(0.0f), o0_hi = float4(0.0f);
    float4 o1_lo = float4(0.0f), o1_hi = float4(0.0f);

    const uint valid_len = (q_pos_i < 0) ? 0u : min(a.kv_len, q_pos + 1u);
    const uint total_items = (q_pos_i < 0) ? 0u : ((a.use_sparse != 0u) ? a.topk : valid_len);
    const uint i_start = (split_id * total_items) / a.num_splits;
    const uint i_end   = ((split_id + 1u) * total_items) / a.num_splits;
    const device int* topk_row = topk_indices + ulong(m) * ulong(a.topk_stride);
    threadgroup_barrier(mem_flags::mem_threadgroup); // Ensures tg_lut is ready!

    for (uint ib = i_start; ib < i_end; ib += 4u) {
        const uint cnt = min(4u, i_end - ib);
        int p4[4];
        int pg4[4];
        #pragma unroll
        for (uint tl = 0u; tl < 4u; ++tl) {
            int p = -1;
            int phys_page = -1;
            if (tl < cnt) {
                p = (a.use_sparse != 0u) ? topk_row[ib + tl] : int(ib + tl);
                if (p < 0 || uint(p) > q_pos || uint(p) >= a.kv_len) {
                    p = -1;
                } else {
                    const uint page_idx = uint(p) >> 6u;
                    phys_page = (page_idx < a.max_pages) ? pt[page_idx] : -1;
                    if (phys_page < 0) p = -1;
                }
            }
            p4[tl] = p;
            pg4[tl] = phys_page;
        }

        // Parallel 8-SG O(1) Trellis decode directly from paged cache (SG 0..3: K[0..3], SG 4..7: V[0..3])!
        {
            const uint is_v = sgid >> 2u;
            const uint tl   = sgid & 3u;
            const int p = p4[tl];
            if (p >= 0) {
                const uint up = uint(p);
                const int phys_page = pg4[tl];
                const uint in_page = up & 63u;
                const ulong src_off = (ulong(uint(phys_page)) * ulong(a.num_kv_planes) + ulong(a.kv_plane_idx)) * kNcKvTkvPlaneU32
                                    + ulong(is_v) * (64ULL * ulong(kNcTkvVecU32))
                                    + ulong(in_page) * ulong(kNcTkvVecU32);
                const device uint* src = kv_pool + src_off;
                const uint hdr = src[0];
                uint w_cur = src[1u + lane];
                const uint w_prev = simd_shuffle_up(w_cur, 1u);
                uint s = (lane == 0u)
                    ? ((hdr >> 16u) & 0x7Fu)
                    : ((((w_prev >> 24u) & 0x7u) << 4u) | (w_prev >> 28u));
                if (lane == 0u) {
                    const float rms = float(as_type<half>(ushort(hdr & 0xFFFFu)));
                    if (is_v != 0u) sm.rms_v[tl] = rms;
                    else            sm.rms_k[tl] = rms;
                }
                uint key;
                key = (s << 4u) | (w_cur & 0xFu); const half d0 = tg_lut[key]; s = key & 0x7Fu; w_cur >>= 4u;
                key = (s << 4u) | (w_cur & 0xFu); const half d1 = tg_lut[key]; s = key & 0x7Fu; w_cur >>= 4u;
                key = (s << 4u) | (w_cur & 0xFu); const half d2 = tg_lut[key]; s = key & 0x7Fu; w_cur >>= 4u;
                key = (s << 4u) | (w_cur & 0xFu); const half d3 = tg_lut[key]; s = key & 0x7Fu; w_cur >>= 4u;
                key = (s << 4u) | (w_cur & 0xFu); const half d4 = tg_lut[key]; s = key & 0x7Fu; w_cur >>= 4u;
                key = (s << 4u) | (w_cur & 0xFu); const half d5 = tg_lut[key]; s = key & 0x7Fu; w_cur >>= 4u;
                key = (s << 4u) | (w_cur & 0xFu); const half d6 = tg_lut[key]; s = key & 0x7Fu; w_cur >>= 4u;
                key = (s << 4u) | (w_cur & 0xFu); const half d7 = tg_lut[key];
                if (is_v != 0u) {
                    sm.v4[tl][lane * 2u]      = half4(d0, d1, d2, d3);
                    sm.v4[tl][lane * 2u + 1u] = half4(d4, d5, d6, d7);
                } else {
                    sm.k4[tl][lane * 2u]      = half4(d0, d1, d2, d3);
                    sm.k4[tl][lane * 2u + 1u] = half4(d4, d5, d6, d7);
                }
            } else {
                if (lane == 0u) {
                    if (is_v != 0u) sm.rms_v[tl] = 0.0f;
                    else            sm.rms_k[tl] = 0.0f;
                }
                if (is_v != 0u) {
                    sm.v4[tl][lane * 2u]      = half4(0.0h);
                    sm.v4[tl][lane * 2u + 1u] = half4(0.0h);
                } else {
                    sm.k4[tl][lane * 2u]      = half4(0.0h);
                    sm.k4[tl][lane * 2u + 1u] = half4(0.0h);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Score & block-level online softmax across all 4 tokens for BOTH Q heads in this SG!
        float4 sw0 = float4(-INFINITY), sw1 = float4(-INFINITY);
        #pragma unroll
        for (uint tl = 0u; tl < 4u; ++tl) {
            if (p4[tl] >= 0) {
                const float4 ka = float4(sm.k4[tl][lane * 2u]);
                const float4 kb = float4(sm.k4[tl][lane * 2u + 1u]);
                const float rk = sm.rms_k[tl];
                const float s0 = simd_sum(dot(float4(q0_a), ka) + dot(float4(q0_b), kb)) * rk;
                const float s1 = simd_sum(dot(float4(q1_a), ka) + dot(float4(q1_b), kb)) * rk;
                if (tl == 0u) { sw0.x = s0; sw1.x = s1; }
                else if (tl == 1u) { sw0.y = s0; sw1.y = s1; }
                else if (tl == 2u) { sw0.z = s0; sw1.z = s1; }
                else               { sw0.w = s0; sw1.w = s1; }
            }
        }

        const float4 rv = float4(
            select(0.0f, sm.rms_v[0], p4[0] >= 0),
            select(0.0f, sm.rms_v[1], p4[1] >= 0),
            select(0.0f, sm.rms_v[2], p4[2] >= 0),
            select(0.0f, sm.rms_v[3], p4[3] >= 0));
        auto blk_softmax = [&](float4 sw, thread float& mv, thread float& lv, thread float4& ol, thread float4& oh) -> float4 {
            const float mb = fmax(fmax(sw.x, sw.y), fmax(sw.z, sw.w));
            if (mb == -INFINITY) return float4(0.0f);
            const float mn = fmax(mv, mb);
            if (mv != -INFINITY) {
                const float alpha = exp(mv - mn);
                lv *= alpha; ol *= alpha; oh *= alpha;
            }
            mv = mn;
            const float p0 = (sw.x != -INFINITY) ? exp(sw.x - mn) : 0.0f;
            const float p1 = (sw.y != -INFINITY) ? exp(sw.y - mn) : 0.0f;
            const float p2 = (sw.z != -INFINITY) ? exp(sw.z - mn) : 0.0f;
            const float p3 = (sw.w != -INFINITY) ? exp(sw.w - mn) : 0.0f;
            lv += (p0 + p1) + (p2 + p3);
            return float4(p0, p1, p2, p3) * rv;
        };
        const float4 w0 = blk_softmax(sw0, m0, l0, o0_lo, o0_hi);
        const float4 w1 = blk_softmax(sw1, m1, l1, o1_lo, o1_hi);

        #pragma unroll
        for (uint tl = 0u; tl < 4u; ++tl) {
            if (p4[tl] >= 0) {
                const float wt0 = (tl == 0u) ? w0.x : ((tl == 1u) ? w0.y : ((tl == 2u) ? w0.z : w0.w));
                const float wt1 = (tl == 0u) ? w1.x : ((tl == 1u) ? w1.y : ((tl == 2u) ? w1.z : w1.w));
                if (wt0 != 0.0f || wt1 != 0.0f) {
                    const float4 va = float4(sm.v4[tl][lane * 2u]);
                    const float4 vb = float4(sm.v4[tl][lane * 2u + 1u]);
                    o0_lo = fma(wt0, va, o0_lo); o0_hi = fma(wt0, vb, o0_hi);
                    o1_lo = fma(wt1, va, o1_lo); o1_hi = fma(wt1, vb, o1_hi);
                }
            }
        }
        if (ib + 4u < i_end) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto emit_tkv = [&](uint hq, float mv, float lv, float4 o_lo, float4 o_hi) {
        if (a.num_splits <= 1u) {
            const float inv_l = (lv > 0.0f) ? (1.0f / lv) : 0.0f;
            NcTkvFloat8 of = nc_tkv_fwht256_inv_sg(NcTkvFloat8{o_lo * inv_l, o_hi * inv_l}, lane);
            const uint4 pk = nc_pack8_bf16(of.lo, of.hi);
            device uint4* dst4 = (device uint4*)(attn_out + ulong(m) * 4096ULL + ulong(hq) * 256ULL);
            if (a.out_rht_seed == 0u) dst4[lane] = pk;
            else                      dst4[lane] = nc_fwht128_u4(pk, a.out_rht_seed, hq * 256u + lane * 8u, lane & 15u);
        } else {
            const ulong ml_idx = (ulong(m) * 16ULL + ulong(hq)) * ulong(a.num_splits) + ulong(split_id);
            device float4* po4 = (device float4*)(partial_o + ml_idx * 256ULL + ulong(lane) * 8ULL);
            po4[0] = o_lo;
            po4[1] = o_hi;
            if (lane == 0u) partial_ml[ml_idx] = float2(mv, lv);
        }
    };
    emit_tkv(hq0, m0, l0, o0_lo, o0_hi);
    emit_tkv(hq1, m1, l1, o1_lo, o1_hi);
}

// 5E.4 Split-KV Reducers (BF16/Q8_0 & Trellis-KV 4b with ONE inv-FWHT-256/head + optional fused RHT-128!)
// Grid: (16, M, 1), TG: (128, 1, 1) (4 SGs), TG-SRAM: 4,128 B
struct NcDsaReduceSmem {
    float4 tg_o0[4][32]; // 2,048 B
    float4 tg_o1[4][32]; // 2,048 B
    float2 tg_ml[4];     //    32 B
};

template <bool APPLY_INV_FWHT, bool LOG2_BASE>
inline void nc_dsa_splitkv_reduce_impl(
    const device float* partial_o,
    const device float2* partial_ml,
    device bfloat* attn_out,
    constant NcDsaAttnArgs& a,
    threadgroup NcDsaReduceSmem& sm,
    uint2 tgid,
    uint sgid,
    uint lane
) {
    const uint hq = tgid.x;
    const uint m = tgid.y;
    if (hq >= 16u || m >= a.M) return;

    const ulong base_slot = (ulong(m) * 16ULL + ulong(hq)) * ulong(a.num_splits);
    float m_sg = -INFINITY;
    for (uint s = sgid; s < a.num_splits; s += 4u) {
        const float2 ml = partial_ml[base_slot + ulong(s)];
        if (ml.y > 0.0f && ml.x > m_sg) m_sg = ml.x;
    }

    float4 acc0 = float4(0.0f), acc1 = float4(0.0f);
    float l_sg = 0.0f;
    if (m_sg != -INFINITY) {
        for (uint s = sgid; s < a.num_splits; s += 4u) {
            const float2 ml = partial_ml[base_slot + ulong(s)];
            if (ml.y <= 0.0f) continue;
            const float w = LOG2_BASE ? exp2(ml.x - m_sg) : exp(ml.x - m_sg);
            l_sg = fma(w, ml.y, l_sg);
            const device float4* po4 = (const device float4*)(partial_o + (base_slot + ulong(s)) * 256ULL + ulong(lane) * 8ULL);
            acc0 = fma(w, po4[0], acc0);
            acc1 = fma(w, po4[1], acc1);
        }
    }
    sm.tg_o0[sgid][lane] = acc0;
    sm.tg_o1[sgid][lane] = acc1;
    if (lane == 0u) sm.tg_ml[sgid] = float2(m_sg, l_sg);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgid != 0u) return;

    float m_glob = -INFINITY;
    #pragma unroll
    for (uint g = 0u; g < 4u; ++g) {
        if (sm.tg_ml[g].y > 0.0f && sm.tg_ml[g].x > m_glob) m_glob = sm.tg_ml[g].x;
    }
    float4 tot0 = float4(0.0f), tot1 = float4(0.0f);
    float l_glob = 0.0f;
    if (m_glob != -INFINITY) {
        #pragma unroll
        for (uint g = 0u; g < 4u; ++g) {
            if (sm.tg_ml[g].y <= 0.0f) continue;
            const float w = LOG2_BASE ? exp2(sm.tg_ml[g].x - m_glob) : exp(sm.tg_ml[g].x - m_glob);
            l_glob = fma(w, sm.tg_ml[g].y, l_glob);
            tot0 = fma(w, sm.tg_o0[g][lane], tot0);
            tot1 = fma(w, sm.tg_o1[g][lane], tot1);
        }
    }
    const float inv_l = (l_glob > 0.0f) ? (1.0f / l_glob) : 0.0f;
    NcTkvFloat8 of{tot0 * inv_l, tot1 * inv_l};
    if constexpr (APPLY_INV_FWHT) {
        of = nc_tkv_fwht256_inv_sg(of, lane);
    }
    const uint4 pk = nc_pack8_bf16(of.lo, of.hi);
    device uint4* dst4 = (device uint4*)(attn_out + ulong(m) * 4096ULL + ulong(hq) * 256ULL);
    if (a.out_rht_seed == 0u) dst4[lane] = pk;
    else                      dst4[lane] = nc_fwht128_u4(pk, a.out_rht_seed, hq * 256u + lane * 8u, lane & 15u);
}

kernel void nc_dsa_splitkv_reduce(
    const device float* partial_o [[buffer(0)]],
    const device float2* partial_ml [[buffer(1)]],
    device bfloat* attn_out [[buffer(2)]],
    constant NcDsaAttnArgs& a [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup NcDsaReduceSmem sm;
    nc_dsa_splitkv_reduce_impl<false, true>(partial_o, partial_ml, attn_out, a, sm, tgid, sgid, lane);
}

kernel void nc_dsa_splitkv_reduce_trellis4b(
    const device float* partial_o [[buffer(0)]],
    const device float2* partial_ml [[buffer(1)]],
    device bfloat* attn_out [[buffer(2)]],
    constant NcDsaAttnArgs& a [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup NcDsaReduceSmem sm;
    nc_dsa_splitkv_reduce_impl<true, false>(partial_o, partial_ml, attn_out, a, sm, tgid, sgid, lane);
}

// 5E.5 Metal 4.1 NAX Flash-Attention Prefill for Dense Causal DSA (M >= 16, seq_len <= 2048)
//      BQ = 16, BK = 32, HD = 256 -> TG-SRAM = 27,776 B <= 32,768 B!
// Grid: ((M + 15) / 16, 16, 1), TG: (128, 1, 1) (4 SGs), TG-SRAM: 27,776 B
struct NcDsaFlashSmem {
    uint4  KV_u4[(32 * 256) / 8]; // 16,384 B
    uint4  Q_u4[(16 * 256) / 8];  //  8,192 B
    float  S_sm[16 * 32];         //  2,048 B
    bfloat P_sm[16 * 32];         //  1,024 B
    float  row_scale[16];         //     64 B
    float  row_l_sm[16];          //     64 B (Total = 27,776 B!)
};

template <bool KV_IS_Q8>
inline void nc_dsa_flash_prefill_impl(
    const device bfloat* Q_in,
    const device uchar* kv_pool_bytes,
    const device int* page_table,
    device bfloat* attn_out,
    constant NcDsaFlashArgs& a,
    threadgroup NcDsaFlashSmem& sm,
    uint2 tgid,
    uint tid,
    uint sgid,
    uint lane
) {
    constexpr int BQ = 16, BK = 32, HD = 256;
    const uint q0 = tgid.x * uint(BQ);
    const uint hq = tgid.y;
    if (q0 >= a.M || hq >= 16u) return;

    const uint q_cnt = min(uint(BQ), a.M - q0);
    const uint max_kv_len = a.past_len + q0 + q_cnt;
    const device int* pt = page_table + ulong(a.slot_id) * ulong(a.max_pages);
    const device bfloat* kv_bf16 = (const device bfloat*)kv_pool_bytes;

    // Load Q[q0..q0+15, hq, 0..255] into sm.Q_u4: 128 threads x 4 uint4s = 512 uint4s = 4,096 BF16 exact!
    for (uint idx = tid; idx < 512u; idx += 128u) {
        const uint ql = idx >> 5u;
        const uint u4 = idx & 31u;
        if (ql < q_cnt) {
            sm.Q_u4[idx] = *(const device uint4*)(Q_in + ulong(q0 + ql) * ulong(a.q_stride) + ulong(hq) * 256ULL + ulong(u4) * 8ULL);
        } else {
            sm.Q_u4[idx] = uint4(0u);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tQ ((threadgroup bfloat*)sm.Q_u4,  dextents<int32_t, 2>(HD, BQ));
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tKV((threadgroup bfloat*)sm.KV_u4, dextents<int32_t, 2>(HD, BK));
    tensor<threadgroup float,  dextents<int32_t, 2>, tensor_inline> tS (sm.S_sm,                      dextents<int32_t, 2>(BK, BQ));
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tP (sm.P_sm,                      dextents<int32_t, 2>(BK, BQ));

    constexpr auto desc_qk = matmul2d_descriptor(BQ, BK, HD, false, true,  false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_pv = matmul2d_descriptor(BQ, HD, BK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk, execution_simdgroups<4>> op_qk;
    matmul2d<desc_pv, execution_simdgroups<4>> op_pv;

    auto O_acc = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tKV), float>();
    #pragma unroll
    for (uint16_t i = 0; i < O_acc.get_capacity(); ++i) if (O_acc.is_valid_element(i)) O_acc[i] = 0.0f;

    float row_m[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    float row_l[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const float scale_log2e = a.attn_scale * kNcLog2E;

    for (uint k0 = 0u; k0 < max_kv_len; k0 += uint(BK)) {
        const uint k_cnt = min(uint(BK), max_kv_len - k0);
        const uint page_idx = k0 >> 6u;
        const int phys_page = (page_idx < a.max_pages) ? pt[page_idx] : -1;
        const uint in_page0 = k0 & 63u;

        // 1. Load K_tile[32, 256] into sm.KV_u4
        for (uint idx = tid; idx < 1024u; idx += 128u) {
            const uint kl = idx >> 5u;
            const uint u4 = idx & 31u;
            if (kl < k_cnt && phys_page >= 0) {
                if constexpr (!KV_IS_Q8) {
                    const ulong p_base = (ulong(uint(phys_page)) * ulong(a.num_kv_planes) + ulong(a.kv_plane_idx)) * kNcKvBf16PlaneEl;
                    sm.KV_u4[idx] = *(const device uint4*)(kv_bf16 + p_base + ulong(in_page0 + kl) * 256ULL + ulong(u4) * 8ULL);
                } else {
                    const ulong slab_off = (ulong(uint(phys_page)) * ulong(a.num_kv_planes) + ulong(a.kv_plane_idx)) * kNcKvQ8PlaneBytes;
                    const uint grp = u4 >> 3u;
                    const float sc = float(((const device half*)(kv_pool_bytes + slab_off + kNcKvQ8ScaleOff))[ulong(in_page0 + kl) * 4ULL + ulong(grp)]);
                    const uint2 raw = *(const device uint2*)(kv_pool_bytes + slab_off + ulong(in_page0 + kl) * 256ULL + ulong(u4) * 8ULL);
                    sm.KV_u4[idx] = nc_pack8_bf16(float4(as_type<char4>(raw.x)) * sc, float4(as_type<char4>(raw.y)) * sc);
                }
            } else {
                sm.KV_u4[idx] = uint4(0u);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. NAX S[16, 32] = Q[16, 256] @ K[32, 256]^T
        op_qk.run(tQ, tKV, tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Online softmax + load V_tile into sm.KV_u4
        #pragma unroll
        for (uint rr = 0u; rr < 4u; ++rr) {
            const uint r = sgid * 4u + rr;
            const uint q_glob = a.past_len + q0 + r;
            const uint k_glob = k0 + lane;
            const bool valid = (phys_page >= 0) && (r < q_cnt) && (lane < k_cnt) && (k_glob <= q_glob);
            const float s = valid ? (sm.S_sm[r * uint(BK) + lane] * scale_log2e) : -INFINITY;
            const float mt = simd_max(s);
            const float mo = row_m[rr];
            const float mn = fmax(mo, mt);
            const float alpha = (mo == -INFINITY) ? 0.0f : exp2(mo - mn);
            const float pv = (valid && mn != -INFINITY) ? exp2(s - mn) : 0.0f;
            const float lt = simd_sum(pv);
            sm.P_sm[r * uint(BK) + lane] = bfloat(pv);
            row_m[rr] = mn;
            row_l[rr] = fma(row_l[rr], alpha, lt);
            if (lane == 0u) sm.row_scale[r] = alpha;
        }

        for (uint idx = tid; idx < 1024u; idx += 128u) {
            const uint kl = idx >> 5u;
            const uint u4 = idx & 31u;
            if (kl < k_cnt && phys_page >= 0) {
                if constexpr (!KV_IS_Q8) {
                    const ulong p_base = (ulong(uint(phys_page)) * ulong(a.num_kv_planes) + ulong(a.kv_plane_idx)) * kNcKvBf16PlaneEl;
                    sm.KV_u4[idx] = *(const device uint4*)(kv_bf16 + p_base + 16384ULL + ulong(in_page0 + kl) * 256ULL + ulong(u4) * 8ULL);
                } else {
                    const ulong slab_off = (ulong(uint(phys_page)) * ulong(a.num_kv_planes) + ulong(a.kv_plane_idx)) * kNcKvQ8PlaneBytes;
                    const uint grp = u4 >> 3u;
                    const float sc = float(((const device half*)(kv_pool_bytes + slab_off + kNcKvQ8ScaleOff))[256ULL + ulong(in_page0 + kl) * 4ULL + ulong(grp)]);
                    const uint2 raw = *(const device uint2*)(kv_pool_bytes + slab_off + 16384ULL + ulong(in_page0 + kl) * 256ULL + ulong(u4) * 8ULL);
                    sm.KV_u4[idx] = nc_pack8_bf16(float4(as_type<char4>(raw.x)) * sc, float4(as_type<char4>(raw.y)) * sc);
                }
            } else {
                sm.KV_u4[idx] = uint4(0u);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4. Rescale O_acc & accumulate P[16, 32] @ V[32, 256]
        if (k0 > 0u) {
            #pragma unroll
            for (uint16_t i = 0; i < O_acc.get_capacity(); ++i) {
                if (O_acc.is_valid_element(i)) {
                    auto idx = O_acc.get_multidimensional_index(i);
                    O_acc[i] *= sm.row_scale[uint(idx[1])];
                }
            }
        }
        op_pv.run(tP, tKV, O_acc);
        if (k0 + uint(BK) < max_kv_len) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (lane == 0u) {
        #pragma unroll
        for (uint rr = 0u; rr < 4u; ++rr) sm.row_l_sm[sgid * 4u + rr] = row_l[rr];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (uint16_t i = 0; i < O_acc.get_capacity(); ++i) {
        if (O_acc.is_valid_element(i)) {
            auto idx = O_acc.get_multidimensional_index(i);
            const uint d = uint(idx[0]), ql = uint(idx[1]);
            if (ql < q_cnt && d < uint(HD)) {
                const float inv_l = (sm.row_l_sm[ql] > 0.0f) ? (1.0f / sm.row_l_sm[ql]) : 0.0f;
                attn_out[ulong(q0 + ql) * 4096ULL + ulong(hq) * 256ULL + ulong(d)] = bfloat(O_acc[i] * inv_l);
            }
        }
    }
}

kernel void nc_dsa_flash_prefill_bf16(
    const device bfloat* Q_in [[buffer(0)]], const device uchar* kv_pool [[buffer(1)]],
    const device int* page_table [[buffer(2)]], device bfloat* attn_out [[buffer(3)]],
    constant NcDsaFlashArgs& a [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint sgid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup NcDsaFlashSmem sm;
    nc_dsa_flash_prefill_impl<false>(Q_in, kv_pool, page_table, attn_out, a, sm, tgid, tid, sgid, lane);
}

kernel void nc_dsa_flash_prefill_q8(
    const device bfloat* Q_in [[buffer(0)]], const device uchar* kv_pool [[buffer(1)]],
    const device int* page_table [[buffer(2)]], device bfloat* attn_out [[buffer(3)]],
    constant NcDsaFlashArgs& a [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint sgid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup NcDsaFlashSmem sm;
    nc_dsa_flash_prefill_impl<true>(Q_in, kv_pool, page_table, attn_out, a, sm, tgid, tid, sgid, lane);
}

// ============================================================================
// SECTION 6: MTP & Pixtral 30L Vision Kernels
//   6A. `nc_mtp_concat_norm` ([mtp_norm_e(e) | mtp_norm_h(h)] -> [M, 6144] + optional RHT-128)
//   6B. `nc_pixtral_patch_im2col` (CHW [3, H, W] -> [gh*gw, 588] BF16 for NAX patch_conv)
//   6C. `nc_pixtral_rope2d` (interleaved complex 2D RoPE theta=10000 + head-major transpose!)
//   6D. `nc_pixtral_attn` (Metal 4.1 NAX bidirectional MHA, 16 heads, d=128, cu_seqlens)
//   6E. `nc_pixtral_swiglu` (`silu(gate) * up -> BF16`)
//   6F. `nc_pixtral_patch_merger_gather` (exact channel-major F.unfold [D=2048, 2, 2] -> [N_m, 8192]!)
//   6G. `nc_pixtral_gelu_tanh` (`GELU(approximate='tanh') -> BF16`)
// ============================================================================

struct NcMtpConcatArgs {
    uint M;
    uint dim;         // 3072 (each half -> output 6144)
    float eps;        // 1e-5f
    uint rht_seed;    // non-zero -> 0-ULP fused RHT-128 across full [6144]!
    uint write_plain; // 1 -> write plain [M, 6144]
    uint pad0;
    uint pad1;
    uint pad2;
};

struct NcPixtralIm2ColArgs {
    uint H;
    uint W;
    uint gh;
    uint gw;
    uint patch_size; // 14
    uint pad0;
    uint pad1;
    uint pad2;
};

struct NcPixtralRopeArgs {
    uint S;
    uint gh;
    uint gw;
    uint num_heads;     // 16
    uint head_dim;      // 128
    float theta;        // 10000.0f
    uint use_rc_tables; // 0 = grid row=s/gw, col=s%gw; 1 = explicit rows[s], cols[s]
    uint in_stride;     // 0 -> num_heads * head_dim (set 3*Dv=6144 for fused QKV!)
};

struct NcPixtralAttnArgs {
    uint total_S;
    uint num_heads;    // 16
    uint head_dim;     // 128
    uint num_segments;
    float scale;       // 1 / sqrt(128)
    uint pad0;
    uint pad1;
    uint pad2;
};

struct NcPixtralMergerArgs {
    uint gh;
    uint gw;
    uint D;          // 2048
    uint merge_size; // 2
};

// 6A. Fused MTP Concat-RMSNorm: [mtp_norm_e(e) | mtp_norm_h(h)] -> [M, 2*D] + optional 0-ULP RHT-128!
// Grid: (2, M, 1), TG: (128, 1, 1), TG-SRAM: 16 B
kernel void nc_mtp_concat_norm(
    const device bfloat* E_in [[buffer(0)]],       // [M, D=3072]
    const device bfloat* H_in [[buffer(1)]],       // [M, D=3072]
    const device bfloat* norm_e_w [[buffer(2)]],   // [D=3072]
    const device bfloat* norm_h_w [[buffer(3)]],   // [D=3072]
    device bfloat* out_cat [[buffer(4)]],          // [M, 2*D=6144]
    device bfloat* out_rht [[buffer(5)]],          // [M, 2*D=6144] (if rht_seed != 0)
    constant NcMtpConcatArgs& a [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint half_id = tgid.x; // 0 = E, 1 = H
    const uint m = tgid.y;
    if (half_id >= 2u || m >= a.M) return;

    const ulong D = ulong(a.dim);
    const device bfloat* x_ptr = ((half_id == 0u) ? E_in : H_in) + ulong(m) * D;
    const device bfloat* w_ptr = (half_id == 0u) ? norm_e_w : norm_h_w;
    const ulong col_off = ulong(half_id) * D;
    device bfloat* y_ptr = out_cat + ulong(m) * (2ULL * D) + col_off;
    device bfloat* yr_ptr = out_rht + ulong(m) * (2ULL * D) + col_off;
    const uint sub = lane & 15u;
    threadgroup float sg_sq[4];

    const uint nv = a.dim >> 3u;
    const device uint4* x4 = (const device uint4*)x_ptr;
    const device uint4* w4 = (const device uint4*)w_ptr;
    device uint4* y4 = (device uint4*)y_ptr;
    device uint4* yr4 = (device uint4*)yr_ptr;

    if (a.dim == 3072u) {
        const uint4 xc0 = x4[tid], xc1 = x4[tid + 128u], xc2 = x4[tid + 256u];
        const float sg_s = simd_sum((nc_sum_sq_u4(xc0) + nc_sum_sq_u4(xc1)) + nc_sum_sq_u4(xc2));
        if (lane == 0u) sg_sq[sgid] = sg_s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv = rsqrt(((sg_sq[0] + sg_sq[1]) + (sg_sq[2] + sg_sq[3])) * (1.0f / 3072.0f) + a.eps);
        const uint4 o0 = nc_rmsnorm_apply_u4(xc0, w4[tid],        inv);
        const uint4 o1 = nc_rmsnorm_apply_u4(xc1, w4[tid + 128u], inv);
        const uint4 o2 = nc_rmsnorm_apply_u4(xc2, w4[tid + 256u], inv);
        if (a.write_plain != 0u) { y4[tid] = o0; y4[tid + 128u] = o1; y4[tid + 256u] = o2; }
        if (a.rht_seed != 0u) {
            const uint k_off = half_id * 3072u;
            yr4[tid]        = nc_fwht128_u4(o0, a.rht_seed, k_off + tid * 8u,          sub);
            yr4[tid + 128u] = nc_fwht128_u4(o1, a.rht_seed, k_off + (tid + 128u) * 8u, sub);
            yr4[tid + 256u] = nc_fwht128_u4(o2, a.rht_seed, k_off + (tid + 256u) * 8u, sub);
        }
        return;
    }

    float sq = 0.0f;
    for (uint i = tid; i < nv; i += 128u) sq += nc_sum_sq_u4(x4[i]);
    const float sg_s = simd_sum(sq);
    if (lane == 0u) sg_sq[sgid] = sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = rsqrt(((sg_sq[0] + sg_sq[1]) + (sg_sq[2] + sg_sq[3])) / float(a.dim) + a.eps);
    const uint k_off = half_id * a.dim;
    for (uint base = 0u; base < nv; base += 128u) {
        const uint idx = base + tid;
        const bool in_b = (idx < nv);
        const uint4 ov = in_b ? nc_rmsnorm_apply_u4(x4[idx], w4[idx], inv) : uint4(0u);
        if (in_b && a.write_plain != 0u) y4[idx] = ov;
        if (a.rht_seed != 0u) {
            const uint4 rv = nc_fwht128_u4(ov, a.rht_seed, k_off + idx * 8u, sub);
            if (in_b) yr4[idx] = rv;
        }
    }
}

// 6B. Pixtral 14x14 Patch im2col: CHW [3, H, W] BF16 -> [gh*gw, 3*14*14 = 588] BF16 (feeds NAX patch_conv!)
// Grid: (gh * gw, 1, 1), TG: (256, 1, 1), TG-SRAM: 0 B
kernel void nc_pixtral_patch_im2col(
    const device bfloat* img_chw [[buffer(0)]],    // [3, H, W] BF16
    device bfloat* patches_out [[buffer(1)]],      // [gh*gw, 3*ps*ps] BF16
    constant NcPixtralIm2ColArgs& a [[buffer(2)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint n_patches = a.gh * a.gw;
    if (tgid >= n_patches) return;
    const uint ps = a.patch_size;
    const uint ps2 = ps * ps;
    const uint patch_dim = 3u * ps2;
    const uint pr = tgid / a.gw;
    const uint pc = tgid - pr * a.gw;
    const ulong hw = ulong(a.H) * ulong(a.W);
    device bfloat* dst = patches_out + ulong(tgid) * ulong(patch_dim);

    for (uint idx = tid; idx < patch_dim; idx += 256u) {
        const uint ch = idx / ps2;
        const uint rem = idx - ch * ps2;
        const uint py = rem / ps;
        const uint px = rem - py * ps;
        const uint iy = pr * ps + py;
        const uint ix = pc * ps + px;
        dst[idx] = img_chw[ulong(ch) * hw + ulong(iy) * ulong(a.W) + ulong(ix)];
    }
}

// 6C. Pixtral Exact 2D Interleaved-Complex RoPE (theta = 10000) + Head-Major Q, K, V Transpose!
//     Matches pixtral.py `precompute_freqs_cis_2d` & `_apply_rotary_emb_vit_real` bit-exact:
//       pairs p=0..31:  angle = row * theta^(-4*p / 128)         (even freqs[::2])
//       pairs p=32..63: angle = col * theta^(-(4*(p-32)+2) / 128) (odd  freqs[1::2])
//       interleaved pair (x[2*p], x[2*p+1]) -> (re*cos - im*sin, re*sin + im*cos)
//     Inputs Q_in, K_in, V_in: [S, num_heads * head_dim] BF16
//     Outputs Q_out, K_out, V_out: [num_heads, S, head_dim] BF16 (ready for NAX nc_pixtral_attn!)
// Grid: ((num_heads * (head_dim / 2) + 127) / 128, S, 1), TG: (128, 1, 1), TG-SRAM: 0 B
kernel void nc_pixtral_rope2d(
    const device bfloat* Q_in [[buffer(0)]],
    const device bfloat* K_in [[buffer(1)]],
    const device bfloat* V_in [[buffer(2)]],
    const device int* rows_tbl [[buffer(3)]],      // optional [S] when use_rc_tables != 0
    const device int* cols_tbl [[buffer(4)]],      // optional [S] when use_rc_tables != 0
    device bfloat* Q_out [[buffer(5)]],            // [num_heads, S, head_dim]
    device bfloat* K_out [[buffer(6)]],            // [num_heads, S, head_dim]
    device bfloat* V_out [[buffer(7)]],            // [num_heads, S, head_dim]
    constant NcPixtralRopeArgs& a [[buffer(8)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint half_d = a.head_dim >> 1u;
    const uint qtr_d  = half_d >> 1u;
    const uint total_pairs = a.num_heads * half_d;
    const uint pair_idx = gid.x;
    const uint s = gid.y;
    if (pair_idx >= total_pairs || s >= a.S) return;

    const uint h = pair_idx / half_d;
    const uint p = pair_idx - h * half_d; // 0..63
    const uint hidden = a.num_heads * a.head_dim;
    const uint in_stride = (a.in_stride != 0u) ? a.in_stride : hidden;

    const float row = (a.use_rc_tables != 0u) ? float(rows_tbl[s]) : float(s / a.gw);
    const float col = (a.use_rc_tables != 0u) ? float(cols_tbl[s]) : float(s - (s / a.gw) * a.gw);

    // Exact exponent matching torch.arange(0, dim, 2) / dim split into [::2] (h) and [1::2] (w)
    float angle;
    if (p < qtr_d) {
        const float exp_f = float(p * 4u) / float(a.head_dim);
        angle = row * pow(a.theta, -exp_f);
    } else {
        const float exp_f = float((p - qtr_d) * 4u + 2u) / float(a.head_dim);
        angle = col * pow(a.theta, -exp_f);
    }
    const float c = cos(angle);
    const float sn = sin(angle);

    const ulong in_off  = ulong(s) * ulong(in_stride) + ulong(h) * ulong(a.head_dim) + ulong(p) * 2ULL;
    const ulong out_off = (ulong(h) * ulong(a.S) + ulong(s)) * ulong(a.head_dim) + ulong(p) * 2ULL;

    const float q_re = float(Q_in[in_off + 0ULL]), q_im = float(Q_in[in_off + 1ULL]);
    const float k_re = float(K_in[in_off + 0ULL]), k_im = float(K_in[in_off + 1ULL]);

    Q_out[out_off + 0ULL] = bfloat(fma(q_re, c, -q_im * sn));
    Q_out[out_off + 1ULL] = bfloat(fma(q_re, sn, q_im * c));
    K_out[out_off + 0ULL] = bfloat(fma(k_re, c, -k_im * sn));
    K_out[out_off + 1ULL] = bfloat(fma(k_re, sn, k_im * c));
    V_out[out_off + 0ULL] = V_in[in_off + 0ULL];
    V_out[out_off + 1ULL] = V_in[in_off + 1ULL];
}

// 6D. Pixtral Bidirectional MHA (Metal 4.1 NAX Flash-Attention, 16 heads, d=128, cu_seqlens)
//     Disjoint-lifetime TG-SRAM union: 8,192 B exact (4 TGs/core on M5 Max!)
// Grid: (max_q_blocks, num_heads=16, num_segments), TG: (128, 1, 1) (4 SGs), TG-SRAM: 8,192 B
struct NcPixAttnPVSmem {
    bfloat P[32 * 64];
    float row_scale[32];
};

union NcPixAttnSmem {
    float S[32 * 64];
    NcPixAttnPVSmem pv;
    float row_l[32];
};

kernel void nc_pixtral_attn(
    device bfloat* Q [[buffer(0)]],                // [num_heads, total_S, 128]
    device bfloat* K [[buffer(1)]],                // [num_heads, total_S, 128]
    device bfloat* V [[buffer(2)]],                // [num_heads, total_S, 128]
    const device uint* CuSeqlens [[buffer(3)]],    // [num_segments + 1]
    device bfloat* Out [[buffer(4)]],              // [total_S, num_heads * 128]
    constant NcPixtralAttnArgs& a [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr int BQ = 32, BK = 64, HD = 128;
    const uint seg_idx = tgid.z;
    const uint head = tgid.y;
    if (seg_idx >= a.num_segments || head >= a.num_heads) return;

    const uint seg_start = CuSeqlens[seg_idx];
    const uint seg_end = CuSeqlens[seg_idx + 1u];
    const int seg_len = int(seg_end - seg_start);
    const int q0 = int(tgid.x) * BQ;
    if (q0 >= seg_len) return;

    const ulong head_base = (ulong(head) * ulong(a.total_S) + ulong(seg_start)) * ulong(HD);
    device bfloat* Q_seg = Q + head_base;
    device bfloat* K_seg = K + head_base;
    device bfloat* V_seg = V + head_base;

    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tQ(Q_seg, dextents<int32_t, 2>(HD, seg_len));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tK(K_seg, dextents<int32_t, 2>(HD, seg_len));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tV(V_seg, dextents<int32_t, 2>(HD, seg_len));

    threadgroup NcPixAttnSmem smem;
    threadgroup float* S_smem = smem.S;
    threadgroup bfloat* P_smem = smem.pv.P;

    float row_m_reg[8];
    float row_l_reg[8];
    #pragma unroll
    for (int rr = 0; rr < 8; ++rr) { row_m_reg[rr] = -INFINITY; row_l_reg[rr] = 0.0f; }

    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tS(S_smem, dextents<int32_t, 2>(BK, BQ));
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tP(P_smem, dextents<int32_t, 2>(BK, BQ));

    constexpr auto desc_qk = matmul2d_descriptor(BQ, BK, HD, false, true,  false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_pv = matmul2d_descriptor(BQ, HD, BK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk, execution_simdgroups<4>> op_qk;
    matmul2d<desc_pv, execution_simdgroups<4>> op_pv;

    auto mQ = tQ.slice(0, q0);
    auto mV0 = tV.slice(0, 0);
    auto O_acc = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(mV0), float>();
    #pragma unroll
    for (uint16_t i = 0; i < O_acc.get_capacity(); ++i) if (O_acc.is_valid_element(i)) O_acc[i] = 0.0f;

    const float scale_log2e = a.scale * kNcLog2E;

    for (int k0 = 0; k0 < seg_len; k0 += BK) {
        auto mK = tK.slice(0, k0);
        op_qk.run(mQ, mK, tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const int col0 = k0 + int(lane);
        const int col1 = col0 + 32;
        const bool v0 = (col0 < seg_len);
        const bool v1 = (col1 < seg_len);

        bfloat p_reg[8][2];
        float alpha_reg[8];
        #pragma unroll
        for (int rr = 0; rr < 8; ++rr) {
            const int r = int(sgid) * 8 + rr;
            const int base = r * BK;
            const float s0 = v0 ? (S_smem[base + int(lane)]      * scale_log2e) : -INFINITY;
            const float s1 = v1 ? (S_smem[base + int(lane) + 32] * scale_log2e) : -INFINITY;

            const float m_tile = simd_max(fmax(s0, s1));
            const float m_old = row_m_reg[rr];
            const float m_new = fmax(m_old, m_tile);
            const float alpha = (m_old == -INFINITY) ? 0.0f : exp2(m_old - m_new);
            const float p0 = v0 ? exp2(s0 - m_new) : 0.0f;
            const float p1 = v1 ? exp2(s1 - m_new) : 0.0f;
            const float l_tile = simd_sum(p0 + p1);

            p_reg[rr][0] = bfloat(p0);
            p_reg[rr][1] = bfloat(p1);
            alpha_reg[rr] = alpha;
            row_m_reg[rr] = m_new;
            row_l_reg[rr] = fma(row_l_reg[rr], alpha, l_tile);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (int rr = 0; rr < 8; ++rr) {
            const int r = int(sgid) * 8 + rr;
            const int base = r * BK;
            P_smem[base + int(lane)]      = p_reg[rr][0];
            P_smem[base + int(lane) + 32] = p_reg[rr][1];
            if (lane == 0u) smem.pv.row_scale[r] = alpha_reg[rr];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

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

    if (lane == 0u) {
        #pragma unroll
        for (int rr = 0; rr < 8; ++rr) smem.row_l[int(sgid) * 8 + rr] = row_l_reg[rr];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ulong hidden = ulong(a.num_heads) * ulong(HD);
    #pragma unroll
    for (uint16_t i = 0; i < O_acc.get_capacity(); ++i) {
        if (O_acc.is_valid_element(i)) {
            auto idx = O_acc.get_multidimensional_index(i);
            const int d = int(idx[0]), q_loc = int(idx[1]);
            const int q_seg = q0 + q_loc;
            if (q_seg < seg_len && d < HD) {
                const float inv_l = 1.0f / smem.row_l[q_loc];
                const ulong out_idx = ulong(seg_start + uint(q_seg)) * hidden + ulong(head) * ulong(HD) + ulong(d);
                Out[out_idx] = bfloat(O_acc[i] * inv_l);
            }
        }
    }
}

// 6E. Pixtral SwiGLU: out = bf16(silu(float(gate)) * float(up)) (supports fused [S, 2*dim] W13 via in_stride!)
// Grid: ((M * dim / 8 + 255) / 256, 1, 1), TG: (256, 1, 1)
kernel void nc_pixtral_swiglu(
    const device bfloat* Gate [[buffer(0)]],
    const device bfloat* Up [[buffer(1)]],
    device bfloat* Out [[buffer(2)]],
    constant NcElemArgs& a [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    const uint stride = (a.in_stride != 0u) ? a.in_stride : a.dim;
    const ulong total = ulong(a.M) * ulong(a.dim);
    if ((a.dim & 7u) == 0u && (stride & 7u) == 0u) {
        const ulong nv = total >> 3u;
        if (ulong(gid) >= nv) return;
        const ulong d8 = ulong(a.dim >> 3u);
        const ulong in_idx = (stride == a.dim)
            ? ulong(gid)
            : ((ulong(gid) / d8) * ulong(stride >> 3u) + (ulong(gid) % d8));
        const uint4 gv = ((const device uint4*)Gate)[in_idx];
        const uint4 uv = ((const device uint4*)Up)[in_idx];
        const bfloat2 g0 = as_type<bfloat2>(gv.x), g1 = as_type<bfloat2>(gv.y), g2 = as_type<bfloat2>(gv.z), g3 = as_type<bfloat2>(gv.w);
        const bfloat2 u0 = as_type<bfloat2>(uv.x), u1 = as_type<bfloat2>(uv.y), u2 = as_type<bfloat2>(uv.z), u3 = as_type<bfloat2>(uv.w);
        const float4 o0 = float4(nc_silu(float(g0.x)) * float(u0.x), nc_silu(float(g0.y)) * float(u0.y),
                                 nc_silu(float(g1.x)) * float(u1.x), nc_silu(float(g1.y)) * float(u1.y));
        const float4 o1 = float4(nc_silu(float(g2.x)) * float(u2.x), nc_silu(float(g2.y)) * float(u2.y),
                                 nc_silu(float(g3.x)) * float(u3.x), nc_silu(float(g3.y)) * float(u3.y));
        ((device uint4*)Out)[gid] = nc_pack8_bf16(o0, o1);
    } else {
        if (ulong(gid) >= total) return;
        const ulong s = ulong(gid) / ulong(a.dim);
        const ulong c = ulong(gid) - s * ulong(a.dim);
        const ulong in_idx = s * ulong(stride) + c;
        Out[gid] = bfloat(nc_silu(float(Gate[in_idx])) * float(Up[in_idx]));
    }
}

// 6F. Pixtral 2x2 PatchMerger Gather — EXACT channel-major F.unfold `[D=2048, 2, 2]` layout!
//     merged[mr*(gw/2) + mc, d*4 + dr*2 + dc] = feats[(mr*2 + dr)*gw + (mc*2 + dc), d]
//     Coalesced uint2 (4 contiguous BF16s = 8 B) store per (merged_tok, channel d)!
// Grid: ((D + 127) / 128, (gh/2) * (gw/2), 1), TG: (128, 1, 1), TG-SRAM: 0 B
kernel void nc_pixtral_patch_merger_gather(
    const device bfloat* feats [[buffer(0)]],      // [gh * gw, D] BF16
    device bfloat* merged_out [[buffer(1)]],       // [(gh/2)*(gw/2), D * 4] BF16
    constant NcPixtralMergerArgs& a [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint d = gid.x;
    const uint m_idx = gid.y;
    const uint mgw = a.gw / a.merge_size;
    const uint mgh = a.gh / a.merge_size;
    if (d >= a.D || m_idx >= mgh * mgw) return;

    const uint mr = m_idx / mgw;
    const uint mc = m_idx - mr * mgw;
    const ulong D = ulong(a.D);

    if (a.merge_size == 2u) {
        const ulong t00 = ulong(mr * 2u + 0u) * ulong(a.gw) + ulong(mc * 2u + 0u);
        const ulong t01 = t00 + 1ULL;
        const ulong t10 = ulong(mr * 2u + 1u) * ulong(a.gw) + ulong(mc * 2u + 0u);
        const ulong t11 = t10 + 1ULL;
        const bfloat v00 = feats[t00 * D + ulong(d)];
        const bfloat v01 = feats[t01 * D + ulong(d)];
        const bfloat v10 = feats[t10 * D + ulong(d)];
        const bfloat v11 = feats[t11 * D + ulong(d)];
        *(device uint2*)(merged_out + (ulong(m_idx) * D + ulong(d)) * 4ULL) = uint2(
            as_type<uint>(bfloat2(v00, v01)),
            as_type<uint>(bfloat2(v10, v11))
        );
    } else {
        const uint m2 = a.merge_size * a.merge_size;
        device bfloat* dst = merged_out + (ulong(m_idx) * D + ulong(d)) * ulong(m2);
        for (uint dr = 0u; dr < a.merge_size; ++dr) {
            for (uint dc = 0u; dc < a.merge_size; ++dc) {
                const ulong tok = ulong(mr * a.merge_size + dr) * ulong(a.gw) + ulong(mc * a.merge_size + dc);
                dst[dr * a.merge_size + dc] = feats[tok * D + ulong(d)];
            }
        }
    }
}

// 6G. Pixtral GELU(approximate='tanh'): out = bf16(0.5*x*(1 + tanh(sqrt(2/pi)*(x + 0.044715*x^3))))
// Grid: ((M * dim / 8 + 255) / 256, 1, 1), TG: (256, 1, 1)
kernel void nc_pixtral_gelu_tanh(
    const device bfloat* X [[buffer(0)]],
    device bfloat* Y [[buffer(1)]],
    constant NcElemArgs& a [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    const ulong total = ulong(a.M) * ulong(a.dim);
    if ((a.dim & 7u) == 0u) {
        const ulong nv = total >> 3u;
        if (ulong(gid) >= nv) return;
        const uint4 xv = ((const device uint4*)X)[gid];
        const bfloat2 b0 = as_type<bfloat2>(xv.x), b1 = as_type<bfloat2>(xv.y);
        const bfloat2 b2 = as_type<bfloat2>(xv.z), b3 = as_type<bfloat2>(xv.w);
        const float4 o0 = float4(nc_gelu_tanh(float(b0.x)), nc_gelu_tanh(float(b0.y)),
                                 nc_gelu_tanh(float(b1.x)), nc_gelu_tanh(float(b1.y)));
        const float4 o1 = float4(nc_gelu_tanh(float(b2.x)), nc_gelu_tanh(float(b2.y)),
                                 nc_gelu_tanh(float(b3.x)), nc_gelu_tanh(float(b3.y)));
        ((device uint4*)Y)[gid] = nc_pack8_bf16(o0, o1);
    } else {
        if (ulong(gid) >= total) return;
        Y[gid] = bfloat(nc_gelu_tanh(float(X[gid])));
    }
}
