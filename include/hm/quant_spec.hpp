#pragma once

#include "hm/types.hpp"

#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace hm {

// Bit-exact Affine g=64 quantization matching eval_m5max_candidates.py:
//   bias  = float(bf16(min(w)))
//   scale = float(bf16(max(max(w) - min(w), 0) / qmax))
//   q     = scale > 0 ? clamp(nearbyintf((w - bias) / scale), 0, qmax) : 0
//
// Group packing layouts (kGroupSize = 64 weights per group):
//
// 1) AFFINE8_G64 (64 B data + 4 B scale_bias):
//    q_out[0..63] = uint8_t(q[0..63])   (4 x uint4 coalesced loads)
//
// 2) AFFINE6_G64 (48 B data + 4 B scale_bias, lo4+hi2 split — zero word-boundary straddling):
//    q_out[0..31]  (lo4, 2 x uint4): byte j holds (q[2j] & 0xF) | ((q[2j+1] & 0xF) << 4)
//    q_out[32..47] (hi2, 1 x uint4): byte j holds
//       ((q[4j+0] >> 4) & 3)      | (((q[4j+1] >> 4) & 3) << 2) |
//       (((q[4j+2] >> 4) & 3) << 4) | (((q[4j+3] >> 4) & 3) << 6)
//
// On Metal 4.1 GPU:
//   uint4 lo0 = q_u4[0], lo1 = q_u4[1], hi = q_u4[2];
//   8 weights at word k (0..7): lo_word = lo[k], hi_half = (hi[k>>1] >> ((k&1)*16)) & 0xFFFF.

inline void quantize_affine8_group(
    const bf16_t* src64,
    uint8_t* dst64,
    AffineScaleBias* sb_out
) noexcept {
    float vals[64];
    float w_min = bf16_to_float(src64[0]);
    float w_max = w_min;
    vals[0] = w_min;
    for (int i = 1; i < 64; ++i) {
        float v = bf16_to_float(src64[i]);
        vals[i] = v;
        if (v < w_min) w_min = v;
        if (v > w_max) w_max = v;
    }

    bf16_t bias_bf = float_to_bf16_rne(w_min);
    float bias = bf16_to_float(bias_bf);
    float range = w_max - w_min;
    if (range < 0.0f) range = 0.0f;
    bf16_t scale_bf = float_to_bf16_rne(range / 255.0f);
    float scale = bf16_to_float(scale_bf);

    sb_out->scale = scale_bf;
    sb_out->bias = bias_bf;

    if (scale > 0.0f) {
        for (int i = 0; i < 64; ++i) {
            float qf = std::nearbyintf((vals[i] - bias) / scale);
            if (qf < 0.0f) qf = 0.0f;
            if (qf > 255.0f) qf = 255.0f;
            dst64[i] = static_cast<uint8_t>(static_cast<int>(qf));
        }
    } else {
        std::memset(dst64, 0, 64);
    }
}

inline void dequantize_affine8_group(
    const uint8_t* src64,
    AffineScaleBias sb,
    bf16_t* dst64
) noexcept {
    float scale = bf16_to_float(sb.scale);
    float bias = bf16_to_float(sb.bias);
    for (int i = 0; i < 64; ++i) {
        float v = static_cast<float>(src64[i]) * scale + bias;
        dst64[i] = float_to_bf16_rne(v);
    }
}

inline void pack_affine6_group(const uint8_t q[64], uint8_t dst48[48]) noexcept {
    uint8_t* lo4 = dst48;
    uint8_t* hi2 = dst48 + 32;
    for (int j = 0; j < 32; ++j) {
        uint8_t a = q[2 * j] & 0x0Fu;
        uint8_t b = q[2 * j + 1] & 0x0Fu;
        lo4[j] = static_cast<uint8_t>(a | (b << 4));
    }
    for (int j = 0; j < 16; ++j) {
        uint8_t h0 = (q[4 * j + 0] >> 4) & 0x03u;
        uint8_t h1 = (q[4 * j + 1] >> 4) & 0x03u;
        uint8_t h2 = (q[4 * j + 2] >> 4) & 0x03u;
        uint8_t h3 = (q[4 * j + 3] >> 4) & 0x03u;
        hi2[j] = static_cast<uint8_t>(h0 | (h1 << 2) | (h2 << 4) | (h3 << 6));
    }
}

inline void unpack_affine6_group(const uint8_t src48[48], uint8_t q_out[64]) noexcept {
    const uint8_t* lo4 = src48;
    const uint8_t* hi2 = src48 + 32;
    for (int i = 0; i < 64; ++i) {
        uint8_t lo = (lo4[i >> 1] >> ((i & 1) * 4)) & 0x0Fu;
        uint8_t hi = (hi2[i >> 2] >> ((i & 3) * 2)) & 0x03u;
        q_out[i] = static_cast<uint8_t>(lo | (hi << 4));
    }
}

inline void quantize_affine6_group(
    const bf16_t* src64,
    uint8_t* dst48,
    AffineScaleBias* sb_out
) noexcept {
    float vals[64];
    float w_min = bf16_to_float(src64[0]);
    float w_max = w_min;
    vals[0] = w_min;
    for (int i = 1; i < 64; ++i) {
        float v = bf16_to_float(src64[i]);
        vals[i] = v;
        if (v < w_min) w_min = v;
        if (v > w_max) w_max = v;
    }

    bf16_t bias_bf = float_to_bf16_rne(w_min);
    float bias = bf16_to_float(bias_bf);
    float range = w_max - w_min;
    if (range < 0.0f) range = 0.0f;
    bf16_t scale_bf = float_to_bf16_rne(range / 63.0f);
    float scale = bf16_to_float(scale_bf);

    sb_out->scale = scale_bf;
    sb_out->bias = bias_bf;

    uint8_t q[64];
    if (scale > 0.0f) {
        for (int i = 0; i < 64; ++i) {
            float qf = std::nearbyintf((vals[i] - bias) / scale);
            if (qf < 0.0f) qf = 0.0f;
            if (qf > 63.0f) qf = 63.0f;
            q[i] = static_cast<uint8_t>(static_cast<int>(qf));
        }
    } else {
        std::memset(q, 0, sizeof(q));
    }
    pack_affine6_group(q, dst48);
}

inline void dequantize_affine6_group(
    const uint8_t* src48,
    AffineScaleBias sb,
    bf16_t* dst64
) noexcept {
    uint8_t q[64];
    unpack_affine6_group(src48, q);
    float scale = bf16_to_float(sb.scale);
    float bias = bf16_to_float(sb.bias);
    for (int i = 0; i < 64; ++i) {
        float v = static_cast<float>(q[i]) * scale + bias;
        dst64[i] = float_to_bf16_rne(v);
    }
}

// Quantize a contiguous row-major matrix of `rows * cols` BF16 values (cols % 64 == 0)
inline void quantize_rows_affine6(
    const bf16_t* src,
    size_t rows,
    size_t cols,
    uint8_t* dst_q,
    AffineScaleBias* dst_sb
) noexcept {
    const size_t groups_per_row = cols / kGroupSize;
    for (size_t r = 0; r < rows; ++r) {
        const bf16_t* row_src = src + r * cols;
        uint8_t* row_q = dst_q + r * groups_per_row * kAffine6GroupBytes;
        AffineScaleBias* row_sb = dst_sb + r * groups_per_row;
        for (size_t g = 0; g < groups_per_row; ++g) {
            quantize_affine6_group(row_src + g * kGroupSize, row_q + g * kAffine6GroupBytes, row_sb + g);
        }
    }
}

inline void quantize_rows_affine8(
    const bf16_t* src,
    size_t rows,
    size_t cols,
    uint8_t* dst_q,
    AffineScaleBias* dst_sb
) noexcept {
    const size_t groups_per_row = cols / kGroupSize;
    for (size_t r = 0; r < rows; ++r) {
        const bf16_t* row_src = src + r * cols;
        uint8_t* row_q = dst_q + r * groups_per_row * kAffine8GroupBytes;
        AffineScaleBias* row_sb = dst_sb + r * groups_per_row;
        for (size_t g = 0; g < groups_per_row; ++g) {
            quantize_affine8_group(row_src + g * kGroupSize, row_q + g * kAffine8GroupBytes, row_sb + g);
        }
    }
}

// ---------------------------------------------------------------------------
// HMQ v2 Progressive MSB-First Group Packing (0-ULP lossless full + 4-bit lite)
// ---------------------------------------------------------------------------
// 3) AFFINE6_PROG_G64:
//    W_base  (32 B = 2 x uint4, weights_base.hmq):  hi4[i] = (q[i] >> 2) & 0xF
//      byte j (0..31) = hi4[2*j] | (hi4[2*j+1] << 4)
//    W_delta (16 B = 1 x uint4, weights_delta.hmq): lo2[i] = q[i] & 0x3
//      byte j (0..15) = lo2[4*j+0] | (lo2[4*j+1]<<2) | (lo2[4*j+2]<<4) | (lo2[4*j+3]<<6)
//    Lite dequant (reads ONLY W_base + W_sb):
//      w_lite = hi4 * (4.0f * scale) + (bias + 1.5f * scale)
//    Full dequant (reads W_base + W_delta + W_sb, 0-ULP bit-exact with AFFINE6_G64):
//      w_full = ((hi4 << 2) | lo2) * scale + bias
//
// 4) AFFINE8_PROG_G64:
//    W_base  (32 B = 2 x uint4, weights_base.hmq):  hi4[i] = (q[i] >> 4) & 0xF
//      byte j (0..31) = hi4[2*j] | (hi4[2*j+1] << 4)
//    W_delta (32 B = 2 x uint4, weights_delta.hmq): lo4[i] = q[i] & 0xF
//      byte j (0..31) = lo4[2*j] | (lo4[2*j+1] << 4)
//    Lite dequant (reads ONLY W_base + W_sb):
//      w_lite = hi4 * (16.0f * scale) + (bias + 7.5f * scale)
//    Full dequant (reads W_base + W_delta + W_sb, 0-ULP bit-exact with AFFINE8_G64):
//      w_full = ((hi4 << 4) | lo4) * scale + bias

inline void pack_affine6_prog_group(
    const uint8_t q[64],
    uint8_t dst_base32[32],
    uint8_t dst_delta16[16]
) noexcept {
    for (int j = 0; j < 32; ++j) {
        uint8_t a = (q[2 * j] >> 2) & 0x0Fu;
        uint8_t b = (q[2 * j + 1] >> 2) & 0x0Fu;
        dst_base32[j] = static_cast<uint8_t>(a | (b << 4));
    }
    for (int j = 0; j < 16; ++j) {
        uint8_t l0 = q[4 * j + 0] & 0x03u;
        uint8_t l1 = q[4 * j + 1] & 0x03u;
        uint8_t l2 = q[4 * j + 2] & 0x03u;
        uint8_t l3 = q[4 * j + 3] & 0x03u;
        dst_delta16[j] = static_cast<uint8_t>(l0 | (l1 << 2) | (l2 << 4) | (l3 << 6));
    }
}

inline void unpack_affine6_prog_group(
    const uint8_t src_base32[32],
    const uint8_t src_delta16[16],
    uint8_t q_out[64]
) noexcept {
    for (int i = 0; i < 64; ++i) {
        uint8_t hi4 = (src_base32[i >> 1] >> ((i & 1) * 4)) & 0x0Fu;
        uint8_t lo2 = (src_delta16[i >> 2] >> ((i & 3) * 2)) & 0x03u;
        q_out[i] = static_cast<uint8_t>((hi4 << 2) | lo2);
    }
}

inline void repack_affine6_v1_to_prog_group(
    const uint8_t src_v1_48[48],
    uint8_t dst_base32[32],
    uint8_t dst_delta16[16]
) noexcept {
    uint8_t q[64];
    unpack_affine6_group(src_v1_48, q);
    pack_affine6_prog_group(q, dst_base32, dst_delta16);
}

inline void dequantize_affine6_prog_full(
    const uint8_t src_base32[32],
    const uint8_t src_delta16[16],
    AffineScaleBias sb,
    bf16_t* dst64
) noexcept {
    uint8_t q[64];
    unpack_affine6_prog_group(src_base32, src_delta16, q);
    const float scale = bf16_to_float(sb.scale);
    const float bias = bf16_to_float(sb.bias);
    for (int i = 0; i < 64; ++i) {
        dst64[i] = float_to_bf16_rne(static_cast<float>(q[i]) * scale + bias);
    }
}

inline void dequantize_affine6_prog_lite(
    const uint8_t src_base32[32],
    AffineScaleBias sb,
    bf16_t* dst64
) noexcept {
    const float scale = bf16_to_float(sb.scale);
    const float bias = bf16_to_float(sb.bias);
    const float s_eff = 4.0f * scale;
    const float b_eff = bias + 1.5f * scale;
    for (int i = 0; i < 64; ++i) {
        uint8_t hi4 = (src_base32[i >> 1] >> ((i & 1) * 4)) & 0x0Fu;
        dst64[i] = float_to_bf16_rne(static_cast<float>(hi4) * s_eff + b_eff);
    }
}

inline void pack_affine8_prog_group(
    const uint8_t q[64],
    uint8_t dst_base32[32],
    uint8_t dst_delta32[32]
) noexcept {
    for (int j = 0; j < 32; ++j) {
        uint8_t h0 = (q[2 * j] >> 4) & 0x0Fu;
        uint8_t h1 = (q[2 * j + 1] >> 4) & 0x0Fu;
        uint8_t l0 = q[2 * j] & 0x0Fu;
        uint8_t l1 = q[2 * j + 1] & 0x0Fu;
        dst_base32[j] = static_cast<uint8_t>(h0 | (h1 << 4));
        dst_delta32[j] = static_cast<uint8_t>(l0 | (l1 << 4));
    }
}

inline void unpack_affine8_prog_group(
    const uint8_t src_base32[32],
    const uint8_t src_delta32[32],
    uint8_t q_out[64]
) noexcept {
    for (int i = 0; i < 64; ++i) {
        uint8_t hi4 = (src_base32[i >> 1] >> ((i & 1) * 4)) & 0x0Fu;
        uint8_t lo4 = (src_delta32[i >> 1] >> ((i & 1) * 4)) & 0x0Fu;
        q_out[i] = static_cast<uint8_t>((hi4 << 4) | lo4);
    }
}

inline void repack_affine8_v1_to_prog_group(
    const uint8_t src_v1_64[64],
    uint8_t dst_base32[32],
    uint8_t dst_delta32[32]
) noexcept {
    pack_affine8_prog_group(src_v1_64, dst_base32, dst_delta32);
}

inline void dequantize_affine8_prog_full(
    const uint8_t src_base32[32],
    const uint8_t src_delta32[32],
    AffineScaleBias sb,
    bf16_t* dst64
) noexcept {
    uint8_t q[64];
    unpack_affine8_prog_group(src_base32, src_delta32, q);
    const float scale = bf16_to_float(sb.scale);
    const float bias = bf16_to_float(sb.bias);
    for (int i = 0; i < 64; ++i) {
        dst64[i] = float_to_bf16_rne(static_cast<float>(q[i]) * scale + bias);
    }
}

inline void dequantize_affine8_prog_lite(
    const uint8_t src_base32[32],
    AffineScaleBias sb,
    bf16_t* dst64
) noexcept {
    const float scale = bf16_to_float(sb.scale);
    const float bias = bf16_to_float(sb.bias);
    const float s_eff = 16.0f * scale;
    const float b_eff = bias + 7.5f * scale;
    for (int i = 0; i < 64; ++i) {
        uint8_t hi4 = (src_base32[i >> 1] >> ((i & 1) * 4)) & 0x0Fu;
        dst64[i] = float_to_bf16_rne(static_cast<float>(hi4) * s_eff + b_eff);
    }
}

// Native 4-bit MLX-compatible AFFINE4_G64 dequantization:
//   src32[j] = q[2*j] | (q[2*j+1] << 4)  (identical to little-endian MLX U32 LSB-first nibble packing!)
//   w[i] = float(q[i]) * scale + bias    (scale may be negative in AWQ/MSE-quantized Edge0 checkpoints!)
inline void dequantize_affine4_group(
    const uint8_t src32[32],
    AffineScaleBias sb,
    bf16_t* dst64
) noexcept {
    const float scale = bf16_to_float(sb.scale);
    const float bias = bf16_to_float(sb.bias);
    for (int i = 0; i < 64; ++i) {
        uint8_t q4 = (src32[i >> 1] >> ((i & 1) * 4)) & 0x0Fu;
        dst64[i] = float_to_bf16_rne(static_cast<float>(q4) * scale + bias);
    }
}

inline void dequantize_affine4_group_f32(
    const uint8_t src32[32],
    AffineScaleBias sb,
    float* dst64
) noexcept {
    const float scale = bf16_to_float(sb.scale);
    const float bias = bf16_to_float(sb.bias);
    for (int i = 0; i < 64; ++i) {
        uint8_t q4 = (src32[i >> 1] >> ((i & 1) * 4)) & 0x0Fu;
        dst64[i] = static_cast<float>(q4) * scale + bias;
    }
}

// IEEE-754 binary16 (FP16) -> float32 (exact for all normal, subnormal, inf, NaN)
inline float fp16_to_float(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t frac = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (frac == 0) {
            bits = sign;
        } else {
            uint32_t m = frac;
            int32_t e = -14;
            while ((m & 0x0400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (frac << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (frac << 13);
    }
    return std::bit_cast<float>(bits);
}

// ---------------------------------------------------------------------------
// Low-RAM 1D Hadamard-64 + Gaussian Lloyd-Max (3-bit & 2-bit) & 4-bit PLE
// ---------------------------------------------------------------------------

inline constexpr float kLm2Codebook[4] = {
    -1.510538f, -0.452865f, 0.452773f, 1.510458f
};
inline constexpr float kLm2Midpoints[3] = {
    -0.9817015f, -0.000046f, 0.9816155f
};

inline constexpr float kLm3Codebook[8] = {
    -2.152226f, -1.344201f, -0.756239f, -0.245214f,
     0.245163f,  0.756239f,  1.344201f,  2.152226f
};
inline constexpr float kLm3Midpoints[7] = {
    -1.7482135f, -1.050220f, -0.5007265f, -0.0000255f,
     0.500701f,   1.050220f,  1.7482135f
};

// Deterministic per-column +-1 sign matching Metal GPU kernel `hm_rht_sign` bit-for-bit.
inline float rht_sign(uint32_t seed, uint32_t k) noexcept {
    uint32_t h = (seed ^ (k * 0x9E3779B9u)) * 0x85EBCA6Bu;
    h = (h ^ (h >> 13u)) * 0xC2B2AE35u;
    return ((h ^ (h >> 16u)) & 1u) ? 1.0f : -1.0f;
}

// Deterministic per-layer RHT seed for Qwen4 routed MoE experts.
inline uint32_t rht_seed_for_layer(uint32_t layer_idx) noexcept {
    return 10007u + layer_idx * 97u;
}

// Exact normalized 64-point Fast Walsh-Hadamard Transform (orthogonal & symmetric: H_64^2 = I).
inline void fwht64_inplace(float v[64]) noexcept {
    for (int len = 1; len < 64; len <<= 1) {
        for (int i = 0; i < 64; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                const float a = v[i + j];
                const float b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    for (int i = 0; i < 64; ++i) {
        v[i] *= 0.125f; // 1 / sqrt(64)
    }
}

// Pack 64 x 2-bit indices into 16 B (4 x uint32; word p holds 16 weights for lane_in_grp p).
inline void pack_rht_lm2_group(const uint8_t idx[64], uint8_t dst16[16]) noexcept {
    uint32_t words[4] = {0u, 0u, 0u, 0u};
    for (int p = 0; p < 4; ++p) {
        uint32_t w = 0u;
        for (int i = 0; i < 16; ++i) {
            w |= (static_cast<uint32_t>(idx[p * 16 + i] & 0x3u) << (2 * i));
        }
        words[p] = w;
    }
    std::memcpy(dst16, words, 16);
}

inline void unpack_rht_lm2_group(const uint8_t src16[16], uint8_t idx_out[64]) noexcept {
    uint32_t words[4];
    std::memcpy(words, src16, 16);
    for (int p = 0; p < 4; ++p) {
        const uint32_t w = words[p];
        for (int i = 0; i < 16; ++i) {
            idx_out[p * 16 + i] = static_cast<uint8_t>((w >> (2 * i)) & 0x3u);
        }
    }
}

// Pack 64 x 3-bit indices into 24 B (lo2 in first 16 B = 4 x uint32; hi1 in last 8 B = 4 x uint16).
// Zero word-boundary straddling: lane_in_grp p loads 1 uint32 (lo2) + 1 uint16 (hi1) for 16 weights!
inline void pack_rht_lm3_group(const uint8_t idx[64], uint8_t dst24[24]) noexcept {
    uint32_t lo_words[4] = {0u, 0u, 0u, 0u};
    uint16_t hi_words[4] = {0u, 0u, 0u, 0u};
    for (int p = 0; p < 4; ++p) {
        uint32_t lo = 0u;
        uint16_t hi = 0u;
        for (int i = 0; i < 16; ++i) {
            const uint32_t q = idx[p * 16 + i] & 0x7u;
            lo |= ((q & 0x3u) << (2 * i));
            hi |= static_cast<uint16_t>(((q >> 2u) & 0x1u) << i);
        }
        lo_words[p] = lo;
        hi_words[p] = hi;
    }
    std::memcpy(dst24, lo_words, 16);
    std::memcpy(dst24 + 16, hi_words, 8);
}

inline void unpack_rht_lm3_group(const uint8_t src24[24], uint8_t idx_out[64]) noexcept {
    uint32_t lo_words[4];
    uint16_t hi_words[4];
    std::memcpy(lo_words, src24, 16);
    std::memcpy(hi_words, src24 + 16, 8);
    for (int p = 0; p < 4; ++p) {
        const uint32_t lo = lo_words[p];
        const uint32_t hi = hi_words[p];
        for (int i = 0; i < 16; ++i) {
            const uint8_t q = static_cast<uint8_t>(((lo >> (2 * i)) & 0x3u) | (((hi >> i) & 0x1u) << 2u));
            idx_out[p * 16 + i] = q;
        }
    }
}

inline uint8_t bucketize_lm2(float x) noexcept {
    if (x < kLm2Midpoints[1]) return (x < kLm2Midpoints[0]) ? 0u : 1u;
    return (x < kLm2Midpoints[2]) ? 2u : 3u;
}

inline uint8_t bucketize_lm3(float x) noexcept {
    if (x < kLm3Midpoints[3]) {
        if (x < kLm3Midpoints[1]) return (x < kLm3Midpoints[0]) ? 0u : 1u;
        return (x < kLm3Midpoints[2]) ? 2u : 3u;
    }
    if (x < kLm3Midpoints[5]) return (x < kLm3Midpoints[4]) ? 4u : 5u;
    return (x < kLm3Midpoints[6]) ? 6u : 7u;
}

// Quantize 64 contiguous BF16 weights at input column `k_offset` with 1D RHT-64 + 3-bit Lloyd-Max.
inline void quantize_rht_lm3_group(
    const bf16_t* src64,
    uint32_t k_offset,
    uint32_t seed,
    uint8_t dst24[24],
    bf16_t* scale_out
) noexcept {
    float v[64];
    for (int i = 0; i < 64; ++i) {
        v[i] = bf16_to_float(src64[i]) * rht_sign(seed, k_offset + static_cast<uint32_t>(i));
    }
    fwht64_inplace(v);

    float sum_sq = 0.0f;
    for (int i = 0; i < 64; ++i) sum_sq += v[i] * v[i];
    float scale = std::sqrt(sum_sq / 64.0f);
    uint8_t idx[64];

    if (scale <= 1e-8f) {
        *scale_out = bf16_t(0);
        std::memset(dst24, 0, 24);
        return;
    }

    for (int iter = 0; iter < 2; ++iter) {
        const float inv_s = 1.0f / std::max(scale, 1e-8f);
        float num = 0.0f, den = 0.0f;
        for (int i = 0; i < 64; ++i) {
            const uint8_t q = bucketize_lm3(v[i] * inv_s);
            const float c = kLm3Codebook[q];
            num += v[i] * c;
            den += c * c;
        }
        scale = (den > 1e-8f) ? std::max(0.0f, num / den) : 0.0f;
    }

    const bf16_t scale_bf = float_to_bf16_rne(scale);
    const float sf = bf16_to_float(scale_bf);
    *scale_out = scale_bf;

    if (sf > 0.0f) {
        const float inv_s = 1.0f / sf;
        for (int i = 0; i < 64; ++i) idx[i] = bucketize_lm3(v[i] * inv_s);
        pack_rht_lm3_group(idx, dst24);
    } else {
        std::memset(dst24, 0, 24);
    }
}

// Quantize 64 contiguous BF16 weights at input column `k_offset` with 1D RHT-64 + 2-bit Lloyd-Max.
inline void quantize_rht_lm2_group(
    const bf16_t* src64,
    uint32_t k_offset,
    uint32_t seed,
    uint8_t dst16[16],
    bf16_t* scale_out
) noexcept {
    float v[64];
    for (int i = 0; i < 64; ++i) {
        v[i] = bf16_to_float(src64[i]) * rht_sign(seed, k_offset + static_cast<uint32_t>(i));
    }
    fwht64_inplace(v);

    float sum_sq = 0.0f;
    for (int i = 0; i < 64; ++i) sum_sq += v[i] * v[i];
    float scale = std::sqrt(sum_sq / 64.0f);
    uint8_t idx[64];

    if (scale <= 1e-8f) {
        *scale_out = bf16_t(0);
        std::memset(dst16, 0, 16);
        return;
    }

    for (int iter = 0; iter < 2; ++iter) {
        const float inv_s = 1.0f / std::max(scale, 1e-8f);
        float num = 0.0f, den = 0.0f;
        for (int i = 0; i < 64; ++i) {
            const uint8_t q = bucketize_lm2(v[i] * inv_s);
            const float c = kLm2Codebook[q];
            num += v[i] * c;
            den += c * c;
        }
        scale = (den > 1e-8f) ? std::max(0.0f, num / den) : 0.0f;
    }

    const bf16_t scale_bf = float_to_bf16_rne(scale);
    const float sf = bf16_to_float(scale_bf);
    *scale_out = scale_bf;

    if (sf > 0.0f) {
        const float inv_s = 1.0f / sf;
        for (int i = 0; i < 64; ++i) idx[i] = bucketize_lm2(v[i] * inv_s);
        pack_rht_lm2_group(idx, dst16);
    } else {
        std::memset(dst16, 0, 16);
    }
}

inline void dequantize_rht_lm3_group_rot(
    const uint8_t src24[24],
    bf16_t scale_bf,
    float dst64[64]
) noexcept {
    uint8_t idx[64];
    unpack_rht_lm3_group(src24, idx);
    const float sc = bf16_to_float(scale_bf);
    for (int i = 0; i < 64; ++i) dst64[i] = kLm3Codebook[idx[i]] * sc;
}

inline void dequantize_rht_lm2_group_rot(
    const uint8_t src16[16],
    bf16_t scale_bf,
    float dst64[64]
) noexcept {
    uint8_t idx[64];
    unpack_rht_lm2_group(src16, idx);
    const float sc = bf16_to_float(scale_bf);
    for (int i = 0; i < 64; ++i) dst64[i] = kLm2Codebook[idx[i]] * sc;
}

inline void quantize_rows_rht_lm3(
    const bf16_t* src,
    size_t rows,
    size_t cols,
    uint32_t seed,
    uint8_t* dst_q,
    bf16_t* dst_scales
) noexcept {
    const size_t groups_per_row = cols / kGroupSize;
    for (size_t r = 0; r < rows; ++r) {
        const bf16_t* row_src = src + r * cols;
        uint8_t* row_q = dst_q + r * groups_per_row * kRhtLm3GroupBytes;
        bf16_t* row_sc = dst_scales + r * groups_per_row;
        for (size_t g = 0; g < groups_per_row; ++g) {
            quantize_rht_lm3_group(
                row_src + g * kGroupSize,
                static_cast<uint32_t>(g * kGroupSize),
                seed,
                row_q + g * kRhtLm3GroupBytes,
                row_sc + g
            );
        }
    }
}

inline void quantize_rows_rht_lm2(
    const bf16_t* src,
    size_t rows,
    size_t cols,
    uint32_t seed,
    uint8_t* dst_q,
    bf16_t* dst_scales
) noexcept {
    const size_t groups_per_row = cols / kGroupSize;
    for (size_t r = 0; r < rows; ++r) {
        const bf16_t* row_src = src + r * cols;
        uint8_t* row_q = dst_q + r * groups_per_row * kAffine2GroupBytes;
        bf16_t* row_sc = dst_scales + r * groups_per_row;
        for (size_t g = 0; g < groups_per_row; ++g) {
            quantize_rht_lm2_group(
                row_src + g * kGroupSize,
                static_cast<uint32_t>(g * kGroupSize),
                seed,
                row_q + g * kAffine2GroupBytes,
                row_sc + g
            );
        }
    }
}

// Interleaved 4-bit affine g=128 quantization for PLE n-gram rows (64 B nibbles + 4 B BF16 scale/bias = 68 B/row).
inline void quantize_affine4_row128(const bf16_t src128[128], uint8_t dst68[68]) noexcept {
    float vals[128];
    float w_min = bf16_to_float(src128[0]);
    float w_max = w_min;
    vals[0] = w_min;
    for (int i = 1; i < 128; ++i) {
        const float v = bf16_to_float(src128[i]);
        vals[i] = v;
        if (v < w_min) w_min = v;
        if (v > w_max) w_max = v;
    }
    const bf16_t bias_bf = float_to_bf16_rne(w_min);
    const float bias = bf16_to_float(bias_bf);
    const float range = std::max(0.0f, w_max - w_min);
    const bf16_t scale_bf = float_to_bf16_rne(range / 15.0f);
    const float scale = bf16_to_float(scale_bf);

    if (scale > 0.0f) {
        const float inv_s = 1.0f / scale;
        for (int j = 0; j < 64; ++j) {
            float q0 = std::nearbyintf((vals[2 * j] - bias) * inv_s);
            float q1 = std::nearbyintf((vals[2 * j + 1] - bias) * inv_s);
            if (q0 < 0.0f) q0 = 0.0f; else if (q0 > 15.0f) q0 = 15.0f;
            if (q1 < 0.0f) q1 = 0.0f; else if (q1 > 15.0f) q1 = 15.0f;
            dst68[j] = static_cast<uint8_t>((static_cast<uint32_t>(q0) & 0xFu) |
                                            ((static_cast<uint32_t>(q1) & 0xFu) << 4u));
        }
    } else {
        std::memset(dst68, 0, 64);
    }
    AffineScaleBias sb{scale_bf, bias_bf};
    std::memcpy(dst68 + 64, &sb, sizeof(sb));
}

inline void dequantize_affine4_row128(const uint8_t src68[68], bf16_t dst128[128]) noexcept {
    AffineScaleBias sb;
    std::memcpy(&sb, src68 + 64, sizeof(sb));
    const float scale = bf16_to_float(sb.scale);
    const float bias = bf16_to_float(sb.bias);
    for (int j = 0; j < 64; ++j) {
        const uint8_t b = src68[j];
        dst128[2 * j] = float_to_bf16_rne(static_cast<float>(b & 0x0Fu) * scale + bias);
        dst128[2 * j + 1] = float_to_bf16_rne(static_cast<float>((b >> 4u) & 0x0Fu) * scale + bias);
    }
}

} // namespace hm
