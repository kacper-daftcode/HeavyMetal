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

// Native 4-bit MLX-compatible AFFINE4_G64 quantization & dequantization:
//   dst32[j] = q[2*j] | (q[2*j+1] << 4)  (identical to little-endian MLX U32 LSB-first nibble packing!)
//   w[i] = float(q[i]) * scale + bias    (scale may be negative in AWQ/MSE-quantized Edge0 checkpoints!)
inline void quantize_affine4_group(
    const bf16_t* src64,
    uint8_t* dst32,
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
    bf16_t scale_bf = float_to_bf16_rne(range / 15.0f);
    float scale = bf16_to_float(scale_bf);

    sb_out->scale = scale_bf;
    sb_out->bias = bias_bf;

    if (scale > 0.0f) {
        for (int j = 0; j < 32; ++j) {
            float q0 = std::nearbyintf((vals[2 * j] - bias) / scale);
            float q1 = std::nearbyintf((vals[2 * j + 1] - bias) / scale);
            if (q0 < 0.0f) q0 = 0.0f;
            if (q0 > 15.0f) q0 = 15.0f;
            if (q1 < 0.0f) q1 = 0.0f;
            if (q1 > 15.0f) q1 = 15.0f;
            dst32[j] = static_cast<uint8_t>(
                (static_cast<uint32_t>(static_cast<int>(q0)) & 0x0Fu) |
                ((static_cast<uint32_t>(static_cast<int>(q1)) & 0x0Fu) << 4u)
            );
        }
    } else {
        std::memset(dst32, 0, 32);
    }
}

inline void quantize_rows_affine4(
    const bf16_t* src,
    size_t rows,
    size_t cols,
    uint8_t* dst_q,
    AffineScaleBias* dst_sb
) noexcept {
    const size_t groups_per_row = cols / kGroupSize;
    for (size_t r = 0; r < rows; ++r) {
        const bf16_t* row_src = src + r * cols;
        uint8_t* row_q = dst_q + r * groups_per_row * kAffine4GroupBytes;
        AffineScaleBias* row_sb = dst_sb + r * groups_per_row;
        for (size_t g = 0; g < groups_per_row; ++g) {
            quantize_affine4_group(row_src + g * kGroupSize, row_q + g * kAffine4GroupBytes, row_sb + g);
        }
    }
}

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

// IEEE-754 float32 -> binary16 (FP16) using exact round-to-nearest-even (RNE).
// Matches PyTorch `.to(torch.float16)` and ARM64 hardware `fcvt` bit-for-bit,
// including subnormals (0x0001..0x03FF), signed zero, quiet NaN, and overflow clamping to ±Inf.
inline uint16_t float_to_fp16_rne(float f) noexcept {
    const uint32_t u = std::bit_cast<uint32_t>(f);
    const uint16_t sign = static_cast<uint16_t>((u >> 16u) & 0x8000u);
    const uint32_t exp = (u >> 23u) & 0xFFu;
    const uint32_t frac = u & 0x007FFFFFu;

    if (exp == 0xFFu) {
        if (frac != 0u) {
            return static_cast<uint16_t>(sign | 0x7E00u | (frac >> 13u));
        }
        return static_cast<uint16_t>(sign | 0x7C00u);
    }

    const int32_t unbiased = static_cast<int32_t>(exp) - 127;
    if (unbiased > 15) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (unbiased < -14) {
        if (unbiased < -25) {
            return sign;
        }
        const uint32_t mant = 0x00800000u | frac;
        const uint32_t shift = static_cast<uint32_t>(-14 - unbiased + 13); // 14..24
        const uint32_t half_bit = 1u << (shift - 1u);
        const uint32_t mask = (1u << shift) - 1u;
        const uint32_t rem = mant & mask;
        uint32_t rounded = mant >> shift;
        if (rem > half_bit || (rem == half_bit && (rounded & 1u) != 0u)) {
            ++rounded;
        }
        return static_cast<uint16_t>(sign | rounded);
    }

    const uint32_t h_exp = static_cast<uint32_t>(unbiased + 15);
    const uint32_t rem = frac & 0x1FFFu;
    uint32_t h_mant = frac >> 13u;
    if (rem > 0x1000u || (rem == 0x1000u && (h_mant & 1u) != 0u)) {
        ++h_mant;
        if (h_mant == 0x0400u) {
            h_mant = 0u;
            const uint32_t next_exp = h_exp + 1u;
            if (next_exp >= 31u) {
                return static_cast<uint16_t>(sign | 0x7C00u);
            }
            return static_cast<uint16_t>(sign | (next_exp << 10u));
        }
    }
    return static_cast<uint16_t>(sign | (h_exp << 10u) | h_mant);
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

// ---------------------------------------------------------------------------
// Dory2 ABI v2 (5b6b): 1D Hadamard-128 + 5-bit Gaussian Lloyd-Max (lm5_v1)
//                      & Transposed Inline-Scale 6-bit Affine (AFFINE6_G64_T_INLINE)
// ---------------------------------------------------------------------------

inline constexpr float kLm5Codebook[32] = {
    -3.260731936f, -2.691118956f, -2.317738771f, -2.028727770f,
    -1.787232518f, -1.576227427f, -1.386339664f, -1.211803675f,
    -1.048782706f, -0.894564569f, -0.747135222f, -0.604933202f,
    -0.466699183f, -0.331378073f, -0.198051676f, -0.065889612f,
    +0.065889612f, +0.198051676f, +0.331378073f, +0.466699183f,
    +0.604933202f, +0.747135222f, +0.894564569f, +1.048782706f,
    +1.211803675f, +1.386339664f, +1.576227427f, +1.787232518f,
    +2.028727770f, +2.317738771f, +2.691118956f, +3.260731936f,
};

inline constexpr float kLm5Midpoints[31] = {
    -2.975925446f, -2.504428864f, -2.173233271f, -1.907980084f,
    -1.681729913f, -1.481283545f, -1.299071670f, -1.130293250f,
    -0.971673608f, -0.820849895f, -0.676034212f, -0.535816193f,
    -0.399038643f, -0.264714867f, -0.131970644f, +0.000000000f,
    +0.131970644f, +0.264714867f, +0.399038643f, +0.535816193f,
    +0.676034212f, +0.820849895f, +0.971673608f, +1.130293250f,
    +1.299071670f, +1.481283545f, +1.681729913f, +1.907980084f,
    +2.173233271f, +2.504428864f, +2.975925446f,
};

enum class Dory2RhtSite : uint32_t {
    MixerIn = 1u,
    MixerOut = 2u,
    AdapterDown = 3u,
    AdapterUp = 4u,
};

// Deterministic Dory2 RHT-128 input sign seed (hm_rht_sign_v1).
inline uint32_t dory2_rht128_seed(int layer_idx, Dory2RhtSite site) noexcept {
    uint32_t seed = 0xD0720000u ^ (static_cast<uint32_t>(layer_idx) * 0x9E3779B1u) ^
                    (static_cast<uint32_t>(site) * 0x85EBCA77u);
    return (seed == 0u) ? 1u : seed;
}

// Exact normalized 128-point Fast Walsh-Hadamard Transform (orthogonal & symmetric: H_128^2 = I).
inline void fwht128_inplace(float v[128]) noexcept {
    for (int len = 1; len < 128; len <<= 1) {
        for (int i = 0; i < 128; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                const float a = v[i + j];
                const float b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    constexpr float kInvSqrt128 = 0.08838834764831845f; // 1.0f / std::sqrt(128.0f)
    for (int i = 0; i < 128; ++i) {
        v[i] *= kInvSqrt128;
    }
}

inline uint8_t bucketize_lm5(float x) noexcept {
    uint32_t lo = 0u;
    uint32_t hi = 31u;
    while (lo < hi) {
        const uint32_t mid = (lo + hi) >> 1u;
        if (x < kLm5Midpoints[mid]) {
            hi = mid;
        } else {
            lo = mid + 1u;
        }
    }
    return static_cast<uint8_t>(lo);
}

// Pack 128 x 5-bit indices into 80 B = lo4 (64 B = 4 x uint4) + hi1 (16 B = 1 x uint4).
//   lo4[j] = (idx[2*j] & 0x0Fu) | ((idx[2*j+1] & 0x0Fu) << 4u)         for j = 0..63
//   hi1[j] = sum_{b=0..7} (((idx[8*j + b] >> 4u) & 1u) << b)           for j = 0..15
inline void pack_rht128_lm5_group(const uint8_t idx[128], uint8_t dst80[80]) noexcept {
    uint8_t* lo4 = dst80;
    uint8_t* hi1 = dst80 + 64;
    for (int j = 0; j < 64; ++j) {
        const uint8_t a = idx[2 * j] & 0x0Fu;
        const uint8_t b = idx[2 * j + 1] & 0x0Fu;
        lo4[j] = static_cast<uint8_t>(a | (b << 4u));
    }
    for (int j = 0; j < 16; ++j) {
        uint8_t h = 0u;
        for (int b = 0; b < 8; ++b) {
            h |= static_cast<uint8_t>(((idx[8 * j + b] >> 4u) & 1u) << b);
        }
        hi1[j] = h;
    }
}

inline void unpack_rht128_lm5_group(const uint8_t src80[80], uint8_t idx_out[128]) noexcept {
    const uint8_t* lo4 = src80;
    const uint8_t* hi1 = src80 + 64;
    for (int i = 0; i < 128; ++i) {
        const uint8_t lo = (lo4[i >> 1] >> ((i & 1) * 4)) & 0x0Fu;
        const uint8_t hi = (hi1[i >> 3] >> (i & 7)) & 0x01u;
        idx_out[i] = static_cast<uint8_t>(lo | (hi << 4u));
    }
}

inline void dequantize_rht128_lm5_group_rot(
    const uint8_t src80[80],
    uint16_t scale_fp16,
    float dst128[128]
) noexcept {
    if ((scale_fp16 & 0x7FFFu) == 0u) {
        std::memset(dst128, 0, 128u * sizeof(float));
        return;
    }
    uint8_t idx[128];
    unpack_rht128_lm5_group(src80, idx);
    const float sc = fp16_to_float(scale_fp16);
    for (int i = 0; i < 128; ++i) {
        dst128[i] = sc * kLm5Codebook[idx[i]];
    }
}

// Experimental RTN quantizer for 128 contiguous BF16 weights at input column `k_offset`
// with 1D RHT-128 + 5-bit Gaussian Lloyd-Max (`--allow-rtn` testing only).
inline void quantize_rht128_lm5_group(
    const bf16_t* src128,
    uint32_t k_offset,
    uint32_t seed,
    uint8_t dst80[80],
    uint16_t* scale_fp16_out
) noexcept {
    float v[128];
    for (int i = 0; i < 128; ++i) {
        v[i] = bf16_to_float(src128[i]) * rht_sign(seed, k_offset + static_cast<uint32_t>(i));
    }
    fwht128_inplace(v);

    float sum_sq = 0.0f;
    for (int i = 0; i < 128; ++i) sum_sq += v[i] * v[i];
    float scale = std::sqrt(sum_sq / 128.0f);

    if (scale <= 1e-8f) {
        *scale_fp16_out = 0u;
        std::memset(dst80, 0, kRhtLm5GroupBytes);
        return;
    }

    for (int iter = 0; iter < 2; ++iter) {
        const float inv_s = 1.0f / std::max(scale, 1e-8f);
        float num = 0.0f, den = 0.0f;
        for (int i = 0; i < 128; ++i) {
            const uint8_t q = bucketize_lm5(v[i] * inv_s);
            const float c = kLm5Codebook[q];
            num += v[i] * c;
            den += c * c;
        }
        scale = (den > 1e-8f) ? std::max(0.0f, num / den) : 0.0f;
    }
    if (scale > 65504.0f) scale = 65504.0f;

    const uint16_t scale_h = float_to_fp16_rne(scale);
    const float sf = fp16_to_float(scale_h);
    *scale_fp16_out = scale_h;

    if (sf > 0.0f) {
        uint8_t idx[128];
        const float inv_s = 1.0f / sf;
        for (int i = 0; i < 128; ++i) idx[i] = bucketize_lm5(v[i] * inv_s);
        pack_rht128_lm5_group(idx, dst80);
    } else {
        std::memset(dst80, 0, kRhtLm5GroupBytes);
    }
}

inline void quantize_rows_rht128_lm5(
    const bf16_t* src,
    size_t rows,
    size_t cols,
    uint32_t seed,
    uint8_t* dst_q,
    uint16_t* dst_scales_fp16
) noexcept {
    const size_t groups_per_row = cols / kRhtLm5GroupSize;
    for (size_t r = 0; r < rows; ++r) {
        const bf16_t* row_src = src + r * cols;
        uint8_t* row_q = dst_q + r * groups_per_row * kRhtLm5GroupBytes;
        uint16_t* row_sc = dst_scales_fp16 + r * groups_per_row;
        for (size_t g = 0; g < groups_per_row; ++g) {
            quantize_rht128_lm5_group(
                row_src + g * kRhtLm5GroupSize,
                static_cast<uint32_t>(g * kRhtLm5GroupSize),
                seed,
                row_q + g * kRhtLm5GroupBytes,
                row_sc + g
            );
        }
    }
}

// Pack 256 x 6-bit codes (4 groups of 64 output rows) + 4 inline AffineScaleBias into 208 B:
//   dst208[0..191]   = 4 x 48 B via pack_affine6_group
//   dst208[192..207] = 4 x 4 B AffineScaleBias (BF16 scale, bias)
inline void pack_affine6_t_inline_tile(
    const uint8_t codes256[256],
    const AffineScaleBias sb4[4],
    uint8_t dst208[208]
) noexcept {
    for (int g = 0; g < 4; ++g) {
        pack_affine6_group(codes256 + g * 64, dst208 + g * kAffine6GroupBytes);
    }
    std::memcpy(dst208 + 4 * kAffine6GroupBytes, sb4, 4 * sizeof(AffineScaleBias));
}

inline void unpack_affine6_t_inline_tile(
    const uint8_t src208[208],
    uint8_t codes256_out[256],
    AffineScaleBias sb4_out[4]
) noexcept {
    for (int g = 0; g < 4; ++g) {
        unpack_affine6_group(src208 + g * kAffine6GroupBytes, codes256_out + g * 64);
    }
    std::memcpy(sb4_out, src208 + 4 * kAffine6GroupBytes, 4 * sizeof(AffineScaleBias));
}

inline void dequantize_affine6_t_inline_tile(
    const uint8_t src208[208],
    bf16_t dst256[256]
) noexcept {
    AffineScaleBias sb4[4];
    std::memcpy(sb4, src208 + 4 * kAffine6GroupBytes, 4 * sizeof(AffineScaleBias));
    for (int g = 0; g < 4; ++g) {
        dequantize_affine6_group(src208 + g * kAffine6GroupBytes, sb4[g], dst256 + g * 64);
    }
}

// RTN quantize 256 contiguous output rows for a single transposed column into 1 inline 208 B tile.
inline void quantize_affine6_t_inline_tile(
    const bf16_t src256[256],
    uint8_t dst208[208]
) noexcept {
    AffineScaleBias sb4[4];
    for (int g = 0; g < 4; ++g) {
        quantize_affine6_group(src256 + g * 64, dst208 + g * kAffine6GroupBytes, &sb4[g]);
    }
    std::memcpy(dst208 + 4 * kAffine6GroupBytes, sb4, 4 * sizeof(AffineScaleBias));
}

// ---------------------------------------------------------------------------
// NemoChonk (Mistral 5 Nano) ABI v2: RHT-128 Site Seeds & Native OCP MXFP4
// ---------------------------------------------------------------------------

// Shared input sites for NemoChonk RHT128_LM5_G128 projections.
// Tensors reading the exact same normed activation share a single rht_seed so
// Metal can fuse `wide_read + RMSNorm + RHT-128` ONCE per input site:
//   - MixerIn     : gdp.wqkv_gate (fused wq/wk/wv/wo_gate), dsa.qkv (fused wq/wk/wv)
//   - MixerOut    : gdp.wo, dsa.wo
//   - IdxQIn      : dsa.idx.wq_b
//   - FfnIn       : dense.w1, moe.shared_w1
//   - ShortcutIn  : moe.latent_down
//   - LatentUpIn  : moe.latent_up
//   - MtpLinearIn : mtp.linear (block_idx = kNemoChonkMtpBlockIdx = 40)
enum class NemoChonkRhtSite : uint32_t {
    MixerIn = 1u,
    MixerOut = 2u,
    IdxQIn = 3u,
    FfnIn = 4u,
    ShortcutIn = 5u,
    LatentUpIn = 6u,
    MtpLinearIn = 7u,
};

inline constexpr int kNemoChonkMtpBlockIdx = 40;

// Deterministic NemoChonk RHT-128 input sign seed (hm_rht_sign_v1),
// matching dory2_rht128_seed's exact mixing structure with domain prefix 0x4E430000u ("NC").
inline uint32_t nemochonk_rht128_seed(int block_idx, NemoChonkRhtSite site) noexcept {
    uint32_t seed = 0x4E430000u ^ (static_cast<uint32_t>(block_idx) * 0x9E3779B1u) ^
                    (static_cast<uint32_t>(site) * 0x85EBCA77u);
    return (seed == 0u) ? 1u : seed;
}

// Exact OCP E2M1 4-bit floating-point lookup table (sign in bit 3, magnitude in bits 2..0)
inline constexpr float kMxfp4E2m1Table[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

// Exact OCP E8M0 unsigned 8-bit exponent scale -> IEEE-754 float32
// Matches PyTorch `torch.float8_e8m0fnu`:
//   s == 0       -> 2^-127 (0x00400000 subnormal float32)
//   1 <= s <= 254 -> 2^(s - 127)
//   s == 255     -> quiet NaN
inline float e8m0_to_float(uint8_t s) noexcept {
    if (s == 255u) {
        return std::bit_cast<float>(0x7FC00000u);
    }
    if (s == 0u) {
        return std::bit_cast<float>(0x00400000u); // exact 2^-127
    }
    return std::bit_cast<float>(static_cast<uint32_t>(s) << 23u);
}

// Bit-exact transpose of one OCP MXFP4 matrix [N, K] from row-major MXFP4_G32:
//   src_q [N, K/2]  (even k in lo nibble, odd k in hi nibble)
//   src_s [N, K/32] (E8M0 scale per 32 consecutive K elements)
// into neuron-major MXFP4_G32_T (logical [N, K], 0-ULP bit-exact):
//   dst_q [K, N/2]  (even n in lo nibble, odd n in hi nibble)
//   dst_s [K/32, N] (E8M0 scale for (k/32, n))
// Requires N % 2 == 0 and K % 32 == 0.
inline void transpose_mxfp4_g32_to_t(
    const uint8_t* src_q,
    const uint8_t* src_s,
    size_t N,
    size_t K,
    uint8_t* dst_q,
    uint8_t* dst_s
) noexcept {
    const size_t half_k = K >> 1u;
    const size_t half_n = N >> 1u;
    const size_t k_groups = K / kMxfp4GroupSize;

    // Cache-tiled 2x2 nibble block transpose:
    //   b0 = src_q[2*j,   c] = nib(2j,   2c) | (nib(2j,   2c+1) << 4)
    //   b1 = src_q[2*j+1, c] = nib(2j+1, 2c) | (nib(2j+1, 2c+1) << 4)
    //   dst_q[2*c,   j] = (b0 & 0x0F) | ((b1 & 0x0F) << 4)
    //   dst_q[2*c+1, j] = (b0 >> 4)   | (b1 & 0xF0)
    constexpr size_t kTileJ = 16u;
    constexpr size_t kTileC = 32u;
    for (size_t j0 = 0; j0 < half_n; j0 += kTileJ) {
        const size_t j1 = std::min(half_n, j0 + kTileJ);
        for (size_t c0 = 0; c0 < half_k; c0 += kTileC) {
            const size_t c1 = std::min(half_k, c0 + kTileC);
            for (size_t j = j0; j < j1; ++j) {
                const uint8_t* row0 = src_q + (2u * j) * half_k;
                const uint8_t* row1 = src_q + (2u * j + 1u) * half_k;
                for (size_t c = c0; c < c1; ++c) {
                    const uint8_t b0 = row0[c];
                    const uint8_t b1 = row1[c];
                    dst_q[(2u * c) * half_n + j] =
                        static_cast<uint8_t>((b0 & 0x0Fu) | ((b1 & 0x0Fu) << 4u));
                    dst_q[(2u * c + 1u) * half_n + j] =
                        static_cast<uint8_t>((b0 >> 4u) | (b1 & 0xF0u));
                }
            }
        }
    }

    // Cache-tiled E8M0 scale transpose [N, K/32] -> [K/32, N]
    constexpr size_t kScaleTile = 32u;
    for (size_t n0 = 0; n0 < N; n0 += kScaleTile) {
        const size_t n1 = std::min(N, n0 + kScaleTile);
        for (size_t g0 = 0; g0 < k_groups; g0 += kScaleTile) {
            const size_t g1 = std::min(k_groups, g0 + kScaleTile);
            for (size_t n = n0; n < n1; ++n) {
                const uint8_t* s_row = src_s + n * k_groups;
                for (size_t g = g0; g < g1; ++g) {
                    dst_s[g * N + n] = s_row[g];
                }
            }
        }
    }
}

// Exact inverse of transpose_mxfp4_g32_to_t: MXFP4_G32_T [K, N/2] + [K/32, N] -> MXFP4_G32 [N, K/2] + [N, K/32].
inline void transpose_mxfp4_g32_t_to_rowmajor(
    const uint8_t* src_q,
    const uint8_t* src_s,
    size_t N,
    size_t K,
    uint8_t* dst_q,
    uint8_t* dst_s
) noexcept {
    const size_t half_k = K >> 1u;
    const size_t half_n = N >> 1u;
    const size_t k_groups = K / kMxfp4GroupSize;

    constexpr size_t kTileC = 16u;
    constexpr size_t kTileJ = 32u;
    for (size_t c0 = 0; c0 < half_k; c0 += kTileC) {
        const size_t c1 = std::min(half_k, c0 + kTileC);
        for (size_t j0 = 0; j0 < half_n; j0 += kTileJ) {
            const size_t j1 = std::min(half_n, j0 + kTileJ);
            for (size_t c = c0; c < c1; ++c) {
                const uint8_t* row0 = src_q + (2u * c) * half_n;
                const uint8_t* row1 = src_q + (2u * c + 1u) * half_n;
                for (size_t j = j0; j < j1; ++j) {
                    const uint8_t t0 = row0[j];
                    const uint8_t t1 = row1[j];
                    dst_q[(2u * j) * half_k + c] =
                        static_cast<uint8_t>((t0 & 0x0Fu) | ((t1 & 0x0Fu) << 4u));
                    dst_q[(2u * j + 1u) * half_k + c] =
                        static_cast<uint8_t>((t0 >> 4u) | (t1 & 0xF0u));
                }
            }
        }
    }

    constexpr size_t kScaleTile = 32u;
    for (size_t g0 = 0; g0 < k_groups; g0 += kScaleTile) {
        const size_t g1 = std::min(k_groups, g0 + kScaleTile);
        for (size_t n0 = 0; n0 < N; n0 += kScaleTile) {
            const size_t n1 = std::min(N, n0 + kScaleTile);
            for (size_t g = g0; g < g1; ++g) {
                const uint8_t* s_row = src_s + g * N;
                for (size_t n = n0; n < n1; ++n) {
                    dst_s[n * k_groups + g] = s_row[n];
                }
            }
        }
    }
}

// Reference CPU dequantization of row-major MXFP4_G32 [N, K] into FP32 [N, K]
inline void dequantize_mxfp4_g32_matrix(
    const uint8_t* src_q,
    const uint8_t* src_s,
    size_t N,
    size_t K,
    float* dst_f32
) noexcept {
    const size_t half_k = K >> 1u;
    const size_t k_groups = K / kMxfp4GroupSize;
    for (size_t n = 0; n < N; ++n) {
        const uint8_t* q_row = src_q + n * half_k;
        const uint8_t* s_row = src_s + n * k_groups;
        float* out_row = dst_f32 + n * K;
        for (size_t g = 0; g < k_groups; ++g) {
            const float sc = e8m0_to_float(s_row[g]);
            const uint8_t* qg = q_row + g * kMxfp4GroupBytes;
            float* og = out_row + g * kMxfp4GroupSize;
            for (size_t b = 0; b < kMxfp4GroupBytes; ++b) {
                const uint8_t byte = qg[b];
                og[2u * b] = kMxfp4E2m1Table[byte & 0x0Fu] * sc;
                og[2u * b + 1u] = kMxfp4E2m1Table[(byte >> 4u) & 0x0Fu] * sc;
            }
        }
    }
}

// Reference CPU dequantization of transposed neuron-major MXFP4_G32_T (logical [N, K]) into row-major FP32 [N, K]
inline void dequantize_mxfp4_g32_t_matrix(
    const uint8_t* src_q,
    const uint8_t* src_s,
    size_t N,
    size_t K,
    float* dst_f32
) noexcept {
    const size_t half_n = N >> 1u;
    for (size_t k = 0; k < K; ++k) {
        const size_t g = k / kMxfp4GroupSize;
        const uint8_t* q_row = src_q + k * half_n;
        const uint8_t* s_row = src_s + g * N;
        for (size_t j = 0; j < half_n; ++j) {
            const uint8_t byte = q_row[j];
            const size_t n0 = 2u * j;
            const size_t n1 = n0 + 1u;
            dst_f32[n0 * K + k] = kMxfp4E2m1Table[byte & 0x0Fu] * e8m0_to_float(s_row[n0]);
            dst_f32[n1 * K + k] = kMxfp4E2m1Table[(byte >> 4u) & 0x0Fu] * e8m0_to_float(s_row[n1]);
        }
    }
}

} // namespace hm
