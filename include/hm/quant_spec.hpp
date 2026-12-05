#pragma once

#include "hm/types.hpp"

#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstring>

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

} // namespace hm
