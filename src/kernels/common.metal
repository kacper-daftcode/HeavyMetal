#pragma once

#include <metal_stdlib>
using namespace metal;

// HeavyMetal Metal 4.1 common numeric & affine quantization primitives

constant uint HM_GROUP_SIZE = 64u;
constant uint HM_AFFINE6_GROUP_U4 = 3u; // 48 bytes = 2 x uint4 (lo4) + 1 x uint4 (hi2)
constant uint HM_AFFINE8_GROUP_U4 = 4u; // 64 bytes = 4 x uint4 (uint8)

inline float hm_bf16_to_f32(ushort bits) {
    return as_type<float>(uint(bits) << 16u);
}

// Exact IEEE-754 round-to-nearest-even float32 -> bfloat16 (matches CPU float_to_bf16_rne & PyTorch)
inline ushort hm_f32_to_bf16_rne(float f) {
    uint u = as_type<uint>(f);
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
        return ushort((u >> 16u) | 0x0040u);
    }
    uint lsb = (u >> 16u) & 1u;
    return ushort((u + 0x7FFFu + lsb) >> 16u);
}

struct HmScaleBias {
    ushort scale_bits;
    ushort bias_bits;
};

inline float2 hm_unpack_sb(HmScaleBias sb) {
    return float2(hm_bf16_to_f32(sb.scale_bits), hm_bf16_to_f32(sb.bias_bits));
}

// Extract 8 x 6-bit unsigned weights (0..63) from 1 uint32 lo4 word + 16 bits of hi2
inline void hm_unpack_affine6_8(uint lo_word, uint hi_half, thread uchar out8[8]) {
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        uint lo = (lo_word >> (i * 4u)) & 0xFu;
        uint hi = (hi_half >> (i * 2u)) & 0x3u;
        out8[i] = uchar(lo | (hi << 4u));
    }
}
