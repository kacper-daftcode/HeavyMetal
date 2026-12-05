#include <metal_stdlib>
#include "common.metal"
using namespace metal;

// M0 verification kernel: GPU dequantization of AFFINE6_G64 (lo4+hi2) -> BF16
// One thread processes one 64-weight group using 3 x coalesced 128-bit uint4 loads.
kernel void hm_dequant_affine6_g64(
    const device uint4* q_u4 [[buffer(0)]],
    const device HmScaleBias* sb_buf [[buffer(1)]],
    device ushort* out_bf16 [[buffer(2)]],
    constant uint& num_groups [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= num_groups) return;

    const uint base_u4 = gid * HM_AFFINE6_GROUP_U4;
    const uint4 lo0 = q_u4[base_u4 + 0u];
    const uint4 lo1 = q_u4[base_u4 + 1u];
    const uint4 hi  = q_u4[base_u4 + 2u];

    const float2 sb = hm_unpack_sb(sb_buf[gid]);
    const float scale = sb.x;
    const float bias  = sb.y;

    const uint lo_words[8] = {
        lo0.x, lo0.y, lo0.z, lo0.w,
        lo1.x, lo1.y, lo1.z, lo1.w
    };
    const uint hi_words[4] = { hi.x, hi.y, hi.z, hi.w };

    device ushort* dst = out_bf16 + gid * HM_GROUP_SIZE;

    #pragma unroll
    for (uint w = 0u; w < 8u; ++w) {
        const uint hi_half = (hi_words[w >> 1u] >> ((w & 1u) * 16u)) & 0xFFFFu;
        uchar q8[8];
        hm_unpack_affine6_8(lo_words[w], hi_half, q8);
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            dst[w * 8u + i] = hm_f32_to_bf16_rne(fma(float(q8[i]), scale, bias));
        }
    }
}

// M0 verification kernel: GPU dequantization of AFFINE8_G64 -> BF16
// One thread processes one 64-weight group using 4 x coalesced 128-bit uint4 loads.
kernel void hm_dequant_affine8_g64(
    const device uint4* q_u4 [[buffer(0)]],
    const device HmScaleBias* sb_buf [[buffer(1)]],
    device ushort* out_bf16 [[buffer(2)]],
    constant uint& num_groups [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= num_groups) return;

    const uint base_u4 = gid * HM_AFFINE8_GROUP_U4;
    const float2 sb = hm_unpack_sb(sb_buf[gid]);
    const float scale = sb.x;
    const float bias  = sb.y;

    device ushort* dst = out_bf16 + gid * HM_GROUP_SIZE;

    #pragma unroll
    for (uint v = 0u; v < 4u; ++v) {
        const uint4 packed = q_u4[base_u4 + v];
        const uint words[4] = { packed.x, packed.y, packed.z, packed.w };
        #pragma unroll
        for (uint w = 0u; w < 4u; ++w) {
            const uint word = words[w];
            const uint off = v * 16u + w * 4u;
            dst[off + 0u] = hm_f32_to_bf16_rne(fma(float((word >>  0u) & 0xFFu), scale, bias));
            dst[off + 1u] = hm_f32_to_bf16_rne(fma(float((word >>  8u) & 0xFFu), scale, bias));
            dst[off + 2u] = hm_f32_to_bf16_rne(fma(float((word >> 16u) & 0xFFu), scale, bias));
            dst[off + 3u] = hm_f32_to_bf16_rne(fma(float((word >> 24u) & 0xFFu), scale, bias));
        }
    }
}
