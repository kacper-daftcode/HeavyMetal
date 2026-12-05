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

// High-bandwidth coalesced AFFINE8_G64 -> BF16 dequantization for hot prefill path.
// Dispatch: num_groups * 4 threads (e.g. TG = 256).
// 4 consecutive threads (v = tid & 3) cooperatively process 1 64-weight group (gid = tid >> 2):
//   - 4 lanes read 4 x 16B = 64B contiguous (100% coalesced uint4 loads)
//   - 4 lanes share 1 HmScaleBias read (uniform L1 hit)
//   - 4 lanes write 4 x 32B = 128B contiguous (1 exact cache line via 2 x coalesced uint4 stores)
kernel void hm_dequant_affine8_g64_fast(
    const device uint4* q_u4 [[buffer(0)]],
    const device HmScaleBias* sb_buf [[buffer(1)]],
    device uint4* out_u4 [[buffer(2)]],
    constant uint& num_groups [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    const uint gid = tid >> 2u;
    if (gid >= num_groups) return;

    const uint v = tid & 3u;
    const uint4 packed = q_u4[size_t(gid) * HM_AFFINE8_GROUP_U4 + size_t(v)];
    const float2 sb = hm_unpack_sb(sb_buf[gid]);
    const float4 scale4 = float4(sb.x);
    const float4 bias4  = float4(sb.y);

    const float4 f0 = fma(float4(as_type<uchar4>(packed.x)), scale4, bias4);
    const float4 f1 = fma(float4(as_type<uchar4>(packed.y)), scale4, bias4);
    const float4 f2 = fma(float4(as_type<uchar4>(packed.z)), scale4, bias4);
    const float4 f3 = fma(float4(as_type<uchar4>(packed.w)), scale4, bias4);

    const uint4 out0 = uint4(
        uint(hm_f32_to_bf16_rne(f0.x)) | (uint(hm_f32_to_bf16_rne(f0.y)) << 16u),
        uint(hm_f32_to_bf16_rne(f0.z)) | (uint(hm_f32_to_bf16_rne(f0.w)) << 16u),
        uint(hm_f32_to_bf16_rne(f1.x)) | (uint(hm_f32_to_bf16_rne(f1.y)) << 16u),
        uint(hm_f32_to_bf16_rne(f1.z)) | (uint(hm_f32_to_bf16_rne(f1.w)) << 16u)
    );
    const uint4 out1 = uint4(
        uint(hm_f32_to_bf16_rne(f2.x)) | (uint(hm_f32_to_bf16_rne(f2.y)) << 16u),
        uint(hm_f32_to_bf16_rne(f2.z)) | (uint(hm_f32_to_bf16_rne(f2.w)) << 16u),
        uint(hm_f32_to_bf16_rne(f3.x)) | (uint(hm_f32_to_bf16_rne(f3.y)) << 16u),
        uint(hm_f32_to_bf16_rne(f3.z)) | (uint(hm_f32_to_bf16_rne(f3.w)) << 16u)
    );

    const size_t dst_idx = size_t(gid) * 8u + size_t(v) * 2u;
    out_u4[dst_idx + 0u] = out0;
    out_u4[dst_idx + 1u] = out1;
}
