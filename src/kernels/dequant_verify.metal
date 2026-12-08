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

// ============================================================================
// HMQ v2 Progressive MSB-First Dequantization Kernels (0-ULP Full + 4-bit Lite)
// ============================================================================

struct ProgLiteDequantArgs {
    uint num_groups;
    float s_mult;  // 16.0f for AFFINE8_PROG_G64 lite, 4.0f for AFFINE6_PROG_G64 lite, 1.0f for standalone 4b
    float b_shift; // 7.5f  for AFFINE8_PROG_G64 lite, 1.5f for AFFINE6_PROG_G64 lite, 0.0f for standalone 4b
};

// Verification kernel: AFFINE6_PROG_G64 (base hi4 32B + delta lo2 16B) -> BF16 (0-ULP bit-exact with v1)
kernel void hm_dequant_affine6_prog_g64(
    const device uint4* base_u4 [[buffer(0)]],
    const device uint4* delta_u4 [[buffer(1)]],
    const device HmScaleBias* sb_buf [[buffer(2)]],
    device ushort* out_bf16 [[buffer(3)]],
    constant uint& num_groups [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= num_groups) return;

    const uint4 b0 = base_u4[size_t(gid) * 2u + 0u];
    const uint4 b1 = base_u4[size_t(gid) * 2u + 1u];
    const uint4 d0 = delta_u4[size_t(gid)];

    const float2 sb = hm_unpack_sb(sb_buf[gid]);
    const float scale = sb.x;
    const float bias  = sb.y;

    const uint base_words[8] = { b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w };
    const uint delta_words[4] = { d0.x, d0.y, d0.z, d0.w };

    device ushort* dst = out_bf16 + size_t(gid) * HM_GROUP_SIZE;
    #pragma unroll
    for (uint w = 0u; w < 8u; ++w) {
        const uint bw = base_words[w];
        const uint dh = (delta_words[w >> 1u] >> ((w & 1u) * 16u)) & 0xFFFFu;
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            const uint hi4 = (bw >> (i * 4u)) & 0xFu;
            const uint lo2 = (dh >> (i * 2u)) & 0x3u;
            const uint q = (hi4 << 2u) | lo2;
            dst[w * 8u + i] = hm_f32_to_bf16_rne(fma(float(q), scale, bias));
        }
    }
}

// Verification kernel: AFFINE8_PROG_G64 (base hi4 32B + delta lo4 32B) -> BF16 (0-ULP bit-exact with v1)
kernel void hm_dequant_affine8_prog_g64(
    const device uint4* base_u4 [[buffer(0)]],
    const device uint4* delta_u4 [[buffer(1)]],
    const device HmScaleBias* sb_buf [[buffer(2)]],
    device ushort* out_bf16 [[buffer(3)]],
    constant uint& num_groups [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= num_groups) return;

    const uint4 b0 = base_u4[size_t(gid) * 2u + 0u];
    const uint4 b1 = base_u4[size_t(gid) * 2u + 1u];
    const uint4 d0 = delta_u4[size_t(gid) * 2u + 0u];
    const uint4 d1 = delta_u4[size_t(gid) * 2u + 1u];

    const float2 sb = hm_unpack_sb(sb_buf[gid]);
    const float scale = sb.x;
    const float bias  = sb.y;

    const uint base_words[8]  = { b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w };
    const uint delta_words[8] = { d0.x, d0.y, d0.z, d0.w, d1.x, d1.y, d1.z, d1.w };

    device ushort* dst = out_bf16 + size_t(gid) * HM_GROUP_SIZE;
    #pragma unroll
    for (uint w = 0u; w < 8u; ++w) {
        const uint bw = base_words[w];
        const uint dw = delta_words[w];
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            const uint hi4 = (bw >> (i * 4u)) & 0xFu;
            const uint lo4 = (dw >> (i * 4u)) & 0xFu;
            const uint q = (hi4 << 4u) | lo4;
            dst[w * 8u + i] = hm_f32_to_bf16_rne(fma(float(q), scale, bias));
        }
    }
}

// High-bandwidth coalesced AFFINE8_PROG_G64 (Full: base + delta) -> BF16 for hot prefill NAX path.
// Dispatch: num_groups * 4 threads (TG = 256). 4 threads cooperatively dequantize 1 64-weight group.
kernel void hm_dequant_affine8_prog_g64_fast(
    const device uint2* base_u2 [[buffer(0)]],
    const device uint2* delta_u2 [[buffer(1)]],
    const device HmScaleBias* sb_buf [[buffer(2)]],
    device uint4* out_u4 [[buffer(3)]],
    constant uint& num_groups [[buffer(4)]],
    uint tid [[thread_position_in_grid]]
) {
    const uint gid = tid >> 2u;
    if (gid >= num_groups) return;

    const uint v = tid & 3u;
    const size_t idx = size_t(gid) * 4u + size_t(v);
    const uint2 b2 = base_u2[idx];
    const uint2 d2 = delta_u2[idx];

    const float2 sb = hm_unpack_sb(sb_buf[gid]);
    const float4 scale4 = float4(sb.x);
    const float4 bias4  = float4(sb.y);

    // Bitwise reconstruct 8 weights from (bw, dw) into even=[q0,q2,q4,q6] & odd=[q1,q3,q5,q7]
    const uint e0 = ((b2.x & 0x0F0F0F0Fu) << 4u) | (d2.x & 0x0F0F0F0Fu);
    const uint o0 = (b2.x & 0xF0F0F0F0u) | ((d2.x >> 4u) & 0x0F0F0F0Fu);
    const float4 fe0 = fma(float4(as_type<uchar4>(e0)), scale4, bias4);
    const float4 fo0 = fma(float4(as_type<uchar4>(o0)), scale4, bias4);

    const uint e1 = ((b2.y & 0x0F0F0F0Fu) << 4u) | (d2.y & 0x0F0F0F0Fu);
    const uint o1 = (b2.y & 0xF0F0F0F0u) | ((d2.y >> 4u) & 0x0F0F0F0Fu);
    const float4 fe1 = fma(float4(as_type<uchar4>(e1)), scale4, bias4);
    const float4 fo1 = fma(float4(as_type<uchar4>(o1)), scale4, bias4);

    const uint4 out0 = uint4(
        uint(hm_f32_to_bf16_rne(fe0.x)) | (uint(hm_f32_to_bf16_rne(fo0.x)) << 16u),
        uint(hm_f32_to_bf16_rne(fe0.y)) | (uint(hm_f32_to_bf16_rne(fo0.y)) << 16u),
        uint(hm_f32_to_bf16_rne(fe0.z)) | (uint(hm_f32_to_bf16_rne(fo0.z)) << 16u),
        uint(hm_f32_to_bf16_rne(fe0.w)) | (uint(hm_f32_to_bf16_rne(fo0.w)) << 16u)
    );
    const uint4 out1 = uint4(
        uint(hm_f32_to_bf16_rne(fe1.x)) | (uint(hm_f32_to_bf16_rne(fo1.x)) << 16u),
        uint(hm_f32_to_bf16_rne(fe1.y)) | (uint(hm_f32_to_bf16_rne(fo1.y)) << 16u),
        uint(hm_f32_to_bf16_rne(fe1.z)) | (uint(hm_f32_to_bf16_rne(fo1.z)) << 16u),
        uint(hm_f32_to_bf16_rne(fe1.w)) | (uint(hm_f32_to_bf16_rne(fo1.w)) << 16u)
    );

    const size_t dst_idx = size_t(gid) * 8u + size_t(v) * 2u;
    out_u4[dst_idx + 0u] = out0;
    out_u4[dst_idx + 1u] = out1;
}

// High-bandwidth coalesced 4-bit Base-Only Progressive Dequant -> BF16 for Lite prefill NAX path.
// Reads ONLY W_base (32 B/group = 2x less weight traffic than 8-bit)!
// Dispatch: num_groups * 4 threads (TG = 256).
kernel void hm_dequant_affine4_prog_g64_fast(
    const device uint2* base_u2 [[buffer(0)]],
    const device HmScaleBias* sb_buf [[buffer(1)]],
    device uint4* out_u4 [[buffer(2)]],
    constant ProgLiteDequantArgs& args [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    const uint gid = tid >> 2u;
    if (gid >= args.num_groups) return;

    const uint v = tid & 3u;
    const uint2 b2 = base_u2[size_t(gid) * 4u + size_t(v)];

    const float2 sb = hm_unpack_sb(sb_buf[gid]);
    const float4 scale4 = float4(sb.x * args.s_mult);
    const float4 bias4  = float4(fma(args.b_shift, sb.x, sb.y));

    const uint e0 = b2.x & 0x0F0F0F0Fu;
    const uint o0 = (b2.x >> 4u) & 0x0F0F0F0Fu;
    const float4 fe0 = fma(float4(as_type<uchar4>(e0)), scale4, bias4);
    const float4 fo0 = fma(float4(as_type<uchar4>(o0)), scale4, bias4);

    const uint e1 = b2.y & 0x0F0F0F0Fu;
    const uint o1 = (b2.y >> 4u) & 0x0F0F0F0Fu;
    const float4 fe1 = fma(float4(as_type<uchar4>(e1)), scale4, bias4);
    const float4 fo1 = fma(float4(as_type<uchar4>(o1)), scale4, bias4);

    const uint4 out0 = uint4(
        uint(hm_f32_to_bf16_rne(fe0.x)) | (uint(hm_f32_to_bf16_rne(fo0.x)) << 16u),
        uint(hm_f32_to_bf16_rne(fe0.y)) | (uint(hm_f32_to_bf16_rne(fo0.y)) << 16u),
        uint(hm_f32_to_bf16_rne(fe0.z)) | (uint(hm_f32_to_bf16_rne(fo0.z)) << 16u),
        uint(hm_f32_to_bf16_rne(fe0.w)) | (uint(hm_f32_to_bf16_rne(fo0.w)) << 16u)
    );
    const uint4 out1 = uint4(
        uint(hm_f32_to_bf16_rne(fe1.x)) | (uint(hm_f32_to_bf16_rne(fo1.x)) << 16u),
        uint(hm_f32_to_bf16_rne(fe1.y)) | (uint(hm_f32_to_bf16_rne(fo1.y)) << 16u),
        uint(hm_f32_to_bf16_rne(fe1.z)) | (uint(hm_f32_to_bf16_rne(fo1.z)) << 16u),
        uint(hm_f32_to_bf16_rne(fe1.w)) | (uint(hm_f32_to_bf16_rne(fo1.w)) << 16u)
    );

    const size_t dst_idx = size_t(gid) * 8u + size_t(v) * 2u;
    out_u4[dst_idx + 0u] = out0;
    out_u4[dst_idx + 1u] = out1;
}

// Verification kernel: native MLX-compatible AFFINE4_G64 (32 B = 2 x uint4 + BF16 scale/bias) -> BF16
kernel void hm_dequant_affine4_g64(
    const device uint4* q_u4 [[buffer(0)]],
    const device HmScaleBias* sb_buf [[buffer(1)]],
    device ushort* out_bf16 [[buffer(2)]],
    constant uint& num_groups [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= num_groups) return;

    const uint4 b0 = q_u4[size_t(gid) * 2u + 0u];
    const uint4 b1 = q_u4[size_t(gid) * 2u + 1u];
    const float2 sb = hm_unpack_sb(sb_buf[gid]);
    const float scale = sb.x;
    const float bias  = sb.y;

    const uint words[8] = { b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w };
    device ushort* dst = out_bf16 + size_t(gid) * HM_GROUP_SIZE;
    #pragma unroll
    for (uint w = 0u; w < 8u; ++w) {
        const uint bw = words[w];
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            const uint q4 = (bw >> (i * 4u)) & 0xFu;
            dst[w * 8u + i] = hm_f32_to_bf16_rne(fma(float(q4), scale, bias));
        }
    }
}

constant float kDeqLm3[8] = {
    -2.152226f, -1.344201f, -0.756239f, -0.245214f,
     0.245163f,  0.756239f,  1.344201f,  2.152226f
};
constant float kDeqLm2[4] = {
    -1.510538f, -0.452865f, 0.452773f, 1.510458f
};

// Verification kernel: RHT_LM3_G64 (24 B = 4 x uint32 lo2 + 4 x uint16 hi1, 2 B BF16 scale) -> BF16 (rotated domain)
kernel void hm_dequant_rht_lm3_g64(
    const device uint* q_u32 [[buffer(0)]],
    const device ushort* sc_bf16 [[buffer(1)]],
    device ushort* out_bf16 [[buffer(2)]],
    constant uint& num_groups [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= num_groups) return;
    const device uint* grp = q_u32 + size_t(gid) * 6u;
    const device ushort* hi_arr = (const device ushort*)(grp + 4u);
    const float sc = as_type<float>(uint(sc_bf16[gid]) << 16u);
    device ushort* dst = out_bf16 + size_t(gid) * HM_GROUP_SIZE;

    #pragma unroll
    for (uint p = 0u; p < 4u; ++p) {
        const uint lo = grp[p];
        const uint hi = uint(hi_arr[p]);
        #pragma unroll
        for (uint i = 0u; i < 16u; ++i) {
            const uint q = ((lo >> (2u * i)) & 3u) | (((hi >> i) & 1u) << 2u);
            dst[p * 16u + i] = hm_f32_to_bf16_rne(kDeqLm3[q] * sc);
        }
    }
}

// Verification kernel: RHT_LM2_G64 (16 B = 4 x uint32 lo2, 2 B BF16 scale) -> BF16 (rotated domain)
kernel void hm_dequant_rht_lm2_g64(
    const device uint* q_u32 [[buffer(0)]],
    const device ushort* sc_bf16 [[buffer(1)]],
    device ushort* out_bf16 [[buffer(2)]],
    constant uint& num_groups [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= num_groups) return;
    const device uint* grp = q_u32 + size_t(gid) * 4u;
    const float sc = as_type<float>(uint(sc_bf16[gid]) << 16u);
    device ushort* dst = out_bf16 + size_t(gid) * HM_GROUP_SIZE;

    #pragma unroll
    for (uint p = 0u; p < 4u; ++p) {
        const uint lo = grp[p];
        #pragma unroll
        for (uint i = 0u; i < 16u; ++i) {
            const uint q = (lo >> (2u * i)) & 3u;
            dst[p * 16u + i] = hm_f32_to_bf16_rne(kDeqLm2[q] * sc);
        }
    }
}
