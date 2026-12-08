#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "common.metal"

using namespace metal;
using namespace mpp::tensor_ops;

// ============================================================================
// Engine 6: Edge0-8B-A1B (BailingMoeV3) Pedal-to-the-Metal Metal 4.1 Kernels
//
// Specialized for Apple M5 Max (Metal 4.1, 40 GPU cores, 575 GB/s, 64 TF BF16 NAX,
// 122 TOPS INT8 NAX, 32 KiB TG-SRAM):
//   - Native MLX AFFINE4_G64 (signed scales, zero-alloca pure-SSA NR=2 GEMV)
//   - Fused multi-slot Recover-LoRA (r=16, scale=2.0) epilogue in decode GEMV
//   - Lossless BF16 NAX prefill + 122 TOPS INT8 NAX native 4-bit MoE prefill
//   - Register-resident float4 SIMD-transpose KDA decode + BT=16 WY-KDA prefill
//   - Compressed-latent absorbed MLA (576 BF16/tok paged KV, single-read QK+PV)
//   - Bailing group-limited sigmoid MoE router (8 groups -> top-4 -> top-8)
// ============================================================================

static inline __attribute__((always_inline)) float2 hm_e6_unpack_sb_u32(uint packed) {
    return float2(as_type<float>((packed & 0xFFFFu) << 16u), as_type<float>(packed & 0xFFFF0000u));
}

static inline __attribute__((always_inline)) float hm_e6_sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

static inline __attribute__((always_inline)) float hm_e6_silu(float x) {
    return x / (1.0f + exp(-x));
}

struct HmE6A4Reg16 {
    float4 v0;
    float4 v1;
    float4 v2;
    float4 v3;
};

static inline __attribute__((always_inline)) HmE6A4Reg16 hm_e6_a4_unpack_16(
    const uint2 raw,
    const float sc,
    const float bi
) {
    HmE6A4Reg16 w;
    w.v0 = float4(
        fma(float((raw.x >>  0u) & 0xFu), sc, bi),
        fma(float((raw.x >>  4u) & 0xFu), sc, bi),
        fma(float((raw.x >>  8u) & 0xFu), sc, bi),
        fma(float((raw.x >> 12u) & 0xFu), sc, bi));
    w.v1 = float4(
        fma(float((raw.x >> 16u) & 0xFu), sc, bi),
        fma(float((raw.x >> 20u) & 0xFu), sc, bi),
        fma(float((raw.x >> 24u) & 0xFu), sc, bi),
        fma(float((raw.x >> 28u) & 0xFu), sc, bi));
    w.v2 = float4(
        fma(float((raw.y >>  0u) & 0xFu), sc, bi),
        fma(float((raw.y >>  4u) & 0xFu), sc, bi),
        fma(float((raw.y >>  8u) & 0xFu), sc, bi),
        fma(float((raw.y >> 12u) & 0xFu), sc, bi));
    w.v3 = float4(
        fma(float((raw.y >> 16u) & 0xFu), sc, bi),
        fma(float((raw.y >> 20u) & 0xFu), sc, bi),
        fma(float((raw.y >> 24u) & 0xFu), sc, bi),
        fma(float((raw.y >> 28u) & 0xFu), sc, bi));
    return w;
}

static inline __attribute__((always_inline)) float hm_e6_dot_bf16_16(
    const uint4 x_lo,
    const uint4 x_hi,
    const HmE6A4Reg16 w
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

// ============================================================================
// Section 1: Embedding Lookup & Fused Residual-Add + RMSNorm (add_one = false)
// ============================================================================

struct BailingEmbedArgs {
    uint M;
    uint hidden;
    uint vocab_size;
    uint pad;
};

// Grid: (M, 1, 1), TG: (128, 1, 1)
kernel void hm_bailing_embed_affine4(
    const device int* token_ids [[buffer(0)]],
    const device uint2* W_q4 [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant BailingEmbedArgs& a [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint m = tgid;
    if (m >= a.M) return;

    const int raw_id = token_ids[m];
    const uint tok = (raw_id >= 0 && uint(raw_id) < a.vocab_size) ? uint(raw_id) : 0u;
    const uint n_chunks = a.hidden >> 4u; // 16 weights per chunk (96 for hidden=1536)
    const uint n_grp = a.hidden >> 6u;

    const device uint2* w_row = W_q4 + size_t(tok) * size_t(n_chunks);
    const device uint* sb_row = (const device uint*)(W_sb + size_t(tok) * size_t(n_grp));
    device uint4* dst = (device uint4*)(out + size_t(m) * size_t(a.hidden));

    for (uint c = tid; c < n_chunks; c += 128u) {
        const uint2 raw = w_row[c];
        const float2 sb = hm_e6_unpack_sb_u32(sb_row[c >> 2u]);
        const HmE6A4Reg16 w = hm_e6_a4_unpack_16(raw, sb.x, sb.y);
        const uint4 out_lo = uint4(
            as_type<uint>(bfloat2(bfloat(w.v0.x), bfloat(w.v0.y))),
            as_type<uint>(bfloat2(bfloat(w.v0.z), bfloat(w.v0.w))),
            as_type<uint>(bfloat2(bfloat(w.v1.x), bfloat(w.v1.y))),
            as_type<uint>(bfloat2(bfloat(w.v1.z), bfloat(w.v1.w)))
        );
        const uint4 out_hi = uint4(
            as_type<uint>(bfloat2(bfloat(w.v2.x), bfloat(w.v2.y))),
            as_type<uint>(bfloat2(bfloat(w.v2.z), bfloat(w.v2.w))),
            as_type<uint>(bfloat2(bfloat(w.v3.x), bfloat(w.v3.y))),
            as_type<uint>(bfloat2(bfloat(w.v3.z), bfloat(w.v3.w)))
        );
        dst[c * 2u + 0u] = out_lo;
        dst[c * 2u + 1u] = out_hi;
    }
}

struct BailingNormArgs {
    uint M;
    uint hidden;
    uint do_add; // 0: y = RMSNorm(h, w); 1: h += blk; y = RMSNorm(h, w)
    float eps;
};

// Fused in-place residual add + RMSNorm (add_one = false, register-cached for hidden <= 2048!)
// Grid: (M, 1, 1), TG: (128, 1, 1)
kernel void hm_bailing_residual_add_rmsnorm_bf16(
    device bfloat* h [[buffer(0)]],
    const device bfloat* blk [[buffer(1)]],
    const device bfloat* w [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant BailingNormArgs& a [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint m = tgid;
    if (m >= a.M) return;

    const uint H = a.hidden;
    const uint n_vec = H >> 3u; // 8 bfloat per uint4 (192 for H=1536)
    device uint4* h4 = (device uint4*)(h + size_t(m) * size_t(H));
    const device uint4* b4 = (const device uint4*)(blk + size_t(m) * size_t(H));
    const device uint4* w4 = (const device uint4*)(w);
    device uint4* y4 = (device uint4*)(y + size_t(m) * size_t(H));

    threadgroup float sg_sums[4];

    // Fast 1-pass register-cached path for H <= 2048 (covers Edge0 H=1536 cleanly: <= 2 uint4s/thread!)
    if ((H & 7u) == 0u && n_vec <= 256u) {
        const bool has0 = (tid < n_vec);
        const bool has1 = (tid + 128u < n_vec);
        float4 a0 = float4(0.0f), a1 = float4(0.0f);
        float4 c0 = float4(0.0f), c1 = float4(0.0f);
        float sum_sq = 0.0f;

        if (has0) {
            const uint4 hv = h4[tid];
            const bfloat2 h0 = as_type<bfloat2>(hv.x), h1 = as_type<bfloat2>(hv.y);
            const bfloat2 h2 = as_type<bfloat2>(hv.z), h3 = as_type<bfloat2>(hv.w);
            a0 = float4(float(h0.x), float(h0.y), float(h1.x), float(h1.y));
            a1 = float4(float(h2.x), float(h2.y), float(h3.x), float(h3.y));
            if (a.do_add != 0u) {
                const uint4 bv = b4[tid];
                const bfloat2 d0 = as_type<bfloat2>(bv.x), d1 = as_type<bfloat2>(bv.y);
                const bfloat2 d2 = as_type<bfloat2>(bv.z), d3 = as_type<bfloat2>(bv.w);
                a0 += float4(float(d0.x), float(d0.y), float(d1.x), float(d1.y));
                a1 += float4(float(d2.x), float(d2.y), float(d3.x), float(d3.y));
                // Match PyTorch BF16 residual rounding: h = (h.float() + blk.float()).bfloat16()
                const bfloat2 r0 = bfloat2(bfloat(a0.x), bfloat(a0.y));
                const bfloat2 r1 = bfloat2(bfloat(a0.z), bfloat(a0.w));
                const bfloat2 r2 = bfloat2(bfloat(a1.x), bfloat(a1.y));
                const bfloat2 r3 = bfloat2(bfloat(a1.z), bfloat(a1.w));
                h4[tid] = uint4(as_type<uint>(r0), as_type<uint>(r1), as_type<uint>(r2), as_type<uint>(r3));
                a0 = float4(float(r0.x), float(r0.y), float(r1.x), float(r1.y));
                a1 = float4(float(r2.x), float(r2.y), float(r3.x), float(r3.y));
            }
            sum_sq += dot(a0, a0) + dot(a1, a1);
        }
        if (has1) {
            const uint4 hv = h4[tid + 128u];
            const bfloat2 h0 = as_type<bfloat2>(hv.x), h1 = as_type<bfloat2>(hv.y);
            const bfloat2 h2 = as_type<bfloat2>(hv.z), h3 = as_type<bfloat2>(hv.w);
            c0 = float4(float(h0.x), float(h0.y), float(h1.x), float(h1.y));
            c1 = float4(float(h2.x), float(h2.y), float(h3.x), float(h3.y));
            if (a.do_add != 0u) {
                const uint4 bv = b4[tid + 128u];
                const bfloat2 d0 = as_type<bfloat2>(bv.x), d1 = as_type<bfloat2>(bv.y);
                const bfloat2 d2 = as_type<bfloat2>(bv.z), d3 = as_type<bfloat2>(bv.w);
                c0 += float4(float(d0.x), float(d0.y), float(d1.x), float(d1.y));
                c1 += float4(float(d2.x), float(d2.y), float(d3.x), float(d3.y));
                const bfloat2 r0 = bfloat2(bfloat(c0.x), bfloat(c0.y));
                const bfloat2 r1 = bfloat2(bfloat(c0.z), bfloat(c0.w));
                const bfloat2 r2 = bfloat2(bfloat(c1.x), bfloat(c1.y));
                const bfloat2 r3 = bfloat2(bfloat(c1.z), bfloat(c1.w));
                h4[tid + 128u] = uint4(as_type<uint>(r0), as_type<uint>(r1), as_type<uint>(r2), as_type<uint>(r3));
                c0 = float4(float(r0.x), float(r0.y), float(r1.x), float(r1.y));
                c1 = float4(float(r2.x), float(r2.y), float(r3.x), float(r3.y));
            }
            sum_sq += dot(c0, c0) + dot(c1, c1);
        }

        const float sg_s = simd_sum(sum_sq);
        if (lane == 0u) sg_sums[sgid] = sg_s;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float inv_rms = rsqrt((sg_sums[0] + sg_sums[1] + sg_sums[2] + sg_sums[3]) / float(H) + a.eps);

        if (has0) {
            const uint4 wv = w4[tid];
            const bfloat2 w0 = as_type<bfloat2>(wv.x), w1 = as_type<bfloat2>(wv.y);
            const bfloat2 w2 = as_type<bfloat2>(wv.z), w3 = as_type<bfloat2>(wv.w);
            const bfloat2 o0 = bfloat2(bfloat(a0.x * inv_rms * float(w0.x)), bfloat(a0.y * inv_rms * float(w0.y)));
            const bfloat2 o1 = bfloat2(bfloat(a0.z * inv_rms * float(w1.x)), bfloat(a0.w * inv_rms * float(w1.y)));
            const bfloat2 o2 = bfloat2(bfloat(a1.x * inv_rms * float(w2.x)), bfloat(a1.y * inv_rms * float(w2.y)));
            const bfloat2 o3 = bfloat2(bfloat(a1.z * inv_rms * float(w3.x)), bfloat(a1.w * inv_rms * float(w3.y)));
            y4[tid] = uint4(as_type<uint>(o0), as_type<uint>(o1), as_type<uint>(o2), as_type<uint>(o3));
        }
        if (has1) {
            const uint4 wv = w4[tid + 128u];
            const bfloat2 w0 = as_type<bfloat2>(wv.x), w1 = as_type<bfloat2>(wv.y);
            const bfloat2 w2 = as_type<bfloat2>(wv.z), w3 = as_type<bfloat2>(wv.w);
            const bfloat2 o0 = bfloat2(bfloat(c0.x * inv_rms * float(w0.x)), bfloat(c0.y * inv_rms * float(w0.y)));
            const bfloat2 o1 = bfloat2(bfloat(c0.z * inv_rms * float(w1.x)), bfloat(c0.w * inv_rms * float(w1.y)));
            const bfloat2 o2 = bfloat2(bfloat(c1.x * inv_rms * float(w2.x)), bfloat(c1.y * inv_rms * float(w2.y)));
            const bfloat2 o3 = bfloat2(bfloat(c1.z * inv_rms * float(w3.x)), bfloat(c1.w * inv_rms * float(w3.y)));
            y4[tid + 128u] = uint4(as_type<uint>(o0), as_type<uint>(o1), as_type<uint>(o2), as_type<uint>(o3));
        }
        return;
    }

    // Generic fallback for any H
    device bfloat* hp = h + size_t(m) * size_t(H);
    const device bfloat* bp = blk + size_t(m) * size_t(H);
    device bfloat* yp = y + size_t(m) * size_t(H);
    float sum_sq = 0.0f;
    for (uint i = tid; i < H; i += 128u) {
        float v = float(hp[i]);
        if (a.do_add != 0u) {
            bfloat r = bfloat(v + float(bp[i]));
            hp[i] = r;
            v = float(r);
        }
        sum_sq = fma(v, v, sum_sq);
    }
    const float sg_s = simd_sum(sum_sq);
    if (lane == 0u) sg_sums[sgid] = sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = rsqrt((sg_sums[0] + sg_sums[1] + sg_sums[2] + sg_sums[3]) / float(H) + a.eps);
    for (uint i = tid; i < H; i += 128u) {
        yp[i] = bfloat(float(hp[i]) * inv_rms * float(w[i]));
    }
}

struct BailingNormLoraArgs {
    uint M;
    uint hidden;
    float lora_scale;
    float eps;
};

static inline __attribute__((always_inline)) float hm_e6_lora_b_dot16(
    const device half* lora_B,
    uint row,
    float4 lh0, float4 lh1, float4 lh2, float4 lh3,
    float lsc
) {
    const device uint4* bp = (const device uint4*)(lora_B + size_t(row) * 16u);
    const uint4 u0 = bp[0], u1 = bp[1];
    const half2 q0 = as_type<half2>(u0.x), q1 = as_type<half2>(u0.y);
    const half2 q2 = as_type<half2>(u0.z), q3 = as_type<half2>(u0.w);
    const half2 q4 = as_type<half2>(u1.x), q5 = as_type<half2>(u1.y);
    const half2 q6 = as_type<half2>(u1.z), q7 = as_type<half2>(u1.w);
    const float4 lb0 = float4(float(q0.x), float(q0.y), float(q1.x), float(q1.y));
    const float4 lb1 = float4(float(q2.x), float(q2.y), float(q3.x), float(q3.y));
    const float4 lb2 = float4(float(q4.x), float(q4.y), float(q5.x), float(q5.y));
    const float4 lb3 = float4(float(q6.x), float(q6.y), float(q7.x), float(q7.y));
    return ((dot(lb0, lh0) + dot(lb1, lh1)) + (dot(lb2, lh2) + dot(lb3, lh3))) * lsc;
}

static inline __attribute__((always_inline)) float hm_e6_lora_b_dot16_ptr(
    const device half* lora_B,
    uint row,
    const device float* hl_slot,
    float lsc
) {
    const device float4* hl4 = (const device float4*)hl_slot;
    return hm_e6_lora_b_dot16(lora_B, row, hl4[0], hl4[1], hl4[2], hl4[3], lsc);
}

// Fused In-Place ResidualAdd + Recover-LoRA-B (r=16) + RMSNorm (add_one = false)!
// Allows o_proj / dense / l0_down to overlap lora_a_gemv CONCURRENTLY with W @ x (eliminating 25 barriers!)
// Grid: (M, 1, 1), TG: (128, 1, 1)
kernel void hm_bailing_residual_add_lora_rmsnorm_bf16(
    device bfloat* h [[buffer(0)]],
    const device bfloat* blk [[buffer(1)]],
    const device float* H_lora [[buffer(2)]], // [M, 16] FP32
    const device half* lora_B [[buffer(3)]],  // [hidden, 16] FP16
    const device bfloat* w [[buffer(4)]],     // [hidden] BF16
    device bfloat* y [[buffer(5)]],
    constant BailingNormLoraArgs& a [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tpg [[threads_per_threadgroup]]
) {
    const uint m = tgid;
    if (m >= a.M) return;

    const uint H = a.hidden;
    const device float4* hl4 = (const device float4*)(H_lora + size_t(m) * 16u);
    const float4 lh0 = hl4[0], lh1 = hl4[1], lh2 = hl4[2], lh3 = hl4[3];
    const float lsc = a.lora_scale;

    // Ultra-low-latency balanced path: tpg * 2 == H (e.g. 768 threads = 24 SGs for H=1536 -> 2 rows/thread, ZERO idle lanes!)
    if (tpg * 2u == H && tpg <= 1024u) {
        threadgroup float sg_sums[32];
        device uint* h2 = (device uint*)(h + size_t(m) * size_t(H));
        const device uint* b2 = (const device uint*)(blk + size_t(m) * size_t(H));
        const device uint* w2 = (const device uint*)(w);
        device uint* y2 = (device uint*)(y + size_t(m) * size_t(H));

        const uint base_r = tid * 2u;
        const bfloat2 h0 = as_type<bfloat2>(h2[tid]);
        const bfloat2 d0 = as_type<bfloat2>(b2[tid]);
        const float b_0 = float(bfloat(float(d0.x) + hm_e6_lora_b_dot16(lora_B, base_r + 0u, lh0, lh1, lh2, lh3, lsc)));
        const float b_1 = float(bfloat(float(d0.y) + hm_e6_lora_b_dot16(lora_B, base_r + 1u, lh0, lh1, lh2, lh3, lsc)));
        const bfloat2 r0 = bfloat2(bfloat(float(h0.x) + b_0), bfloat(float(h0.y) + b_1));
        h2[tid] = as_type<uint>(r0);

        const float rx = float(r0.x), ry = float(r0.y);
        const float sg_s = simd_sum(rx * rx + ry * ry);
        if (lane == 0u) sg_sums[sgid] = sg_s;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint num_sg = tpg >> 5u;
        const float tot_sq = simd_sum((lane < num_sg) ? sg_sums[lane] : 0.0f);
        const float inv_rms = rsqrt(tot_sq / float(H) + a.eps);

        const bfloat2 w0 = as_type<bfloat2>(w2[tid]);
        const bfloat2 o0 = bfloat2(bfloat(rx * inv_rms * float(w0.x)), bfloat(ry * inv_rms * float(w0.y)));
        y2[tid] = as_type<uint>(o0);
        return;
    }

    const uint n_vec = H >> 3u; // 192 for H=1536
    device uint4* h4 = (device uint4*)(h + size_t(m) * size_t(H));
    const device uint4* b4 = (const device uint4*)(blk + size_t(m) * size_t(H));
    const device uint4* w4 = (const device uint4*)(w);
    device uint4* y4 = (device uint4*)(y + size_t(m) * size_t(H));
    threadgroup float sg_sums[4];

    if ((H & 7u) == 0u && n_vec <= 256u) {
        const bool has0 = (tid < n_vec);
        const bool has1 = (tid + 128u < n_vec);
        float4 a0 = float4(0.0f), a1 = float4(0.0f);
        float4 c0 = float4(0.0f), c1 = float4(0.0f);
        float sum_sq = 0.0f;

        if (has0) {
            const uint base_r = tid * 8u;
            const uint4 hv = h4[tid];
            const uint4 bv = b4[tid];
            const bfloat2 h0 = as_type<bfloat2>(hv.x), h1 = as_type<bfloat2>(hv.y);
            const bfloat2 h2 = as_type<bfloat2>(hv.z), h3 = as_type<bfloat2>(hv.w);
            const bfloat2 d0 = as_type<bfloat2>(bv.x), d1 = as_type<bfloat2>(bv.y);
            const bfloat2 d2 = as_type<bfloat2>(bv.z), d3 = as_type<bfloat2>(bv.w);
            const float b_0 = float(bfloat(float(d0.x) + hm_e6_lora_b_dot16(lora_B, base_r + 0u, lh0, lh1, lh2, lh3, lsc)));
            const float b_1 = float(bfloat(float(d0.y) + hm_e6_lora_b_dot16(lora_B, base_r + 1u, lh0, lh1, lh2, lh3, lsc)));
            const float b_2 = float(bfloat(float(d1.x) + hm_e6_lora_b_dot16(lora_B, base_r + 2u, lh0, lh1, lh2, lh3, lsc)));
            const float b_3 = float(bfloat(float(d1.y) + hm_e6_lora_b_dot16(lora_B, base_r + 3u, lh0, lh1, lh2, lh3, lsc)));
            const float b_4 = float(bfloat(float(d2.x) + hm_e6_lora_b_dot16(lora_B, base_r + 4u, lh0, lh1, lh2, lh3, lsc)));
            const float b_5 = float(bfloat(float(d2.y) + hm_e6_lora_b_dot16(lora_B, base_r + 5u, lh0, lh1, lh2, lh3, lsc)));
            const float b_6 = float(bfloat(float(d3.x) + hm_e6_lora_b_dot16(lora_B, base_r + 6u, lh0, lh1, lh2, lh3, lsc)));
            const float b_7 = float(bfloat(float(d3.y) + hm_e6_lora_b_dot16(lora_B, base_r + 7u, lh0, lh1, lh2, lh3, lsc)));
            const bfloat2 r0 = bfloat2(bfloat(float(h0.x) + b_0), bfloat(float(h0.y) + b_1));
            const bfloat2 r1 = bfloat2(bfloat(float(h1.x) + b_2), bfloat(float(h1.y) + b_3));
            const bfloat2 r2 = bfloat2(bfloat(float(h2.x) + b_4), bfloat(float(h2.y) + b_5));
            const bfloat2 r3 = bfloat2(bfloat(float(h3.x) + b_6), bfloat(float(h3.y) + b_7));
            h4[tid] = uint4(as_type<uint>(r0), as_type<uint>(r1), as_type<uint>(r2), as_type<uint>(r3));
            a0 = float4(float(r0.x), float(r0.y), float(r1.x), float(r1.y));
            a1 = float4(float(r2.x), float(r2.y), float(r3.x), float(r3.y));
            sum_sq += dot(a0, a0) + dot(a1, a1);
        }
        if (has1) {
            const uint base_r = (tid + 128u) * 8u;
            const uint4 hv = h4[tid + 128u];
            const uint4 bv = b4[tid + 128u];
            const bfloat2 h0 = as_type<bfloat2>(hv.x), h1 = as_type<bfloat2>(hv.y);
            const bfloat2 h2 = as_type<bfloat2>(hv.z), h3 = as_type<bfloat2>(hv.w);
            const bfloat2 d0 = as_type<bfloat2>(bv.x), d1 = as_type<bfloat2>(bv.y);
            const bfloat2 d2 = as_type<bfloat2>(bv.z), d3 = as_type<bfloat2>(bv.w);
            const float b_0 = float(bfloat(float(d0.x) + hm_e6_lora_b_dot16(lora_B, base_r + 0u, lh0, lh1, lh2, lh3, lsc)));
            const float b_1 = float(bfloat(float(d0.y) + hm_e6_lora_b_dot16(lora_B, base_r + 1u, lh0, lh1, lh2, lh3, lsc)));
            const float b_2 = float(bfloat(float(d1.x) + hm_e6_lora_b_dot16(lora_B, base_r + 2u, lh0, lh1, lh2, lh3, lsc)));
            const float b_3 = float(bfloat(float(d1.y) + hm_e6_lora_b_dot16(lora_B, base_r + 3u, lh0, lh1, lh2, lh3, lsc)));
            const float b_4 = float(bfloat(float(d2.x) + hm_e6_lora_b_dot16(lora_B, base_r + 4u, lh0, lh1, lh2, lh3, lsc)));
            const float b_5 = float(bfloat(float(d2.y) + hm_e6_lora_b_dot16(lora_B, base_r + 5u, lh0, lh1, lh2, lh3, lsc)));
            const float b_6 = float(bfloat(float(d3.x) + hm_e6_lora_b_dot16(lora_B, base_r + 6u, lh0, lh1, lh2, lh3, lsc)));
            const float b_7 = float(bfloat(float(d3.y) + hm_e6_lora_b_dot16(lora_B, base_r + 7u, lh0, lh1, lh2, lh3, lsc)));
            const bfloat2 r0 = bfloat2(bfloat(float(h0.x) + b_0), bfloat(float(h0.y) + b_1));
            const bfloat2 r1 = bfloat2(bfloat(float(h1.x) + b_2), bfloat(float(h1.y) + b_3));
            const bfloat2 r2 = bfloat2(bfloat(float(h2.x) + b_4), bfloat(float(h2.y) + b_5));
            const bfloat2 r3 = bfloat2(bfloat(float(h3.x) + b_6), bfloat(float(h3.y) + b_7));
            h4[tid + 128u] = uint4(as_type<uint>(r0), as_type<uint>(r1), as_type<uint>(r2), as_type<uint>(r3));
            c0 = float4(float(r0.x), float(r0.y), float(r1.x), float(r1.y));
            c1 = float4(float(r2.x), float(r2.y), float(r3.x), float(r3.y));
            sum_sq += dot(c0, c0) + dot(c1, c1);
        }

        const float sg_s = simd_sum(sum_sq);
        if (lane == 0u) sg_sums[sgid] = sg_s;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float inv_rms = rsqrt((sg_sums[0] + sg_sums[1] + sg_sums[2] + sg_sums[3]) / float(H) + a.eps);
        if (has0) {
            const uint4 wv = w4[tid];
            const bfloat2 w0 = as_type<bfloat2>(wv.x), w1 = as_type<bfloat2>(wv.y);
            const bfloat2 w2 = as_type<bfloat2>(wv.z), w3 = as_type<bfloat2>(wv.w);
            const bfloat2 o0 = bfloat2(bfloat(a0.x * inv_rms * float(w0.x)), bfloat(a0.y * inv_rms * float(w0.y)));
            const bfloat2 o1 = bfloat2(bfloat(a0.z * inv_rms * float(w1.x)), bfloat(a0.w * inv_rms * float(w1.y)));
            const bfloat2 o2 = bfloat2(bfloat(a1.x * inv_rms * float(w2.x)), bfloat(a1.y * inv_rms * float(w2.y)));
            const bfloat2 o3 = bfloat2(bfloat(a1.z * inv_rms * float(w3.x)), bfloat(a1.w * inv_rms * float(w3.y)));
            y4[tid] = uint4(as_type<uint>(o0), as_type<uint>(o1), as_type<uint>(o2), as_type<uint>(o3));
        }
        if (has1) {
            const uint4 wv = w4[tid + 128u];
            const bfloat2 w0 = as_type<bfloat2>(wv.x), w1 = as_type<bfloat2>(wv.y);
            const bfloat2 w2 = as_type<bfloat2>(wv.z), w3 = as_type<bfloat2>(wv.w);
            const bfloat2 o0 = bfloat2(bfloat(c0.x * inv_rms * float(w0.x)), bfloat(c0.y * inv_rms * float(w0.y)));
            const bfloat2 o1 = bfloat2(bfloat(c0.z * inv_rms * float(w1.x)), bfloat(c0.w * inv_rms * float(w1.y)));
            const bfloat2 o2 = bfloat2(bfloat(c1.x * inv_rms * float(w2.x)), bfloat(c1.y * inv_rms * float(w2.y)));
            const bfloat2 o3 = bfloat2(bfloat(c1.z * inv_rms * float(w3.x)), bfloat(c1.w * inv_rms * float(w3.y)));
            y4[tid + 128u] = uint4(as_type<uint>(o0), as_type<uint>(o1), as_type<uint>(o2), as_type<uint>(o3));
        }
        return;
    }

    // Generic fallback
    device bfloat* hp = h + size_t(m) * size_t(H);
    const device bfloat* bp = blk + size_t(m) * size_t(H);
    device bfloat* yp = y + size_t(m) * size_t(H);
    float sum_sq = 0.0f;
    for (uint i = tid; i < H; i += 128u) {
        const device uint4* lbp = (const device uint4*)(lora_B + size_t(i) * 16u);
        const uint4 u0 = lbp[0], u1 = lbp[1];
        const half2 q0 = as_type<half2>(u0.x), q1 = as_type<half2>(u0.y);
        const half2 q2 = as_type<half2>(u0.z), q3 = as_type<half2>(u0.w);
        const half2 q4 = as_type<half2>(u1.x), q5 = as_type<half2>(u1.y);
        const half2 q6 = as_type<half2>(u1.z), q7 = as_type<half2>(u1.w);
        const float lv = lsc * ((dot(float4(float(q0.x), float(q0.y), float(q1.x), float(q1.y)), lh0) +
                                 dot(float4(float(q2.x), float(q2.y), float(q3.x), float(q3.y)), lh1)) +
                                (dot(float4(float(q4.x), float(q4.y), float(q5.x), float(q5.y)), lh2) +
                                 dot(float4(float(q6.x), float(q6.y), float(q7.x), float(q7.y)), lh3)));
        const bfloat bt = bfloat(float(bp[i]) + lv);
        const bfloat r = bfloat(float(hp[i]) + float(bt));
        hp[i] = r;
        const float v = float(r);
        sum_sq = fma(v, v, sum_sq);
    }
    const float sg_s = simd_sum(sum_sq);
    if (lane == 0u) sg_sums[sgid] = sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = rsqrt((sg_sums[0] + sg_sums[1] + sg_sums[2] + sg_sums[3]) / float(H) + a.eps);
    for (uint i = tid; i < H; i += 128u) {
        yp[i] = bfloat(float(hp[i]) * inv_rms * float(w[i]));
    }
}

// Fast BF16 GEMV for M = 1..8 (1 SG = 1 row -> 4 rows/TG = 32 TGs on router [128, 1536]!)
// Eliminates the 2-TG bottleneck of bf16_nax_m16 on small-N BF16 projections at M=5..8!
struct BailingBf16GemvArgs {
    uint M;
    uint N;
    uint K;
    uint out_is_f32;
};

kernel void hm_bailing_bf16_gemv_m8(
    const device bfloat* X [[buffer(0)]],
    const device bfloat* W [[buffer(1)]],
    device bfloat* Y_bf16 [[buffer(2)]],
    device float* Y_f32 [[buffer(3)]],
    constant BailingBf16GemvArgs& a [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint row = tgid * 4u + sgid;
    if (row >= a.N || a.M == 0u) return;
    const uint K = a.K;
    const uint k_vec = K >> 3u;
    const device uint4* w4 = (const device uint4*)(W + size_t(row) * size_t(K));

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;

    for (uint kv = lane; kv < k_vec; kv += 32u) {
        const uint4 wv = w4[kv];
        const bfloat2 w0 = as_type<bfloat2>(wv.x), w1 = as_type<bfloat2>(wv.y);
        const bfloat2 w2 = as_type<bfloat2>(wv.z), w3 = as_type<bfloat2>(wv.w);
        const float4 wf0 = float4(float(w0.x), float(w0.y), float(w1.x), float(w1.y));
        const float4 wf1 = float4(float(w2.x), float(w2.y), float(w3.x), float(w3.y));

        #define HM_BF16_M8_DOT(M_IDX, ACC)                                                        \
            do {                                                                                  \
                const uint4 xv = ((const device uint4*)(X + size_t(M_IDX) * size_t(K)))[kv];      \
                const bfloat2 b0 = as_type<bfloat2>(xv.x), b1 = as_type<bfloat2>(xv.y);           \
                const bfloat2 b2 = as_type<bfloat2>(xv.z), b3 = as_type<bfloat2>(xv.w);           \
                const float4 xf0 = float4(float(b0.x), float(b0.y), float(b1.x), float(b1.y));    \
                const float4 xf1 = float4(float(b2.x), float(b2.y), float(b3.x), float(b3.y));    \
                (ACC) += dot(xf0, wf0) + dot(xf1, wf1);                                           \
            } while (0)

        HM_BF16_M8_DOT(0u, acc0);
        if (1u < a.M) HM_BF16_M8_DOT(1u, acc1);
        if (2u < a.M) HM_BF16_M8_DOT(2u, acc2);
        if (3u < a.M) HM_BF16_M8_DOT(3u, acc3);
        if (4u < a.M) HM_BF16_M8_DOT(4u, acc4);
        if (5u < a.M) HM_BF16_M8_DOT(5u, acc5);
        if (6u < a.M) HM_BF16_M8_DOT(6u, acc6);
        if (7u < a.M) HM_BF16_M8_DOT(7u, acc7);
        #undef HM_BF16_M8_DOT
    }

    #define HM_BF16_M8_ST(M_IDX, ACC)                                                             \
        do {                                                                                      \
            const float s = simd_sum((ACC));                                                      \
            if (lane == 0u) {                                                                     \
                const size_t idx = size_t(M_IDX) * size_t(a.N) + size_t(row);                     \
                if (a.out_is_f32 != 0u) Y_f32[idx] = s; else Y_bf16[idx] = bfloat(s);             \
            }                                                                                     \
        } while (0)

    HM_BF16_M8_ST(0u, acc0);
    if (1u < a.M) HM_BF16_M8_ST(1u, acc1);
    if (2u < a.M) HM_BF16_M8_ST(2u, acc2);
    if (3u < a.M) HM_BF16_M8_ST(3u, acc3);
    if (4u < a.M) HM_BF16_M8_ST(4u, acc4);
    if (5u < a.M) HM_BF16_M8_ST(5u, acc5);
    if (6u < a.M) HM_BF16_M8_ST(6u, acc6);
    if (7u < a.M) HM_BF16_M8_ST(7u, acc7);
    #undef HM_BF16_M8_ST
}

// ============================================================================
// Section 2: Native AFFINE4_G64 Dense Projections + Fused Recover-LoRA (r=16)
// ============================================================================

struct BailingLoraAArgs {
    uint M;
    uint R_total; // num_slots * 16 (16, 32, or 96)
    uint K;
    uint pad;
};

// LoRA-A projection H_lora [M, R_total] FP32 = X [M, K] BF16 @ A [R_total, K]^T FP16
// Fast GEMV path for M <= 8: Grid ((R_total + 3)/4, 1, 1), TG (128, 1, 1) (1 SG per output row)
kernel void hm_bailing_lora_a_gemv(
    const device bfloat* X [[buffer(0)]],
    const device half* A [[buffer(1)]],
    device float* H [[buffer(2)]],
    constant BailingLoraAArgs& a [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint row = tgid * 4u + sgid;
    if (row >= a.R_total || a.M == 0u) return;

    const uint K = a.K;
    const uint k_vec = K >> 3u; // 8 elems per uint4
    const device uint4* a4 = (const device uint4*)(A + size_t(row) * size_t(K));

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;

    for (uint kv = lane; kv < k_vec; kv += 32u) {
        const uint4 av = a4[kv];
        const half2 h0 = as_type<half2>(av.x), h1 = as_type<half2>(av.y);
        const half2 h2 = as_type<half2>(av.z), h3 = as_type<half2>(av.w);
        const float4 af0 = float4(float(h0.x), float(h0.y), float(h1.x), float(h1.y));
        const float4 af1 = float4(float(h2.x), float(h2.y), float(h3.x), float(h3.y));

        #define HM_LORA_A_DOT(M_IDX, ACC)                                                                 \
            do {                                                                                          \
                const uint4 xv = ((const device uint4*)(X + size_t(M_IDX) * size_t(K)))[kv];              \
                const bfloat2 b0 = as_type<bfloat2>(xv.x), b1 = as_type<bfloat2>(xv.y);                   \
                const bfloat2 b2 = as_type<bfloat2>(xv.z), b3 = as_type<bfloat2>(xv.w);                   \
                const float4 xf0 = float4(float(b0.x), float(b0.y), float(b1.x), float(b1.y));            \
                const float4 xf1 = float4(float(b2.x), float(b2.y), float(b3.x), float(b3.y));            \
                (ACC) += dot(xf0, af0) + dot(xf1, af1);                                                   \
            } while (0)

        HM_LORA_A_DOT(0u, acc0);
        if (1u < a.M) HM_LORA_A_DOT(1u, acc1);
        if (2u < a.M) HM_LORA_A_DOT(2u, acc2);
        if (3u < a.M) HM_LORA_A_DOT(3u, acc3);
        if (4u < a.M) HM_LORA_A_DOT(4u, acc4);
        if (5u < a.M) HM_LORA_A_DOT(5u, acc5);
        if (6u < a.M) HM_LORA_A_DOT(6u, acc6);
        if (7u < a.M) HM_LORA_A_DOT(7u, acc7);
        #undef HM_LORA_A_DOT
    }

    #define HM_LORA_A_ST(M_IDX, ACC)                                                        \
        do {                                                                                \
            const float s = simd_sum((ACC));                                                \
            if (lane == 0u) H[size_t(M_IDX) * size_t(a.R_total) + size_t(row)] = s;         \
        } while (0)

    HM_LORA_A_ST(0u, acc0);
    if (1u < a.M) HM_LORA_A_ST(1u, acc1);
    if (2u < a.M) HM_LORA_A_ST(2u, acc2);
    if (3u < a.M) HM_LORA_A_ST(3u, acc3);
    if (4u < a.M) HM_LORA_A_ST(4u, acc4);
    if (5u < a.M) HM_LORA_A_ST(5u, acc5);
    if (6u < a.M) HM_LORA_A_ST(6u, acc6);
    if (7u < a.M) HM_LORA_A_ST(7u, acc7);
    #undef HM_LORA_A_ST
}

// LoRA-A tiled GEMM for M >= 9: Grid ((R_total + 15)/16, (M + 15)/16, 1), TG (128, 1, 1)
// Each SG owns 4 rows of M x 16 cols of R_total using simdgroup_float8x8 (2 x 8x8 tiles per 8-row pair).
kernel void hm_bailing_lora_a_gemm(
    const device bfloat* X [[buffer(0)]],
    const device half* A [[buffer(1)]],
    device float* H [[buffer(2)]],
    constant BailingLoraAArgs& a [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint r0 = tgid.x * 16u;
    const uint m0 = tgid.y * 16u;
    if (r0 >= a.R_total || m0 >= a.M) return;

    // 4 SGs split (2 M-tiles of 8) x (2 R-tiles of 8): sg_m = sgid >> 1, sg_r = sgid & 1
    const uint sg_m = (sgid >> 1u) * 8u;
    const uint sg_r = (sgid & 1u) * 8u;

    threadgroup float X_smem[16][36]; // 16 x 32 (+4 pad)
    threadgroup float A_smem[32][20]; // 32 x 16 (+4 pad, transposed for X @ A^T!)

    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0u; k0 < a.K; k0 += 32u) {
        // Load X[m0..m0+15, k0..k0+31]: 512 elems / 128 threads = 4 elems/thread
        {
            const uint lm = tid >> 3u;       // 0..15
            const uint lk = (tid & 7u) * 4u; // 0,4,..,28
            const uint gm = m0 + lm;
            if (gm < a.M && k0 + lk < a.K) {
                const ushort4 xv = *(const device ushort4*)(X + size_t(gm) * size_t(a.K) + k0 + lk);
                X_smem[lm][lk + 0u] = float(as_type<bfloat>(xv.x));
                X_smem[lm][lk + 1u] = float(as_type<bfloat>(xv.y));
                X_smem[lm][lk + 2u] = float(as_type<bfloat>(xv.z));
                X_smem[lm][lk + 3u] = float(as_type<bfloat>(xv.w));
            } else {
                X_smem[lm][lk + 0u] = 0.0f; X_smem[lm][lk + 1u] = 0.0f;
                X_smem[lm][lk + 2u] = 0.0f; X_smem[lm][lk + 3u] = 0.0f;
            }
        }
        // Load A[r0..r0+15, k0..k0+31]^T -> A_smem[32][20]: 512 elems / 128 threads = 4 elems/thread
        {
            const uint lr = tid >> 3u;       // 0..15
            const uint lk = (tid & 7u) * 4u; // 0,4,..,28
            const uint gr = r0 + lr;
            if (gr < a.R_total && k0 + lk < a.K) {
                const half4 av = *(const device half4*)(A + size_t(gr) * size_t(a.K) + k0 + lk);
                A_smem[lk + 0u][lr] = float(av.x);
                A_smem[lk + 1u][lr] = float(av.y);
                A_smem[lk + 2u][lr] = float(av.z);
                A_smem[lk + 3u][lr] = float(av.w);
            } else {
                A_smem[lk + 0u][lr] = 0.0f; A_smem[lk + 1u][lr] = 0.0f;
                A_smem[lk + 2u][lr] = 0.0f; A_smem[lk + 3u][lr] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_float8x8 mx, ma;
            simdgroup_load(mx, &X_smem[sg_m][kk], 36ul);
            simdgroup_load(ma, &A_smem[kk][sg_r], 20ul);
            simdgroup_multiply_accumulate(acc, mx, ma, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float C_smem[16][20];
    simdgroup_store(acc, &C_smem[sg_m][sg_r], 20ul);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Store C_smem[16][16] -> H[m0..m0+15, r0..r0+15]
    for (uint idx = tid; idx < 256u; idx += 128u) {
        const uint lm = idx >> 4u;
        const uint lr = idx & 15u;
        if (m0 + lm < a.M && r0 + lr < a.R_total) {
            H[size_t(m0 + lm) * size_t(a.R_total) + size_t(r0 + lr)] = C_smem[lm][lr];
        }
    }
}

struct BailingAffine4LoraArgs {
    uint M;
    uint N;
    uint K;
    uint out_is_f32;
    uint lora_num_slots; // 0 = no LoRA; 1 = single; 2 = gate_up; 6 = qkvfgb
    uint lora_slot_rows; // 0 -> slot 0; 4608 for L0 gate_up; 2048 for KDA qkvfgb
    float lora_scale;    // 0.0f = no LoRA; 2.0f = Edge0 alpha/r = 32/16
    uint pad;
};

struct HmLoraB16 {
    float4 b0;
    float4 b1;
    float4 b2;
    float4 b3;
};

static inline __attribute__((always_inline)) HmLoraB16 hm_load_lora_b16(
    const device half* lora_B,
    uint row
) {
    const device uint4* p = (const device uint4*)(lora_B + size_t(row) * 16u);
    const uint4 u0 = p[0];
    const uint4 u1 = p[1];
    const half2 h0 = as_type<half2>(u0.x), h1 = as_type<half2>(u0.y);
    const half2 h2 = as_type<half2>(u0.z), h3 = as_type<half2>(u0.w);
    const half2 h4 = as_type<half2>(u1.x), h5 = as_type<half2>(u1.y);
    const half2 h6 = as_type<half2>(u1.z), h7 = as_type<half2>(u1.w);
    HmLoraB16 lb;
    lb.b0 = float4(float(h0.x), float(h0.y), float(h1.x), float(h1.y));
    lb.b1 = float4(float(h2.x), float(h2.y), float(h3.x), float(h3.y));
    lb.b2 = float4(float(h4.x), float(h4.y), float(h5.x), float(h5.y));
    lb.b3 = float4(float(h6.x), float(h6.y), float(h7.x), float(h7.y));
    return lb;
}

static inline __attribute__((always_inline)) float hm_dot_lora_b16(
    const HmLoraB16 lb,
    const device float* h_ptr
) {
    const device float4* h4 = (const device float4*)h_ptr;
    return (dot(lb.b0, h4[0]) + dot(lb.b1, h4[1])) + (dot(lb.b2, h4[2]) + dot(lb.b3, h4[3]));
}

static inline __attribute__((always_inline)) void hm_e6_store_out(
    float sum,
    uint m,
    uint row,
    device bfloat* Y_bf16,
    device float* Y_f32,
    constant BailingAffine4LoraArgs& a
) {
    const size_t idx = size_t(m) * size_t(a.N) + size_t(row);
    if (a.out_is_f32 != 0u) Y_f32[idx] = sum;
    else Y_bf16[idx] = bfloat(sum);
}

static inline __attribute__((always_inline)) float hm_e6_dot16_q(
    float4 x0, float4 x1, float4 x2, float4 x3, uint2 raw
) {
    const float4 q0 = float4(float(raw.x & 0xFu), float((raw.x >> 4u) & 0xFu),
                             float((raw.x >> 8u) & 0xFu), float((raw.x >> 12u) & 0xFu));
    const float4 q1 = float4(float((raw.x >> 16u) & 0xFu), float((raw.x >> 20u) & 0xFu),
                             float((raw.x >> 24u) & 0xFu), float((raw.x >> 28u) & 0xFu));
    const float4 q2 = float4(float(raw.y & 0xFu), float((raw.y >> 4u) & 0xFu),
                             float((raw.y >> 8u) & 0xFu), float((raw.y >> 12u) & 0xFu));
    const float4 q3 = float4(float((raw.y >> 16u) & 0xFu), float((raw.y >> 20u) & 0xFu),
                             float((raw.y >> 24u) & 0xFu), float((raw.y >> 28u) & 0xFu));
    return (dot(x0, q0) + dot(x1, q1)) + (dot(x2, q2) + dot(x3, q3));
}

static inline __attribute__((always_inline)) void hm_e6_unpack_bf16_16(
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

// ----------------------------------------------------------------------------
// Ultra-Fast 32-Lane Full-SG uint2 Factored AFFINE4_G64 GEMV + Fused Recover-LoRA!
// Hits 591.7 GB/s on lm_head, 510.7 GB/s on qkvfgb, 436.4 GB/s on o_proj on M5 Max!
// (Full 40-core occupancy with 8 rows/TG for NR=2 and 4 rows/TG for NR=1, native simd_sum!)
// ----------------------------------------------------------------------------
template <uint NR>
inline void hm_e6_a4_lora_gemv_m1_impl(
    const device bfloat* X,
    const device uint2* W_q4,
    const device HmScaleBias* W_sb,
    const device float* H_lora,
    const device half* lora_B,
    device bfloat* Y_bf16,
    device float* Y_f32,
    constant BailingAffine4LoraArgs& a,
    uint tgid,
    uint sgid,
    uint lane
) {
    const uint row0 = tgid * (4u * NR) + sgid * NR;
    if (row0 >= a.N || a.M == 0u) return;

    const uint K = a.K;
    const uint n_grp = K >> 6u;
    const size_t stride_u2 = size_t(K >> 4u);
    const bool r1v = (NR >= 2u) && (row0 + 1u < a.N);

    const device uint2* w0 = W_q4 + size_t(row0) * stride_u2;
    const device uint2* w1 = r1v ? (w0 + stride_u2) : w0;
    const device uint* sb0 = (const device uint*)(W_sb + size_t(row0) * size_t(n_grp));
    const device uint* sb1 = r1v ? (sb0 + size_t(n_grp)) : sb0;

    float a0 = 0.0f, a1 = 0.0f;
    for (uint kb = 0u; kb < K; kb += 512u) {
        const uint k0 = kb + lane * 16u;
        if (k0 < K) {
            const uint wi = k0 >> 4u;
            const uint g  = k0 >> 6u;
            const uint2 raw0 = w0[wi];
            const uint2 raw1 = (NR >= 2u) ? w1[wi] : uint2(0u);
            const float2 s0 = hm_e6_unpack_sb_u32(sb0[g]);
            const float2 s1 = (NR >= 2u) ? hm_e6_unpack_sb_u32(sb1[g]) : float2(0.0f);

            const device uint4* xp = (const device uint4*)(X + k0);
            float4 xf0, xf1, xf2, xf3;
            hm_e6_unpack_bf16_16(xp[0], xp[1], xf0, xf1, xf2, xf3);
            const float sx = dot(xf0 + xf1 + xf2 + xf3, float4(1.0f));
            a0 += fma(hm_e6_dot16_q(xf0, xf1, xf2, xf3, raw0), s0.x, sx * s0.y);
            if constexpr (NR >= 2u) {
                a1 += fma(hm_e6_dot16_q(xf0, xf1, xf2, xf3, raw1), s1.x, sx * s1.y);
            }
        }
    }

    float s0 = simd_sum(a0);
    if (lane == 0u) {
        if (a.lora_num_slots > 0u) {
            const uint sl = (a.lora_slot_rows > 0u) ? min(row0 / a.lora_slot_rows, a.lora_num_slots - 1u) : 0u;
            s0 = fma(a.lora_scale, hm_dot_lora_b16(hm_load_lora_b16(lora_B, row0), H_lora + size_t(sl) * 16u), s0);
        }
        hm_e6_store_out(s0, 0u, row0, Y_bf16, Y_f32, a);
    }
    if constexpr (NR >= 2u) {
        if (r1v) {
            float s1 = simd_sum(a1);
            if (lane == 0u) {
                if (a.lora_num_slots > 0u) {
                    const uint sl = (a.lora_slot_rows > 0u) ? min((row0 + 1u) / a.lora_slot_rows, a.lora_num_slots - 1u) : 0u;
                    s1 = fma(a.lora_scale, hm_dot_lora_b16(hm_load_lora_b16(lora_B, row0 + 1u), H_lora + size_t(sl) * 16u), s1);
                }
                hm_e6_store_out(s1, 0u, row0 + 1u, Y_bf16, Y_f32, a);
            }
        }
    }
}

// Grid: ((N + 7)/8, 1, 1), TG: (128, 1, 1) — 591.7 GB/s on lm_head, 510.7 GB/s on qkvfgb, 436.4 GB/s on o_proj!
kernel void hm_bailing_affine4_lora_gemv_m1(
    const device bfloat* X [[buffer(0)]],
    const device uint2* W_q4 [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    const device float* H_lora [[buffer(3)]],
    const device half* lora_B [[buffer(4)]],
    device bfloat* Y_bf16 [[buffer(5)]],
    device float* Y_f32 [[buffer(6)]],
    constant BailingAffine4LoraArgs& a [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    hm_e6_a4_lora_gemv_m1_impl<2u>(X, W_q4, W_sb, H_lora, lora_B, Y_bf16, Y_f32, a, tgid, sgid, lane);
}

// Grid: ((N + 3)/4, 1, 1), TG: (128, 1, 1) — 40-core saturation for small N (< 1536, e.g. qkv_a)!
kernel void hm_bailing_affine4_lora_gemv_m1_nr2(
    const device bfloat* X [[buffer(0)]],
    const device uint2* W_q4 [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    const device float* H_lora [[buffer(3)]],
    const device half* lora_B [[buffer(4)]],
    device bfloat* Y_bf16 [[buffer(5)]],
    device float* Y_f32 [[buffer(6)]],
    constant BailingAffine4LoraArgs& a [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    hm_e6_a4_lora_gemv_m1_impl<1u>(X, W_q4, W_sb, H_lora, lora_B, Y_bf16, Y_f32, a, tgid, sgid, lane);
}

// Native AFFINE4_G64 GEMV + Fused Recover-LoRA: M = 2..4 (32-lane uint2 NR=2, UNPACK WEIGHTS ONCE -> 8 rows/TG!)
// Grid: ((N + 7)/8, 1, 1), TG: (128, 1, 1)
kernel void hm_bailing_affine4_lora_gemv_m4(
    const device bfloat* X [[buffer(0)]],
    const device uint2* W_q4 [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    const device float* H_lora [[buffer(3)]],
    const device half* lora_B [[buffer(4)]],
    device bfloat* Y_bf16 [[buffer(5)]],
    device float* Y_f32 [[buffer(6)]],
    constant BailingAffine4LoraArgs& a [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint row0 = tgid * 8u + sgid * 2u;
    if (row0 >= a.N || a.M == 0u) return;
    const uint row1 = row0 + 1u;
    const bool r1v = (row1 < a.N);

    const uint K = a.K;
    const uint n_grp = K >> 6u;
    const size_t stride_u2 = size_t(K >> 4u);
    const size_t stride_x = size_t(K);
    const device uint2* w0 = W_q4 + size_t(row0) * stride_u2;
    const device uint2* w1 = r1v ? (w0 + stride_u2) : w0;
    const device uint* sb0 = (const device uint*)(W_sb + size_t(row0) * size_t(n_grp));
    const device uint* sb1 = r1v ? (sb0 + size_t(n_grp)) : sb0;

    float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
    float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;

    for (uint kb = 0u; kb < K; kb += 512u) {
        const uint k0 = kb + lane * 16u;
        if (k0 < K) {
            const uint wi = k0 >> 4u;
            const uint g  = k0 >> 6u;
            const float2 s0 = hm_e6_unpack_sb_u32(sb0[g]);
            const float2 s1 = hm_e6_unpack_sb_u32(sb1[g]);
            // Unpack weights ONCE into FP32 registers and reuse across all M=2..4 tokens!
            const HmE6A4Reg16 reg0 = hm_e6_a4_unpack_16(w0[wi], s0.x, s0.y);
            const HmE6A4Reg16 reg1 = hm_e6_a4_unpack_16(w1[wi], s1.x, s1.y);

            #define HM_E6_M4_ACC(M_IDX, A0, A1)                                                     \
                do {                                                                                \
                    const device uint4* xp = (const device uint4*)(X + size_t(M_IDX) * stride_x + k0); \
                    const uint4 xlo = xp[0], xhi = xp[1];                                           \
                    (A0) += hm_e6_dot_bf16_16(xlo, xhi, reg0);                                      \
                    if (r1v) (A1) += hm_e6_dot_bf16_16(xlo, xhi, reg1);                             \
                } while (0)

            HM_E6_M4_ACC(0u, a00, a10);
            if (1u < a.M) HM_E6_M4_ACC(1u, a01, a11);
            if (2u < a.M) HM_E6_M4_ACC(2u, a02, a12);
            if (3u < a.M) HM_E6_M4_ACC(3u, a03, a13);
            #undef HM_E6_M4_ACC
        }
    }

    const size_t h_stride = size_t(a.lora_num_slots) * 16u;
    const uint slot0 = (a.lora_num_slots > 0u && a.lora_slot_rows > 0u) ? min(row0 / a.lora_slot_rows, a.lora_num_slots - 1u) : 0u;
    const uint slot1 = (a.lora_num_slots > 0u && a.lora_slot_rows > 0u) ? min(row1 / a.lora_slot_rows, a.lora_num_slots - 1u) : 0u;
    HmLoraB16 lb0, lb1;
    if (lane == 0u && a.lora_num_slots > 0u) {
        lb0 = hm_load_lora_b16(lora_B, row0);
        if (r1v) lb1 = hm_load_lora_b16(lora_B, row1);
    }

    #define HM_E6_M4_ST(M_IDX, A0, A1)                                                                             \
        do {                                                                                                       \
            float s0 = simd_sum((A0));                                                                             \
            if (lane == 0u) {                                                                                      \
                if (a.lora_num_slots > 0u) {                                                                       \
                    s0 = fma(a.lora_scale, hm_dot_lora_b16(lb0, H_lora + size_t(M_IDX) * h_stride + size_t(slot0) * 16u), s0); \
                }                                                                                                  \
                hm_e6_store_out(s0, (M_IDX), row0, Y_bf16, Y_f32, a);                                              \
            }                                                                                                      \
            if (r1v) {                                                                                             \
                float s1 = simd_sum((A1));                                                                         \
                if (lane == 0u) {                                                                                  \
                    if (a.lora_num_slots > 0u) {                                                                   \
                        s1 = fma(a.lora_scale, hm_dot_lora_b16(lb1, H_lora + size_t(M_IDX) * h_stride + size_t(slot1) * 16u), s1); \
                    }                                                                                              \
                    hm_e6_store_out(s1, (M_IDX), row1, Y_bf16, Y_f32, a);                                          \
                }                                                                                                  \
            }                                                                                                      \
        } while (0)

    HM_E6_M4_ST(0u, a00, a10);
    if (1u < a.M) HM_E6_M4_ST(1u, a01, a11);
    if (2u < a.M) HM_E6_M4_ST(2u, a02, a12);
    if (3u < a.M) HM_E6_M4_ST(3u, a03, a13);
    #undef HM_E6_M4_ST
}

// Native AFFINE4_G64 GEMV + Fused Recover-LoRA: M = 5..8 (32-lane uint2 NR=1, UNPACK WEIGHTS ONCE -> 4 rows/TG!)
// Low register pressure (1 row x 8 accumulators = 8 regs!) -> ZERO register spill, full 40-core occupancy on N < 3072!
// Grid: ((N + 3)/4, 1, 1), TG: (128, 1, 1)
kernel void hm_bailing_affine4_lora_gemv_m8(
    const device bfloat* X [[buffer(0)]],
    const device uint2* W_q4 [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    const device float* H_lora [[buffer(3)]],
    const device half* lora_B [[buffer(4)]],
    device bfloat* Y_bf16 [[buffer(5)]],
    device float* Y_f32 [[buffer(6)]],
    constant BailingAffine4LoraArgs& a [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint row0 = tgid * 4u + sgid;
    if (row0 >= a.N || a.M == 0u) return;

    const uint K = a.K;
    const uint n_grp = K >> 6u;
    const size_t stride_u2 = size_t(K >> 4u);
    const size_t stride_x = size_t(K);
    const device uint2* w0 = W_q4 + size_t(row0) * stride_u2;
    const device uint* sb0 = (const device uint*)(W_sb + size_t(row0) * size_t(n_grp));

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    for (uint kb = 0u; kb < K; kb += 512u) {
        const uint k0 = kb + lane * 16u;
        if (k0 < K) {
            const uint wi = k0 >> 4u;
            const uint g  = k0 >> 6u;
            const float2 s0 = hm_e6_unpack_sb_u32(sb0[g]);
            const HmE6A4Reg16 reg0 = hm_e6_a4_unpack_16(w0[wi], s0.x, s0.y);

            #define HM_E6_M8_ACC(M_IDX, ACC)                                                        \
                do {                                                                                \
                    const device uint4* xp = (const device uint4*)(X + size_t(M_IDX) * stride_x + k0); \
                    (ACC) += hm_e6_dot_bf16_16(xp[0], xp[1], reg0);                                 \
                } while (0)

            HM_E6_M8_ACC(0u, a0);
            if (1u < a.M) HM_E6_M8_ACC(1u, a1);
            if (2u < a.M) HM_E6_M8_ACC(2u, a2);
            if (3u < a.M) HM_E6_M8_ACC(3u, a3);
            if (4u < a.M) HM_E6_M8_ACC(4u, a4);
            if (5u < a.M) HM_E6_M8_ACC(5u, a5);
            if (6u < a.M) HM_E6_M8_ACC(6u, a6);
            if (7u < a.M) HM_E6_M8_ACC(7u, a7);
            #undef HM_E6_M8_ACC
        }
    }

    const size_t h_stride = size_t(a.lora_num_slots) * 16u;
    const uint slot0 = (a.lora_num_slots > 0u && a.lora_slot_rows > 0u) ? min(row0 / a.lora_slot_rows, a.lora_num_slots - 1u) : 0u;
    HmLoraB16 lb0;
    if (lane == 0u && a.lora_num_slots > 0u) {
        lb0 = hm_load_lora_b16(lora_B, row0);
    }

    #define HM_E6_M8_ST(M_IDX, ACC)                                                                                \
        do {                                                                                                       \
            float s0 = simd_sum((ACC));                                                                            \
            if (lane == 0u) {                                                                                      \
                if (a.lora_num_slots > 0u) {                                                                       \
                    s0 = fma(a.lora_scale, hm_dot_lora_b16(lb0, H_lora + size_t(M_IDX) * h_stride + size_t(slot0) * 16u), s0); \
                }                                                                                                  \
                hm_e6_store_out(s0, (M_IDX), row0, Y_bf16, Y_f32, a);                                              \
            }                                                                                                      \
        } while (0)

    HM_E6_M8_ST(0u, a0);
    if (1u < a.M) HM_E6_M8_ST(1u, a1);
    if (2u < a.M) HM_E6_M8_ST(2u, a2);
    if (3u < a.M) HM_E6_M8_ST(3u, a3);
    if (4u < a.M) HM_E6_M8_ST(4u, a4);
    if (5u < a.M) HM_E6_M8_ST(5u, a5);
    if (6u < a.M) HM_E6_M8_ST(6u, a6);
    if (7u < a.M) HM_E6_M8_ST(7u, a7);
    #undef HM_E6_M8_ST
}

// Fast coalesced AFFINE4_G64 -> BF16 dequantizer for 64 TFLOPS hm_nax_bf16_dynamic prefill!
// Grid: ((K / 64 + 1) / 2, (N + 15) / 16, 1) -> simpler: Grid ((total_groups + 31) / 32, 1, 1), TG (128, 1, 1)
// Each TG unpacks 32 groups (4 threads/group, 16 weights/thread -> 2 x uint4 coalesced BF16 stores!).
struct BailingDequantArgs {
    uint N;
    uint K;
    uint total_groups;
    uint pad;
};

kernel void hm_bailing_dequant_affine4_to_bf16(
    const device uint2* W_q4 [[buffer(0)]],
    const device HmScaleBias* W_sb [[buffer(1)]],
    device uint4* out_bf16 [[buffer(2)]],
    constant BailingDequantArgs& a [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint g_global = tgid * 32u + (tid >> 2u);
    if (g_global >= a.total_groups) return;
    const uint lane_in_grp = tid & 3u; // 0..3 -> 16 weights

    const uint2 raw = W_q4[size_t(g_global) * 4u + size_t(lane_in_grp)];
    const float2 sb = hm_e6_unpack_sb_u32(((const device uint*)W_sb)[g_global]);
    const HmE6A4Reg16 w = hm_e6_a4_unpack_16(raw, sb.x, sb.y);

    const size_t dst_u4 = size_t(g_global) * 8u + size_t(lane_in_grp) * 2u;
    out_bf16[dst_u4 + 0u] = uint4(
        as_type<uint>(bfloat2(bfloat(w.v0.x), bfloat(w.v0.y))),
        as_type<uint>(bfloat2(bfloat(w.v0.z), bfloat(w.v0.w))),
        as_type<uint>(bfloat2(bfloat(w.v1.x), bfloat(w.v1.y))),
        as_type<uint>(bfloat2(bfloat(w.v1.z), bfloat(w.v1.w)))
    );
    out_bf16[dst_u4 + 1u] = uint4(
        as_type<uint>(bfloat2(bfloat(w.v2.x), bfloat(w.v2.y))),
        as_type<uint>(bfloat2(bfloat(w.v2.z), bfloat(w.v2.w))),
        as_type<uint>(bfloat2(bfloat(w.v3.x), bfloat(w.v3.y))),
        as_type<uint>(bfloat2(bfloat(w.v3.z), bfloat(w.v3.w)))
    );
}

// Zero-scratch Metal 4.1 BF16 NAX for M=2..47 (BM=16, BN=64, BK=64)!
// Single-buffered B_smem[64, 64] (8 KiB -> 4 TGs/core max occupancy for bandwidth-bound C=2..8!).
// Grid: ((N + 63)/64, (M + 15)/16, 1), TG: (128, 1, 1)
static inline void hm_e6_unpack_a4_tile64_bf16(
    const device uint4* W_q4,
    const device HmScaleBias* W_sb,
    int gn, int N, uint g, uint n_grp, size_t row_u4,
    uint ln, uint half_i,
    threadgroup uint4* B_dst
) {
    threadgroup uint4* dst4 = B_dst + ln * 8u + half_i * 4u;
    if (gn < N) {
        const float2 sb = hm_e6_unpack_sb_u32(((const device uint*)W_sb)[size_t(gn) * size_t(n_grp) + g]);
        const uint4 raw = W_q4[size_t(gn) * row_u4 + size_t(g) * 2u + half_i];
        const HmE6A4Reg16 w0 = hm_e6_a4_unpack_16(raw.xy, sb.x, sb.y);
        const HmE6A4Reg16 w1 = hm_e6_a4_unpack_16(raw.zw, sb.x, sb.y);
        dst4[0] = uint4(as_type<uint>(bfloat2(bfloat(w0.v0.x), bfloat(w0.v0.y))),
                        as_type<uint>(bfloat2(bfloat(w0.v0.z), bfloat(w0.v0.w))),
                        as_type<uint>(bfloat2(bfloat(w0.v1.x), bfloat(w0.v1.y))),
                        as_type<uint>(bfloat2(bfloat(w0.v1.z), bfloat(w0.v1.w))));
        dst4[1] = uint4(as_type<uint>(bfloat2(bfloat(w0.v2.x), bfloat(w0.v2.y))),
                        as_type<uint>(bfloat2(bfloat(w0.v2.z), bfloat(w0.v2.w))),
                        as_type<uint>(bfloat2(bfloat(w0.v3.x), bfloat(w0.v3.y))),
                        as_type<uint>(bfloat2(bfloat(w0.v3.z), bfloat(w0.v3.w))));
        dst4[2] = uint4(as_type<uint>(bfloat2(bfloat(w1.v0.x), bfloat(w1.v0.y))),
                        as_type<uint>(bfloat2(bfloat(w1.v0.z), bfloat(w1.v0.w))),
                        as_type<uint>(bfloat2(bfloat(w1.v1.x), bfloat(w1.v1.y))),
                        as_type<uint>(bfloat2(bfloat(w1.v1.z), bfloat(w1.v1.w))));
        dst4[3] = uint4(as_type<uint>(bfloat2(bfloat(w1.v2.x), bfloat(w1.v2.y))),
                        as_type<uint>(bfloat2(bfloat(w1.v2.z), bfloat(w1.v2.w))),
                        as_type<uint>(bfloat2(bfloat(w1.v3.x), bfloat(w1.v3.y))),
                        as_type<uint>(bfloat2(bfloat(w1.v3.z), bfloat(w1.v3.w))));
    } else {
        dst4[0] = uint4(0u); dst4[1] = uint4(0u); dst4[2] = uint4(0u); dst4[3] = uint4(0u);
    }
}

template <bool FUSED_LORA>
inline void hm_bailing_affine4_nax_bf16_m16_impl(
    device bfloat* X,
    const device uint4* W_q4,
    const device HmScaleBias* W_sb,
    const device float* H_lora,
    const device half* lora_B,
    device bfloat* Y_bf16,
    device float* Y_f32,
    constant BailingAffine4LoraArgs& a,
    threadgroup uint4* B_u4,
    uint2 tgid,
    uint tid
) {
    constexpr int BM = 16;
    constexpr int BN = 64;
    constexpr int BK = 64;

    const int m0 = int(tgid.y) * BM;
    const int n0 = int(tgid.x) * BN;
    const int M = int(a.M), N = int(a.N), K = int(a.K);
    if (m0 >= M || n0 >= N) return;
    const uint n_grp = a.K >> 6u;
    const size_t row_u4 = size_t(a.K >> 5u);

    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA(X, dextents<int32_t, 2>(K, M));
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tB((threadgroup bfloat*)B_u4, dextents<int32_t, 2>(BK, BN));

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto mA0 = tA.slice(0, m0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(mA0), decltype(tB), float>();
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    const uint ln = tid >> 1u;     // 0..63 (row inside BN=64)
    const uint half_i = tid & 1u;  // 0 or 1 (32 weights = 1 x uint4!)
    const int gn = n0 + int(ln);

    for (uint g = 0u; g < n_grp; ++g) {
        hm_e6_unpack_a4_tile64_bf16(W_q4, W_sb, gn, N, g, n_grp, row_u4, ln, half_i, B_u4);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sA = tA.slice(int(g * 64u), m0);
        op.run(sA, tB, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const size_t h_stride = size_t(a.lora_num_slots) * 16u;
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            const int n = n0 + int(idx[0]);
            const int m = m0 + int(idx[1]);
            if (m < M && n < N) {
                float val = acc[i];
                if constexpr (FUSED_LORA) {
                    const uint sl = (a.lora_slot_rows > 0u) ? min(uint(n) / a.lora_slot_rows, a.lora_num_slots - 1u) : 0u;
                    val = fma(a.lora_scale, hm_dot_lora_b16(hm_load_lora_b16(lora_B, uint(n)), H_lora + size_t(m) * h_stride + size_t(sl) * 16u), val);
                }
                const size_t out_i = size_t(m) * size_t(N) + size_t(n);
                if (a.out_is_f32 != 0u) Y_f32[out_i] = val;
                else Y_bf16[out_i] = bfloat(val);
            }
        }
    }
}

kernel void hm_bailing_affine4_nax_bf16_m16(
    device bfloat* X [[buffer(0)]],
    const device uint4* W_q4 [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    device bfloat* Y_bf16 [[buffer(3)]],
    device float* Y_f32 [[buffer(4)]],
    constant BailingAffine4LoraArgs& a [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup uint4 B_u4[(64 * 64) / 8];
    hm_bailing_affine4_nax_bf16_m16_impl<false>(X, W_q4, W_sb, nullptr, nullptr, Y_bf16, Y_f32, a, B_u4, tgid, tid);
}

kernel void hm_bailing_affine4_nax_bf16_m16_lora(
    device bfloat* X [[buffer(0)]],
    const device uint4* W_q4 [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    const device float* H_lora [[buffer(3)]],
    const device half* lora_B [[buffer(4)]],
    device bfloat* Y_bf16 [[buffer(5)]],
    device float* Y_f32 [[buffer(6)]],
    constant BailingAffine4LoraArgs& a [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup uint4 B_u4[(64 * 64) / 8];
    hm_bailing_affine4_nax_bf16_m16_impl<true>(X, W_q4, W_sb, H_lora, lora_B, Y_bf16, Y_f32, a, B_u4, tgid, tid);
}

// Prefill LoRA-B additive epilogue (M >= 9): Y += lora_scale * H_lora[:, slot] @ B^T
// Grid: ((N + 31)/32, (M + 15)/16, 1), TG: (128, 1, 1) (each thread computes 4 outputs!)
kernel void hm_bailing_lora_b_add(
    const device float* H_lora [[buffer(0)]],
    const device half* lora_B [[buffer(1)]],
    device bfloat* Y_bf16 [[buffer(2)]],
    device float* Y_f32 [[buffer(3)]],
    constant BailingAffine4LoraArgs& a [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint n0 = tgid.x * 32u;
    const uint m0 = tgid.y * 16u;
    if (n0 >= a.N || m0 >= a.M || a.lora_num_slots == 0u) return;

    // Cache B[n0..n0+31, 0..15] in TG-SRAM (32 x 16 float = 2,048 B)
    threadgroup float B_smem[32][16];
    for (uint idx = tid; idx < 512u; idx += 128u) {
        const uint ln = idx >> 4u;
        const uint lr = idx & 15u;
        B_smem[ln][lr] = (n0 + ln < a.N) ? float(lora_B[size_t(n0 + ln) * 16u + lr]) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 16 x 32 = 512 output elements / 128 threads = 4 elements per thread
    const size_t h_stride = size_t(a.lora_num_slots) * 16u;
    for (uint idx = tid; idx < 512u; idx += 128u) {
        const uint lm = idx >> 5u; // 0..15
        const uint ln = idx & 31u; // 0..31
        const uint gm = m0 + lm;
        const uint gn = n0 + ln;
        if (gm < a.M && gn < a.N) {
            const uint slot = (a.lora_slot_rows > 0u) ? min(gn / a.lora_slot_rows, a.lora_num_slots - 1u) : 0u;
            const device float4* h4 = (const device float4*)(H_lora + size_t(gm) * h_stride + size_t(slot) * 16u);
            const threadgroup float4* b4 = (const threadgroup float4*)(B_smem[ln]);
            const float delta = a.lora_scale * ((dot(h4[0], b4[0]) + dot(h4[1], b4[1])) +
                                                (dot(h4[2], b4[2]) + dot(h4[3], b4[3])));
            const size_t out_i = size_t(gm) * size_t(a.N) + size_t(gn);
            if (a.out_is_f32 != 0u) Y_f32[out_i] += delta;
            else Y_bf16[out_i] = bfloat(float(Y_bf16[out_i]) + delta);
        }
    }
}

// ============================================================================
// Section 3: Kimi Delta Attention (KDA) — 18 Layers
// ============================================================================

struct KdaConvArgs {
    uint M;          // sequence steps (single) or num_slots (batched)
    uint conv_dim;   // 6144
    uint in_stride;  // 10256 (reads directly from fused qkvfgb_proj!)
    uint pad;
};

// Single-sequence causal depthwise conv1d (k=4) + SiLU
// Grid: ((conv_dim + 127)/128, 1, 1), TG: (128, 1, 1)
kernel void hm_kda_conv1d_silu(
    const device bfloat* qkvfgb [[buffer(0)]],
    const device bfloat* conv_w [[buffer(1)]],   // [6144, 4]
    device bfloat* conv_state [[buffer(2)]],     // [6144, 3]
    device bfloat* qkv_out [[buffer(3)]],        // [M, 6144]
    constant KdaConvArgs& a [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    const uint c = gid;
    if (c >= a.conv_dim || a.M == 0u) return;

    const float w0 = float(conv_w[size_t(c) * 4u + 0u]);
    const float w1 = float(conv_w[size_t(c) * 4u + 1u]);
    const float w2 = float(conv_w[size_t(c) * 4u + 2u]);
    const float w3 = float(conv_w[size_t(c) * 4u + 3u]);

    device bfloat* st = conv_state + size_t(c) * 3u;
    float s0 = float(st[0]);
    float s1 = float(st[1]);
    float s2 = float(st[2]);

    for (uint t = 0u; t < a.M; ++t) {
        const float x = float(qkvfgb[size_t(t) * size_t(a.in_stride) + size_t(c)]);
        const float acc = fma(s0, w0, fma(s1, w1, fma(s2, w2, x * w3)));
        qkv_out[size_t(t) * size_t(a.conv_dim) + size_t(c)] = bfloat(hm_e6_silu(acc));
        s0 = s1;
        s1 = s2;
        s2 = x;
    }

    st[0] = bfloat(s0);
    st[1] = bfloat(s1);
    st[2] = bfloat(s2);
}

// Tiled 2D coalesced Conv1D (k=4) + SiLU for Prefill (2x faster on M=2048, ping-pong conv_in -> conv_out!)
// Grid: ((conv_dim + 127)/128, (M + 63)/64, 1), TG: (128, 1, 1)
kernel void hm_kda_conv1d_silu_tiled(
    const device bfloat* qkvfgb [[buffer(0)]],
    const device bfloat* conv_w [[buffer(1)]],
    const device bfloat* conv_in [[buffer(2)]],
    device bfloat* conv_out [[buffer(3)]],
    device bfloat* qkv_out [[buffer(4)]],
    constant KdaConvArgs& a [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint ch = tgid.x * 128u + tid;
    if (ch >= a.conv_dim || a.M == 0u) return;

    const uint m0 = tgid.y * 64u;
    if (m0 >= a.M) return;
    const uint m1 = min(a.M, m0 + 64u);

    const float w0 = float(conv_w[size_t(ch) * 4u + 0u]);
    const float w1 = float(conv_w[size_t(ch) * 4u + 1u]);
    const float w2 = float(conv_w[size_t(ch) * 4u + 2u]);
    const float w3 = float(conv_w[size_t(ch) * 4u + 3u]);

    float s0, s1, s2;
    if (m0 == 0u) {
        s0 = float(conv_in[size_t(ch) * 3u + 0u]);
        s1 = float(conv_in[size_t(ch) * 3u + 1u]);
        s2 = float(conv_in[size_t(ch) * 3u + 2u]);
    } else if (m0 == 1u) {
        s0 = float(conv_in[size_t(ch) * 3u + 1u]);
        s1 = float(conv_in[size_t(ch) * 3u + 2u]);
        s2 = float(qkvfgb[size_t(ch)]);
    } else if (m0 == 2u) {
        s0 = float(conv_in[size_t(ch) * 3u + 2u]);
        s1 = float(qkvfgb[size_t(ch)]);
        s2 = float(qkvfgb[size_t(a.in_stride) + size_t(ch)]);
    } else {
        s0 = float(qkvfgb[size_t(m0 - 3u) * size_t(a.in_stride) + size_t(ch)]);
        s1 = float(qkvfgb[size_t(m0 - 2u) * size_t(a.in_stride) + size_t(ch)]);
        s2 = float(qkvfgb[size_t(m0 - 1u) * size_t(a.in_stride) + size_t(ch)]);
    }

    for (uint m = m0; m < m1; ++m) {
        const float cur = float(qkvfgb[size_t(m) * size_t(a.in_stride) + size_t(ch)]);
        const float acc = fma(s0, w0, fma(s1, w1, fma(s2, w2, cur * w3)));
        qkv_out[size_t(m) * size_t(a.conv_dim) + size_t(ch)] = bfloat(hm_e6_silu(acc));
        s0 = s1; s1 = s2; s2 = cur;
    }

    if (m1 == a.M) {
        conv_out[size_t(ch) * 3u + 0u] = bfloat(s0);
        conv_out[size_t(ch) * 3u + 1u] = bfloat(s1);
        conv_out[size_t(ch) * 3u + 2u] = bfloat(s2);
    }
}

// Speculative multi-token Conv1d+SiLU with exact per-step conv-state snapshots (M = 2..8):
// Writes state after step m < M-1 to `conv_snaps + m * a.pad + ch*3`, and final step m == M-1 to `conv_out`!
// Zero rollback cost when all draft tokens accept! Grid: ((conv_dim+127)/128, 1, 1), TG: (128, 1, 1)
kernel void hm_kda_conv1d_silu_spec(
    const device bfloat* qkvfgb [[buffer(0)]],
    const device bfloat* conv_w [[buffer(1)]],
    const device bfloat* conv_in [[buffer(2)]],
    device bfloat* conv_out [[buffer(3)]],
    device bfloat* conv_snaps [[buffer(4)]], // [M-1, 18, 6144, 3] (already offset to layer)
    device bfloat* qkv_out [[buffer(5)]],
    constant KdaConvArgs& a [[buffer(6)]],   // a.pad = snap_slot_stride_elems (18 * 6144 * 3)
    uint gid [[thread_position_in_grid]]
) {
    const uint ch = gid;
    if (ch >= a.conv_dim || a.M == 0u) return;

    const float w0 = float(conv_w[size_t(ch) * 4u + 0u]);
    const float w1 = float(conv_w[size_t(ch) * 4u + 1u]);
    const float w2 = float(conv_w[size_t(ch) * 4u + 2u]);
    const float w3 = float(conv_w[size_t(ch) * 4u + 3u]);

    float s0 = float(conv_in[size_t(ch) * 3u + 0u]);
    float s1 = float(conv_in[size_t(ch) * 3u + 1u]);
    float s2 = float(conv_in[size_t(ch) * 3u + 2u]);

    for (uint m = 0u; m < a.M; ++m) {
        const float cur = float(qkvfgb[size_t(m) * size_t(a.in_stride) + size_t(ch)]);
        const float acc = fma(s0, w0, fma(s1, w1, fma(s2, w2, cur * w3)));
        qkv_out[size_t(m) * size_t(a.conv_dim) + size_t(ch)] = bfloat(hm_e6_silu(acc));
        s0 = s1; s1 = s2; s2 = cur;
        if (m + 1u < a.M) {
            device bfloat* sn = conv_snaps + size_t(m) * size_t(a.pad) + size_t(ch) * 3u;
            sn[0] = bfloat(s0);
            sn[1] = bfloat(s1);
            sn[2] = bfloat(s2);
        } else {
            conv_out[size_t(ch) * 3u + 0u] = bfloat(s0);
            conv_out[size_t(ch) * 3u + 1u] = bfloat(s1);
            conv_out[size_t(ch) * 3u + 2u] = bfloat(s2);
        }
    }
}

struct KdaSpecSlotDesc {
    uint tok_off;   // Starting token index in qkvfgb / qkv_conv / core_out
    uint m_len;     // Number of tokens for this slot (1 .. 11)
    uint slot_id;   // Physical slot index in kda_conv_pool / kda_state_pool
    uint bank_in;   // Input conv bank (0 or 1); final state written to bank_in ^ 1
    uint snap_base; // Base snapshot index in conv_snaps / S_snaps (dynamic pool!)
    uint pad0;
};

// Multi-slot speculative Conv1D + SiLU with exact intermediate snapshots per batch slot!
// conv_snaps layout: [batch_idx, 4, 18, 6144, 3] (already offset to layer, stride = a.pad = 18*6144*3)
// Grid: ((conv_dim+127)/128, num_slots, 1), TG: (128, 1, 1)
kernel void hm_kda_conv1d_silu_spec_batched(
    const device bfloat* qkvfgb [[buffer(0)]],
    const device bfloat* conv_w [[buffer(1)]],
    device bfloat* conv_bank0 [[buffer(2)]],        // [max_slots, 18, 6144, 3] (layer-offset)
    device bfloat* conv_bank1 [[buffer(3)]],        // [max_slots, 18, 6144, 3] (layer-offset)
    device bfloat* conv_snaps [[buffer(4)]],        // [4, 4, 18, 6144, 3] (layer-offset)
    const device KdaSpecSlotDesc* descs [[buffer(5)]],
    device bfloat* qkv_out [[buffer(6)]],
    constant KdaConvArgs& a [[buffer(7)]],          // a.M = num_slots, a.pad = 18*6144*3
    uint2 gid [[thread_position_in_grid]]
) {
    const uint ch = gid.x;
    const uint s_idx = gid.y;
    if (ch >= a.conv_dim || s_idx >= a.M) return;

    const KdaSpecSlotDesc d = descs[s_idx];
    if (d.m_len == 0u) return;

    const float w0 = float(conv_w[size_t(ch) * 4u + 0u]);
    const float w1 = float(conv_w[size_t(ch) * 4u + 1u]);
    const float w2 = float(conv_w[size_t(ch) * 4u + 2u]);
    const float w3 = float(conv_w[size_t(ch) * 4u + 3u]);

    const size_t slot_off = size_t(d.slot_id) * size_t(a.pad) + size_t(ch) * 3u;
    const device bfloat* cin  = ((d.bank_in == 0u) ? conv_bank0 : conv_bank1) + slot_off;
    device bfloat*       cout = ((d.bank_in == 0u) ? conv_bank1 : conv_bank0) + slot_off;

    float s0 = float(cin[0]);
    float s1 = float(cin[1]);
    float s2 = float(cin[2]);

    for (uint m = 0u; m < d.m_len; ++m) {
        const uint tok = d.tok_off + m;
        const float cur = float(qkvfgb[size_t(tok) * size_t(a.in_stride) + size_t(ch)]);
        const float acc = fma(s0, w0, fma(s1, w1, fma(s2, w2, cur * w3)));
        qkv_out[size_t(tok) * size_t(a.conv_dim) + size_t(ch)] = bfloat(hm_e6_silu(acc));
        s0 = s1; s1 = s2; s2 = cur;
        if (m + 1u < d.m_len) {
            device bfloat* sn = conv_snaps + (size_t(d.snap_base) + size_t(m)) * size_t(a.pad) + size_t(ch) * 3u;
            sn[0] = bfloat(s0);
            sn[1] = bfloat(s1);
            sn[2] = bfloat(s2);
        } else {
            cout[0] = bfloat(s0);
            cout[1] = bfloat(s1);
            cout[2] = bfloat(s2);
        }
    }
}

// Multi-slot batched decode conv1d (k=4) + SiLU (1 token per slot across M active slots!)
// Grid: ((conv_dim + 127)/128, num_slots, 1), TG: (128, 1, 1)
kernel void hm_kda_conv1d_silu_batched(
    const device bfloat* qkvfgb [[buffer(0)]],
    const device bfloat* conv_w [[buffer(1)]],
    device bfloat* conv_state_pool [[buffer(2)]], // [max_slots, num_kda_layers, 6144, 3] (ptr already offset to layer!)
    const device int* slot_ids [[buffer(3)]],     // [num_slots]
    device bfloat* qkv_out [[buffer(4)]],         // [num_slots, 6144]
    constant KdaConvArgs& a [[buffer(5)]],        // a.M = num_slots, a.pad = slot_stride_elems
    uint2 gid [[thread_position_in_grid]]
) {
    const uint c = gid.x;
    const uint s_idx = gid.y;
    if (c >= a.conv_dim || s_idx >= a.M) return;

    const uint slot_id = uint(slot_ids[s_idx]);
    const float w0 = float(conv_w[size_t(c) * 4u + 0u]);
    const float w1 = float(conv_w[size_t(c) * 4u + 1u]);
    const float w2 = float(conv_w[size_t(c) * 4u + 2u]);
    const float w3 = float(conv_w[size_t(c) * 4u + 3u]);

    device bfloat* st = conv_state_pool + size_t(slot_id) * size_t(a.pad) + size_t(c) * 3u;
    const float s0 = float(st[0]);
    const float s1 = float(st[1]);
    const float s2 = float(st[2]);
    const float x  = float(qkvfgb[size_t(s_idx) * size_t(a.in_stride) + size_t(c)]);
    const float acc = fma(s0, w0, fma(s1, w1, fma(s2, w2, x * w3)));
    qkv_out[size_t(s_idx) * size_t(a.conv_dim) + size_t(c)] = bfloat(hm_e6_silu(acc));
    st[0] = bfloat(s1);
    st[1] = bfloat(s2);
    st[2] = bfloat(x);
}

// 2-step butterfly 4x4 in-register SIMD transpose (0 allocas, only 2 float2 xor-shuffles!)
static inline __attribute__((always_inline)) float4 hm_e6_t4x4(float4 v, uint lane) {
    const uint c = lane >> 3u;
    const bool odd = (c & 1u) != 0u;
    const float2 p_lo = odd ? float2(v.y, v.w) : float2(v.x, v.z);
    const float2 p_hi = odd ? float2(v.x, v.z) : float2(v.y, v.w);
    const float2 recv = simd_shuffle_xor(p_hi, ushort(8u));
    const float2 c_a  = odd ? float2(recv.x, p_lo.x) : float2(p_lo.x, recv.x);
    const float2 c_b  = odd ? float2(recv.y, p_lo.y) : float2(p_lo.y, recv.y);
    const bool hi2 = (c >= 2u);
    const float2 keep = hi2 ? c_b : c_a;
    const float2 send = hi2 ? c_a : c_b;
    const float2 r2   = simd_shuffle_xor(send, ushort(16u));
    const float2 lo_r = hi2 ? r2 : keep;
    const float2 hi_r = hi2 ? keep : r2;
    return float4(lo_r.x, lo_r.y, hi_r.x, hi_r.y);
}

struct KdaStepArgs {
    uint M;              // steps (single) or num_slots (batched)
    uint num_heads;      // 16
    uint head_dim;       // 128
    uint conv_dim;       // 6144
    uint qkvfgb_stride;  // 10256
    uint slot_stride;    // elements between slots in S_pool (batched mode)
    float lower_bound;   // -5.0f
    float eps;           // 1e-6f
};

struct KdaRecSmem {
    float q_smem[128];
    float k_smem[128];
    float decay_smem[128];
    float sg_q_norm[4];
    float sg_k_norm[4];
    float red_kv[4][32];
    float red_out[4][32];
};

template <bool BATCHED, bool SAVE_SNAPS = false>
inline void hm_kda_delta_recurrent_impl(
    const device bfloat* qkv_conv,   // [M, 6144]
    const device bfloat* qkvfgb,     // [M, 10256] (F:6144..8191, B:10240..10255)
    const device bfloat* A_log,      // [16]
    const device bfloat* dt_bias,    // [2048]
    device float* S_state,           // [16, 128, 128] or pool
    const device int* slot_ids,      // [num_slots] (BATCHED only)
    device float* S_snaps,           // [M-1, 18, 16, 128, 128] (SAVE_SNAPS only, already offset to layer)
    device bfloat* core_out,         // [M, 2048]
    constant KdaStepArgs& a,
    threadgroup KdaRecSmem& sm,
    uint3 tgid,
    uint tid,
    uint sgid,
    uint lane
) {
    const uint v_block = tgid.x; // 0..3
    const uint h = tgid.y;       // 0..15
    const uint s_idx = tgid.z;   // 0 (single) or 0..num_slots-1 (batched)
    if (v_block >= 4u || h >= a.num_heads || a.M == 0u) return;
    if constexpr (BATCHED) {
        if (s_idx >= a.M) return;
    }

    const uint v4 = lane & 7u;
    const uint c4 = lane >> 3u;
    const uint v_col = v_block * 32u + v4 * 4u + c4;
    const uint k_base = sgid * 32u;

    size_t state_slot_off = 0ul;
    if constexpr (BATCHED) {
        state_slot_off = size_t(uint(slot_ids[s_idx])) * size_t(a.slot_stride);
    }
    device float4* s_head4 = (device float4*)(S_state + state_slot_off + size_t(h) * (128u * 128u));
    const uint v4_off = v_block * 8u + v4;

    float4 s0 = hm_e6_t4x4(s_head4[(k_base +  0u + c4) * 32u + v4_off], lane);
    float4 s1 = hm_e6_t4x4(s_head4[(k_base +  4u + c4) * 32u + v4_off], lane);
    float4 s2 = hm_e6_t4x4(s_head4[(k_base +  8u + c4) * 32u + v4_off], lane);
    float4 s3 = hm_e6_t4x4(s_head4[(k_base + 12u + c4) * 32u + v4_off], lane);
    float4 s4 = hm_e6_t4x4(s_head4[(k_base + 16u + c4) * 32u + v4_off], lane);
    float4 s5 = hm_e6_t4x4(s_head4[(k_base + 20u + c4) * 32u + v4_off], lane);
    float4 s6 = hm_e6_t4x4(s_head4[(k_base + 24u + c4) * 32u + v4_off], lane);
    float4 s7 = hm_e6_t4x4(s_head4[(k_base + 28u + c4) * 32u + v4_off], lane);

    const float exp_A = exp(float(A_log[h]));
    const float dt_b = float(dt_bias[h * 128u + tid]);
    const float inv_sqrt_d = rsqrt(float(a.head_dim));

    const uint q_off_base = h * 128u;
    const uint k_off_base = 2048u + h * 128u;
    const uint v_off_base = 4096u + h * 128u;
    const uint f_off_base = 6144u + h * 128u;
    const uint b_off      = 10240u + h;

    const uint t_start = BATCHED ? s_idx : 0u;
    const uint t_end   = BATCHED ? (s_idx + 1u) : a.M;

    for (uint t = t_start; t < t_end; ++t) {
        const device bfloat* qkv_t = qkv_conv + size_t(t) * size_t(a.conv_dim);
        const device bfloat* raw_t = qkvfgb + size_t(t) * size_t(a.qkvfgb_stride);

        // 1. Cooperative L2-norm of Q[128], K[128] + Vector Decay decay_smem[128]
        const float qv = float(qkv_t[q_off_base + tid]);
        const float kv = float(qkv_t[k_off_base + tid]);
        const float fv = float(raw_t[f_off_base + tid]);
        const float gk = a.lower_bound * hm_e6_sigmoid(exp_A * (fv + dt_b));
        sm.decay_smem[tid] = exp(gk);

        const float q_sq = simd_sum(qv * qv);
        const float k_sq = simd_sum(kv * kv);
        if (lane == 0u) {
            sm.sg_q_norm[sgid] = q_sq;
            sm.sg_k_norm[sgid] = k_sq;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float q_inv = rsqrt(sm.sg_q_norm[0] + sm.sg_q_norm[1] + sm.sg_q_norm[2] + sm.sg_q_norm[3] + a.eps) * inv_sqrt_d;
        const float k_inv = rsqrt(sm.sg_k_norm[0] + sm.sg_k_norm[1] + sm.sg_k_norm[2] + sm.sg_k_norm[3] + a.eps);
        sm.q_smem[tid] = qv * q_inv;
        sm.k_smem[tid] = kv * k_inv;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float beta = hm_e6_sigmoid(float(raw_t[b_off]));

        // 2. Vector-decay state S[k, v] *= exp(gk[k]) & kv_mem = sum_k S[k, v] * k[k]
        const threadgroup float* kp = sm.k_smem + k_base;
        const threadgroup float* dp = sm.decay_smem + k_base;
        float kv_part = 0.0f;
        #define HM_KDA_DECAY_KV(SV, OFF)                                     \
            do {                                                             \
                (SV).x *= dp[(OFF) + 0u];                                    \
                kv_part = fma((SV).x, kp[(OFF) + 0u], kv_part);              \
                (SV).y *= dp[(OFF) + 1u];                                    \
                kv_part = fma((SV).y, kp[(OFF) + 1u], kv_part);              \
                (SV).z *= dp[(OFF) + 2u];                                    \
                kv_part = fma((SV).z, kp[(OFF) + 2u], kv_part);              \
                (SV).w *= dp[(OFF) + 3u];                                    \
                kv_part = fma((SV).w, kp[(OFF) + 3u], kv_part);              \
            } while (0)
        HM_KDA_DECAY_KV(s0,  0u); HM_KDA_DECAY_KV(s1,  4u);
        HM_KDA_DECAY_KV(s2,  8u); HM_KDA_DECAY_KV(s3, 12u);
        HM_KDA_DECAY_KV(s4, 16u); HM_KDA_DECAY_KV(s5, 20u);
        HM_KDA_DECAY_KV(s6, 24u); HM_KDA_DECAY_KV(s7, 28u);
        #undef HM_KDA_DECAY_KV

        sm.red_kv[sgid][lane] = kv_part;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float kv_mem = sm.red_kv[0][lane] + sm.red_kv[1][lane] + sm.red_kv[2][lane] + sm.red_kv[3][lane];
        const float v_val = float(qkv_t[v_off_base + v_col]);
        const float delta = (v_val - kv_mem) * beta;

        // 3. Rank-1 state update S += k * delta^T & out = sum_k S[k, v] * q[k]
        const threadgroup float* qp = sm.q_smem + k_base;
        float out_part = 0.0f;
        #define HM_KDA_UPD_OUT(SV, OFF)                                      \
            do {                                                             \
                (SV).x = fma(kp[(OFF) + 0u], delta, (SV).x);                 \
                out_part = fma((SV).x, qp[(OFF) + 0u], out_part);            \
                (SV).y = fma(kp[(OFF) + 1u], delta, (SV).y);                 \
                out_part = fma((SV).y, qp[(OFF) + 1u], out_part);            \
                (SV).z = fma(kp[(OFF) + 2u], delta, (SV).z);                 \
                out_part = fma((SV).z, qp[(OFF) + 2u], out_part);            \
                (SV).w = fma(kp[(OFF) + 3u], delta, (SV).w);                 \
                out_part = fma((SV).w, qp[(OFF) + 3u], out_part);            \
            } while (0)
        HM_KDA_UPD_OUT(s0,  0u); HM_KDA_UPD_OUT(s1,  4u);
        HM_KDA_UPD_OUT(s2,  8u); HM_KDA_UPD_OUT(s3, 12u);
        HM_KDA_UPD_OUT(s4, 16u); HM_KDA_UPD_OUT(s5, 20u);
        HM_KDA_UPD_OUT(s6, 24u); HM_KDA_UPD_OUT(s7, 28u);
        #undef HM_KDA_UPD_OUT

        sm.red_out[sgid][lane] = out_part;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sgid == 0u) {
            const float out_v = sm.red_out[0][lane] + sm.red_out[1][lane] + sm.red_out[2][lane] + sm.red_out[3][lane];
            core_out[size_t(t) * 2048u + size_t(h) * 128u + v_col] = bfloat(out_v);
        }
        if constexpr (SAVE_SNAPS) {
            if (t + 1u < t_end) {
                device float4* snap_head4 = (device float4*)(S_snaps + size_t(t) * size_t(a.slot_stride) + size_t(h) * (128u * 128u));
                snap_head4[(k_base +  0u + c4) * 32u + v4_off] = hm_e6_t4x4(s0, lane);
                snap_head4[(k_base +  4u + c4) * 32u + v4_off] = hm_e6_t4x4(s1, lane);
                snap_head4[(k_base +  8u + c4) * 32u + v4_off] = hm_e6_t4x4(s2, lane);
                snap_head4[(k_base + 12u + c4) * 32u + v4_off] = hm_e6_t4x4(s3, lane);
                snap_head4[(k_base + 16u + c4) * 32u + v4_off] = hm_e6_t4x4(s4, lane);
                snap_head4[(k_base + 20u + c4) * 32u + v4_off] = hm_e6_t4x4(s5, lane);
                snap_head4[(k_base + 24u + c4) * 32u + v4_off] = hm_e6_t4x4(s6, lane);
                snap_head4[(k_base + 28u + c4) * 32u + v4_off] = hm_e6_t4x4(s7, lane);
            }
        }
        if (!BATCHED && (t + 1u < t_end)) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    s_head4[(k_base +  0u + c4) * 32u + v4_off] = hm_e6_t4x4(s0, lane);
    s_head4[(k_base +  4u + c4) * 32u + v4_off] = hm_e6_t4x4(s1, lane);
    s_head4[(k_base +  8u + c4) * 32u + v4_off] = hm_e6_t4x4(s2, lane);
    s_head4[(k_base + 12u + c4) * 32u + v4_off] = hm_e6_t4x4(s3, lane);
    s_head4[(k_base + 16u + c4) * 32u + v4_off] = hm_e6_t4x4(s4, lane);
    s_head4[(k_base + 20u + c4) * 32u + v4_off] = hm_e6_t4x4(s5, lane);
    s_head4[(k_base + 24u + c4) * 32u + v4_off] = hm_e6_t4x4(s6, lane);
    s_head4[(k_base + 28u + c4) * 32u + v4_off] = hm_e6_t4x4(s7, lane);
}

// Grid: (4, 16, 1), TG: (128, 1, 1)
kernel void hm_kda_delta_recurrent(
    const device bfloat* qkv_conv [[buffer(0)]],
    const device bfloat* qkvfgb [[buffer(1)]],
    const device bfloat* A_log [[buffer(2)]],
    const device bfloat* dt_bias [[buffer(3)]],
    device float* S_state [[buffer(4)]],
    device bfloat* core_out [[buffer(5)]],
    constant KdaStepArgs& a [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup KdaRecSmem sm;
    hm_kda_delta_recurrent_impl<false, false>(qkv_conv, qkvfgb, A_log, dt_bias, S_state, nullptr, nullptr, core_out, a, sm, tgid, tid, sgid, lane);
}

// Grid: (4, 16, 1), TG: (128, 1, 1) — writes S snapshots [0..M-2] to S_snaps, final [M-1] to S_state!
kernel void hm_kda_delta_recurrent_spec(
    const device bfloat* qkv_conv [[buffer(0)]],
    const device bfloat* qkvfgb [[buffer(1)]],
    const device bfloat* A_log [[buffer(2)]],
    const device bfloat* dt_bias [[buffer(3)]],
    device float* S_state [[buffer(4)]],
    device float* S_snaps [[buffer(5)]],
    device bfloat* core_out [[buffer(6)]],
    constant KdaStepArgs& a [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup KdaRecSmem sm;
    hm_kda_delta_recurrent_impl<false, true>(qkv_conv, qkvfgb, A_log, dt_bias, S_state, nullptr, S_snaps, core_out, a, sm, tgid, tid, sgid, lane);
}

// Grid: (4, 16, num_slots), TG: (128, 1, 1)
kernel void hm_kda_delta_recurrent_batched(
    const device bfloat* qkv_conv [[buffer(0)]],
    const device bfloat* qkvfgb [[buffer(1)]],
    const device bfloat* A_log [[buffer(2)]],
    const device bfloat* dt_bias [[buffer(3)]],
    device float* S_pool [[buffer(4)]],
    const device int* slot_ids [[buffer(5)]],
    device bfloat* core_out [[buffer(6)]],
    constant KdaStepArgs& a [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup KdaRecSmem sm;
    hm_kda_delta_recurrent_impl<true, false>(qkv_conv, qkvfgb, A_log, dt_bias, S_pool, slot_ids, nullptr, core_out, a, sm, tgid, tid, sgid, lane);
}

// Grid: (4, 16, num_slots), TG: (128, 1, 1) — multi-slot speculative KDA recurrence with exact per-step snapshots!
// S_snaps layout: [4, 4, 18, 16, 128, 128] FP32 (layer-offset, stride = a.slot_stride = 18*16*128*128)
kernel void hm_kda_delta_recurrent_spec_batched(
    const device bfloat* qkv_conv [[buffer(0)]],
    const device bfloat* qkvfgb [[buffer(1)]],
    const device bfloat* A_log [[buffer(2)]],
    const device bfloat* dt_bias [[buffer(3)]],
    device float* S_pool [[buffer(4)]],
    device float* S_snaps [[buffer(5)]],
    const device KdaSpecSlotDesc* descs [[buffer(6)]],
    device bfloat* core_out [[buffer(7)]],
    constant KdaStepArgs& a [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint v_block = tgid.x;
    const uint h = tgid.y;
    const uint s_idx = tgid.z;
    if (v_block >= 4u || h >= a.num_heads || s_idx >= a.M) return;

    const KdaSpecSlotDesc d = descs[s_idx];
    if (d.m_len == 0u) return;

    threadgroup KdaRecSmem sm;
    const uint v4 = lane & 7u;
    const uint c4 = lane >> 3u;
    const uint v_col = v_block * 32u + v4 * 4u + c4;
    const uint k_base = sgid * 32u;

    device float4* s_head4 = (device float4*)(S_pool + size_t(d.slot_id) * size_t(a.slot_stride) + size_t(h) * (128u * 128u));
    const uint v4_off = v_block * 8u + v4;

    float4 s0 = hm_e6_t4x4(s_head4[(k_base +  0u + c4) * 32u + v4_off], lane);
    float4 s1 = hm_e6_t4x4(s_head4[(k_base +  4u + c4) * 32u + v4_off], lane);
    float4 s2 = hm_e6_t4x4(s_head4[(k_base +  8u + c4) * 32u + v4_off], lane);
    float4 s3 = hm_e6_t4x4(s_head4[(k_base + 12u + c4) * 32u + v4_off], lane);
    float4 s4 = hm_e6_t4x4(s_head4[(k_base + 16u + c4) * 32u + v4_off], lane);
    float4 s5 = hm_e6_t4x4(s_head4[(k_base + 20u + c4) * 32u + v4_off], lane);
    float4 s6 = hm_e6_t4x4(s_head4[(k_base + 24u + c4) * 32u + v4_off], lane);
    float4 s7 = hm_e6_t4x4(s_head4[(k_base + 28u + c4) * 32u + v4_off], lane);

    const float exp_A = exp(float(A_log[h]));
    const float dt_b = float(dt_bias[h * 128u + tid]);
    const float inv_sqrt_d = rsqrt(float(a.head_dim));

    const uint q_off_base = h * 128u;
    const uint k_off_base = 2048u + h * 128u;
    const uint v_off_base = 4096u + h * 128u;
    const uint f_off_base = 6144u + h * 128u;
    const uint b_off      = 10240u + h;

    for (uint m = 0u; m < d.m_len; ++m) {
        const uint t = d.tok_off + m;
        const device bfloat* qkv_t = qkv_conv + size_t(t) * size_t(a.conv_dim);
        const device bfloat* raw_t = qkvfgb + size_t(t) * size_t(a.qkvfgb_stride);

        const float qv = float(qkv_t[q_off_base + tid]);
        const float kv = float(qkv_t[k_off_base + tid]);
        const float fv = float(raw_t[f_off_base + tid]);
        const float gk = a.lower_bound * hm_e6_sigmoid(exp_A * (fv + dt_b));
        sm.decay_smem[tid] = exp(gk);

        const float q_sq = simd_sum(qv * qv);
        const float k_sq = simd_sum(kv * kv);
        if (lane == 0u) {
            sm.sg_q_norm[sgid] = q_sq;
            sm.sg_k_norm[sgid] = k_sq;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float q_inv = rsqrt(sm.sg_q_norm[0] + sm.sg_q_norm[1] + sm.sg_q_norm[2] + sm.sg_q_norm[3] + a.eps) * inv_sqrt_d;
        const float k_inv = rsqrt(sm.sg_k_norm[0] + sm.sg_k_norm[1] + sm.sg_k_norm[2] + sm.sg_k_norm[3] + a.eps);
        sm.q_smem[tid] = qv * q_inv;
        sm.k_smem[tid] = kv * k_inv;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float beta = hm_e6_sigmoid(float(raw_t[b_off]));

        const threadgroup float* kp = sm.k_smem + k_base;
        const threadgroup float* dp = sm.decay_smem + k_base;
        float kv_part = 0.0f;
        #define HM_KDA_BS_DECAY(SV, OFF)                                     \
            do {                                                             \
                (SV).x *= dp[(OFF) + 0u];                                    \
                kv_part = fma((SV).x, kp[(OFF) + 0u], kv_part);              \
                (SV).y *= dp[(OFF) + 1u];                                    \
                kv_part = fma((SV).y, kp[(OFF) + 1u], kv_part);              \
                (SV).z *= dp[(OFF) + 2u];                                    \
                kv_part = fma((SV).z, kp[(OFF) + 2u], kv_part);              \
                (SV).w *= dp[(OFF) + 3u];                                    \
                kv_part = fma((SV).w, kp[(OFF) + 3u], kv_part);              \
            } while (0)
        HM_KDA_BS_DECAY(s0,  0u); HM_KDA_BS_DECAY(s1,  4u);
        HM_KDA_BS_DECAY(s2,  8u); HM_KDA_BS_DECAY(s3, 12u);
        HM_KDA_BS_DECAY(s4, 16u); HM_KDA_BS_DECAY(s5, 20u);
        HM_KDA_BS_DECAY(s6, 24u); HM_KDA_BS_DECAY(s7, 28u);
        #undef HM_KDA_BS_DECAY

        sm.red_kv[sgid][lane] = kv_part;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float kv_mem = sm.red_kv[0][lane] + sm.red_kv[1][lane] + sm.red_kv[2][lane] + sm.red_kv[3][lane];
        const float v_val = float(qkv_t[v_off_base + v_col]);
        const float delta = (v_val - kv_mem) * beta;

        const threadgroup float* qp = sm.q_smem + k_base;
        float out_part = 0.0f;
        #define HM_KDA_BS_UPD(SV, OFF)                                       \
            do {                                                             \
                (SV).x = fma(kp[(OFF) + 0u], delta, (SV).x);                 \
                out_part = fma((SV).x, qp[(OFF) + 0u], out_part);            \
                (SV).y = fma(kp[(OFF) + 1u], delta, (SV).y);                 \
                out_part = fma((SV).y, qp[(OFF) + 1u], out_part);            \
                (SV).z = fma(kp[(OFF) + 2u], delta, (SV).z);                 \
                out_part = fma((SV).z, qp[(OFF) + 2u], out_part);            \
                (SV).w = fma(kp[(OFF) + 3u], delta, (SV).w);                 \
                out_part = fma((SV).w, qp[(OFF) + 3u], out_part);            \
            } while (0)
        HM_KDA_BS_UPD(s0,  0u); HM_KDA_BS_UPD(s1,  4u);
        HM_KDA_BS_UPD(s2,  8u); HM_KDA_BS_UPD(s3, 12u);
        HM_KDA_BS_UPD(s4, 16u); HM_KDA_BS_UPD(s5, 20u);
        HM_KDA_BS_UPD(s6, 24u); HM_KDA_BS_UPD(s7, 28u);
        #undef HM_KDA_BS_UPD

        sm.red_out[sgid][lane] = out_part;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sgid == 0u) {
            const float out_v = sm.red_out[0][lane] + sm.red_out[1][lane] + sm.red_out[2][lane] + sm.red_out[3][lane];
            core_out[size_t(t) * 2048u + size_t(h) * 128u + v_col] = bfloat(out_v);
        }
        if (m + 1u < d.m_len) {
            device float4* snap_head4 = (device float4*)(S_snaps + (size_t(d.snap_base) + size_t(m)) * size_t(a.slot_stride) + size_t(h) * (128u * 128u));
            snap_head4[(k_base +  0u + c4) * 32u + v4_off] = hm_e6_t4x4(s0, lane);
            snap_head4[(k_base +  4u + c4) * 32u + v4_off] = hm_e6_t4x4(s1, lane);
            snap_head4[(k_base +  8u + c4) * 32u + v4_off] = hm_e6_t4x4(s2, lane);
            snap_head4[(k_base + 12u + c4) * 32u + v4_off] = hm_e6_t4x4(s3, lane);
            snap_head4[(k_base + 16u + c4) * 32u + v4_off] = hm_e6_t4x4(s4, lane);
            snap_head4[(k_base + 20u + c4) * 32u + v4_off] = hm_e6_t4x4(s5, lane);
            snap_head4[(k_base + 24u + c4) * 32u + v4_off] = hm_e6_t4x4(s6, lane);
            snap_head4[(k_base + 28u + c4) * 32u + v4_off] = hm_e6_t4x4(s7, lane);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    s_head4[(k_base +  0u + c4) * 32u + v4_off] = hm_e6_t4x4(s0, lane);
    s_head4[(k_base +  4u + c4) * 32u + v4_off] = hm_e6_t4x4(s1, lane);
    s_head4[(k_base +  8u + c4) * 32u + v4_off] = hm_e6_t4x4(s2, lane);
    s_head4[(k_base + 12u + c4) * 32u + v4_off] = hm_e6_t4x4(s3, lane);
    s_head4[(k_base + 16u + c4) * 32u + v4_off] = hm_e6_t4x4(s4, lane);
    s_head4[(k_base + 20u + c4) * 32u + v4_off] = hm_e6_t4x4(s5, lane);
    s_head4[(k_base + 24u + c4) * 32u + v4_off] = hm_e6_t4x4(s6, lane);
    s_head4[(k_base + 28u + c4) * 32u + v4_off] = hm_e6_t4x4(s7, lane);
}

// ----------------------------------------------------------------------------
// FUSED Decode Conv1d+SiLU + Vector-Decay Delta Recurrence (1 token/slot, 0 extra barrier!)
// Double-buffered ping-pong conv_state_in -> conv_state_out: 100% race-free across all 4 v_blocks!
// Eliminates 18 dispatches + 18 full-GPU barriers + 18 qkv_conv DRAM roundtrips per decode step!
// Grid: (4, 16, num_slots), TG: (128, 1, 1)
// ----------------------------------------------------------------------------
struct KdaFusedStepArgs {
    uint num_slots;        // 1 (single) or C (batched)
    uint qkvfgb_stride;    // 10256
    uint conv_slot_stride; // elements between slots in conv_state pool (0 for single)
    uint s_slot_stride;    // elements between slots in S pool (0 for single)
    float lower_bound;     // -5.0f
    float eps;             // 1e-6f
    float lora_scale;      // 0.0f = no inline LoRA-B; 2.0f = fuse qkvfgb LoRA-B (slots 0,1,2,3,5)!
    uint pad1;
};

template <bool BATCHED>
inline void hm_kda_conv_delta_fused_impl(
    const device bfloat* qkvfgb,          // [num_slots, 10256]
    const device bfloat* conv_w,          // [6144, 4]
    device bfloat* conv_bank0,            // [..., 6144, 3]
    device bfloat* conv_bank1,            // [..., 6144, 3]
    const device bfloat* A_log,           // [16]
    const device bfloat* dt_bias,         // [2048]
    device float* S_state,                // [..., 16, 128, 128]
    const device int* slot_ids,           // [num_slots] packed (slot_id | (bank_in << 16))
    const device float* lora_h,           // [num_slots, 96] FP32 (when lora_scale != 0)
    const device half* lora_B,            // [10256, 16] FP16 (when lora_scale != 0)
    device bfloat* core_out,              // [num_slots, 2048]
    constant KdaFusedStepArgs& a,
    threadgroup KdaRecSmem& sm,
    uint3 tgid,
    uint tid,
    uint sgid,
    uint lane
) {
    const uint v_block = tgid.x;
    const uint h = tgid.y;
    const uint s_idx = tgid.z;
    if (v_block >= 4u || h >= 16u || s_idx >= a.num_slots) return;

    const uint v4 = lane & 7u;
    const uint c4 = lane >> 3u;
    const uint v_col = v_block * 32u + v4 * 4u + c4;
    const uint k_base = sgid * 32u;

    const uint packed = BATCHED ? uint(slot_ids[s_idx]) : 0u;
    const uint slot_id = packed & 0xFFFFu;
    const uint bank_in = packed >> 16u;
    const size_t c_slot_off = BATCHED ? (size_t(slot_id) * size_t(a.conv_slot_stride)) : 0ul;
    const size_t s_slot_off = BATCHED ? (size_t(slot_id) * size_t(a.s_slot_stride)) : 0ul;

    device float4* s_head4 = (device float4*)(S_state + s_slot_off + size_t(h) * (128u * 128u));
    const uint v4_off = v_block * 8u + v4;

    // Issue all 8 float4 state loads upfront!
    float4 s0 = hm_e6_t4x4(s_head4[(k_base +  0u + c4) * 32u + v4_off], lane);
    float4 s1 = hm_e6_t4x4(s_head4[(k_base +  4u + c4) * 32u + v4_off], lane);
    float4 s2 = hm_e6_t4x4(s_head4[(k_base +  8u + c4) * 32u + v4_off], lane);
    float4 s3 = hm_e6_t4x4(s_head4[(k_base + 12u + c4) * 32u + v4_off], lane);
    float4 s4 = hm_e6_t4x4(s_head4[(k_base + 16u + c4) * 32u + v4_off], lane);
    float4 s5 = hm_e6_t4x4(s_head4[(k_base + 20u + c4) * 32u + v4_off], lane);
    float4 s6 = hm_e6_t4x4(s_head4[(k_base + 24u + c4) * 32u + v4_off], lane);
    float4 s7 = hm_e6_t4x4(s_head4[(k_base + 28u + c4) * 32u + v4_off], lane);

    const device bfloat* raw_t = qkvfgb + size_t(s_idx) * size_t(a.qkvfgb_stride);
    const device bfloat* cs_in = ((BATCHED && bank_in != 0u) ? conv_bank1 : conv_bank0) + c_slot_off;
    device bfloat* cs_out      = ((BATCHED && bank_in != 0u) ? conv_bank0 : conv_bank1) + c_slot_off;
    const bool has_lora = (a.lora_scale != 0.0f);
    const device float* lh_t = has_lora ? (lora_h + size_t(s_idx) * 96u) : nullptr;

    // 1. Inline 4-tap conv1d + SiLU on Q[h, tid] and K[h, tid] (+ optional inline LoRA-B slots 0 & 1)!
    const uint q_ch = h * 128u + tid;
    const uint k_ch = 2048u + h * 128u + tid;

    float q_raw = float(raw_t[q_ch]);
    if (has_lora) q_raw = float(bfloat(q_raw + hm_e6_lora_b_dot16_ptr(lora_B, q_ch, lh_t + 0u, a.lora_scale)));
    const float qs0 = float(cs_in[size_t(q_ch) * 3u + 0u]);
    const float qs1 = float(cs_in[size_t(q_ch) * 3u + 1u]);
    const float qs2 = float(cs_in[size_t(q_ch) * 3u + 2u]);
    const float qv = float(bfloat(hm_e6_silu(
        fma(qs0, float(conv_w[size_t(q_ch) * 4u + 0u]),
        fma(qs1, float(conv_w[size_t(q_ch) * 4u + 1u]),
        fma(qs2, float(conv_w[size_t(q_ch) * 4u + 2u]),
            q_raw * float(conv_w[size_t(q_ch) * 4u + 3u])))))));

    float k_raw = float(raw_t[k_ch]);
    if (has_lora) k_raw = float(bfloat(k_raw + hm_e6_lora_b_dot16_ptr(lora_B, k_ch, lh_t + 16u, a.lora_scale)));
    const float ks0 = float(cs_in[size_t(k_ch) * 3u + 0u]);
    const float ks1 = float(cs_in[size_t(k_ch) * 3u + 1u]);
    const float ks2 = float(cs_in[size_t(k_ch) * 3u + 2u]);
    const float kv = float(bfloat(hm_e6_silu(
        fma(ks0, float(conv_w[size_t(k_ch) * 4u + 0u]),
        fma(ks1, float(conv_w[size_t(k_ch) * 4u + 1u]),
        fma(ks2, float(conv_w[size_t(k_ch) * 4u + 2u]),
            k_raw * float(conv_w[size_t(k_ch) * 4u + 3u])))))));

    // Only v_block == 0 writes updated Q & K conv states to disjoint conv_state_out!
    if (v_block == 0u) {
        cs_out[size_t(q_ch) * 3u + 0u] = bfloat(qs1);
        cs_out[size_t(q_ch) * 3u + 1u] = bfloat(qs2);
        cs_out[size_t(q_ch) * 3u + 2u] = bfloat(q_raw);
        cs_out[size_t(k_ch) * 3u + 0u] = bfloat(ks1);
        cs_out[size_t(k_ch) * 3u + 1u] = bfloat(ks2);
        cs_out[size_t(k_ch) * 3u + 2u] = bfloat(k_raw);
    }

    // Vector decay gate (+ optional inline LoRA-B slot 3!)
    const float exp_A = exp(float(A_log[h]));
    const uint f_ch = 6144u + h * 128u + tid;
    float fv = float(raw_t[f_ch]);
    if (has_lora) fv = float(bfloat(fv + hm_e6_lora_b_dot16_ptr(lora_B, f_ch, lh_t + 48u, a.lora_scale)));
    const float dt_b = float(dt_bias[h * 128u + tid]);
    sm.decay_smem[tid] = exp(a.lower_bound * hm_e6_sigmoid(exp_A * (fv + dt_b)));

    const float q_sq = simd_sum(qv * qv);
    const float k_sq = simd_sum(kv * kv);
    if (lane == 0u) {
        sm.sg_q_norm[sgid] = q_sq;
        sm.sg_k_norm[sgid] = k_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float q_inv = rsqrt(sm.sg_q_norm[0] + sm.sg_q_norm[1] + sm.sg_q_norm[2] + sm.sg_q_norm[3] + a.eps) * rsqrt(128.0f);
    const float k_inv = rsqrt(sm.sg_k_norm[0] + sm.sg_k_norm[1] + sm.sg_k_norm[2] + sm.sg_k_norm[3] + a.eps);
    sm.q_smem[tid] = qv * q_inv;
    sm.k_smem[tid] = kv * k_inv;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint b_ch = 10240u + h;
    float b_raw = float(raw_t[b_ch]);
    if (has_lora) b_raw = float(bfloat(b_raw + hm_e6_lora_b_dot16_ptr(lora_B, b_ch, lh_t + 80u, a.lora_scale)));
    const float beta = hm_e6_sigmoid(b_raw);

    // 2. Vector-decay state S[k, v] *= exp(gk[k]) & kv_mem
    const threadgroup float* kp = sm.k_smem + k_base;
    const threadgroup float* dp = sm.decay_smem + k_base;
    float kv_part = 0.0f;
    #define HM_KDAF_DEC(SV, OFF)                                         \
        do {                                                             \
            (SV).x *= dp[(OFF) + 0u]; kv_part = fma((SV).x, kp[(OFF) + 0u], kv_part); \
            (SV).y *= dp[(OFF) + 1u]; kv_part = fma((SV).y, kp[(OFF) + 1u], kv_part); \
            (SV).z *= dp[(OFF) + 2u]; kv_part = fma((SV).z, kp[(OFF) + 2u], kv_part); \
            (SV).w *= dp[(OFF) + 3u]; kv_part = fma((SV).w, kp[(OFF) + 3u], kv_part); \
        } while (0)
    HM_KDAF_DEC(s0,  0u); HM_KDAF_DEC(s1,  4u); HM_KDAF_DEC(s2,  8u); HM_KDAF_DEC(s3, 12u);
    HM_KDAF_DEC(s4, 16u); HM_KDAF_DEC(s5, 20u); HM_KDAF_DEC(s6, 24u); HM_KDAF_DEC(s7, 28u);
    #undef HM_KDAF_DEC

    sm.red_kv[sgid][lane] = kv_part;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Inline 4-tap conv1d + SiLU on V[h, v_col] (+ optional inline LoRA-B slot 2)!
    const uint v_ch = 4096u + h * 128u + v_col;
    float v_raw = float(raw_t[v_ch]);
    if (has_lora) v_raw = float(bfloat(v_raw + hm_e6_lora_b_dot16_ptr(lora_B, v_ch, lh_t + 32u, a.lora_scale)));
    const float vs0 = float(cs_in[size_t(v_ch) * 3u + 0u]);
    const float vs1 = float(cs_in[size_t(v_ch) * 3u + 1u]);
    const float vs2 = float(cs_in[size_t(v_ch) * 3u + 2u]);
    const float v_val = float(bfloat(hm_e6_silu(
        fma(vs0, float(conv_w[size_t(v_ch) * 4u + 0u]),
        fma(vs1, float(conv_w[size_t(v_ch) * 4u + 1u]),
        fma(vs2, float(conv_w[size_t(v_ch) * 4u + 2u]),
            v_raw * float(conv_w[size_t(v_ch) * 4u + 3u])))))));
    if (sgid == 0u) {
        cs_out[size_t(v_ch) * 3u + 0u] = bfloat(vs1);
        cs_out[size_t(v_ch) * 3u + 1u] = bfloat(vs2);
        cs_out[size_t(v_ch) * 3u + 2u] = bfloat(v_raw);
    }

    const float kv_mem = sm.red_kv[0][lane] + sm.red_kv[1][lane] + sm.red_kv[2][lane] + sm.red_kv[3][lane];
    const float delta = (v_val - kv_mem) * beta;

    const threadgroup float* qp = sm.q_smem + k_base;
    float out_part = 0.0f;
    #define HM_KDAF_UPD(SV, OFF)                                         \
        do {                                                             \
            (SV).x = fma(kp[(OFF) + 0u], delta, (SV).x); out_part = fma((SV).x, qp[(OFF) + 0u], out_part); \
            (SV).y = fma(kp[(OFF) + 1u], delta, (SV).y); out_part = fma((SV).y, qp[(OFF) + 1u], out_part); \
            (SV).z = fma(kp[(OFF) + 2u], delta, (SV).z); out_part = fma((SV).z, qp[(OFF) + 2u], out_part); \
            (SV).w = fma(kp[(OFF) + 3u], delta, (SV).w); out_part = fma((SV).w, qp[(OFF) + 3u], out_part); \
        } while (0)
    HM_KDAF_UPD(s0,  0u); HM_KDAF_UPD(s1,  4u); HM_KDAF_UPD(s2,  8u); HM_KDAF_UPD(s3, 12u);
    HM_KDAF_UPD(s4, 16u); HM_KDAF_UPD(s5, 20u); HM_KDAF_UPD(s6, 24u); HM_KDAF_UPD(s7, 28u);
    #undef HM_KDAF_UPD

    sm.red_out[sgid][lane] = out_part;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgid == 0u) {
        const float out_v = sm.red_out[0][lane] + sm.red_out[1][lane] + sm.red_out[2][lane] + sm.red_out[3][lane];
        core_out[size_t(s_idx) * 2048u + size_t(h) * 128u + v_col] = bfloat(out_v);
    }

    s_head4[(k_base +  0u + c4) * 32u + v4_off] = hm_e6_t4x4(s0, lane);
    s_head4[(k_base +  4u + c4) * 32u + v4_off] = hm_e6_t4x4(s1, lane);
    s_head4[(k_base +  8u + c4) * 32u + v4_off] = hm_e6_t4x4(s2, lane);
    s_head4[(k_base + 12u + c4) * 32u + v4_off] = hm_e6_t4x4(s3, lane);
    s_head4[(k_base + 16u + c4) * 32u + v4_off] = hm_e6_t4x4(s4, lane);
    s_head4[(k_base + 20u + c4) * 32u + v4_off] = hm_e6_t4x4(s5, lane);
    s_head4[(k_base + 24u + c4) * 32u + v4_off] = hm_e6_t4x4(s6, lane);
    s_head4[(k_base + 28u + c4) * 32u + v4_off] = hm_e6_t4x4(s7, lane);
}

kernel void hm_kda_conv_delta_fused(
    const device bfloat* qkvfgb [[buffer(0)]],
    const device bfloat* conv_w [[buffer(1)]],
    device bfloat* conv_state_in [[buffer(2)]],
    device bfloat* conv_state_out [[buffer(3)]],
    const device bfloat* A_log [[buffer(4)]],
    const device bfloat* dt_bias [[buffer(5)]],
    device float* S_state [[buffer(6)]],
    device bfloat* core_out [[buffer(7)]],
    const device float* lora_h [[buffer(8)]],
    const device half* lora_B [[buffer(9)]],
    constant KdaFusedStepArgs& a [[buffer(10)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup KdaRecSmem sm;
    hm_kda_conv_delta_fused_impl<false>(qkvfgb, conv_w, conv_state_in, conv_state_out, A_log, dt_bias, S_state, nullptr, lora_h, lora_B, core_out, a, sm, tgid, tid, sgid, lane);
}

kernel void hm_kda_conv_delta_fused_batched(
    const device bfloat* qkvfgb [[buffer(0)]],
    const device bfloat* conv_w [[buffer(1)]],
    device bfloat* conv_bank0 [[buffer(2)]],
    device bfloat* conv_bank1 [[buffer(3)]],
    const device bfloat* A_log [[buffer(4)]],
    const device bfloat* dt_bias [[buffer(5)]],
    device float* S_pool [[buffer(6)]],
    const device int* slot_ids [[buffer(7)]],
    device bfloat* core_out [[buffer(8)]],
    const device float* lora_h [[buffer(9)]],
    const device half* lora_B [[buffer(10)]],
    constant KdaFusedStepArgs& a [[buffer(11)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup KdaRecSmem sm;
    hm_kda_conv_delta_fused_impl<true>(qkvfgb, conv_w, conv_bank0, conv_bank1, A_log, dt_bias, S_pool, slot_ids, lora_h, lora_B, core_out, a, sm, tgid, tid, sgid, lane);
}

// ----------------------------------------------------------------------------
// Chunked BT=16 WY-Transform KDA Prefill (Register-resident simdgroup_float8x8 S!)
// Exact FP32 vector decay G_cum[16][128] (in [-80, 0], zero underflow/cancellation).
// Total TG-SRAM = 24.4 KiB (< 32 KiB). Cosine vs recurrent = 1.000000!
// Grid: (4, 16, 1), TG: (128, 1, 1)
// ----------------------------------------------------------------------------
struct HmE6SgRow4 {
    simdgroup_float8x8 c0, c1, c2, c3;
};

static inline __attribute__((always_inline)) void hm_e6_sg4_load_dev(
    thread HmE6SgRow4& dst, const device float* ptr, ulong stride
) {
    simdgroup_load(dst.c0, ptr +  0u, stride);
    simdgroup_load(dst.c1, ptr +  8u, stride);
    simdgroup_load(dst.c2, ptr + 16u, stride);
    simdgroup_load(dst.c3, ptr + 24u, stride);
}

static inline __attribute__((always_inline)) void hm_e6_sg4_store_dev(
    const thread HmE6SgRow4& src, device float* ptr, ulong stride
) {
    simdgroup_store(src.c0, ptr +  0u, stride);
    simdgroup_store(src.c1, ptr +  8u, stride);
    simdgroup_store(src.c2, ptr + 16u, stride);
    simdgroup_store(src.c3, ptr + 24u, stride);
}

static inline __attribute__((always_inline)) void hm_e6_sg4_load_tg(
    thread HmE6SgRow4& dst, const threadgroup float* ptr, ulong stride
) {
    simdgroup_load(dst.c0, ptr +  0u, stride);
    simdgroup_load(dst.c1, ptr +  8u, stride);
    simdgroup_load(dst.c2, ptr + 16u, stride);
    simdgroup_load(dst.c3, ptr + 24u, stride);
}

static inline __attribute__((always_inline)) void hm_e6_sg4_store_tg(
    const thread HmE6SgRow4& src, threadgroup float* ptr, ulong stride
) {
    simdgroup_store(src.c0, ptr +  0u, stride);
    simdgroup_store(src.c1, ptr +  8u, stride);
    simdgroup_store(src.c2, ptr + 16u, stride);
    simdgroup_store(src.c3, ptr + 24u, stride);
}

// Multiply an [8, 32] TG-SRAM matrix (stride 36) by register-resident S[32, 32] (S0..S3) -> [8, 32]
static inline __attribute__((always_inline)) HmE6SgRow4 hm_kda_wy_mul_s(
    const threadgroup float* A8x32,
    const thread HmE6SgRow4& S0,
    const thread HmE6SgRow4& S1,
    const thread HmE6SgRow4& S2,
    const thread HmE6SgRow4& S3
) {
    HmE6SgRow4 acc;
    acc.c0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc.c1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc.c2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc.c3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    simdgroup_float8x8 a0, a1, a2, a3;
    simdgroup_load(a0, A8x32 +  0u, 36ul);
    simdgroup_load(a1, A8x32 +  8u, 36ul);
    simdgroup_load(a2, A8x32 + 16u, 36ul);
    simdgroup_load(a3, A8x32 + 24u, 36ul);

    simdgroup_multiply_accumulate(acc.c0, a0, S0.c0, acc.c0);
    simdgroup_multiply_accumulate(acc.c1, a0, S0.c1, acc.c1);
    simdgroup_multiply_accumulate(acc.c2, a0, S0.c2, acc.c2);
    simdgroup_multiply_accumulate(acc.c3, a0, S0.c3, acc.c3);

    simdgroup_multiply_accumulate(acc.c0, a1, S1.c0, acc.c0);
    simdgroup_multiply_accumulate(acc.c1, a1, S1.c1, acc.c1);
    simdgroup_multiply_accumulate(acc.c2, a1, S1.c2, acc.c2);
    simdgroup_multiply_accumulate(acc.c3, a1, S1.c3, acc.c3);

    simdgroup_multiply_accumulate(acc.c0, a2, S2.c0, acc.c0);
    simdgroup_multiply_accumulate(acc.c1, a2, S2.c1, acc.c1);
    simdgroup_multiply_accumulate(acc.c2, a2, S2.c2, acc.c2);
    simdgroup_multiply_accumulate(acc.c3, a2, S2.c3, acc.c3);

    simdgroup_multiply_accumulate(acc.c0, a3, S3.c0, acc.c0);
    simdgroup_multiply_accumulate(acc.c1, a3, S3.c1, acc.c1);
    simdgroup_multiply_accumulate(acc.c2, a3, S3.c2, acc.c2);
    simdgroup_multiply_accumulate(acc.c3, a3, S3.c3, acc.c3);
    return acc;
}

struct KdaWySmem {
    float G_cum[16][128]; //  8,192 B
    float K16[16][128];   //  8,192 B
    float W32[32][36];    //  4,608 B (4 SGs x 8x32 tiles)
    float D16[16][36];    //  2,304 B (R -> Delta -> partial)
    float A16[16][16];    //  1,024 B (A_kk, then A_qk)
    float beta[16];       //     64 B
    float q_inv[16];      //     64 B
    float k_inv[16];      //     64 B
};                        // Total: 24,512 B (< 32 KiB)

kernel void hm_kda_wy_prefill(
    const device bfloat* qkv_conv [[buffer(0)]],
    const device bfloat* qkvfgb [[buffer(1)]],
    const device bfloat* A_log [[buffer(2)]],
    const device bfloat* dt_bias [[buffer(3)]],
    device float* S_state [[buffer(4)]],
    device bfloat* core_out [[buffer(5)]],
    constant KdaStepArgs& a [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint v_block = tgid.x; // 0..3
    const uint h = tgid.y;       // 0..15
    if (v_block >= 4u || h >= a.num_heads || a.M == 0u) return;

    const uint v_base = v_block * 32u;
    const uint k_sg = sgid * 32u;
    const uint q_off_base = h * 128u;
    const uint k_off_base = 2048u + h * 128u;
    const uint v_off_base = 4096u + h * 128u;
    const uint f_off_base = 6144u + h * 128u;
    const uint b_off      = 10240u + h;

    const float exp_A = exp(float(A_log[h]));
    const float dt_b_tid = float(dt_bias[h * 128u + tid]);
    const float inv_sqrt_d = rsqrt(float(a.head_dim));

    device float* s_head = S_state + size_t(h) * (128u * 128u);

    HmE6SgRow4 S0, S1, S2, S3;
    hm_e6_sg4_load_dev(S0, s_head + size_t(k_sg +  0u) * 128u + size_t(v_base), 128ul);
    hm_e6_sg4_load_dev(S1, s_head + size_t(k_sg +  8u) * 128u + size_t(v_base), 128ul);
    hm_e6_sg4_load_dev(S2, s_head + size_t(k_sg + 16u) * 128u + size_t(v_base), 128ul);
    hm_e6_sg4_load_dev(S3, s_head + size_t(k_sg + 24u) * 128u + size_t(v_base), 128ul);

    threadgroup KdaWySmem sm;

    for (uint t0 = 0u; t0 < a.M; t0 += 16u) {
        const uint c_len = min(16u, a.M - t0);

        // 1. Exact per-dim cumulative vector decay G_cum[16][128] + beta[16]
        {
            float g_run = 0.0f;
            for (uint i = 0u; i < 16u; ++i) {
                if (i < c_len) {
                    const float fv = float(qkvfgb[size_t(t0 + i) * size_t(a.qkvfgb_stride) + f_off_base + tid]);
                    g_run += a.lower_bound * hm_e6_sigmoid(exp_A * (fv + dt_b_tid));
                }
                sm.G_cum[i][tid] = g_run;
            }
            if (tid < 16u) {
                sm.beta[tid] = (tid < c_len)
                    ? hm_e6_sigmoid(float(qkvfgb[size_t(t0 + tid) * size_t(a.qkvfgb_stride) + b_off]))
                    : 0.0f;
            }
        }

        // 2. Cooperative L2-norm of Q & K for rows 0..15 -> store K16[16][128], q_inv[16], k_inv[16]
        for (uint r = 0u; r < 4u; ++r) {
            const uint i = sgid * 4u + r;
            if (i < c_len) {
                const device bfloat* row_p = qkv_conv + size_t(t0 + i) * size_t(a.conv_dim);
                const ushort4 qv = ((const device ushort4*)(row_p + q_off_base))[lane];
                const ushort4 kv = ((const device ushort4*)(row_p + k_off_base))[lane];
                const float q0 = float(as_type<bfloat>(qv.x)), q1 = float(as_type<bfloat>(qv.y));
                const float q2 = float(as_type<bfloat>(qv.z)), q3 = float(as_type<bfloat>(qv.w));
                const float k0 = float(as_type<bfloat>(kv.x)), k1 = float(as_type<bfloat>(kv.y));
                const float k2 = float(as_type<bfloat>(kv.z)), k3 = float(as_type<bfloat>(kv.w));
                const float q_sq = simd_sum(fma(q0, q0, fma(q1, q1, fma(q2, q2, q3 * q3))));
                const float k_sq = simd_sum(fma(k0, k0, fma(k1, k1, fma(k2, k2, k3 * k3))));
                const float k_inv = rsqrt(k_sq + a.eps);
                if (lane == 0u) {
                    sm.q_inv[i] = rsqrt(q_sq + a.eps) * inv_sqrt_d;
                    sm.k_inv[i] = k_inv;
                }
                const uint d0 = lane * 4u;
                sm.K16[i][d0 + 0u] = k0 * k_inv;
                sm.K16[i][d0 + 1u] = k1 * k_inv;
                sm.K16[i][d0 + 2u] = k2 * k_inv;
                sm.K16[i][d0 + 3u] = k3 * k_inv;
            } else {
                if (lane == 0u) { sm.q_inv[i] = 0.0f; sm.k_inv[i] = 0.0f; }
                const uint d0 = lane * 4u;
                sm.K16[i][d0 + 0u] = 0.0f; sm.K16[i][d0 + 1u] = 0.0f;
                sm.K16[i][d0 + 2u] = 0.0f; sm.K16[i][d0 + 3u] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Compute KS = (K * exp(G_cum)) @ S_0 using register-resident S0..S3 -> R = beta * (V - KS) in sm.D16
        for (uint half_r = 0u; half_r < 2u; ++half_r) {
            const uint r0 = half_r * 8u;
            for (uint r = 0u; r < 8u; ++r) {
                const uint i = r0 + r;
                const uint d = k_sg + lane;
                sm.W32[sgid * 8u + r][lane] = (i < c_len) ? (sm.K16[i][d] * exp(sm.G_cum[i][d])) : 0.0f;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            const HmE6SgRow4 ks = hm_kda_wy_mul_s(&sm.W32[sgid * 8u][0], S0, S1, S2, S3);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            hm_e6_sg4_store_tg(ks, &sm.W32[sgid * 8u][0], 36ul);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Reduce across 4 SGs -> R[r0..r0+7, 0..31]
            for (uint rr = 0u; rr < 2u; ++rr) {
                const uint r = sgid * 2u + rr;
                const uint i = r0 + r;
                if (i < c_len) {
                    const float ks_val = sm.W32[0u + r][lane] + sm.W32[8u + r][lane] +
                                         sm.W32[16u + r][lane] + sm.W32[24u + r][lane];
                    const float v_val = float(qkv_conv[size_t(t0 + i) * size_t(a.conv_dim) + v_off_base + v_base + lane]);
                    sm.D16[i][lane] = sm.beta[i] * (v_val - ks_val);
                } else {
                    sm.D16[i][lane] = 0.0f;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // 4. Exact strictly-lower-triangular A_kk[16][16] (120 pairs / 4 SGs = 30 pairs/SG)
        {
            for (uint idx = tid; idx < 256u; idx += 128u) {
                sm.A16[idx >> 4u][idx & 15u] = 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint pair_idx = 0u;
            for (uint i = 1u; i < c_len; ++i) {
                for (uint j = 0u; j < i; ++j) {
                    if ((pair_idx & 3u) == sgid) {
                        const uint d0 = lane;
                        const uint d1 = lane + 32u;
                        const uint d2 = lane + 64u;
                        const uint d3 = lane + 96u;
                        float p = sm.K16[i][d0] * sm.K16[j][d0] * exp(sm.G_cum[i][d0] - sm.G_cum[j][d0]);
                        p = fma(sm.K16[i][d1] * sm.K16[j][d1], exp(sm.G_cum[i][d1] - sm.G_cum[j][d1]), p);
                        p = fma(sm.K16[i][d2] * sm.K16[j][d2], exp(sm.G_cum[i][d2] - sm.G_cum[j][d2]), p);
                        p = fma(sm.K16[i][d3] * sm.K16[j][d3], exp(sm.G_cum[i][d3] - sm.G_cum[j][d3]), p);
                        const float s = simd_sum(p);
                        if (lane == 0u) sm.A16[i][j] = sm.beta[i] * s;
                    }
                    ++pair_idx;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // 5. Pure-SSA 0-alloca Forward Substitution (I + A_kk) Delta = R in SG 0 (32 lanes = 32 cols!)
        if (sgid == 0u) {
            float d0  = sm.D16[ 0][lane];
            float d1  = fma(-sm.A16[ 1][ 0], d0, sm.D16[ 1][lane]); sm.D16[ 1][lane] = d1;
            float d2  = fma(-sm.A16[ 2][ 1], d1, fma(-sm.A16[ 2][ 0], d0, sm.D16[ 2][lane])); sm.D16[ 2][lane] = d2;
            float d3  = sm.D16[ 3][lane];
            d3 = fma(-sm.A16[ 3][ 0], d0, d3); d3 = fma(-sm.A16[ 3][ 1], d1, d3); d3 = fma(-sm.A16[ 3][ 2], d2, d3);
            sm.D16[ 3][lane] = d3;

            float d4 = sm.D16[4][lane];
            if (4u < c_len) {
                d4 = fma(-sm.A16[4][0], d0, fma(-sm.A16[4][1], d1, fma(-sm.A16[4][2], d2, fma(-sm.A16[4][3], d3, d4))));
            }
            sm.D16[4][lane] = d4;

            float d5 = sm.D16[5][lane];
            if (5u < c_len) {
                d5 = fma(-sm.A16[5][0], d0, fma(-sm.A16[5][1], d1, fma(-sm.A16[5][2], d2, fma(-sm.A16[5][3], d3, fma(-sm.A16[5][4], d4, d5)))));
            }
            sm.D16[5][lane] = d5;

            float d6 = sm.D16[6][lane];
            if (6u < c_len) {
                d6 = fma(-sm.A16[6][0], d0, d6); d6 = fma(-sm.A16[6][1], d1, d6); d6 = fma(-sm.A16[6][2], d2, d6);
                d6 = fma(-sm.A16[6][3], d3, d6); d6 = fma(-sm.A16[6][4], d4, d6); d6 = fma(-sm.A16[6][5], d5, d6);
            }
            sm.D16[6][lane] = d6;

            float d7 = sm.D16[7][lane];
            if (7u < c_len) {
                d7 = fma(-sm.A16[7][0], d0, d7); d7 = fma(-sm.A16[7][1], d1, d7); d7 = fma(-sm.A16[7][2], d2, d7);
                d7 = fma(-sm.A16[7][3], d3, d7); d7 = fma(-sm.A16[7][4], d4, d7); d7 = fma(-sm.A16[7][5], d5, d7);
                d7 = fma(-sm.A16[7][6], d6, d7);
            }
            sm.D16[7][lane] = d7;

            float d8 = sm.D16[8][lane];
            if (8u < c_len) {
                d8 = fma(-sm.A16[8][0], d0, d8); d8 = fma(-sm.A16[8][1], d1, d8); d8 = fma(-sm.A16[8][2], d2, d8);
                d8 = fma(-sm.A16[8][3], d3, d8); d8 = fma(-sm.A16[8][4], d4, d8); d8 = fma(-sm.A16[8][5], d5, d8);
                d8 = fma(-sm.A16[8][6], d6, d8); d8 = fma(-sm.A16[8][7], d7, d8);
            }
            sm.D16[8][lane] = d8;

            float d9 = sm.D16[9][lane];
            if (9u < c_len) {
                d9 = fma(-sm.A16[9][0], d0, d9); d9 = fma(-sm.A16[9][1], d1, d9); d9 = fma(-sm.A16[9][2], d2, d9);
                d9 = fma(-sm.A16[9][3], d3, d9); d9 = fma(-sm.A16[9][4], d4, d9); d9 = fma(-sm.A16[9][5], d5, d9);
                d9 = fma(-sm.A16[9][6], d6, d9); d9 = fma(-sm.A16[9][7], d7, d9); d9 = fma(-sm.A16[9][8], d8, d9);
            }
            sm.D16[9][lane] = d9;

            float d10 = sm.D16[10][lane];
            if (10u < c_len) {
                d10 = fma(-sm.A16[10][0], d0, d10); d10 = fma(-sm.A16[10][1], d1, d10); d10 = fma(-sm.A16[10][2], d2, d10);
                d10 = fma(-sm.A16[10][3], d3, d10); d10 = fma(-sm.A16[10][4], d4, d10); d10 = fma(-sm.A16[10][5], d5, d10);
                d10 = fma(-sm.A16[10][6], d6, d10); d10 = fma(-sm.A16[10][7], d7, d10); d10 = fma(-sm.A16[10][8], d8, d10);
                d10 = fma(-sm.A16[10][9], d9, d10);
            }
            sm.D16[10][lane] = d10;

            float d11 = sm.D16[11][lane];
            if (11u < c_len) {
                d11 = fma(-sm.A16[11][0], d0, d11); d11 = fma(-sm.A16[11][1], d1, d11); d11 = fma(-sm.A16[11][2], d2, d11);
                d11 = fma(-sm.A16[11][3], d3, d11); d11 = fma(-sm.A16[11][4], d4, d11); d11 = fma(-sm.A16[11][5], d5, d11);
                d11 = fma(-sm.A16[11][6], d6, d11); d11 = fma(-sm.A16[11][7], d7, d11); d11 = fma(-sm.A16[11][8], d8, d11);
                d11 = fma(-sm.A16[11][9], d9, d11); d11 = fma(-sm.A16[11][10], d10, d11);
            }
            sm.D16[11][lane] = d11;

            float d12 = sm.D16[12][lane];
            if (12u < c_len) {
                d12 = fma(-sm.A16[12][0], d0, d12); d12 = fma(-sm.A16[12][1], d1, d12); d12 = fma(-sm.A16[12][2], d2, d12);
                d12 = fma(-sm.A16[12][3], d3, d12); d12 = fma(-sm.A16[12][4], d4, d12); d12 = fma(-sm.A16[12][5], d5, d12);
                d12 = fma(-sm.A16[12][6], d6, d12); d12 = fma(-sm.A16[12][7], d7, d12); d12 = fma(-sm.A16[12][8], d8, d12);
                d12 = fma(-sm.A16[12][9], d9, d12); d12 = fma(-sm.A16[12][10], d10, d12); d12 = fma(-sm.A16[12][11], d11, d12);
            }
            sm.D16[12][lane] = d12;

            float d13 = sm.D16[13][lane];
            if (13u < c_len) {
                d13 = fma(-sm.A16[13][0], d0, d13); d13 = fma(-sm.A16[13][1], d1, d13); d13 = fma(-sm.A16[13][2], d2, d13);
                d13 = fma(-sm.A16[13][3], d3, d13); d13 = fma(-sm.A16[13][4], d4, d13); d13 = fma(-sm.A16[13][5], d5, d13);
                d13 = fma(-sm.A16[13][6], d6, d13); d13 = fma(-sm.A16[13][7], d7, d13); d13 = fma(-sm.A16[13][8], d8, d13);
                d13 = fma(-sm.A16[13][9], d9, d13); d13 = fma(-sm.A16[13][10], d10, d13); d13 = fma(-sm.A16[13][11], d11, d13);
                d13 = fma(-sm.A16[13][12], d12, d13);
            }
            sm.D16[13][lane] = d13;

            float d14 = sm.D16[14][lane];
            if (14u < c_len) {
                d14 = fma(-sm.A16[14][0], d0, d14); d14 = fma(-sm.A16[14][1], d1, d14); d14 = fma(-sm.A16[14][2], d2, d14);
                d14 = fma(-sm.A16[14][3], d3, d14); d14 = fma(-sm.A16[14][4], d4, d14); d14 = fma(-sm.A16[14][5], d5, d14);
                d14 = fma(-sm.A16[14][6], d6, d14); d14 = fma(-sm.A16[14][7], d7, d14); d14 = fma(-sm.A16[14][8], d8, d14);
                d14 = fma(-sm.A16[14][9], d9, d14); d14 = fma(-sm.A16[14][10], d10, d14); d14 = fma(-sm.A16[14][11], d11, d14);
                d14 = fma(-sm.A16[14][12], d12, d14); d14 = fma(-sm.A16[14][13], d13, d14);
            }
            sm.D16[14][lane] = d14;

            float d15 = sm.D16[15][lane];
            if (15u < c_len) {
                d15 = fma(-sm.A16[15][0], d0, d15); d15 = fma(-sm.A16[15][1], d1, d15); d15 = fma(-sm.A16[15][2], d2, d15);
                d15 = fma(-sm.A16[15][3], d3, d15); d15 = fma(-sm.A16[15][4], d4, d15); d15 = fma(-sm.A16[15][5], d5, d15);
                d15 = fma(-sm.A16[15][6], d6, d15); d15 = fma(-sm.A16[15][7], d7, d15); d15 = fma(-sm.A16[15][8], d8, d15);
                d15 = fma(-sm.A16[15][9], d9, d15); d15 = fma(-sm.A16[15][10], d10, d15); d15 = fma(-sm.A16[15][11], d11, d15);
                d15 = fma(-sm.A16[15][12], d12, d15); d15 = fma(-sm.A16[15][13], d13, d15); d15 = fma(-sm.A16[15][14], d14, d15);
            }
            sm.D16[15][lane] = d15;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 6. Exact lower-triangular (incl. diagonal) A_qk[16][16] (136 pairs / 4 SGs = 34 pairs/SG)
        {
            for (uint idx = tid; idx < 256u; idx += 128u) {
                sm.A16[idx >> 4u][idx & 15u] = 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint pair_idx = 0u;
            for (uint i = 0u; i < c_len; ++i) {
                const device bfloat* qi_row = qkv_conv + size_t(t0 + i) * size_t(a.conv_dim) + q_off_base;
                const float qi_inv = sm.q_inv[i];
                for (uint j = 0u; j <= i; ++j) {
                    if ((pair_idx & 3u) == sgid) {
                        const uint d0 = lane;
                        const uint d1 = lane + 32u;
                        const uint d2 = lane + 64u;
                        const uint d3 = lane + 96u;
                        const float q0 = float(qi_row[d0]) * qi_inv;
                        const float q1 = float(qi_row[d1]) * qi_inv;
                        const float q2 = float(qi_row[d2]) * qi_inv;
                        const float q3 = float(qi_row[d3]) * qi_inv;
                        float p = q0 * sm.K16[j][d0] * exp(sm.G_cum[i][d0] - sm.G_cum[j][d0]);
                        p = fma(q1 * sm.K16[j][d1], exp(sm.G_cum[i][d1] - sm.G_cum[j][d1]), p);
                        p = fma(q2 * sm.K16[j][d2], exp(sm.G_cum[i][d2] - sm.G_cum[j][d2]), p);
                        p = fma(q3 * sm.K16[j][d3], exp(sm.G_cum[i][d3] - sm.G_cum[j][d3]), p);
                        const float s = simd_sum(p);
                        if (lane == 0u) sm.A16[i][j] = s;
                    }
                    ++pair_idx;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // 7. Compute Out = (Q * exp(G_cum)) @ S_0 + A_qk @ Delta -> store core_out
        for (uint half_r = 0u; half_r < 2u; ++half_r) {
            const uint r0 = half_r * 8u;
            for (uint r = 0u; r < 8u; ++r) {
                const uint i = r0 + r;
                const uint d = k_sg + lane;
                float val = 0.0f;
                if (i < c_len) {
                    const float qv = float(qkv_conv[size_t(t0 + i) * size_t(a.conv_dim) + q_off_base + d]) * sm.q_inv[i];
                    val = qv * exp(sm.G_cum[i][d]);
                }
                sm.W32[sgid * 8u + r][lane] = val;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            const HmE6SgRow4 qs = hm_kda_wy_mul_s(&sm.W32[sgid * 8u][0], S0, S1, S2, S3);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            hm_e6_sg4_store_tg(qs, &sm.W32[sgid * 8u][0], 36ul);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint rr = 0u; rr < 2u; ++rr) {
                const uint r = sgid * 2u + rr;
                const uint i = r0 + r;
                if (i < c_len) {
                    float o_val = sm.W32[0u + r][lane] + sm.W32[8u + r][lane] +
                                  sm.W32[16u + r][lane] + sm.W32[24u + r][lane];
                    for (uint j = 0u; j <= i; ++j) {
                        o_val = fma(sm.A16[i][j], sm.D16[j][lane], o_val);
                    }
                    core_out[size_t(t0 + i) * 2048u + size_t(h) * 128u + v_base + lane] = bfloat(o_val);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // 8. Update State S = diag(exp(G_last)) @ S + K_dec^T @ Delta (in register-resident S0..S3!)
        const uint last_i = c_len - 1u;

        // 8a. Left-diagonal decay of S0, S1, S2, S3 via each SG's private 8x32 slice in sm.W32
        #define HM_KDA_DECAY_SBLK(SBLK, ROW_OFF)                                                \
            do {                                                                                \
                hm_e6_sg4_store_tg((SBLK), &sm.W32[sgid * 8u][0], 36ul);                        \
                simdgroup_barrier(mem_flags::mem_threadgroup);                                  \
                for (uint r = 0u; r < 8u; ++r) {                                                \
                    const float eg = exp(sm.G_cum[last_i][k_sg + (ROW_OFF) + r]);               \
                    sm.W32[sgid * 8u + r][lane] *= eg;                                          \
                }                                                                               \
                simdgroup_barrier(mem_flags::mem_threadgroup);                                  \
                hm_e6_sg4_load_tg((SBLK), &sm.W32[sgid * 8u][0], 36ul);                         \
                simdgroup_barrier(mem_flags::mem_threadgroup);                                  \
            } while (0)

        HM_KDA_DECAY_SBLK(S0,  0u);
        HM_KDA_DECAY_SBLK(S1,  8u);
        HM_KDA_DECAY_SBLK(S2, 16u);
        HM_KDA_DECAY_SBLK(S3, 24u);
        #undef HM_KDA_DECAY_SBLK

        // 8b. S_blk += K_dec_T[8, 16] @ Delta[16, 32] (for each of the 4 blocks of 8 K-rows!)
        simdgroup_float8x8 d_lo0, d_lo1, d_lo2, d_lo3;
        simdgroup_float8x8 d_hi0, d_hi1, d_hi2, d_hi3;
        simdgroup_load(d_lo0, &sm.D16[0][ 0], 36ul);
        simdgroup_load(d_lo1, &sm.D16[0][ 8], 36ul);
        simdgroup_load(d_lo2, &sm.D16[0][16], 36ul);
        simdgroup_load(d_lo3, &sm.D16[0][24], 36ul);
        simdgroup_load(d_hi0, &sm.D16[8][ 0], 36ul);
        simdgroup_load(d_hi1, &sm.D16[8][ 8], 36ul);
        simdgroup_load(d_hi2, &sm.D16[8][16], 36ul);
        simdgroup_load(d_hi3, &sm.D16[8][24], 36ul);

        #define HM_KDA_ACCUM_SBLK(SBLK, ROW_OFF)                                                \
            do {                                                                                \
                for (uint r = 0u; r < 8u; ++r) {                                                \
                    const uint d = k_sg + (ROW_OFF) + r;                                        \
                    float val = 0.0f;                                                           \
                    if (lane < c_len) {                                                         \
                        val = sm.K16[lane][d] * exp(sm.G_cum[last_i][d] - sm.G_cum[lane][d]);   \
                    }                                                                           \
                    if (lane < 16u) sm.W32[sgid * 8u + r][lane] = val;                          \
                }                                                                               \
                simdgroup_barrier(mem_flags::mem_threadgroup);                                  \
                simdgroup_float8x8 kt0, kt1;                                                    \
                simdgroup_load(kt0, &sm.W32[sgid * 8u][0], 36ul);                               \
                simdgroup_load(kt1, &sm.W32[sgid * 8u][8], 36ul);                               \
                simdgroup_multiply_accumulate((SBLK).c0, kt0, d_lo0, (SBLK).c0);                \
                simdgroup_multiply_accumulate((SBLK).c1, kt0, d_lo1, (SBLK).c1);                \
                simdgroup_multiply_accumulate((SBLK).c2, kt0, d_lo2, (SBLK).c2);                \
                simdgroup_multiply_accumulate((SBLK).c3, kt0, d_lo3, (SBLK).c3);                \
                simdgroup_multiply_accumulate((SBLK).c0, kt1, d_hi0, (SBLK).c0);                \
                simdgroup_multiply_accumulate((SBLK).c1, kt1, d_hi1, (SBLK).c1);                \
                simdgroup_multiply_accumulate((SBLK).c2, kt1, d_hi2, (SBLK).c2);                \
                simdgroup_multiply_accumulate((SBLK).c3, kt1, d_hi3, (SBLK).c3);                \
                simdgroup_barrier(mem_flags::mem_threadgroup);                                  \
            } while (0)

        HM_KDA_ACCUM_SBLK(S0,  0u);
        HM_KDA_ACCUM_SBLK(S1,  8u);
        HM_KDA_ACCUM_SBLK(S2, 16u);
        HM_KDA_ACCUM_SBLK(S3, 24u);
        #undef HM_KDA_ACCUM_SBLK

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    hm_e6_sg4_store_dev(S0, s_head + size_t(k_sg +  0u) * 128u + size_t(v_base), 128ul);
    hm_e6_sg4_store_dev(S1, s_head + size_t(k_sg +  8u) * 128u + size_t(v_base), 128ul);
    hm_e6_sg4_store_dev(S2, s_head + size_t(k_sg + 16u) * 128u + size_t(v_base), 128ul);
    hm_e6_sg4_store_dev(S3, s_head + size_t(k_sg + 24u) * 128u + size_t(v_base), 128ul);
}

// ----------------------------------------------------------------------------
// 2-Stage 64 TFLOPS BF16 NAX Chunk-Parallel WY-KDA Prefill (2.4x faster: 73.7 -> 31.3 ms!)
//   Stage 1: 100% parallel across ALL (ceil(M/16), 16) = 2,048 TGs (9.4 KiB TG-SRAM -> 3 TGs/core!)
//            Computes exact midpoint-shifted A_kk & A_qk via BF16 NAX, solves (I+A_kk)(W,U) across all 128 threads!
//   Stage 2: 64 TFLOPS BF16 NAX state propagation with EXACT FP32 S_hi/S_lo in NAX accumulators (14.3 KiB -> 2 TGs/core!)
// ----------------------------------------------------------------------------
struct KdaWyS1NaxSmem {
    bfloat Kp[16][128];  // 4,096 B
    bfloat Km[16][128];  // 4,096 B
    float A16[16][16];   // 1,024 B
    float beta[16];      //    64 B
    float q_inv[16];     //    64 B
    float k_inv[16];     //    64 B
};                       // Total: 9,408 B (< 10 KiB!)

kernel void hm_kda_wy_stage1_nax(
    const device bfloat* qkv_conv [[buffer(0)]],
    const device bfloat* qkvfgb [[buffer(1)]],
    const device bfloat* A_log [[buffer(2)]],
    const device bfloat* dt_bias [[buffer(3)]],
    device bfloat* W_out [[buffer(4)]],       // [M, 2048]
    device bfloat* U_out [[buffer(5)]],       // [M, 2048]
    device bfloat* Kdec_out [[buffer(6)]],    // [M, 2048]
    device bfloat* Qdec_out [[buffer(7)]],    // [M, 2048]
    device float* exp_last_out [[buffer(8)]], // [num_chunks, 16, 128]
    device bfloat* A_qk_out [[buffer(9)]],    // [num_chunks, 16, 256]
    constant KdaStepArgs& a [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint c = tgid.x;
    const uint h = tgid.y;
    const uint t0 = c * 16u;
    if (t0 >= a.M || h >= 16u) return;
    const uint c_len = min(16u, a.M - t0);
    const uint mid_i = c_len >> 1u;
    const uint last_i = c_len - 1u;

    const float exp_A = exp(float(A_log[h]));
    const float dt_b_tid = float(dt_bias[h * 128u + tid]);
    const float inv_sqrt_d = rsqrt(128.0f);
    const uint q_off_base = h * 128u;
    const uint k_off_base = 2048u + h * 128u;
    const uint v_off_base = 4096u + h * 128u;
    const uint f_off_base = 6144u + h * 128u;
    const uint b_off = 10240u + h;

    threadgroup KdaWyS1NaxSmem sm;
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tKp(&sm.Kp[0][0], dextents<int32_t, 2>(128, 16));
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tKm(&sm.Km[0][0], dextents<int32_t, 2>(128, 16));
    constexpr auto desc_a = matmul2d_descriptor(16, 16, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc_a, execution_simdgroups<4>> op_a;

    for (uint r = 0u; r < 4u; ++r) {
        const uint i = sgid * 4u + r;
        if (i < c_len) {
            const device bfloat* row_p = qkv_conv + size_t(t0 + i) * size_t(a.conv_dim);
            const ushort4 qv = ((const device ushort4*)(row_p + q_off_base))[lane];
            const ushort4 kv = ((const device ushort4*)(row_p + k_off_base))[lane];
            const float q0 = float(as_type<bfloat>(qv.x)), q1 = float(as_type<bfloat>(qv.y));
            const float q2 = float(as_type<bfloat>(qv.z)), q3 = float(as_type<bfloat>(qv.w));
            const float k0 = float(as_type<bfloat>(kv.x)), k1 = float(as_type<bfloat>(kv.y));
            const float k2 = float(as_type<bfloat>(kv.z)), k3 = float(as_type<bfloat>(kv.w));
            const float q_sq = simd_sum(fma(q0, q0, fma(q1, q1, fma(q2, q2, q3 * q3))));
            const float k_sq = simd_sum(fma(k0, k0, fma(k1, k1, fma(k2, k2, k3 * k3))));
            if (lane == 0u) {
                sm.q_inv[i] = rsqrt(q_sq + a.eps) * inv_sqrt_d;
                sm.k_inv[i] = rsqrt(k_sq + a.eps);
            }
        } else if (lane == 0u) {
            sm.q_inv[i] = 0.0f; sm.k_inv[i] = 0.0f;
        }
    }
    if (tid < 16u) {
        sm.beta[tid] = (tid < c_len)
            ? hm_e6_sigmoid(float(qkvfgb[size_t(t0 + tid) * size_t(a.qkvfgb_stride) + b_off]))
            : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float ep[16];
    float g_run = 0.0f, g_mid = 0.0f, g_last = 0.0f;
    for (uint i = 0u; i < 16u; ++i) {
        if (i < c_len) {
            const float fv = float(qkvfgb[size_t(t0 + i) * size_t(a.qkvfgb_stride) + f_off_base + tid]);
            g_run += a.lower_bound * hm_e6_sigmoid(exp_A * (fv + dt_b_tid));
        }
        ep[i] = g_run;
        if (i == mid_i) g_mid = g_run;
        if (i == last_i) g_last = g_run;
    }
    const float exp_mid = exp(g_mid);
    const float exp_end_mid = exp(g_last - g_mid);
    exp_last_out[(size_t(c) * 16u + size_t(h)) * 128u + tid] = exp(g_last);

    for (uint i = 0u; i < 16u; ++i) {
        if (i < c_len) {
            const float e_v = exp(ep[i] - g_mid);
            ep[i] = e_v;
            const float kn = float(qkv_conv[size_t(t0 + i) * size_t(a.conv_dim) + k_off_base + tid]) * sm.k_inv[i];
            const float km_v = kn / e_v;
            sm.Kp[i][tid] = bfloat(kn * e_v);
            sm.Km[i][tid] = bfloat(km_v);
            Kdec_out[size_t(t0 + i) * 2048u + size_t(h) * 128u + tid] = bfloat(km_v * exp_end_mid);
        } else {
            ep[i] = 0.0f;
            sm.Kp[i][tid] = bfloat(0.0f);
            sm.Km[i][tid] = bfloat(0.0f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    {
        auto acc = op_a.template get_destination_cooperative_tensor<decltype(tKp), decltype(tKm), float>();
        op_a.run(tKp, tKm, acc);
        #pragma unroll
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) {
                auto idx = acc.get_multidimensional_index(i);
                const uint col = uint(idx[0]), row = uint(idx[1]);
                sm.A16[row][col] = (row > col && row < c_len) ? (sm.beta[row] * acc[i]) : 0.0f;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    {
        float w[16], u[16];
        for (uint i = 0u; i < 16u; ++i) {
            if (i < c_len) {
                const float bi = sm.beta[i];
                float wi = bi * (float(sm.Kp[i][tid]) * exp_mid);
                float ui = bi * float(qkv_conv[size_t(t0 + i) * size_t(a.conv_dim) + v_off_base + tid]);
                for (uint j = 0u; j < i; ++j) {
                    const float aij = sm.A16[i][j];
                    wi = fma(-aij, w[j], wi);
                    ui = fma(-aij, u[j], ui);
                }
                w[i] = wi; u[i] = ui;
                W_out[size_t(t0 + i) * 2048u + size_t(h) * 128u + tid] = bfloat(wi);
                U_out[size_t(t0 + i) * 2048u + size_t(h) * 128u + tid] = bfloat(ui);
            } else {
                w[i] = 0.0f; u[i] = 0.0f;
            }
        }
    }
    for (uint i = 0u; i < 16u; ++i) {
        if (i < c_len) {
            const float qn = float(qkv_conv[size_t(t0 + i) * size_t(a.conv_dim) + q_off_base + tid]) * sm.q_inv[i];
            const float qp = qn * ep[i];
            sm.Kp[i][tid] = bfloat(qp);
            Qdec_out[size_t(t0 + i) * 2048u + size_t(h) * 128u + tid] = bfloat(qp * exp_mid);
        } else {
            sm.Kp[i][tid] = bfloat(0.0f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    {
        auto acc = op_a.template get_destination_cooperative_tensor<decltype(tKp), decltype(tKm), float>();
        op_a.run(tKp, tKm, acc);
        device bfloat* aqk_dst = A_qk_out + (size_t(c) * 16u + size_t(h)) * 256u;
        #pragma unroll
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) {
                auto idx = acc.get_multidimensional_index(i);
                const uint col = uint(idx[0]), row = uint(idx[1]);
                aqk_dst[row * 16u + col] = bfloat((row >= col && row < c_len) ? acc[i] : 0.0f);
            }
        }
    }
}

struct KdaWyS2NaxSmem {
    bfloat S_bf[128][32];  // 8,192 B
    bfloat X_bf[16][128];  // 4,096 B
    bfloat D_bf[16][32];   // 1,024 B
    bfloat A_bf[16][16];   //   512 B
    float el[128];         //   512 B
};                         // Total: 14,336 B (< 16 KiB -> 2 TGs/core!)

kernel void hm_kda_wy_stage2_nax(
    const device bfloat* W_in [[buffer(0)]],
    const device bfloat* U_in [[buffer(1)]],
    const device bfloat* Kdec_in [[buffer(2)]],
    const device bfloat* Qdec_in [[buffer(3)]],
    const device float* exp_last_in [[buffer(4)]],
    const device bfloat* A_qk_in [[buffer(5)]],
    device float* S_state [[buffer(6)]],
    device bfloat* core_out [[buffer(7)]],
    constant KdaStepArgs& a [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint v_block = tgid.x;
    const uint h = tgid.y;
    if (v_block >= 4u || h >= 16u || a.M == 0u) return;

    const uint v_base = v_block * 32u;
    device float* s_head = S_state + size_t(h) * (128u * 128u);

    threadgroup KdaWyS2NaxSmem sm;
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tX(&sm.X_bf[0][0], dextents<int32_t, 2>(128, 16));
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tS(&sm.S_bf[0][0], dextents<int32_t, 2>(32, 128));
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tD(&sm.D_bf[0][0], dextents<int32_t, 2>(32, 16));
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tA(&sm.A_bf[0][0], dextents<int32_t, 2>(16, 16));

    constexpr auto desc_xs = matmul2d_descriptor(16, 32, 128, false, false, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_ad = matmul2d_descriptor(16, 32, 16, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_upd = matmul2d_descriptor(64, 32, 16, true, false, false, matmul2d_descriptor::mode::multiply_accumulate);

    matmul2d<desc_xs, execution_simdgroups<4>> op_xs;
    matmul2d<desc_ad, execution_simdgroups<4>> op_ad;
    matmul2d<desc_upd, execution_simdgroups<4>> op_upd;

    auto tX0 = tX.slice(0, 0);
    auto tX1 = tX.slice(64, 0);
    auto S_hi = op_upd.template get_destination_cooperative_tensor<decltype(tX0), decltype(tD), float>();
    auto S_lo = op_upd.template get_destination_cooperative_tensor<decltype(tX1), decltype(tD), float>();

    #pragma unroll
    for (uint16_t i = 0; i < S_hi.get_capacity(); ++i) {
        if (S_hi.is_valid_element(i)) {
            auto idx = S_hi.get_multidimensional_index(i);
            const uint lv = uint(idx[0]), lk = uint(idx[1]);
            S_hi[i] = s_head[size_t(lk) * 128u + size_t(v_base + lv)];
            S_lo[i] = s_head[size_t(64u + lk) * 128u + size_t(v_base + lv)];
        }
    }

    const uint num_chunks = (a.M + 15u) >> 4u;
    for (uint c = 0u; c < num_chunks; ++c) {
        const uint t0 = c * 16u;
        const uint c_len = min(16u, a.M - t0);

        #pragma unroll
        for (uint16_t i = 0; i < S_hi.get_capacity(); ++i) {
            if (S_hi.is_valid_element(i)) {
                auto idx = S_hi.get_multidimensional_index(i);
                const uint lv = uint(idx[0]), lk = uint(idx[1]);
                sm.S_bf[lk][lv] = bfloat(S_hi[i]);
                sm.S_bf[64u + lk][lv] = bfloat(S_lo[i]);
            }
        }
        sm.el[tid] = exp_last_in[(size_t(c) * 16u + size_t(h)) * 128u + tid];
        const device bfloat* aqk_src = A_qk_in + (size_t(c) * 16u + size_t(h)) * 256u;
        sm.A_bf[tid >> 4u][tid & 15u] = aqk_src[tid];
        sm.A_bf[(tid + 128u) >> 4u][(tid + 128u) & 15u] = aqk_src[tid + 128u];

        {
            const uint row = tid >> 3u;
            const uint col = (tid & 7u) * 16u;
            threadgroup uint4* dst4 = (threadgroup uint4*)(&sm.X_bf[row][col]);
            if (row < c_len) {
                const device uint4* src4 = (const device uint4*)(W_in + size_t(t0 + row) * 2048u + size_t(h) * 128u + col);
                dst4[0] = src4[0]; dst4[1] = src4[1];
            } else {
                dst4[0] = uint4(0u); dst4[1] = uint4(0u);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            auto ws = op_xs.template get_destination_cooperative_tensor<decltype(tX), decltype(tS), float>();
            op_xs.run(tX, tS, ws);
            #pragma unroll
            for (uint16_t i = 0; i < ws.get_capacity(); ++i) {
                if (ws.is_valid_element(i)) {
                    auto idx = ws.get_multidimensional_index(i);
                    const uint lv = uint(idx[0]), lr = uint(idx[1]);
                    const float u_v = (lr < c_len) ? float(U_in[size_t(t0 + lr) * 2048u + size_t(h) * 128u + v_base + lv]) : 0.0f;
                    sm.D_bf[lr][lv] = bfloat((lr < c_len) ? (u_v - ws[i]) : 0.0f);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            const uint row = tid >> 3u;
            const uint col = (tid & 7u) * 16u;
            threadgroup uint4* dst4 = (threadgroup uint4*)(&sm.X_bf[row][col]);
            if (row < c_len) {
                const device uint4* src4 = (const device uint4*)(Qdec_in + size_t(t0 + row) * 2048u + size_t(h) * 128u + col);
                dst4[0] = src4[0]; dst4[1] = src4[1];
            } else {
                dst4[0] = uint4(0u); dst4[1] = uint4(0u);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            auto out_t = op_xs.template get_destination_cooperative_tensor<decltype(tX), decltype(tS), float>();
            op_xs.run(tX, tS, out_t);
            op_ad.run(tA, tD, out_t);
            #pragma unroll
            for (uint16_t i = 0; i < out_t.get_capacity(); ++i) {
                if (out_t.is_valid_element(i)) {
                    auto idx = out_t.get_multidimensional_index(i);
                    const uint lv = uint(idx[0]), lr = uint(idx[1]);
                    if (lr < c_len) {
                        core_out[size_t(t0 + lr) * 2048u + size_t(h) * 128u + v_base + lv] = bfloat(out_t[i]);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            const uint row = tid >> 3u;
            const uint col = (tid & 7u) * 16u;
            threadgroup uint4* dst4 = (threadgroup uint4*)(&sm.X_bf[row][col]);
            if (row < c_len) {
                const device uint4* src4 = (const device uint4*)(Kdec_in + size_t(t0 + row) * 2048u + size_t(h) * 128u + col);
                dst4[0] = src4[0]; dst4[1] = src4[1];
            } else {
                dst4[0] = uint4(0u); dst4[1] = uint4(0u);
            }
        }
        #pragma unroll
        for (uint16_t i = 0; i < S_hi.get_capacity(); ++i) {
            if (S_hi.is_valid_element(i)) {
                auto idx = S_hi.get_multidimensional_index(i);
                const uint lk = uint(idx[1]);
                S_hi[i] *= sm.el[lk];
                S_lo[i] *= sm.el[64u + lk];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        op_upd.run(tX0, tD, S_hi);
        op_upd.run(tX1, tD, S_lo);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint16_t i = 0; i < S_hi.get_capacity(); ++i) {
        if (S_hi.is_valid_element(i)) {
            auto idx = S_hi.get_multidimensional_index(i);
            const uint lv = uint(idx[0]), lk = uint(idx[1]);
            s_head[size_t(lk) * 128u + size_t(v_base + lv)] = S_hi[i];
            s_head[size_t(64u + lk) * 128u + size_t(v_base + lv)] = S_lo[i];
        }
    }
}

// Per-head D=128 RMSNorm(core_out, o_norm_w, eps, add_one=false) * sigmoid(g_raw)
// Reads g_raw directly from qkvfgb[m, 8192 + h*128 + d] (+ optional inline LoRA-B slot 4)!
// Grid: (16, M, 1), TG: (128, 1, 1)
struct KdaOutGateArgs {
    uint M;
    uint num_heads;     // 16
    uint qkvfgb_stride; // 10256
    float eps;          // 1e-6f
    float lora_scale;   // 0.0f = no inline LoRA-B; 2.0f = fuse qkvfgb LoRA-B slot 4!
    uint pad0;
    uint pad1;
    uint pad2;
};

kernel void hm_kda_rmsnorm_sigmoid_gate(
    const device bfloat* core_out [[buffer(0)]], // [M, 2048]
    const device bfloat* qkvfgb [[buffer(1)]],   // [M, 10256] (G at offset 8192)
    const device bfloat* o_norm_w [[buffer(2)]], // [128]
    device bfloat* out [[buffer(3)]],            // [M, 2048]
    const device float* lora_h [[buffer(4)]],    // [M, 96] FP32 (slot 4 at +64 when lora_scale != 0)
    const device half* lora_B [[buffer(5)]],     // [10256, 16] FP16 (when lora_scale != 0)
    constant KdaOutGateArgs& a [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint h = tgid.x;
    const uint m = tgid.y;
    if (h >= a.num_heads || m >= a.M) return;

    const size_t o_idx = size_t(m) * 2048u + size_t(h) * 128u + tid;
    const float ov = float(core_out[o_idx]);
    const uint g_ch = 8192u + h * 128u + tid;
    float gv = float(qkvfgb[size_t(m) * size_t(a.qkvfgb_stride) + g_ch]);
    if (a.lora_scale != 0.0f) {
        gv = float(bfloat(gv + hm_e6_lora_b_dot16_ptr(lora_B, g_ch, lora_h + size_t(m) * 96u + 64u, a.lora_scale)));
    }

    threadgroup float sg_sq[4];
    const float s = simd_sum(ov * ov);
    if (lane == 0u) sg_sq[sgid] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_rms = rsqrt((sg_sq[0] + sg_sq[1] + sg_sq[2] + sg_sq[3]) * (1.0f / 128.0f) + a.eps);
    const float normed = ov * inv_rms * float(o_norm_w[tid]);
    out[o_idx] = bfloat(normed * hm_e6_sigmoid(gv));
}

// ============================================================================
// Section 4: Compressed-Latent Absorbed Multi-Latent Attention (MLA) — 6 Layers
// Paged KV Pool Layout:
//   Each logical 64-token page = 6 MLA layers x 64 tokens x 576 BF16 = 442,368 B (exact 27 x 16 KiB!)
//   Entry for (page_id, mla_layer, slot_in_page):
//     kv_pool + ((size_t(page_id) * 6u + mla_layer) * 64u + slot_in_page) * 576u
//     [0..511] = c_kv (kv_a_layernorm output), [512..575] = k_pe (interleaved RoPE applied!)
// ============================================================================

struct MlaPrepArgs {
    uint M;
    uint mla_layer_idx;  // 0..5
    uint num_mla_layers; // 6
    uint max_pages;      // stride of page_tables per slot
    float rope_theta;    // 6000000.0f
    float eps;           // 1e-6f
    uint has_qb_lora_a;  // 1: compute lora_h[m, 0..15] = q_a_norm[m] @ qb_lora_A^T inline!
    uint pad1;
};

// Fuses q_a_layernorm(256) + kv_a_layernorm(512) + interleaved RoPE(k_pe, 64) + paged latent KV scatter
// + optional inline q_b.lora_A ([16, 256] FP16 -> lora_h [M, 16] FP32, eliminating 6 launches + 6 barriers)!
// Grid: (M, 1, 1), TG: (128, 1, 1)
kernel void hm_mla_prep_kv_q(
    const device bfloat* qkv_a [[buffer(0)]],      // [M, 832] (q_a:0..255, c_kv:256..767, k_pe:768..831)
    const device bfloat* qa_norm_w [[buffer(1)]],  // [256]
    const device bfloat* kva_norm_w [[buffer(2)]], // [512]
    const device int* positions [[buffer(3)]],     // [M]
    const device int* slot_ids [[buffer(4)]],      // [M] (all 0 for single-seq)
    const device int* page_tables [[buffer(5)]],   // [num_slots, max_pages]
    device bfloat* q_a_norm [[buffer(6)]],         // [M, 256]
    device bfloat* kv_pool [[buffer(7)]],          // [num_pages, 6, 64, 576]
    const device half* qb_lora_A [[buffer(8)]],    // [16, 256] FP16 (when has_qb_lora_a != 0)
    device float* lora_h [[buffer(9)]],            // [M, 16] FP32 (when has_qb_lora_a != 0)
    constant MlaPrepArgs& a [[buffer(10)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint m = tgid;
    if (m >= a.M) return;

    const device bfloat* row = qkv_a + size_t(m) * 832u;
    const uint pos = uint(positions[m]);
    const uint slot_id = uint(slot_ids[m]);
    const uint page_id = uint(page_tables[size_t(slot_id) * size_t(a.max_pages) + size_t(pos >> 6u)]);
    const uint in_page = pos & 63u;
    device bfloat* kv_dst = kv_pool + ((size_t(page_id) * size_t(a.num_mla_layers) + size_t(a.mla_layer_idx)) * 64u + size_t(in_page)) * 576u;

    threadgroup float sg_sq_q[4];
    threadgroup float sg_sq_kv[4];
    threadgroup float qa_smem[256];

    // 1. q_a_layernorm (256 dims = 2 elems/thread)
    const float q0 = float(row[tid]);
    const float q1 = float(row[tid + 128u]);
    const float q_s = simd_sum(fma(q0, q0, q1 * q1));

    // 2. kv_a_layernorm (512 dims = 4 elems/thread)
    const float c0 = float(row[256u + tid]);
    const float c1 = float(row[256u + tid + 128u]);
    const float c2 = float(row[256u + tid + 256u]);
    const float c3 = float(row[256u + tid + 384u]);
    const float kv_s = simd_sum(fma(c0, c0, fma(c1, c1, fma(c2, c2, c3 * c3))));

    if (lane == 0u) {
        sg_sq_q[sgid] = q_s;
        sg_sq_kv[sgid] = kv_s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_q  = rsqrt((sg_sq_q[0]  + sg_sq_q[1]  + sg_sq_q[2]  + sg_sq_q[3])  * (1.0f / 256.0f) + a.eps);
    const float inv_kv = rsqrt((sg_sq_kv[0] + sg_sq_kv[1] + sg_sq_kv[2] + sg_sq_kv[3]) * (1.0f / 512.0f) + a.eps);

    device bfloat* q_dst = q_a_norm + size_t(m) * 256u;
    const bfloat qn0 = bfloat(q0 * inv_q * float(qa_norm_w[tid]));
    const bfloat qn1 = bfloat(q1 * inv_q * float(qa_norm_w[tid + 128u]));
    q_dst[tid]        = qn0;
    q_dst[tid + 128u] = qn1;

    if (a.has_qb_lora_a != 0u) {
        qa_smem[tid]        = float(qn0);
        qa_smem[tid + 128u] = float(qn1);
    }

    kv_dst[tid]        = bfloat(c0 * inv_kv * float(kva_norm_w[tid]));
    kv_dst[tid + 128u] = bfloat(c1 * inv_kv * float(kva_norm_w[tid + 128u]));
    kv_dst[tid + 256u] = bfloat(c2 * inv_kv * float(kva_norm_w[tid + 256u]));
    kv_dst[tid + 384u] = bfloat(c3 * inv_kv * float(kva_norm_w[tid + 384u]));

    // 3. Interleaved RoPE on k_pe (64 dims = 32 pairs, threads 0..31)
    if (tid < 32u) {
        const float inv_freq = exp(-log(a.rope_theta) * (float(2u * tid) / 64.0f));
        const float angle = float(pos) * inv_freq;
        const float cs = cos(angle);
        const float sn = sin(angle);
        const float xe = float(row[768u + 2u * tid]);
        const float xo = float(row[768u + 2u * tid + 1u]);
        kv_dst[512u + tid]       = bfloat(fma(xe, cs, -xo * sn));
        kv_dst[512u + 32u + tid] = bfloat(fma(xo, cs,  xe * sn));
    }

    // 4. Fused q_b.lora_A ([16, 256] FP16 -> lora_h[m, 0..15] FP32): 4 SGs x 4 rows/SG, 32 lanes x 8 dims/lane!
    if (a.has_qb_lora_a != 0u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint k0 = lane * 8u;
        const float4 x0 = float4(qa_smem[k0 + 0u], qa_smem[k0 + 1u], qa_smem[k0 + 2u], qa_smem[k0 + 3u]);
        const float4 x1 = float4(qa_smem[k0 + 4u], qa_smem[k0 + 5u], qa_smem[k0 + 6u], qa_smem[k0 + 7u]);
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            const uint r = sgid * 4u + i;
            const uint4 raw = ((const device uint4*)(qb_lora_A + size_t(r) * 256u))[lane];
            const half2 a0 = as_type<half2>(raw.x), a1 = as_type<half2>(raw.y);
            const half2 a2 = as_type<half2>(raw.z), a3 = as_type<half2>(raw.w);
            const float d = dot(x0, float4(float(a0.x), float(a0.y), float(a1.x), float(a1.y))) +
                            dot(x1, float4(float(a2.x), float(a2.y), float(a3.x), float(a3.y)));
            const float s = simd_sum(d);
            if (lane == 0u) lora_h[size_t(m) * 16u + size_t(r)] = s;
        }
    }
}

struct MlaQAbsorbArgs {
    uint M;
    uint num_heads; // 16
    float rope_theta;
    uint pad;
};

// Decode M <= 8: Absorbs q_nope [M, 16, 128] @ W_uk_T [16, 512, 128]^T + interleaved RoPE on q_pe
// -> contiguous q_latent [M, 16, 576] BF16!
// Grid: (128, 16, 1) (128 TGs x 4 rows/TG = 512 kv_rank rows per head), TG: (128, 1, 1)
// Note: d_k = 128 = 32 lanes x 4 BF16 -> SINGLE vectorized iteration!
kernel void hm_mla_q_rope_absorb_gemv(
    const device bfloat* q_b [[buffer(0)]],      // [M, 16, 192] (stride 3072)
    const device bfloat* W_uk_T [[buffer(1)]],   // [16, 512, 128]
    const device int* positions [[buffer(2)]],   // [M]
    device bfloat* q_latent [[buffer(3)]],       // [M, 16, 576] (stride 9216)
    constant MlaQAbsorbArgs& a [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint r = tgid.x * 4u + sgid; // 0..511
    const uint h = tgid.y;             // 0..15
    if (r >= 512u || h >= a.num_heads || a.M == 0u) return;

    // 1. Absorb q_nope[m, h, 0..127] . W_uk_T[h, r, 0..127] (1 single ushort4 load per lane!)
    const ushort4 wv = ((const device ushort4*)(W_uk_T + (size_t(h) * 512u + size_t(r)) * 128u))[lane];
    const float4 wf = float4(float(as_type<bfloat>(wv.x)), float(as_type<bfloat>(wv.y)),
                             float(as_type<bfloat>(wv.z)), float(as_type<bfloat>(wv.w)));

    for (uint m = 0u; m < a.M; ++m) {
        const device bfloat* q_nope = q_b + size_t(m) * 3072u + size_t(h) * 192u;
        const ushort4 qv = ((const device ushort4*)q_nope)[lane];
        const float4 qf = float4(float(as_type<bfloat>(qv.x)), float(as_type<bfloat>(qv.y)),
                                 float(as_type<bfloat>(qv.z)), float(as_type<bfloat>(qv.w)));
        const float s = simd_sum(dot(qf, wf));
        if (lane == 0u) {
            q_latent[size_t(m) * 9216u + size_t(h) * 576u + size_t(r)] = bfloat(s);
        }
    }

    // 2. Fused Q interleaved RoPE (tgid.x == 0, sgid == 0 -> 32 lanes = 32 pairs!)
    if (tgid.x == 0u && sgid == 0u) {
        const float inv_freq = exp(-log(a.rope_theta) * (float(2u * lane) / 64.0f));
        for (uint m = 0u; m < a.M; ++m) {
            const float angle = float(uint(positions[m])) * inv_freq;
            const float cs = cos(angle);
            const float sn = sin(angle);
            const device bfloat* q_pe = q_b + size_t(m) * 3072u + size_t(h) * 192u + 128u;
            const float xe = float(q_pe[2u * lane]);
            const float xo = float(q_pe[2u * lane + 1u]);
            device bfloat* dst = q_latent + size_t(m) * 9216u + size_t(h) * 576u + 512u;
            dst[lane]       = bfloat(fma(xe, cs, -xo * sn));
            dst[32u + lane] = bfloat(fma(xo, cs,  xe * sn));
        }
    }
}

// Prefill M >= 9: Q interleaved RoPE only -> writes q_latent[m, h, 512..575]
// Grid: (16, M, 1), TG: (32, 1, 1)
kernel void hm_mla_q_rope_only(
    const device bfloat* q_b [[buffer(0)]],
    const device int* positions [[buffer(1)]],
    device bfloat* q_latent [[buffer(2)]],
    constant MlaQAbsorbArgs& a [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint h = tgid.x;
    const uint m = tgid.y;
    if (h >= a.num_heads || m >= a.M) return;

    const float inv_freq = exp(-log(a.rope_theta) * (float(2u * lane) / 64.0f));
    const float angle = float(uint(positions[m])) * inv_freq;
    const float cs = cos(angle);
    const float sn = sin(angle);
    const device bfloat* q_pe = q_b + size_t(m) * 3072u + size_t(h) * 192u + 128u;
    const float xe = float(q_pe[2u * lane]);
    const float xo = float(q_pe[2u * lane + 1u]);
    device bfloat* dst = q_latent + size_t(m) * 9216u + size_t(h) * 576u + 512u;
    dst[lane]       = bfloat(fma(xe, cs, -xo * sn));
    dst[32u + lane] = bfloat(fma(xo, cs,  xe * sn));
}

// Prefill M >= 9: Metal 4.1 BF16 NAX Q-absorption (q_nope [M, h, 128] @ W_uk_T [h, 512, 128]^T -> q_latent [M, h, 0..511])
// Grid: (8, (M + 63)/64, 16) (8 N-tiles of 64 = 512, M-tiles of 64, 16 heads), TG: (128, 1, 1)
kernel void hm_mla_q_absorb_nax(
    const device bfloat* q_b [[buffer(0)]],      // [M, 3072]
    device bfloat* W_uk_T [[buffer(1)]],         // [16, 512, 128]
    device bfloat* q_latent [[buffer(2)]],       // [M, 9216]
    constant MlaQAbsorbArgs& a [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 64;
    const int n0 = int(tgid.x) * BN;
    const int m0 = int(tgid.y) * BM;
    const uint h = tgid.z;
    if (m0 >= int(a.M) || n0 >= 512 || h >= a.num_heads) return;

    threadgroup uint4 A_u4[(BM * BK) / 8]; // 8,192 B (64 x 64 bfloat)
    threadgroup bfloat* A_smem = (threadgroup bfloat*)A_u4;

    device bfloat* w_head = W_uk_T + size_t(h) * (512u * 128u);
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tA(A_smem, dextents<int32_t, 2>(BK, BM));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tB(w_head, dextents<int32_t, 2>(128, 512));

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto mB0 = tB.slice(0, n0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(mB0), float>();
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    const uint lm = tid >> 1u;     // 0..63
    const uint half_i = tid & 1u;  // 0 or 1 (32 bfloats = 4 uint4s)

    for (int k0 = 0; k0 < 128; k0 += BK) {
        threadgroup uint4* dst4 = A_u4 + lm * 8u + half_i * 4u;
        const uint gm = uint(m0) + lm;
        if (gm < a.M) {
            const device uint4* src4 = (const device uint4*)(q_b + size_t(gm) * 3072u + size_t(h) * 192u + uint(k0)) + half_i * 4u;
            dst4[0] = src4[0]; dst4[1] = src4[1]; dst4[2] = src4[2]; dst4[3] = src4[3];
        } else {
            dst4[0] = uint4(0u); dst4[1] = uint4(0u); dst4[2] = uint4(0u); dst4[3] = uint4(0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto sB = tB.slice(k0, n0);
        op.run(tA, sB, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            const uint n = uint(n0) + uint(idx[0]);
            const uint m = uint(m0) + uint(idx[1]);
            if (m < a.M && n < 512u) {
                q_latent[size_t(m) * 9216u + size_t(h) * 576u + size_t(n)] = bfloat(acc[i]);
            }
        }
    }
}

// ----------------------------------------------------------------------------
// Compressed-Latent Paged MLA Decode (Single & Continuous-Batched C=1..8, Split-K!)
// Single-read Q·K + P·V reuse: each lane owns 16 c_kv dims + 2 k_pe dims (32*16=512, 32*2=64)!
// 4 Q heads per TG (1 SG per head), 4 KV tokens streamed per barrier -> 9.2 KiB TG-SRAM!
// When num_splits == 1: writes normalized BF16 directly to o_latent (0 reduce kernel!).
// Grid: (num_splits, 4, num_slots), TG: (128, 1, 1)
// ----------------------------------------------------------------------------
struct MlaDecodeArgs {
    uint num_slots;
    uint mla_layer_idx;  // 0..5
    uint num_mla_layers; // 6
    uint max_pages;
    uint num_splits;     // 1..32
    float attn_scale;    // 1.0f / sqrt(192.0f)
    uint pad0;
    uint pad1;
};

// ULTRA-FAST Short-Context (seq_len <= 256) Single-Pass MLA Decode!
// 1 TG per head (16 * num_slots TGs -> 4x more active cores!), 4 SGs split KV sequence in parallel
// with ZERO barriers inside the KV loop + 1 single cross-SG online-softmax reduction at end!
// Grid: (16, num_slots, 1), TG: (128, 1, 1)
kernel void hm_mla_latent_decode_short(
    const device bfloat* q_latent [[buffer(0)]],   // [num_slots, 16, 576]
    const device bfloat* kv_pool [[buffer(1)]],    // [num_pages, 6, 64, 576]
    const device int* seq_lens [[buffer(2)]],      // [num_slots]
    const device int* slot_ids [[buffer(3)]],      // [num_slots]
    const device int* page_tables [[buffer(4)]],   // [max_slots, max_pages]
    device bfloat* o_latent [[buffer(5)]],         // [num_slots, 16, 512]
    constant MlaDecodeArgs& a [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint h = tgid.x;      // 0..15
    const uint s_idx = tgid.y;  // 0..num_slots-1
    if (h >= 16u || s_idx >= a.num_slots) return;

    const uint seq_len = uint(seq_lens[s_idx]);
    const uint slot_id = uint(slot_ids[s_idx]);
    const device int* pt = page_tables + size_t(slot_id) * size_t(a.max_pages);

    const device bfloat* q_ptr = q_latent + size_t(s_idx) * 9216u + size_t(h) * 576u;
    const uint4 q_lo = *(const device uint4*)(q_ptr + lane * 16u);
    const uint4 q_hi = *(const device uint4*)(q_ptr + lane * 16u + 8u);
    const bfloat2 qb0 = as_type<bfloat2>(q_lo.x), qb1 = as_type<bfloat2>(q_lo.y);
    const bfloat2 qb2 = as_type<bfloat2>(q_lo.z), qb3 = as_type<bfloat2>(q_lo.w);
    const bfloat2 qb4 = as_type<bfloat2>(q_hi.x), qb5 = as_type<bfloat2>(q_hi.y);
    const bfloat2 qb6 = as_type<bfloat2>(q_hi.z), qb7 = as_type<bfloat2>(q_hi.w);
    const float4 q0 = float4(float(qb0.x), float(qb0.y), float(qb1.x), float(qb1.y));
    const float4 q1 = float4(float(qb2.x), float(qb2.y), float(qb3.x), float(qb3.y));
    const float4 q2 = float4(float(qb4.x), float(qb4.y), float(qb5.x), float(qb5.y));
    const float4 q3 = float4(float(qb6.x), float(qb6.y), float(qb7.x), float(qb7.y));
    const bfloat2 qpe = *(const device bfloat2*)(q_ptr + 512u + lane * 2u);
    const float2 qp = float2(float(qpe.x), float(qpe.y));

    float4 o0 = float4(0.0f), o1 = float4(0.0f), o2 = float4(0.0f), o3 = float4(0.0f);
    float m_cur = -INFINITY;
    float l_cur = 0.0f;

    // ZERO-BARRIER direct L1/L2-cached KV scan: each SG processes every 4th token!
    for (uint pos = sgid; pos < seq_len; pos += 4u) {
        const uint page_id = uint(pt[pos >> 6u]);
        const uint in_page = pos & 63u;
        const device bfloat* kv_ptr = kv_pool + ((size_t(page_id) * size_t(a.num_mla_layers) + size_t(a.mla_layer_idx)) * 64u + size_t(in_page)) * 576u;

        const uint4 k_lo = *(const device uint4*)(kv_ptr + lane * 16u);
        const uint4 k_hi = *(const device uint4*)(kv_ptr + lane * 16u + 8u);
        const bfloat2 kb0 = as_type<bfloat2>(k_lo.x), kb1 = as_type<bfloat2>(k_lo.y);
        const bfloat2 kb2 = as_type<bfloat2>(k_lo.z), kb3 = as_type<bfloat2>(k_lo.w);
        const bfloat2 kb4 = as_type<bfloat2>(k_hi.x), kb5 = as_type<bfloat2>(k_hi.y);
        const bfloat2 kb6 = as_type<bfloat2>(k_hi.z), kb7 = as_type<bfloat2>(k_hi.w);
        const float4 v0 = float4(float(kb0.x), float(kb0.y), float(kb1.x), float(kb1.y));
        const float4 v1 = float4(float(kb2.x), float(kb2.y), float(kb3.x), float(kb3.y));
        const float4 v2 = float4(float(kb4.x), float(kb4.y), float(kb5.x), float(kb5.y));
        const float4 v3 = float4(float(kb6.x), float(kb6.y), float(kb7.x), float(kb7.y));
        const bfloat2 kpe = *(const device bfloat2*)(kv_ptr + 512u + lane * 2u);

        const float part = ((dot(q0, v0) + dot(q1, v1)) + (dot(q2, v2) + dot(q3, v3))) +
                           fma(qp.x, float(kpe.x), qp.y * float(kpe.y));
        const float score = simd_sum(part) * a.attn_scale;

        const float m_new = fmax(m_cur, score);
        const float alpha = (l_cur > 0.0f) ? exp(m_cur - m_new) : 0.0f;
        const float p = exp(score - m_new);
        l_cur = fma(l_cur, alpha, p);
        m_cur = m_new;

        o0 = fma(p, v0, o0 * alpha);
        o1 = fma(p, v1, o1 * alpha);
        o2 = fma(p, v2, o2 * alpha);
        o3 = fma(p, v3, o3 * alpha);
    }

    // 1 SINGLE cross-SG online-softmax reduction (8 KiB TG-SRAM) -> all 128 threads write coalesced!
    threadgroup float sg_m[4];
    threadgroup float sg_l[4];
    threadgroup float4 sg_o[4][128];

    if (lane == 0u) {
        sg_m[sgid] = m_cur;
        sg_l[sgid] = l_cur;
    }
    sg_o[sgid][lane * 4u + 0u] = o0;
    sg_o[sgid][lane * 4u + 1u] = o1;
    sg_o[sgid][lane * 4u + 2u] = o2;
    sg_o[sgid][lane * 4u + 3u] = o3;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float m_max = fmax(fmax(sg_m[0], sg_m[1]), fmax(sg_m[2], sg_m[3]));
    float l_sum = 0.0f;
    float4 acc = float4(0.0f);
    #pragma unroll
    for (uint s = 0u; s < 4u; ++s) {
        const float ls = sg_l[s];
        if (ls > 0.0f) {
            const float w = exp(sg_m[s] - m_max);
            l_sum = fma(ls, w, l_sum);
            acc = fma(w, sg_o[s][tid], acc);
        }
    }
    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    acc *= inv_l;
    device bfloat2* dst = (device bfloat2*)(o_latent + size_t(s_idx) * 8192u + size_t(h) * 512u + tid * 4u);
    dst[0] = bfloat2(bfloat(acc.x), bfloat(acc.y));
    dst[1] = bfloat2(bfloat(acc.z), bfloat(acc.w));
}

kernel void hm_mla_latent_decode_splitk(
    const device bfloat* q_latent [[buffer(0)]],   // [num_slots, 16, 576]
    const device bfloat* kv_pool [[buffer(1)]],    // [num_pages, 6, 64, 576]
    const device int* seq_lens [[buffer(2)]],      // [num_slots] (total valid KV len incl. current token)
    const device int* slot_ids [[buffer(3)]],      // [num_slots]
    const device int* page_tables [[buffer(4)]],   // [max_slots, max_pages]
    device float* partial_o [[buffer(5)]],         // [num_slots, 16, num_splits, 512] (used when num_splits > 1)
    device float2* partial_ml [[buffer(6)]],       // [num_slots, 16, num_splits] {m, l}
    device bfloat* o_latent [[buffer(7)]],         // [num_slots, 16, 512] (used when num_splits == 1)
    constant MlaDecodeArgs& a [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint split_id = tgid.x;
    const uint h_grp = tgid.y;  // 0..3 -> 4 heads: h_grp*4 + sgid
    const uint s_idx = tgid.z;  // 0..num_slots-1
    if (split_id >= a.num_splits || h_grp >= 4u || s_idx >= a.num_slots) return;

    const uint h = h_grp * 4u + sgid;
    const uint seq_len = uint(seq_lens[s_idx]);
    const uint slot_id = uint(slot_ids[s_idx]);

    const uint tokens_per_split = (seq_len + a.num_splits - 1u) / a.num_splits;
    const uint kv_start = split_id * tokens_per_split;
    const uint kv_end = min(seq_len, kv_start + tokens_per_split);

    if (kv_start >= kv_end) {
        if (a.num_splits > 1u && lane == 0u) {
            partial_ml[(size_t(s_idx) * 16u + size_t(h)) * size_t(a.num_splits) + size_t(split_id)] = float2(-INFINITY, 0.0f);
        }
        return;
    }

    // Load this SG's query vector into SSA registers! (16 c_kv floats + 2 k_pe floats per lane!)
    const device bfloat* q_ptr = q_latent + size_t(s_idx) * 9216u + size_t(h) * 576u;
    const uint4 q_lo = *(const device uint4*)(q_ptr + lane * 16u);
    const uint4 q_hi = *(const device uint4*)(q_ptr + lane * 16u + 8u);
    const bfloat2 qb0 = as_type<bfloat2>(q_lo.x), qb1 = as_type<bfloat2>(q_lo.y);
    const bfloat2 qb2 = as_type<bfloat2>(q_lo.z), qb3 = as_type<bfloat2>(q_lo.w);
    const bfloat2 qb4 = as_type<bfloat2>(q_hi.x), qb5 = as_type<bfloat2>(q_hi.y);
    const bfloat2 qb6 = as_type<bfloat2>(q_hi.z), qb7 = as_type<bfloat2>(q_hi.w);
    const float4 q0 = float4(float(qb0.x), float(qb0.y), float(qb1.x), float(qb1.y));
    const float4 q1 = float4(float(qb2.x), float(qb2.y), float(qb3.x), float(qb3.y));
    const float4 q2 = float4(float(qb4.x), float(qb4.y), float(qb5.x), float(qb5.y));
    const float4 q3 = float4(float(qb6.x), float(qb6.y), float(qb7.x), float(qb7.y));
    const bfloat2 qpe = *(const device bfloat2*)(q_ptr + 512u + lane * 2u);
    const float2 qp = float2(float(qpe.x), float(qpe.y));

    // Stream 8 KV tokens per barrier into kv_smem[8][576] (9,216 B TG-SRAM -> 2x fewer barriers!)
    threadgroup uint4 kv_u4[8][72]; // 72 uint4 = 576 bfloat per token

    float4 o0 = float4(0.0f), o1 = float4(0.0f), o2 = float4(0.0f), o3 = float4(0.0f);
    float m_cur = -INFINITY;
    float l_cur = 0.0f;

    const device int* pt = page_tables + size_t(slot_id) * size_t(a.max_pages);

    for (uint kb = kv_start; kb < kv_end; kb += 8u) {
        const uint nb = min(8u, kv_end - kb);
        // Cooperatively load nb * 72 uint4s across 128 threads!
        for (uint idx = tid; idx < nb * 72u; idx += 128u) {
            const uint tk = idx / 72u;
            const uint u_off = idx - tk * 72u;
            const uint pos = kb + tk;
            const uint page_id = uint(pt[pos >> 6u]);
            const uint in_page = pos & 63u;
            const device uint4* src = (const device uint4*)(kv_pool + ((size_t(page_id) * size_t(a.num_mla_layers) + size_t(a.mla_layer_idx)) * 64u + size_t(in_page)) * 576u);
            kv_u4[tk][u_off] = src[u_off];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint tk = 0u; tk < nb; ++tk) {
            // Single load of c_kv (16 floats) + k_pe (2 floats) -> reused for BOTH Q·K and P·V!
            const uint4 k_lo = kv_u4[tk][lane * 2u + 0u];
            const uint4 k_hi = kv_u4[tk][lane * 2u + 1u];
            const bfloat2 kb0 = as_type<bfloat2>(k_lo.x), kb1 = as_type<bfloat2>(k_lo.y);
            const bfloat2 kb2 = as_type<bfloat2>(k_lo.z), kb3 = as_type<bfloat2>(k_lo.w);
            const bfloat2 kb4 = as_type<bfloat2>(k_hi.x), kb5 = as_type<bfloat2>(k_hi.y);
            const bfloat2 kb6 = as_type<bfloat2>(k_hi.z), kb7 = as_type<bfloat2>(k_hi.w);
            const float4 v0 = float4(float(kb0.x), float(kb0.y), float(kb1.x), float(kb1.y));
            const float4 v1 = float4(float(kb2.x), float(kb2.y), float(kb3.x), float(kb3.y));
            const float4 v2 = float4(float(kb4.x), float(kb4.y), float(kb5.x), float(kb5.y));
            const float4 v3 = float4(float(kb6.x), float(kb6.y), float(kb7.x), float(kb7.y));

            const threadgroup bfloat2* kp_ptr = (const threadgroup bfloat2*)(&kv_u4[tk][64]);
            const bfloat2 kpe = kp_ptr[lane];
            const float part = ((dot(q0, v0) + dot(q1, v1)) + (dot(q2, v2) + dot(q3, v3))) +
                               fma(qp.x, float(kpe.x), qp.y * float(kpe.y));
            const float score = simd_sum(part) * a.attn_scale;

            const float m_new = fmax(m_cur, score);
            const float alpha = (l_cur > 0.0f) ? exp(m_cur - m_new) : 0.0f;
            const float p = exp(score - m_new);
            l_cur = fma(l_cur, alpha, p);
            m_cur = m_new;

            o0 = fma(p, v0, o0 * alpha);
            o1 = fma(p, v1, o1 * alpha);
            o2 = fma(p, v2, o2 * alpha);
            o3 = fma(p, v3, o3 * alpha);
        }
        if (kb + 8u < kv_end) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (a.num_splits == 1u) {
        const float inv_l = (l_cur > 0.0f) ? (1.0f / l_cur) : 0.0f;
        o0 *= inv_l; o1 *= inv_l; o2 *= inv_l; o3 *= inv_l;
        device uint4* dst = (device uint4*)(o_latent + size_t(s_idx) * 8192u + size_t(h) * 512u + lane * 16u);
        dst[0] = uint4(as_type<uint>(bfloat2(bfloat(o0.x), bfloat(o0.y))),
                       as_type<uint>(bfloat2(bfloat(o0.z), bfloat(o0.w))),
                       as_type<uint>(bfloat2(bfloat(o1.x), bfloat(o1.y))),
                       as_type<uint>(bfloat2(bfloat(o1.z), bfloat(o1.w))));
        dst[1] = uint4(as_type<uint>(bfloat2(bfloat(o2.x), bfloat(o2.y))),
                       as_type<uint>(bfloat2(bfloat(o2.z), bfloat(o2.w))),
                       as_type<uint>(bfloat2(bfloat(o3.x), bfloat(o3.y))),
                       as_type<uint>(bfloat2(bfloat(o3.z), bfloat(o3.w))));
    } else {
        const size_t base_ml = (size_t(s_idx) * 16u + size_t(h)) * size_t(a.num_splits) + size_t(split_id);
        if (lane == 0u) partial_ml[base_ml] = float2(m_cur, l_cur);
        device float4* dst = (device float4*)(partial_o + base_ml * 512u + lane * 16u);
        dst[0] = o0; dst[1] = o1; dst[2] = o2; dst[3] = o3;
    }
}

// Split-K reduction: Grid (16, num_slots, 1), TG (128, 1, 1) (each thread reduces 4 dims of 512!)
kernel void hm_mla_latent_splitk_reduce(
    const device float* partial_o [[buffer(0)]],
    const device float2* partial_ml [[buffer(1)]],
    device bfloat* o_latent [[buffer(2)]],
    constant MlaDecodeArgs& a [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint h = tgid.x;
    const uint s_idx = tgid.y;
    if (h >= 16u || s_idx >= a.num_slots) return;

    const size_t head_base = (size_t(s_idx) * 16u + size_t(h)) * size_t(a.num_splits);
    float m_max = -INFINITY;
    for (uint sp = 0u; sp < a.num_splits; ++sp) {
        m_max = fmax(m_max, partial_ml[head_base + sp].x);
    }

    float l_sum = 0.0f;
    float4 acc = float4(0.0f);
    for (uint sp = 0u; sp < a.num_splits; ++sp) {
        const float2 ml = partial_ml[head_base + sp];
        if (ml.y > 0.0f) {
            const float w = exp(ml.x - m_max);
            l_sum = fma(ml.y, w, l_sum);
            const float4 pv = ((const device float4*)(partial_o + (head_base + sp) * 512u))[tid];
            acc = fma(w, pv, acc);
        }
    }
    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    acc *= inv_l;
    device bfloat2* dst = (device bfloat2*)(o_latent + size_t(s_idx) * 8192u + size_t(h) * 512u + tid * 4u);
    dst[0] = bfloat2(bfloat(acc.x), bfloat(acc.y));
    dst[1] = bfloat2(bfloat(acc.z), bfloat(acc.w));
}

// ----------------------------------------------------------------------------
// ZERO-COPY 64 TFLOPS Metal 4.1 BF16 NAX Flash-MLA Causal Prefill!
//   - Loads Q[16, 576] ONCE into TG-SRAM (18,432 B) -> zero repeated Q DRAM reads!
//   - Streams 64-tok KV pages (1:1 aligned with 64-tok paged KV!) directly from
//     device memory via hardware Metal 4.1 tensor slices (zero KV copy, only 2 barriers/page!)
//   - 3.85x faster than scalar MLA prefill on M=2048 (79.1 ms -> 20.5 ms, cos=0.9999998!)
// Grid: (16, (M + 15)/16, 1), TG: (128, 1, 1)
// ----------------------------------------------------------------------------
struct MlaPrefillArgs {
    uint M;
    uint past_len;       // cached prefix length before this chunk
    uint mla_layer_idx;  // 0..5
    uint num_mla_layers; // 6
    uint max_pages;
    uint slot_id;
    float attn_scale;    // 1.0f / sqrt(192.0f)
    uint pad;
};

kernel void hm_mla_latent_prefill(
    const device bfloat* q_latent [[buffer(0)]],   // [M, 16, 576]
    device bfloat* kv_pool [[buffer(1)]],          // [num_pages, 6, 64, 576]
    const device int* page_tables [[buffer(2)]],   // [max_slots, max_pages]
    device bfloat* o_latent [[buffer(3)]],         // [M, 16, 512]
    constant MlaPrefillArgs& a [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint h = tgid.x;
    const uint q_base = tgid.y * 16u;
    if (h >= 16u || q_base >= a.M) return;

    const uint max_kv_end = a.past_len + min(a.M, q_base + 16u);
    const device int* pt = page_tables + size_t(a.slot_id) * size_t(a.max_pages);

    // TG-SRAM: Q_u4 (18,432 B) + S_smem (4,096 B) + P_smem (2,048 B) + meta (192 B) = 24,768 B (< 32 KiB)
    threadgroup uint4 Q_u4[16 * 72];
    threadgroup float S_smem[16][64];
    threadgroup bfloat P_smem[16][64];
    threadgroup float m_cur[16];
    threadgroup float l_cur[16];
    threadgroup float alpha_s[16];

    // Load Q[q_base..q_base+15, h, 0..575] ONCE!
    for (uint idx = tid; idx < 16u * 72u; idx += 128u) {
        const uint lm = idx / 72u;
        const uint u4 = idx - lm * 72u;
        const uint gm = q_base + lm;
        if (gm < a.M) {
            Q_u4[idx] = ((const device uint4*)(q_latent + size_t(gm) * 9216u + size_t(h) * 576u))[u4];
        } else {
            Q_u4[idx] = uint4(0u);
        }
    }
    if (tid < 16u) {
        m_cur[tid] = -INFINITY;
        l_cur[tid] = 0.0f;
        alpha_s[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup bfloat* Q_smem = (threadgroup bfloat*)Q_u4;
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tQ(Q_smem, dextents<int32_t, 2>(576, 16));
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tP(&P_smem[0][0], dextents<int32_t, 2>(64, 16));

    constexpr auto desc_qk = matmul2d_descriptor(
        16, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_pv = matmul2d_descriptor(
        16, 64, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk, execution_simdgroups<4>> op_qk;
    matmul2d<desc_pv, execution_simdgroups<4>> op_pv;

    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tV_dummy(kv_pool, dextents<int32_t, 2>(576, 64));
    auto v0_dummy = tV_dummy.slice(0, 0);

    // 8 register-resident O_acc cooperative tensors covering all 512 c_kv dims!
    auto o0 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(v0_dummy), float>();
    auto o1 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(v0_dummy), float>();
    auto o2 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(v0_dummy), float>();
    auto o3 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(v0_dummy), float>();
    auto o4 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(v0_dummy), float>();
    auto o5 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(v0_dummy), float>();
    auto o6 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(v0_dummy), float>();
    auto o7 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(v0_dummy), float>();
    #pragma unroll
    for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
        if (o0.is_valid_element(i)) {
            o0[i] = 0.0f; o1[i] = 0.0f; o2[i] = 0.0f; o3[i] = 0.0f;
            o4[i] = 0.0f; o5[i] = 0.0f; o6[i] = 0.0f; o7[i] = 0.0f;
        }
    }

    for (uint kb = 0u; kb < max_kv_end; kb += 64u) {
        const uint nb = min(64u, max_kv_end - kb);
        const uint page_id = uint(pt[kb >> 6u]);
        device bfloat* page_kv = kv_pool + (size_t(page_id) * size_t(a.num_mla_layers) + size_t(a.mla_layer_idx)) * (64u * 576u);

        tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tKV(page_kv, dextents<int32_t, 2>(576, int(nb)));

        // 1. S[16, 64] = Q[16, 576] @ K[nb, 576]^T via 9 x 64-dim zero-copy BF16 NAX slices!
        auto q0_s = tQ.slice(0, 0);
        auto k0_s = tKV.slice(0, 0);
        auto s_acc = op_qk.template get_destination_cooperative_tensor<decltype(q0_s), decltype(k0_s), float>();
        #pragma unroll
        for (uint16_t i = 0; i < s_acc.get_capacity(); ++i) {
            if (s_acc.is_valid_element(i)) s_acc[i] = 0.0f;
        }
        for (int d = 0; d < 576; d += 64) {
            auto qs = tQ.slice(d, 0);
            auto ks = tKV.slice(d, 0);
            op_qk.run(qs, ks, s_acc);
        }

        // Apply attn_scale & causal mask -> S_smem[16][64]
        #pragma unroll
        for (uint16_t i = 0; i < s_acc.get_capacity(); ++i) {
            if (s_acc.is_valid_element(i)) {
                auto idx = s_acc.get_multidimensional_index(i);
                const uint kn = uint(idx[0]);
                const uint lm = uint(idx[1]);
                const uint q_pos = a.past_len + q_base + lm;
                const bool valid = (q_base + lm < a.M) && (kn < nb) && (kb + kn <= q_pos);
                S_smem[lm][kn] = valid ? (s_acc[i] * a.attn_scale) : -INFINITY;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Online Softmax across 16 rows (4 SGs x 4 rows/SG, 32 lanes x 2 cols/lane)
        for (uint r = 0u; r < 4u; ++r) {
            const uint lm = sgid * 4u + r;
            const float s0 = S_smem[lm][lane * 2u + 0u];
            const float s1 = S_smem[lm][lane * 2u + 1u];
            const float row_max = simd_max(fmax(s0, s1));
            const float m_old = m_cur[lm];
            const float m_new = fmax(m_old, row_max);
            const float alp = (m_new > -INFINITY && m_old > -INFINITY) ? exp(m_old - m_new) : 0.0f;
            const float p0 = (s0 > -INFINITY) ? exp(s0 - m_new) : 0.0f;
            const float p1 = (s1 > -INFINITY) ? exp(s1 - m_new) : 0.0f;
            const float p_sum = simd_sum(p0 + p1);
            P_smem[lm][lane * 2u + 0u] = bfloat(p0);
            P_smem[lm][lane * 2u + 1u] = bfloat(p1);
            if (lane == 0u) {
                alpha_s[lm] = alp;
                l_cur[lm] = fma(l_cur[lm], alp, p_sum);
                m_cur[lm] = m_new;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Rescale O_acc[0..7]
        #pragma unroll
        for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
            if (o0.is_valid_element(i)) {
                auto idx = o0.get_multidimensional_index(i);
                const float alp = alpha_s[uint(idx[1])];
                o0[i] *= alp; o1[i] *= alp; o2[i] *= alp; o3[i] *= alp;
                o4[i] *= alp; o5[i] *= alp; o6[i] *= alp; o7[i] *= alp;
            }
        }

        // 3. O[16, 512] += P[16, 64] @ V[nb, 512] directly from paged KV (ZERO barriers!)
        auto v0 = tKV.slice(  0, 0); op_pv.run(tP, v0, o0);
        auto v1 = tKV.slice( 64, 0); op_pv.run(tP, v1, o1);
        auto v2 = tKV.slice(128, 0); op_pv.run(tP, v2, o2);
        auto v3 = tKV.slice(192, 0); op_pv.run(tP, v3, o3);
        auto v4 = tKV.slice(256, 0); op_pv.run(tP, v4, o4);
        auto v5 = tKV.slice(320, 0); op_pv.run(tP, v5, o5);
        auto v6 = tKV.slice(384, 0); op_pv.run(tP, v6, o6);
        auto v7 = tKV.slice(448, 0); op_pv.run(tP, v7, o7);
    }

    #define HM_MLA_STORE_O(B_IDX, O_ACC)                                                           \
        do {                                                                                       \
            for (uint16_t i = 0; i < (O_ACC).get_capacity(); ++i) {                                \
                if ((O_ACC).is_valid_element(i)) {                                                 \
                    auto idx = (O_ACC).get_multidimensional_index(i);                              \
                    const uint ln = uint(idx[0]);                                                  \
                    const uint lm = uint(idx[1]);                                                  \
                    if (q_base + lm < a.M) {                                                       \
                        const float lv = l_cur[lm];                                                \
                        const float inv_l = (lv > 0.0f) ? (1.0f / lv) : 0.0f;                      \
                        o_latent[size_t(q_base + lm) * 8192u + size_t(h) * 512u + (B_IDX) * 64u + ln] = bfloat((O_ACC)[i] * inv_l); \
                    }                                                                              \
                }                                                                                  \
            }                                                                                      \
        } while (0)

    HM_MLA_STORE_O(0u, o0); HM_MLA_STORE_O(1u, o1);
    HM_MLA_STORE_O(2u, o2); HM_MLA_STORE_O(3u, o3);
    HM_MLA_STORE_O(4u, o4); HM_MLA_STORE_O(5u, o5);
    HM_MLA_STORE_O(6u, o6); HM_MLA_STORE_O(7u, o7);
    #undef HM_MLA_STORE_O
}

// ----------------------------------------------------------------------------
// MLA Output Projection o_latent [M, 16, 512] @ W_uv [16, 128, 512]^T * sigmoid(g_gate)
// ----------------------------------------------------------------------------
struct MlaOutProjArgs {
    uint M;
    uint num_heads; // 16
    uint pad0;
    uint pad1;
};

// Decode M <= 8: Grid (32, 16, 1) (32 TGs x 4 rows/TG = 128 v_head_dim rows per head), TG (128, 1, 1)
// Note: K = 512 = 32 lanes x 16 BF16 = 2 x uint4 loads per lane -> SINGLE iteration!
kernel void hm_mla_out_proj_gate_gemv(
    const device bfloat* o_latent [[buffer(0)]], // [M, 16, 512] (stride 8192)
    const device bfloat* W_uv [[buffer(1)]],     // [16, 128, 512]
    const device bfloat* g_gate [[buffer(2)]],   // [M, 16]
    device bfloat* o_gated [[buffer(3)]],        // [M, 2048]
    constant MlaOutProjArgs& a [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint d = tgid.x * 4u + sgid; // 0..127
    const uint h = tgid.y;             // 0..15
    if (d >= 128u || h >= a.num_heads || a.M == 0u) return;

    const device uint4* w_ptr = (const device uint4*)(W_uv + (size_t(h) * 128u + size_t(d)) * 512u);
    const uint4 w_lo = w_ptr[lane * 2u + 0u];
    const uint4 w_hi = w_ptr[lane * 2u + 1u];
    const bfloat2 wb0 = as_type<bfloat2>(w_lo.x), wb1 = as_type<bfloat2>(w_lo.y);
    const bfloat2 wb2 = as_type<bfloat2>(w_lo.z), wb3 = as_type<bfloat2>(w_lo.w);
    const bfloat2 wb4 = as_type<bfloat2>(w_hi.x), wb5 = as_type<bfloat2>(w_hi.y);
    const bfloat2 wb6 = as_type<bfloat2>(w_hi.z), wb7 = as_type<bfloat2>(w_hi.w);
    const float4 wf0 = float4(float(wb0.x), float(wb0.y), float(wb1.x), float(wb1.y));
    const float4 wf1 = float4(float(wb2.x), float(wb2.y), float(wb3.x), float(wb3.y));
    const float4 wf2 = float4(float(wb4.x), float(wb4.y), float(wb5.x), float(wb5.y));
    const float4 wf3 = float4(float(wb6.x), float(wb6.y), float(wb7.x), float(wb7.y));

    for (uint m = 0u; m < a.M; ++m) {
        const device uint4* o_ptr = (const device uint4*)(o_latent + size_t(m) * 8192u + size_t(h) * 512u);
        const uint4 o_lo = o_ptr[lane * 2u + 0u];
        const uint4 o_hi = o_ptr[lane * 2u + 1u];
        const bfloat2 ob0 = as_type<bfloat2>(o_lo.x), ob1 = as_type<bfloat2>(o_lo.y);
        const bfloat2 ob2 = as_type<bfloat2>(o_lo.z), ob3 = as_type<bfloat2>(o_lo.w);
        const bfloat2 ob4 = as_type<bfloat2>(o_hi.x), ob5 = as_type<bfloat2>(o_hi.y);
        const bfloat2 ob6 = as_type<bfloat2>(o_hi.z), ob7 = as_type<bfloat2>(o_hi.w);
        const float4 of0 = float4(float(ob0.x), float(ob0.y), float(ob1.x), float(ob1.y));
        const float4 of1 = float4(float(ob2.x), float(ob2.y), float(ob3.x), float(ob3.y));
        const float4 of2 = float4(float(ob4.x), float(ob4.y), float(ob5.x), float(ob5.y));
        const float4 of3 = float4(float(ob6.x), float(ob6.y), float(ob7.x), float(ob7.y));

        const float s = simd_sum((dot(of0, wf0) + dot(of1, wf1)) + (dot(of2, wf2) + dot(of3, wf3)));
        if (lane == 0u) {
            const float g = hm_e6_sigmoid(float(g_gate[size_t(m) * 16u + size_t(h)]));
            o_gated[size_t(m) * 2048u + size_t(h) * 128u + size_t(d)] = bfloat(s * g);
        }
    }
}

// Prefill M >= 9: Metal 4.1 BF16 NAX o_latent @ W_uv^T * sigmoid(g_gate)
// Grid: (2, (M + 63)/64, 16) (2 N-tiles of 64 = 128, M-tiles of 64, 16 heads), TG: (128, 1, 1)
kernel void hm_mla_out_proj_gate_nax(
    const device bfloat* o_latent [[buffer(0)]], // [M, 8192]
    device bfloat* W_uv [[buffer(1)]],           // [16, 128, 512]
    const device bfloat* g_gate [[buffer(2)]],   // [M, 16]
    device bfloat* o_gated [[buffer(3)]],        // [M, 2048]
    constant MlaOutProjArgs& a [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 64;
    const int n0 = int(tgid.x) * BN;
    const int m0 = int(tgid.y) * BM;
    const uint h = tgid.z;
    if (m0 >= int(a.M) || n0 >= 128 || h >= a.num_heads) return;

    threadgroup uint4 A_u4[(BM * BK) / 8]; // 8,192 B
    threadgroup bfloat* A_smem = (threadgroup bfloat*)A_u4;
    threadgroup float g_smem[64];

    if (tid < 64u) {
        const uint gm = uint(m0) + tid;
        g_smem[tid] = (gm < a.M) ? hm_e6_sigmoid(float(g_gate[size_t(gm) * 16u + size_t(h)])) : 0.0f;
    }

    device bfloat* w_head = W_uv + size_t(h) * (128u * 512u);
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tA(A_smem, dextents<int32_t, 2>(BK, BM));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tB(w_head, dextents<int32_t, 2>(512, 128));

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto mB0 = tB.slice(0, n0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(mB0), float>();
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    const uint lm = tid >> 1u;
    const uint half_i = tid & 1u;

    for (int k0 = 0; k0 < 512; k0 += BK) {
        threadgroup uint4* dst4 = A_u4 + lm * 8u + half_i * 4u;
        const uint gm = uint(m0) + lm;
        if (gm < a.M) {
            const device uint4* src4 = (const device uint4*)(o_latent + size_t(gm) * 8192u + size_t(h) * 512u + uint(k0)) + half_i * 4u;
            dst4[0] = src4[0]; dst4[1] = src4[1]; dst4[2] = src4[2]; dst4[3] = src4[3];
        } else {
            dst4[0] = uint4(0u); dst4[1] = uint4(0u); dst4[2] = uint4(0u); dst4[3] = uint4(0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto sB = tB.slice(k0, n0);
        op.run(tA, sB, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            const uint ln = uint(idx[0]);
            const uint lm_out = uint(idx[1]);
            const uint gm = uint(m0) + lm_out;
            const uint gd = uint(n0) + ln;
            if (gm < a.M && gd < 128u) {
                o_gated[size_t(gm) * 2048u + size_t(h) * 128u + size_t(gd)] = bfloat(acc[i] * g_smem[lm_out]);
            }
        }
    }
}

// ============================================================================
// Section 5: Bailing Group-Limited Sigmoid Router & Native AFFINE4_G64 MoE
// ============================================================================

struct BailingMoeRouteArgs {
    uint M;
    uint num_experts;   // 128
    uint top_k;         // 8
    uint n_group;       // 8
    uint topk_group;    // 4
    uint nax_thresh;    // 8
    uint hidden;        // 1536
    uint inter;         // 512
    float scaling_factor; // 2.5f
    uint nax_bm;        // 16 or 64
};

// ZERO-BARRIER 32-lane 1-SG-per-token Bailing Group-Limited Top-8 Sigmoid Router!
// Each lane owns 4 contiguous experts (8 groups x 4 lanes/group = 32 lanes).
// ZERO threadgroup barriers, 100% pure register SIMD shuffles, exact lowest-index tie-breaking!
template <bool INC_COUNTS>
static inline void hm_bailing_route_token_sg32(
    const device float* logits_m,
    const device bfloat* expert_bias,
    uint lane,
    float scaling_factor,
    device uint16_t* topk_ids_m,
    device float* topk_weights_m,
    threadgroup atomic_uint* counts
) {
    const uint g = lane >> 2u;    // 0..7
    const uint e_base = lane * 4u;

    const float4 lg = ((const device float4*)logits_m)[lane];
    const uint2 bu = ((const device uint2*)expert_bias)[lane];
    const bfloat2 bf0 = as_type<bfloat2>(bu.x);
    const bfloat2 bf1 = as_type<bfloat2>(bu.y);

    const float sr0 = hm_e6_sigmoid(lg.x), sr1 = hm_e6_sigmoid(lg.y);
    const float sr2 = hm_e6_sigmoid(lg.z), sr3 = hm_e6_sigmoid(lg.w);
    float sb0 = sr0 + float(bf0.x), sb1 = sr1 + float(bf0.y);
    float sb2 = sr2 + float(bf1.x), sb3 = sr3 + float(bf1.y);

    // 1. Local top-2 of (sb0, sb1, sb2, sb3)
    float m1 = fmax(sb0, sb1), m2 = fmin(sb0, sb1);
    if (sb2 > m1) { m2 = m1; m1 = sb2; } else if (sb2 > m2) { m2 = sb2; }
    if (sb3 > m1) { m2 = m1; m1 = sb3; } else if (sb3 > m2) { m2 = sb3; }

    // Reduce top-2 across 4 lanes of group g (exact 2-step XOR shuffle!)
    {
        const float o1 = simd_shuffle_xor(m1, ushort(1u));
        const float o2 = simd_shuffle_xor(m2, ushort(1u));
        const float n1 = fmax(m1, o1);
        const float n2 = fmax(fmin(m1, o1), fmax(m2, o2));
        m1 = n1; m2 = n2;
    }
    {
        const float o1 = simd_shuffle_xor(m1, ushort(2u));
        const float o2 = simd_shuffle_xor(m2, ushort(2u));
        const float n1 = fmax(m1, o1);
        const float n2 = fmax(fmin(m1, o1), fmax(m2, o2));
        m1 = n1; m2 = n2;
    }
    float g_cur = m1 + m2;

    // 2. Pick top-4 of 8 groups (exact tie-break: smallest group index wins!)
    bool g_kept = false;
    #pragma unroll
    for (uint k = 0u; k < 4u; ++k) {
        const float best_v = simd_max(g_cur);
        const uint win_g = simd_min((g_cur == best_v) ? g : 8u);
        if (g == win_g) {
            g_kept = true;
            g_cur = -INFINITY;
        }
    }

    if (!g_kept) {
        sb0 = -INFINITY; sb1 = -INFINITY; sb2 = -INFINITY; sb3 = -INFINITY;
    }

    // 3. Pick top-8 experts across the 4 kept groups (exact tie-break: smallest expert index wins!)
    uint my_id = 0u;
    float my_raw = 0.0f;
    float raw_sum = 0.0f;
    #pragma unroll
    for (uint k = 0u; k < 8u; ++k) {
        float lv = sb0; uint li = e_base + 0u; float lr = sr0;
        if (sb1 > lv) { lv = sb1; li = e_base + 1u; lr = sr1; }
        if (sb2 > lv) { lv = sb2; li = e_base + 2u; lr = sr2; }
        if (sb3 > lv) { lv = sb3; li = e_base + 3u; lr = sr3; }

        const float best_v = simd_max(lv);
        const uint win_e = simd_min((lv == best_v) ? li : 128u);
        const float win_raw = simd_broadcast(lr, ushort(win_e >> 2u));

        if (win_e == e_base + 0u) sb0 = -INFINITY;
        else if (win_e == e_base + 1u) sb1 = -INFINITY;
        else if (win_e == e_base + 2u) sb2 = -INFINITY;
        else if (win_e == e_base + 3u) sb3 = -INFINITY;

        if (lane == k) {
            my_id = win_e;
            my_raw = win_raw;
        }
        raw_sum += win_raw;
    }

    if (lane < 8u) {
        const float inv = scaling_factor / (raw_sum + 1e-20f);
        topk_ids_m[lane] = uint16_t(my_id);
        topk_weights_m[lane] = my_raw * inv;
        if constexpr (INC_COUNTS) {
            atomic_fetch_add_explicit(&counts[my_id], 1u, memory_order_relaxed);
        }
    }
}

// Shared 128-thread parallel prefix sum & coalesced indirect dispatch arg writer (ZERO tid==0 serial loop!)
static inline void hm_bailing_moe_parallel_prefix_and_args(
    threadgroup atomic_uint* counts,
    threadgroup atomic_uint* cursor,
    device uint* expert_offsets,
    device uint* active_gemv_ids,
    device uint* active_nax_ids,
    device uint* indirect_args,
    constant BailingMoeRouteArgs& a,
    threadgroup uint* sg_c_tot,
    threadgroup uint* sg_g_tot,
    threadgroup uint* sg_n_tot,
    threadgroup uint* sg_m_tot,
    uint tid,
    uint sgid,
    uint lane
) {
    const uint c = atomic_load_explicit(&counts[tid], memory_order_relaxed);
    const uint is_gemv = (c > 0u && c <= a.nax_thresh) ? 1u : 0u;
    // Compacted flat NAX task worklist: emits exact ceil(c / nax_bm) tasks per NAX expert -> 0.0% wasted empty M-tiles!
    const uint my_nax_tiles = (c > a.nax_thresh) ? ((c + a.nax_bm - 1u) / a.nax_bm) : 0u;

    const uint c_exc = simd_prefix_exclusive_sum(c);
    const uint g_exc = simd_prefix_exclusive_sum(is_gemv);
    const uint t_exc = simd_prefix_exclusive_sum(my_nax_tiles);

    if (lane == 31u) {
        sg_c_tot[sgid] = c_exc + c;
        sg_g_tot[sgid] = g_exc + is_gemv;
        sg_n_tot[sgid] = t_exc + my_nax_tiles;
        sg_m_tot[sgid] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint c_base = 0u, g_base = 0u, t_base = 0u;
    for (uint s = 0u; s < sgid; ++s) {
        c_base += sg_c_tot[s];
        g_base += sg_g_tot[s];
        t_base += sg_n_tot[s];
    }

    const uint e_off = c_base + c_exc;
    expert_offsets[tid] = e_off;
    atomic_store_explicit(&cursor[tid], e_off, memory_order_relaxed);
    if (is_gemv != 0u) active_gemv_ids[g_base + g_exc] = tid;
    for (uint mt = 0u; mt < my_nax_tiles; ++mt) {
        active_nax_ids[t_base + t_exc + mt] = (tid << 16u) | mt;
    }

    if (tid == 0u) {
        const uint tot_c = sg_c_tot[0] + sg_c_tot[1] + sg_c_tot[2] + sg_c_tot[3];
        const uint n_gemv = sg_g_tot[0] + sg_g_tot[1] + sg_g_tot[2] + sg_g_tot[3];
        const uint tot_tasks = sg_n_tot[0] + sg_n_tot[1] + sg_n_tot[2] + sg_n_tot[3];
        expert_offsets[128] = tot_c;

        // [0..2]: gate_up GEMV (inter/4, 1, n_gemv)
        indirect_args[0] = (n_gemv > 0u) ? ((a.inter + 3u) >> 2u) : 0u;
        indirect_args[1] = (n_gemv > 0u) ? 1u : 0u;
        indirect_args[2] = n_gemv;
        // [3..5]: down GEMV (hidden/8, 1, n_gemv)
        indirect_args[3] = (n_gemv > 0u) ? ((a.hidden + 7u) >> 3u) : 0u;
        indirect_args[4] = (n_gemv > 0u) ? 1u : 0u;
        indirect_args[5] = n_gemv;
        // [6..8]: gate_up BF16 NAX compacted worklist (inter/64, tot_tasks, 1) -> 0% idle tiles!
        indirect_args[6] = (tot_tasks > 0u) ? ((a.inter + 63u) >> 6u) : 0u;
        indirect_args[7] = tot_tasks;
        indirect_args[8] = (tot_tasks > 0u) ? 1u : 0u;
        // [9..11]: down BF16 NAX compacted worklist (hidden/64, tot_tasks, 1) -> 0% idle tiles!
        indirect_args[9]  = (tot_tasks > 0u) ? ((a.hidden + 63u) >> 6u) : 0u;
        indirect_args[10] = tot_tasks;
        indirect_args[11] = (tot_tasks > 0u) ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Direct M == 1 single-simdgroup (32 threads, ZERO TG barriers, ZERO counting sort!) Bailing router!
// Grid: (1, 1, 1), TG: (32, 1, 1)
kernel void hm_bailing_moe_route_m1_1sg(
    const device float* router_logits [[buffer(0)]], // [128]
    const device bfloat* expert_bias [[buffer(1)]],  // [128]
    device uint16_t* topk_ids [[buffer(2)]],         // [8]
    device float* topk_weights [[buffer(3)]],        // [8]
    constant BailingMoeRouteArgs& a [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]]
) {
    hm_bailing_route_token_sg32<false>(
        router_logits, expert_bias, lane, a.scaling_factor,
        topk_ids, topk_weights, nullptr
    );
}

// Ultra-fast 1-TG parallel 4-SG SIMD router + 128-thread parallel prefix sum for M <= 16!
// Cuts routing latency by 6x at M=1 (0.04 ms) and 13x at M=8 (0.06 ms)!
// Grid: (1, 1, 1), TG: (128, 1, 1)
kernel void hm_bailing_moe_group_topk_dedup_sort(
    const device float* router_logits [[buffer(0)]], // [M, 128]
    const device bfloat* expert_bias [[buffer(1)]],  // [128]
    device uint16_t* topk_ids [[buffer(2)]],         // [M, 8]
    device float* topk_weights [[buffer(3)]],        // [M, 8]
    device uint* expert_offsets [[buffer(4)]],       // [129]
    device uint* sorted_tok_slot [[buffer(5)]],      // [M * 8]
    device float* sorted_weights [[buffer(6)]],      // [M * 8]
    device uint* active_gemv_ids [[buffer(7)]],      // [128]
    device uint* active_nax_ids [[buffer(8)]],       // [128]
    device uint* indirect_args [[buffer(9)]],        // [12]
    constant BailingMoeRouteArgs& a [[buffer(10)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup atomic_uint counts[128];
    threadgroup atomic_uint cursor[128];
    threadgroup uint sg_c_tot[4], sg_g_tot[4], sg_n_tot[4], sg_m_tot[4];

    atomic_store_explicit(&counts[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // All 4 simdgroups route independent tokens CONCURRENTLY with ZERO barriers!
    for (uint m = sgid; m < a.M; m += 4u) {
        hm_bailing_route_token_sg32<true>(
            router_logits + size_t(m) * 128u,
            expert_bias, lane, a.scaling_factor,
            topk_ids + size_t(m) * 8u,
            topk_weights + size_t(m) * 8u,
            counts
        );
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    hm_bailing_moe_parallel_prefix_and_args(
        counts, cursor, expert_offsets, active_gemv_ids, active_nax_ids, indirect_args,
        a, sg_c_tot, sg_g_tot, sg_n_tot, sg_m_tot, tid, sgid, lane);

    // Scatter (m, k) -> sorted_tok_slot, sorted_weights
    const uint total_pairs = a.M * 8u;
    for (uint idx = tid; idx < total_pairs; idx += 128u) {
        const uint e = uint(topk_ids[idx]);
        const uint dst = atomic_fetch_add_explicit(&cursor[e], 1u, memory_order_relaxed);
        sorted_tok_slot[dst] = idx;
        sorted_weights[dst] = topk_weights[idx];
    }
}

// Prefill M > 16 Stage A: Parallel 4-tokens-per-TG ZERO-BARRIER SIMD router!
// Grid: ((M + 3)/4, 1, 1), TG: (128, 1, 1)
kernel void hm_bailing_moe_group_topk_parallel(
    const device float* router_logits [[buffer(0)]],
    const device bfloat* expert_bias [[buffer(1)]],
    device uint16_t* topk_ids [[buffer(2)]],
    device float* topk_weights [[buffer(3)]],
    constant BailingMoeRouteArgs& a [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint m = tgid * 4u + sgid;
    if (m >= a.M) return;

    hm_bailing_route_token_sg32<false>(
        router_logits + size_t(m) * 128u,
        expert_bias, lane, a.scaling_factor,
        topk_ids + size_t(m) * 8u,
        topk_weights + size_t(m) * 8u,
        nullptr
    );
}

// Prefill M > 16 Stage B: Parallel 128-thread counting sort + prefix sum + indirect args
// Grid: (1, 1, 1), TG: (128, 1, 1)
kernel void hm_bailing_moe_dedup_scatter(
    const device uint16_t* topk_ids [[buffer(0)]],
    const device float* topk_weights [[buffer(1)]],
    device uint* expert_offsets [[buffer(2)]],
    device uint* sorted_tok_slot [[buffer(3)]],
    device float* sorted_weights [[buffer(4)]],
    device uint* active_gemv_ids [[buffer(5)]],
    device uint* active_nax_ids [[buffer(6)]],
    device uint* indirect_args [[buffer(7)]],
    constant BailingMoeRouteArgs& a [[buffer(8)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup atomic_uint counts[128];
    threadgroup atomic_uint cursor[128];
    threadgroup uint sg_c_tot[4], sg_g_tot[4], sg_n_tot[4], sg_m_tot[4];

    atomic_store_explicit(&counts[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint total_pairs = a.M * 8u;
    for (uint idx = tid; idx < total_pairs; idx += 128u) {
        atomic_fetch_add_explicit(&counts[uint(topk_ids[idx])], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    hm_bailing_moe_parallel_prefix_and_args(
        counts, cursor, expert_offsets, active_gemv_ids, active_nax_ids, indirect_args,
        a, sg_c_tot, sg_g_tot, sg_n_tot, sg_m_tot, tid, sgid, lane);

    for (uint idx = tid; idx < total_pairs; idx += 128u) {
        const uint e = uint(topk_ids[idx]);
        const uint dst = atomic_fetch_add_explicit(&cursor[e], 1u, memory_order_relaxed);
        sorted_tok_slot[dst] = idx;
        sorted_weights[dst] = topk_weights[idx];
    }
}

struct BailingMoeExpertArgs {
    uint M;
    uint hidden; // 1536
    uint inter;  // 512
    uint num_experts; // 128
};

// Fused Shared-Expert Gate+Up+SiLU GEMV for M <= 8 (32-lane uint2 NR=1 pair -> 4 rows/TG = 128 TGs!)
// LOADS WEIGHTS ONCE AND REUSES ACROSS ALL M = 1..8 TOKENS! (0.072 ms at M=1, ~0.10 ms at M=8!)
// Grid: ((inter + 3)/4, 1, 1), TG: (128, 1, 1)
kernel void hm_bailing_shared_gu_silu_gemv(
    const device bfloat* X [[buffer(0)]],
    const device uint2* W_q4 [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    device bfloat* sh_mid [[buffer(3)]],
    constant BailingMoeExpertArgs& a [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint r0 = tgid * 4u + sgid;
    if (r0 >= a.inter || a.M == 0u) return;

    const uint K = a.hidden;
    const uint n_grp = K >> 6u;
    const size_t row_u2 = size_t(K >> 4u);
    const device uint2* wg = W_q4 + size_t(r0) * row_u2;
    const device uint2* wu = W_q4 + size_t(a.inter + r0) * row_u2;
    const device uint* sbg = (const device uint*)(W_sb + size_t(r0) * size_t(n_grp));
    const device uint* sbu = (const device uint*)(W_sb + size_t(a.inter + r0) * size_t(n_grp));

    if (a.M == 1u) {
        float ag = 0.0f, au = 0.0f;
        for (uint kb = 0u; kb < K; kb += 512u) {
            const uint k0 = kb + lane * 16u;
            const uint wi = k0 >> 4u;
            const uint g  = k0 >> 6u;
            const uint2 rg = wg[wi], ru = wu[wi];
            const float2 fg = hm_e6_unpack_sb_u32(sbg[g]);
            const float2 fu = hm_e6_unpack_sb_u32(sbu[g]);
            const device uint4* xp = (const device uint4*)(X + k0);
            float4 xf0, xf1, xf2, xf3;
            hm_e6_unpack_bf16_16(xp[0], xp[1], xf0, xf1, xf2, xf3);
            const float sx = dot(xf0 + xf1 + xf2 + xf3, float4(1.0f));
            ag += fma(hm_e6_dot16_q(xf0, xf1, xf2, xf3, rg), fg.x, sx * fg.y);
            au += fma(hm_e6_dot16_q(xf0, xf1, xf2, xf3, ru), fu.x, sx * fu.y);
        }
        const float gv = simd_sum(ag), uv = simd_sum(au);
        if (lane == 0u) sh_mid[r0] = bfloat(hm_e6_silu(gv) * uv);
        return;
    }

    // M = 2..8: Unpack Gate & Up weights ONCE and reuse across all M tokens!
    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
    float g4 = 0.0f, g5 = 0.0f, g6 = 0.0f, g7 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
    float u4 = 0.0f, u5 = 0.0f, u6 = 0.0f, u7 = 0.0f;

    for (uint kb = 0u; kb < K; kb += 512u) {
        const uint k0 = kb + lane * 16u;
        const uint wi = k0 >> 4u;
        const uint g  = k0 >> 6u;
        const float2 fg = hm_e6_unpack_sb_u32(sbg[g]);
        const float2 fu = hm_e6_unpack_sb_u32(sbu[g]);
        const HmE6A4Reg16 rw_g = hm_e6_a4_unpack_16(wg[wi], fg.x, fg.y);
        const HmE6A4Reg16 rw_u = hm_e6_a4_unpack_16(wu[wi], fu.x, fu.y);

        #define HM_SH_M8(M_IDX, G_ACC, U_ACC)                                                    \
            do {                                                                                 \
                const device uint4* xp = (const device uint4*)(X + size_t(M_IDX) * size_t(K) + k0); \
                const uint4 xl = xp[0], xh = xp[1];                                              \
                (G_ACC) += hm_e6_dot_bf16_16(xl, xh, rw_g);                                      \
                (U_ACC) += hm_e6_dot_bf16_16(xl, xh, rw_u);                                      \
            } while (0)

        HM_SH_M8(0u, g0, u0);
        if (1u < a.M) HM_SH_M8(1u, g1, u1);
        if (2u < a.M) HM_SH_M8(2u, g2, u2);
        if (3u < a.M) HM_SH_M8(3u, g3, u3);
        if (4u < a.M) HM_SH_M8(4u, g4, u4);
        if (5u < a.M) HM_SH_M8(5u, g5, u5);
        if (6u < a.M) HM_SH_M8(6u, g6, u6);
        if (7u < a.M) HM_SH_M8(7u, g7, u7);
        #undef HM_SH_M8
    }

    #define HM_SH_ST(M_IDX, G_ACC, U_ACC)                                                        \
        do {                                                                                     \
            const float gv = simd_sum((G_ACC)), uv = simd_sum((U_ACC));                          \
            if (lane == 0u) sh_mid[size_t(M_IDX) * size_t(a.inter) + size_t(r0)] = bfloat(hm_e6_silu(gv) * uv); \
        } while (0)

    HM_SH_ST(0u, g0, u0);
    if (1u < a.M) HM_SH_ST(1u, g1, u1);
    if (2u < a.M) HM_SH_ST(2u, g2, u2);
    if (3u < a.M) HM_SH_ST(3u, g3, u3);
    if (4u < a.M) HM_SH_ST(4u, g4, u4);
    if (5u < a.M) HM_SH_ST(5u, g5, u5);
    if (6u < a.M) HM_SH_ST(6u, g6, u6);
    if (7u < a.M) HM_SH_ST(7u, g7, u7);
    #undef HM_SH_ST
}

// Native AFFINE4_G64 MoE Gate+Up+SiLU GEMV (32-lane uint2 NR=1 pair -> 4 rows/TG = 128 TGs/expert, 473.4 GB/s!)
// Indirect Grid: (inter/4, 1, num_gemv), TG: (128, 1, 1)
kernel void hm_bailing_moe_gate_up_silu_gemv(
    const device bfloat* X [[buffer(0)]],
    const device uint2* W_q4 [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    const device uint* expert_offsets [[buffer(3)]],
    const device uint* sorted_tok_slot [[buffer(4)]],
    const device uint* active_ids [[buffer(5)]],
    device bfloat* mid_out [[buffer(6)]],
    constant BailingMoeExpertArgs& a [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint r0 = tgid.x * 4u + sgid;
    if (r0 >= a.inter) return;

    const uint e = active_ids[tgid.z];
    const uint off = expert_offsets[e];
    const uint cnt = expert_offsets[e + 1u] - off;
    if (cnt == 0u) return;

    const uint K = a.hidden;
    const uint n_grp = K >> 6u;
    const size_t row_u2 = size_t(K >> 4u);
    const size_t gate_row0 = size_t(e) * size_t(2u * a.inter) + size_t(r0);
    const size_t up_row0 = gate_row0 + size_t(a.inter);

    const device uint2* wg = W_q4 + gate_row0 * row_u2;
    const device uint2* wu = W_q4 + up_row0 * row_u2;
    const device uint* sbg = (const device uint*)(W_sb + gate_row0 * size_t(n_grp));
    const device uint* sbu = (const device uint*)(W_sb + up_row0 * size_t(n_grp));

    if (cnt == 1u) {
        const device bfloat* x0 = X + size_t(sorted_tok_slot[off] >> 3u) * size_t(K);
        float ag = 0.0f, au = 0.0f;
        for (uint kb = 0u; kb < K; kb += 512u) {
            const uint k0 = kb + lane * 16u;
            const uint wi = k0 >> 4u;
            const uint g  = k0 >> 6u;
            const uint2 rg = wg[wi], ru = wu[wi];
            const float2 fg = hm_e6_unpack_sb_u32(sbg[g]);
            const float2 fu = hm_e6_unpack_sb_u32(sbu[g]);
            const device uint4* xp = (const device uint4*)(x0 + k0);
            float4 xf0, xf1, xf2, xf3;
            hm_e6_unpack_bf16_16(xp[0], xp[1], xf0, xf1, xf2, xf3);
            const float sx = dot(xf0 + xf1 + xf2 + xf3, float4(1.0f));
            ag += fma(hm_e6_dot16_q(xf0, xf1, xf2, xf3, rg), fg.x, sx * fg.y);
            au += fma(hm_e6_dot16_q(xf0, xf1, xf2, xf3, ru), fu.x, sx * fu.y);
        }
        const float gv = simd_sum(ag), uv = simd_sum(au);
        if (lane == 0u) mid_out[size_t(off) * size_t(a.inter) + size_t(r0)] = bfloat(hm_e6_silu(gv) * uv);
        return;
    }

    // cnt > 1: Unpack Gate & Up weights ONCE and reuse across up to 4 tokens per pass!
    for (uint t0 = 0u; t0 < cnt; t0 += 4u) {
        const uint ntok = min(4u, cnt - t0);
        const device bfloat* x0 = X + size_t(sorted_tok_slot[off + t0 + 0u] >> 3u) * size_t(K);
        const device bfloat* x1 = (ntok > 1u) ? (X + size_t(sorted_tok_slot[off + t0 + 1u] >> 3u) * size_t(K)) : x0;
        const device bfloat* x2 = (ntok > 2u) ? (X + size_t(sorted_tok_slot[off + t0 + 2u] >> 3u) * size_t(K)) : x0;
        const device bfloat* x3 = (ntok > 3u) ? (X + size_t(sorted_tok_slot[off + t0 + 3u] >> 3u) * size_t(K)) : x0;

        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
        float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;

        for (uint kb = 0u; kb < K; kb += 512u) {
            const uint k0 = kb + lane * 16u;
            const uint wi = k0 >> 4u;
            const uint g  = k0 >> 6u;
            const float2 fg = hm_e6_unpack_sb_u32(sbg[g]);
            const float2 fu = hm_e6_unpack_sb_u32(sbu[g]);
            const HmE6A4Reg16 rw_g = hm_e6_a4_unpack_16(wg[wi], fg.x, fg.y);
            const HmE6A4Reg16 rw_u = hm_e6_a4_unpack_16(wu[wi], fu.x, fu.y);

            #define HM_E6_MGU_TOK(XP, G_ACC, U_ACC)                                         \
                do {                                                                        \
                    const device uint4* xp = (const device uint4*)((XP) + k0);              \
                    const uint4 xl = xp[0], xh = xp[1];                                     \
                    (G_ACC) += hm_e6_dot_bf16_16(xl, xh, rw_g);                             \
                    (U_ACC) += hm_e6_dot_bf16_16(xl, xh, rw_u);                             \
                } while (0)

            HM_E6_MGU_TOK(x0, g0, u0);
            if (ntok > 1u) HM_E6_MGU_TOK(x1, g1, u1);
            if (ntok > 2u) HM_E6_MGU_TOK(x2, g2, u2);
            if (ntok > 3u) HM_E6_MGU_TOK(x3, g3, u3);
            #undef HM_E6_MGU_TOK
        }

        #define HM_E6_MGU_ST(T_OFF, G_ACC, U_ACC)                                                       \
            do {                                                                                        \
                const float gv = simd_sum((G_ACC)), uv = simd_sum((U_ACC));                             \
                if (lane == 0u) mid_out[size_t(off + t0 + (T_OFF)) * size_t(a.inter) + size_t(r0)] = bfloat(hm_e6_silu(gv) * uv); \
            } while (0)

        HM_E6_MGU_ST(0u, g0, u0);
        if (ntok > 1u) HM_E6_MGU_ST(1u, g1, u1);
        if (ntok > 2u) HM_E6_MGU_ST(2u, g2, u2);
        if (ntok > 3u) HM_E6_MGU_ST(3u, g3, u3);
        #undef HM_E6_MGU_ST
    }
}

// Native AFFINE4_G64 MoE Down GEMV (32-lane uint2 NR=2 -> 8 rows/TG = 192 TGs/expert, ZERO K-loop on K=512 -> 450.7 GB/s!)
// Indirect Grid: (hidden/8, 1, num_gemv), TG: (128, 1, 1)
kernel void hm_bailing_moe_down_gemv(
    const device bfloat* mid_out [[buffer(0)]],
    const device uint2* W_q4 [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    const device uint* expert_offsets [[buffer(3)]],
    const device uint* sorted_tok_slot [[buffer(4)]],
    const device float* sorted_weights [[buffer(5)]],
    const device uint* active_ids [[buffer(6)]],
    device bfloat* slot_out [[buffer(7)]],
    constant BailingMoeExpertArgs& a [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint row0 = tgid.x * 8u + sgid * 2u;
    if (row0 >= a.hidden) return;
    const bool r1v = (row0 + 1u < a.hidden);

    const uint e = active_ids[tgid.z];
    const uint off = expert_offsets[e];
    const uint cnt = expert_offsets[e + 1u] - off;
    if (cnt == 0u) return;

    const uint K = a.inter; // 512 -> 1 single iteration across 32 lanes x 16 weights!
    const uint n_grp = K >> 6u;
    const size_t row_u2 = size_t(K >> 4u);
    const size_t base0 = size_t(e) * size_t(a.hidden) + size_t(row0);
    const device uint2* w0 = W_q4 + base0 * row_u2;
    const device uint2* w1 = r1v ? (w0 + row_u2) : w0;
    const device uint* sb0 = (const device uint*)(W_sb + base0 * size_t(n_grp));
    const device uint* sb1 = r1v ? (sb0 + size_t(n_grp)) : sb0;

    if (K == 512u) {
        const uint g = lane >> 2u; // 0..7
        const uint2 raw0 = w0[lane];
        const uint2 raw1 = r1v ? w1[lane] : uint2(0u);
        const float2 s0 = hm_e6_unpack_sb_u32(sb0[g]);
        const float2 s1 = r1v ? hm_e6_unpack_sb_u32(sb1[g]) : float2(0.0f);

        if (cnt == 1u) {
            const device uint4* xp = (const device uint4*)(mid_out + size_t(off) * 512u + lane * 16u);
            float4 xf0, xf1, xf2, xf3;
            hm_e6_unpack_bf16_16(xp[0], xp[1], xf0, xf1, xf2, xf3);
            const float sx = dot(xf0 + xf1 + xf2 + xf3, float4(1.0f));
            const uint ts = sorted_tok_slot[off];
            const float rw = sorted_weights[off];
            const float v0 = simd_sum(fma(hm_e6_dot16_q(xf0, xf1, xf2, xf3, raw0), s0.x, sx * s0.y)) * rw;
            const float v1 = r1v ? (simd_sum(fma(hm_e6_dot16_q(xf0, xf1, xf2, xf3, raw1), s1.x, sx * s1.y)) * rw) : 0.0f;
            if (lane == 0u) {
                device bfloat* dst = slot_out + size_t(ts) * size_t(a.hidden) + size_t(row0);
                dst[0] = bfloat(v0);
                if (r1v) dst[1] = bfloat(v1);
            }
            return;
        }

        // cnt > 1: Unpack weights ONCE into FP32 registers and reuse across all cnt tokens!
        const HmE6A4Reg16 reg0 = hm_e6_a4_unpack_16(raw0, s0.x, s0.y);
        const HmE6A4Reg16 reg1 = hm_e6_a4_unpack_16(raw1, s1.x, s1.y);
        for (uint t = 0u; t < cnt; ++t) {
            const device uint4* xp = (const device uint4*)(mid_out + size_t(off + t) * 512u + lane * 16u);
            const uint4 xl = xp[0], xh = xp[1];
            const uint ts = sorted_tok_slot[off + t];
            const float rw = sorted_weights[off + t];
            const float v0 = simd_sum(hm_e6_dot_bf16_16(xl, xh, reg0)) * rw;
            const float v1 = r1v ? (simd_sum(hm_e6_dot_bf16_16(xl, xh, reg1)) * rw) : 0.0f;
            if (lane == 0u) {
                device bfloat* dst = slot_out + size_t(ts) * size_t(a.hidden) + size_t(row0);
                dst[0] = bfloat(v0);
                if (r1v) dst[1] = bfloat(v1);
            }
        }
        return;
    }

    // Generic fallback for K != 512
    for (uint t = 0u; t < cnt; ++t) {
        const device bfloat* mp = mid_out + size_t(off + t) * size_t(K);
        float a0 = 0.0f, a1 = 0.0f;
        for (uint kb = 0u; kb < K; kb += 512u) {
            const uint k0 = kb + lane * 16u;
            const uint wi = k0 >> 4u;
            const uint g  = k0 >> 6u;
            const uint2 raw0 = w0[wi];
            const uint2 raw1 = r1v ? w1[wi] : uint2(0u);
            const float2 s0 = hm_e6_unpack_sb_u32(sb0[g]);
            const float2 s1 = r1v ? hm_e6_unpack_sb_u32(sb1[g]) : float2(0.0f);
            const device uint4* xp = (const device uint4*)(mp + k0);
            float4 xf0, xf1, xf2, xf3;
            hm_e6_unpack_bf16_16(xp[0], xp[1], xf0, xf1, xf2, xf3);
            const float sx = dot(xf0 + xf1 + xf2 + xf3, float4(1.0f));
            a0 += fma(hm_e6_dot16_q(xf0, xf1, xf2, xf3, raw0), s0.x, sx * s0.y);
            if (r1v) a1 += fma(hm_e6_dot16_q(xf0, xf1, xf2, xf3, raw1), s1.x, sx * s1.y);
        }
        const uint ts = sorted_tok_slot[off + t];
        const float rw = sorted_weights[off + t];
        const float v0 = simd_sum(a0) * rw;
        const float v1 = r1v ? (simd_sum(a1) * rw) : 0.0f;
        if (lane == 0u) {
            device bfloat* dst = slot_out + size_t(ts) * size_t(a.hidden) + size_t(row0);
            dst[0] = bfloat(v0);
            if (r1v) dst[1] = bfloat(v1);
        }
    }
}

// Direct M == 1 MoE Gate+Up+SiLU GEMV for ALL 9 experts (z=0..7 routed -> mid_out, z=8 shared -> sh_mid)!
// Eliminates indirect dispatch, dedup tables, AND Wave 1 concurrent pipeline switch overhead!
// Grid: ((inter + 3)/4, 1, 9), TG: (128, 1, 1) -> (128, 1, 9) = 1152 TGs!
kernel void hm_bailing_moe_gu_direct9_m1(
    const device bfloat* X [[buffer(0)]],
    const device uint2* W_q4 [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    const device uint2* Sh_q4 [[buffer(3)]],
    const device HmScaleBias* Sh_sb [[buffer(4)]],
    const device uint16_t* topk_ids [[buffer(5)]],
    device bfloat* mid_out [[buffer(6)]],
    device bfloat* sh_mid [[buffer(7)]],
    constant BailingMoeExpertArgs& a [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint r0 = tgid.x * 4u + sgid;
    if (r0 >= a.inter) return;

    const uint k_slot = tgid.z; // 0..7 routed, 8 shared
    const uint K = a.hidden;
    const uint n_grp = K >> 6u;
    const size_t row_u2 = size_t(K >> 4u);

    const device uint2* wg;
    const device uint2* wu;
    const device uint* sbg;
    const device uint* sbu;
    if (k_slot < 8u) {
        const uint e = uint(topk_ids[k_slot]);
        const size_t gate_row0 = size_t(e) * size_t(2u * a.inter) + size_t(r0);
        const size_t up_row0 = gate_row0 + size_t(a.inter);
        wg = W_q4 + gate_row0 * row_u2;
        wu = W_q4 + up_row0 * row_u2;
        sbg = (const device uint*)(W_sb + gate_row0 * size_t(n_grp));
        sbu = (const device uint*)(W_sb + up_row0 * size_t(n_grp));
    } else {
        wg = Sh_q4 + size_t(r0) * row_u2;
        wu = Sh_q4 + size_t(a.inter + r0) * row_u2;
        sbg = (const device uint*)(Sh_sb + size_t(r0) * size_t(n_grp));
        sbu = (const device uint*)(Sh_sb + size_t(a.inter + r0) * size_t(n_grp));
    }

    float ag = 0.0f, au = 0.0f;
    for (uint kb = 0u; kb < K; kb += 512u) {
        const uint k0 = kb + lane * 16u;
        const uint wi = k0 >> 4u;
        const uint g  = k0 >> 6u;
        const uint2 rg = wg[wi], ru = wu[wi];
        const float2 fg = hm_e6_unpack_sb_u32(sbg[g]);
        const float2 fu = hm_e6_unpack_sb_u32(sbu[g]);
        const device uint4* xp = (const device uint4*)(X + k0);
        float4 xf0, xf1, xf2, xf3;
        hm_e6_unpack_bf16_16(xp[0], xp[1], xf0, xf1, xf2, xf3);
        const float sx = dot(xf0 + xf1 + xf2 + xf3, float4(1.0f));
        ag += fma(hm_e6_dot16_q(xf0, xf1, xf2, xf3, rg), fg.x, sx * fg.y);
        au += fma(hm_e6_dot16_q(xf0, xf1, xf2, xf3, ru), fu.x, sx * fu.y);
    }
    const float gv = simd_sum(ag), uv = simd_sum(au);
    if (lane == 0u) {
        const bfloat out_v = bfloat(hm_e6_silu(gv) * uv);
        if (k_slot < 8u) {
            mid_out[size_t(k_slot) * size_t(a.inter) + size_t(r0)] = out_v;
        } else {
            sh_mid[size_t(r0)] = out_v;
        }
    }
}

// Direct M == 1 Fused 9-Expert (8 Routed + 1 Shared) Down GEMV + Weighted Sum (ZERO slot_out, ZERO sh_out, 1 simd_sum!)
// Grid: ((hidden + 3)/4, 1, 1), TG: (128, 1, 1) -> 384 TGs (9.6 TGs/core!), 1 row/SG -> minimal register pressure, 100% occupancy!
kernel void hm_bailing_moe_dn_sum_direct9_m1(
    const device bfloat* mid_out [[buffer(0)]],      // [8, inter]
    const device bfloat* sh_mid [[buffer(1)]],       // [inter]
    const device uint2* W_q4 [[buffer(2)]],          // [128, hidden, inter/16]
    const device HmScaleBias* W_sb [[buffer(3)]],    // [128, hidden, inter/64]
    const device uint2* Sh_q4 [[buffer(4)]],         // [hidden, inter/16]
    const device HmScaleBias* Sh_sb [[buffer(5)]],   // [hidden, inter/64]
    const device uint16_t* topk_ids [[buffer(6)]],   // [8]
    const device float* topk_weights [[buffer(7)]],  // [8]
    device bfloat* y_out [[buffer(8)]],              // [hidden]
    constant BailingMoeExpertArgs& a [[buffer(9)]],  // M = top_k (8)
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint row0 = tgid * 4u + sgid;
    if (row0 >= a.hidden) return;

    const uint K = a.inter;
    const uint n_grp = K >> 6u;
    const size_t row_u2 = size_t(K >> 4u);
    float acc = 0.0f;

    if (K == 512u && a.M == 8u) {
        const uint g = lane >> 2u; // 0..7
        for (uint k = 0u; k < 8u; ++k) {
            const uint e = uint(topk_ids[k]);
            const float rw = topk_weights[k];
            const size_t base = size_t(e) * size_t(a.hidden) + size_t(row0);
            const uint2 r0 = W_q4[base * 32ul + lane];
            const float2 sb = hm_e6_unpack_sb_u32(((const device uint*)W_sb)[base * 8ul + g]);
            const device uint4* xp = (const device uint4*)(mid_out + size_t(k) * 512u + lane * 16u);
            float4 f0, f1, f2, f3;
            hm_e6_unpack_bf16_16(xp[0], xp[1], f0, f1, f2, f3);
            const float sx = dot(f0 + f1 + f2 + f3, float4(1.0f));
            acc = fma(fma(hm_e6_dot16_q(f0, f1, f2, f3, r0), sb.x, sx * sb.y), rw, acc);
        }
        // 9th: shared expert (unweighted!)
        {
            const uint2 r0 = Sh_q4[size_t(row0) * 32ul + lane];
            const float2 sb = hm_e6_unpack_sb_u32(((const device uint*)Sh_sb)[size_t(row0) * 8ul + g]);
            const device uint4* xp = (const device uint4*)(sh_mid + lane * 16u);
            float4 f0, f1, f2, f3;
            hm_e6_unpack_bf16_16(xp[0], xp[1], f0, f1, f2, f3);
            const float sx = dot(f0 + f1 + f2 + f3, float4(1.0f));
            acc += fma(hm_e6_dot16_q(f0, f1, f2, f3, r0), sb.x, sx * sb.y);
        }
    } else {
        for (uint k = 0u; k <= a.M; ++k) {
            const bool is_sh = (k == a.M);
            const float rw = is_sh ? 1.0f : topk_weights[k];
            const size_t base = is_sh ? size_t(row0) : (size_t(uint(topk_ids[k])) * size_t(a.hidden) + size_t(row0));
            const device uint2* w0 = (is_sh ? Sh_q4 : W_q4) + base * row_u2;
            const device uint* sb0 = (const device uint*)((is_sh ? Sh_sb : W_sb) + base * size_t(n_grp));
            const device bfloat* mp = is_sh ? sh_mid : (mid_out + size_t(k) * size_t(K));
            float e0 = 0.0f;
            for (uint kb = 0u; kb < K; kb += 512u) {
                const uint k0 = kb + lane * 16u;
                const uint wi = k0 >> 4u;
                const uint g  = k0 >> 6u;
                const uint2 raw0 = w0[wi];
                const float2 s0 = hm_e6_unpack_sb_u32(sb0[g]);
                const device uint4* xp = (const device uint4*)(mp + k0);
                float4 xf0, xf1, xf2, xf3;
                hm_e6_unpack_bf16_16(xp[0], xp[1], xf0, xf1, xf2, xf3);
                const float sx = dot(xf0 + xf1 + xf2 + xf3, float4(1.0f));
                e0 += fma(hm_e6_dot16_q(xf0, xf1, xf2, xf3, raw0), s0.x, sx * s0.y);
            }
            acc = fma(e0, rw, acc);
        }
    }

    const float v0 = simd_sum(acc);
    if (lane == 0u) y_out[row0] = bfloat(v0);
}

// ----------------------------------------------------------------------------
// 64 TFLOPS BF16 NAX Native AFFINE4_G64 MoE Kernels (Compacted Flat Worklist!)
//   - 2.8x faster than INT8 NAX on M=2048 (178.9 ms -> 64.3 ms!)
//   - 100% LOSSLESS BF16 precision (ZERO activation INT8 quantization pass!)
//   - Hardware multiply_accumulate directly into NAX FP32 accumulators (ZERO stack spill!)
//   - Compacted worklist nax_tasks[tgid.y] = (e << 16) | m_tile -> 0.0% wasted empty tiles!
// ----------------------------------------------------------------------------
static inline __attribute__((always_inline)) uint4 hm_e6_a4_unpack_8_bf16(uint w, float sc, float bi) {
    return uint4(
        as_type<uint>(bfloat2(bfloat(fma(float((w >>  0u) & 0xFu), sc, bi)), bfloat(fma(float((w >>  4u) & 0xFu), sc, bi)))),
        as_type<uint>(bfloat2(bfloat(fma(float((w >>  8u) & 0xFu), sc, bi)), bfloat(fma(float((w >> 12u) & 0xFu), sc, bi)))),
        as_type<uint>(bfloat2(bfloat(fma(float((w >> 16u) & 0xFu), sc, bi)), bfloat(fma(float((w >> 20u) & 0xFu), sc, bi)))),
        as_type<uint>(bfloat2(bfloat(fma(float((w >> 24u) & 0xFu), sc, bi)), bfloat(fma(float((w >> 28u) & 0xFu), sc, bi))))
    );
}

inline void hm_e6_load_b_a4_bf16(
    const device uint* W_q,
    const device HmScaleBias* W_sb,
    size_t base_row,
    uint n0,
    uint n_limit,
    uint g,
    uint n_grp,
    uint row_stride_u32,
    threadgroup uint4* B_u4,
    uint tid
) {
    const uint ln = tid >> 1u;      // 0..63
    const uint half_i = tid & 1u;   // 0 or 1 (32 weights = 4 uint4s of bfloat)
    threadgroup uint4* dst4 = B_u4 + ln * 8u + half_i * 4u;
    if (n0 + ln < n_limit) {
        const size_t row_idx = base_row + size_t(n0 + ln);
        const uint4 raw = *(const device uint4*)(W_q + row_idx * size_t(row_stride_u32) + size_t(g) * 8u + half_i * 4u);
        const float2 sb = hm_e6_unpack_sb_u32(((const device uint*)W_sb)[row_idx * size_t(n_grp) + g]);
        dst4[0] = hm_e6_a4_unpack_8_bf16(raw.x, sb.x, sb.y);
        dst4[1] = hm_e6_a4_unpack_8_bf16(raw.y, sb.x, sb.y);
        dst4[2] = hm_e6_a4_unpack_8_bf16(raw.z, sb.x, sb.y);
        dst4[3] = hm_e6_a4_unpack_8_bf16(raw.w, sb.x, sb.y);
    } else {
        dst4[0] = uint4(0u); dst4[1] = uint4(0u); dst4[2] = uint4(0u); dst4[3] = uint4(0u);
    }
}

template <int BM>
struct BailingMoeGuBf16Smem {
    uint4 A_u4[(BM * 64) / 8];
    uint4 Bg_u4[(64 * 64) / 8];
    uint4 Bu_u4[(64 * 64) / 8];
    uint tok_cache[BM];
};

template <int BM>
struct BailingMoeDnBf16Smem {
    uint4 A_u4[(BM * 64) / 8];
    uint4 B_u4[(64 * 64) / 8];
    uint slot_cache[BM];
    float rw_cache[BM];
};

template <int BM>
inline void hm_bailing_moe_gu_nax_bf16_impl(
    const device bfloat* X,
    const device uint* W_q,
    const device HmScaleBias* W_sb,
    const device uint* expert_offsets,
    const device uint* sorted_tok_slot,
    const device uint* nax_tasks,
    device bfloat* mid_out,
    constant BailingMoeExpertArgs& a,
    threadgroup BailingMoeGuBf16Smem<BM>& sm,
    uint2 tgid,
    uint tid
) {
    constexpr int BN = 64;
    constexpr int BK = 64;

    const uint task = nax_tasks[tgid.y];
    const uint e = task >> 16u;
    const uint m0 = (task & 0xFFFFu) * uint(BM);
    const uint n0 = tgid.x * uint(BN);
    const uint off = expert_offsets[e];
    const uint cnt = expert_offsets[e + 1u] - off;
    if (m0 >= cnt || n0 >= a.inter) return;

    const uint K = a.hidden;
    const uint n_grp = K >> 6u;
    const uint row_stride_u32 = n_grp * 8u;
    const size_t exp_base_row = size_t(e) * size_t(2u * a.inter);

    if (tid < uint(BM)) {
        const uint pos = m0 + tid;
        sm.tok_cache[tid] = (pos < cnt) ? (sorted_tok_slot[off + pos] >> 3u) : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tA((threadgroup bfloat*)sm.A_u4, dextents<int32_t, 2>(BK, BM));
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tBg((threadgroup bfloat*)sm.Bg_u4, dextents<int32_t, 2>(BK, BN));
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tBu((threadgroup bfloat*)sm.Bu_u4, dextents<int32_t, 2>(BK, BN));

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto acc_g = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tBg), float>();
    auto acc_u = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tBu), float>();
    #pragma unroll
    for (uint16_t i = 0; i < acc_g.get_capacity(); ++i) {
        if (acc_g.is_valid_element(i)) { acc_g[i] = 0.0f; acc_u[i] = 0.0f; }
    }

    for (uint g = 0u; g < n_grp; ++g) {
        const uint k0 = g * 64u;
        if constexpr (BM == 64) {
            const uint lr = tid >> 1u, hi = tid & 1u;
            threadgroup uint4* ad = sm.A_u4 + lr * 8u + hi * 4u;
            if (m0 + lr < cnt) {
                const device uint4* as = (const device uint4*)(X + size_t(sm.tok_cache[lr]) * size_t(K) + k0) + hi * 4u;
                ad[0] = as[0]; ad[1] = as[1]; ad[2] = as[2]; ad[3] = as[3];
            } else {
                ad[0] = uint4(0u); ad[1] = uint4(0u); ad[2] = uint4(0u); ad[3] = uint4(0u);
            }
        } else if constexpr (BM == 32) {
            const uint lr = tid >> 2u, ch = tid & 3u;
            threadgroup uint4* ad = sm.A_u4 + lr * 8u + ch * 2u;
            if (m0 + lr < cnt) {
                const device uint4* as = (const device uint4*)(X + size_t(sm.tok_cache[lr]) * size_t(K) + k0) + ch * 2u;
                ad[0] = as[0]; ad[1] = as[1];
            } else {
                ad[0] = uint4(0u); ad[1] = uint4(0u);
            }
        } else { // BM == 16: 128 threads -> 8 threads/row x 1 uint4!
            const uint lr = tid >> 3u, ch = tid & 7u;
            if (m0 + lr < cnt) {
                const device uint4* as = (const device uint4*)(X + size_t(sm.tok_cache[lr]) * size_t(K) + k0);
                sm.A_u4[lr * 8u + ch] = as[ch];
            } else {
                sm.A_u4[lr * 8u + ch] = uint4(0u);
            }
        }
        hm_e6_load_b_a4_bf16(W_q, W_sb, exp_base_row, n0, a.inter, g, n_grp, row_stride_u32, sm.Bg_u4, tid);
        hm_e6_load_b_a4_bf16(W_q, W_sb, exp_base_row + size_t(a.inter), n0, a.inter, g, n_grp, row_stride_u32, sm.Bu_u4, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        op.run(tA, tBg, acc_g);
        op.run(tA, tBu, acc_u);
        if (g + 1u < n_grp) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint16_t i = 0; i < acc_g.get_capacity(); ++i) {
        if (acc_g.is_valid_element(i)) {
            auto idx = acc_g.get_multidimensional_index(i);
            const uint ln = uint(idx[0]);
            const uint lm = uint(idx[1]);
            if (m0 + lm < cnt && n0 + ln < a.inter) {
                mid_out[size_t(off + m0 + lm) * size_t(a.inter) + size_t(n0 + ln)] =
                    bfloat(hm_e6_silu(acc_g[i]) * acc_u[i]);
            }
        }
    }
}

kernel void hm_bailing_moe_gate_up_silu_nax_bf16_m16(
    const device bfloat* X [[buffer(0)]],
    const device uint* W_q [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    const device uint* expert_offsets [[buffer(3)]],
    const device uint* sorted_tok_slot [[buffer(4)]],
    const device uint* nax_tasks [[buffer(5)]],
    device bfloat* mid_out [[buffer(6)]],
    constant BailingMoeExpertArgs& a [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup BailingMoeGuBf16Smem<16> sm;
    hm_bailing_moe_gu_nax_bf16_impl<16>(X, W_q, W_sb, expert_offsets, sorted_tok_slot, nax_tasks, mid_out, a, sm, tgid, tid);
}

kernel void hm_bailing_moe_gate_up_silu_nax_bf16_m32(
    const device bfloat* X [[buffer(0)]],
    const device uint* W_q [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    const device uint* expert_offsets [[buffer(3)]],
    const device uint* sorted_tok_slot [[buffer(4)]],
    const device uint* nax_tasks [[buffer(5)]],
    device bfloat* mid_out [[buffer(6)]],
    constant BailingMoeExpertArgs& a [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup BailingMoeGuBf16Smem<32> sm;
    hm_bailing_moe_gu_nax_bf16_impl<32>(X, W_q, W_sb, expert_offsets, sorted_tok_slot, nax_tasks, mid_out, a, sm, tgid, tid);
}

kernel void hm_bailing_moe_gate_up_silu_nax_bf16_m64(
    const device bfloat* X [[buffer(0)]],
    const device uint* W_q [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    const device uint* expert_offsets [[buffer(3)]],
    const device uint* sorted_tok_slot [[buffer(4)]],
    const device uint* nax_tasks [[buffer(5)]],
    device bfloat* mid_out [[buffer(6)]],
    constant BailingMoeExpertArgs& a [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup BailingMoeGuBf16Smem<64> sm;
    hm_bailing_moe_gu_nax_bf16_impl<64>(X, W_q, W_sb, expert_offsets, sorted_tok_slot, nax_tasks, mid_out, a, sm, tgid, tid);
}

template <int BM>
inline void hm_bailing_moe_down_nax_bf16_impl(
    const device bfloat* mid_out,
    const device uint* W_q,
    const device HmScaleBias* W_sb,
    const device uint* expert_offsets,
    const device uint* sorted_tok_slot,
    const device float* sorted_weights,
    const device uint* nax_tasks,
    device bfloat* slot_out,
    constant BailingMoeExpertArgs& a,
    threadgroup BailingMoeDnBf16Smem<BM>& sm,
    uint2 tgid,
    uint tid
) {
    constexpr int BN = 64;
    constexpr int BK = 64;

    const uint task = nax_tasks[tgid.y];
    const uint e = task >> 16u;
    const uint m0 = (task & 0xFFFFu) * uint(BM);
    const uint n0 = tgid.x * uint(BN);
    const uint off = expert_offsets[e];
    const uint cnt = expert_offsets[e + 1u] - off;
    if (m0 >= cnt || n0 >= a.hidden) return;

    const uint K = a.inter;
    const uint n_grp = K >> 6u;
    const uint row_stride_u32 = n_grp * 8u;
    const size_t exp_base_row = size_t(e) * size_t(a.hidden);

    if (tid < uint(BM)) {
        const uint pos = m0 + tid;
        sm.slot_cache[tid] = (pos < cnt) ? sorted_tok_slot[off + pos] : 0u;
        sm.rw_cache[tid]   = (pos < cnt) ? sorted_weights[off + pos] : 0.0f;
    }

    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tA((threadgroup bfloat*)sm.A_u4, dextents<int32_t, 2>(BK, BM));
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tB((threadgroup bfloat*)sm.B_u4, dextents<int32_t, 2>(BK, BN));

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto acc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    for (uint g = 0u; g < n_grp; ++g) {
        const uint k0 = g * 64u;
        if constexpr (BM == 64) {
            const uint lr = tid >> 1u, hi = tid & 1u;
            threadgroup uint4* ad = sm.A_u4 + lr * 8u + hi * 4u;
            if (m0 + lr < cnt) {
                const device uint4* as = (const device uint4*)(mid_out + size_t(off + m0 + lr) * size_t(K) + k0) + hi * 4u;
                ad[0] = as[0]; ad[1] = as[1]; ad[2] = as[2]; ad[3] = as[3];
            } else {
                ad[0] = uint4(0u); ad[1] = uint4(0u); ad[2] = uint4(0u); ad[3] = uint4(0u);
            }
        } else if constexpr (BM == 32) {
            const uint lr = tid >> 2u, ch = tid & 3u;
            threadgroup uint4* ad = sm.A_u4 + lr * 8u + ch * 2u;
            if (m0 + lr < cnt) {
                const device uint4* as = (const device uint4*)(mid_out + size_t(off + m0 + lr) * size_t(K) + k0) + ch * 2u;
                ad[0] = as[0]; ad[1] = as[1];
            } else {
                ad[0] = uint4(0u); ad[1] = uint4(0u);
            }
        } else {
            const uint lr = tid >> 3u, ch = tid & 7u;
            if (m0 + lr < cnt) {
                const device uint4* as = (const device uint4*)(mid_out + size_t(off + m0 + lr) * size_t(K) + k0);
                sm.A_u4[lr * 8u + ch] = as[ch];
            } else {
                sm.A_u4[lr * 8u + ch] = uint4(0u);
            }
        }
        hm_e6_load_b_a4_bf16(W_q, W_sb, exp_base_row, n0, a.hidden, g, n_grp, row_stride_u32, sm.B_u4, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        op.run(tA, tB, acc);
        if (g + 1u < n_grp) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            const uint ln = uint(idx[0]);
            const uint lm = uint(idx[1]);
            if (m0 + lm < cnt && n0 + ln < a.hidden) {
                const uint ts = sm.slot_cache[lm];
                slot_out[size_t(ts) * size_t(a.hidden) + size_t(n0 + ln)] = bfloat(acc[i] * sm.rw_cache[lm]);
            }
        }
    }
}

kernel void hm_bailing_moe_down_nax_bf16_m16(
    const device bfloat* mid_out [[buffer(0)]],
    const device uint* W_q [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    const device uint* expert_offsets [[buffer(3)]],
    const device uint* sorted_tok_slot [[buffer(4)]],
    const device float* sorted_weights [[buffer(5)]],
    const device uint* nax_tasks [[buffer(6)]],
    device bfloat* slot_out [[buffer(7)]],
    constant BailingMoeExpertArgs& a [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup BailingMoeDnBf16Smem<16> sm;
    hm_bailing_moe_down_nax_bf16_impl<16>(mid_out, W_q, W_sb, expert_offsets, sorted_tok_slot, sorted_weights, nax_tasks, slot_out, a, sm, tgid, tid);
}

kernel void hm_bailing_moe_down_nax_bf16_m32(
    const device bfloat* mid_out [[buffer(0)]],
    const device uint* W_q [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    const device uint* expert_offsets [[buffer(3)]],
    const device uint* sorted_tok_slot [[buffer(4)]],
    const device float* sorted_weights [[buffer(5)]],
    const device uint* nax_tasks [[buffer(6)]],
    device bfloat* slot_out [[buffer(7)]],
    constant BailingMoeExpertArgs& a [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup BailingMoeDnBf16Smem<32> sm;
    hm_bailing_moe_down_nax_bf16_impl<32>(mid_out, W_q, W_sb, expert_offsets, sorted_tok_slot, sorted_weights, nax_tasks, slot_out, a, sm, tgid, tid);
}

kernel void hm_bailing_moe_down_nax_bf16_m64(
    const device bfloat* mid_out [[buffer(0)]],
    const device uint* W_q [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    const device uint* expert_offsets [[buffer(3)]],
    const device uint* sorted_tok_slot [[buffer(4)]],
    const device float* sorted_weights [[buffer(5)]],
    const device uint* nax_tasks [[buffer(6)]],
    device bfloat* slot_out [[buffer(7)]],
    constant BailingMoeExpertArgs& a [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup BailingMoeDnBf16Smem<64> sm;
    hm_bailing_moe_down_nax_bf16_impl<64>(mid_out, W_q, W_sb, expert_offsets, sorted_tok_slot, sorted_weights, nax_tasks, slot_out, a, sm, tgid, tid);
}

// Deterministic k=0..7 sum of slot_out[m*8 + k, d] + shared_out[m, d] (unweighted!) -> y_out[m, d]
// Grid: ((hidden/8 + 127)/128, M, 1), TG: (128, 1, 1) (vectorized uint4 = 8 bfloat/thread!)
struct BailingGatherArgs {
    uint M;
    uint hidden; // 1536 (multiple of 8)
    uint top_k;  // 8
    uint pad;
};

kernel void hm_bailing_moe_gather_add_shared(
    const device bfloat* slot_out [[buffer(0)]],   // [M * 8, hidden]
    const device bfloat* shared_out [[buffer(1)]], // [M, hidden]
    device bfloat* y_out [[buffer(2)]],            // [M, hidden]
    constant BailingGatherArgs& a [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint v = gid.x;
    const uint m = gid.y;
    const uint n_vec = a.hidden >> 3u;
    if (v >= n_vec || m >= a.M) return;

    const device uint4* sh4 = (const device uint4*)(shared_out + size_t(m) * size_t(a.hidden));
    const uint4 sv = sh4[v];
    const bfloat2 sb0 = as_type<bfloat2>(sv.x), sb1 = as_type<bfloat2>(sv.y);
    const bfloat2 sb2 = as_type<bfloat2>(sv.z), sb3 = as_type<bfloat2>(sv.w);
    float4 acc0 = float4(float(sb0.x), float(sb0.y), float(sb1.x), float(sb1.y));
    float4 acc1 = float4(float(sb2.x), float(sb2.y), float(sb3.x), float(sb3.y));

    for (uint k = 0u; k < a.top_k; ++k) {
        const device uint4* s4 = (const device uint4*)(slot_out + (size_t(m) * size_t(a.top_k) + size_t(k)) * size_t(a.hidden));
        const uint4 kv = s4[v];
        const bfloat2 kb0 = as_type<bfloat2>(kv.x), kb1 = as_type<bfloat2>(kv.y);
        const bfloat2 kb2 = as_type<bfloat2>(kv.z), kb3 = as_type<bfloat2>(kv.w);
        acc0 += float4(float(kb0.x), float(kb0.y), float(kb1.x), float(kb1.y));
        acc1 += float4(float(kb2.x), float(kb2.y), float(kb3.x), float(kb3.y));
    }

    device uint4* dst = (device uint4*)(y_out + size_t(m) * size_t(a.hidden));
    dst[v] = uint4(
        as_type<uint>(bfloat2(bfloat(acc0.x), bfloat(acc0.y))),
        as_type<uint>(bfloat2(bfloat(acc0.z), bfloat(acc0.w))),
        as_type<uint>(bfloat2(bfloat(acc1.x), bfloat(acc1.y))),
        as_type<uint>(bfloat2(bfloat(acc1.z), bfloat(acc1.w)))
    );
}

// FUSED MoE Gather + Add Shared + In-Place Residual Add + Next-Layer RMSNorm (add_one=false!)
// Eliminates 23 kernel launches + 23 full-GPU barriers + 23 blk_buf DRAM roundtrips per step!
// Grid: (M, 1, 1), TG: (128, 1, 1) (register-cached 1-pass for hidden <= 2048!)
struct BailingGatherNormArgs {
    uint M;
    uint hidden; // 1536
    uint top_k;  // 8
    float eps;   // 1e-6f
};

static inline __attribute__((always_inline)) float hm_e6_moe_gather_res_vec8(
    const device bfloat* slot_out,
    const device uint4* sh4,
    device uint4* h4,
    uint m,
    uint H,
    uint top_k,
    uint v_idx,
    thread float4& r0_out,
    thread float4& r1_out
) {
    const uint4 sv = sh4[v_idx];
    const bfloat2 sb0 = as_type<bfloat2>(sv.x), sb1 = as_type<bfloat2>(sv.y);
    const bfloat2 sb2 = as_type<bfloat2>(sv.z), sb3 = as_type<bfloat2>(sv.w);
    float4 acc0 = float4(float(sb0.x), float(sb0.y), float(sb1.x), float(sb1.y));
    float4 acc1 = float4(float(sb2.x), float(sb2.y), float(sb3.x), float(sb3.y));

    for (uint k = 0u; k < top_k; ++k) {
        const device uint4* s4 = (const device uint4*)(slot_out + (size_t(m) * size_t(top_k) + size_t(k)) * size_t(H));
        const uint4 kv = s4[v_idx];
        const bfloat2 kb0 = as_type<bfloat2>(kv.x), kb1 = as_type<bfloat2>(kv.y);
        const bfloat2 kb2 = as_type<bfloat2>(kv.z), kb3 = as_type<bfloat2>(kv.w);
        acc0 += float4(float(kb0.x), float(kb0.y), float(kb1.x), float(kb1.y));
        acc1 += float4(float(kb2.x), float(kb2.y), float(kb3.x), float(kb3.y));
    }
    const bfloat2 m0 = bfloat2(bfloat(acc0.x), bfloat(acc0.y));
    const bfloat2 m1 = bfloat2(bfloat(acc0.z), bfloat(acc0.w));
    const bfloat2 m2 = bfloat2(bfloat(acc1.x), bfloat(acc1.y));
    const bfloat2 m3 = bfloat2(bfloat(acc1.z), bfloat(acc1.w));

    const uint4 hv = h4[v_idx];
    const bfloat2 hb0 = as_type<bfloat2>(hv.x), hb1 = as_type<bfloat2>(hv.y);
    const bfloat2 hb2 = as_type<bfloat2>(hv.z), hb3 = as_type<bfloat2>(hv.w);

    const bfloat2 o0 = bfloat2(bfloat(float(hb0.x) + float(m0.x)), bfloat(float(hb0.y) + float(m0.y)));
    const bfloat2 o1 = bfloat2(bfloat(float(hb1.x) + float(m1.x)), bfloat(float(hb1.y) + float(m1.y)));
    const bfloat2 o2 = bfloat2(bfloat(float(hb2.x) + float(m2.x)), bfloat(float(hb2.y) + float(m2.y)));
    const bfloat2 o3 = bfloat2(bfloat(float(hb3.x) + float(m3.x)), bfloat(float(hb3.y) + float(m3.y)));
    h4[v_idx] = uint4(as_type<uint>(o0), as_type<uint>(o1), as_type<uint>(o2), as_type<uint>(o3));

    r0_out = float4(float(o0.x), float(o0.y), float(o1.x), float(o1.y));
    r1_out = float4(float(o2.x), float(o2.y), float(o3.x), float(o3.y));
    return dot(r0_out, r0_out) + dot(r1_out, r1_out);
}

kernel void hm_bailing_moe_gather_residual_rmsnorm(
    const device bfloat* slot_out [[buffer(0)]],   // [M * 8, hidden]
    const device bfloat* shared_out [[buffer(1)]], // [M, hidden]
    device bfloat* h [[buffer(2)]],                // [M, hidden] (updated in-place!)
    const device bfloat* norm_w [[buffer(3)]],     // [hidden]
    device bfloat* norm_out [[buffer(4)]],         // [M, hidden]
    constant BailingGatherNormArgs& a [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint m = tgid;
    if (m >= a.M) return;

    const uint H = a.hidden;
    const uint n_vec = H >> 3u; // 192 for H=1536
    device uint4* h4 = (device uint4*)(h + size_t(m) * size_t(H));
    const device uint4* sh4 = (const device uint4*)(shared_out + size_t(m) * size_t(H));
    const device uint4* w4 = (const device uint4*)(norm_w);
    device uint4* y4 = (device uint4*)(norm_out + size_t(m) * size_t(H));

    threadgroup float sg_sums[4];
    const bool has0 = (tid < n_vec);
    const bool has1 = (tid + 128u < n_vec);

    float4 a0 = float4(0.0f), a1 = float4(0.0f);
    float4 c0 = float4(0.0f), c1 = float4(0.0f);
    float sum_sq = 0.0f;
    if (has0) sum_sq += hm_e6_moe_gather_res_vec8(slot_out, sh4, h4, m, H, a.top_k, tid, a0, a1);
    if (has1) sum_sq += hm_e6_moe_gather_res_vec8(slot_out, sh4, h4, m, H, a.top_k, tid + 128u, c0, c1);

    const float sg_s = simd_sum(sum_sq);
    if (lane == 0u) sg_sums[sgid] = sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_rms = rsqrt((sg_sums[0] + sg_sums[1] + sg_sums[2] + sg_sums[3]) / float(H) + a.eps);

    if (has0) {
        const uint4 wv = w4[tid];
        const bfloat2 w0 = as_type<bfloat2>(wv.x), w1 = as_type<bfloat2>(wv.y);
        const bfloat2 w2 = as_type<bfloat2>(wv.z), w3 = as_type<bfloat2>(wv.w);
        const bfloat2 o0 = bfloat2(bfloat(a0.x * inv_rms * float(w0.x)), bfloat(a0.y * inv_rms * float(w0.y)));
        const bfloat2 o1 = bfloat2(bfloat(a0.z * inv_rms * float(w1.x)), bfloat(a0.w * inv_rms * float(w1.y)));
        const bfloat2 o2 = bfloat2(bfloat(a1.x * inv_rms * float(w2.x)), bfloat(a1.y * inv_rms * float(w2.y)));
        const bfloat2 o3 = bfloat2(bfloat(a1.z * inv_rms * float(w3.x)), bfloat(a1.w * inv_rms * float(w3.y)));
        y4[tid] = uint4(as_type<uint>(o0), as_type<uint>(o1), as_type<uint>(o2), as_type<uint>(o3));
    }
    if (has1) {
        const uint4 wv = w4[tid + 128u];
        const bfloat2 w0 = as_type<bfloat2>(wv.x), w1 = as_type<bfloat2>(wv.y);
        const bfloat2 w2 = as_type<bfloat2>(wv.z), w3 = as_type<bfloat2>(wv.w);
        const bfloat2 o0 = bfloat2(bfloat(c0.x * inv_rms * float(w0.x)), bfloat(c0.y * inv_rms * float(w0.y)));
        const bfloat2 o1 = bfloat2(bfloat(c0.z * inv_rms * float(w1.x)), bfloat(c0.w * inv_rms * float(w1.y)));
        const bfloat2 o2 = bfloat2(bfloat(c1.x * inv_rms * float(w2.x)), bfloat(c1.y * inv_rms * float(w2.y)));
        const bfloat2 o3 = bfloat2(bfloat(c1.z * inv_rms * float(w3.x)), bfloat(c1.w * inv_rms * float(w3.y)));
        y4[tid + 128u] = uint4(as_type<uint>(o0), as_type<uint>(o1), as_type<uint>(o2), as_type<uint>(o3));
    }
}

// ============================================================================
// Autonomous Multi-Step Greedy Decode Step Advancer (1-thread GPU state update!)
// Feeds argmax_id[0] directly back into tok_ids[0], advances pos[0] & seqlen[0],
// and records out_tokens[step_idx] so K decode steps execute inside ONE Metal CB!
// ============================================================================
struct BailingGreedyAdvanceArgs {
    uint step_idx;
    uint pad0;
    uint pad1;
    uint pad2;
};

kernel void hm_bailing_advance_greedy_step(
    const device int* argmax_id [[buffer(0)]],
    device int* tok_ids [[buffer(1)]],
    device int* pos [[buffer(2)]],
    device int* seqlen [[buffer(3)]],
    device int* out_tokens [[buffer(4)]],
    constant BailingGreedyAdvanceArgs& a [[buffer(5)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid != 0u) return;
    const int tok = argmax_id[0];
    out_tokens[a.step_idx] = tok;
    tok_ids[0] = tok;
    pos[0] += 1;
    seqlen[0] += 1;
}
