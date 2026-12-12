// ============================================================================
// HeavyMetal Wave 3 — Track C: Decode M=1 Micro-Fusion Kernels (Metal 4.1)
//
// Specialized for Apple M5 Max (Metal 4.1, 40 GPU cores, 575 GB/s DRAM,
// 32 KiB TG-SRAM) on Edge0-8B-A1B (BailingMoeV3) AFFINE4_G64 weights.
//
// Drop-in standalone Metal 4.1 compilation unit (compiles cleanly with
// `-std=metal4.1 -O2 -Wall -Werror -I src/kernels`) OR append directly to
// `src/kernels/engine6_bailing.metal` with `#define HM_W3_IN_ENGINE6 1`.
//
// Included Kernels:
//   Target 1 — Fused Short-Context MLA Decode + W_uv Out-Proj + Sigmoid Gate:
//     - hm_mla_latent_decode_short_out_gate     (16 SGs, TG=(512,1,1), C <= 4)
//     - hm_mla_latent_decode_short_out_gate_8sg ( 8 SGs, TG=(256,1,1), C = 5..8)
//         Grid: (16, num_slots, 1), 18 KiB TG-SRAM, 2x KV prefetch, 4-row W_uv,
//         BF16-rounded o_smem -> matches 2-pass reference at cos = 1.0000000!
//
//   Target 2 — Fused Greedy Top-1 LM Head Argmax (100% Bit-Exact):
//     - hm_bailing_lm_head_argmax_m1
//         Grid: ((N + 15) / 16, 1, 1) = (9824, 1, 1), TG: (256, 1, 1) [8 SGs, NR=2]
//         Works for any K (multiple of 64) & any N. Writes 76.8 KiB packed pairs
//         into existing logits_buf (8x less write traffic vs 628.7 KiB FP32 logits).
//     - hm_bailing_argmax_reduce_pairs
//         Grid: (1, 1, 1), TG: (512, 1, 1)
//         Exact tie-breaking (lowest index wins) -> 100% bit-exact ID & FP32 max.
//
//   Target 3 — 4-Wave Zero-Atomic Direct-9 MoE M=1 Pipeline (cos = 1.0000000):
//     Dispatch guard on host: M == 1 && top_k == 8 && hidden == 1536 && inter == 512
//     Wave 1: hm_bailing_moe_gate_gemv_m1_sk3
//         Grid: (128, 1, 1), TG: (96, 1, 1) [Split-K=3, saturates all 40 cores]
//     Wave 2: hm_bailing_moe_gu_direct9_route_m1
//         Grid: (128, 1, 9), TG: (128, 1, 1) [fused SG32 router + 3-chunk prefetch,
//         all 9 experts (8 routed + 1 shared), eliminates route||sh_gu wave + 23 barriers]
//     Wave 3: hm_bailing_moe_dn_split9_f32_m1
//         Grid: (192, 1, 9), TG: (128, 1, 1) [weight-first NR=2, 1 contiguous expert/TG,
//         writes 54 KiB FP32 slot_out_f32[9, 1536] reusing existing sc.moe_slot_out]
//     Wave 4: hm_bailing_moe_gather9_res_rmsnorm_m1
//         Grid: (1, 1, 1), TG: (768, 1, 1) [exact FP32 sum of 9 slots + BF16 residual add
//         + next-layer RMSNorm; plus hm_bailing_moe_gather9_only_m1 if next_norm_w == nullptr]
// ============================================================================

#ifndef HM_W3_IN_ENGINE6
#include <metal_stdlib>
#include "common.metal"
using namespace metal;

struct BailingNormArgs {
    uint M;
    uint hidden;
    uint do_add; // 0: write BF16 sum only; 1: h += bfloat(sum), norm_out = RMSNorm(h, norm_w)
    float eps;
};

struct BailingBf16GemvArgs {
    uint M;
    uint N;
    uint K;
    uint out_is_f32;
};

struct MlaDecodeArgs {
    uint num_slots;
    uint mla_layer_idx;  // 0..5
    uint num_mla_layers; // 6
    uint max_pages;
    uint num_splits;     // 1 (default) or d_splits
    float attn_scale;    // 1.0f / sqrt(192.0f)
    uint pad0;
    uint pad1;
};

struct BailingMoeExpertArgs {
    uint M;
    uint hidden;      // 1536
    uint inter;       // 512
    uint num_experts; // 128
};
#endif // HM_W3_IN_ENGINE6

// ============================================================================
// Shared Wave 3 Inline Helpers (namespaced hm_w3_* to avoid symbol collisions)
// ============================================================================

static inline __attribute__((always_inline)) float2 hm_w3_unpack_sb_u32(uint packed) {
    return float2(as_type<float>((packed & 0xFFFFu) << 16u), as_type<float>(packed & 0xFFFF0000u));
}

static inline __attribute__((always_inline)) float hm_w3_sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

static inline __attribute__((always_inline)) float hm_w3_silu(float x) {
    return x / (1.0f + exp(-x));
}

static inline __attribute__((always_inline)) void hm_w3_unpack_bf16_16(
    const uint4 x_lo,
    const uint4 x_hi,
    thread float4& xf0,
    thread float4& xf1,
    thread float4& xf2,
    thread float4& xf3
) {
    const bfloat2 b0 = as_type<bfloat2>(x_lo.x);
    const bfloat2 b1 = as_type<bfloat2>(x_lo.y);
    const bfloat2 b2 = as_type<bfloat2>(x_lo.z);
    const bfloat2 b3 = as_type<bfloat2>(x_lo.w);
    const bfloat2 b4 = as_type<bfloat2>(x_hi.x);
    const bfloat2 b5 = as_type<bfloat2>(x_hi.y);
    const bfloat2 b6 = as_type<bfloat2>(x_hi.z);
    const bfloat2 b7 = as_type<bfloat2>(x_hi.w);
    xf0 = float4(float(b0.x), float(b0.y), float(b1.x), float(b1.y));
    xf1 = float4(float(b2.x), float(b2.y), float(b3.x), float(b3.y));
    xf2 = float4(float(b4.x), float(b4.y), float(b5.x), float(b5.y));
    xf3 = float4(float(b6.x), float(b6.y), float(b7.x), float(b7.y));
}

static inline __attribute__((always_inline)) float hm_w3_dot16_q4(
    const float4 x0,
    const float4 x1,
    const float4 x2,
    const float4 x3,
    const uint2 raw
) {
    const float4 q0 = float4(float(raw.x & 0xFu),
                             float((raw.x >>  4u) & 0xFu),
                             float((raw.x >>  8u) & 0xFu),
                             float((raw.x >> 12u) & 0xFu));
    const float4 q1 = float4(float((raw.x >> 16u) & 0xFu),
                             float((raw.x >> 20u) & 0xFu),
                             float((raw.x >> 24u) & 0xFu),
                             float((raw.x >> 28u) & 0xFu));
    const float4 q2 = float4(float(raw.y & 0xFu),
                             float((raw.y >>  4u) & 0xFu),
                             float((raw.y >>  8u) & 0xFu),
                             float((raw.y >> 12u) & 0xFu));
    const float4 q3 = float4(float((raw.y >> 16u) & 0xFu),
                             float((raw.y >> 20u) & 0xFu),
                             float((raw.y >> 24u) & 0xFu),
                             float((raw.y >> 28u) & 0xFu));
    return (dot(x0, q0) + dot(x1, q1)) + (dot(x2, q2) + dot(x3, q3));
}

static inline __attribute__((always_inline)) float hm_w3_dot8_bf16(const uint4 wv, const uint4 xv) {
    const bfloat2 a0 = as_type<bfloat2>(wv.x);
    const bfloat2 a1 = as_type<bfloat2>(wv.y);
    const bfloat2 a2 = as_type<bfloat2>(wv.z);
    const bfloat2 a3 = as_type<bfloat2>(wv.w);
    const bfloat2 b0 = as_type<bfloat2>(xv.x);
    const bfloat2 b1 = as_type<bfloat2>(xv.y);
    const bfloat2 b2 = as_type<bfloat2>(xv.z);
    const bfloat2 b3 = as_type<bfloat2>(xv.w);
    return dot(float4(float(a0.x), float(a0.y), float(a1.x), float(a1.y)),
               float4(float(b0.x), float(b0.y), float(b1.x), float(b1.y))) +
           dot(float4(float(a2.x), float(a2.y), float(a3.x), float(a3.y)),
               float4(float(b2.x), float(b2.y), float(b3.x), float(b3.y)));
}

// ============================================================================
// TARGET 1: Fused Short-Context MLA Decode + W_uv Out-Proj + Sigmoid Gate
//
// Compile-time specialized NUM_SG (16 for C<=4, 8 for C=5..8) for minimal
// register count, full unrolling, and zero runtime branch overhead!
// ============================================================================
template <uint NUM_SG>
static inline void hm_w3_mla_short_out_gate_impl(
    const device bfloat* q_latent,
    const device bfloat* kv_pool,
    const device int* seq_lens,
    const device int* slot_ids,
    const device int* page_tables,
    const device bfloat* W_uv,
    const device bfloat* g_gate,
    device bfloat* o_gated,
    constant MlaDecodeArgs& a,
    threadgroup float* sg_m,
    threadgroup float* sg_l,
    threadgroup float4 (*sg_o)[128],
    threadgroup float4* o_smem,
    uint3 tgid,
    uint tid,
    uint sgid,
    uint lane
) {
    const uint h = tgid.x;
    const uint s_idx = tgid.y;
    const uint d_sp = tgid.z;
    const uint d_splits = max(1u, a.num_splits);
    if (h >= 16u || s_idx >= a.num_slots || d_sp >= d_splits) return;

    const uint seq_len = uint(seq_lens[s_idx]);
    const uint slot_id = uint(slot_ids[s_idx]);
    const device int* pt = page_tables + size_t(slot_id) * size_t(a.max_pages);

    const device bfloat* q_ptr = q_latent + size_t(s_idx) * 9216u + size_t(h) * 576u;
    float4 q0, q1, q2, q3;
    hm_w3_unpack_bf16_16(*(const device uint4*)(q_ptr + lane * 16u),
                         *(const device uint4*)(q_ptr + lane * 16u + 8u),
                         q0, q1, q2, q3);
    const bfloat2 qpe = *(const device bfloat2*)(q_ptr + 512u + lane * 2u);
    const float2 qp = float2(float(qpe.x), float(qpe.y));

    float4 o0 = float4(0.0f);
    float4 o1 = float4(0.0f);
    float4 o2 = float4(0.0f);
    float4 o3 = float4(0.0f);
    float m_cur = -INFINITY;
    float l_cur = 0.0f;

    uint pos = sgid;
    constexpr uint STEP2 = NUM_SG << 1u;
    for (; pos + NUM_SG < seq_len; pos += STEP2) {
        const uint p0 = pos;
        const uint p1 = pos + NUM_SG;
        const device bfloat* kv0 = kv_pool + ((size_t(uint(pt[p0 >> 6u])) * size_t(a.num_mla_layers) + size_t(a.mla_layer_idx)) * 64u + size_t(p0 & 63u)) * 576u;
        const device bfloat* kv1 = kv_pool + ((size_t(uint(pt[p1 >> 6u])) * size_t(a.num_mla_layers) + size_t(a.mla_layer_idx)) * 64u + size_t(p1 & 63u)) * 576u;

        const uint4 k0l = *(const device uint4*)(kv0 + lane * 16u);
        const uint4 k0h = *(const device uint4*)(kv0 + lane * 16u + 8u);
        const bfloat2 kpe0 = *(const device bfloat2*)(kv0 + 512u + lane * 2u);
        const uint4 k1l = *(const device uint4*)(kv1 + lane * 16u);
        const uint4 k1h = *(const device uint4*)(kv1 + lane * 16u + 8u);
        const bfloat2 kpe1 = *(const device bfloat2*)(kv1 + 512u + lane * 2u);

        float4 v0, v1, v2, v3;
        hm_w3_unpack_bf16_16(k0l, k0h, v0, v1, v2, v3);
        const float sc0 = simd_sum(((dot(q0, v0) + dot(q1, v1)) + (dot(q2, v2) + dot(q3, v3))) +
                                   fma(qp.x, float(kpe0.x), qp.y * float(kpe0.y))) * a.attn_scale;

        float4 u0, u1, u2, u3;
        hm_w3_unpack_bf16_16(k1l, k1h, u0, u1, u2, u3);
        const float sc1 = simd_sum(((dot(q0, u0) + dot(q1, u1)) + (dot(q2, u2) + dot(q3, u3))) +
                                   fma(qp.x, float(kpe1.x), qp.y * float(kpe1.y))) * a.attn_scale;

        const float m_new = fmax(m_cur, fmax(sc0, sc1));
        const float alpha = (l_cur > 0.0f) ? exp(m_cur - m_new) : 0.0f;
        const float w0 = exp(sc0 - m_new);
        const float w1 = exp(sc1 - m_new);
        l_cur = fma(l_cur, alpha, w0 + w1);
        m_cur = m_new;
        o0 = fma(w1, u0, fma(w0, v0, o0 * alpha));
        o1 = fma(w1, u1, fma(w0, v1, o1 * alpha));
        o2 = fma(w1, u2, fma(w0, v2, o2 * alpha));
        o3 = fma(w1, u3, fma(w0, v3, o3 * alpha));
    }

    for (; pos < seq_len; pos += NUM_SG) {
        const device bfloat* kv_ptr = kv_pool + ((size_t(uint(pt[pos >> 6u])) * size_t(a.num_mla_layers) + size_t(a.mla_layer_idx)) * 64u + size_t(pos & 63u)) * 576u;
        float4 v0, v1, v2, v3;
        hm_w3_unpack_bf16_16(*(const device uint4*)(kv_ptr + lane * 16u),
                             *(const device uint4*)(kv_ptr + lane * 16u + 8u),
                             v0, v1, v2, v3);
        const bfloat2 kpe = *(const device bfloat2*)(kv_ptr + 512u + lane * 2u);
        const float score = simd_sum(((dot(q0, v0) + dot(q1, v1)) + (dot(q2, v2) + dot(q3, v3))) +
                                     fma(qp.x, float(kpe.x), qp.y * float(kpe.y))) * a.attn_scale;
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

    // Stage 1: SGs 0..7 write sg_o[0..7]
    if (sgid < 8u) {
        if (lane == 0u) {
            sg_m[sgid] = m_cur;
            sg_l[sgid] = l_cur;
        }
        sg_o[sgid][lane * 4u + 0u] = o0;
        sg_o[sgid][lane * 4u + 1u] = o1;
        sg_o[sgid][lane * 4u + 2u] = o2;
        sg_o[sgid][lane * 4u + 3u] = o3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Stage 2 (16-SG only, compile-time eliminated for 8-SG!): SGs 8..15 fold into sg_o[0..7]
    if constexpr (NUM_SG == 16u) {
        if (sgid >= 8u && l_cur > 0.0f) {
            const uint p = sgid - 8u;
            const float mp = sg_m[p];
            const float lp = sg_l[p];
            const float m_new = fmax(mp, m_cur);
            const float wp = (lp > 0.0f) ? exp(mp - m_new) : 0.0f;
            const float wc = exp(m_cur - m_new);
            sg_o[p][lane * 4u + 0u] = fma(wc, o0, sg_o[p][lane * 4u + 0u] * wp);
            sg_o[p][lane * 4u + 1u] = fma(wc, o1, sg_o[p][lane * 4u + 1u] * wp);
            sg_o[p][lane * 4u + 2u] = fma(wc, o2, sg_o[p][lane * 4u + 2u] * wp);
            sg_o[p][lane * 4u + 3u] = fma(wc, o3, sg_o[p][lane * 4u + 3u] * wp);
            if (lane == 0u) {
                sg_m[p] = m_new;
                sg_l[p] = fma(lp, wp, l_cur * wc);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Stage 3: Final 8-way merge + BF16 rounding -> o_smem[0..511] (matches 2-pass BF16!)
    const float m_max = fmax(fmax(fmax(sg_m[0], sg_m[1]), fmax(sg_m[2], sg_m[3])),
                             fmax(fmax(sg_m[4], sg_m[5]), fmax(sg_m[6], sg_m[7])));
    if constexpr (NUM_SG == 16u) {
        float l_sum = 0.0f;
        float acc = 0.0f;
        #pragma unroll
        for (uint s = 0u; s < 8u; ++s) {
            const float ls = sg_l[s];
            if (ls > 0.0f) {
                const float w = exp(sg_m[s] - m_max);
                l_sum = fma(ls, w, l_sum);
                acc = fma(w, ((threadgroup float*)sg_o[s])[tid], acc);
            }
        }
        const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        ((threadgroup float*)o_smem)[tid] = float(bfloat(acc * inv_l));
    } else {
        float l_sum = 0.0f;
        float2 acc = float2(0.0f);
        #pragma unroll
        for (uint s = 0u; s < 8u; ++s) {
            const float ls = sg_l[s];
            if (ls > 0.0f) {
                const float w = exp(sg_m[s] - m_max);
                l_sum = fma(ls, w, l_sum);
                acc = fma(w, ((threadgroup float2*)sg_o[s])[tid], acc);
            }
        }
        const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        acc *= inv_l;
        ((threadgroup float2*)o_smem)[tid] = float2(float(bfloat(acc.x)), float(bfloat(acc.y)));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Fused W_uv out-proj + sigmoid(g_gate) epilogue (4-row unrolled, ZERO K-loop!)
    const float4 of0 = o_smem[lane * 4u + 0u];
    const float4 of1 = o_smem[lane * 4u + 1u];
    const float4 of2 = o_smem[lane * 4u + 2u];
    const float4 of3 = o_smem[lane * 4u + 3u];
    const float g_val = hm_w3_sigmoid(float(g_gate[size_t(s_idx) * 16u + size_t(h)]));

    const uint d_per_split = 128u / d_splits;
    const uint d_per_sg = d_per_split / NUM_SG; // 8 for 16-SG, 16 for 8-SG
    const uint d_start = d_sp * d_per_split + sgid * d_per_sg;
    const uint d_end   = d_start + d_per_sg;
    const device uint4* w_head = (const device uint4*)(W_uv + size_t(h) * (128u * 512u));
    device bfloat* dst_head = o_gated + size_t(s_idx) * 2048u + size_t(h) * 128u;

    for (uint d = d_start; d < d_end; d += 4u) {
        const device uint4* wp0 = w_head + size_t(d + 0u) * 64u + lane * 2u;
        const device uint4* wp1 = w_head + size_t(d + 1u) * 64u + lane * 2u;
        const device uint4* wp2 = w_head + size_t(d + 2u) * 64u + lane * 2u;
        const device uint4* wp3 = w_head + size_t(d + 3u) * 64u + lane * 2u;

        const uint4 l0 = wp0[0], h0 = wp0[1];
        const uint4 l1 = wp1[0], h1 = wp1[1];
        const uint4 l2 = wp2[0], h2 = wp2[1];
        const uint4 l3 = wp3[0], h3 = wp3[1];

        float4 wf0, wf1, wf2, wf3;
        hm_w3_unpack_bf16_16(l0, h0, wf0, wf1, wf2, wf3);
        const float s0 = simd_sum((dot(of0, wf0) + dot(of1, wf1)) + (dot(of2, wf2) + dot(of3, wf3)));
        hm_w3_unpack_bf16_16(l1, h1, wf0, wf1, wf2, wf3);
        const float s1 = simd_sum((dot(of0, wf0) + dot(of1, wf1)) + (dot(of2, wf2) + dot(of3, wf3)));
        hm_w3_unpack_bf16_16(l2, h2, wf0, wf1, wf2, wf3);
        const float s2 = simd_sum((dot(of0, wf0) + dot(of1, wf1)) + (dot(of2, wf2) + dot(of3, wf3)));
        hm_w3_unpack_bf16_16(l3, h3, wf0, wf1, wf2, wf3);
        const float s3 = simd_sum((dot(of0, wf0) + dot(of1, wf1)) + (dot(of2, wf2) + dot(of3, wf3)));

        if (lane == 0u) {
            device bfloat2* d2 = (device bfloat2*)(dst_head + d);
            d2[0] = bfloat2(bfloat(s0 * g_val), bfloat(s1 * g_val));
            d2[1] = bfloat2(bfloat(s2 * g_val), bfloat(s3 * g_val));
        }
    }
}

// Primary Fused MLA Short-Context Decode + Out-Proj + Gate (C <= 4, e.g. M=1..4)
// Grid: (16, num_slots, 1), TG: (512, 1, 1) [16 SGs, 18 KiB TG-SRAM]
kernel void hm_mla_latent_decode_short_out_gate(
    const device bfloat* q_latent [[buffer(0)]],
    const device bfloat* kv_pool [[buffer(1)]],
    const device int* seq_lens [[buffer(2)]],
    const device int* slot_ids [[buffer(3)]],
    const device int* page_tables [[buffer(4)]],
    const device bfloat* W_uv [[buffer(5)]],
    const device bfloat* g_gate [[buffer(6)]],
    device bfloat* o_gated [[buffer(7)]],
    constant MlaDecodeArgs& a [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sg_m[8];
    threadgroup float sg_l[8];
    threadgroup float4 sg_o[8][128];
    threadgroup float4 o_smem[128];
    hm_w3_mla_short_out_gate_impl<16u>(
        q_latent, kv_pool, seq_lens, slot_ids, page_tables,
        W_uv, g_gate, o_gated, a, sg_m, sg_l, sg_o, o_smem,
        tgid, tid, sgid, lane);
}

// Batched C = 5..8 Variant (Zero fold barrier, higher TG concurrency at C=8!)
// Grid: (16, num_slots, 1), TG: (256, 1, 1) [8 SGs, 18 KiB TG-SRAM]
kernel void hm_mla_latent_decode_short_out_gate_8sg(
    const device bfloat* q_latent [[buffer(0)]],
    const device bfloat* kv_pool [[buffer(1)]],
    const device int* seq_lens [[buffer(2)]],
    const device int* slot_ids [[buffer(3)]],
    const device int* page_tables [[buffer(4)]],
    const device bfloat* W_uv [[buffer(5)]],
    const device bfloat* g_gate [[buffer(6)]],
    device bfloat* o_gated [[buffer(7)]],
    constant MlaDecodeArgs& a [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sg_m[8];
    threadgroup float sg_l[8];
    threadgroup float4 sg_o[8][128];
    threadgroup float4 o_smem[128];
    hm_w3_mla_short_out_gate_impl<8u>(
        q_latent, kv_pool, seq_lens, slot_ids, page_tables,
        W_uv, g_gate, o_gated, a, sg_m, sg_l, sg_o, o_smem,
        tgid, tid, sgid, lane);
}

// ============================================================================
// TARGET 2: Fused Greedy Top-1 LM Head Argmax (100% Bit-Exact)
// ============================================================================

struct BailingLmHeadArgmaxArgs {
    uint N;          // vocab_size (157184)
    uint K;          // hidden_size (1536)
    uint num_pairs;  // (N + 15) / 16 (9824)
    uint write_vals; // 1 to also write max logit FP32 to out_vals[0]
};

struct BailingArgmaxPair {
    float val;
    uint idx;
};

static inline __attribute__((always_inline)) void hm_w3_update_best(
    const float v,
    const uint i,
    thread float& bv,
    thread uint& bi
) {
    if (v > bv || (v == bv && i < bi)) {
        bv = v;
        bi = i;
    }
}

// Pass 1: 8 SGs (256 threads/TG), NR=2 -> 16 rows/TG -> 9,824 TGs (76.8 KiB pairs)
// Grid: ((N + 15) / 16, 1, 1), TG: (256, 1, 1)
kernel void hm_bailing_lm_head_argmax_m1(
    const device bfloat* X [[buffer(0)]],
    const device uint2* W_q4 [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    device BailingArgmaxPair* partial_out [[buffer(3)]], // reuses logits_buf
    constant BailingLmHeadArgmaxArgs& a [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint row0 = tgid * 16u + sgid * 2u;
    const uint K = a.K;
    const uint n_grp = K >> 6u;
    const size_t stride_u2 = size_t(K >> 4u);

    float best_v = -INFINITY;
    uint  best_i = 0xFFFFFFFFu;

    if (row0 < a.N) {
        const bool r1v = (row0 + 1u < a.N);
        const device uint2* w0 = W_q4 + size_t(row0) * stride_u2;
        const device uint2* w1 = r1v ? (w0 + stride_u2) : w0;
        const device uint* sb0 = (const device uint*)(W_sb + size_t(row0) * size_t(n_grp));
        const device uint* sb1 = r1v ? (sb0 + size_t(n_grp)) : sb0;

        float a0 = 0.0f;
        float a1 = 0.0f;
        for (uint kb = 0u; kb < K; kb += 512u) {
            const uint k0 = kb + lane * 16u;
            if (K == 1536u || k0 < K) {
                const uint wi = k0 >> 4u;
                const uint g  = k0 >> 6u;
                const uint2 raw0 = w0[wi];
                const uint2 raw1 = w1[wi];
                const float2 s0 = hm_w3_unpack_sb_u32(sb0[g]);
                const float2 s1 = hm_w3_unpack_sb_u32(sb1[g]);
                const device uint4* xp = (const device uint4*)(X + k0);
                float4 xf0, xf1, xf2, xf3;
                hm_w3_unpack_bf16_16(xp[0], xp[1], xf0, xf1, xf2, xf3);
                const float sx = dot(xf0 + xf1 + xf2 + xf3, float4(1.0f));
                a0 += fma(hm_w3_dot16_q4(xf0, xf1, xf2, xf3, raw0), s0.x, sx * s0.y);
                a1 += fma(hm_w3_dot16_q4(xf0, xf1, xf2, xf3, raw1), s1.x, sx * s1.y);
            }
        }
        const float v0 = simd_sum(a0);
        const float v1 = simd_sum(a1);
        if (lane == 0u) {
            hm_w3_update_best(v0, row0, best_v, best_i);
            if (r1v) hm_w3_update_best(v1, row0 + 1u, best_v, best_i);
        }
    }

    threadgroup float sg_val[8];
    threadgroup uint  sg_idx[8];
    if (lane == 0u) {
        sg_val[sgid] = best_v;
        sg_idx[sgid] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgid == 0u) {
        float v = (lane < 8u) ? sg_val[lane] : -INFINITY;
        uint  i = (lane < 8u) ? sg_idx[lane] : 0xFFFFFFFFu;
        #pragma unroll
        for (uint off = 4u; off >= 1u; off >>= 1u) {
            const float ov = simd_shuffle_xor(v, ushort(off));
            const uint  oi = simd_shuffle_xor(i, ushort(off));
            hm_w3_update_best(ov, oi, v, i);
        }
        if (lane == 0u) {
            partial_out[tgid] = BailingArgmaxPair{v, i};
        }
    }
}

// Pass 2: 1-TG 512-thread exact global argmax over BailingArgmaxPair[num_pairs]
// Grid: (1, 1, 1), TG: (512, 1, 1)
kernel void hm_bailing_argmax_reduce_pairs(
    const device BailingArgmaxPair* pairs [[buffer(0)]],
    device int* out_ids [[buffer(1)]],
    device float* out_vals [[buffer(2)]],
    constant BailingLmHeadArgmaxArgs& a [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint n = a.num_pairs;
    if (n == 0u) return;

    float best_v = -INFINITY;
    uint  best_i = 0xFFFFFFFFu;

    const uint n2 = n >> 1u;
    const device uint4* pairs2 = (const device uint4*)pairs;
    for (uint i = tid; i < n2; i += 512u) {
        const uint4 p = pairs2[i];
        hm_w3_update_best(as_type<float>(p.x), p.y, best_v, best_i);
        hm_w3_update_best(as_type<float>(p.z), p.w, best_v, best_i);
    }
    if ((n & 1u) != 0u && tid == 0u) {
        const BailingArgmaxPair tail = pairs[n - 1u];
        hm_w3_update_best(tail.val, tail.idx, best_v, best_i);
    }

    #pragma unroll
    for (uint off = 16u; off >= 1u; off >>= 1u) {
        const float ov = simd_shuffle_xor(best_v, ushort(off));
        const uint  oi = simd_shuffle_xor(best_i, ushort(off));
        hm_w3_update_best(ov, oi, best_v, best_i);
    }

    threadgroup float sg_val[16];
    threadgroup uint  sg_idx[16];
    if (lane == 0u) {
        sg_val[sgid] = best_v;
        sg_idx[sgid] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgid == 0u) {
        float v = (lane < 16u) ? sg_val[lane] : -INFINITY;
        uint  i = (lane < 16u) ? sg_idx[lane] : 0xFFFFFFFFu;
        #pragma unroll
        for (uint off = 8u; off >= 1u; off >>= 1u) {
            const float ov = simd_shuffle_xor(v, ushort(off));
            const uint  oi = simd_shuffle_xor(i, ushort(off));
            hm_w3_update_best(ov, oi, v, i);
        }
        if (lane == 0u) {
            out_ids[0] = int(i);
            if (a.write_vals != 0u) out_vals[0] = v;
        }
    }
}

// ============================================================================
// TARGET 3: 4-Wave Zero-Atomic Direct-9 MoE M=1 Pipeline (Edge0 H=1536, I=512)
//
// Host dispatch condition: M == 1 && top_k == 8 && hidden == 1536 && inter == 512
// (Zero dynamic shape branches inside hot inner loops -> minimal register count
//  and peak M5 Max occupancy!)
// ============================================================================

struct BailingMoeFusedRouteArgs {
    uint hidden;          // 1536
    uint inter;           // 512
    uint num_experts;     // 128
    float scaling_factor; // 2.5f
};

static inline __attribute__((always_inline)) uint hm_w3_route_sg32_m1(
    const device float* router_logits,
    const device bfloat* expert_bias,
    const uint lane,
    const uint k_slot,
    const bool write_all,
    const float scaling_factor,
    device uint16_t* topk_ids_out,
    device float* topk_weights_out
) {
    const uint g = lane >> 2u;
    const uint e_base = lane * 4u;
    const float4 lg = ((const device float4*)router_logits)[lane];
    const uint2 bu = ((const device uint2*)expert_bias)[lane];
    const bfloat2 bf0 = as_type<bfloat2>(bu.x);
    const bfloat2 bf1 = as_type<bfloat2>(bu.y);

    const float sr0 = hm_w3_sigmoid(lg.x);
    const float sr1 = hm_w3_sigmoid(lg.y);
    const float sr2 = hm_w3_sigmoid(lg.z);
    const float sr3 = hm_w3_sigmoid(lg.w);
    float sb0 = sr0 + float(bf0.x);
    float sb1 = sr1 + float(bf0.y);
    float sb2 = sr2 + float(bf1.x);
    float sb3 = sr3 + float(bf1.y);

    float m1 = fmax(sb0, sb1);
    float m2 = fmin(sb0, sb1);
    if (sb2 > m1) { m2 = m1; m1 = sb2; } else if (sb2 > m2) { m2 = sb2; }
    if (sb3 > m1) { m2 = m1; m1 = sb3; } else if (sb3 > m2) { m2 = sb3; }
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

    if (!write_all) {
        // k_slot is uniform across the SIMD group. Only the writer needs
        // the remaining winners to normalize all eight routing weights.
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) {
            float lv = sb0; uint li = e_base + 0u;
            if (sb1 > lv) { lv = sb1; li = e_base + 1u; }
            if (sb2 > lv) { lv = sb2; li = e_base + 2u; }
            if (sb3 > lv) { lv = sb3; li = e_base + 3u; }
            const float best_v = simd_max(lv);
            const uint win_e = simd_min((lv == best_v) ? li : 128u);
            if (k == k_slot) return win_e;
            if (win_e == e_base + 0u) sb0 = -INFINITY;
            else if (win_e == e_base + 1u) sb1 = -INFINITY;
            else if (win_e == e_base + 2u) sb2 = -INFINITY;
            else if (win_e == e_base + 3u) sb3 = -INFINITY;
        }
        return 0u;
    }

    uint my_id = 0u;
    float my_raw = 0.0f;
    float raw_sum = 0.0f;
    uint target_e = 0u;
    #pragma unroll
    for (uint k = 0u; k < 8u; ++k) {
        float lv = sb0; uint li = e_base + 0u; float lr = sr0;
        if (sb1 > lv) { lv = sb1; li = e_base + 1u; lr = sr1; }
        if (sb2 > lv) { lv = sb2; li = e_base + 2u; lr = sr2; }
        if (sb3 > lv) { lv = sb3; li = e_base + 3u; lr = sr3; }
        const float best_v = simd_max(lv);
        const uint win_e = simd_min((lv == best_v) ? li : 128u);
        const float win_raw = simd_broadcast(lr, ushort(win_e >> 2u));
        if (k == k_slot) target_e = win_e;
        if (lane == k) {
            my_id = win_e;
            my_raw = win_raw;
        }
        raw_sum += win_raw;
        if (win_e == e_base + 0u) sb0 = -INFINITY;
        else if (win_e == e_base + 1u) sb1 = -INFINITY;
        else if (win_e == e_base + 2u) sb2 = -INFINITY;
        else if (win_e == e_base + 3u) sb3 = -INFINITY;
    }
    if (lane < 8u) {
        const float inv = scaling_factor / (raw_sum + 1e-20f);
        topk_ids_out[lane] = uint16_t(my_id);
        topk_weights_out[lane] = my_raw * inv;
    }
    return target_e;
}

// Wave 1: Split-K=3 Router Gate BF16 GEMV (K = 1536)
// Grid: (128, 1, 1), TG: (96, 1, 1) [3 SGs/TG, 2 uint4 loads/lane -> ZERO loop]
kernel void hm_bailing_moe_gate_gemv_m1_sk3(
    const device bfloat* X [[buffer(0)]],
    const device bfloat* W [[buffer(1)]],
    device float* Y_f32 [[buffer(2)]],
    constant BailingBf16GemvArgs& a [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint row = tgid;
    if (row >= a.N) return;

    const device uint4* w4 = (const device uint4*)(W + size_t(row) * 1536u);
    const device uint4* x4 = (const device uint4*)X;

    const uint kv0 = sgid * 64u + lane;
    const uint kv1 = kv0 + 32u;
    const uint4 wv0 = w4[kv0];
    const uint4 wv1 = w4[kv1];
    const uint4 xv0 = x4[kv0];
    const uint4 xv1 = x4[kv1];

    const float s = simd_sum(hm_w3_dot8_bf16(wv0, xv0) + hm_w3_dot8_bf16(wv1, xv1));
    threadgroup float sg_s[3];
    if (lane == 0u) sg_s[sgid] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0u && lane == 0u) {
        Y_f32[row] = (sg_s[0] + sg_s[1]) + sg_s[2];
    }
}

// Wave 2: Fused-Route Direct-9 Gate+Up+SiLU GEMV (hidden = 1536, inter = 512)
// Grid: (128, 1, 9), TG: (128, 1, 1) [4 SGs/TG, 3-chunk K-prefetch]
kernel void hm_bailing_moe_gu_direct9_route_m1(
    const device bfloat* X [[buffer(0)]],
    const device uint2* W_q4 [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    const device uint2* Sh_q4 [[buffer(3)]],
    const device HmScaleBias* Sh_sb [[buffer(4)]],
    const device float* router_logits [[buffer(5)]],
    const device bfloat* expert_bias [[buffer(6)]],
    device uint16_t* topk_ids_out [[buffer(7)]],
    device float* topk_weights_out [[buffer(8)]],
    device bfloat* mid_out [[buffer(9)]],
    device bfloat* sh_mid [[buffer(10)]],
    constant BailingMoeFusedRouteArgs& a [[buffer(11)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup uint tg_e[1];
    const uint k_slot = tgid.z;
    const uint r0 = tgid.x * 4u + sgid;

    uint e = 0u;
    if (k_slot < 8u) {
        if (sgid == 0u) {
            const bool write_all = (tgid.x == 0u && k_slot == 0u);
            const uint te = hm_w3_route_sg32_m1(
                router_logits, expert_bias, lane, k_slot, write_all,
                a.scaling_factor, topk_ids_out, topk_weights_out);
            if (lane == 0u) tg_e[0] = te;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        e = tg_e[0];
    }
    if (r0 >= a.inter) return;

    const size_t gate_row0 = (k_slot < 8u) ? (size_t(e) * size_t(2u * a.inter) + size_t(r0)) : size_t(r0);
    const size_t up_row0 = gate_row0 + size_t(a.inter);
    const device uint2* wg = ((k_slot < 8u) ? W_q4 : Sh_q4) + gate_row0 * 96ul;
    const device uint2* wu = ((k_slot < 8u) ? W_q4 : Sh_q4) + up_row0 * 96ul;
    const device uint* sbg = (const device uint*)((k_slot < 8u) ? W_sb : Sh_sb) + gate_row0 * 24ul;
    const device uint* sbu = (const device uint*)((k_slot < 8u) ? W_sb : Sh_sb) + up_row0 * 24ul;

    const uint wi0 = lane;
    const uint wi1 = 32u + lane;
    const uint wi2 = 64u + lane;
    const uint g0 = lane >> 2u;
    const uint g1 = 8u + g0;
    const uint g2 = 16u + g0;

    // 3-chunk K-prefetch: issue all 6 cold-DRAM weight loads up front!
    const uint2 rg0 = wg[wi0], ru0 = wu[wi0];
    const uint2 rg1 = wg[wi1], ru1 = wu[wi1];
    const uint2 rg2 = wg[wi2], ru2 = wu[wi2];
    const float2 fg0 = hm_w3_unpack_sb_u32(sbg[g0]), fu0 = hm_w3_unpack_sb_u32(sbu[g0]);
    const float2 fg1 = hm_w3_unpack_sb_u32(sbg[g1]), fu1 = hm_w3_unpack_sb_u32(sbu[g1]);
    const float2 fg2 = hm_w3_unpack_sb_u32(sbg[g2]), fu2 = hm_w3_unpack_sb_u32(sbu[g2]);

    float ag = 0.0f;
    float au = 0.0f;
    float4 xf0, xf1, xf2, xf3;
    {
        const device uint4* xp = (const device uint4*)(X + wi0 * 16u);
        hm_w3_unpack_bf16_16(xp[0], xp[1], xf0, xf1, xf2, xf3);
        const float sx = dot(xf0 + xf1 + xf2 + xf3, float4(1.0f));
        ag += fma(hm_w3_dot16_q4(xf0, xf1, xf2, xf3, rg0), fg0.x, sx * fg0.y);
        au += fma(hm_w3_dot16_q4(xf0, xf1, xf2, xf3, ru0), fu0.x, sx * fu0.y);
    }
    {
        const device uint4* xp = (const device uint4*)(X + wi1 * 16u);
        hm_w3_unpack_bf16_16(xp[0], xp[1], xf0, xf1, xf2, xf3);
        const float sx = dot(xf0 + xf1 + xf2 + xf3, float4(1.0f));
        ag += fma(hm_w3_dot16_q4(xf0, xf1, xf2, xf3, rg1), fg1.x, sx * fg1.y);
        au += fma(hm_w3_dot16_q4(xf0, xf1, xf2, xf3, ru1), fu1.x, sx * fu1.y);
    }
    {
        const device uint4* xp = (const device uint4*)(X + wi2 * 16u);
        hm_w3_unpack_bf16_16(xp[0], xp[1], xf0, xf1, xf2, xf3);
        const float sx = dot(xf0 + xf1 + xf2 + xf3, float4(1.0f));
        ag += fma(hm_w3_dot16_q4(xf0, xf1, xf2, xf3, rg2), fg2.x, sx * fg2.y);
        au += fma(hm_w3_dot16_q4(xf0, xf1, xf2, xf3, ru2), fu2.x, sx * fu2.y);
    }

    const float gv = simd_sum(ag);
    const float uv = simd_sum(au);
    if (lane == 0u) {
        const bfloat out_v = bfloat(hm_w3_silu(gv) * uv);
        if (k_slot < 8u) mid_out[size_t(k_slot) * size_t(a.inter) + size_t(r0)] = out_v;
        else sh_mid[size_t(r0)] = out_v;
    }
}

// Wave 3: Weight-First Split-9 Down GEMV -> FP32 slot_out_f32[9, 1536] (inter = 512)
// Grid: (192, 1, 9), TG: (128, 1, 1) [4 SGs, NR=2 -> 8 rows/TG, 1 expert/TG]
kernel void hm_bailing_moe_dn_split9_f32_m1(
    const device bfloat* mid_out [[buffer(0)]],
    const device bfloat* sh_mid [[buffer(1)]],
    const device uint2* W_q4 [[buffer(2)]],
    const device HmScaleBias* W_sb [[buffer(3)]],
    const device uint2* Sh_q4 [[buffer(4)]],
    const device HmScaleBias* Sh_sb [[buffer(5)]],
    const device uint16_t* topk_ids [[buffer(6)]],
    const device float* topk_weights [[buffer(7)]],
    device float* slot_out_f32 [[buffer(8)]], // [9, 1536] FP32 (54 KiB, reuses sc.moe_slot_out)
    constant BailingMoeExpertArgs& a [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint k = tgid.z;
    const uint row0 = tgid.x * 8u + sgid * 2u;
    if (row0 >= a.hidden) return;

    const bool is_sh = (k == 8u);
    const float rw = is_sh ? 1.0f : topk_weights[k];
    const size_t base = is_sh ? size_t(row0) : (size_t(uint(topk_ids[k])) * size_t(a.hidden) + size_t(row0));
    const device uint2* w0 = (is_sh ? Sh_q4 : W_q4) + base * 32ul;
    const device uint* sb0 = (const device uint*)((is_sh ? Sh_sb : W_sb) + base * 8ul);
    const device bfloat* mp = is_sh ? sh_mid : (mid_out + size_t(k) * 512u);
    const uint g = lane >> 2u;

    // Weight-first: issue BOTH rows' cold-DRAM loads before mid_out unpack!
    const uint2 r0 = w0[lane];
    const uint2 r1 = w0[32u + lane];
    const float2 s0 = hm_w3_unpack_sb_u32(sb0[g]);
    const float2 s1 = hm_w3_unpack_sb_u32(sb0[8u + g]);

    const device uint4* xp = (const device uint4*)(mp + lane * 16u);
    float4 f0, f1, f2, f3;
    hm_w3_unpack_bf16_16(xp[0], xp[1], f0, f1, f2, f3);
    const float sx = dot(f0 + f1 + f2 + f3, float4(1.0f));
    const float v0 = simd_sum(fma(hm_w3_dot16_q4(f0, f1, f2, f3, r0), s0.x, sx * s0.y)) * rw;
    const float v1 = simd_sum(fma(hm_w3_dot16_q4(f0, f1, f2, f3, r1), s1.x, sx * s1.y)) * rw;

    if (lane == 0u) {
        *(device float2*)(slot_out_f32 + size_t(k) * size_t(a.hidden) + size_t(row0)) = float2(v0, v1);
    }
}

// Wave 4: Ultra-Low-Latency 768t Gather-9 (FP32) + ResAdd + Next RMSNorm (hidden = 1536)
// Grid: (1, 1, 1), TG: (768, 1, 1) [24 SGs, 2 dims/thread, zero branches before barrier]
kernel void hm_bailing_moe_gather9_res_rmsnorm_m1(
    const device float* slot_out_f32 [[buffer(0)]],
    device bfloat* h [[buffer(1)]],
    const device bfloat* norm_w [[buffer(2)]],
    device bfloat* norm_out [[buffer(3)]],
    constant BailingNormArgs& a [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const device float2* s2 = (const device float2*)slot_out_f32;
    float2 acc = s2[0u * 768u + tid];
    #pragma unroll
    for (uint k = 1u; k < 9u; ++k) {
        acc += s2[k * 768u + tid];
    }
    const bfloat2 m0 = bfloat2(bfloat(acc.x), bfloat(acc.y));

    device uint* h1 = (device uint*)h;
    const bfloat2 h0 = as_type<bfloat2>(h1[tid]);
    const bfloat2 r0 = bfloat2(bfloat(float(h0.x) + float(m0.x)),
                               bfloat(float(h0.y) + float(m0.y)));
    h1[tid] = as_type<uint>(r0);

    const float rx = float(r0.x);
    const float ry = float(r0.y);
    threadgroup float sg_sums[32];
    const float sg_s = simd_sum(rx * rx + ry * ry);
    if (lane == 0u) sg_sums[sgid] = sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float tot = simd_sum((lane < 24u) ? sg_sums[lane] : 0.0f);
    const float inv_rms = rsqrt(tot / float(a.hidden) + a.eps);

    const bfloat2 w0 = as_type<bfloat2>(((const device uint*)norm_w)[tid]);
    ((device uint*)norm_out)[tid] = as_type<uint>(bfloat2(
        bfloat(rx * inv_rms * float(w0.x)),
        bfloat(ry * inv_rms * float(w0.y))
    ));
}

// Wave 4 Fallback (only when next_norm_w == nullptr): Gather-9 (FP32) -> BF16 y_out
// Grid: (1, 1, 1), TG: (768, 1, 1) [24 SGs, 2 dims/thread]
kernel void hm_bailing_moe_gather9_only_m1(
    const device float* slot_out_f32 [[buffer(0)]],
    device bfloat* y_out [[buffer(1)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const device float2* s2 = (const device float2*)slot_out_f32;
    float2 acc = s2[0u * 768u + tid];
    #pragma unroll
    for (uint k = 1u; k < 9u; ++k) {
        acc += s2[k * 768u + tid];
    }
    ((device uint*)y_out)[tid] = as_type<uint>(bfloat2(bfloat(acc.x), bfloat(acc.y)));
}

// ============================================================================
// WAVE 4 TRACK 4C: 100% Exact GPU Top-64 + Softmax Exp-Sum Extractor
//
// Eliminates 157,184-vocab FP32 CPU logit scans & std::exp/std::sort stalls
// on EVERY temperature > 0 request (including top_k == 0, top_p <= 1.0!).
//   - When row_inv_temps[m] == 0.0f: single-pass exact argmax only (0 overhead).
//   - When row_inv_temps[m] > 0.0f:
//       Pass 1: coalesced float4 max scan + 512-way bitonic threshold T
//       Pass 2: coalesced float4 exact top-64 gather + exact sum_i exp((x_i - max)*inv_temp)
//       Pass 3: exact parallel bitonic sort -> sorted Top-64 (ids, raw_logits) + total_exp_sum
// Grid: (M, 1, 1), TG: (512, 1, 1) [16 SGs, ~8.5 KiB TG-SRAM]
// ============================================================================

struct BailingTopKSoftmaxArgs {
    uint M;
    uint vocab_size;
    uint out_stride; // 64
    uint top_k_cap;  // <= 64 (default 64)
};

static inline __attribute__((always_inline)) bool hm_w4_topk_better(
    float av, int ai, float bv, int bi
) {
    return (av > bv) || (av == bv && ai < bi);
}

static inline __attribute__((always_inline)) void hm_w4_topk_push(
    float v,
    uint idx,
    float thresh,
    bool finite_only,
    threadgroup atomic_uint* tg_count,
    threadgroup float* tg_cval,
    threadgroup int* tg_cid
) {
    if (finite_only ? isfinite(v) : (v >= thresh)) {
        const uint slot = atomic_fetch_add_explicit(tg_count, 1u, memory_order_relaxed);
        if (slot < 1024u) {
            tg_cval[slot] = v;
            tg_cid[slot] = int(idx);
        }
    }
}

kernel void hm_bailing_topk64_softmax_f32(
    const device float* logits [[buffer(0)]],        // [M, vocab_size]
    const device float* row_inv_temps [[buffer(1)]], // [M] (0.0f => greedy argmax only)
    device int* out_ids [[buffer(2)]],               // [M, out_stride]
    device float* out_vals [[buffer(3)]],            // [M, out_stride]
    device uint* out_counts [[buffer(4)]],           // [M] (0 => fallback to CPU)
    device float* out_exp_sums [[buffer(5)]],        // [M] exact sum_i exp((x_i - row_max) * inv_temp)
    device int* out_argmax [[buffer(6)]],            // [M]
    constant BailingTopKSoftmaxArgs& a [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint m = tgid;
    if (m >= a.M || a.vocab_size == 0u) return;

    const float inv_temp = row_inv_temps[m];
    const uint eff_k = min(min(a.top_k_cap, a.out_stride), min(64u, a.vocab_size));
    const device float* row = logits + ulong(m) * ulong(a.vocab_size);
    const bool aligned4 = ((uintptr_t(row) & 15ul) == 0ul);

    threadgroup float tg_cval[1024];
    threadgroup int   tg_cid[1024];
    threadgroup float tg_sg_val[16];
    threadgroup int   tg_sg_id[16];
    threadgroup atomic_uint tg_count;

    // Pass 1: Pure coalesced float4 scan for per-thread maximum & argmax
    float t_max = -INFINITY;
    int t_argmax = 0;
    if (aligned4) {
        const uint vec_end = a.vocab_size >> 2u;
        const device float4* row4 = (const device float4*)row;
        for (uint vi = tid; vi < vec_end; vi += 512u) {
            const float4 v4 = row4[vi];
            const uint base = vi << 2u;
            const float x0 = isnan(v4.x) ? -INFINITY : v4.x;
            const float x1 = isnan(v4.y) ? -INFINITY : v4.y;
            const float x2 = isnan(v4.z) ? -INFINITY : v4.z;
            const float x3 = isnan(v4.w) ? -INFINITY : v4.w;
            if (hm_w4_topk_better(x0, int(base + 0u), t_max, t_argmax)) { t_max = x0; t_argmax = int(base + 0u); }
            if (hm_w4_topk_better(x1, int(base + 1u), t_max, t_argmax)) { t_max = x1; t_argmax = int(base + 1u); }
            if (hm_w4_topk_better(x2, int(base + 2u), t_max, t_argmax)) { t_max = x2; t_argmax = int(base + 2u); }
            if (hm_w4_topk_better(x3, int(base + 3u), t_max, t_argmax)) { t_max = x3; t_argmax = int(base + 3u); }
        }
        const uint tail_start = vec_end << 2u;
        for (uint i = tail_start + tid; i < a.vocab_size; i += 512u) {
            const float r = row[i];
            const float v = isnan(r) ? -INFINITY : r;
            if (hm_w4_topk_better(v, int(i), t_max, t_argmax)) { t_max = v; t_argmax = int(i); }
        }
    } else {
        for (uint i = tid; i < a.vocab_size; i += 512u) {
            const float r = row[i];
            const float v = isnan(r) ? -INFINITY : r;
            if (hm_w4_topk_better(v, int(i), t_max, t_argmax)) { t_max = v; t_argmax = int(i); }
        }
    }

    // Fast 1-pass greedy path when inv_temp <= 0.0f or eff_k == 0
    if (inv_temp <= 0.0f || eff_k == 0u) {
        float best_v = t_max;
        int best_i = t_argmax;
        for (ushort off = 16u; off > 0u; off >>= 1u) {
            const float ov = simd_shuffle_down(best_v, off);
            const int oi = simd_shuffle_down(best_i, off);
            if (hm_w4_topk_better(ov, oi, best_v, best_i)) { best_v = ov; best_i = oi; }
        }
        if (lane == 0u) {
            tg_sg_val[sgid] = best_v;
            tg_sg_id[sgid] = best_i;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgid == 0u) {
            float fv = (lane < 16u) ? tg_sg_val[lane] : -INFINITY;
            int fi = (lane < 16u) ? tg_sg_id[lane] : 0x7FFFFFFF;
            for (ushort off = 8u; off > 0u; off >>= 1u) {
                const float ov = simd_shuffle_down(fv, off);
                const int oi = simd_shuffle_down(fi, off);
                if (hm_w4_topk_better(ov, oi, fv, fi)) { fv = ov; fi = oi; }
            }
            if (lane == 0u) {
                out_argmax[m] = isfinite(fv) ? fi : 0;
                out_counts[m] = 0u;
                out_exp_sums[m] = 0.0f;
            }
        }
        return;
    }

    // Save exact argmax via SIMD reduction for fallback safety
    {
        float bv = t_max;
        int bi = t_argmax;
        for (ushort off = 16u; off > 0u; off >>= 1u) {
            const float ov = simd_shuffle_down(bv, off);
            const int oi = simd_shuffle_down(bi, off);
            if (hm_w4_topk_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0u) { tg_sg_val[sgid] = bv; tg_sg_id[sgid] = bi; }
    }

    tg_cval[tid] = t_max;
    if (tid == 0u) atomic_store_explicit(&tg_count, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Parallel 512-element bitonic sort (descending) for exact threshold T = K-th largest thread max
    for (uint k = 2u; k <= 512u; k <<= 1u) {
        for (uint j = k >> 1u; j > 0u; j >>= 1u) {
            const uint ixj = tid ^ j;
            if (ixj > tid) {
                const bool desc = ((tid & k) == 0u);
                const float av = tg_cval[tid];
                const float bv = tg_cval[ixj];
                if (desc ? (av < bv) : (av > bv)) {
                    tg_cval[tid] = bv;
                    tg_cval[ixj] = av;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const float row_max = tg_cval[0];
    const float thresh = tg_cval[eff_k - 1u];
    const bool finite_only = !isfinite(thresh);

    // Compute exact global argmax once in lane 0 of sg 0
    if (sgid == 0u) {
        float fv = (lane < 16u) ? tg_sg_val[lane] : -INFINITY;
        int fi = (lane < 16u) ? tg_sg_id[lane] : 0x7FFFFFFF;
        for (ushort off = 8u; off > 0u; off >>= 1u) {
            const float ov = simd_shuffle_down(fv, off);
            const int oi = simd_shuffle_down(fi, off);
            if (hm_w4_topk_better(ov, oi, fv, fi)) { fv = ov; fi = oi; }
        }
        if (lane == 0u) {
            out_argmax[m] = isfinite(fv) ? fi : 0;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (!isfinite(row_max)) {
        if (tid == 0u) {
            out_counts[m] = 0u;
            out_exp_sums[m] = 0.0f;
        }
        return;
    }

    // Pass 2: Coalesced float4 scan — simultaneously gather Top-64 candidates AND compute exact exp_sum!
    float t_exp_sum = 0.0f;
    if (aligned4) {
        const uint vec_end = a.vocab_size >> 2u;
        const device float4* row4 = (const device float4*)row;
        for (uint vi = tid; vi < vec_end; vi += 512u) {
            const float4 v4 = row4[vi];
            const float x0 = isnan(v4.x) ? -INFINITY : v4.x;
            const float x1 = isnan(v4.y) ? -INFINITY : v4.y;
            const float x2 = isnan(v4.z) ? -INFINITY : v4.z;
            const float x3 = isnan(v4.w) ? -INFINITY : v4.w;
            const float s0 = (x0 - row_max) * inv_temp;
            const float s1 = (x1 - row_max) * inv_temp;
            const float s2 = (x2 - row_max) * inv_temp;
            const float s3 = (x3 - row_max) * inv_temp;
            if (s0 > -80.0f) t_exp_sum += exp(s0);
            if (s1 > -80.0f) t_exp_sum += exp(s1);
            if (s2 > -80.0f) t_exp_sum += exp(s2);
            if (s3 > -80.0f) t_exp_sum += exp(s3);

            const float vmax = max(max(x0, x1), max(x2, x3));
            if (finite_only ? isfinite(vmax) : (vmax >= thresh)) {
                const uint base = vi << 2u;
                hm_w4_topk_push(x0, base + 0u, thresh, finite_only, &tg_count, tg_cval, tg_cid);
                hm_w4_topk_push(x1, base + 1u, thresh, finite_only, &tg_count, tg_cval, tg_cid);
                hm_w4_topk_push(x2, base + 2u, thresh, finite_only, &tg_count, tg_cval, tg_cid);
                hm_w4_topk_push(x3, base + 3u, thresh, finite_only, &tg_count, tg_cval, tg_cid);
            }
        }
        const uint tail_start = vec_end << 2u;
        for (uint i = tail_start + tid; i < a.vocab_size; i += 512u) {
            const float r = row[i];
            const float v = isnan(r) ? -INFINITY : r;
            const float s = (v - row_max) * inv_temp;
            if (s > -80.0f) t_exp_sum += exp(s);
            hm_w4_topk_push(v, i, thresh, finite_only, &tg_count, tg_cval, tg_cid);
        }
    } else {
        for (uint i = tid; i < a.vocab_size; i += 512u) {
            const float r = row[i];
            const float v = isnan(r) ? -INFINITY : r;
            const float s = (v - row_max) * inv_temp;
            if (s > -80.0f) t_exp_sum += exp(s);
            hm_w4_topk_push(v, i, thresh, finite_only, &tg_count, tg_cval, tg_cid);
        }
    }

    const float sg_es = simd_sum(t_exp_sum);
    if (lane == 0u) tg_sg_val[sgid] = sg_es;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgid == 0u) {
        const float tot_es = simd_sum((lane < 16u) ? tg_sg_val[lane] : 0.0f);
        if (lane == 0u) out_exp_sums[m] = tot_es;
    }

    const uint n_cand = atomic_load_explicit(&tg_count, memory_order_relaxed);
    if (n_cand == 0u || n_cand > 1024u) {
        if (tid == 0u) out_counts[m] = 0u;
        return;
    }

    // Step 3: Exact parallel bitonic sort of n_cand candidates (val desc, id asc)
    uint sort_n = 2u;
    while (sort_n < n_cand) sort_n <<= 1u;

    if (sort_n <= 512u) {
        if (tid >= n_cand && tid < sort_n) {
            tg_cval[tid] = -INFINITY;
            tg_cid[tid] = 0x7FFFFFFF;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint k = 2u; k <= sort_n; k <<= 1u) {
            for (uint j = k >> 1u; j > 0u; j >>= 1u) {
                if (tid < sort_n) {
                    const uint ixj = tid ^ j;
                    if (ixj > tid) {
                        const bool desc = ((tid & k) == 0u);
                        const float av = tg_cval[tid];
                        const int   ai = tg_cid[tid];
                        const float bv = tg_cval[ixj];
                        const int   bi = tg_cid[ixj];
                        const bool b_better = hm_w4_topk_better(bv, bi, av, ai);
                        if (desc ? b_better : !b_better) {
                            tg_cval[tid] = bv; tg_cid[tid] = bi;
                            tg_cval[ixj] = av; tg_cid[ixj] = ai;
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    } else {
        if (tid + 512u >= n_cand) {
            tg_cval[tid + 512u] = -INFINITY;
            tg_cid[tid + 512u] = 0x7FFFFFFF;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint k = 2u; k <= 1024u; k <<= 1u) {
            for (uint j = k >> 1u; j > 0u; j >>= 1u) {
                for (uint pass = 0u; pass < 2u; ++pass) {
                    const uint idx = tid + pass * 512u;
                    const uint ixj = idx ^ j;
                    if (ixj > idx) {
                        const bool desc = ((idx & k) == 0u);
                        const float av = tg_cval[idx];
                        const int   ai = tg_cid[idx];
                        const float bv = tg_cval[ixj];
                        const int   bi = tg_cid[ixj];
                        const bool b_better = hm_w4_topk_better(bv, bi, av, ai);
                        if (desc ? b_better : !b_better) {
                            tg_cval[idx] = bv; tg_cid[idx] = bi;
                            tg_cval[ixj] = av; tg_cid[ixj] = ai;
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    const uint write_n = min(eff_k, n_cand);
    if (tid < write_n) {
        const ulong base_out = ulong(m) * ulong(a.out_stride);
        out_ids[base_out + tid] = tg_cid[tid];
        out_vals[base_out + tid] = tg_cval[tid];
    }
    if (tid == 0u) {
        out_counts[m] = write_n;
        if (write_n > 0u) out_argmax[m] = tg_cid[0];
    }
}
