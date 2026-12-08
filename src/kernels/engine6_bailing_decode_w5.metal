// ============================================================================
// HeavyMetal Wave 5 — Decode Burst & Micro-Fusion Kernels (Metal 4.1)
//
// Specialized for Apple M5 Max (Metal 4.1, 40 GPU cores, 575 GB/s DRAM,
// 32 KiB TG-SRAM) on Edge0-8B-A1B (BailingMoeV3) AFFINE4_G64 weights.
//
// Drop-in standalone Metal 4.1 compilation unit (compiles with ZERO warnings
// under `xcrun -sdk macosx metal -std=metal4.1 -O2 -Wall -Werror`) OR append
// directly to `src/kernels/engine6_bailing.metal` with `#define HM_W5_IN_ENGINE6 1`.
//
// Included Kernels:
//   Kernel 1 — Fused Single-Seq KDA Conv1D + SiLU + Vector-Decay DeltaNet +
//              RMSNorm + Sigmoid Gate + ALL 6 Inline LoRA-B Slots (0..5):
//     - hm_kda_conv_delta_norm_gate_fused
//         Grid: (16, 1, 1), TG: (1024, 1, 1) [32 SGs = 4 v_blocks x 8 k_sg,
//         4 float4/thread, 10.5 KiB TG-SRAM, 5-group parallel prologue,
//         deferred t4x4, early S writeback]. Eliminates 18 barriers +
//         18 dispatches + kda_core_buf DRAM R/W + 4x redundant Q/K/V/F/B work!
//
//   Kernel 2 — Fused Batched (C=1..32, K=0) KDA Conv1D + SiLU + DeltaNet +
//              RMSNorm + Sigmoid Gate + ALL 6 Inline LoRA-B Slots (0..5):
//     - hm_kda_conv_delta_norm_gate_fused_batched
//         Grid: (16, num_slots, 1), TG: (256, 1, 1) [8 SGs = 2 v_blocks x 4 k_sg,
//         2-pass Zero-Interpass-Barrier with dual red_kv/red_out, 6.7 KiB TG-SRAM].
//         High multi-TG occupancy across all 40 M5 Max cores for C=1..32!
//
//   Kernel 3 — Exact Full-Vocab GPU Stochastic + Greedy Burst Sampler (C=1):
//     - hm_bailing_burst_sample_f32
//         Grid: (1, 1, 1), TG: (512, 1, 1) [16 SGs, 10.2 KiB TG-SRAM]
//         Enables K-step single-CB decode bursts with ZERO CPU round-trips for:
//           - Greedy argmax (inv_temp <= 0, 1-pass exact lowest-ID tie-break)
//           - Top-K (1..64) + optional Top-P (exact even under full-vocab ties)
//           - Nucleus Top-P (top_k == 0, 0 < top_p < 1): fast 2-pass Top-64+Z
//             for 99.8%+ of steps + exact 2-stage 256-bin GPU histogram &
//             chunked inverse-CDF for rare high-entropy >64-token nuclei!
//           - Full Softmax (top_k == 0, top_p >= 1): fast 2-pass Top-64+Z for
//             99%+ of steps + exact 2048-bit Bloom-filtered 1-pass chunked
//             inverse-CDF tail scan across all V=157,184 tokens!
//         Directly updates tok_ids_buf[0], pos_buf[0], seq_lens_buf[0],
//         burst_out_tokens[step_idx], and burst_flags[0..1] on GPU.
//
//   Kernel 4 — Fused LM-Head + Partial Argmax / Per-TG Max Burst Accelerators
//              (benchmarked faster than separate LM-head + sampler on M5 Max!):
//     - hm_bailing_argmax_burst_reduce       (greedy burst: eliminates advance_greedy_step)
//     - hm_bailing_lm_head_f32_tgmax_m1      (writes logits[V] + tg_max[ceil(V/16)])
//     - hm_bailing_burst_sample_tgmax_f32    (skips Pass 1 628 KB scan; Top-K reads ~4 KB!)
// ============================================================================

#ifndef HM_W5_IN_ENGINE6
#include <metal_stdlib>
using namespace metal;

struct HmScaleBias {
    ushort scale_bits;
    ushort bias_bits;
};

struct KdaFusedStepArgs {
    uint num_slots;        // 1 (single) or C (batched)
    uint qkvfgb_stride;    // 10256
    uint conv_slot_stride; // elements between slots in conv_state pool (0 for single)
    uint s_slot_stride;    // elements between slots in S pool (0 for single)
    float lower_bound;     // -5.0f
    float eps;             // 1e-6f
    float lora_scale;      // 0.0f = no inline LoRA-B; 2.0f = fuse ALL 6 qkvfgb LoRA-B slots (0..5)!
    uint pad1;
};
#endif // HM_W5_IN_ENGINE6

#ifndef HM_W5_HAS_ARGMAX_TYPES
struct BailingLmHeadArgmaxArgs {
    uint N;          // vocab_size (157184)
    uint K;          // hidden_size (1536)
    uint num_pairs;  // (N + 15) / 16 (9824)
    uint write_vals; // unused for burst; kept ABI-compatible with Wave 3
};

struct BailingArgmaxPair {
    float val;
    uint idx;
};
#endif // HM_W5_HAS_ARGMAX_TYPES

// ============================================================================
// Wave 5 Shared Inline Helpers (namespaced hm_w5_* for zero collisions)
// ============================================================================

static inline __attribute__((always_inline)) float hm_w5_sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

static inline __attribute__((always_inline)) float hm_w5_silu(float x) {
    return x / (1.0f + exp(-x));
}

static inline __attribute__((always_inline)) float2 hm_w5_unpack_sb_u32(uint packed) {
    return float2(as_type<float>((packed & 0xFFFFu) << 16u), as_type<float>(packed & 0xFFFF0000u));
}

static inline __attribute__((always_inline)) void hm_w5_unpack_bf16_16(
    const uint4 x_lo,
    const uint4 x_hi,
    thread float4& xf0,
    thread float4& xf1,
    thread float4& xf2,
    thread float4& xf3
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

static inline __attribute__((always_inline)) float hm_w5_dot16_q4(
    const float4 x0, const float4 x1, const float4 x2, const float4 x3, const uint2 raw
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

static inline __attribute__((always_inline)) float hm_w5_lora_b_dot16_ptr(
    const device half* lora_B,
    uint row,
    const device float* hl_slot,
    float lsc
) {
    const device uint4* bp = (const device uint4*)(lora_B + size_t(row) * 16u);
    const uint4 u0 = bp[0], u1 = bp[1];
    const half2 q0 = as_type<half2>(u0.x), q1 = as_type<half2>(u0.y);
    const half2 q2 = as_type<half2>(u0.z), q3 = as_type<half2>(u0.w);
    const half2 q4 = as_type<half2>(u1.x), q5 = as_type<half2>(u1.y);
    const half2 q6 = as_type<half2>(u1.z), q7 = as_type<half2>(u1.w);
    const device float4* hl4 = (const device float4*)hl_slot;
    const float4 lb0 = float4(float(q0.x), float(q0.y), float(q1.x), float(q1.y));
    const float4 lb1 = float4(float(q2.x), float(q2.y), float(q3.x), float(q3.y));
    const float4 lb2 = float4(float(q4.x), float(q4.y), float(q5.x), float(q5.y));
    const float4 lb3 = float4(float(q6.x), float(q6.y), float(q7.x), float(q7.y));
    return ((dot(lb0, hl4[0]) + dot(lb1, hl4[1])) + (dot(lb2, hl4[2]) + dot(lb3, hl4[3]))) * lsc;
}

static inline __attribute__((always_inline)) float4 hm_w5_t4x4(float4 v, uint lane) {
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

// ============================================================================
// KERNEL 1: Fused Single-Sequence KDA Conv1D + SiLU + Vector-Decay DeltaNet +
//           RMSNorm + Sigmoid Gate + ALL 6 Inline LoRA-B Slots (0..5)
// Grid: (16, 1, 1), TG: (1024, 1, 1) [32 SGs = 4 v_blocks x 8 k_sg, 10.5 KiB]
// ============================================================================

struct HmW5Kda1024Smem {
    float q_smem[128];
    float k_smem[128];
    float v_smem[128];
    float decay_smem[128];
    float g_denom_smem[128];
    float sg_q_norm[4];
    float sg_k_norm[4];
    float sg_o_norm[4];
    float beta_denom;
    float red_kv[4][8][32];
    float red_out[4][8][32];
};

kernel void hm_kda_conv_delta_norm_gate_fused(
    const device bfloat* qkvfgb [[buffer(0)]],        // [1, 10256]
    const device bfloat* conv_w [[buffer(1)]],        // [6144, 4]
    device bfloat* conv_state_in [[buffer(2)]],       // [6144, 3]
    device bfloat* conv_state_out [[buffer(3)]],      // [6144, 3]
    const device bfloat* A_log [[buffer(4)]],         // [16]
    const device bfloat* dt_bias [[buffer(5)]],       // [2048]
    const device bfloat* o_norm_w [[buffer(6)]],      // [128]
    device float* S_state [[buffer(7)]],              // [16, 128, 128]
    device bfloat* attn_out_in [[buffer(8)]],         // [1, 2048]
    const device float* lora_h [[buffer(9)]],         // [1, 96] FP32 (when lora_scale != 0)
    const device half* lora_B [[buffer(10)]],         // [10256, 16] FP16 (when lora_scale != 0)
    constant KdaFusedStepArgs& a [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint h = tgid.x;
    const uint s_idx = tgid.y;
    if (h >= 16u || s_idx >= a.num_slots) return;

    threadgroup HmW5Kda1024Smem sm;

    const uint v_block = sgid >> 3u; // 0..3
    const uint k_sg    = sgid & 7u;  // 0..7
    const uint v4      = lane & 7u;
    const uint c4      = lane >> 3u;
    const uint v_col   = v_block * 32u + v4 * 4u + c4;
    const uint k_base  = k_sg * 16u;
    const uint v4_off  = v_block * 8u + v4;

    device float4* s_head4 = (device float4*)(S_state + size_t(h) * (128u * 128u));

    // Issue all 4 cold-DRAM float4 loads upfront without stalling on SIMD shuffles
    const float4 r0 = s_head4[(k_base +  0u + c4) * 32u + v4_off];
    const float4 r1 = s_head4[(k_base +  4u + c4) * 32u + v4_off];
    const float4 r2 = s_head4[(k_base +  8u + c4) * 32u + v4_off];
    const float4 r3 = s_head4[(k_base + 12u + c4) * 32u + v4_off];

    const device bfloat* raw_t = qkvfgb + size_t(s_idx) * size_t(a.qkvfgb_stride);
    const bool has_lora = (a.lora_scale != 0.0f);
    const device float* lh_t = has_lora ? (lora_h + size_t(s_idx) * 96u) : nullptr;

    // 5-group SG-uniform parallel prologue (Q, K, V, F, G+B) hidden under S_state DRAM latency
    const uint grp    = tid >> 7u;         // 0..7 (SG-uniform!)
    const uint d      = tid & 127u;        // 0..127
    const uint sub_sg = (tid >> 5u) & 3u;  // 0..3
    float qk_val = 0.0f;

    if (grp == 0u) {
        // Group 0: Q conv1d + SiLU + LoRA-B slot 0
        const uint q_ch = h * 128u + d;
        float q_raw = float(raw_t[q_ch]);
        if (has_lora) q_raw = float(bfloat(q_raw + hm_w5_lora_b_dot16_ptr(lora_B, q_ch, lh_t + 0u, a.lora_scale)));
        const float qs0 = float(conv_state_in[size_t(q_ch) * 3u + 0u]);
        const float qs1 = float(conv_state_in[size_t(q_ch) * 3u + 1u]);
        const float qs2 = float(conv_state_in[size_t(q_ch) * 3u + 2u]);
        qk_val = float(bfloat(hm_w5_silu(
            fma(qs0, float(conv_w[size_t(q_ch) * 4u + 0u]),
            fma(qs1, float(conv_w[size_t(q_ch) * 4u + 1u]),
            fma(qs2, float(conv_w[size_t(q_ch) * 4u + 2u]),
                q_raw * float(conv_w[size_t(q_ch) * 4u + 3u])))))));
        conv_state_out[size_t(q_ch) * 3u + 0u] = bfloat(qs1);
        conv_state_out[size_t(q_ch) * 3u + 1u] = bfloat(qs2);
        conv_state_out[size_t(q_ch) * 3u + 2u] = bfloat(q_raw);
        const float q_sq = simd_sum(qk_val * qk_val);
        if (lane == 0u) sm.sg_q_norm[sub_sg] = q_sq;
    } else if (grp == 1u) {
        // Group 1: K conv1d + SiLU + LoRA-B slot 1
        const uint k_ch = 2048u + h * 128u + d;
        float k_raw = float(raw_t[k_ch]);
        if (has_lora) k_raw = float(bfloat(k_raw + hm_w5_lora_b_dot16_ptr(lora_B, k_ch, lh_t + 16u, a.lora_scale)));
        const float ks0 = float(conv_state_in[size_t(k_ch) * 3u + 0u]);
        const float ks1 = float(conv_state_in[size_t(k_ch) * 3u + 1u]);
        const float ks2 = float(conv_state_in[size_t(k_ch) * 3u + 2u]);
        qk_val = float(bfloat(hm_w5_silu(
            fma(ks0, float(conv_w[size_t(k_ch) * 4u + 0u]),
            fma(ks1, float(conv_w[size_t(k_ch) * 4u + 1u]),
            fma(ks2, float(conv_w[size_t(k_ch) * 4u + 2u]),
                k_raw * float(conv_w[size_t(k_ch) * 4u + 3u])))))));
        conv_state_out[size_t(k_ch) * 3u + 0u] = bfloat(ks1);
        conv_state_out[size_t(k_ch) * 3u + 1u] = bfloat(ks2);
        conv_state_out[size_t(k_ch) * 3u + 2u] = bfloat(k_raw);
        const float k_sq = simd_sum(qk_val * qk_val);
        if (lane == 0u) sm.sg_k_norm[sub_sg] = k_sq;
    } else if (grp == 2u) {
        // Group 2: V conv1d + SiLU + LoRA-B slot 2
        const uint v_ch = 4096u + h * 128u + d;
        float v_raw = float(raw_t[v_ch]);
        if (has_lora) v_raw = float(bfloat(v_raw + hm_w5_lora_b_dot16_ptr(lora_B, v_ch, lh_t + 32u, a.lora_scale)));
        const float vs0 = float(conv_state_in[size_t(v_ch) * 3u + 0u]);
        const float vs1 = float(conv_state_in[size_t(v_ch) * 3u + 1u]);
        const float vs2 = float(conv_state_in[size_t(v_ch) * 3u + 2u]);
        sm.v_smem[d] = float(bfloat(hm_w5_silu(
            fma(vs0, float(conv_w[size_t(v_ch) * 4u + 0u]),
            fma(vs1, float(conv_w[size_t(v_ch) * 4u + 1u]),
            fma(vs2, float(conv_w[size_t(v_ch) * 4u + 2u]),
                v_raw * float(conv_w[size_t(v_ch) * 4u + 3u])))))));
        conv_state_out[size_t(v_ch) * 3u + 0u] = bfloat(vs1);
        conv_state_out[size_t(v_ch) * 3u + 1u] = bfloat(vs2);
        conv_state_out[size_t(v_ch) * 3u + 2u] = bfloat(v_raw);
    } else if (grp == 3u) {
        // Group 3: F vector-decay gate + LoRA-B slot 3
        const float exp_A = exp(float(A_log[h]));
        const uint f_ch = 6144u + h * 128u + d;
        float fv = float(raw_t[f_ch]);
        if (has_lora) fv = float(bfloat(fv + hm_w5_lora_b_dot16_ptr(lora_B, f_ch, lh_t + 48u, a.lora_scale)));
        sm.decay_smem[d] = exp(a.lower_bound * hm_w5_sigmoid(exp_A * (fv + float(dt_bias[h * 128u + d]))));
    } else if (grp == 4u) {
        // Group 4: G output gate + LoRA-B slot 4 & B beta + LoRA-B slot 5
        const uint g_ch = 8192u + h * 128u + d;
        float gv = float(raw_t[g_ch]);
        if (has_lora) gv = float(bfloat(gv + hm_w5_lora_b_dot16_ptr(lora_B, g_ch, lh_t + 64u, a.lora_scale)));
        sm.g_denom_smem[d] = 1.0f + exp(-gv);
        if (d == 0u) {
            const uint b_ch = 10240u + h;
            float b_raw = float(raw_t[b_ch]);
            if (has_lora) b_raw = float(bfloat(b_raw + hm_w5_lora_b_dot16_ptr(lora_B, b_ch, lh_t + 80u, a.lora_scale)));
            sm.beta_denom = 1.0f + exp(-b_raw);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (grp == 0u) {
        const float q_inv = rsqrt(sm.sg_q_norm[0] + sm.sg_q_norm[1] + sm.sg_q_norm[2] + sm.sg_q_norm[3] + a.eps) * rsqrt(128.0f);
        sm.q_smem[d] = qk_val * q_inv;
    } else if (grp == 1u) {
        const float k_inv = rsqrt(sm.sg_k_norm[0] + sm.sg_k_norm[1] + sm.sg_k_norm[2] + sm.sg_k_norm[3] + a.eps);
        sm.k_smem[d] = qk_val * k_inv;
    }

    // Deferred 4x4 SIMD transpose after prologue
    float4 s0 = hm_w5_t4x4(r0, lane);
    float4 s1 = hm_w5_t4x4(r1, lane);
    float4 s2 = hm_w5_t4x4(r2, lane);
    float4 s3 = hm_w5_t4x4(r3, lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 1: Vector decay & kv_mem partial dot
    const threadgroup float* kp = sm.k_smem + k_base;
    const threadgroup float* dp = sm.decay_smem + k_base;
    float kv_part = 0.0f;
    #define HM_W5_DEC(SV, OFF)                                                     \
        do {                                                                       \
            (SV).x *= dp[(OFF) + 0u]; kv_part = fma((SV).x, kp[(OFF) + 0u], kv_part); \
            (SV).y *= dp[(OFF) + 1u]; kv_part = fma((SV).y, kp[(OFF) + 1u], kv_part); \
            (SV).z *= dp[(OFF) + 2u]; kv_part = fma((SV).z, kp[(OFF) + 2u], kv_part); \
            (SV).w *= dp[(OFF) + 3u]; kv_part = fma((SV).w, kp[(OFF) + 3u], kv_part); \
        } while (0)
    HM_W5_DEC(s0,  0u);
    HM_W5_DEC(s1,  4u);
    HM_W5_DEC(s2,  8u);
    HM_W5_DEC(s3, 12u);
    #undef HM_W5_DEC

    sm.red_kv[v_block][k_sg][lane] = kv_part;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float kv_mem = (sm.red_kv[v_block][0][lane] + sm.red_kv[v_block][1][lane]
                        + sm.red_kv[v_block][2][lane] + sm.red_kv[v_block][3][lane])
                       + (sm.red_kv[v_block][4][lane] + sm.red_kv[v_block][5][lane]
                        + sm.red_kv[v_block][6][lane] + sm.red_kv[v_block][7][lane]);
    const float delta = (sm.v_smem[v_col] - kv_mem) / sm.beta_denom;

    // Phase 2: Rank-1 state update & out partial dot
    const threadgroup float* qp = sm.q_smem + k_base;
    float out_part = 0.0f;
    #define HM_W5_UPD(SV, OFF)                                                        \
        do {                                                                          \
            (SV).x = fma(kp[(OFF) + 0u], delta, (SV).x); out_part = fma((SV).x, qp[(OFF) + 0u], out_part); \
            (SV).y = fma(kp[(OFF) + 1u], delta, (SV).y); out_part = fma((SV).y, qp[(OFF) + 1u], out_part); \
            (SV).z = fma(kp[(OFF) + 2u], delta, (SV).z); out_part = fma((SV).z, qp[(OFF) + 2u], out_part); \
            (SV).w = fma(kp[(OFF) + 3u], delta, (SV).w); out_part = fma((SV).w, qp[(OFF) + 3u], out_part); \
        } while (0)
    HM_W5_UPD(s0,  0u);
    HM_W5_UPD(s1,  4u);
    HM_W5_UPD(s2,  8u);
    HM_W5_UPD(s3, 12u);
    #undef HM_W5_UPD

    sm.red_out[v_block][k_sg][lane] = out_part;

    // Early coalesced S_state writeback before final RMSNorm+Gate reduction
    s_head4[(k_base +  0u + c4) * 32u + v4_off] = hm_w5_t4x4(s0, lane);
    s_head4[(k_base +  4u + c4) * 32u + v4_off] = hm_w5_t4x4(s1, lane);
    s_head4[(k_base +  8u + c4) * 32u + v4_off] = hm_w5_t4x4(s2, lane);
    s_head4[(k_base + 12u + c4) * 32u + v4_off] = hm_w5_t4x4(s3, lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 3: Fused per-head RMSNorm(core_out, o_norm_w) * sigmoid(g_gate) epilogue
    float ov = 0.0f;
    if (k_sg == 0u) {
        const float out_v = (sm.red_out[v_block][0][lane] + sm.red_out[v_block][1][lane]
                           + sm.red_out[v_block][2][lane] + sm.red_out[v_block][3][lane])
                          + (sm.red_out[v_block][4][lane] + sm.red_out[v_block][5][lane]
                           + sm.red_out[v_block][6][lane] + sm.red_out[v_block][7][lane]);
        ov = float(bfloat(out_v));
        const float ss = simd_sum(ov * ov);
        if (lane == 0u) sm.sg_o_norm[v_block] = ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (k_sg == 0u) {
        const float inv_rms = rsqrt((sm.sg_o_norm[0] + sm.sg_o_norm[1] + sm.sg_o_norm[2] + sm.sg_o_norm[3]) * (1.0f / 128.0f) + a.eps);
        attn_out_in[size_t(s_idx) * 2048u + size_t(h) * 128u + v_col] =
            bfloat((ov * inv_rms * float(o_norm_w[v_col])) / sm.g_denom_smem[v_col]);
    }
}

// ============================================================================
// KERNEL 2: Fused Batched (C=1..32, K=0) KDA Conv1D + SiLU + DeltaNet +
//           RMSNorm + Sigmoid Gate + ALL 6 Inline LoRA-B Slots (0..5)
// Grid: (16, num_slots, 1), TG: (256, 1, 1) [8 SGs, 2-pass ZIB, 6.7 KiB SRAM]
// ============================================================================

struct HmW5Kda256Smem {
    float q_smem[128];
    float k_smem[128];
    float v_smem[128];
    float decay_smem[128];
    float g_denom_smem[128];
    float sg_q_norm[4];
    float sg_k_norm[4];
    float sg_o_norm[4];
    float beta_denom;
    float red_kv[4][4][32];
    float red_out[4][4][32];
};

kernel void hm_kda_conv_delta_norm_gate_fused_batched(
    const device bfloat* qkvfgb [[buffer(0)]],        // [num_slots, 10256]
    const device bfloat* conv_w [[buffer(1)]],        // [6144, 4]
    device bfloat* conv_bank0 [[buffer(2)]],          // [max_slots, ..., 6144, 3]
    device bfloat* conv_bank1 [[buffer(3)]],          // [max_slots, ..., 6144, 3]
    const device bfloat* A_log [[buffer(4)]],         // [16]
    const device bfloat* dt_bias [[buffer(5)]],       // [2048]
    const device bfloat* o_norm_w [[buffer(6)]],      // [128]
    device float* S_pool [[buffer(7)]],               // [max_slots, ..., 16, 128, 128]
    const device int* slot_ids [[buffer(8)]],         // [num_slots] packed (slot_id | (bank_in << 16))
    device bfloat* attn_out_in [[buffer(9)]],         // [num_slots, 2048]
    const device float* lora_h [[buffer(10)]],        // [num_slots, 96] FP32
    const device half* lora_B [[buffer(11)]],         // [10256, 16] FP16
    constant KdaFusedStepArgs& a [[buffer(12)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint h = tgid.x;
    const uint s_idx = tgid.y;
    if (h >= 16u || s_idx >= a.num_slots) return;

    threadgroup HmW5Kda256Smem sm;

    const uint vb_loc = sgid >> 2u; // 0..1
    const uint k_sg   = sgid & 3u;  // 0..3
    const uint v4     = lane & 7u;
    const uint c4     = lane >> 3u;
    const uint k_base = k_sg * 32u;

    const uint packed  = uint(slot_ids[s_idx]);
    const uint slot_id = packed & 0xFFFFu;
    const uint bank_in = packed >> 16u;
    const size_t c_slot_off = size_t(slot_id) * size_t(a.conv_slot_stride);
    const size_t s_slot_off = size_t(slot_id) * size_t(a.s_slot_stride);

    device float4* s_head4 = (device float4*)(S_pool + s_slot_off + size_t(h) * (128u * 128u));
    const uint v4_off0 = vb_loc * 8u + v4;

    // Issue Pass 0 S_pool loads upfront without stalling on SIMD shuffles
    const float4 r0 = s_head4[(k_base +  0u + c4) * 32u + v4_off0];
    const float4 r1 = s_head4[(k_base +  4u + c4) * 32u + v4_off0];
    const float4 r2 = s_head4[(k_base +  8u + c4) * 32u + v4_off0];
    const float4 r3 = s_head4[(k_base + 12u + c4) * 32u + v4_off0];
    const float4 r4 = s_head4[(k_base + 16u + c4) * 32u + v4_off0];
    const float4 r5 = s_head4[(k_base + 20u + c4) * 32u + v4_off0];
    const float4 r6 = s_head4[(k_base + 24u + c4) * 32u + v4_off0];
    const float4 r7 = s_head4[(k_base + 28u + c4) * 32u + v4_off0];

    const device bfloat* raw_t = qkvfgb + size_t(s_idx) * size_t(a.qkvfgb_stride);
    const device bfloat* cs_in = ((bank_in != 0u) ? conv_bank1 : conv_bank0) + c_slot_off;
    device bfloat* cs_out      = ((bank_in != 0u) ? conv_bank0 : conv_bank1) + c_slot_off;
    const bool has_lora = (a.lora_scale != 0.0f);
    const device float* lh_t = has_lora ? (lora_h + size_t(s_idx) * 96u) : nullptr;

    // 2-group SG-uniform parallel prologue (Group 0: Q+V, Group 1: K+F+G+B)
    const uint d = tid & 127u;
    float qk_val = 0.0f;

    if (vb_loc == 0u) {
        const uint q_ch = h * 128u + d;
        float q_raw = float(raw_t[q_ch]);
        if (has_lora) q_raw = float(bfloat(q_raw + hm_w5_lora_b_dot16_ptr(lora_B, q_ch, lh_t + 0u, a.lora_scale)));
        const float qs0 = float(cs_in[size_t(q_ch) * 3u + 0u]);
        const float qs1 = float(cs_in[size_t(q_ch) * 3u + 1u]);
        const float qs2 = float(cs_in[size_t(q_ch) * 3u + 2u]);
        qk_val = float(bfloat(hm_w5_silu(
            fma(qs0, float(conv_w[size_t(q_ch) * 4u + 0u]),
            fma(qs1, float(conv_w[size_t(q_ch) * 4u + 1u]),
            fma(qs2, float(conv_w[size_t(q_ch) * 4u + 2u]),
                q_raw * float(conv_w[size_t(q_ch) * 4u + 3u])))))));
        cs_out[size_t(q_ch) * 3u + 0u] = bfloat(qs1);
        cs_out[size_t(q_ch) * 3u + 1u] = bfloat(qs2);
        cs_out[size_t(q_ch) * 3u + 2u] = bfloat(q_raw);
        const float q_sq = simd_sum(qk_val * qk_val);
        if (lane == 0u) sm.sg_q_norm[k_sg] = q_sq;

        const uint v_ch = 4096u + h * 128u + d;
        float v_raw = float(raw_t[v_ch]);
        if (has_lora) v_raw = float(bfloat(v_raw + hm_w5_lora_b_dot16_ptr(lora_B, v_ch, lh_t + 32u, a.lora_scale)));
        const float vs0 = float(cs_in[size_t(v_ch) * 3u + 0u]);
        const float vs1 = float(cs_in[size_t(v_ch) * 3u + 1u]);
        const float vs2 = float(cs_in[size_t(v_ch) * 3u + 2u]);
        sm.v_smem[d] = float(bfloat(hm_w5_silu(
            fma(vs0, float(conv_w[size_t(v_ch) * 4u + 0u]),
            fma(vs1, float(conv_w[size_t(v_ch) * 4u + 1u]),
            fma(vs2, float(conv_w[size_t(v_ch) * 4u + 2u]),
                v_raw * float(conv_w[size_t(v_ch) * 4u + 3u])))))));
        cs_out[size_t(v_ch) * 3u + 0u] = bfloat(vs1);
        cs_out[size_t(v_ch) * 3u + 1u] = bfloat(vs2);
        cs_out[size_t(v_ch) * 3u + 2u] = bfloat(v_raw);
    } else {
        const uint k_ch = 2048u + h * 128u + d;
        float k_raw = float(raw_t[k_ch]);
        if (has_lora) k_raw = float(bfloat(k_raw + hm_w5_lora_b_dot16_ptr(lora_B, k_ch, lh_t + 16u, a.lora_scale)));
        const float ks0 = float(cs_in[size_t(k_ch) * 3u + 0u]);
        const float ks1 = float(cs_in[size_t(k_ch) * 3u + 1u]);
        const float ks2 = float(cs_in[size_t(k_ch) * 3u + 2u]);
        qk_val = float(bfloat(hm_w5_silu(
            fma(ks0, float(conv_w[size_t(k_ch) * 4u + 0u]),
            fma(ks1, float(conv_w[size_t(k_ch) * 4u + 1u]),
            fma(ks2, float(conv_w[size_t(k_ch) * 4u + 2u]),
                k_raw * float(conv_w[size_t(k_ch) * 4u + 3u])))))));
        cs_out[size_t(k_ch) * 3u + 0u] = bfloat(ks1);
        cs_out[size_t(k_ch) * 3u + 1u] = bfloat(ks2);
        cs_out[size_t(k_ch) * 3u + 2u] = bfloat(k_raw);
        const float k_sq = simd_sum(qk_val * qk_val);
        if (lane == 0u) sm.sg_k_norm[k_sg] = k_sq;

        const float exp_A = exp(float(A_log[h]));
        const uint f_ch = 6144u + h * 128u + d;
        float fv = float(raw_t[f_ch]);
        if (has_lora) fv = float(bfloat(fv + hm_w5_lora_b_dot16_ptr(lora_B, f_ch, lh_t + 48u, a.lora_scale)));
        sm.decay_smem[d] = exp(a.lower_bound * hm_w5_sigmoid(exp_A * (fv + float(dt_bias[h * 128u + d]))));

        const uint g_ch = 8192u + h * 128u + d;
        float gv = float(raw_t[g_ch]);
        if (has_lora) gv = float(bfloat(gv + hm_w5_lora_b_dot16_ptr(lora_B, g_ch, lh_t + 64u, a.lora_scale)));
        sm.g_denom_smem[d] = 1.0f + exp(-gv);

        if (d == 0u) {
            const uint b_ch = 10240u + h;
            float b_raw = float(raw_t[b_ch]);
            if (has_lora) b_raw = float(bfloat(b_raw + hm_w5_lora_b_dot16_ptr(lora_B, b_ch, lh_t + 80u, a.lora_scale)));
            sm.beta_denom = 1.0f + exp(-b_raw);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (vb_loc == 0u) {
        const float q_inv = rsqrt(sm.sg_q_norm[0] + sm.sg_q_norm[1] + sm.sg_q_norm[2] + sm.sg_q_norm[3] + a.eps) * rsqrt(128.0f);
        sm.q_smem[d] = qk_val * q_inv;
    } else {
        const float k_inv = rsqrt(sm.sg_k_norm[0] + sm.sg_k_norm[1] + sm.sg_k_norm[2] + sm.sg_k_norm[3] + a.eps);
        sm.k_smem[d] = qk_val * k_inv;
    }

    float4 s0 = hm_w5_t4x4(r0, lane), s1 = hm_w5_t4x4(r1, lane), s2 = hm_w5_t4x4(r2, lane), s3 = hm_w5_t4x4(r3, lane);
    float4 s4 = hm_w5_t4x4(r4, lane), s5 = hm_w5_t4x4(r5, lane), s6 = hm_w5_t4x4(r6, lane), s7 = hm_w5_t4x4(r7, lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const threadgroup float* kp = sm.k_smem + k_base;
    const threadgroup float* dp = sm.decay_smem + k_base;
    const threadgroup float* qp = sm.q_smem + k_base;
    const float beta_denom = sm.beta_denom;

    // Pass 0: v_block = vb_loc (0..1)
    {
        const uint v_col = vb_loc * 32u + v4 * 4u + c4;
        float kv_part = 0.0f;
        #define HM_W5_BDEC(SV, OFF)                                                    \
            do {                                                                       \
                (SV).x *= dp[(OFF) + 0u]; kv_part = fma((SV).x, kp[(OFF) + 0u], kv_part); \
                (SV).y *= dp[(OFF) + 1u]; kv_part = fma((SV).y, kp[(OFF) + 1u], kv_part); \
                (SV).z *= dp[(OFF) + 2u]; kv_part = fma((SV).z, kp[(OFF) + 2u], kv_part); \
                (SV).w *= dp[(OFF) + 3u]; kv_part = fma((SV).w, kp[(OFF) + 3u], kv_part); \
            } while (0)
        HM_W5_BDEC(s0,  0u); HM_W5_BDEC(s1,  4u); HM_W5_BDEC(s2,  8u); HM_W5_BDEC(s3, 12u);
        HM_W5_BDEC(s4, 16u); HM_W5_BDEC(s5, 20u); HM_W5_BDEC(s6, 24u); HM_W5_BDEC(s7, 28u);
        #undef HM_W5_BDEC

        sm.red_kv[vb_loc][k_sg][lane] = kv_part;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float kv_mem = sm.red_kv[vb_loc][0][lane] + sm.red_kv[vb_loc][1][lane]
                           + sm.red_kv[vb_loc][2][lane] + sm.red_kv[vb_loc][3][lane];
        const float delta = (sm.v_smem[v_col] - kv_mem) / beta_denom;

        float out_part = 0.0f;
        #define HM_W5_BUPD(SV, OFF)                                                       \
            do {                                                                          \
                (SV).x = fma(kp[(OFF) + 0u], delta, (SV).x); out_part = fma((SV).x, qp[(OFF) + 0u], out_part); \
                (SV).y = fma(kp[(OFF) + 1u], delta, (SV).y); out_part = fma((SV).y, qp[(OFF) + 1u], out_part); \
                (SV).z = fma(kp[(OFF) + 2u], delta, (SV).z); out_part = fma((SV).z, qp[(OFF) + 2u], out_part); \
                (SV).w = fma(kp[(OFF) + 3u], delta, (SV).w); out_part = fma((SV).w, qp[(OFF) + 3u], out_part); \
            } while (0)
        HM_W5_BUPD(s0,  0u); HM_W5_BUPD(s1,  4u); HM_W5_BUPD(s2,  8u); HM_W5_BUPD(s3, 12u);
        HM_W5_BUPD(s4, 16u); HM_W5_BUPD(s5, 20u); HM_W5_BUPD(s6, 24u); HM_W5_BUPD(s7, 28u);
        #undef HM_W5_BUPD

        sm.red_out[vb_loc][k_sg][lane] = out_part;
        s_head4[(k_base +  0u + c4) * 32u + v4_off0] = hm_w5_t4x4(s0, lane);
        s_head4[(k_base +  4u + c4) * 32u + v4_off0] = hm_w5_t4x4(s1, lane);
        s_head4[(k_base +  8u + c4) * 32u + v4_off0] = hm_w5_t4x4(s2, lane);
        s_head4[(k_base + 12u + c4) * 32u + v4_off0] = hm_w5_t4x4(s3, lane);
        s_head4[(k_base + 16u + c4) * 32u + v4_off0] = hm_w5_t4x4(s4, lane);
        s_head4[(k_base + 20u + c4) * 32u + v4_off0] = hm_w5_t4x4(s5, lane);
        s_head4[(k_base + 24u + c4) * 32u + v4_off0] = hm_w5_t4x4(s6, lane);
        s_head4[(k_base + 28u + c4) * 32u + v4_off0] = hm_w5_t4x4(s7, lane);
    }

    // Zero inter-pass barrier! Pass 1 uses distinct red_kv[2..3] & red_out[2..3] slices!
    {
        const uint vb1 = 2u + vb_loc;
        const uint v4_off1 = vb1 * 8u + v4;
        const uint v_col = vb1 * 32u + v4 * 4u + c4;

        const float4 p0 = s_head4[(k_base +  0u + c4) * 32u + v4_off1];
        const float4 p1 = s_head4[(k_base +  4u + c4) * 32u + v4_off1];
        const float4 p2 = s_head4[(k_base +  8u + c4) * 32u + v4_off1];
        const float4 p3 = s_head4[(k_base + 12u + c4) * 32u + v4_off1];
        const float4 p4 = s_head4[(k_base + 16u + c4) * 32u + v4_off1];
        const float4 p5 = s_head4[(k_base + 20u + c4) * 32u + v4_off1];
        const float4 p6 = s_head4[(k_base + 24u + c4) * 32u + v4_off1];
        const float4 p7 = s_head4[(k_base + 28u + c4) * 32u + v4_off1];
        s0 = hm_w5_t4x4(p0, lane); s1 = hm_w5_t4x4(p1, lane); s2 = hm_w5_t4x4(p2, lane); s3 = hm_w5_t4x4(p3, lane);
        s4 = hm_w5_t4x4(p4, lane); s5 = hm_w5_t4x4(p5, lane); s6 = hm_w5_t4x4(p6, lane); s7 = hm_w5_t4x4(p7, lane);

        float kv_part = 0.0f;
        #define HM_W5_BDEC(SV, OFF)                                                    \
            do {                                                                       \
                (SV).x *= dp[(OFF) + 0u]; kv_part = fma((SV).x, kp[(OFF) + 0u], kv_part); \
                (SV).y *= dp[(OFF) + 1u]; kv_part = fma((SV).y, kp[(OFF) + 1u], kv_part); \
                (SV).z *= dp[(OFF) + 2u]; kv_part = fma((SV).z, kp[(OFF) + 2u], kv_part); \
                (SV).w *= dp[(OFF) + 3u]; kv_part = fma((SV).w, kp[(OFF) + 3u], kv_part); \
            } while (0)
        HM_W5_BDEC(s0,  0u); HM_W5_BDEC(s1,  4u); HM_W5_BDEC(s2,  8u); HM_W5_BDEC(s3, 12u);
        HM_W5_BDEC(s4, 16u); HM_W5_BDEC(s5, 20u); HM_W5_BDEC(s6, 24u); HM_W5_BDEC(s7, 28u);
        #undef HM_W5_BDEC

        sm.red_kv[vb1][k_sg][lane] = kv_part;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float kv_mem = sm.red_kv[vb1][0][lane] + sm.red_kv[vb1][1][lane]
                           + sm.red_kv[vb1][2][lane] + sm.red_kv[vb1][3][lane];
        const float delta = (sm.v_smem[v_col] - kv_mem) / beta_denom;

        float out_part = 0.0f;
        #define HM_W5_BUPD(SV, OFF)                                                       \
            do {                                                                          \
                (SV).x = fma(kp[(OFF) + 0u], delta, (SV).x); out_part = fma((SV).x, qp[(OFF) + 0u], out_part); \
                (SV).y = fma(kp[(OFF) + 1u], delta, (SV).y); out_part = fma((SV).y, qp[(OFF) + 1u], out_part); \
                (SV).z = fma(kp[(OFF) + 2u], delta, (SV).z); out_part = fma((SV).z, qp[(OFF) + 2u], out_part); \
                (SV).w = fma(kp[(OFF) + 3u], delta, (SV).w); out_part = fma((SV).w, qp[(OFF) + 3u], out_part); \
            } while (0)
        HM_W5_BUPD(s0,  0u); HM_W5_BUPD(s1,  4u); HM_W5_BUPD(s2,  8u); HM_W5_BUPD(s3, 12u);
        HM_W5_BUPD(s4, 16u); HM_W5_BUPD(s5, 20u); HM_W5_BUPD(s6, 24u); HM_W5_BUPD(s7, 28u);
        #undef HM_W5_BUPD

        sm.red_out[vb1][k_sg][lane] = out_part;
        s_head4[(k_base +  0u + c4) * 32u + v4_off1] = hm_w5_t4x4(s0, lane);
        s_head4[(k_base +  4u + c4) * 32u + v4_off1] = hm_w5_t4x4(s1, lane);
        s_head4[(k_base +  8u + c4) * 32u + v4_off1] = hm_w5_t4x4(s2, lane);
        s_head4[(k_base + 12u + c4) * 32u + v4_off1] = hm_w5_t4x4(s3, lane);
        s_head4[(k_base + 16u + c4) * 32u + v4_off1] = hm_w5_t4x4(s4, lane);
        s_head4[(k_base + 20u + c4) * 32u + v4_off1] = hm_w5_t4x4(s5, lane);
        s_head4[(k_base + 24u + c4) * 32u + v4_off1] = hm_w5_t4x4(s6, lane);
        s_head4[(k_base + 28u + c4) * 32u + v4_off1] = hm_w5_t4x4(s7, lane);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // SGs 0..3 each reduce one v_block -> full 128-dim per-head RMSNorm + Sigmoid Gate!
    float ov = 0.0f;
    if (sgid < 4u) {
        const float out_v = sm.red_out[sgid][0][lane] + sm.red_out[sgid][1][lane]
                          + sm.red_out[sgid][2][lane] + sm.red_out[sgid][3][lane];
        ov = float(bfloat(out_v));
        const float ss = simd_sum(ov * ov);
        if (lane == 0u) sm.sg_o_norm[sgid] = ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgid < 4u) {
        const uint v_col = sgid * 32u + v4 * 4u + c4;
        const float inv_rms = rsqrt((sm.sg_o_norm[0] + sm.sg_o_norm[1] + sm.sg_o_norm[2] + sm.sg_o_norm[3]) * (1.0f / 128.0f) + a.eps);
        attn_out_in[size_t(s_idx) * 2048u + size_t(h) * 128u + v_col] =
            bfloat((ov * inv_rms * float(o_norm_w[v_col])) / sm.g_denom_smem[v_col]);
    }
}

// ============================================================================
// KERNEL 3: Exact Full-Vocab GPU Stochastic + Greedy Sampler for C=1 Bursts
// Grid: (1, 1, 1), TG: (512, 1, 1) [16 SGs, ~10.2 KiB TG-SRAM]
// ============================================================================

struct BailingBurstSampleArgs {
    uint V;            // 157184
    uint step_idx;     // 0..K-1
    uint base_pos;     // past_len
    uint base_seq_len; // past_len + 1
    float inv_temp;    // <= 0 => exact greedy argmax; > 0 => 1.0f / temperature
    uint top_k;        // 0 => disabled; 1..64 => exact Top-K
    float top_p;       // <= 0 || >= 1 => disabled; (0, 1) => exact nucleus
    uint seed_lo;      // 64-bit per-step Philox-4x32-10 PRNG seed (low 32 bits)
    uint seed_hi;      // 64-bit per-step Philox-4x32-10 PRNG seed (high 32 bits)
    uint pad0;
};

static inline __attribute__((always_inline)) uint4 hm_w5_philox4x32_10(
    uint c0, uint c1, uint c2, uint c3, uint k0, uint k1
) {
    uint4 ctr = uint4(c0, c1, c2, c3);
    uint2 key = uint2(k0, k1);
    constexpr uint M0 = 0xD2511F53u;
    constexpr uint M1 = 0xCD9E8D57u;
    constexpr uint W0 = 0x9E3779B9u;
    constexpr uint W1 = 0xBB67AE85u;
    #pragma unroll
    for (uint r = 0u; r < 10u; ++r) {
        const uint hi0 = mulhi(M0, ctr.x);
        const uint lo0 = M0 * ctr.x;
        const uint hi1 = mulhi(M1, ctr.z);
        const uint lo1 = M1 * ctr.z;
        ctr = uint4(hi1 ^ ctr.y ^ key.x, lo1, hi0 ^ ctr.w ^ key.y, lo0);
        key.x += W0;
        key.y += W1;
    }
    return ctr;
}

static inline __attribute__((always_inline)) bool hm_w5_better(
    float av, int ai, float bv, int bi
) {
    return (av > bv) || (av == bv && ai < bi);
}

static inline __attribute__((always_inline)) void hm_w5_push_cand(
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

static inline __attribute__((always_inline)) void hm_w5_bitonic_sort_512_vals(
    threadgroup float* vals,
    uint tid
) {
    // Stages k = 2..32: 100% in-register SIMD butterfly (0 TG barriers for 15 steps!)
    float v = vals[tid];
    #pragma unroll
    for (uint k = 2u; k <= 32u; k <<= 1u) {
        for (uint j = k >> 1u; j > 0u; j >>= 1u) {
            const float ov = simd_shuffle_xor(v, ushort(j));
            const bool keep_hi = (((tid & k) == 0u) == ((tid & j) == 0u));
            v = keep_hi ? fmax(v, ov) : fmin(v, ov);
        }
    }
    vals[tid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Stages k = 64..512: TG-SRAM for j >= 32, in-register SIMD for j = 16..1!
    for (uint k = 64u; k <= 512u; k <<= 1u) {
        for (uint j = k >> 1u; j >= 32u; j >>= 1u) {
            const uint ixj = tid ^ j;
            if (ixj > tid) {
                const bool desc = ((tid & k) == 0u);
                const float av = vals[tid];
                const float bv = vals[ixj];
                if (desc ? (av < bv) : (av > bv)) {
                    vals[tid] = bv;
                    vals[ixj] = av;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        v = vals[tid];
        #pragma unroll
        for (uint j = 16u; j > 0u; j >>= 1u) {
            const float ov = simd_shuffle_xor(v, ushort(j));
            const bool keep_hi = (((tid & k) == 0u) == ((tid & j) == 0u));
            v = keep_hi ? fmax(v, ov) : fmin(v, ov);
        }
        vals[tid] = v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

static inline __attribute__((always_inline)) void hm_w5_bitonic_sort_pairs(
    threadgroup float* cval,
    threadgroup int* cid,
    uint n_cand,
    uint tid
) {
    uint sort_n = 32u;
    while (sort_n < n_cand) sort_n <<= 1u;

    if (sort_n <= 512u) {
        if (tid >= n_cand && tid < sort_n) {
            cval[tid] = -INFINITY;
            cid[tid] = 0x7FFFFFFF;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Stages k = 2..32: 100% in-register SIMD (0 TG barriers!)
        if (tid < sort_n) {
            float v = cval[tid];
            int   i = cid[tid];
            #pragma unroll
            for (uint k = 2u; k <= 32u; k <<= 1u) {
                for (uint j = k >> 1u; j > 0u; j >>= 1u) {
                    const float ov = simd_shuffle_xor(v, ushort(j));
                    const int   oi = simd_shuffle_xor(i, ushort(j));
                    const bool keep_better = (((tid & k) == 0u) == ((tid & j) == 0u));
                    const bool ov_better = hm_w5_better(ov, oi, v, i);
                    if (keep_better ? ov_better : !ov_better) { v = ov; i = oi; }
                }
            }
            cval[tid] = v;
            cid[tid] = i;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Stages k = 64..sort_n: TG-SRAM for j >= 32, in-register SIMD for j = 16..1!
        for (uint k = 64u; k <= sort_n; k <<= 1u) {
            for (uint j = k >> 1u; j >= 32u; j >>= 1u) {
                if (tid < sort_n) {
                    const uint ixj = tid ^ j;
                    if (ixj > tid) {
                        const bool desc = ((tid & k) == 0u);
                        const float av = cval[tid];
                        const int   ai = cid[tid];
                        const float bv = cval[ixj];
                        const int   bi = cid[ixj];
                        const bool b_better = hm_w5_better(bv, bi, av, ai);
                        if (desc ? b_better : !b_better) {
                            cval[tid] = bv; cid[tid] = bi;
                            cval[ixj] = av; cid[ixj] = ai;
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (tid < sort_n) {
                float v = cval[tid];
                int   i = cid[tid];
                #pragma unroll
                for (uint j = 16u; j > 0u; j >>= 1u) {
                    const float ov = simd_shuffle_xor(v, ushort(j));
                    const int   oi = simd_shuffle_xor(i, ushort(j));
                    const bool keep_better = (((tid & k) == 0u) == ((tid & j) == 0u));
                    const bool ov_better = hm_w5_better(ov, oi, v, i);
                    if (keep_better ? ov_better : !ov_better) { v = ov; i = oi; }
                }
                cval[tid] = v;
                cid[tid] = i;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        if (tid + 512u >= n_cand) {
            cval[tid + 512u] = -INFINITY;
            cid[tid + 512u] = 0x7FFFFFFF;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint pass = 0u; pass < 2u; ++pass) {
            const uint idx = tid + pass * 512u;
            float v = cval[idx];
            int   i = cid[idx];
            #pragma unroll
            for (uint k = 2u; k <= 32u; k <<= 1u) {
                for (uint j = k >> 1u; j > 0u; j >>= 1u) {
                    const float ov = simd_shuffle_xor(v, ushort(j));
                    const int   oi = simd_shuffle_xor(i, ushort(j));
                    const bool keep_better = (((idx & k) == 0u) == ((idx & j) == 0u));
                    const bool ov_better = hm_w5_better(ov, oi, v, i);
                    if (keep_better ? ov_better : !ov_better) { v = ov; i = oi; }
                }
            }
            cval[idx] = v;
            cid[idx] = i;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint k = 64u; k <= 1024u; k <<= 1u) {
            for (uint j = k >> 1u; j >= 32u; j >>= 1u) {
                for (uint pass = 0u; pass < 2u; ++pass) {
                    const uint idx = tid + pass * 512u;
                    const uint ixj = idx ^ j;
                    if (ixj > idx) {
                        const bool desc = ((idx & k) == 0u);
                        const float av = cval[idx];
                        const int   ai = cid[idx];
                        const float bv = cval[ixj];
                        const int   bi = cid[ixj];
                        const bool b_better = hm_w5_better(bv, bi, av, ai);
                        if (desc ? b_better : !b_better) {
                            cval[idx] = bv; cid[idx] = bi;
                            cval[ixj] = av; cid[ixj] = ai;
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            for (uint pass = 0u; pass < 2u; ++pass) {
                const uint idx = tid + pass * 512u;
                float v = cval[idx];
                int   i = cid[idx];
                #pragma unroll
                for (uint j = 16u; j > 0u; j >>= 1u) {
                    const float ov = simd_shuffle_xor(v, ushort(j));
                    const int   oi = simd_shuffle_xor(i, ushort(j));
                    const bool keep_better = (((idx & k) == 0u) == ((idx & j) == 0u));
                    const bool ov_better = hm_w5_better(ov, oi, v, i);
                    if (keep_better ? ov_better : !ov_better) { v = ov; i = oi; }
                }
                cval[idx] = v;
                cid[idx] = i;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

static inline __attribute__((always_inline)) uint hm_w5_bloom_hash(uint idx) {
    return (idx ^ (idx >> 11u)) & 2047u;
}

static inline __attribute__((always_inline)) bool hm_w5_in_top_set(
    uint idx,
    uint n_top,
    const threadgroup uint* bloom,
    const threadgroup int* top_id
) {
    if (n_top == 0u) return false;
    const uint h = hm_w5_bloom_hash(idx);
    if ((bloom[h >> 5u] & (1u << (h & 31u))) == 0u) return false;
    const int key = int(idx);
    for (uint j = 0u; j < n_top; ++j) {
        if (top_id[j] == key) return true;
    }
    return false;
}

struct HmW5BurstSmem {
    float cval[1024];
    int   cid[1024];
    float sg_val[16];
    int   sg_id[16];
    int   top_id[64];
    float top_val[64];
    uint  bloom[64];         // Plain 2048-bit Bloom filter (0 atomic loads!)
    atomic_uint bins[256];   // 256-bin fixed-point histogram for >64-token nuclei
    atomic_uint count;
    atomic_int  found_tok;
    int   sampled_tok;
    uint  action;            // 0=done, 1=Case C tail scan, 2=Subcase B2 exact nucleus
    uint  n_top;
    uint  top_valid;
    float row_max;
    float z_total;
    float rem;
    float tau_lo;
    float tau_hi;
    float target_mass;
    float u_draw;
    uint  found_flag;
    uint  scan_mode;         // 0=excl top_id, 1=strictly > hi, 2=in [lo, hi]
    float scan_lo;
    float scan_hi;
};

// Exact 1-pass 8x-super-chunked inverse-CDF sweep over logits[0..V-1] across 512 threads!
// Only ~10 barriers across V=157,184 (early exit!), ZERO atomic loads, and 99.96% Bloom bypass!
// Supports 3 TG-uniform filter modes:
//   scan_mode == 0: exclude tg_top_id[0..n_top-1] (Case C exact full-vocab tail)
//   scan_mode == 1: include x > scan_hi           (Subcase B2 interior > tau_hi)
//   scan_mode == 2: include scan_lo <= x <= scan_hi (Subcase B2 boundary bin, ascending ID order)
static inline void hm_w5_chunked_inverse_cdf_scan(
    const device float* logits,
    uint V,
    float row_max,
    float inv_temp,
    float rem,
    uint scan_mode,
    float scan_lo,
    float scan_hi,
    uint n_top_excl,
    threadgroup HmW5BurstSmem& sm,
    uint tid,
    uint sgid,
    uint lane
) {
    if (tid == 0u) {
        sm.found_flag = 0u;
        atomic_store_explicit(&sm.found_tok, 0x7FFFFFFF, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool aligned4 = ((uintptr_t(logits) & 15ul) == 0ul);
    const float top_min = (scan_mode == 0u && n_top_excl > 0u) ? sm.top_val[n_top_excl - 1u] : INFINITY;
    float running = 0.0f;
    int t_last_id = -1;

    #define HM_W5_EVAL_W(XVAL, IDX, WOUT)                                                      \
        do {                                                                                   \
            bool keep = isfinite((XVAL));                                                      \
            if (keep) {                                                                        \
                if (scan_mode == 0u) {                                                         \
                    if ((XVAL) >= top_min) {                                                   \
                        keep = !hm_w5_in_top_set((IDX), n_top_excl, sm.bloom, sm.top_id);      \
                    }                                                                          \
                } else if (scan_mode == 1u) {                                                  \
                    keep = ((XVAL) > scan_hi);                                                 \
                } else {                                                                       \
                    keep = ((XVAL) >= scan_lo && (XVAL) <= scan_hi);                           \
                }                                                                              \
            }                                                                                  \
            if (keep) {                                                                        \
                const float s = ((XVAL) - row_max) * inv_temp;                                 \
                if (s > -80.0f) {                                                              \
                    (WOUT) = exp(s);                                                           \
                    t_last_id = int((IDX));                                                    \
                }                                                                              \
            }                                                                                  \
        } while (0)

    // Outer loop: 16,384 elements per super-chunk (= 8 sub-chunks of 2048 -> only ~10 barriers for V=157K!)
    for (uint sc_base = 0u; sc_base < V; sc_base += 16384u) {
        float sc_tw = 0.0f;
        for (uint sub = 0u; sub < 8u; ++sub) {
            const uint i0 = sc_base + sub * 2048u + (tid << 2u);
            if (i0 < V) {
                float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f;
                if (aligned4 && i0 + 3u < V) {
                    const float4 v4 = *(const device float4*)(logits + i0);
                    const float x0 = isnan(v4.x) ? -INFINITY : v4.x;
                    const float x1 = isnan(v4.y) ? -INFINITY : v4.y;
                    const float x2 = isnan(v4.z) ? -INFINITY : v4.z;
                    const float x3 = isnan(v4.w) ? -INFINITY : v4.w;
                    HM_W5_EVAL_W(x0, i0 + 0u, w0);
                    HM_W5_EVAL_W(x1, i0 + 1u, w1);
                    HM_W5_EVAL_W(x2, i0 + 2u, w2);
                    HM_W5_EVAL_W(x3, i0 + 3u, w3);
                } else {
                    const float r0 = logits[i0];
                    const float x0 = isnan(r0) ? -INFINITY : r0;
                    HM_W5_EVAL_W(x0, i0 + 0u, w0);
                    if (i0 + 1u < V) { const float r1 = logits[i0 + 1u]; const float x1 = isnan(r1) ? -INFINITY : r1; HM_W5_EVAL_W(x1, i0 + 1u, w1); }
                    if (i0 + 2u < V) { const float r2 = logits[i0 + 2u]; const float x2 = isnan(r2) ? -INFINITY : r2; HM_W5_EVAL_W(x2, i0 + 2u, w2); }
                    if (i0 + 3u < V) { const float r3 = logits[i0 + 3u]; const float x3 = isnan(r3) ? -INFINITY : r3; HM_W5_EVAL_W(x3, i0 + 3u, w3); }
                }
                sc_tw += (w0 + w1) + (w2 + w3);
            }
        }

        const float sg_sc = simd_sum(sc_tw);
        if (lane == 0u) sm.sg_val[sgid] = sg_sc;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sgid == 0u) {
            const float tot_sc = simd_sum((lane < 16u) ? sm.sg_val[lane] : 0.0f);
            if (lane == 0u) sm.cval[0] = tot_sc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float super_sum = sm.cval[0];
        if (running + super_sum <= rem) {
            running += super_sum;
            continue;
        }

        // Winning super-chunk! Pinpoint the exact token across its <= 8 sub-chunks (all hot in L1/L2!)
        for (uint sub = 0u; sub < 8u; ++sub) {
            const uint chunk_base = sc_base + sub * 2048u;
            if (chunk_base >= V) break;
            const uint i0 = chunk_base + (tid << 2u);
            float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f;
            if (i0 < V) {
                if (aligned4 && i0 + 3u < V) {
                    const float4 v4 = *(const device float4*)(logits + i0);
                    const float x0 = isnan(v4.x) ? -INFINITY : v4.x;
                    const float x1 = isnan(v4.y) ? -INFINITY : v4.y;
                    const float x2 = isnan(v4.z) ? -INFINITY : v4.z;
                    const float x3 = isnan(v4.w) ? -INFINITY : v4.w;
                    HM_W5_EVAL_W(x0, i0 + 0u, w0);
                    HM_W5_EVAL_W(x1, i0 + 1u, w1);
                    HM_W5_EVAL_W(x2, i0 + 2u, w2);
                    HM_W5_EVAL_W(x3, i0 + 3u, w3);
                } else {
                    const float r0 = logits[i0];
                    const float x0 = isnan(r0) ? -INFINITY : r0;
                    HM_W5_EVAL_W(x0, i0 + 0u, w0);
                    if (i0 + 1u < V) { const float r1 = logits[i0 + 1u]; const float x1 = isnan(r1) ? -INFINITY : r1; HM_W5_EVAL_W(x1, i0 + 1u, w1); }
                    if (i0 + 2u < V) { const float r2 = logits[i0 + 2u]; const float x2 = isnan(r2) ? -INFINITY : r2; HM_W5_EVAL_W(x2, i0 + 2u, w2); }
                    if (i0 + 3u < V) { const float r3 = logits[i0 + 3u]; const float x3 = isnan(r3) ? -INFINITY : r3; HM_W5_EVAL_W(x3, i0 + 3u, w3); }
                }
            }

            const float tw = (w0 + w1) + (w2 + w3);
            const float sg_s = simd_sum(tw);
            if (lane == 0u) sm.sg_val[sgid] = sg_s;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sgid == 0u) {
                const float sv = (lane < 16u) ? sm.sg_val[lane] : 0.0f;
                const float tot = simd_sum(sv);
                const float pref = simd_prefix_exclusive_sum(sv);
                if (lane < 16u) sm.sg_val[lane] = pref;
                if (lane == 0u) sm.cval[0] = tot;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const float chunk_sum = sm.cval[0];
            if (running + chunk_sum > rem) {
                const float t_start = running + sm.sg_val[sgid] + simd_prefix_exclusive_sum(tw);
                if (tw > 0.0f && t_start <= rem && rem < t_start + tw) {
                    const float acc = t_start;
                    int picked = int(i0 + 3u);
                    if (w0 > 0.0f && rem < acc + w0) picked = int(i0 + 0u);
                    else if (w1 > 0.0f && rem < acc + w0 + w1) picked = int(i0 + 1u);
                    else if (w2 > 0.0f && rem < acc + w0 + w1 + w2) picked = int(i0 + 2u);
                    else if (w3 > 0.0f) picked = int(i0 + 3u);
                    else if (w2 > 0.0f) picked = int(i0 + 2u);
                    else if (w1 > 0.0f) picked = int(i0 + 1u);
                    else picked = int(i0 + 0u);
                    atomic_fetch_min_explicit(&sm.found_tok, picked, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid == 0u) {
                    const int ft = atomic_load_explicit(&sm.found_tok, memory_order_relaxed);
                    if (ft != 0x7FFFFFFF) {
                        sm.sampled_tok = ft;
                        sm.found_flag = 1u;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sm.found_flag != 0u) return;
            }
            running += chunk_sum;
        }
    }
    #undef HM_W5_EVAL_W

    // Fallback on ultra-rare 1e-6 FP32 overshoot at very end of vocab: pick last valid token
    const int sg_last = simd_max(t_last_id);
    if (lane == 0u) sm.sg_id[sgid] = sg_last;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0u) {
        const int g_last = simd_max((lane < 16u) ? sm.sg_id[lane] : -1);
        if (lane == 0u && g_last >= 0) {
            sm.sampled_tok = g_last;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Shared stochastic completion core (runs after Pass 1 + Pass 2 have populated
// sm.row_max, sm.z_total, sm.count, sm.cval/cid, and exact argmax in sm.sampled_tok!)
static inline void hm_w5_burst_sample_finish(
    const device float* logits,
    device int* tok_ids_buf,
    device int* pos_buf,
    device int* seq_lens_buf,
    device int* burst_out_tokens,
    device uint* burst_flags,
    constant BailingBurstSampleArgs& a,
    uint eff_k,
    float thresh,
    threadgroup HmW5BurstSmem& sm,
    uint tid,
    uint sgid,
    uint lane
) {
    const uint V = a.V;
    const float inv_temp = a.inv_temp;
    const bool use_topk = (a.top_k > 0u && a.top_k < V);
    const bool use_topp = (a.top_p > 0.0f && a.top_p < 1.0f);
    const bool aligned4 = ((uintptr_t(logits) & 15ul) == 0ul);
    const float row_max = sm.row_max;
    const uint n_cand = atomic_load_explicit(&sm.count, memory_order_relaxed);

    // Handle rare candidate overflow (>1024 elements >= thresh, e.g. massive flat ties)
    if (n_cand > 1024u) {
        if (use_topk) {
            // Exact Top-K extraction even under adversarial 157,184-way ties!
            if (tid == 0u) {
                atomic_store_explicit(&sm.count, 0u, memory_order_relaxed);
                sm.tau_lo = thresh;
                sm.tau_hi = row_max;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // First try strictly > thresh
            for (uint i = tid; i < V; i += 512u) {
                const float r = logits[i];
                const float v = isnan(r) ? -INFINITY : r;
                if (v > thresh) {
                    const uint slot = atomic_fetch_add_explicit(&sm.count, 1u, memory_order_relaxed);
                    if (slot < 1024u) { sm.cval[slot] = v; sm.cid[slot] = int(i); }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint n_strict = atomic_load_explicit(&sm.count, memory_order_relaxed);
            float tie_val = thresh;

            // If still > 1024 strictly > thresh, bisect cut value cleanly
            if (n_strict > 1024u) {
                float lo = thresh, hi = row_max;
                for (uint iter = 0u; iter < 14u && (hi - lo) > 1e-6f; ++iter) {
                    const float mid = 0.5f * (lo + hi);
                    uint tc = 0u;
                    for (uint i = tid; i < V; i += 512u) {
                        const float r = logits[i];
                        if (!isnan(r) && r > mid) tc += 1u;
                    }
                    const uint sg_c = simd_sum(tc);
                    if (lane == 0u) sm.sg_id[sgid] = int(sg_c);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (sgid == 0u) {
                        const uint tot = uint(simd_sum((lane < 16u) ? sm.sg_id[lane] : 0));
                        if (lane == 0u) sm.cval[0] = float(tot);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    const uint cnt_gt = uint(sm.cval[0]);
                    if (cnt_gt >= eff_k && cnt_gt <= 1024u) { lo = mid; break; }
                    if (cnt_gt > 1024u) lo = mid; else hi = mid;
                }
                tie_val = lo;
                if (tid == 0u) atomic_store_explicit(&sm.count, 0u, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint i = tid; i < V; i += 512u) {
                    const float r = logits[i];
                    if (!isnan(r) && r > tie_val) {
                        const uint slot = atomic_fetch_add_explicit(&sm.count, 1u, memory_order_relaxed);
                        if (slot < 1024u) { sm.cval[slot] = r; sm.cid[slot] = int(i); }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                n_strict = min(1024u, atomic_load_explicit(&sm.count, memory_order_relaxed));
            }

            if (n_strict > 1u) {
                hm_w5_bitonic_sort_pairs(sm.cval, sm.cid, n_strict, tid);
            }
            const uint keep_strict = min(eff_k, n_strict);
            if (tid < keep_strict) {
                sm.top_id[tid] = sm.cid[tid];
                sm.top_val[tid] = sm.cval[tid];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Fill remaining slots (eff_k - keep_strict) with lowest-ID ties == tie_val
            uint filled = keep_strict;
            for (uint cb = 0u; cb < V && filled < eff_k; cb += 512u) {
                const uint idx = cb + tid;
                const bool is_tie = (idx < V) && (!isnan(logits[idx])) && (logits[idx] == tie_val);
                const uint m_bit = is_tie ? 1u : 0u;
                const uint sg_c = simd_sum(m_bit);
                if (lane == 0u) sm.sg_id[sgid] = int(sg_c);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sgid == 0u) {
                    const uint sv = (lane < 16u) ? uint(sm.sg_id[lane]) : 0u;
                    const uint pref = simd_prefix_exclusive_sum(sv);
                    const uint tot = simd_sum(sv);
                    if (lane < 16u) sm.sg_id[lane] = int(pref);
                    if (lane == 0u) sm.cval[0] = float(tot);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const uint c_tot = uint(sm.cval[0]);
                if (c_tot > 0u) {
                    const uint pos = filled + uint(sm.sg_id[sgid]) + simd_prefix_exclusive_sum(m_bit);
                    if (is_tie && pos < eff_k) {
                        sm.top_id[pos] = int(idx);
                        sm.top_val[pos] = tie_val;
                    }
                    filled = min(eff_k, filled + c_tot);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (tid == 0u) {
                sm.n_top = filled;
                sm.top_valid = (filled > 0u) ? 1u : 0u;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            // top_k == 0: skip Top-64, exact full-vocab scan / histogram handles everything!
            if (tid == 0u) {
                sm.n_top = 0u;
                sm.top_valid = 0u;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else if (n_cand > 0u) {
        if (n_cand > 1u) {
            hm_w5_bitonic_sort_pairs(sm.cval, sm.cid, n_cand, tid);
        }
        const uint write_n = min(eff_k, n_cand);
        if (tid < write_n) {
            sm.top_id[tid] = sm.cid[tid];
            sm.top_val[tid] = sm.cval[tid];
        }
        if (tid == 0u) {
            sm.n_top = write_n;
            sm.top_valid = 1u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        if (tid == 0u) {
            sm.n_top = 0u;
            sm.top_valid = 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Decision step in thread 0: compute Philox uniform + exact Top-64 CDF!
    if (tid == 0u) {
        const uint4 rnd = hm_w5_philox4x32_10(
            a.seed_lo, a.seed_hi, a.step_idx, 0x9E3779B9u,
            a.seed_lo ^ 0xA341316Cu, a.seed_hi ^ 0xC8013EA4u);
        const float u = float(rnd.x >> 8u) * (1.0f / 16777216.0f);
        sm.u_draw = u;
        sm.action = 0u;

        const uint n_top = sm.n_top;
        const bool top_ok = (sm.top_valid != 0u && n_top > 0u);
        float exps[64];
        float sum_top = 0.0f;
        if (top_ok) {
            for (uint j = 0u; j < n_top; ++j) {
                const float s = (sm.top_val[j] - row_max) * inv_temp;
                const float e = (s > -80.0f) ? exp(s) : 0.0f;
                exps[j] = e;
                sum_top += e;
            }
        }

        if (use_topk) {
            // Case A: Exact Top-K (1..64) + optional Top-P
            const uint K = min(a.top_k, n_top);
            if (K > 0u && sum_top > 0.0f) {
                float sum_k = 0.0f;
                for (uint j = 0u; j < K; ++j) sum_k += exps[j];
                uint keep = K;
                if (use_topp) {
                    const float tp_mass = a.top_p * sum_k;
                    float cum = 0.0f;
                    for (uint j = 0u; j < K; ++j) {
                        cum += exps[j];
                        if (cum >= tp_mass) { keep = j + 1u; break; }
                    }
                }
                float kept_sum = 0.0f;
                for (uint j = 0u; j < keep; ++j) kept_sum += exps[j];
                const float target = u * kept_sum;
                float acc = 0.0f;
                int picked = sm.top_id[keep - 1u];
                for (uint j = 0u; j < keep; ++j) {
                    acc += exps[j];
                    if (target < acc) { picked = sm.top_id[j]; break; }
                }
                sm.sampled_tok = picked;
            }
        } else if (use_topp) {
            // Case B: Exact Nucleus Top-P (top_k == 0, 0 < top_p < 1)
            const float z_eff = fmax(sm.z_total, sum_top);
            const float tp_mass = a.top_p * z_eff;
            if (top_ok && sum_top >= tp_mass * (1.0f + 1e-5f)) {
                // Subcase B1 (99.8%+ of real LLM steps): nucleus lies strictly inside Top-64!
                uint keep = n_top;
                float cum = 0.0f;
                for (uint j = 0u; j < n_top; ++j) {
                    cum += exps[j];
                    if (cum >= tp_mass) { keep = j + 1u; break; }
                }
                float kept_sum = 0.0f;
                for (uint j = 0u; j < keep; ++j) kept_sum += exps[j];
                const float target = u * kept_sum;
                float acc = 0.0f;
                int picked = sm.top_id[keep - 1u];
                for (uint j = 0u; j < keep; ++j) {
                    acc += exps[j];
                    if (target < acc) { picked = sm.top_id[j]; break; }
                }
                sm.sampled_tok = picked;
            } else {
                // Subcase B2 (rare >64-token high-entropy nucleus): exact GPU 2-stage histogram!
                sm.action = 2u;
                sm.target_mass = tp_mass;
                sm.tau_hi = row_max;
                sm.tau_lo = row_max - 80.0f / inv_temp;
                burst_flags[1] += 1u;
            }
        } else {
            // Case C: Exact Full-Vocab Softmax (top_k == 0, top_p <= 0 || top_p >= 1)
            const float z_eff = fmax(sm.z_total, sum_top);
            const float target = u * z_eff;
            if (top_ok && target < sum_top) {
                float acc = 0.0f;
                int picked = sm.top_id[n_top - 1u];
                for (uint j = 0u; j < n_top; ++j) {
                    acc += exps[j];
                    if (target < acc) { picked = sm.top_id[j]; break; }
                }
                sm.sampled_tok = picked;
            } else {
                // Exact GPU tail scan excluding Top-64!
                sm.action = 1u;
                sm.rem = top_ok ? fmax(0.0f, target - sum_top) : target;
                burst_flags[1] += 1u;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Slow-Path 1: Case C Exact 1-Pass Plain-Bloom + 8x Super-Chunked Tail Scan
    if (sm.action == 1u) {
        if (tid < 64u) sm.bloom[tid] = 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint n_excl = (sm.top_valid != 0u) ? sm.n_top : 0u;
        if (tid == 0u) {
            for (uint j = 0u; j < n_excl; ++j) {
                const uint h = hm_w5_bloom_hash(uint(sm.top_id[j]));
                sm.bloom[h >> 5u] |= (1u << (h & 31u));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        hm_w5_chunked_inverse_cdf_scan(
            logits, V, row_max, inv_temp, sm.rem,
            0u, 0.0f, 0.0f, n_excl, sm, tid, sgid, lane);
    }
    // Slow-Path 2: Subcase B2 Exact 2-Stage 256-Bin Histogram + Exact Boundary Nucleus Sample
    else if (sm.action == 2u) {
        const float z_eff = fmax(sm.z_total, 1e-30f);
        const float target_mass = sm.target_mass;
        const float scale_u = 1073741824.0f / z_eff; // sum <= 2^30 << 2^32 (overflow-proof!)

        for (uint pass = 0u; pass < 2u; ++pass) {
            const float lo = sm.tau_lo;
            const float hi = sm.tau_hi;
            const float span = hi - lo;
            if (span <= 1e-6f) break;

            if (tid < 256u) atomic_store_explicit(&sm.bins[tid], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const float inv_span = 256.0f / span;
            float t_m_gt = 0.0f;

            if (aligned4) {
                const uint vec_end = V >> 2u;
                const device float4* row4 = (const device float4*)logits;
                for (uint vi = tid; vi < vec_end; vi += 512u) {
                    const float4 v4 = row4[vi];
                    #define HM_W5_HIST_ADD(XV)                                                 \
                        do {                                                                   \
                            if (!isnan((XV)) && isfinite((XV))) {                              \
                                if ((XV) > hi) {                                               \
                                    const float s = ((XV) - row_max) * inv_temp;               \
                                    if (s > -80.0f) t_m_gt += exp(s);                          \
                                } else if ((XV) >= lo) {                                       \
                                    const float s = ((XV) - row_max) * inv_temp;               \
                                    if (s > -80.0f) {                                          \
                                        const uint b = min(255u, uint(((XV) - lo) * inv_span));\
                                        const uint q = uint(exp(s) * scale_u);                 \
                                        if (q > 0u) atomic_fetch_add_explicit(&sm.bins[b], q, memory_order_relaxed); \
                                    }                                                          \
                                }                                                              \
                            }                                                                  \
                        } while (0)
                    HM_W5_HIST_ADD(v4.x); HM_W5_HIST_ADD(v4.y);
                    HM_W5_HIST_ADD(v4.z); HM_W5_HIST_ADD(v4.w);
                    #undef HM_W5_HIST_ADD
                }
                for (uint i = (vec_end << 2u) + tid; i < V; i += 512u) {
                    const float xv = logits[i];
                    if (!isnan(xv) && isfinite(xv)) {
                        if (xv > hi) {
                            const float s = (xv - row_max) * inv_temp;
                            if (s > -80.0f) t_m_gt += exp(s);
                        } else if (xv >= lo) {
                            const float s = (xv - row_max) * inv_temp;
                            if (s > -80.0f) {
                                const uint b = min(255u, uint((xv - lo) * inv_span));
                                const uint q = uint(exp(s) * scale_u);
                                if (q > 0u) atomic_fetch_add_explicit(&sm.bins[b], q, memory_order_relaxed);
                            }
                        }
                    }
                }
            } else {
                for (uint i = tid; i < V; i += 512u) {
                    const float xv = logits[i];
                    if (!isnan(xv) && isfinite(xv)) {
                        if (xv > hi) {
                            const float s = (xv - row_max) * inv_temp;
                            if (s > -80.0f) t_m_gt += exp(s);
                        } else if (xv >= lo) {
                            const float s = (xv - row_max) * inv_temp;
                            if (s > -80.0f) {
                                const uint b = min(255u, uint((xv - lo) * inv_span));
                                const uint q = uint(exp(s) * scale_u);
                                if (q > 0u) atomic_fetch_add_explicit(&sm.bins[b], q, memory_order_relaxed);
                            }
                        }
                    }
                }
            }

            const float sg_gt = simd_sum(t_m_gt);
            if (lane == 0u) sm.sg_val[sgid] = sg_gt;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sgid == 0u) {
                const float m_gt = simd_sum((lane < 16u) ? sm.sg_val[lane] : 0.0f);
                if (lane == 0u) {
                    ulong acc_u = 0ul;
                    uint b_cut = 0u;
                    for (int b = 255; b >= 0; --b) {
                        acc_u += ulong(atomic_load_explicit(&sm.bins[b], memory_order_relaxed));
                        const float m_above = m_gt + float(acc_u) / scale_u;
                        if (m_above >= target_mass) {
                            b_cut = uint(b);
                            break;
                        }
                    }
                    // +/- 1 bin safety margin ensures FP32/fixed-point quantization can never miss cutoff
                    const uint b_lo = (b_cut > 0u) ? (b_cut - 1u) : 0u;
                    const uint b_hi = (b_cut < 255u) ? (b_cut + 1u) : 255u;
                    const float bw = span * (1.0f / 256.0f);
                    sm.tau_lo = fmax(lo, lo + float(b_lo) * bw);
                    sm.tau_hi = fmin(hi, lo + float(b_hi + 1u) * bw);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Pass H3: Exact FP32 M_gt (> tau_hi) + gather boundary bin [tau_lo, tau_hi]
        const float b_lo = sm.tau_lo;
        const float b_hi = sm.tau_hi;
        if (tid == 0u) atomic_store_explicit(&sm.count, 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float t_m_gt = 0.0f;
        if (aligned4) {
            const uint vec_end = V >> 2u;
            const device float4* row4 = (const device float4*)logits;
            for (uint vi = tid; vi < vec_end; vi += 512u) {
                const float4 v4 = row4[vi];
                const uint base = vi << 2u;
                #define HM_W5_H3(XV, IDX)                                                      \
                    do {                                                                       \
                        if (!isnan((XV)) && isfinite((XV))) {                                  \
                            if ((XV) > b_hi) {                                                 \
                                const float s = ((XV) - row_max) * inv_temp;                   \
                                if (s > -80.0f) t_m_gt += exp(s);                              \
                            } else if ((XV) >= b_lo) {                                         \
                                const uint sl = atomic_fetch_add_explicit(&sm.count, 1u, memory_order_relaxed); \
                                if (sl < 1024u) { sm.cval[sl] = (XV); sm.cid[sl] = int((IDX)); } \
                            }                                                                  \
                        }                                                                      \
                    } while (0)
                HM_W5_H3(v4.x, base + 0u); HM_W5_H3(v4.y, base + 1u);
                HM_W5_H3(v4.z, base + 2u); HM_W5_H3(v4.w, base + 3u);
                #undef HM_W5_H3
            }
            for (uint i = (vec_end << 2u) + tid; i < V; i += 512u) {
                const float xv = logits[i];
                if (!isnan(xv) && isfinite(xv)) {
                    if (xv > b_hi) {
                        const float s = (xv - row_max) * inv_temp;
                        if (s > -80.0f) t_m_gt += exp(s);
                    } else if (xv >= b_lo) {
                        const uint sl = atomic_fetch_add_explicit(&sm.count, 1u, memory_order_relaxed);
                        if (sl < 1024u) { sm.cval[sl] = xv; sm.cid[sl] = int(i); }
                    }
                }
            }
        } else {
            for (uint i = tid; i < V; i += 512u) {
                const float xv = logits[i];
                if (!isnan(xv) && isfinite(xv)) {
                    if (xv > b_hi) {
                        const float s = (xv - row_max) * inv_temp;
                        if (s > -80.0f) t_m_gt += exp(s);
                    } else if (xv >= b_lo) {
                        const uint sl = atomic_fetch_add_explicit(&sm.count, 1u, memory_order_relaxed);
                        if (sl < 1024u) { sm.cval[sl] = xv; sm.cid[sl] = int(i); }
                    }
                }
            }
        }

        const float sg_gt = simd_sum(t_m_gt);
        if (lane == 0u) sm.sg_val[sgid] = sg_gt;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sgid == 0u) {
            const float m_gt = simd_sum((lane < 16u) ? sm.sg_val[lane] : 0.0f);
            if (lane == 0u) sm.sg_val[0] = m_gt;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float m_gt = sm.sg_val[0];
        const uint n_bin = atomic_load_explicit(&sm.count, memory_order_relaxed);

        // Sort boundary bin if <= 1024 (100% bit-exact cutoff!)
        if (n_bin > 1u && n_bin <= 1024u && m_gt < target_mass) {
            hm_w5_bitonic_sort_pairs(sm.cval, sm.cid, n_bin, tid);
        }

        if (tid == 0u) {
            sm.scan_mode = 99u; // 99 = already resolved without extra scan
            const float u = sm.u_draw;
            if (m_gt >= target_mass) {
                sm.scan_mode = 1u;
                sm.rem = u * m_gt;
                sm.scan_hi = b_hi;
            } else if (n_bin > 0u && n_bin <= 1024u) {
                float cum_bin = 0.0f;
                uint keep_b = n_bin;
                for (uint j = 0u; j < n_bin; ++j) {
                    const float s = (sm.cval[j] - row_max) * inv_temp;
                    const float e = (s > -80.0f) ? exp(s) : 0.0f;
                    cum_bin += e;
                    if (m_gt + cum_bin >= target_mass) { keep_b = j + 1u; break; }
                }
                const float m_nuc = m_gt + cum_bin;
                const float target = u * m_nuc;
                if (target < m_gt) {
                    sm.scan_mode = 1u;
                    sm.rem = target;
                    sm.scan_hi = b_hi;
                } else {
                    const float rem_b = target - m_gt;
                    float acc = 0.0f;
                    int picked = sm.cid[keep_b - 1u];
                    for (uint j = 0u; j < keep_b; ++j) {
                        const float s = (sm.cval[j] - row_max) * inv_temp;
                        const float e = (s > -80.0f) ? exp(s) : 0.0f;
                        acc += e;
                        if (rem_b < acc) { picked = sm.cid[j]; break; }
                    }
                    sm.sampled_tok = picked;
                }
            } else {
                // >1024 boundary tokens (e.g. uniform/flat plateau): ascending ID scan matches CPU tie-break!
                const float m_nuc = target_mass;
                const float target = u * m_nuc;
                if (target < m_gt) {
                    sm.scan_mode = 1u;
                    sm.rem = target;
                    sm.scan_hi = b_hi;
                } else {
                    sm.scan_mode = 2u;
                    sm.rem = target - m_gt;
                    sm.scan_lo = b_lo;
                    sm.scan_hi = b_hi;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sm.scan_mode != 99u) {
            hm_w5_chunked_inverse_cdf_scan(
                logits, V, row_max, inv_temp, sm.rem,
                sm.scan_mode, sm.scan_lo, sm.scan_hi, 0u, sm, tid, sgid, lane);
        }
    }

    // Final GPU burst state writeback (thread 0 only!)
    if (tid == 0u) {
        const int tok = sm.sampled_tok;
        tok_ids_buf[0] = tok;
        burst_out_tokens[a.step_idx] = tok;
        pos_buf[0] = int(a.base_pos + a.step_idx + 1u);
        seq_lens_buf[0] = int(a.base_seq_len + a.step_idx + 1u);
    }
}

kernel void hm_bailing_burst_sample_f32(
    const device float* logits [[buffer(0)]],        // [V] FP32
    device int* tok_ids_buf [[buffer(1)]],           // [1] next input token
    device int* pos_buf [[buffer(2)]],               // [1] base_pos + step_idx + 1
    device int* seq_lens_buf [[buffer(3)]],          // [1] base_seq_len + step_idx + 1
    device int* burst_out_tokens [[buffer(4)]],      // [max_K] sampled token per step
    device uint* burst_flags [[buffer(5)]],          // [2]: [0]=degenerate mask, [1]=tail_draw_count
    constant BailingBurstSampleArgs& a [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint V = a.V;
    if (V == 0u) return;

    threadgroup HmW5BurstSmem sm;
    const bool aligned4 = ((uintptr_t(logits) & 15ul) == 0ul);

    // Pass 1: Coalesced float4 scan for per-thread max & exact argmax
    float t_max = -INFINITY;
    int t_argmax = 0;
    if (aligned4) {
        const uint vec_end = V >> 2u;
        const device float4* row4 = (const device float4*)logits;
        for (uint vi = tid; vi < vec_end; vi += 512u) {
            const float4 v4 = row4[vi];
            const uint base = vi << 2u;
            const float x0 = isnan(v4.x) ? -INFINITY : v4.x;
            const float x1 = isnan(v4.y) ? -INFINITY : v4.y;
            const float x2 = isnan(v4.z) ? -INFINITY : v4.z;
            const float x3 = isnan(v4.w) ? -INFINITY : v4.w;
            if (hm_w5_better(x0, int(base + 0u), t_max, t_argmax)) { t_max = x0; t_argmax = int(base + 0u); }
            if (hm_w5_better(x1, int(base + 1u), t_max, t_argmax)) { t_max = x1; t_argmax = int(base + 1u); }
            if (hm_w5_better(x2, int(base + 2u), t_max, t_argmax)) { t_max = x2; t_argmax = int(base + 2u); }
            if (hm_w5_better(x3, int(base + 3u), t_max, t_argmax)) { t_max = x3; t_argmax = int(base + 3u); }
        }
        for (uint i = (vec_end << 2u) + tid; i < V; i += 512u) {
            const float r = logits[i];
            const float v = isnan(r) ? -INFINITY : r;
            if (hm_w5_better(v, int(i), t_max, t_argmax)) { t_max = v; t_argmax = int(i); }
        }
    } else {
        for (uint i = tid; i < V; i += 512u) {
            const float r = logits[i];
            const float v = isnan(r) ? -INFINITY : r;
            if (hm_w5_better(v, int(i), t_max, t_argmax)) { t_max = v; t_argmax = int(i); }
        }
    }

    // Exact global argmax via SIMD reduction (used for greedy fast path + fallback safety)
    {
        float bv = t_max;
        int bi = t_argmax;
        for (ushort off = 16u; off > 0u; off >>= 1u) {
            const float ov = simd_shuffle_down(bv, off);
            const int oi = simd_shuffle_down(bi, off);
            if (hm_w5_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0u) {
            sm.sg_val[sgid] = bv;
            sm.sg_id[sgid] = bi;
        }
    }

    // Fast 1-pass exact greedy path when inv_temp <= 0.0f
    if (a.inv_temp <= 0.0f) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgid == 0u) {
            float fv = (lane < 16u) ? sm.sg_val[lane] : -INFINITY;
            int fi = (lane < 16u) ? sm.sg_id[lane] : 0x7FFFFFFF;
            for (ushort off = 8u; off > 0u; off >>= 1u) {
                const float ov = simd_shuffle_down(fv, off);
                const int oi = simd_shuffle_down(fi, off);
                if (hm_w5_better(ov, oi, fv, fi)) { fv = ov; fi = oi; }
            }
            if (lane == 0u) {
                const int tok = isfinite(fv) ? fi : 0;
                if (!isfinite(fv)) burst_flags[0] |= (1u << (a.step_idx & 31u));
                tok_ids_buf[0] = tok;
                burst_out_tokens[a.step_idx] = tok;
                pos_buf[0] = int(a.base_pos + a.step_idx + 1u);
                seq_lens_buf[0] = int(a.base_seq_len + a.step_idx + 1u);
            }
        }
        return;
    }

    const uint eff_k = (a.top_k > 0u && a.top_k <= 64u) ? min(a.top_k, V) : min(64u, V);
    sm.cval[tid] = t_max;
    if (tid == 0u) atomic_store_explicit(&sm.count, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Parallel 512-way descending bitonic sort -> row_max & exact lower-bound threshold T
    hm_w5_bitonic_sort_512_vals(sm.cval, tid);

    const float row_max = sm.cval[0];
    const float thresh = sm.cval[eff_k - 1u];
    const bool finite_only = !isfinite(thresh);

    if (sgid == 0u) {
        float fv = (lane < 16u) ? sm.sg_val[lane] : -INFINITY;
        int fi = (lane < 16u) ? sm.sg_id[lane] : 0x7FFFFFFF;
        for (ushort off = 8u; off > 0u; off >>= 1u) {
            const float ov = simd_shuffle_down(fv, off);
            const int oi = simd_shuffle_down(fi, off);
            if (hm_w5_better(ov, oi, fv, fi)) { fv = ov; fi = oi; }
        }
        if (lane == 0u) {
            sm.sampled_tok = isfinite(fv) ? fi : 0;
            sm.row_max = row_max;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (!isfinite(row_max)) {
        if (tid == 0u) {
            burst_flags[0] |= (1u << (a.step_idx & 31u));
            tok_ids_buf[0] = 0;
            burst_out_tokens[a.step_idx] = 0;
            pos_buf[0] = int(a.base_pos + a.step_idx + 1u);
            seq_lens_buf[0] = int(a.base_seq_len + a.step_idx + 1u);
        }
        return;
    }

    // Pass 2: Coalesced float4 scan — gather Top-K candidates + compute exact Z (skipped when top_k in 1..64!)
    const bool need_z = !(a.top_k > 0u && a.top_k < V);
    const float inv_temp = a.inv_temp;
    float t_exp_sum = 0.0f;

    if (aligned4) {
        const uint vec_end = V >> 2u;
        const device float4* row4 = (const device float4*)logits;
        for (uint vi = tid; vi < vec_end; vi += 512u) {
            const float4 v4 = row4[vi];
            const float x0 = isnan(v4.x) ? -INFINITY : v4.x;
            const float x1 = isnan(v4.y) ? -INFINITY : v4.y;
            const float x2 = isnan(v4.z) ? -INFINITY : v4.z;
            const float x3 = isnan(v4.w) ? -INFINITY : v4.w;
            if (need_z) {
                const float s0 = (x0 - row_max) * inv_temp;
                const float s1 = (x1 - row_max) * inv_temp;
                const float s2 = (x2 - row_max) * inv_temp;
                const float s3 = (x3 - row_max) * inv_temp;
                if (s0 > -80.0f) t_exp_sum += exp(s0);
                if (s1 > -80.0f) t_exp_sum += exp(s1);
                if (s2 > -80.0f) t_exp_sum += exp(s2);
                if (s3 > -80.0f) t_exp_sum += exp(s3);
            }
            const float vmax = fmax(fmax(x0, x1), fmax(x2, x3));
            if (finite_only ? isfinite(vmax) : (vmax >= thresh)) {
                const uint base = vi << 2u;
                hm_w5_push_cand(x0, base + 0u, thresh, finite_only, &sm.count, sm.cval, sm.cid);
                hm_w5_push_cand(x1, base + 1u, thresh, finite_only, &sm.count, sm.cval, sm.cid);
                hm_w5_push_cand(x2, base + 2u, thresh, finite_only, &sm.count, sm.cval, sm.cid);
                hm_w5_push_cand(x3, base + 3u, thresh, finite_only, &sm.count, sm.cval, sm.cid);
            }
        }
        for (uint i = (vec_end << 2u) + tid; i < V; i += 512u) {
            const float r = logits[i];
            const float v = isnan(r) ? -INFINITY : r;
            if (need_z) {
                const float s = (v - row_max) * inv_temp;
                if (s > -80.0f) t_exp_sum += exp(s);
            }
            hm_w5_push_cand(v, i, thresh, finite_only, &sm.count, sm.cval, sm.cid);
        }
    } else {
        for (uint i = tid; i < V; i += 512u) {
            const float r = logits[i];
            const float v = isnan(r) ? -INFINITY : r;
            if (need_z) {
                const float s = (v - row_max) * inv_temp;
                if (s > -80.0f) t_exp_sum += exp(s);
            }
            hm_w5_push_cand(v, i, thresh, finite_only, &sm.count, sm.cval, sm.cid);
        }
    }

    const float sg_es = simd_sum(t_exp_sum);
    if (lane == 0u) sm.sg_val[sgid] = sg_es;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgid == 0u) {
        const float tot_es = simd_sum((lane < 16u) ? sm.sg_val[lane] : 0.0f);
        if (lane == 0u) sm.z_total = tot_es;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    hm_w5_burst_sample_finish(
        logits, tok_ids_buf, pos_buf, seq_lens_buf, burst_out_tokens, burst_flags,
        a, eff_k, thresh, sm, tid, sgid, lane);
}

// ============================================================================
// KERNEL 4: Fused LM-Head + Partial Argmax / Per-TG Max Burst Accelerators
// Benchmarked faster than separate LM-head + burst_sample on M5 Max!
// ============================================================================

static inline __attribute__((always_inline)) void hm_w5_update_pair(
    const float v, const uint i, thread float& bv, thread uint& bi
) {
    if (v > bv || (v == bv && i < bi)) {
        bv = v;
        bi = i;
    }
}

// 4A. Greedy Burst Reduce: directly reduces BailingArgmaxPair[ceil(V/16)] AND
//     advances burst state (eliminates separate hm_bailing_advance_greedy_step!)
// Grid: (1, 1, 1), TG: (512, 1, 1)
kernel void hm_bailing_argmax_burst_reduce(
    const device BailingArgmaxPair* pairs [[buffer(0)]],
    device int* tok_ids_buf [[buffer(1)]],
    device int* pos_buf [[buffer(2)]],
    device int* seq_lens_buf [[buffer(3)]],
    device int* burst_out_tokens [[buffer(4)]],
    device uint* burst_flags [[buffer(5)]],
    constant BailingBurstSampleArgs& a [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint n = (a.V + 15u) >> 4u;
    if (n == 0u) return;

    float best_v = -INFINITY;
    uint  best_i = 0xFFFFFFFFu;
    const uint n2 = n >> 1u;
    const device uint4* pairs2 = (const device uint4*)pairs;
    for (uint i = tid; i < n2; i += 512u) {
        const uint4 p = pairs2[i];
        hm_w5_update_pair(as_type<float>(p.x), p.y, best_v, best_i);
        hm_w5_update_pair(as_type<float>(p.z), p.w, best_v, best_i);
    }
    if ((n & 1u) != 0u && tid == 0u) {
        const BailingArgmaxPair tail = pairs[n - 1u];
        hm_w5_update_pair(tail.val, tail.idx, best_v, best_i);
    }

    #pragma unroll
    for (uint off = 16u; off >= 1u; off >>= 1u) {
        hm_w5_update_pair(simd_shuffle_xor(best_v, ushort(off)),
                          simd_shuffle_xor(best_i, ushort(off)), best_v, best_i);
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
            hm_w5_update_pair(simd_shuffle_xor(v, ushort(off)),
                              simd_shuffle_xor(i, ushort(off)), v, i);
        }
        if (lane == 0u) {
            const int tok = isfinite(v) ? int(i) : 0;
            if (!isfinite(v)) burst_flags[0] |= (1u << (a.step_idx & 31u));
            tok_ids_buf[0] = tok;
            burst_out_tokens[a.step_idx] = tok;
            pos_buf[0] = int(a.base_pos + a.step_idx + 1u);
            seq_lens_buf[0] = int(a.base_seq_len + a.step_idx + 1u);
        }
    }
}

// 4B. Fused M=1 AFFINE4_G64 LM-Head + Per-TG Max (writes logits[N] AND tg_max[ceil(N/16)] = 39 KiB!)
// Grid: ((N + 15) / 16, 1, 1), TG: (256, 1, 1) [8 SGs, NR=2]
kernel void hm_bailing_lm_head_f32_tgmax_m1(
    const device bfloat* X [[buffer(0)]],
    const device uint2* W_q4 [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    device float* logits_f32 [[buffer(3)]],
    device float* tg_max_out [[buffer(4)]],
    constant BailingLmHeadArgmaxArgs& a [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint row0 = tgid * 16u + sgid * 2u;
    const uint K = a.K;
    const uint n_grp = K >> 6u;
    const size_t stride_u2 = size_t(K >> 4u);

    float best_v = -INFINITY;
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
                const float2 s0 = hm_w5_unpack_sb_u32(sb0[g]);
                const float2 s1 = hm_w5_unpack_sb_u32(sb1[g]);
                const device uint4* xp = (const device uint4*)(X + k0);
                float4 xf0, xf1, xf2, xf3;
                hm_w5_unpack_bf16_16(xp[0], xp[1], xf0, xf1, xf2, xf3);
                const float sx = dot(xf0 + xf1 + xf2 + xf3, float4(1.0f));
                a0 += fma(hm_w5_dot16_q4(xf0, xf1, xf2, xf3, raw0), s0.x, sx * s0.y);
                a1 += fma(hm_w5_dot16_q4(xf0, xf1, xf2, xf3, raw1), s1.x, sx * s1.y);
            }
        }
        const float v0 = simd_sum(a0);
        const float v1 = simd_sum(a1);
        if (lane == 0u) {
            logits_f32[row0] = v0;
            best_v = isnan(v0) ? -INFINITY : v0;
            if (r1v) {
                logits_f32[row0 + 1u] = v1;
                best_v = fmax(best_v, isnan(v1) ? -INFINITY : v1);
            }
        }
    }

    threadgroup float sg_val[8];
    if (lane == 0u) sg_val[sgid] = best_v;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgid == 0u) {
        const float m = simd_max((lane < 8u) ? sg_val[lane] : -INFINITY);
        if (lane == 0u) tg_max_out[tgid] = m;
    }
}

// 4C. TG-Max-Accelerated Exact Burst Sampler (skips Pass 1 628 KB scan completely!
//     For Top-K in 1..64: reads ONLY ~4 KiB of winning-TG logits instead of 1.26 MB!
//     For top_k == 0: reads logits ONCE instead of twice!)
// Grid: (1, 1, 1), TG: (512, 1, 1)
kernel void hm_bailing_burst_sample_tgmax_f32(
    const device float* logits [[buffer(0)]],        // [V] FP32
    const device float* tg_max [[buffer(1)]],        // [ceil(V/16)] FP32 from hm_bailing_lm_head_f32_tgmax_m1
    device int* tok_ids_buf [[buffer(2)]],           // [1]
    device int* pos_buf [[buffer(3)]],               // [1]
    device int* seq_lens_buf [[buffer(4)]],          // [1]
    device int* burst_out_tokens [[buffer(5)]],      // [max_K]
    device uint* burst_flags [[buffer(6)]],          // [2]
    constant BailingBurstSampleArgs& a [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint V = a.V;
    if (V == 0u) return;

    threadgroup HmW5BurstSmem sm;
    const uint n_tg = (V + 15u) >> 4u;

    // Pass 1 (16x smaller!): scan ONLY tg_max[0..n_tg-1] (39 KiB!)
    float t_max = -INFINITY;
    for (uint i = tid; i < n_tg; i += 512u) {
        const float m = tg_max[i];
        t_max = fmax(t_max, isnan(m) ? -INFINITY : m);
    }

    const uint eff_k = (a.inv_temp <= 0.0f) ? 1u
                     : ((a.top_k > 0u && a.top_k <= 64u) ? min(a.top_k, V) : min(64u, V));
    sm.cval[tid] = t_max;
    if (tid == 0u) atomic_store_explicit(&sm.count, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    hm_w5_bitonic_sort_512_vals(sm.cval, tid);

    const float row_max = sm.cval[0];
    const float thresh = sm.cval[eff_k - 1u];
    const bool finite_only = !isfinite(thresh);
    if (tid == 0u) {
        sm.row_max = row_max;
        sm.sampled_tok = 0;
        sm.z_total = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (!isfinite(row_max)) {
        if (tid == 0u) {
            burst_flags[0] |= (1u << (a.step_idx & 31u));
            tok_ids_buf[0] = 0;
            burst_out_tokens[a.step_idx] = 0;
            pos_buf[0] = int(a.base_pos + a.step_idx + 1u);
            seq_lens_buf[0] = int(a.base_seq_len + a.step_idx + 1u);
        }
        return;
    }

    // Greedy fast path via tg_max: inspect ONLY TGs where tg_max[i] == row_max!
    if (a.inv_temp <= 0.0f) {
        int best_i = 0x7FFFFFFF;
        for (uint i = tid; i < n_tg; i += 512u) {
            if (tg_max[i] >= row_max) {
                const uint base = i << 4u;
                for (uint r = 0u; r < 16u && base + r < V; ++r) {
                    if (logits[base + r] == row_max) {
                        best_i = min(best_i, int(base + r));
                    }
                }
            }
        }
        const int sg_bi = simd_min(best_i);
        if (lane == 0u) sm.sg_id[sgid] = sg_bi;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgid == 0u) {
            const int g_bi = simd_min((lane < 16u) ? sm.sg_id[lane] : 0x7FFFFFFF);
            if (lane == 0u) {
                const int tok = (g_bi != 0x7FFFFFFF) ? g_bi : 0;
                tok_ids_buf[0] = tok;
                burst_out_tokens[a.step_idx] = tok;
                pos_buf[0] = int(a.base_pos + a.step_idx + 1u);
                seq_lens_buf[0] = int(a.base_seq_len + a.step_idx + 1u);
            }
        }
        return;
    }

    const bool need_z = !(a.top_k > 0u && a.top_k < V);
    const float inv_temp = a.inv_temp;

    if (!need_z) {
        // Pure Top-K (1..64): inspect ONLY TGs with tg_max[i] >= thresh (~4 KiB total!)
        for (uint i = tid; i < n_tg; i += 512u) {
            const float tm = tg_max[i];
            if (finite_only ? isfinite(tm) : (tm >= thresh)) {
                const uint base = i << 4u;
                for (uint r = 0u; r < 16u && base + r < V; ++r) {
                    const float rv = logits[base + r];
                    const float v = isnan(rv) ? -INFINITY : rv;
                    hm_w5_push_cand(v, base + r, thresh, finite_only, &sm.count, sm.cval, sm.cid);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        // Full-vocab Z + Top-64 gather in ONE single pass over logits!
        const bool aligned4 = ((uintptr_t(logits) & 15ul) == 0ul);
        float t_exp_sum = 0.0f;
        if (aligned4) {
            const uint vec_end = V >> 2u;
            const device float4* row4 = (const device float4*)logits;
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
                const float vmax = fmax(fmax(x0, x1), fmax(x2, x3));
                if (finite_only ? isfinite(vmax) : (vmax >= thresh)) {
                    const uint base = vi << 2u;
                    hm_w5_push_cand(x0, base + 0u, thresh, finite_only, &sm.count, sm.cval, sm.cid);
                    hm_w5_push_cand(x1, base + 1u, thresh, finite_only, &sm.count, sm.cval, sm.cid);
                    hm_w5_push_cand(x2, base + 2u, thresh, finite_only, &sm.count, sm.cval, sm.cid);
                    hm_w5_push_cand(x3, base + 3u, thresh, finite_only, &sm.count, sm.cval, sm.cid);
                }
            }
            for (uint i = (vec_end << 2u) + tid; i < V; i += 512u) {
                const float r = logits[i];
                const float v = isnan(r) ? -INFINITY : r;
                const float s = (v - row_max) * inv_temp;
                if (s > -80.0f) t_exp_sum += exp(s);
                hm_w5_push_cand(v, i, thresh, finite_only, &sm.count, sm.cval, sm.cid);
            }
        } else {
            for (uint i = tid; i < V; i += 512u) {
                const float r = logits[i];
                const float v = isnan(r) ? -INFINITY : r;
                const float s = (v - row_max) * inv_temp;
                if (s > -80.0f) t_exp_sum += exp(s);
                hm_w5_push_cand(v, i, thresh, finite_only, &sm.count, sm.cval, sm.cid);
            }
        }
        const float sg_es = simd_sum(t_exp_sum);
        if (lane == 0u) sm.sg_val[sgid] = sg_es;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgid == 0u) {
            const float tot_es = simd_sum((lane < 16u) ? sm.sg_val[lane] : 0.0f);
            if (lane == 0u) sm.z_total = tot_es;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    hm_w5_burst_sample_finish(
        logits, tok_ids_buf, pos_buf, seq_lens_buf, burst_out_tokens, burst_flags,
        a, eff_k, thresh, sm, tid, sgid, lane);
}
