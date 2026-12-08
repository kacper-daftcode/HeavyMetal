#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

// ============================================================================
// Wave 4 Long-Context Absorbed MLA NAX Kernels for Apple M5 Max (Metal 4.1)
//
// Target: Edge0-8B-A1B (BailingMoeV3) 6-layer Paged Absorbed MLA
//   - num_heads = 16, kv_lora_rank = 512, qk_rope_head_dim = 64, latent_dim = 576
//   - page_tokens = 64, num_mla_layers = 6, attn_scale = 1.0f / sqrt(192.0f)
//   - kv_pool: [num_pages, 6, 64, 576] BF16 (every 64-tok page contiguous [64, 576])
//   - page_tables: [max_slots, max_pages] int32
//
// Track 4A (Long-Context Split-K Decode, 1x KV Read, All 16 Heads per TG):
//   1. hm_mla_latent_decode_splitk_nax             : 8-SG BF16 NAX (dynamic-K QK + BN_V=512 PV,
//                                                    6,240 B TG-SRAM, 2 barriers/page, skip-rescale)
//   2. hm_mla_latent_splitk_reduce_nax             : 4-way parallel Split-K reduce -> o_latent
//   3. hm_mla_latent_splitk_reduce_out_gate_nax    : Fused 4-way parallel Split-K reduce + W_uv + sigmoid(g)
//                                                    (Grid (16, C, 1), TG (512, 1, 1), best for C >= 2)
//   4. hm_mla_latent_splitk_reduce_out_gate_nax_d2 : 2-TG/head fused variant
//                                                    (Grid (32, C, 1), TG (512, 1, 1), best for C == 1)
//
// Track 4B (Absorbed BF16 NAX FlashMLA Prefill for past_len > 0 + Speculative Verify):
//   5. hm_mla_pack_kv_contig                       : Coalesced uint4 paged-to-contiguous KV window packer
//   6. hm_mla_latent_prefill_nax_contig            : 54.9 TF Zero-Transpose Head-Batched BF16 NAX FlashMLA
//                                                    (BM=32, BN=256, BN_V=256, 8-SG, 32 KiB aliased TG-SRAM;
//                                                    supports single-pass, Split-K, and infinite-context
//                                                    L2-resident windowed online merge!)
//   7. hm_mla_latent_prefill_nax_paged_bm16        : Zero-Pack Split-K Paged NAX for Speculative Verify M=2..15
//                                                    (BM=16, BN=64, BN_V=512, 8-SG, 6,240 B TG-SRAM)
//   8. hm_mla_latent_prefill_splitk_reduce_nax     : 4-way parallel Split-K reduce for Track 4B
//
// Compiles cleanly with: xcrun -sdk macosx metal -std=metal4.1 -O2 -Wall (0 warnings)
// ============================================================================

constant float kMlaW4Log2E = 1.44269504088896340736f;

static inline __attribute__((always_inline)) float hm_mla_w4_sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

static inline __attribute__((always_inline)) void hm_mla_w4_unpack_bf16_16(
    const uint4 lo, const uint4 hi,
    thread float4& v0, thread float4& v1, thread float4& v2, thread float4& v3
) {
    const bfloat2 b0 = as_type<bfloat2>(lo.x), b1 = as_type<bfloat2>(lo.y);
    const bfloat2 b2 = as_type<bfloat2>(lo.z), b3 = as_type<bfloat2>(lo.w);
    const bfloat2 b4 = as_type<bfloat2>(hi.x), b5 = as_type<bfloat2>(hi.y);
    const bfloat2 b6 = as_type<bfloat2>(hi.z), b7 = as_type<bfloat2>(hi.w);
    v0 = float4(float(b0.x), float(b0.y), float(b1.x), float(b1.y));
    v1 = float4(float(b2.x), float(b2.y), float(b3.x), float(b3.y));
    v2 = float4(float(b4.x), float(b4.y), float(b5.x), float(b5.y));
    v3 = float4(float(b6.x), float(b6.y), float(b7.x), float(b7.y));
}

// ============================================================================
// ABI Parameter Structs
// ============================================================================

struct MlaDecodeW4Args {
    uint num_slots;
    uint mla_layer_idx;  // 0..5
    uint num_mla_layers; // 6
    uint max_pages;
    uint num_splits;     // 1..128 (target C * num_splits <= 160, 4 TGs/core on M5 Max)
    float attn_scale;    // 1.0f / sqrt(192.0f)
    uint pad0;
    uint pad1;
};

struct MlaPrefillW4Args {
    uint M;              // Number of query tokens in this chunk
    uint past_len;       // Cached KV prefix length before this chunk
    uint mla_layer_idx;  // 0..5
    uint num_mla_layers; // 6
    uint max_pages;
    uint slot_id;
    float attn_scale;    // 1.0f / sqrt(192.0f)
    uint num_splits;     // >= 1 (Split-K for small M / speculative verify)
    uint kv_win_start;   // Window start token (multiple of 64; 0 for single-pass / paged)
    uint kv_win_len;     // Number of valid tokens in kv_contig window (unused by paged kernel)
    uint win_mode;       // 0=single-pass/Split-K, 1=first window, 2=middle window, 3=final window
    uint pad0;
};

// ============================================================================
// TRACK 4A: Long-Context Split-K Absorbed BF16 NAX Decode (1x KV Read!)
// ============================================================================

struct MlaW4Bm16Smem {
    float S[16 * 64];  // 4,096 B
    bfloat P[16 * 64]; // 2,048 B
    float alpha[16];   //    64 B
    uint sg_chg[8];    //    32 B
}; // Total = 6,240 B (~6.09 KiB -> 4 TGs/core resident!)

// ----------------------------------------------------------------------------
// Kernel 1: hm_mla_latent_decode_splitk_nax
//   All 16 heads share 1 KV read per 64-token page via Metal 4.1 BF16 NAX!
//   - partial_o  layout: [num_slots, num_splits, 16, 512] FP32
//   - partial_ml layout: [num_slots, num_splits, 16]      float2 {m_log2, l}
//   - Grid: (num_splits, 1, num_slots), TG: (256, 1, 1), staticTGMem: 6,240 B
// ----------------------------------------------------------------------------
kernel void hm_mla_latent_decode_splitk_nax(
    device bfloat* q_latent [[buffer(0)]],       // [num_slots, 16, 576]
    device bfloat* kv_pool [[buffer(1)]],        // [num_pages, 6, 64, 576]
    const device int* seq_lens [[buffer(2)]],    // [num_slots]
    const device int* slot_ids [[buffer(3)]],    // [num_slots]
    const device int* page_tables [[buffer(4)]], // [max_slots, max_pages]
    device float* partial_o [[buffer(5)]],       // [num_slots, num_splits, 16, 512] (when num_splits > 1)
    device float2* partial_ml [[buffer(6)]],     // [num_slots, num_splits, 16]      (when num_splits > 1)
    device bfloat* o_latent [[buffer(7)]],       // [num_slots, 16, 512]             (when num_splits == 1)
    constant MlaDecodeW4Args& a [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint split_id = tgid.x;
    const uint s_idx = tgid.z;
    if (split_id >= a.num_splits || s_idx >= a.num_slots) return;

    const uint seq_len = uint(seq_lens[s_idx]);
    const uint slot_id = uint(slot_ids[s_idx]);
    const uint num_pages = (seq_len + 63u) >> 6u;

    // Balanced page-aligned split when num_pages >= num_splits; 16-tok aligned sub-page otherwise
    uint kv_start, kv_end;
    if (num_pages >= a.num_splits) {
        const uint q_p = num_pages / a.num_splits;
        const uint r_p = num_pages - q_p * a.num_splits;
        const uint p_start = split_id * q_p + min(split_id, r_p);
        const uint p_cnt   = q_p + (split_id < r_p ? 1u : 0u);
        kv_start = p_start * 64u;
        kv_end   = min(seq_len, (p_start + p_cnt) * 64u);
    } else {
        const uint tps = ((seq_len + a.num_splits - 1u) / a.num_splits + 15u) & ~15u;
        kv_start = split_id * tps;
        kv_end   = min(seq_len, kv_start + tps);
    }

    const size_t sp_base = (size_t(s_idx) * size_t(a.num_splits) + size_t(split_id)) * 16u;
    if (kv_start >= kv_end) {
        if (a.num_splits > 1u && tid < 16u) {
            partial_ml[sp_base + size_t(tid)] = float2(-INFINITY, 0.0f);
        }
        return;
    }

    threadgroup MlaW4Bm16Smem sm;
    device bfloat* q_slot = q_latent + size_t(s_idx) * 9216u;
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tQ(q_slot, dextents<int32_t, 2>(576, 16));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tS(sm.S, dextents<int32_t, 2>(64, 16));
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tP(sm.P, dextents<int32_t, 2>(64, 16));

    constexpr auto desc_qk = matmul2d_descriptor(
        16, 64, static_cast<int>(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_pv = matmul2d_descriptor(
        16, 512, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk, execution_simdgroups<8>> op_qk;
    matmul2d<desc_pv, execution_simdgroups<8>> op_pv;

    auto mQ = tQ.slice(0, 0);
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tKV0(kv_pool, dextents<int32_t, 2>(576, 64));
    auto v0d = tKV0.slice(0, 0);
    auto o0 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(v0d), float>();
    #pragma unroll
    for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
        if (o0.is_valid_element(i)) o0[i] = 0.0f;
    }

    float m_reg[2] = {-INFINITY, -INFINITY};
    float l_reg[2] = {0.0f, 0.0f};
    const float scale_log2e = a.attn_scale * kMlaW4Log2E;
    const device int* pt = page_tables + size_t(slot_id) * size_t(a.max_pages);
    const uint col0 = lane * 2u;

    bool first_iter = true;
    uint kb = kv_start;
    while (kb < kv_end) {
        const uint page_end = min(kv_end, (kb & ~63u) + 64u);
        const uint nb = page_end - kb; // 1..64, never crosses a 64-tok page boundary!
        const uint pid = uint(pt[kb >> 6u]);
        device bfloat* chunk_kv = kv_pool + ((size_t(pid) * size_t(a.num_mla_layers) + size_t(a.mla_layer_idx)) * 64u + size_t(kb & 63u)) * 576u;
        tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tKV(chunk_kv, dextents<int32_t, 2>(576, int(nb)));

        auto mK = tKV.slice(0, 0);
        auto s_acc = op_qk.template get_destination_cooperative_tensor<decltype(mQ), decltype(mK), float>();
        op_qk.run(mQ, mK, s_acc);
        s_acc.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool sg_changed = false;
        if (nb == 64u) {
            #pragma unroll
            for (uint r = 0u; r < 2u; ++r) {
                const uint h = sgid * 2u + r;
                const float2 sv = ((const threadgroup float2*)(sm.S + h * 64u))[lane] * scale_log2e;
                const float m_old = m_reg[r];
                const float m_new = fmax(m_old, simd_max(fmax(sv.x, sv.y)));
                if (m_new > m_old) sg_changed = true;
                const float alp = first_iter ? 0.0f : exp2(m_old - m_new);
                const float2 pv = exp2(sv - m_new);
                ((threadgroup bfloat2*)(sm.P + h * 64u))[lane] = bfloat2(bfloat(pv.x), bfloat(pv.y));
                if (lane == 0u) sm.alpha[h] = alp;
                m_reg[r] = m_new;
                l_reg[r] = fma(l_reg[r], alp, simd_sum(pv.x + pv.y));
            }
        } else {
            const bool b0 = (col0 + 0u < nb);
            const bool b1 = (col0 + 1u < nb);
            #pragma unroll
            for (uint r = 0u; r < 2u; ++r) {
                const uint h = sgid * 2u + r;
                const float2 raw = ((const threadgroup float2*)(sm.S + h * 64u))[lane] * scale_log2e;
                const float s0 = b0 ? raw.x : -INFINITY;
                const float s1 = b1 ? raw.y : -INFINITY;
                const float m_old = m_reg[r];
                const float m_new = fmax(m_old, simd_max(fmax(s0, s1)));
                if (m_new > m_old) sg_changed = true;
                const float alp = (m_old > -INFINITY && m_new > -INFINITY) ? exp2(m_old - m_new) : 0.0f;
                const float p0 = b0 ? exp2(s0 - m_new) : 0.0f;
                const float p1 = b1 ? exp2(s1 - m_new) : 0.0f;
                ((threadgroup bfloat2*)(sm.P + h * 64u))[lane] = bfloat2(bfloat(p0), bfloat(p1));
                if (lane == 0u) sm.alpha[h] = alp;
                m_reg[r] = m_new;
                l_reg[r] = fma(l_reg[r], alp, simd_sum(p0 + p1));
            }
        }
        if (lane == 0u) sm.sg_chg[sgid] = (sg_changed && !first_iter) ? 1u : 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint any_res = (sm.sg_chg[0] | sm.sg_chg[1] | sm.sg_chg[2] | sm.sg_chg[3]) |
                             (sm.sg_chg[4] | sm.sg_chg[5] | sm.sg_chg[6] | sm.sg_chg[7]);
        if (any_res != 0u) {
            #pragma unroll
            for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
                if (o0.is_valid_element(i)) {
                    auto idx = o0.get_multidimensional_index(i);
                    o0[i] *= sm.alpha[uint(idx[1])];
                }
            }
        }

        auto mV = tKV.slice(0, 0);
        op_pv.run(tP, mV, o0);
        first_iter = false;
        kb += nb;
    }

    if (a.num_splits == 1u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0u) {
            #pragma unroll
            for (uint r = 0u; r < 2u; ++r) {
                const uint h = sgid * 2u + r;
                const float lv = l_reg[r];
                sm.alpha[h] = (lv > 0.0f) ? (1.0f / lv) : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device bfloat* o_dst = o_latent + size_t(s_idx) * 8192u;
        #pragma unroll
        for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
            if (o0.is_valid_element(i)) {
                auto idx = o0.get_multidimensional_index(i);
                const uint h = uint(idx[1]);
                o_dst[size_t(h) * 512u + size_t(idx[0])] = bfloat(o0[i] * sm.alpha[h]);
            }
        }
    } else {
        if (lane == 0u) {
            partial_ml[sp_base + size_t(sgid * 2u + 0u)] = float2(m_reg[0], l_reg[0]);
            partial_ml[sp_base + size_t(sgid * 2u + 1u)] = float2(m_reg[1], l_reg[1]);
        }
        tensor<device float, dextents<int32_t, 2>, tensor_inline> tPO(
            partial_o + sp_base * 512u, dextents<int32_t, 2>(512, 16));
        o0.store(tPO.slice(0, 0));
    }
}

// ----------------------------------------------------------------------------
// Kernel 2: hm_mla_latent_splitk_reduce_nax (Unfused 4-way parallel reduce -> o_latent)
//   Grid: (32, num_slots, 1), TG: (256, 1, 1), staticTGMem: 4,112 B
// ----------------------------------------------------------------------------
kernel void hm_mla_latent_splitk_reduce_nax(
    const device float* partial_o [[buffer(0)]],   // [num_slots, num_splits, 16, 512]
    const device float2* partial_ml [[buffer(1)]], // [num_slots, num_splits, 16]
    device bfloat* o_latent [[buffer(2)]],         // [num_slots, 16, 512]
    constant MlaDecodeW4Args& a [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint h = tgid.x >> 1u;
    const uint half_d = tgid.x & 1u;
    const uint s_idx = tgid.y;
    if (h >= 16u || s_idx >= a.num_slots) return;

    const size_t slot_sp_base = size_t(s_idx) * size_t(a.num_splits);
    float m_max = -INFINITY;
    for (uint sp = 0u; sp < a.num_splits; ++sp) {
        m_max = fmax(m_max, partial_ml[(slot_sp_base + size_t(sp)) * 16u + size_t(h)].x);
    }

    const uint sp_grp = tid >> 6u; // 0..3 (4-way split parallelism)
    const uint f4_loc = tid & 63u; // 0..63 (256 dims via float4)
    const uint f4_col = half_d * 64u + f4_loc;

    float l_part = 0.0f;
    float4 acc = float4(0.0f);
    for (uint sp = sp_grp; sp < a.num_splits; sp += 4u) {
        const size_t idx = (slot_sp_base + size_t(sp)) * 16u + size_t(h);
        const float2 ml = partial_ml[idx];
        if (ml.y > 0.0f) {
            const float w = exp2(ml.x - m_max);
            l_part = fma(ml.y, w, l_part);
            acc = fma(w, ((const device float4*)(partial_o + idx * 512u))[f4_col], acc);
        }
    }

    threadgroup float4 sm_acc[4][64]; // 4,096 B
    threadgroup float sm_l[4];        //    16 B
    sm_acc[sp_grp][f4_loc] = acc;
    if (f4_loc == 0u) sm_l[sp_grp] = l_part;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sp_grp == 0u) {
        const float l_sum = (sm_l[0] + sm_l[1]) + (sm_l[2] + sm_l[3]);
        const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        const float4 tot = ((sm_acc[0][f4_loc] + sm_acc[1][f4_loc]) +
                            (sm_acc[2][f4_loc] + sm_acc[3][f4_loc])) * inv_l;
        device bfloat2* dst = (device bfloat2*)(o_latent + size_t(s_idx) * 8192u + size_t(h) * 512u + f4_col * 4u);
        dst[0] = bfloat2(bfloat(tot.x), bfloat(tot.y));
        dst[1] = bfloat2(bfloat(tot.z), bfloat(tot.w));
    }
}

// ----------------------------------------------------------------------------
// Kernels 3 & 4: Fused 4-Way Parallel Split-K Reduce + W_uv Out-Proj + Sigmoid(g_gate)
//   Eliminates o_latent DRAM round-trip + 1 GPU memory barrier per MLA layer!
//   - hm_mla_latent_splitk_reduce_out_gate_nax    : Grid (16, C, 1), TG (512, 1, 1) [C >= 2]
//   - hm_mla_latent_splitk_reduce_out_gate_nax_d2 : Grid (32, C, 1), TG (512, 1, 1) [C == 1]
//   staticTGMem: 8,208 B
// ----------------------------------------------------------------------------
template <bool SPLIT_D2>
static inline void hm_mla_w4_reduce_out_gate_impl(
    const device float* partial_o,
    const device float2* partial_ml,
    const device bfloat* W_uv,
    const device bfloat* g_gate,
    device bfloat* o_gated,
    constant MlaDecodeW4Args& a,
    threadgroup float4 (*sm_acc)[128],
    threadgroup float* sm_l,
    uint2 tgid, uint tid, uint sgid, uint lane
) {
    const uint h = SPLIT_D2 ? (tgid.x >> 1u) : tgid.x;
    const uint half_d = SPLIT_D2 ? (tgid.x & 1u) : 0u;
    const uint s_idx = tgid.y;
    if (h >= 16u || s_idx >= a.num_slots) return;

    const size_t slot_sp_base = size_t(s_idx) * size_t(a.num_splits);
    float m_max = -INFINITY;
    for (uint sp = 0u; sp < a.num_splits; ++sp) {
        m_max = fmax(m_max, partial_ml[(slot_sp_base + size_t(sp)) * 16u + size_t(h)].x);
    }

    const uint sp_grp = tid >> 7u;  // 0..3 (4-way split parallelism)
    const uint f4_col = tid & 127u; // 0..127 (all 512 dims)

    float l_part = 0.0f;
    float4 acc = float4(0.0f);
    for (uint sp = sp_grp; sp < a.num_splits; sp += 4u) {
        const size_t idx = (slot_sp_base + size_t(sp)) * 16u + size_t(h);
        const float2 ml = partial_ml[idx];
        if (ml.y > 0.0f) {
            const float w = exp2(ml.x - m_max);
            l_part = fma(ml.y, w, l_part);
            acc = fma(w, ((const device float4*)(partial_o + idx * 512u))[f4_col], acc);
        }
    }

    sm_acc[sp_grp][f4_col] = acc;
    if (f4_col == 0u) sm_l[sp_grp] = l_part;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sp_grp == 0u) {
        const float l_sum = (sm_l[0] + sm_l[1]) + (sm_l[2] + sm_l[3]);
        const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        const float4 tot = ((sm_acc[0][f4_col] + sm_acc[1][f4_col]) +
                            (sm_acc[2][f4_col] + sm_acc[3][f4_col])) * inv_l;
        sm_acc[0][f4_col] = float4(float(bfloat(tot.x)), float(bfloat(tot.y)),
                                   float(bfloat(tot.z)), float(bfloat(tot.w)));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float4 of0 = sm_acc[0][lane * 4u + 0u];
    const float4 of1 = sm_acc[0][lane * 4u + 1u];
    const float4 of2 = sm_acc[0][lane * 4u + 2u];
    const float4 of3 = sm_acc[0][lane * 4u + 3u];
    const float g_val = hm_mla_w4_sigmoid(float(g_gate[size_t(s_idx) * 16u + size_t(h)]));

    const device uint4* w_head = (const device uint4*)(W_uv + size_t(h) * (128u * 512u));
    device bfloat* dst_head = o_gated + size_t(s_idx) * 2048u + size_t(h) * 128u;
    constexpr uint ROWS_PER_SG = SPLIT_D2 ? 4u : 8u;
    const uint d_start = (SPLIT_D2 ? (half_d * 64u) : 0u) + sgid * ROWS_PER_SG;

    #pragma unroll
    for (uint d = d_start; d < d_start + ROWS_PER_SG; d += 4u) {
        const device uint4* wp0 = w_head + size_t(d + 0u) * 64u + lane * 2u;
        const device uint4* wp1 = w_head + size_t(d + 1u) * 64u + lane * 2u;
        const device uint4* wp2 = w_head + size_t(d + 2u) * 64u + lane * 2u;
        const device uint4* wp3 = w_head + size_t(d + 3u) * 64u + lane * 2u;

        const uint4 l0 = wp0[0], h0 = wp0[1];
        const uint4 l1 = wp1[0], h1 = wp1[1];
        const uint4 l2 = wp2[0], h2 = wp2[1];
        const uint4 l3 = wp3[0], h3 = wp3[1];

        float4 wf0, wf1, wf2, wf3;
        hm_mla_w4_unpack_bf16_16(l0, h0, wf0, wf1, wf2, wf3);
        const float s0 = simd_sum((dot(of0, wf0) + dot(of1, wf1)) + (dot(of2, wf2) + dot(of3, wf3)));
        hm_mla_w4_unpack_bf16_16(l1, h1, wf0, wf1, wf2, wf3);
        const float s1 = simd_sum((dot(of0, wf0) + dot(of1, wf1)) + (dot(of2, wf2) + dot(of3, wf3)));
        hm_mla_w4_unpack_bf16_16(l2, h2, wf0, wf1, wf2, wf3);
        const float s2 = simd_sum((dot(of0, wf0) + dot(of1, wf1)) + (dot(of2, wf2) + dot(of3, wf3)));
        hm_mla_w4_unpack_bf16_16(l3, h3, wf0, wf1, wf2, wf3);
        const float s3 = simd_sum((dot(of0, wf0) + dot(of1, wf1)) + (dot(of2, wf2) + dot(of3, wf3)));

        if (lane == 0u) {
            device bfloat2* d2 = (device bfloat2*)(dst_head + d);
            d2[0] = bfloat2(bfloat(s0 * g_val), bfloat(s1 * g_val));
            d2[1] = bfloat2(bfloat(s2 * g_val), bfloat(s3 * g_val));
        }
    }
}

kernel void hm_mla_latent_splitk_reduce_out_gate_nax(
    const device float* partial_o [[buffer(0)]],
    const device float2* partial_ml [[buffer(1)]],
    const device bfloat* W_uv [[buffer(2)]],
    const device bfloat* g_gate [[buffer(3)]],
    device bfloat* o_gated [[buffer(4)]],
    constant MlaDecodeW4Args& a [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float4 sm_acc[4][128]; // 8,192 B
    threadgroup float sm_l[4];         //    16 B
    hm_mla_w4_reduce_out_gate_impl<false>(
        partial_o, partial_ml, W_uv, g_gate, o_gated, a, sm_acc, sm_l, tgid, tid, sgid, lane);
}

kernel void hm_mla_latent_splitk_reduce_out_gate_nax_d2(
    const device float* partial_o [[buffer(0)]],
    const device float2* partial_ml [[buffer(1)]],
    const device bfloat* W_uv [[buffer(2)]],
    const device bfloat* g_gate [[buffer(3)]],
    device bfloat* o_gated [[buffer(4)]],
    constant MlaDecodeW4Args& a [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float4 sm_acc[4][128]; // 8,192 B
    threadgroup float sm_l[4];         //    16 B
    hm_mla_w4_reduce_out_gate_impl<true>(
        partial_o, partial_ml, W_uv, g_gate, o_gated, a, sm_acc, sm_l, tgid, tid, sgid, lane);
}

// ============================================================================
// TRACK 4B: Absorbed BF16 NAX FlashMLA Prefill (past_len > 0) & Spec Verify
// ============================================================================

// ----------------------------------------------------------------------------
// Kernel 5: hm_mla_pack_kv_contig
//   Packs paged kv_pool window [kv_win_start, kv_win_start + kv_win_len) into
//   contiguous [kv_win_len, 576] BF16 for 55 TF BN=256 NAX FlashMLA.
//   Grid: ((kv_win_len + 63) / 64, 1, 1), TG: (256, 1, 1), staticTGMem: 0 B
// ----------------------------------------------------------------------------
kernel void hm_mla_pack_kv_contig(
    const device uint4* kv_pool [[buffer(0)]],
    const device int* page_tables [[buffer(1)]],
    device uint4* kv_contig [[buffer(2)]],
    constant MlaPrefillW4Args& a [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint local_tok0 = tgid * 64u;
    if (local_tok0 >= a.kv_win_len) return;
    const uint nb = min(64u, a.kv_win_len - local_tok0);
    const uint global_page = (a.kv_win_start + local_tok0) >> 6u;
    const device int* pt = page_tables + size_t(a.slot_id) * size_t(a.max_pages);
    const uint pid = uint(pt[global_page]);
    const device uint4* src = kv_pool + (size_t(pid) * size_t(a.num_mla_layers) + size_t(a.mla_layer_idx)) * (64u * 72u);
    device uint4* dst = kv_contig + size_t(local_tok0) * 72u;
    const uint cnt = nb * 72u;
    for (uint i = tid; i < cnt; i += 256u) {
        dst[i] = src[i];
    }
}

// ----------------------------------------------------------------------------
// Kernel 6: hm_mla_latent_prefill_nax_contig
//   54.9 TFLOPS Zero-Transpose Head-Batched Absorbed BF16 NAX FlashMLA Prefill
//   - BM = 32 (2 consecutive tokens x all 16 heads contiguous in q_latent [M, 16, 576]!)
//   - BN = 256, BN_V = 256, 8 SGs (256 threads) -> 1,024 outputs/SG on BOTH QK and PV (60 TF NAX!)
//   - 64 acc floats/thread (zero register spill!), 32,768 B aliased TG-SRAM
//   - Supports:
//       * win_mode == 0, num_splits == 1 : single-pass -> coalesced uint4 BF16 o_latent
//       * win_mode == 0, num_splits >  1 : Split-K (e.g. M = 16..127) -> partial_o / partial_ml
//       * win_mode == 1 / 2 / 3          : L2-resident windowed online merge (e.g. win_cap = 16,384
//                                          tokens = 18.9 MB in existing scratch for infinite context!)
//   Grid: ((M + 1) / 2, num_splits, 1), TG: (256, 1, 1), staticTGMem: 32,768 B
// ----------------------------------------------------------------------------
union MlaW4Prefill32x256Smem {
    float S[32 * 256]; // 32,768 B (reused for coalesced uint4 BF16 O epilogue!)
    struct {
        bfloat P[32 * 256]; // 16,384 B
        float alpha[32];    //    128 B
        uint sg_chg[8];     //     32 B
    } pv;
};

kernel void hm_mla_latent_prefill_nax_contig(
    device bfloat* q_latent [[buffer(0)]],   // [M, 16, 576]
    device bfloat* kv_contig [[buffer(1)]],  // [kv_win_len, 576]
    device bfloat* o_latent [[buffer(2)]],   // [M, 16, 512]
    device float* partial_o [[buffer(3)]],   // [num_splits, M, 16, 512] (or [1, M, 16, 512] windowed)
    device float2* partial_ml [[buffer(4)]], // [num_splits, M, 16]
    constant MlaPrefillW4Args& a [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint nqt = (a.M + 1u) >> 1u;
    const uint split_id = tgid.y;
    if (tgid.x >= nqt || split_id >= a.num_splits) return;

    const uint q_tile = nqt - 1u - tgid.x;
    const uint m0 = q_tile * 2u;
    const uint row0 = m0 * 16u;
    const uint valid_toks = min(2u, a.M - m0);
    const uint total_rows = a.M * 16u;
    const uint max_global_kv = a.past_len + m0 + valid_toks;

    const uint win_end_global = min(max_global_kv, a.kv_win_start + a.kv_win_len);
    const uint local_max = (win_end_global > a.kv_win_start) ? (win_end_global - a.kv_win_start) : 0u;

    uint kv_start = 0u;
    uint kv_end = local_max;
    if (a.num_splits > 1u) {
        const uint num_blocks = (local_max + 255u) >> 8u;
        if (num_blocks >= a.num_splits) {
            const uint qb = num_blocks / a.num_splits;
            const uint rb = num_blocks - qb * a.num_splits;
            const uint b0 = split_id * qb + min(split_id, rb);
            const uint bc = qb + (split_id < rb ? 1u : 0u);
            kv_start = b0 * 256u;
            kv_end   = min(local_max, (b0 + bc) * 256u);
        } else {
            const uint tps = ((local_max + a.num_splits - 1u) / a.num_splits + 31u) & ~31u;
            kv_start = split_id * tps;
            kv_end   = min(local_max, kv_start + tps);
        }
    }

    if (kv_start >= kv_end) {
        if (a.num_splits > 1u) {
            const size_t ml_base = size_t(split_id) * size_t(total_rows) + size_t(row0);
            const uint vr = valid_toks * 16u;
            if (tid < vr) partial_ml[ml_base + size_t(tid)] = float2(-INFINITY, 0.0f);
        } else if (a.win_mode == 3u) {
            // Final window has 0 causal keys for this tile: normalize checkpoint -> o_latent!
            const uint vr = valid_toks * 16u;
            const uint u4_c = tid & 31u;
            for (uint lm = tid >> 5u; lm < vr; lm += 8u) {
                const uint gr = row0 + lm;
                const float lv = partial_ml[gr].y;
                const float inv_l = (lv > 0.0f) ? (1.0f / lv) : 0.0f;
                const device float4* src = (const device float4*)(partial_o + size_t(gr) * 512u + u4_c * 16u);
                const float4 a0 = src[0] * inv_l, a1 = src[1] * inv_l;
                const float4 a2 = src[2] * inv_l, a3 = src[3] * inv_l;
                device uint4* dst = (device uint4*)(o_latent + size_t(gr) * 512u + u4_c * 16u);
                dst[0] = uint4(as_type<uint>(bfloat2(bfloat(a0.x), bfloat(a0.y))),
                               as_type<uint>(bfloat2(bfloat(a0.z), bfloat(a0.w))),
                               as_type<uint>(bfloat2(bfloat(a1.x), bfloat(a1.y))),
                               as_type<uint>(bfloat2(bfloat(a1.z), bfloat(a1.w))));
                dst[1] = uint4(as_type<uint>(bfloat2(bfloat(a2.x), bfloat(a2.y))),
                               as_type<uint>(bfloat2(bfloat(a2.z), bfloat(a2.w))),
                               as_type<uint>(bfloat2(bfloat(a3.x), bfloat(a3.y))),
                               as_type<uint>(bfloat2(bfloat(a3.z), bfloat(a3.w))));
            }
        }
        return;
    }

    threadgroup MlaW4Prefill32x256Smem sm;
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tQ(q_latent, dextents<int32_t, 2>(576, int(total_rows)));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tKV(kv_contig, dextents<int32_t, 2>(576, int(a.kv_win_len)));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tS(sm.S, dextents<int32_t, 2>(256, 32));
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tP(sm.pv.P, dextents<int32_t, 2>(256, 32));

    constexpr auto desc_qk = matmul2d_descriptor(
        32, 256, static_cast<int>(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_pv = matmul2d_descriptor(
        32, 256, 256, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk, execution_simdgroups<8>> op_qk;
    matmul2d<desc_pv, execution_simdgroups<8>> op_pv;

    auto mQ = tQ.slice(0, int(row0));
    auto v0d = tKV.slice(0, 0);
    auto o0 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(v0d), float>();
    auto o1 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(v0d), float>();
    #pragma unroll
    for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
        if (o0.is_valid_element(i)) { o0[i] = 0.0f; o1[i] = 0.0f; }
    }

    float m_reg[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    float l_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const float scale_log2e = a.attn_scale * kMlaW4Log2E;
    const uint unmasked_limit = a.past_len + m0;
    const uint c0 = lane * 8u;

    bool first_iter = true;
    for (uint kb = kv_start; kb < kv_end; kb += 256u) {
        const uint nb = min(256u, kv_end - kb);
        const uint gkb = a.kv_win_start + kb;
        auto mK = tKV.slice(0, int(kb));
        auto s_acc = op_qk.template get_destination_cooperative_tensor<decltype(mQ), decltype(mK), float>();
        op_qk.run(mQ, mK, s_acc);
        s_acc.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bfloat4 p_lo[4], p_hi[4];
        float a_reg[4];
        bool sg_changed = false;
        if (nb == 256u && gkb + 256u <= unmasked_limit) {
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                const uint lm = sgid * 4u + r;
                const threadgroup float4* sp4 = (const threadgroup float4*)(sm.S + lm * 256u);
                const float4 sv0 = sp4[lane * 2u + 0u] * scale_log2e;
                const float4 sv1 = sp4[lane * 2u + 1u] * scale_log2e;
                const float mx0 = fmax(fmax(sv0.x, sv0.y), fmax(sv0.z, sv0.w));
                const float mx1 = fmax(fmax(sv1.x, sv1.y), fmax(sv1.z, sv1.w));
                const float m_old = m_reg[r];
                const float m_new = fmax(m_old, simd_max(fmax(mx0, mx1)));
                if (m_new > m_old) sg_changed = true;
                const float alp = first_iter ? 0.0f : exp2(m_old - m_new);
                const float4 pv0 = exp2(sv0 - m_new);
                const float4 pv1 = exp2(sv1 - m_new);
                p_lo[r] = bfloat4(bfloat(pv0.x), bfloat(pv0.y), bfloat(pv0.z), bfloat(pv0.w));
                p_hi[r] = bfloat4(bfloat(pv1.x), bfloat(pv1.y), bfloat(pv1.z), bfloat(pv1.w));
                a_reg[r] = alp;
                m_reg[r] = m_new;
                const float s_loc = ((pv0.x + pv0.y) + (pv0.z + pv0.w)) + ((pv1.x + pv1.y) + (pv1.z + pv1.w));
                l_reg[r] = fma(l_reg[r], alp, simd_sum(s_loc));
            }
        } else {
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                const uint lm = sgid * 4u + r;
                const uint gm = m0 + (lm >> 4u);
                const uint q_pos = a.past_len + gm;
                const bool v_q = (gm < a.M);
                const threadgroup float4* sp4 = (const threadgroup float4*)(sm.S + lm * 256u);
                const float4 raw0 = sp4[lane * 2u + 0u] * scale_log2e;
                const float4 raw1 = sp4[lane * 2u + 1u] * scale_log2e;
                const bool b0 = v_q && (c0 + 0u < nb) && (gkb + c0 + 0u <= q_pos);
                const bool b1 = v_q && (c0 + 1u < nb) && (gkb + c0 + 1u <= q_pos);
                const bool b2 = v_q && (c0 + 2u < nb) && (gkb + c0 + 2u <= q_pos);
                const bool b3 = v_q && (c0 + 3u < nb) && (gkb + c0 + 3u <= q_pos);
                const bool b4 = v_q && (c0 + 4u < nb) && (gkb + c0 + 4u <= q_pos);
                const bool b5 = v_q && (c0 + 5u < nb) && (gkb + c0 + 5u <= q_pos);
                const bool b6 = v_q && (c0 + 6u < nb) && (gkb + c0 + 6u <= q_pos);
                const bool b7 = v_q && (c0 + 7u < nb) && (gkb + c0 + 7u <= q_pos);
                const float s0 = b0 ? raw0.x : -INFINITY, s1 = b1 ? raw0.y : -INFINITY;
                const float s2 = b2 ? raw0.z : -INFINITY, s3 = b3 ? raw0.w : -INFINITY;
                const float s4 = b4 ? raw1.x : -INFINITY, s5 = b5 ? raw1.y : -INFINITY;
                const float s6 = b6 ? raw1.z : -INFINITY, s7 = b7 ? raw1.w : -INFINITY;
                const float mx = fmax(fmax(fmax(s0, s1), fmax(s2, s3)), fmax(fmax(s4, s5), fmax(s6, s7)));
                const float m_old = m_reg[r];
                const float m_new = fmax(m_old, simd_max(mx));
                if (m_new > m_old) sg_changed = true;
                const float alp = (m_old > -INFINITY && m_new > -INFINITY) ? exp2(m_old - m_new) : 0.0f;
                const float p0 = b0 ? exp2(s0 - m_new) : 0.0f, p1 = b1 ? exp2(s1 - m_new) : 0.0f;
                const float p2 = b2 ? exp2(s2 - m_new) : 0.0f, p3 = b3 ? exp2(s3 - m_new) : 0.0f;
                const float p4 = b4 ? exp2(s4 - m_new) : 0.0f, p5 = b5 ? exp2(s5 - m_new) : 0.0f;
                const float p6 = b6 ? exp2(s6 - m_new) : 0.0f, p7 = b7 ? exp2(s7 - m_new) : 0.0f;
                p_lo[r] = bfloat4(bfloat(p0), bfloat(p1), bfloat(p2), bfloat(p3));
                p_hi[r] = bfloat4(bfloat(p4), bfloat(p5), bfloat(p6), bfloat(p7));
                a_reg[r] = alp;
                m_reg[r] = m_new;
                l_reg[r] = fma(l_reg[r], alp, simd_sum(((p0 + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7))));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            const uint lm = sgid * 4u + r;
            threadgroup bfloat4* dst4 = (threadgroup bfloat4*)(sm.pv.P + lm * 256u);
            dst4[lane * 2u + 0u] = p_lo[r];
            dst4[lane * 2u + 1u] = p_hi[r];
            if (lane == 0u) sm.pv.alpha[lm] = a_reg[r];
        }
        if (lane == 0u) sm.pv.sg_chg[sgid] = (sg_changed && !first_iter) ? 1u : 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint any_res = (sm.pv.sg_chg[0] | sm.pv.sg_chg[1] | sm.pv.sg_chg[2] | sm.pv.sg_chg[3]) |
                             (sm.pv.sg_chg[4] | sm.pv.sg_chg[5] | sm.pv.sg_chg[6] | sm.pv.sg_chg[7]);
        if (any_res != 0u) {
            #pragma unroll
            for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
                if (o0.is_valid_element(i)) {
                    auto idx = o0.get_multidimensional_index(i);
                    const float alp = sm.pv.alpha[uint(idx[1])];
                    o0[i] *= alp; o1[i] *= alp;
                }
            }
        }
        auto v0 = tKV.slice(0, int(kb));   op_pv.run(tP, v0, o0);
        auto v1 = tKV.slice(256, int(kb)); op_pv.run(tP, v1, o1);
        first_iter = false;
        if (kb + 256u < kv_end) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (a.num_splits > 1u || a.win_mode == 1u) {
        const size_t ml_base = size_t(split_id) * size_t(total_rows) + size_t(row0);
        if (lane == 0u) {
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                const uint lm = sgid * 4u + r;
                if (row0 + lm < total_rows) partial_ml[ml_base + size_t(lm)] = float2(m_reg[r], l_reg[r]);
            }
        }
        device float* po_sp = partial_o + size_t(split_id) * size_t(total_rows) * 512u;
        tensor<device float, dextents<int32_t, 2>, tensor_inline> tPO(po_sp, dextents<int32_t, 2>(512, int(total_rows)));
        o0.store(tPO.slice(0, int(row0)));
        o1.store(tPO.slice(256, int(row0)));
    } else if (a.win_mode == 0u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0u) {
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                const uint lm = sgid * 4u + r;
                const float lv = l_reg[r];
                sm.pv.alpha[lm] = (lv > 0.0f) ? (1.0f / lv) : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
            if (o0.is_valid_element(i)) {
                auto idx = o0.get_multidimensional_index(i);
                const float inv_l = sm.pv.alpha[uint(idx[1])];
                o0[i] *= inv_l; o1[i] *= inv_l;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint r_loc = tid >> 5u;
        const uint u4_c  = tid & 31u;
        o0.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint pass = 0u; pass < 4u; ++pass) {
            const uint lm = pass * 8u + r_loc;
            const uint gr = row0 + lm;
            if (gr < total_rows) {
                const threadgroup float4* src = (const threadgroup float4*)(sm.S + lm * 256u + u4_c * 8u);
                const float4 a0 = src[0], a1 = src[1];
                ((device uint4*)(o_latent + size_t(gr) * 512u))[u4_c] = uint4(
                    as_type<uint>(bfloat2(bfloat(a0.x), bfloat(a0.y))),
                    as_type<uint>(bfloat2(bfloat(a0.z), bfloat(a0.w))),
                    as_type<uint>(bfloat2(bfloat(a1.x), bfloat(a1.y))),
                    as_type<uint>(bfloat2(bfloat(a1.z), bfloat(a1.w))));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        o1.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint pass = 0u; pass < 4u; ++pass) {
            const uint lm = pass * 8u + r_loc;
            const uint gr = row0 + lm;
            if (gr < total_rows) {
                const threadgroup float4* src = (const threadgroup float4*)(sm.S + lm * 256u + u4_c * 8u);
                const float4 a0 = src[0], a1 = src[1];
                ((device uint4*)(o_latent + size_t(gr) * 512u + 256u))[u4_c] = uint4(
                    as_type<uint>(bfloat2(bfloat(a0.x), bfloat(a0.y))),
                    as_type<uint>(bfloat2(bfloat(a0.z), bfloat(a0.w))),
                    as_type<uint>(bfloat2(bfloat(a1.x), bfloat(a1.y))),
                    as_type<uint>(bfloat2(bfloat(a1.z), bfloat(a1.w))));
            }
        }
    } else {
        // Windowed online merge (win_mode == 2: middle checkpoint, win_mode == 3: final -> o_latent)
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float wp_r[4], wc_r[4], invl_r[4];
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            const uint lm = sgid * 4u + r;
            const uint gr = row0 + lm;
            if (gr < total_rows) {
                const float2 prev = partial_ml[gr];
                const float m_new = fmax(prev.x, m_reg[r]);
                const float wp = (prev.y > 0.0f && m_new > -INFINITY) ? exp2(prev.x - m_new) : 0.0f;
                const float wc = (l_reg[r] > 0.0f && m_new > -INFINITY) ? exp2(m_reg[r] - m_new) : 0.0f;
                const float l_new = fma(prev.y, wp, l_reg[r] * wc);
                wp_r[r] = wp; wc_r[r] = wc; invl_r[r] = (l_new > 0.0f) ? (1.0f / l_new) : 0.0f;
                if (a.win_mode == 2u && lane == 0u) partial_ml[gr] = float2(m_new, l_new);
            } else {
                wp_r[r] = 0.0f; wc_r[r] = 0.0f; invl_r[r] = 0.0f;
            }
        }
        o0.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            const uint lm = sgid * 4u + r;
            const uint gr = row0 + lm;
            if (gr < total_rows) {
                const threadgroup float4* cur = (const threadgroup float4*)(sm.S + lm * 256u + lane * 8u);
                device float4* prv = (device float4*)(partial_o + size_t(gr) * 512u + lane * 8u);
                const float4 m0v = fma(wc_r[r], cur[0], prv[0] * wp_r[r]);
                const float4 m1v = fma(wc_r[r], cur[1], prv[1] * wp_r[r]);
                if (a.win_mode == 2u) {
                    prv[0] = m0v; prv[1] = m1v;
                } else {
                    const float4 a0 = m0v * invl_r[r], a1 = m1v * invl_r[r];
                    ((device uint4*)(o_latent + size_t(gr) * 512u))[lane] = uint4(
                        as_type<uint>(bfloat2(bfloat(a0.x), bfloat(a0.y))),
                        as_type<uint>(bfloat2(bfloat(a0.z), bfloat(a0.w))),
                        as_type<uint>(bfloat2(bfloat(a1.x), bfloat(a1.y))),
                        as_type<uint>(bfloat2(bfloat(a1.z), bfloat(a1.w))));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        o1.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            const uint lm = sgid * 4u + r;
            const uint gr = row0 + lm;
            if (gr < total_rows) {
                const threadgroup float4* cur = (const threadgroup float4*)(sm.S + lm * 256u + lane * 8u);
                device float4* prv = (device float4*)(partial_o + size_t(gr) * 512u + 256u + lane * 8u);
                const float4 m0v = fma(wc_r[r], cur[0], prv[0] * wp_r[r]);
                const float4 m1v = fma(wc_r[r], cur[1], prv[1] * wp_r[r]);
                if (a.win_mode == 2u) {
                    prv[0] = m0v; prv[1] = m1v;
                } else {
                    const float4 a0 = m0v * invl_r[r], a1 = m1v * invl_r[r];
                    ((device uint4*)(o_latent + size_t(gr) * 512u + 256u))[lane] = uint4(
                        as_type<uint>(bfloat2(bfloat(a0.x), bfloat(a0.y))),
                        as_type<uint>(bfloat2(bfloat(a0.z), bfloat(a0.w))),
                        as_type<uint>(bfloat2(bfloat(a1.x), bfloat(a1.y))),
                        as_type<uint>(bfloat2(bfloat(a1.z), bfloat(a1.w))));
                }
            }
        }
    }
}

// ----------------------------------------------------------------------------
// Kernel 7: hm_mla_latent_prefill_nax_paged_bm16
//   Zero-Pack Split-K Head-Batched Paged BF16 NAX for Speculative Verify (M = 2..15)
//   - 1 token x all 16 heads per TG (zero padding waste!), 6,240 B TG-SRAM -> 4 TGs/core!
//   - 20.3x - 21.0x faster than baseline at (M=5, past_len=8192/32768)!
//   Grid: (M, num_splits, 1), TG: (256, 1, 1), staticTGMem: 6,240 B
// ----------------------------------------------------------------------------
kernel void hm_mla_latent_prefill_nax_paged_bm16(
    device bfloat* q_latent [[buffer(0)]],       // [M, 16, 576]
    device bfloat* kv_pool [[buffer(1)]],        // [num_pages, 6, 64, 576]
    const device int* page_tables [[buffer(2)]], // [max_slots, max_pages]
    device bfloat* o_latent [[buffer(3)]],       // [M, 16, 512]             (num_splits == 1)
    device float* partial_o [[buffer(4)]],       // [num_splits, M, 16, 512] (num_splits > 1)
    device float2* partial_ml [[buffer(5)]],     // [num_splits, M, 16]      (num_splits > 1)
    constant MlaPrefillW4Args& a [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint m = tgid.x;
    const uint split_id = tgid.y;
    if (m >= a.M || split_id >= a.num_splits) return;

    const uint row0 = m * 16u;
    const uint total_rows = a.M * 16u;
    const uint max_kv_end = a.past_len + m + 1u;

    uint kv_start = 0u;
    uint kv_end = max_kv_end;
    if (a.num_splits > 1u) {
        const uint num_pages = (max_kv_end + 63u) >> 6u;
        if (num_pages >= a.num_splits) {
            const uint q_p = num_pages / a.num_splits;
            const uint r_p = num_pages - q_p * a.num_splits;
            const uint p_start = split_id * q_p + min(split_id, r_p);
            const uint p_cnt   = q_p + (split_id < r_p ? 1u : 0u);
            kv_start = p_start * 64u;
            kv_end   = min(max_kv_end, (p_start + p_cnt) * 64u);
        } else {
            const uint tps = ((max_kv_end + a.num_splits - 1u) / a.num_splits + 15u) & ~15u;
            kv_start = split_id * tps;
            kv_end   = min(max_kv_end, kv_start + tps);
        }
        if (kv_start >= kv_end) {
            const size_t ml_base = size_t(split_id) * size_t(total_rows) + size_t(row0);
            if (tid < 16u) partial_ml[ml_base + size_t(tid)] = float2(-INFINITY, 0.0f);
            return;
        }
    }

    threadgroup MlaW4Bm16Smem sm;
    device bfloat* q_tok = q_latent + size_t(m) * 9216u;
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tQ(q_tok, dextents<int32_t, 2>(576, 16));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tS(sm.S, dextents<int32_t, 2>(64, 16));
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tP(sm.P, dextents<int32_t, 2>(64, 16));

    constexpr auto desc_qk = matmul2d_descriptor(
        16, 64, static_cast<int>(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_pv = matmul2d_descriptor(
        16, 512, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk, execution_simdgroups<8>> op_qk;
    matmul2d<desc_pv, execution_simdgroups<8>> op_pv;

    auto mQ = tQ.slice(0, 0);
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tKV0(kv_pool, dextents<int32_t, 2>(576, 64));
    auto v0d = tKV0.slice(0, 0);
    auto o0 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(v0d), float>();
    #pragma unroll
    for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
        if (o0.is_valid_element(i)) o0[i] = 0.0f;
    }

    float m_reg[2] = {-INFINITY, -INFINITY};
    float l_reg[2] = {0.0f, 0.0f};
    const float scale_log2e = a.attn_scale * kMlaW4Log2E;
    const device int* pt = page_tables + size_t(a.slot_id) * size_t(a.max_pages);
    const uint col0 = lane * 2u;

    bool first_iter = true;
    uint kb = kv_start;
    while (kb < kv_end) {
        const uint page_end = min(kv_end, (kb & ~63u) + 64u);
        const uint nb = page_end - kb;
        const uint pid = uint(pt[kb >> 6u]);
        device bfloat* chunk_kv = kv_pool + ((size_t(pid) * size_t(a.num_mla_layers) + size_t(a.mla_layer_idx)) * 64u + size_t(kb & 63u)) * 576u;
        tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tKV(chunk_kv, dextents<int32_t, 2>(576, int(nb)));

        auto mK = tKV.slice(0, 0);
        auto s_acc = op_qk.template get_destination_cooperative_tensor<decltype(mQ), decltype(mK), float>();
        op_qk.run(mQ, mK, s_acc);
        s_acc.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool sg_changed = false;
        if (nb == 64u) {
            #pragma unroll
            for (uint r = 0u; r < 2u; ++r) {
                const uint h = sgid * 2u + r;
                const float2 sv = ((const threadgroup float2*)(sm.S + h * 64u))[lane] * scale_log2e;
                const float m_old = m_reg[r];
                const float m_new = fmax(m_old, simd_max(fmax(sv.x, sv.y)));
                if (m_new > m_old) sg_changed = true;
                const float alp = first_iter ? 0.0f : exp2(m_old - m_new);
                const float2 pv = exp2(sv - m_new);
                ((threadgroup bfloat2*)(sm.P + h * 64u))[lane] = bfloat2(bfloat(pv.x), bfloat(pv.y));
                if (lane == 0u) sm.alpha[h] = alp;
                m_reg[r] = m_new;
                l_reg[r] = fma(l_reg[r], alp, simd_sum(pv.x + pv.y));
            }
        } else {
            const bool b0 = (col0 + 0u < nb);
            const bool b1 = (col0 + 1u < nb);
            #pragma unroll
            for (uint r = 0u; r < 2u; ++r) {
                const uint h = sgid * 2u + r;
                const float2 raw = ((const threadgroup float2*)(sm.S + h * 64u))[lane] * scale_log2e;
                const float s0 = b0 ? raw.x : -INFINITY;
                const float s1 = b1 ? raw.y : -INFINITY;
                const float m_old = m_reg[r];
                const float m_new = fmax(m_old, simd_max(fmax(s0, s1)));
                if (m_new > m_old) sg_changed = true;
                const float alp = (m_old > -INFINITY && m_new > -INFINITY) ? exp2(m_old - m_new) : 0.0f;
                const float p0 = b0 ? exp2(s0 - m_new) : 0.0f;
                const float p1 = b1 ? exp2(s1 - m_new) : 0.0f;
                ((threadgroup bfloat2*)(sm.P + h * 64u))[lane] = bfloat2(bfloat(p0), bfloat(p1));
                if (lane == 0u) sm.alpha[h] = alp;
                m_reg[r] = m_new;
                l_reg[r] = fma(l_reg[r], alp, simd_sum(p0 + p1));
            }
        }
        if (lane == 0u) sm.sg_chg[sgid] = (sg_changed && !first_iter) ? 1u : 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint any_res = (sm.sg_chg[0] | sm.sg_chg[1] | sm.sg_chg[2] | sm.sg_chg[3]) |
                             (sm.sg_chg[4] | sm.sg_chg[5] | sm.sg_chg[6] | sm.sg_chg[7]);
        if (any_res != 0u) {
            #pragma unroll
            for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
                if (o0.is_valid_element(i)) {
                    auto idx = o0.get_multidimensional_index(i);
                    o0[i] *= sm.alpha[uint(idx[1])];
                }
            }
        }
        auto mV = tKV.slice(0, 0);
        op_pv.run(tP, mV, o0);
        first_iter = false;
        kb += nb;
    }

    if (a.num_splits == 1u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0u) {
            #pragma unroll
            for (uint r = 0u; r < 2u; ++r) {
                const uint h = sgid * 2u + r;
                const float lv = l_reg[r];
                sm.alpha[h] = (lv > 0.0f) ? (1.0f / lv) : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device bfloat* o_dst = o_latent + size_t(m) * 8192u;
        #pragma unroll
        for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
            if (o0.is_valid_element(i)) {
                auto idx = o0.get_multidimensional_index(i);
                const uint h = uint(idx[1]);
                o_dst[size_t(h) * 512u + size_t(idx[0])] = bfloat(o0[i] * sm.alpha[h]);
            }
        }
    } else {
        const size_t ml_base = size_t(split_id) * size_t(total_rows) + size_t(row0);
        if (lane == 0u) {
            partial_ml[ml_base + size_t(sgid * 2u + 0u)] = float2(m_reg[0], l_reg[0]);
            partial_ml[ml_base + size_t(sgid * 2u + 1u)] = float2(m_reg[1], l_reg[1]);
        }
        device float* po_sp = partial_o + size_t(split_id) * size_t(total_rows) * 512u;
        tensor<device float, dextents<int32_t, 2>, tensor_inline> tPO(po_sp, dextents<int32_t, 2>(512, int(total_rows)));
        o0.store(tPO.slice(0, int(row0)));
    }
}

// ----------------------------------------------------------------------------
// Kernel 8: hm_mla_latent_prefill_splitk_reduce_nax
//   4-way parallel Split-K reduce for Track 4B: [num_splits, M, 16, 512] -> o_latent [M, 16, 512]
//   Grid: (32, M, 1), TG: (256, 1, 1), staticTGMem: 4,112 B
// ----------------------------------------------------------------------------
kernel void hm_mla_latent_prefill_splitk_reduce_nax(
    const device float* partial_o [[buffer(0)]],   // [num_splits, M, 16, 512]
    const device float2* partial_ml [[buffer(1)]], // [num_splits, M, 16]
    device bfloat* o_latent [[buffer(2)]],         // [M, 16, 512]
    constant MlaPrefillW4Args& a [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint h = tgid.x >> 1u;
    const uint half_d = tgid.x & 1u;
    const uint m = tgid.y;
    if (h >= 16u || m >= a.M) return;

    const size_t row_idx = size_t(m) * 16u + size_t(h);
    const size_t sp_row_stride = size_t(a.M) * 16u;

    float m_max = -INFINITY;
    for (uint sp = 0u; sp < a.num_splits; ++sp) {
        m_max = fmax(m_max, partial_ml[size_t(sp) * sp_row_stride + row_idx].x);
    }

    const uint sp_grp = tid >> 6u; // 0..3
    const uint f4_loc = tid & 63u; // 0..63
    const uint f4_col = half_d * 64u + f4_loc;

    float l_part = 0.0f;
    float4 acc = float4(0.0f);
    for (uint sp = sp_grp; sp < a.num_splits; sp += 4u) {
        const size_t idx = size_t(sp) * sp_row_stride + row_idx;
        const float2 ml = partial_ml[idx];
        if (ml.y > 0.0f) {
            const float w = exp2(ml.x - m_max);
            l_part = fma(ml.y, w, l_part);
            acc = fma(w, ((const device float4*)(partial_o + idx * 512u))[f4_col], acc);
        }
    }

    threadgroup float4 sm_acc[4][64]; // 4,096 B
    threadgroup float sm_l[4];        //    16 B
    sm_acc[sp_grp][f4_loc] = acc;
    if (f4_loc == 0u) sm_l[sp_grp] = l_part;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sp_grp == 0u) {
        const float l_sum = (sm_l[0] + sm_l[1]) + (sm_l[2] + sm_l[3]);
        const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        const float4 tot = ((sm_acc[0][f4_loc] + sm_acc[1][f4_loc]) +
                            (sm_acc[2][f4_loc] + sm_acc[3][f4_loc])) * inv_l;
        device bfloat2* dst = (device bfloat2*)(o_latent + row_idx * 512u + f4_col * 4u);
        dst[0] = bfloat2(bfloat(tot.x), bfloat(tot.y));
        dst[1] = bfloat2(bfloat(tot.z), bfloat(tot.w));
    }
}
