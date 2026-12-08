#include <metal_stdlib>
#include "common.metal"

using namespace metal;

// ============================================================================
// HeavyMetal Metal 4.1 — MTP3 & Continuous Batching Kernels
//   1. hm_mtp_broadcast_add_hc4       : Fuse fc_embedding [M,2048] + fc_hidden [M*4,2048] -> [M,8192]
//   2. hm_gdn_conv1d_silu_batched     : Multi-slot causal conv1d+SiLU across C=1..8 slots in 1 launch
//   3. hm_gdn_delta_recurrent_batched : Multi-slot register-resident GDN recurrence (Grid: 4 x 32 x C)
//   4. hm_gdn_state_snapshot_copy     : Coalesced uint4 GPU copy for GDN rollback & PrefixCache anchors
//   5. hm_selected_logprob_f32        : Fast 512-thread float4 GPU log-softmax logprob for drafted tokens
//   6. hm_gdn_*_batched_hist          : Speculative-rollback batched GDN saving step 0..2 history
//   7. hm_gdn_state_rollback_batch    : Coalesced uint4 multi-slot GDN rollback in ONE launch per layer
//   8. hm_gdn_*_batched_ring          : Zero-copy 4-ring batched GDN (0 GPU rollback copies!)
// ============================================================================

inline float hm_mtp_silu(float x) { return x / (1.0f + exp(-x)); }
inline float hm_mtp_sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }
inline float hm_mtp_softplus(float x) {
    return (x > 20.0f) ? x : log(1.0f + exp(x));
}

// 4x4 in-register SIMD butterfly transpose across 4 lanes sharing (lane & 7) with c = (lane >> 3) in 0..3.
// Self-inverse: transforms 4-row x 4-col float4 tiles <-> 4-col x 4-row in 4 scalar shuffles, 0 TG-SRAM.
inline float4 hm_mtp_transpose4x4_simd(float4 v, uint c) {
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

// ----------------------------------------------------------------------------
// 1. MTP3 4-Stream Broadcast Add (Vectorized uint4 = 8 BF16/thread)
//    x_mtp[m, s * hidden + d] = e[m, d] + hs[(m * hc_count + s) * hidden + d]
//    Grid: threads ((hidden + 7) / 8, M, 1), TG: (min(grid_x, 128), 1, 1)
// ----------------------------------------------------------------------------
struct MtpBroadcastAddArgs {
    uint M;
    uint hidden;   // 2048
    uint hc_count; // 4
    uint _pad;     // 0 = allow uint4 fast path when (hidden & 7u) == 0u; 1 = force scalar fallback
};

kernel void hm_mtp_broadcast_add_hc4(
    const device bfloat* e_in [[buffer(0)]],   // [M, hidden]
    const device bfloat* hs_in [[buffer(1)]],  // [M * hc_count, hidden]
    device bfloat* x_mtp [[buffer(2)]],        // [M, hc_count * hidden]
    constant MtpBroadcastAddArgs& a [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint m = gid.y;
    if (m >= a.M) return;

    if ((a.hidden & 7u) == 0u && a._pad == 0u) {
        const uint h8 = a.hidden >> 3u;
        const uint v = gid.x;
        if (v >= h8) return;

        const device uint4* e4  = (const device uint4*)e_in;
        const device uint4* hs4 = (const device uint4*)hs_in;
        device uint4*       xm4 = (device uint4*)x_mtp;

        // Single 128-bit coalesced load of 8 BF16 elements from e_in[m, v*8 .. v*8+7]
        const uint4 ev_raw = e4[size_t(m) * size_t(h8) + v];
        const float2 f_e0 = float2(as_type<bfloat2>(ev_raw.x));
        const float2 f_e1 = float2(as_type<bfloat2>(ev_raw.y));
        const float2 f_e2 = float2(as_type<bfloat2>(ev_raw.z));
        const float2 f_e3 = float2(as_type<bfloat2>(ev_raw.w));

        const size_t base = size_t(m) * size_t(a.hc_count) * size_t(h8) + v;
        for (uint s = 0u; s < a.hc_count; ++s) {
            const size_t idx = base + size_t(s) * size_t(h8);
            const uint4 h_raw = hs4[idx];
            uint4 out_raw;
            out_raw.x = as_type<uint>(bfloat2(f_e0 + float2(as_type<bfloat2>(h_raw.x))));
            out_raw.y = as_type<uint>(bfloat2(f_e1 + float2(as_type<bfloat2>(h_raw.y))));
            out_raw.z = as_type<uint>(bfloat2(f_e2 + float2(as_type<bfloat2>(h_raw.z))));
            out_raw.w = as_type<uint>(bfloat2(f_e3 + float2(as_type<bfloat2>(h_raw.w))));
            xm4[idx] = out_raw;
        }
        return;
    }

    // Alignment-safe scalar fallback (each thread handles up to 8 elements)
    const uint d_base = gid.x * 8u;
    if (d_base >= a.hidden) return;
    const uint d_end = min(d_base + 8u, a.hidden);
    const size_t e_row = size_t(m) * size_t(a.hidden);
    const size_t x_row = size_t(m) * size_t(a.hc_count) * size_t(a.hidden);
    for (uint d = d_base; d < d_end; ++d) {
        const float ev = float(e_in[e_row + d]);
        const size_t base = x_row + d;
        for (uint s = 0u; s < a.hc_count; ++s) {
            const size_t idx = base + size_t(s) * size_t(a.hidden);
            x_mtp[idx] = bfloat(ev + float(hs_in[idx]));
        }
    }
}

// ----------------------------------------------------------------------------
// 2. Batched Causal Depthwise Conv1d (k=4) + SiLU across C=1..8 concurrent slots
//    - qkvz_in        : [M_total, src_stride] BF16 (packed contiguous per slot)
//    - conv_w         : [conv_dim, 4] BF16
//    - conv_state_pool: [max_slots, conv_state_stride] BF16 (conv_state_stride = conv_dim * 3)
//    - qkv_out        : [M_total, conv_dim] BF16
//    - slot_ids       : [C] uint32 (physical slot index for batch item b)
//    - slot_offsets   : [C + 1] uint32 (token range [slot_offsets[b], slot_offsets[b+1]))
//    Grid: threads (conv_dim, C, 1), TG: (128, 1, 1)
// ----------------------------------------------------------------------------
struct GdnConvBatchedArgs {
    uint num_slots;         // C (1..8)
    uint conv_dim;          // 8192
    uint src_stride;        // 12288 (Shared-X in_proj_qkvz) or 8192
    uint kernel_sz;         // 4
    uint conv_state_stride; // conv_dim * 3 (24576 bfloat elements per slot)
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

kernel void hm_gdn_conv1d_silu_batched(
    const device bfloat* qkvz_in [[buffer(0)]],       // [M_total, src_stride]
    const device bfloat* conv_w [[buffer(1)]],        // [conv_dim, 4]
    device bfloat* conv_state_pool [[buffer(2)]],     // [max_slots, conv_state_stride] (in-place!)
    device bfloat* qkv_out [[buffer(3)]],             // [M_total, conv_dim]
    const device uint* slot_ids [[buffer(4)]],        // [C]
    const device uint* slot_offsets [[buffer(5)]],    // [C + 1]
    constant GdnConvBatchedArgs& a [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint c = gid.x;
    const uint b = gid.y;
    if (c >= a.conv_dim || b >= a.num_slots) return;

    const uint t_start = slot_offsets[b];
    const uint t_end   = slot_offsets[b + 1u];
    if (t_start >= t_end) return;

    const uint slot_id = slot_ids[b];

    // Single 64-bit coalesced load for conv_w[c, 0..3] (4x fewer weight load transactions, 0-ULP exact!)
    const ushort4 cw4 = ((const device ushort4*)conv_w)[c];
    const float w0 = float(as_type<bfloat>(cw4.x));
    const float w1 = float(as_type<bfloat>(cw4.y));
    const float w2 = float(as_type<bfloat>(cw4.z));
    const float w3 = float(as_type<bfloat>(cw4.w));

    device bfloat* st = conv_state_pool
                      + size_t(slot_id) * size_t(a.conv_state_stride)
                      + size_t(c) * 3u;
    float s0 = float(st[0]);
    float s1 = float(st[1]);
    float s2 = float(st[2]);

    for (uint t = t_start; t < t_end; ++t) {
        const float x = float(qkvz_in[size_t(t) * size_t(a.src_stride) + c]);
        const float acc = fma(w0, s0, fma(w1, s1, fma(w2, s2, w3 * x)));
        qkv_out[size_t(t) * size_t(a.conv_dim) + c] = bfloat(hm_mtp_silu(acc));
        s0 = s1;
        s1 = s2;
        s2 = x;
    }

    st[0] = bfloat(s0);
    st[1] = bfloat(s1);
    st[2] = bfloat(s2);
}

// ----------------------------------------------------------------------------
// 3. Batched Register-Resident Gated DeltaNet Recurrence across C=1..8 slots
//    Grid: Threadgroups (4, num_v_heads = 32, C), TG: (128, 1, 1) (4 simdgroups x 32 lanes)
//    Each TG owns (slot b, value head hv, 32 columns v_col = v_block*32 + lane)
//    and advances slot_id's S_state[slot_id, hv, :, v_col] across [t_start, t_end)
//    with ONE DRAM load and ONE DRAM store per slot!
// ----------------------------------------------------------------------------
struct GdnStepBatchedArgs {
    uint num_slots;         // C (1..8)
    uint num_k_heads;       // 16
    uint num_v_heads;       // 32
    uint head_dim;          // 128
    uint conv_dim;          // 8192
    uint ab_stride;         // 64
    uint state_slot_stride; // num_v_heads * 128 * 128 (524288 floats = 2 MiB per slot per layer)
    float eps;              // 1e-6
};

kernel void hm_gdn_delta_recurrent_batched(
    const device bfloat* qkv_conv [[buffer(0)]],   // [M_total, conv_dim]
    const device bfloat* ab_in [[buffer(1)]],      // [M_total, ab_stride]
    const device bfloat* A_log [[buffer(2)]],      // [num_v_heads]
    const device bfloat* dt_bias [[buffer(3)]],    // [num_v_heads]
    device float* S_state_pool [[buffer(4)]],      // [max_slots, state_slot_stride] FP32
    device bfloat* core_out [[buffer(5)]],         // [M_total, num_v_heads * 128]
    const device uint* slot_ids [[buffer(6)]],     // [C]
    const device uint* slot_offsets [[buffer(7)]], // [C + 1]
    constant GdnStepBatchedArgs& a [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint v_block = tgid.x; // 0..3
    const uint hv = tgid.y;      // 0..31
    const uint b = tgid.z;       // 0..C-1
    if (v_block >= 4u || hv >= a.num_v_heads || b >= a.num_slots) return;

    const uint t_start = slot_offsets[b];
    const uint t_end   = slot_offsets[b + 1u];
    if (t_start >= t_end) return;

    const uint slot_id = slot_ids[b];
    const uint hk = hv / (a.num_v_heads / a.num_k_heads); // hv >> 1
    const uint v4 = lane & 7u;                            // 0..7 (8 float4 cols per 32-col v_block)
    const uint c4 = lane >> 3u;                           // 0..3 (4 rows per float4 wave; also col offset 0..3)
    const uint v_col = v_block * 32u + v4 * 4u + c4;      // 0..127 (bijection of v_block*32..v_block*32+31)
    const uint k_base = sgid * 32u;                       // 0, 32, 64, 96

    device float4* s_head4 = (device float4*)(
        S_state_pool
        + size_t(slot_id) * size_t(a.state_slot_stride)
        + size_t(hv) * (128u * 128u));
    const uint v4_off = v_block * 8u + v4;

    // Coalesced 128-bit float4 load of 32x32 state slice (8 back-to-back float4 loads vs 32 scalar loads!)
    // + 4-shuffle in-register transpose -> s0..s7 hold exact S[k_base+0..31, v_col] in SSA registers (0 allocas, 0-ULP exact!)
    float4 s0 = hm_mtp_transpose4x4_simd(s_head4[(k_base +  0u + c4) * 32u + v4_off], c4);
    float4 s1 = hm_mtp_transpose4x4_simd(s_head4[(k_base +  4u + c4) * 32u + v4_off], c4);
    float4 s2 = hm_mtp_transpose4x4_simd(s_head4[(k_base +  8u + c4) * 32u + v4_off], c4);
    float4 s3 = hm_mtp_transpose4x4_simd(s_head4[(k_base + 12u + c4) * 32u + v4_off], c4);
    float4 s4 = hm_mtp_transpose4x4_simd(s_head4[(k_base + 16u + c4) * 32u + v4_off], c4);
    float4 s5 = hm_mtp_transpose4x4_simd(s_head4[(k_base + 20u + c4) * 32u + v4_off], c4);
    float4 s6 = hm_mtp_transpose4x4_simd(s_head4[(k_base + 24u + c4) * 32u + v4_off], c4);
    float4 s7 = hm_mtp_transpose4x4_simd(s_head4[(k_base + 28u + c4) * 32u + v4_off], c4);

    const float neg_exp_A = -exp(float(A_log[hv]));
    const float dt_b = float(dt_bias[hv]);
    const float inv_sqrt_d = rsqrt(float(a.head_dim)); // rsqrt(128.0)

    alignas(16) threadgroup float q_smem[128];
    alignas(16) threadgroup float k_smem[128];
    threadgroup float sg_q_norm[4];
    threadgroup float sg_k_norm[4];
    threadgroup float red_kv[4][32];
    threadgroup float red_out[4][32];

    const uint q_off_base = hk * 128u;
    const uint k_off_base = a.num_k_heads * 128u + hk * 128u; // 2048 + hk*128
    const uint v_off_base = a.num_k_heads * 256u + hv * 128u; // 4096 + hv*128
    const threadgroup float4* kp4 = (const threadgroup float4*)(k_smem + k_base);
    const threadgroup float4* qp4 = (const threadgroup float4*)(q_smem + k_base);

    for (uint t = t_start; t < t_end; ++t) {
        const device bfloat* qkv_t = qkv_conv + size_t(t) * size_t(a.conv_dim);
        const device bfloat* ab_t = ab_in + size_t(t) * size_t(a.ab_stride);

        // 1. Issue Q, K, V, and A/B loads together to overlap DRAM latency with reductions & barriers
        const float qv = float(qkv_t[q_off_base + tid]);
        const float kv = float(qkv_t[k_off_base + tid]);
        const float v_val = float(qkv_t[v_off_base + v_col]);
        const float a_val = float(ab_t[hv]);
        const float b_val = float(ab_t[a.num_v_heads + hv]);

        const float q_sq = simd_sum(qv * qv);
        const float k_sq = simd_sum(kv * kv);
        if (lane == 0u) {
            sg_q_norm[sgid] = q_sq;
            sg_k_norm[sgid] = k_sq;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float q_inv = rsqrt(sg_q_norm[0] + sg_q_norm[1] + sg_q_norm[2] + sg_q_norm[3] + a.eps) * inv_sqrt_d;
        const float k_inv = rsqrt(sg_k_norm[0] + sg_k_norm[1] + sg_k_norm[2] + sg_k_norm[3] + a.eps);

        q_smem[tid] = qv * q_inv;
        k_smem[tid] = kv * k_inv;

        // 2. Scalar decay & beta (uniform across TG; overlaps with TG store before barrier)
        const float g_val = neg_exp_A * hm_mtp_softplus(a_val + dt_b);
        const float decay = exp(g_val);
        const float beta  = hm_mtp_sigmoid(b_val);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Decay state & compute kv_mem = sum_k(S[k, v] * k[k]) via 128-bit TG float4 loads (exact k=0..31 order)
        float kv_part = 0.0f;
        #define HM_MTP_GDN_DECAY_KV(SV, IDX4)                              \
            do {                                                           \
                const float4 kv4 = kp4[(IDX4)];                            \
                (SV) *= decay;                                             \
                kv_part = fma((SV).x, kv4.x, kv_part);                     \
                kv_part = fma((SV).y, kv4.y, kv_part);                     \
                kv_part = fma((SV).z, kv4.z, kv_part);                     \
                kv_part = fma((SV).w, kv4.w, kv_part);                     \
            } while (0)
        HM_MTP_GDN_DECAY_KV(s0, 0u); HM_MTP_GDN_DECAY_KV(s1, 1u);
        HM_MTP_GDN_DECAY_KV(s2, 2u); HM_MTP_GDN_DECAY_KV(s3, 3u);
        HM_MTP_GDN_DECAY_KV(s4, 4u); HM_MTP_GDN_DECAY_KV(s5, 5u);
        HM_MTP_GDN_DECAY_KV(s6, 6u); HM_MTP_GDN_DECAY_KV(s7, 7u);
        #undef HM_MTP_GDN_DECAY_KV

        red_kv[sgid][lane] = kv_part;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float kv_mem = red_kv[0][lane] + red_kv[1][lane] + red_kv[2][lane] + red_kv[3][lane];
        const float delta = (v_val - kv_mem) * beta;

        // 4. Rank-1 update S += k * delta^T & compute out = sum_k(S[k, v] * q[k]) via 128-bit TG float4 loads
        //    Uses separate red_out buffer to eliminate any WAR hazard with red_kv!
        float out_part = 0.0f;
        #define HM_MTP_GDN_UPD_OUT(SV, IDX4)                               \
            do {                                                           \
                const float4 kv4 = kp4[(IDX4)];                            \
                const float4 qv4 = qp4[(IDX4)];                            \
                (SV).x = fma(kv4.x, delta, (SV).x);                        \
                out_part = fma((SV).x, qv4.x, out_part);                   \
                (SV).y = fma(kv4.y, delta, (SV).y);                        \
                out_part = fma((SV).y, qv4.y, out_part);                   \
                (SV).z = fma(kv4.z, delta, (SV).z);                        \
                out_part = fma((SV).z, qv4.z, out_part);                   \
                (SV).w = fma(kv4.w, delta, (SV).w);                        \
                out_part = fma((SV).w, qv4.w, out_part);                   \
            } while (0)
        HM_MTP_GDN_UPD_OUT(s0, 0u); HM_MTP_GDN_UPD_OUT(s1, 1u);
        HM_MTP_GDN_UPD_OUT(s2, 2u); HM_MTP_GDN_UPD_OUT(s3, 3u);
        HM_MTP_GDN_UPD_OUT(s4, 4u); HM_MTP_GDN_UPD_OUT(s5, 5u);
        HM_MTP_GDN_UPD_OUT(s6, 6u); HM_MTP_GDN_UPD_OUT(s7, 7u);
        #undef HM_MTP_GDN_UPD_OUT

        red_out[sgid][lane] = out_part;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sgid == 0u) {
            const float out_v = red_out[0][lane] + red_out[1][lane] + red_out[2][lane] + red_out[3][lane];
            core_out[size_t(t) * size_t(a.num_v_heads * 128u) + size_t(hv) * 128u + v_col] = bfloat(out_v);
        }
        // No trailing barrier needed: sg_q_norm/sg_k_norm are separated from their last read by 3 barriers,
        // and next-iter Barrier 1 separates sgid==0's red_out read from next-iter red_out write!
    }

    // Coalesced 128-bit float4 store of updated 32x32 state slice ONCE back to Unified RAM (8 back-to-back float4 stores!)
    s_head4[(k_base +  0u + c4) * 32u + v4_off] = hm_mtp_transpose4x4_simd(s0, c4);
    s_head4[(k_base +  4u + c4) * 32u + v4_off] = hm_mtp_transpose4x4_simd(s1, c4);
    s_head4[(k_base +  8u + c4) * 32u + v4_off] = hm_mtp_transpose4x4_simd(s2, c4);
    s_head4[(k_base + 12u + c4) * 32u + v4_off] = hm_mtp_transpose4x4_simd(s3, c4);
    s_head4[(k_base + 16u + c4) * 32u + v4_off] = hm_mtp_transpose4x4_simd(s4, c4);
    s_head4[(k_base + 20u + c4) * 32u + v4_off] = hm_mtp_transpose4x4_simd(s5, c4);
    s_head4[(k_base + 24u + c4) * 32u + v4_off] = hm_mtp_transpose4x4_simd(s6, c4);
    s_head4[(k_base + 28u + c4) * 32u + v4_off] = hm_mtp_transpose4x4_simd(s7, c4);
}

// ----------------------------------------------------------------------------
// 4. Fast Coalesced 128-bit (uint4) GPU Snapshot Copy for GDN State Rollback
//    and Prefix Cache GDN Anchors (supports 1 layer or all 30 layers in 1 launch!)
//    Grid: threads (num_u4_per_layer, num_layers, 1), TG: (256, 1, 1)
// ----------------------------------------------------------------------------
struct GdnSnapshotCopyArgs {
    ulong src_base_u4;
    ulong dst_base_u4;
    ulong src_layer_stride_u4;
    ulong dst_layer_stride_u4;
    uint  num_u4_per_layer;
    uint  num_layers;
    uint  _pad0;
    uint  _pad1;
};

kernel void hm_gdn_state_snapshot_copy(
    const device uint4* src [[buffer(0)]],
    device uint4* dst [[buffer(1)]],
    constant GdnSnapshotCopyArgs& a [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint idx = gid.x;
    const uint layer = gid.y;
    if (idx >= a.num_u4_per_layer || layer >= a.num_layers) return;

    const ulong s_off = a.src_base_u4 + ulong(layer) * a.src_layer_stride_u4 + ulong(idx);
    const ulong d_off = a.dst_base_u4 + ulong(layer) * a.dst_layer_stride_u4 + ulong(idx);
    dst[d_off] = src[s_off];
}

// ----------------------------------------------------------------------------
// 5. Exact GPU Log-Probability of Selected Token from [K, vocab_size] FP32 Logits
//    Given max_vals[k] (from hm_argmax_f32) and token_ids[k], computes:
//      out_logprobs[k] = (logits[k, token_ids[k]] - max_vals[k]) - log(sum_v exp(logits[k, v] - max_vals[k]))
//    Grid: Threadgroups (K, 1, 1), TG: (512, 1, 1) (16 simdgroups, float4 vectorized)
// ----------------------------------------------------------------------------
struct SelectedLogprobArgs {
    uint K;
    uint vocab_size;
    uint _pad0;
    uint _pad1;
};

kernel void hm_selected_logprob_f32(
    const device float* logits [[buffer(0)]],      // [K, vocab_size]
    const device int* selected_ids [[buffer(1)]],  // [K]
    const device float* max_vals [[buffer(2)]],    // [K]
    device float* out_logprobs [[buffer(3)]],      // [K]
    constant SelectedLogprobArgs& a [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint k = tgid;
    if (k >= a.K) return;

    const device float* row = logits + ulong(k) * ulong(a.vocab_size);
    const float max_v = max_vals[k];

    float local_sum = 0.0f;
    if ((a.vocab_size & 3u) == 0u) {
        const uint vec_end = a.vocab_size >> 2u;
        const device float4* row4 = (const device float4*)row;
        for (uint vi = tid; vi < vec_end; vi += 512u) {
            const float4 v4 = row4[vi] - max_v;
            local_sum += exp(v4.x) + exp(v4.y) + exp(v4.z) + exp(v4.w);
        }
    } else {
        // Alignment-safe fallback when vocab_size % 4 != 0 (row k > 0 may not be 16-byte aligned)
        const uint vec_end = (k == 0u) ? (a.vocab_size >> 2u) : 0u;
        if (vec_end > 0u) {
            const device float4* row4 = (const device float4*)row;
            for (uint vi = tid; vi < vec_end; vi += 512u) {
                const float4 v4 = row4[vi] - max_v;
                local_sum += exp(v4.x) + exp(v4.y) + exp(v4.z) + exp(v4.w);
            }
        }
        for (uint v = (vec_end << 2u) + tid; v < a.vocab_size; v += 512u) {
            local_sum += exp(row[v] - max_v);
        }
    }

    threadgroup float sg_sums[16];
    const float sg_s = simd_sum(local_sum);
    if (lane == 0u) sg_sums[sgid] = sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgid == 0u) {
        const float val = (lane < 16u) ? sg_sums[lane] : 0.0f;
        const float total = simd_sum(val);
        if (lane == 0u) {
            float tok_l = max_v;
            if (a._pad0 == 0u) {
                const int tok = selected_ids[k];
                if (tok >= 0 && uint(tok) < a.vocab_size) {
                    tok_l = row[uint(tok)];
                }
            }
            out_logprobs[k] = (tok_l - max_v) - log(max(total, 1e-30f));
        }
    }
}

// ----------------------------------------------------------------------------
// 6. Speculative-Rollback Batched GDN Conv1d + Delta Recurrence (Saves step 0..2 history!)
//    When a slot processes M_s > 1 tokens [committed, draft_0, ..., draft_{K-1}] (K <= 3),
//    writes exact post-step `step_i` state into hist_pool[slot_id * 3 + step_i] for step_i < M_s - 1,
//    enabling 0.11 ms zero-recompute bit-exact rollback on ANY acceptance count a in {0, 1, 2}!
// ----------------------------------------------------------------------------
kernel void hm_gdn_conv1d_silu_batched_hist(
    const device bfloat* qkvz_in [[buffer(0)]],
    const device bfloat* conv_w [[buffer(1)]],
    device bfloat* conv_state_pool [[buffer(2)]],
    device bfloat* conv_hist_pool [[buffer(3)]],      // [max_slots * 3, conv_state_stride]
    device bfloat* qkv_out [[buffer(4)]],
    const device uint* slot_ids [[buffer(5)]],
    const device uint* slot_offsets [[buffer(6)]],
    constant GdnConvBatchedArgs& a [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint c = gid.x;
    const uint b = gid.y;
    if (c >= a.conv_dim || b >= a.num_slots) return;

    const uint t_start = slot_offsets[b];
    const uint t_end   = slot_offsets[b + 1u];
    if (t_start >= t_end) return;

    const uint slot_id = slot_ids[b];
    // Single 64-bit coalesced load for conv_w[c, 0..3] (4x fewer weight load transactions, 0-ULP exact!)
    const ushort4 cw4 = ((const device ushort4*)conv_w)[c];
    const float w0 = float(as_type<bfloat>(cw4.x));
    const float w1 = float(as_type<bfloat>(cw4.y));
    const float w2 = float(as_type<bfloat>(cw4.z));
    const float w3 = float(as_type<bfloat>(cw4.w));

    device bfloat* st = conv_state_pool
                      + size_t(slot_id) * size_t(a.conv_state_stride)
                      + size_t(c) * 3u;
    float s0 = float(st[0]);
    float s1 = float(st[1]);
    float s2 = float(st[2]);

    for (uint t = t_start; t < t_end; ++t) {
        const float x = float(qkvz_in[size_t(t) * size_t(a.src_stride) + c]);
        const float acc = fma(w0, s0, fma(w1, s1, fma(w2, s2, w3 * x)));
        qkv_out[size_t(t) * size_t(a.conv_dim) + c] = bfloat(hm_mtp_silu(acc));
        s0 = s1;
        s1 = s2;
        s2 = x;

        const uint step_i = t - t_start;
        if (step_i < 3u && (t + 1u) < t_end) {
            device bfloat* hs = conv_hist_pool
                              + size_t(slot_id * 3u + step_i) * size_t(a.conv_state_stride)
                              + size_t(c) * 3u;
            hs[0] = bfloat(s0);
            hs[1] = bfloat(s1);
            hs[2] = bfloat(s2);
        }
    }

    st[0] = bfloat(s0);
    st[1] = bfloat(s1);
    st[2] = bfloat(s2);
}

kernel void hm_gdn_delta_recurrent_batched_hist(
    const device bfloat* qkv_conv [[buffer(0)]],
    const device bfloat* ab_in [[buffer(1)]],
    const device bfloat* A_log [[buffer(2)]],
    const device bfloat* dt_bias [[buffer(3)]],
    device float* S_state_pool [[buffer(4)]],
    device float* S_hist_pool [[buffer(5)]],         // [max_slots * 3, state_slot_stride]
    device bfloat* core_out [[buffer(6)]],
    const device uint* slot_ids [[buffer(7)]],
    const device uint* slot_offsets [[buffer(8)]],
    constant GdnStepBatchedArgs& a [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint v_block = tgid.x;
    const uint hv = tgid.y;
    const uint b = tgid.z;
    if (v_block >= 4u || hv >= a.num_v_heads || b >= a.num_slots) return;

    const uint t_start = slot_offsets[b];
    const uint t_end   = slot_offsets[b + 1u];
    if (t_start >= t_end) return;

    const uint slot_id = slot_ids[b];
    const uint hk = hv / (a.num_v_heads / a.num_k_heads);
    const uint v4 = lane & 7u;                            // 0..7 (8 float4 cols per 32-col v_block)
    const uint c4 = lane >> 3u;                           // 0..3 (4 rows per float4 wave; also col offset 0..3)
    const uint v_col = v_block * 32u + v4 * 4u + c4;      // 0..127 (bijection of v_block*32..v_block*32+31)
    const uint k_base = sgid * 32u;

    device float4* s_head4 = (device float4*)(
        S_state_pool
        + size_t(slot_id) * size_t(a.state_slot_stride)
        + size_t(hv) * (128u * 128u));
    const uint v4_off = v_block * 8u + v4;

    // Coalesced 128-bit float4 load of 32x32 state slice + 4-shuffle transpose -> named SSA float4 s0..s7 (0 allocas!)
    float4 s0 = hm_mtp_transpose4x4_simd(s_head4[(k_base +  0u + c4) * 32u + v4_off], c4);
    float4 s1 = hm_mtp_transpose4x4_simd(s_head4[(k_base +  4u + c4) * 32u + v4_off], c4);
    float4 s2 = hm_mtp_transpose4x4_simd(s_head4[(k_base +  8u + c4) * 32u + v4_off], c4);
    float4 s3 = hm_mtp_transpose4x4_simd(s_head4[(k_base + 12u + c4) * 32u + v4_off], c4);
    float4 s4 = hm_mtp_transpose4x4_simd(s_head4[(k_base + 16u + c4) * 32u + v4_off], c4);
    float4 s5 = hm_mtp_transpose4x4_simd(s_head4[(k_base + 20u + c4) * 32u + v4_off], c4);
    float4 s6 = hm_mtp_transpose4x4_simd(s_head4[(k_base + 24u + c4) * 32u + v4_off], c4);
    float4 s7 = hm_mtp_transpose4x4_simd(s_head4[(k_base + 28u + c4) * 32u + v4_off], c4);

    const float neg_exp_A = -exp(float(A_log[hv]));
    const float dt_b = float(dt_bias[hv]);
    const float inv_sqrt_d = rsqrt(float(a.head_dim));

    alignas(16) threadgroup float q_smem[128];
    alignas(16) threadgroup float k_smem[128];
    threadgroup float sg_q_norm[4];
    threadgroup float sg_k_norm[4];
    threadgroup float red_kv[4][32];
    threadgroup float red_out[4][32];

    const uint q_off_base = hk * 128u;
    const uint k_off_base = a.num_k_heads * 128u + hk * 128u;
    const uint v_off_base = a.num_k_heads * 256u + hv * 128u;
    const threadgroup float4* kp4 = (const threadgroup float4*)(k_smem + k_base);
    const threadgroup float4* qp4 = (const threadgroup float4*)(q_smem + k_base);

    for (uint t = t_start; t < t_end; ++t) {
        const device bfloat* qkv_t = qkv_conv + size_t(t) * size_t(a.conv_dim);
        const device bfloat* ab_t = ab_in + size_t(t) * size_t(a.ab_stride);

        const float qv = float(qkv_t[q_off_base + tid]);
        const float kv = float(qkv_t[k_off_base + tid]);
        const float v_val = float(qkv_t[v_off_base + v_col]);
        const float a_val = float(ab_t[hv]);
        const float b_val = float(ab_t[a.num_v_heads + hv]);

        const float q_sq = simd_sum(qv * qv);
        const float k_sq = simd_sum(kv * kv);
        if (lane == 0u) {
            sg_q_norm[sgid] = q_sq;
            sg_k_norm[sgid] = k_sq;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float q_inv = rsqrt(sg_q_norm[0] + sg_q_norm[1] + sg_q_norm[2] + sg_q_norm[3] + a.eps) * inv_sqrt_d;
        const float k_inv = rsqrt(sg_k_norm[0] + sg_k_norm[1] + sg_k_norm[2] + sg_k_norm[3] + a.eps);

        q_smem[tid] = qv * q_inv;
        k_smem[tid] = kv * k_inv;

        const float g_val = neg_exp_A * hm_mtp_softplus(a_val + dt_b);
        const float decay = exp(g_val);
        const float beta  = hm_mtp_sigmoid(b_val);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float kv_part = 0.0f;
        #define HM_MTP_GDN_DECAY_KV(SV, IDX4)                              \
            do {                                                           \
                const float4 kv4 = kp4[(IDX4)];                            \
                (SV) *= decay;                                             \
                kv_part = fma((SV).x, kv4.x, kv_part);                     \
                kv_part = fma((SV).y, kv4.y, kv_part);                     \
                kv_part = fma((SV).z, kv4.z, kv_part);                     \
                kv_part = fma((SV).w, kv4.w, kv_part);                     \
            } while (0)
        HM_MTP_GDN_DECAY_KV(s0, 0u); HM_MTP_GDN_DECAY_KV(s1, 1u);
        HM_MTP_GDN_DECAY_KV(s2, 2u); HM_MTP_GDN_DECAY_KV(s3, 3u);
        HM_MTP_GDN_DECAY_KV(s4, 4u); HM_MTP_GDN_DECAY_KV(s5, 5u);
        HM_MTP_GDN_DECAY_KV(s6, 6u); HM_MTP_GDN_DECAY_KV(s7, 7u);
        #undef HM_MTP_GDN_DECAY_KV

        red_kv[sgid][lane] = kv_part;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float kv_mem = red_kv[0][lane] + red_kv[1][lane] + red_kv[2][lane] + red_kv[3][lane];
        const float delta = (v_val - kv_mem) * beta;

        float out_part = 0.0f;
        #define HM_MTP_GDN_UPD_OUT(SV, IDX4)                               \
            do {                                                           \
                const float4 kv4 = kp4[(IDX4)];                            \
                const float4 qv4 = qp4[(IDX4)];                            \
                (SV).x = fma(kv4.x, delta, (SV).x);                        \
                out_part = fma((SV).x, qv4.x, out_part);                   \
                (SV).y = fma(kv4.y, delta, (SV).y);                        \
                out_part = fma((SV).y, qv4.y, out_part);                   \
                (SV).z = fma(kv4.z, delta, (SV).z);                        \
                out_part = fma((SV).z, qv4.z, out_part);                   \
                (SV).w = fma(kv4.w, delta, (SV).w);                        \
                out_part = fma((SV).w, qv4.w, out_part);                   \
            } while (0)
        HM_MTP_GDN_UPD_OUT(s0, 0u); HM_MTP_GDN_UPD_OUT(s1, 1u);
        HM_MTP_GDN_UPD_OUT(s2, 2u); HM_MTP_GDN_UPD_OUT(s3, 3u);
        HM_MTP_GDN_UPD_OUT(s4, 4u); HM_MTP_GDN_UPD_OUT(s5, 5u);
        HM_MTP_GDN_UPD_OUT(s6, 6u); HM_MTP_GDN_UPD_OUT(s7, 7u);
        #undef HM_MTP_GDN_UPD_OUT

        red_out[sgid][lane] = out_part;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sgid == 0u) {
            const float out_v = red_out[0][lane] + red_out[1][lane] + red_out[2][lane] + red_out[3][lane];
            core_out[size_t(t) * size_t(a.num_v_heads * 128u) + size_t(hv) * 128u + v_col] = bfloat(out_v);
        }

        const uint step_i = t - t_start;
        if (step_i < 3u && (t + 1u) < t_end) {
            // Coalesced 128-bit float4 history write (transposes by-value copies, keeping s0..s7 intact!)
            device float4* s_hist4 = (device float4*)(
                S_hist_pool
                + (size_t(slot_id) * 3u + size_t(step_i)) * size_t(a.state_slot_stride)
                + size_t(hv) * (128u * 128u));
            s_hist4[(k_base +  0u + c4) * 32u + v4_off] = hm_mtp_transpose4x4_simd(s0, c4);
            s_hist4[(k_base +  4u + c4) * 32u + v4_off] = hm_mtp_transpose4x4_simd(s1, c4);
            s_hist4[(k_base +  8u + c4) * 32u + v4_off] = hm_mtp_transpose4x4_simd(s2, c4);
            s_hist4[(k_base + 12u + c4) * 32u + v4_off] = hm_mtp_transpose4x4_simd(s3, c4);
            s_hist4[(k_base + 16u + c4) * 32u + v4_off] = hm_mtp_transpose4x4_simd(s4, c4);
            s_hist4[(k_base + 20u + c4) * 32u + v4_off] = hm_mtp_transpose4x4_simd(s5, c4);
            s_hist4[(k_base + 24u + c4) * 32u + v4_off] = hm_mtp_transpose4x4_simd(s6, c4);
            s_hist4[(k_base + 28u + c4) * 32u + v4_off] = hm_mtp_transpose4x4_simd(s7, c4);
        }
        // No trailing barrier needed (same proof as hm_gdn_delta_recurrent_batched; S_hist_pool writes are disjoint per step_i).
    }

    // Coalesced 128-bit float4 store of updated 32x32 state slice ONCE back to Unified RAM
    s_head4[(k_base +  0u + c4) * 32u + v4_off] = hm_mtp_transpose4x4_simd(s0, c4);
    s_head4[(k_base +  4u + c4) * 32u + v4_off] = hm_mtp_transpose4x4_simd(s1, c4);
    s_head4[(k_base +  8u + c4) * 32u + v4_off] = hm_mtp_transpose4x4_simd(s2, c4);
    s_head4[(k_base + 12u + c4) * 32u + v4_off] = hm_mtp_transpose4x4_simd(s3, c4);
    s_head4[(k_base + 16u + c4) * 32u + v4_off] = hm_mtp_transpose4x4_simd(s4, c4);
    s_head4[(k_base + 20u + c4) * 32u + v4_off] = hm_mtp_transpose4x4_simd(s5, c4);
    s_head4[(k_base + 24u + c4) * 32u + v4_off] = hm_mtp_transpose4x4_simd(s6, c4);
    s_head4[(k_base + 28u + c4) * 32u + v4_off] = hm_mtp_transpose4x4_simd(s7, c4);
}

// ----------------------------------------------------------------------------
// 7. Batched Multi-Slot 128-bit (uint4) GDN State Rollback in ONE Launch per Layer
//    Restores dst_state[slot_ids[b]] = src_hist[slot_ids[b] * hist_per_slot + accepted_counts[b]]
//    across all rejected slots b in [0, num_slots) simultaneously!
//    Grid: threads (u4_per_slot, num_slots, 1), TG: (min(u4_per_slot, 256), 1, 1)
// ----------------------------------------------------------------------------
struct GdnRollbackBatchArgs {
    uint num_slots;
    uint u4_per_slot;
    uint hist_per_slot;
    uint _pad;
};

kernel void hm_gdn_state_rollback_batch(
    const device uint4* src_hist [[buffer(0)]],
    device uint4* dst_state [[buffer(1)]],
    const device uint* slot_ids [[buffer(2)]],
    const device uint* accepted_counts [[buffer(3)]],
    constant GdnRollbackBatchArgs& a [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint idx = gid.x;
    const uint b = gid.y;
    if (idx >= a.u4_per_slot || b >= a.num_slots) return;

    const uint slot_id = slot_ids[b];
    const uint acc = accepted_counts[b];
    if (acc >= a.hist_per_slot) return;

    const ulong src_off = (ulong(slot_id) * ulong(a.hist_per_slot) + ulong(acc)) * ulong(a.u4_per_slot) + ulong(idx);
    const ulong dst_off = ulong(slot_id) * ulong(a.u4_per_slot) + ulong(idx);
    dst_state[dst_off] = src_hist[src_off];
}

// ----------------------------------------------------------------------------
// 8. Zero-Copy 4-Ring Batched GDN Conv1d + Delta Recurrence (0 GPU Rollback Copies!)
//    Each slot owns `ring_stride` (1 when MTP3 off, 4 when MTP3 on) contiguous
//    state buffers indexed by `slot_id * ring_stride + ring_idx`.
//    - Initial state is read from `cur_ring = (ring_stride == 4) ? (slot_rings[b] & 3) : 0`.
//    - When `save_hist != 0 && ring_stride == 4`, post-step `step_i` (0..2, with t+1 < t_end)
//      is written directly into ring slice `(cur_ring + 1 + step_i) & 3`.
//    - Final post-loop state is written back to `cur_ring`.
//    On speculative rejection with `num_accepted in {0, 1, 2}`, host simply advances
//    `slot.gdn_ring_idx = (slot.gdn_ring_idx + 1 + num_accepted) & 3` in O(1) — ZERO copies!
// ----------------------------------------------------------------------------
struct GdnConvBatchedRingArgs {
    uint num_slots;         // C (1..8)
    uint conv_dim;          // 8192
    uint src_stride;        // 12288 (Shared-X in_proj_qkvz) or 8192
    uint kernel_sz;         // 4
    uint conv_state_stride; // conv_dim * 3 (24576 bfloat elements per ring entry)
    uint ring_stride;       // 1 (MTP3 off) or 4 (4-ring zero-copy rollback)
    uint save_hist;         // 0 (prefill / non-spec) or 1 (speculative verify)
    uint _pad0;
};

kernel void hm_gdn_conv1d_silu_batched_ring(
    const device bfloat* qkvz_in [[buffer(0)]],       // [M_total, src_stride]
    const device bfloat* conv_w [[buffer(1)]],        // [conv_dim, 4]
    device bfloat* conv_state_pool [[buffer(2)]],     // [max_slots * ring_stride, conv_state_stride]
    device bfloat* qkv_out [[buffer(3)]],             // [M_total, conv_dim]
    const device uint* slot_ids [[buffer(4)]],        // [C]
    const device uint* slot_rings [[buffer(5)]],      // [C] (active ring_idx in 0..ring_stride-1)
    const device uint* slot_offsets [[buffer(6)]],    // [C + 1]
    constant GdnConvBatchedRingArgs& a [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint c = gid.x;
    const uint b = gid.y;
    if (c >= a.conv_dim || b >= a.num_slots) return;

    const uint t_start = slot_offsets[b];
    const uint t_end   = slot_offsets[b + 1u];
    if (t_start >= t_end) return;

    const uint slot_id = slot_ids[b];
    const uint cur_ring = (a.ring_stride == 4u) ? (slot_rings[b] & 3u) : 0u;
    const size_t base_slot = size_t(slot_id) * size_t(a.ring_stride);

    // Single 64-bit coalesced load for conv_w[c, 0..3] (4x fewer weight load transactions, 0-ULP exact!)
    const ushort4 cw4 = ((const device ushort4*)conv_w)[c];
    const float w0 = float(as_type<bfloat>(cw4.x));
    const float w1 = float(as_type<bfloat>(cw4.y));
    const float w2 = float(as_type<bfloat>(cw4.z));
    const float w3 = float(as_type<bfloat>(cw4.w));

    device bfloat* st = conv_state_pool
                      + (base_slot + size_t(cur_ring)) * size_t(a.conv_state_stride)
                      + size_t(c) * 3u;
    float s0 = float(st[0]);
    float s1 = float(st[1]);
    float s2 = float(st[2]);

    const bool do_hist = (a.save_hist != 0u && a.ring_stride == 4u);

    for (uint t = t_start; t < t_end; ++t) {
        const float x = float(qkvz_in[size_t(t) * size_t(a.src_stride) + c]);
        const float acc = fma(w0, s0, fma(w1, s1, fma(w2, s2, w3 * x)));
        qkv_out[size_t(t) * size_t(a.conv_dim) + c] = bfloat(hm_mtp_silu(acc));
        s0 = s1;
        s1 = s2;
        s2 = x;

        const uint step_i = t - t_start;
        if (do_hist && step_i < 3u && (t + 1u) < t_end) {
            const uint dst_ring = (cur_ring + 1u + step_i) & 3u;
            device bfloat* hs = conv_state_pool
                              + (base_slot + size_t(dst_ring)) * size_t(a.conv_state_stride)
                              + size_t(c) * 3u;
            hs[0] = bfloat(s0);
            hs[1] = bfloat(s1);
            hs[2] = bfloat(s2);
        }
    }

    st[0] = bfloat(s0);
    st[1] = bfloat(s1);
    st[2] = bfloat(s2);
}

struct GdnStepBatchedRingArgs {
    uint num_slots;         // C (1..8)
    uint num_k_heads;       // 16
    uint num_v_heads;       // 32
    uint head_dim;          // 128
    uint conv_dim;          // 8192
    uint ab_stride;         // 64
    uint state_slot_stride; // num_v_heads * 128 * 128 (524288 floats = 2 MiB per ring entry)
    float eps;              // 1e-6
    uint ring_stride;       // 1 (MTP3 off) or 4 (4-ring zero-copy rollback)
    uint save_hist;         // 0 (prefill / non-spec) or 1 (speculative verify)
    uint _pad0;
    uint _pad1;
};

kernel void hm_gdn_delta_recurrent_batched_ring(
    const device bfloat* qkv_conv [[buffer(0)]],      // [M_total, conv_dim]
    const device bfloat* ab_in [[buffer(1)]],         // [M_total, ab_stride]
    const device bfloat* A_log [[buffer(2)]],         // [num_v_heads]
    const device bfloat* dt_bias [[buffer(3)]],       // [num_v_heads]
    device float* S_state_pool [[buffer(4)]],         // [max_slots * ring_stride, state_slot_stride] FP32
    device bfloat* core_out [[buffer(5)]],            // [M_total, num_v_heads * 128]
    const device uint* slot_ids [[buffer(6)]],        // [C]
    const device uint* slot_rings [[buffer(7)]],      // [C]
    const device uint* slot_offsets [[buffer(8)]],    // [C + 1]
    constant GdnStepBatchedRingArgs& a [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint v_block = tgid.x;
    const uint hv = tgid.y;
    const uint b = tgid.z;
    if (v_block >= 4u || hv >= a.num_v_heads || b >= a.num_slots) return;

    const uint t_start = slot_offsets[b];
    const uint t_end   = slot_offsets[b + 1u];
    if (t_start >= t_end) return;

    const uint slot_id = slot_ids[b];
    const uint cur_ring = (a.ring_stride == 4u) ? (slot_rings[b] & 3u) : 0u;
    const size_t base_slot = size_t(slot_id) * size_t(a.ring_stride);

    const uint hk = hv / (a.num_v_heads / a.num_k_heads);
    const uint v4 = lane & 7u;                            // 0..7 (8 float4 cols per 32-col v_block)
    const uint c4 = lane >> 3u;                           // 0..3 (4 rows per float4 wave; also col offset 0..3)
    const uint v_col = v_block * 32u + v4 * 4u + c4;      // 0..127 (bijection of v_block*32..v_block*32+31)
    const uint k_base = sgid * 32u;

    device float4* s_head4 = (device float4*)(
        S_state_pool
        + (base_slot + size_t(cur_ring)) * size_t(a.state_slot_stride)
        + size_t(hv) * (128u * 128u));
    const uint v4_off = v_block * 8u + v4;

    // Coalesced 128-bit float4 load of 32x32 state slice + 4-shuffle transpose -> named SSA float4 s0..s7 (0 allocas!)
    float4 s0 = hm_mtp_transpose4x4_simd(s_head4[(k_base +  0u + c4) * 32u + v4_off], c4);
    float4 s1 = hm_mtp_transpose4x4_simd(s_head4[(k_base +  4u + c4) * 32u + v4_off], c4);
    float4 s2 = hm_mtp_transpose4x4_simd(s_head4[(k_base +  8u + c4) * 32u + v4_off], c4);
    float4 s3 = hm_mtp_transpose4x4_simd(s_head4[(k_base + 12u + c4) * 32u + v4_off], c4);
    float4 s4 = hm_mtp_transpose4x4_simd(s_head4[(k_base + 16u + c4) * 32u + v4_off], c4);
    float4 s5 = hm_mtp_transpose4x4_simd(s_head4[(k_base + 20u + c4) * 32u + v4_off], c4);
    float4 s6 = hm_mtp_transpose4x4_simd(s_head4[(k_base + 24u + c4) * 32u + v4_off], c4);
    float4 s7 = hm_mtp_transpose4x4_simd(s_head4[(k_base + 28u + c4) * 32u + v4_off], c4);

    const float neg_exp_A = -exp(float(A_log[hv]));
    const float dt_b = float(dt_bias[hv]);
    const float inv_sqrt_d = rsqrt(float(a.head_dim));

    alignas(16) threadgroup float q_smem[128];
    alignas(16) threadgroup float k_smem[128];
    threadgroup float sg_q_norm[4];
    threadgroup float sg_k_norm[4];
    threadgroup float red_kv[4][32];
    threadgroup float red_out[4][32];

    const uint q_off_base = hk * 128u;
    const uint k_off_base = a.num_k_heads * 128u + hk * 128u;
    const uint v_off_base = a.num_k_heads * 256u + hv * 128u;
    const threadgroup float4* kp4 = (const threadgroup float4*)(k_smem + k_base);
    const threadgroup float4* qp4 = (const threadgroup float4*)(q_smem + k_base);
    const bool do_hist = (a.save_hist != 0u && a.ring_stride == 4u);

    for (uint t = t_start; t < t_end; ++t) {
        const device bfloat* qkv_t = qkv_conv + size_t(t) * size_t(a.conv_dim);
        const device bfloat* ab_t = ab_in + size_t(t) * size_t(a.ab_stride);

        const float qv = float(qkv_t[q_off_base + tid]);
        const float kv = float(qkv_t[k_off_base + tid]);
        const float v_val = float(qkv_t[v_off_base + v_col]);
        const float a_val = float(ab_t[hv]);
        const float b_val = float(ab_t[a.num_v_heads + hv]);

        const float q_sq = simd_sum(qv * qv);
        const float k_sq = simd_sum(kv * kv);
        if (lane == 0u) {
            sg_q_norm[sgid] = q_sq;
            sg_k_norm[sgid] = k_sq;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float q_inv = rsqrt(sg_q_norm[0] + sg_q_norm[1] + sg_q_norm[2] + sg_q_norm[3] + a.eps) * inv_sqrt_d;
        const float k_inv = rsqrt(sg_k_norm[0] + sg_k_norm[1] + sg_k_norm[2] + sg_k_norm[3] + a.eps);

        q_smem[tid] = qv * q_inv;
        k_smem[tid] = kv * k_inv;

        const float g_val = neg_exp_A * hm_mtp_softplus(a_val + dt_b);
        const float decay = exp(g_val);
        const float beta  = hm_mtp_sigmoid(b_val);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float kv_part = 0.0f;
        #define HM_MTP_GDN_DECAY_KV(SV, IDX4)                              \
            do {                                                           \
                const float4 kv4 = kp4[(IDX4)];                            \
                (SV) *= decay;                                             \
                kv_part = fma((SV).x, kv4.x, kv_part);                     \
                kv_part = fma((SV).y, kv4.y, kv_part);                     \
                kv_part = fma((SV).z, kv4.z, kv_part);                     \
                kv_part = fma((SV).w, kv4.w, kv_part);                     \
            } while (0)
        HM_MTP_GDN_DECAY_KV(s0, 0u); HM_MTP_GDN_DECAY_KV(s1, 1u);
        HM_MTP_GDN_DECAY_KV(s2, 2u); HM_MTP_GDN_DECAY_KV(s3, 3u);
        HM_MTP_GDN_DECAY_KV(s4, 4u); HM_MTP_GDN_DECAY_KV(s5, 5u);
        HM_MTP_GDN_DECAY_KV(s6, 6u); HM_MTP_GDN_DECAY_KV(s7, 7u);
        #undef HM_MTP_GDN_DECAY_KV

        red_kv[sgid][lane] = kv_part;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float kv_mem = red_kv[0][lane] + red_kv[1][lane] + red_kv[2][lane] + red_kv[3][lane];
        const float delta = (v_val - kv_mem) * beta;

        float out_part = 0.0f;
        #define HM_MTP_GDN_UPD_OUT(SV, IDX4)                               \
            do {                                                           \
                const float4 kv4 = kp4[(IDX4)];                            \
                const float4 qv4 = qp4[(IDX4)];                            \
                (SV).x = fma(kv4.x, delta, (SV).x);                        \
                out_part = fma((SV).x, qv4.x, out_part);                   \
                (SV).y = fma(kv4.y, delta, (SV).y);                        \
                out_part = fma((SV).y, qv4.y, out_part);                   \
                (SV).z = fma(kv4.z, delta, (SV).z);                        \
                out_part = fma((SV).z, qv4.z, out_part);                   \
                (SV).w = fma(kv4.w, delta, (SV).w);                        \
                out_part = fma((SV).w, qv4.w, out_part);                   \
            } while (0)
        HM_MTP_GDN_UPD_OUT(s0, 0u); HM_MTP_GDN_UPD_OUT(s1, 1u);
        HM_MTP_GDN_UPD_OUT(s2, 2u); HM_MTP_GDN_UPD_OUT(s3, 3u);
        HM_MTP_GDN_UPD_OUT(s4, 4u); HM_MTP_GDN_UPD_OUT(s5, 5u);
        HM_MTP_GDN_UPD_OUT(s6, 6u); HM_MTP_GDN_UPD_OUT(s7, 7u);
        #undef HM_MTP_GDN_UPD_OUT

        red_out[sgid][lane] = out_part;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sgid == 0u) {
            const float out_v = red_out[0][lane] + red_out[1][lane] + red_out[2][lane] + red_out[3][lane];
            core_out[size_t(t) * size_t(a.num_v_heads * 128u) + size_t(hv) * 128u + v_col] = bfloat(out_v);
        }

        const uint step_i = t - t_start;
        if (do_hist && step_i < 3u && (t + 1u) < t_end) {
            // Coalesced 128-bit float4 snapshot into disjoint ring slice (cur_ring + 1 + step_i) & 3
            const uint dst_ring = (cur_ring + 1u + step_i) & 3u;
            device float4* s_hist4 = (device float4*)(
                S_state_pool
                + (base_slot + size_t(dst_ring)) * size_t(a.state_slot_stride)
                + size_t(hv) * (128u * 128u));
            s_hist4[(k_base +  0u + c4) * 32u + v4_off] = hm_mtp_transpose4x4_simd(s0, c4);
            s_hist4[(k_base +  4u + c4) * 32u + v4_off] = hm_mtp_transpose4x4_simd(s1, c4);
            s_hist4[(k_base +  8u + c4) * 32u + v4_off] = hm_mtp_transpose4x4_simd(s2, c4);
            s_hist4[(k_base + 12u + c4) * 32u + v4_off] = hm_mtp_transpose4x4_simd(s3, c4);
            s_hist4[(k_base + 16u + c4) * 32u + v4_off] = hm_mtp_transpose4x4_simd(s4, c4);
            s_hist4[(k_base + 20u + c4) * 32u + v4_off] = hm_mtp_transpose4x4_simd(s5, c4);
            s_hist4[(k_base + 24u + c4) * 32u + v4_off] = hm_mtp_transpose4x4_simd(s6, c4);
            s_hist4[(k_base + 28u + c4) * 32u + v4_off] = hm_mtp_transpose4x4_simd(s7, c4);
        }
        // No trailing barrier needed: ring slices (cur_ring + 1 + step_i) & 3 are disjoint from cur_ring and each other.
    }

    // Coalesced 128-bit float4 store of final 32x32 state slice ONCE back to active cur_ring
    s_head4[(k_base +  0u + c4) * 32u + v4_off] = hm_mtp_transpose4x4_simd(s0, c4);
    s_head4[(k_base +  4u + c4) * 32u + v4_off] = hm_mtp_transpose4x4_simd(s1, c4);
    s_head4[(k_base +  8u + c4) * 32u + v4_off] = hm_mtp_transpose4x4_simd(s2, c4);
    s_head4[(k_base + 12u + c4) * 32u + v4_off] = hm_mtp_transpose4x4_simd(s3, c4);
    s_head4[(k_base + 16u + c4) * 32u + v4_off] = hm_mtp_transpose4x4_simd(s4, c4);
    s_head4[(k_base + 20u + c4) * 32u + v4_off] = hm_mtp_transpose4x4_simd(s5, c4);
    s_head4[(k_base + 24u + c4) * 32u + v4_off] = hm_mtp_transpose4x4_simd(s6, c4);
    s_head4[(k_base + 28u + c4) * 32u + v4_off] = hm_mtp_transpose4x4_simd(s7, c4);
}
