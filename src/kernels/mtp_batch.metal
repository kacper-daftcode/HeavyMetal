#include <metal_stdlib>
#include "common.metal"

using namespace metal;

// ============================================================================
// HeavyMetal Metal 4.1 — MTP3 & Continuous Batching Kernels
//   1. hm_mtp_broadcast_add_hc4       : Fuse fc_embedding [M,2048] + fc_hidden [M*4,2048] -> [M,8192]
//   2. hm_gdn_conv1d_silu_batched     : Multi-slot causal conv1d+SiLU across C=1..8 slots in 1 launch
//   3. hm_gdn_delta_recurrent_batched : Multi-slot register-resident GDN recurrence (Grid: 4 x 32 x C)
//   4. hm_gdn_state_snapshot_copy     : Coalesced uint4 GPU copy for GDN rollback & PrefixCache anchors
//   5. hm_selected_logprob_f32        : Fast GPU log-softmax logprob for drafted tokens (5 us from SLC)
// ============================================================================

inline float hm_mtp_silu(float x) { return x / (1.0f + exp(-x)); }
inline float hm_mtp_sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }
inline float hm_mtp_softplus(float x) {
    return (x > 20.0f) ? x : log(1.0f + exp(x));
}

// ----------------------------------------------------------------------------
// 1. MTP3 4-Stream Broadcast Add
//    x_mtp[m, s * hidden + d] = e[m, d] + hs[(m * hc_count + s) * hidden + d]
//    Grid: threads (hidden, M, 1), TG: (min(hidden, 128), 1, 1)
// ----------------------------------------------------------------------------
struct MtpBroadcastAddArgs {
    uint M;
    uint hidden;   // 2048
    uint hc_count; // 4
    uint _pad;
};

kernel void hm_mtp_broadcast_add_hc4(
    const device bfloat* e_in [[buffer(0)]],   // [M, hidden]
    const device bfloat* hs_in [[buffer(1)]],  // [M * hc_count, hidden]
    device bfloat* x_mtp [[buffer(2)]],        // [M, hc_count * hidden]
    constant MtpBroadcastAddArgs& a [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint d = gid.x;
    const uint m = gid.y;
    if (d >= a.hidden || m >= a.M) return;

    const float ev = float(e_in[size_t(m) * size_t(a.hidden) + d]);
    const size_t base = size_t(m) * size_t(a.hc_count) * size_t(a.hidden) + d;
    for (uint s = 0u; s < a.hc_count; ++s) {
        const size_t idx = base + size_t(s) * size_t(a.hidden);
        x_mtp[idx] = bfloat(ev + float(hs_in[idx]));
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

    const device bfloat* cw = conv_w + size_t(c) * 4u;
    const float w0 = float(cw[0]);
    const float w1 = float(cw[1]);
    const float w2 = float(cw[2]);
    const float w3 = float(cw[3]);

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
    const uint v_col = v_block * 32u + lane;              // 0..127
    const uint k_base = sgid * 32u;                       // 0, 32, 64, 96

    device float* s_head = S_state_pool
                         + size_t(slot_id) * size_t(a.state_slot_stride)
                         + size_t(hv) * (128u * 128u);

    // Load 32 state rows for column v_col ONCE into registers
    float s_reg[32];
    #pragma unroll
    for (uint i = 0u; i < 32u; ++i) {
        s_reg[i] = s_head[(k_base + i) * 128u + v_col];
    }

    const float neg_exp_A = -exp(float(A_log[hv]));
    const float dt_b = float(dt_bias[hv]);
    const float inv_sqrt_d = rsqrt(float(a.head_dim)); // rsqrt(128.0)

    threadgroup float q_smem[128];
    threadgroup float k_smem[128];
    threadgroup float sg_q_norm[4];
    threadgroup float sg_k_norm[4];
    threadgroup float red_kv[4][32];
    threadgroup float red_out[4][32];

    const uint q_off_base = hk * 128u;
    const uint k_off_base = a.num_k_heads * 128u + hk * 128u; // 2048 + hk*128
    const uint v_off_base = a.num_k_heads * 256u + hv * 128u; // 4096 + hv*128

    for (uint t = t_start; t < t_end; ++t) {
        const device bfloat* qkv_t = qkv_conv + size_t(t) * size_t(a.conv_dim);

        // 1. Cooperative L2-norm of Q[128] and K[128] in FP32 (race-free split norm buffers)
        const float qv = float(qkv_t[q_off_base + tid]);
        const float kv = float(qkv_t[k_off_base + tid]);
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
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Scalar decay & beta
        const device bfloat* ab_t = ab_in + size_t(t) * size_t(a.ab_stride);
        const float a_val = float(ab_t[hv]);
        const float b_val = float(ab_t[a.num_v_heads + hv]);
        const float g_val = neg_exp_A * hm_mtp_softplus(a_val + dt_b);
        const float decay = exp(g_val);
        const float beta  = hm_mtp_sigmoid(b_val);

        // 3. Decay state & compute kv_mem = sum_k(S[k, v] * k[k])
        float kv_part = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 32u; ++i) {
            s_reg[i] *= decay;
            kv_part = fma(s_reg[i], k_smem[k_base + i], kv_part);
        }
        red_kv[sgid][lane] = kv_part;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float kv_mem = red_kv[0][lane] + red_kv[1][lane] + red_kv[2][lane] + red_kv[3][lane];
        const float v_val = float(qkv_t[v_off_base + v_col]);
        const float delta = (v_val - kv_mem) * beta;

        // 4. Rank-1 update S += k * delta^T & compute out = sum_k(S[k, v] * q[k])
        //    Uses separate red_out buffer to eliminate any WAR hazard with red_kv!
        float out_part = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 32u; ++i) {
            s_reg[i] = fma(k_smem[k_base + i], delta, s_reg[i]);
            out_part = fma(s_reg[i], q_smem[k_base + i], out_part);
        }
        red_out[sgid][lane] = out_part;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sgid == 0u) {
            const float out_v = red_out[0][lane] + red_out[1][lane] + red_out[2][lane] + red_out[3][lane];
            core_out[size_t(t) * size_t(a.num_v_heads * 128u) + size_t(hv) * 128u + v_col] = bfloat(out_v);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store updated state ONCE back to Unified RAM
    #pragma unroll
    for (uint i = 0u; i < 32u; ++i) {
        s_head[(k_base + i) * 128u + v_col] = s_reg[i];
    }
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
//    Grid: Threadgroups (K, 1, 1), TG: (256, 1, 1) (8 simdgroups)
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

    const device float* row = logits + size_t(k) * size_t(a.vocab_size);
    const float max_v = max_vals[k];

    float local_sum = 0.0f;
    for (uint v = tid; v < a.vocab_size; v += 256u) {
        local_sum += exp(row[v] - max_v);
    }

    threadgroup float sg_sums[8];
    const float sg_s = simd_sum(local_sum);
    if (lane == 0u) sg_sums[sgid] = sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float total = 0.0f;
        for (uint s = 0u; s < 8u; ++s) total += sg_sums[s];
        const int tok = selected_ids[k];
        const float tok_l = (tok >= 0 && uint(tok) < a.vocab_size) ? row[uint(tok)] : max_v;
        out_logprobs[k] = (tok_l - max_v) - log(max(total, 1e-30f));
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
    const device bfloat* cw = conv_w + size_t(c) * 4u;
    const float w0 = float(cw[0]);
    const float w1 = float(cw[1]);
    const float w2 = float(cw[2]);
    const float w3 = float(cw[3]);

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
    const uint v_col = v_block * 32u + lane;
    const uint k_base = sgid * 32u;

    device float* s_head = S_state_pool
                         + size_t(slot_id) * size_t(a.state_slot_stride)
                         + size_t(hv) * (128u * 128u);

    float s_reg[32];
    #pragma unroll
    for (uint i = 0u; i < 32u; ++i) {
        s_reg[i] = s_head[(k_base + i) * 128u + v_col];
    }

    const float neg_exp_A = -exp(float(A_log[hv]));
    const float dt_b = float(dt_bias[hv]);
    const float inv_sqrt_d = rsqrt(float(a.head_dim));

    threadgroup float q_smem[128];
    threadgroup float k_smem[128];
    threadgroup float sg_q_norm[4];
    threadgroup float sg_k_norm[4];
    threadgroup float red_kv[4][32];
    threadgroup float red_out[4][32];

    const uint q_off_base = hk * 128u;
    const uint k_off_base = a.num_k_heads * 128u + hk * 128u;
    const uint v_off_base = a.num_k_heads * 256u + hv * 128u;

    for (uint t = t_start; t < t_end; ++t) {
        const device bfloat* qkv_t = qkv_conv + size_t(t) * size_t(a.conv_dim);

        const float qv = float(qkv_t[q_off_base + tid]);
        const float kv = float(qkv_t[k_off_base + tid]);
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
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const device bfloat* ab_t = ab_in + size_t(t) * size_t(a.ab_stride);
        const float a_val = float(ab_t[hv]);
        const float b_val = float(ab_t[a.num_v_heads + hv]);
        const float g_val = neg_exp_A * hm_mtp_softplus(a_val + dt_b);
        const float decay = exp(g_val);
        const float beta  = hm_mtp_sigmoid(b_val);

        float kv_part = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 32u; ++i) {
            s_reg[i] *= decay;
            kv_part = fma(s_reg[i], k_smem[k_base + i], kv_part);
        }
        red_kv[sgid][lane] = kv_part;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float kv_mem = red_kv[0][lane] + red_kv[1][lane] + red_kv[2][lane] + red_kv[3][lane];
        const float v_val = float(qkv_t[v_off_base + v_col]);
        const float delta = (v_val - kv_mem) * beta;

        float out_part = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 32u; ++i) {
            s_reg[i] = fma(k_smem[k_base + i], delta, s_reg[i]);
            out_part = fma(s_reg[i], q_smem[k_base + i], out_part);
        }
        red_out[sgid][lane] = out_part;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sgid == 0u) {
            const float out_v = red_out[0][lane] + red_out[1][lane] + red_out[2][lane] + red_out[3][lane];
            core_out[size_t(t) * size_t(a.num_v_heads * 128u) + size_t(hv) * 128u + v_col] = bfloat(out_v);
        }

        const uint step_i = t - t_start;
        if (step_i < 3u && (t + 1u) < t_end) {
            device float* s_hist = S_hist_pool
                                 + size_t(slot_id * 3u + step_i) * size_t(a.state_slot_stride)
                                 + size_t(hv) * (128u * 128u);
            #pragma unroll
            for (uint i = 0u; i < 32u; ++i) {
                s_hist[(k_base + i) * 128u + v_col] = s_reg[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint i = 0u; i < 32u; ++i) {
        s_head[(k_base + i) * 128u + v_col] = s_reg[i];
    }
}
