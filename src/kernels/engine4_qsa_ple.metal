#include <metal_stdlib>
#include "common.metal"

using namespace metal;

// ============================================================================
// Engine 4: Qwen4-35B-A3B Embeddings, Lossless BF16 PLE (N-Gram + Dilated Conv),
//           Partial 3D Interleaved MRoPE, QSA Sparse Indexer (Top-512 Blocks),
//           GQA-8 Gated Attention, and Fast GPU Argmax
// ============================================================================

inline float hm_e4_silu(float x) { return x / (1.0f + exp(-x)); }
inline float hm_e4_sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }

struct HmFloat8 {
    float4 lo;
    float4 hi;
};

inline __attribute__((always_inline)) HmFloat8 hm_unpack_u4_bf16_8(uint4 v) {
    const bfloat2 b0 = as_type<bfloat2>(v.x);
    const bfloat2 b1 = as_type<bfloat2>(v.y);
    const bfloat2 b2 = as_type<bfloat2>(v.z);
    const bfloat2 b3 = as_type<bfloat2>(v.w);
    return HmFloat8{
        float4(float(b0.x), float(b0.y), float(b1.x), float(b1.y)),
        float4(float(b2.x), float(b2.y), float(b3.x), float(b3.y))
    };
}

inline __attribute__((always_inline)) uint4 hm_pack_u4_bf16_8(float4 lo, float4 hi) {
    uint4 v;
    v.x = as_type<uint>(bfloat2(bfloat(lo.x), bfloat(lo.y)));
    v.y = as_type<uint>(bfloat2(bfloat(lo.z), bfloat(lo.w)));
    v.z = as_type<uint>(bfloat2(bfloat(hi.x), bfloat(hi.y)));
    v.w = as_type<uint>(bfloat2(bfloat(hi.z), bfloat(hi.w)));
    return v;
}

// Qwen4 interleaved 3D MRoPE axis selector for frequency pair j in [0, rotary_dim/2).
// Matches Qwen4MoeTextRotaryEmbedding.recomposition_frequencies with mrope_section = [11, 11, 10]:
//   dim 1 (H): j = 1, 4, 7, ..., 31  (j % 3 == 1 && j < sec1 * 3)
//   dim 2 (W): j = 2, 5, 8, ..., 29  (j % 3 == 2 && j < sec2 * 3)
//   dim 0 (T): all remaining indices (j = 0, 3, 6, ..., 30)
inline int hm_mrope_axis_pos(uint j, int pt, int ph, int pw, uint sec1, uint sec2) {
    const uint r = j % 3u;
    if (r == 1u && j < sec1 * 3u) return ph;
    if (r == 2u && j < sec2 * 3u) return pw;
    return pt;
}

// ============================================================================
// 1. Token Embedding Lookup (Plain [M, 2048] and 4-Stream HC Expand [M, 8192])
//    Verified against Qwen4MoeTextModel.forward:
//      hidden_states = embed_tokens(input_ids).repeat(1, 1, hc_count)
//    All 4 hyper-connection streams are initialized to identical copies!
// ============================================================================
struct EmbedArgs {
    uint M;
    uint hidden;     // 2048
    uint hc_count;   // 4
    uint vocab_size; // 248320
};

kernel void hm_embed_tokens_to_hc4(
    const device int* token_ids [[buffer(0)]],      // [M]
    const device bfloat* embed_table [[buffer(1)]], // [vocab_size, hidden]
    device bfloat* h_streams [[buffer(2)]],         // [M, hc_count * hidden]
    constant EmbedArgs& a [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint m = gid.y;
    if (m >= a.M) return;

    const int raw_id = token_ids[m];
    const bool valid = (raw_id >= 0 && uint(raw_id) < a.vocab_size);
    const ulong tok = valid ? ulong(raw_id) : 0ul;

    if ((a.hidden & 7u) == 0u &&
        (uintptr_t(embed_table) & 15ul) == 0ul &&
        (uintptr_t(h_streams) & 15ul) == 0ul) {
        const uint vec = gid.x;
        const uint n_vec = a.hidden >> 3u;
        if (vec >= n_vec) return;

        const device uint4* src_u4 = (const device uint4*)embed_table;
        device uint4* dst_u4 = (device uint4*)h_streams;
        const uint4 val = valid ? src_u4[tok * ulong(n_vec) + ulong(vec)] : uint4(0u);
        const ulong row_base = ulong(m) * ulong(a.hc_count) * ulong(n_vec) + ulong(vec);
        for (uint s = 0u; s < a.hc_count; ++s) {
            dst_u4[row_base + ulong(s) * ulong(n_vec)] = val;
        }
    } else {
        const uint d0 = gid.x * 8u;
        if (d0 >= a.hidden) return;
        const ulong src_base = tok * ulong(a.hidden);
        const ulong dst_base = ulong(m) * ulong(a.hc_count * a.hidden);
        for (uint k = 0u; k < 8u && (d0 + k) < a.hidden; ++k) {
            const uint d = d0 + k;
            const bfloat v = valid ? embed_table[src_base + ulong(d)] : bfloat(0.0f);
            for (uint s = 0u; s < a.hc_count; ++s) {
                h_streams[dst_base + ulong(s) * ulong(a.hidden) + ulong(d)] = v;
            }
        }
    }
}

kernel void hm_embed_tokens_bf16(
    const device int* token_ids [[buffer(0)]],      // [M]
    const device bfloat* embed_table [[buffer(1)]], // [vocab_size, hidden]
    device bfloat* out_embed [[buffer(2)]],         // [M, hidden]
    constant EmbedArgs& a [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint m = gid.y;
    if (m >= a.M) return;

    const int raw_id = token_ids[m];
    const bool valid = (raw_id >= 0 && uint(raw_id) < a.vocab_size);
    const ulong tok = valid ? ulong(raw_id) : 0ul;

    if ((a.hidden & 7u) == 0u &&
        (uintptr_t(embed_table) & 15ul) == 0ul &&
        (uintptr_t(out_embed) & 15ul) == 0ul) {
        const uint vec = gid.x;
        const uint n_vec = a.hidden >> 3u;
        if (vec >= n_vec) return;

        const device uint4* src_u4 = (const device uint4*)embed_table;
        device uint4* dst_u4 = (device uint4*)out_embed;
        dst_u4[ulong(m) * ulong(n_vec) + ulong(vec)] =
            valid ? src_u4[tok * ulong(n_vec) + ulong(vec)] : uint4(0u);
    } else {
        const uint d0 = gid.x * 8u;
        if (d0 >= a.hidden) return;
        const ulong src_base = tok * ulong(a.hidden);
        const ulong dst_base = ulong(m) * ulong(a.hidden);
        for (uint k = 0u; k < 8u && (d0 + k) < a.hidden; ++k) {
            const uint d = d0 + k;
            out_embed[dst_base + ulong(d)] = valid ? embed_table[src_base + ulong(d)] : bfloat(0.0f);
        }
    }
}

// ============================================================================
// 2. PLE N-Gram Hash & Zero-Copy Gather directly from ple.bin [160003584, 128]
//    Verified against Qwen4MoeTextNGramEmbedding.forward & _shift_right_ignore_eos.
//    Uses 64-bit ulong addressing for the 38.15 GiB zero-copy ple.bin MTLBuffer.
//    Grid: (M, 1, 1), TG: (256, 1, 1) -> 16 heads x 16 coalesced uint4 loads/row!
// ============================================================================
struct PleGatherArgs {
    uint M;
    int eos_token_id;     // 248044
    uint ngram_size;      // 3
    uint heads_per_ngram; // 8
    uint head_dim;        // 128
    uint context_len;     // 2 (= ngram_size - 1)
};

kernel void hm_ple_ngram_gather(
    const device int* token_history [[buffer(0)]],           // [context_len + M]
    const device long* layer_multipliers [[buffer(1)]],      // [ngram_size] i64
    const device long* ngram_heads_vocab_sizes [[buffer(2)]],// [ngram_heads] i64
    const device long* ngram_heads_offsets [[buffer(3)]],    // [ngram_heads] i64
    const device bfloat* ple_table [[buffer(4)]],            // [160003584, head_dim] bf16
    device bfloat* out_embed [[buffer(5)]],                  // [M, ngram_heads * head_dim] bf16
    constant PleGatherArgs& a [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint m = tgid;
    if (m >= a.M) return;

    const uint ngram_heads = (a.ngram_size - 1u) * a.heads_per_ngram;
    threadgroup ulong tg_rows[64];

    // Compute exact 16 n-gram row indices once per token (threads 0..ngram_heads-1)
    if (tid < ngram_heads) {
        const uint p = a.context_len + m;
        const uint ngram = 2u + (tid / a.heads_per_ngram); // 2 for h=0..7, 3 for h=8..15

        // _shift_right_ignore_eos: shift 0 is token_history[p]; for shift k >= 1,
        // if any prior token in [p-k .. p-1] equals eos_token_id, shifted[k] = eos_token_id.
        // Multiply and XOR in unsigned 64-bit to avoid signed overflow UB before signed remainder.
        ulong mixed_u = ulong(long(token_history[p])) * ulong(layer_multipliers[0]);
        bool hit_eos = false;
        for (uint pos = 1u; pos < ngram; ++pos) {
            const int prev_tok = token_history[p - pos];
            if (prev_tok == a.eos_token_id) hit_eos = true;
            const ulong shifted_u = ulong(long(hit_eos ? a.eos_token_id : prev_tok));
            mixed_u ^= (shifted_u * ulong(layer_multipliers[pos]));
        }

        const long mixed = as_type<long>(mixed_u);
        const long vs = ngram_heads_vocab_sizes[tid];
        long rem = mixed % vs;
        if (rem < 0l) rem += vs; // exact torch.remainder semantics
        tg_rows[tid] = ulong(rem + ngram_heads_offsets[tid]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Coalesced 128-bit gather directly from 38.15 GiB ple.bin (64-bit byte addressing!)
    if ((a.head_dim & 7u) == 0u) {
        const uint vecs_per_head = a.head_dim >> 3u; // 16 uint4s for head_dim=128
        const uint total_vecs = ngram_heads * vecs_per_head; // 256 for 16x128
        const device uint4* ple_u4 = (const device uint4*)ple_table;
        device uint4* out_u4 = (device uint4*)out_embed;

        for (uint idx = tid; idx < total_vecs; idx += 256u) {
            const uint h = idx / vecs_per_head;
            const uint v = idx - h * vecs_per_head;
            const ulong src_v = tg_rows[h] * ulong(vecs_per_head) + ulong(v);
            const ulong dst_v = ulong(m) * ulong(total_vecs) + ulong(idx);
            out_u4[dst_v] = ple_u4[src_v];
        }
    } else {
        const uint total_elems = ngram_heads * a.head_dim;
        for (uint idx = tid; idx < total_elems; idx += 256u) {
            const uint h = idx / a.head_dim;
            const uint d = idx - h * a.head_dim;
            const ulong src_e = tg_rows[h] * ulong(a.head_dim) + ulong(d);
            const ulong dst_e = ulong(m) * ulong(total_elems) + ulong(idx);
            out_embed[dst_e] = ple_table[src_e];
        }
    }
}

// ============================================================================
// 3. PLE Gating + norm_conv + Dilated Causal Conv1d (k=4, d=3, SiLU) + Residual Add
//    Verified against Qwen4MoeTextPLELayer.forward + Qwen4MoeTextDecoderLayer.forward:
//      key_normed   = norm_key(key)      [group_size=2048, 1+w]
//      query_normed = norm_query(h)      [group_size=2048, 1+w]
//      gate = sum_d(key_normed * query_normed) / sqrt(2048)
//      gate = sqrt(max(|gate|, 1e-6)) * sign(gate)
//      gated_value = sigmoid(gate) * value
//      gated_value_normed = norm_conv(gated_value) [group_size=2048, 1+w]
//      ple_out = gated_value + silu(dilated_conv1d(gated_value_normed, k=4, d=3))
//      h_streams += ple_out
// ============================================================================
struct PleGateArgs {
    uint M;
    uint hidden;    // 2048
    uint hc_count;  // 4
    uint kv_stride; // 10240 (0..8191 key, 8192..10239 value)
    float eps;      // 1e-6
    uint _pad;
};

// Grid: (hc_count = 4, M, 1), TG: (128, 1, 1) (4 simdgroups per stream)
kernel void hm_ple_gate_bf16(
    const device bfloat* kv_proj_out [[buffer(0)]],   // [M, 10240]
    const device bfloat* h_streams [[buffer(1)]],     // [M, 8192]
    const device bfloat* norm_key_w [[buffer(2)]],    // [8192]
    const device bfloat* norm_query_w [[buffer(3)]],  // [8192]
    const device bfloat* norm_conv_w [[buffer(4)]],   // [8192]
    device bfloat* gated_val_out [[buffer(5)]],       // [M, 8192]
    device bfloat* gated_val_norm_out [[buffer(6)]],  // [M, 8192]
    constant PleGateArgs& a [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint s = tgid.x;
    const uint m = tgid.y;
    if (s >= a.hc_count || m >= a.M) return;

    const uint H = a.hidden;
    const uint hc_H = a.hc_count * H;
    const uint s_off = s * H;

    const device bfloat* key_ptr = kv_proj_out + ulong(m) * ulong(a.kv_stride) + ulong(s_off);
    const device bfloat* val_ptr = kv_proj_out + ulong(m) * ulong(a.kv_stride) + ulong(hc_H);
    const device bfloat* q_ptr   = h_streams + ulong(m) * ulong(hc_H) + ulong(s_off);

    const device bfloat* wk_ptr  = norm_key_w + ulong(s_off);
    const device bfloat* wq_ptr  = norm_query_w + ulong(s_off);
    const device bfloat* wc_ptr  = norm_conv_w + ulong(s_off);

    device bfloat* gv_ptr  = gated_val_out + ulong(m) * ulong(hc_H) + ulong(s_off);
    device bfloat* gvn_ptr = gated_val_norm_out + ulong(m) * ulong(hc_H) + ulong(s_off);

    threadgroup float sg_red0[4];
    threadgroup float sg_red1[4];

    // Pass 1: RMS of key[m, s] and query[m, s]
    float k_sq = 0.0f;
    float q_sq = 0.0f;
    for (uint d = tid; d < H; d += 128u) {
        const float kv = float(key_ptr[d]);
        const float qv = float(q_ptr[d]);
        k_sq = fma(kv, kv, k_sq);
        q_sq = fma(qv, qv, q_sq);
    }
    const float k_sg = simd_sum(k_sq);
    const float q_sg = simd_sum(q_sq);
    if (lane == 0u) {
        sg_red0[sgid] = k_sg;
        sg_red1[sgid] = q_sg;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_rms_k = rsqrt((sg_red0[0] + sg_red0[1] + sg_red0[2] + sg_red0[3]) / float(H) + a.eps);
    const float inv_rms_q = rsqrt((sg_red1[0] + sg_red1[1] + sg_red1[2] + sg_red1[3]) / float(H) + a.eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Pass 2: dot(norm_key(key), norm_query(h))
    float dot_part = 0.0f;
    for (uint d = tid; d < H; d += 128u) {
        const float kn = float(bfloat(float(key_ptr[d]) * inv_rms_k * (1.0f + float(wk_ptr[d]))));
        const float qn = float(bfloat(float(q_ptr[d]) * inv_rms_q * (1.0f + float(wq_ptr[d]))));
        dot_part = fma(kn, qn, dot_part);
    }
    const float dot_sg = simd_sum(dot_part);
    if (lane == 0u) sg_red0[sgid] = dot_sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float dot = (sg_red0[0] + sg_red0[1] + sg_red0[2] + sg_red0[3]) * rsqrt(float(H));
    const float sgn = (dot > 0.0f) ? 1.0f : ((dot < 0.0f) ? -1.0f : 0.0f);
    const float gate_signed = sqrt(max(abs(dot), 1e-6f)) * sgn;
    const float sig_gate = hm_e4_sigmoid(gate_signed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Pass 3: gated_value = sigmoid(gate) * value, plus RMS for norm_conv
    float gv_sq = 0.0f;
    for (uint d = tid; d < H; d += 128u) {
        const float gv = float(bfloat(sig_gate * float(val_ptr[d])));
        gv_ptr[d] = bfloat(gv);
        gv_sq = fma(gv, gv, gv_sq);
    }
    const float gv_sg = simd_sum(gv_sq);
    if (lane == 0u) sg_red0[sgid] = gv_sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_rms_gv = rsqrt((sg_red0[0] + sg_red0[1] + sg_red0[2] + sg_red0[3]) / float(H) + a.eps);

    // Pass 4: norm_conv(gated_value) with 1 + w
    for (uint d = tid; d < H; d += 128u) {
        const float gv = float(gv_ptr[d]);
        gvn_ptr[d] = bfloat(gv * inv_rms_gv * (1.0f + float(wc_ptr[d])));
    }
}

struct PleConvArgs {
    uint M;
    uint channels;  // 8192 (= hc_count * hidden)
    uint kernel_sz; // 4
    uint dilation;  // 3
};

// Causal depthwise dilated conv1d (k=4, d=3, state_len=(k-1)*d=9) + SiLU + residual add to h_streams.
// Updates ple_conv_state [channels, 9] BF16 in-place (oldest at [0], newest at [8]).
// Grid: dispatchThreads(channels, 1, 1), TG: (128, 1, 1)
kernel void hm_ple_dilated_conv1d_add(
    const device bfloat* gated_val [[buffer(0)]],      // [M, channels]
    const device bfloat* gated_val_norm [[buffer(1)]], // [M, channels]
    const device bfloat* conv_w [[buffer(2)]],         // [channels, 4]
    device bfloat* ple_conv_state [[buffer(3)]],       // [channels, 9] (updated in-place!)
    device bfloat* h_streams [[buffer(4)]],            // [M, channels] (updated in-place!)
    constant PleConvArgs& a [[buffer(5)]],
    uint c [[thread_position_in_grid]]
) {
    if (c >= a.channels) return;

    const device bfloat* cw = conv_w + ulong(c) * ulong(a.kernel_sz);
    const float w0 = float(cw[0]);
    const float w1 = float(cw[1]);
    const float w2 = float(cw[2]);
    const float w3 = float(cw[3]);

    // Fast exact register shift-register for Qwen4 (kernel_sz = 4, dilation = 3, state_len = 9)
    // Taps at step t: w0*x[t-9] + w1*x[t-6] + w2*x[t-3] + w3*x[t]
    //                 = w0*s0   + w1*s3   + w2*s6   + w3*x[t]
    device bfloat* st = ple_conv_state + ulong(c) * 9ul;
    float s0 = float(st[0]);
    float s1 = float(st[1]);
    float s2 = float(st[2]);
    float s3 = float(st[3]);
    float s4 = float(st[4]);
    float s5 = float(st[5]);
    float s6 = float(st[6]);
    float s7 = float(st[7]);
    float s8 = float(st[8]);

    for (uint t = 0u; t < a.M; ++t) {
        const ulong idx = ulong(t) * ulong(a.channels) + ulong(c);
        const float x = float(gated_val_norm[idx]);
        const float conv_acc = fma(w0, s0, fma(w1, s3, fma(w2, s6, w3 * x)));
        const float conv_out = float(bfloat(hm_e4_silu(conv_acc)));
        const float ple_out  = float(bfloat(float(gated_val[idx]) + conv_out));
        h_streams[idx] = bfloat(float(h_streams[idx]) + ple_out);

        s0 = s1; s1 = s2; s2 = s3;
        s3 = s4; s4 = s5; s5 = s6;
        s6 = s7; s7 = s8; s8 = x;
    }

    st[0] = bfloat(s0);
    st[1] = bfloat(s1);
    st[2] = bfloat(s2);
    st[3] = bfloat(s3);
    st[4] = bfloat(s4);
    st[5] = bfloat(s5);
    st[6] = bfloat(s6);
    st[7] = bfloat(s7);
    st[8] = bfloat(s8);
}

// ============================================================================
// 4. QSA Shared-X Split + RMSNorm (1+w) + Partial 3D Interleaved MRoPE + KV Cache Write
//    Shared-X qkv_idx_proj [M, 9856]:
//      [0..8191]    : 16 heads x [256 Q, 256 Gate] (head-interleaved!)
//      [8192..8703] : 2 K heads x 256 -> k_norm (1+w) + partial MRoPE -> K_cache[kv_pos]
//      [8704..9215] : 2 V heads x 256 -> V_cache[kv_pos]
//      [9216..9727] : 4 Indexer Q heads x 128 -> q_layernorm (1+w) + partial MRoPE
//      [9728..9855] : 1 Indexer K raw x 128 (unnormed, unrotated; pooled before norm+RoPE)
//    Grid: (num_q_heads + num_kv_heads + index_n_heads + 1 = 23, M, 1), TG: (128, 1, 1)
// ============================================================================
struct QsaPrepArgs {
    uint M;
    uint qkv_stride;     // 9856
    uint num_q_heads;    // 16
    uint num_kv_heads;   // 2
    uint head_dim;       // 256
    uint index_n_heads;  // 4
    uint index_head_dim; // 128
    uint rotary_dim;     // 64
    uint has_3d_pos;     // 0: 1D pos from kv_positions, 1: 3D pos from rope_pos_3d [3, M]
    uint mrope_sec0;     // 11
    uint mrope_sec1;     // 11
    uint mrope_sec2;     // 10
    float eps;           // 1e-6
    uint _pad0;
    float inv_freq[32];  // 1.0 / (theta ^ (2j / rotary_dim))
};

inline void hm_norm_and_partial_mrope(
    const device bfloat* src,
    const device bfloat* norm_w,
    device bfloat* dst,
    uint D,
    uint rotary_dim,
    int pt, int ph, int pw,
    uint sec1, uint sec2,
    float eps,
    constant float* inv_freq,
    threadgroup float* sg_sums,
    threadgroup float* rot_smem,
    uint tid, uint sgid, uint lane
) {
    float sq = 0.0f;
    for (uint d = tid; d < D; d += 128u) {
        const float v = float(src[d]);
        sq = fma(v, v, sq);
    }
    const float sg_s = simd_sum(sq);
    if (lane == 0u) sg_sums[sgid] = sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_rms = rsqrt((sg_sums[0] + sg_sums[1] + sg_sums[2] + sg_sums[3]) / float(D) + eps);
    for (uint d = tid; d < D; d += 128u) {
        const float nv = float(bfloat(float(src[d]) * inv_rms * (1.0f + float(norm_w[d]))));
        if (d < rotary_dim) {
            rot_smem[d] = nv;
        } else {
            dst[d] = bfloat(nv);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint half_rot = rotary_dim >> 1u;
    if (tid < half_rot) {
        const int p = hm_mrope_axis_pos(tid, pt, ph, pw, sec1, sec2);
        const float theta = float(p) * inv_freq[tid];
        const float c = cos(theta);
        const float s = sin(theta);
        const float x0 = rot_smem[tid];
        const float x1 = rot_smem[tid + half_rot];
        dst[tid]            = bfloat(fma(x0, c, -x1 * s));
        dst[tid + half_rot] = bfloat(fma(x1, c,  x0 * s));
    }
}

kernel void hm_qsa_prep_qkv_rope(
    const device bfloat* qkv_idx [[buffer(0)]],       // [M, 9856]
    const device bfloat* q_norm_w [[buffer(1)]],      // [head_dim]
    const device bfloat* k_norm_w [[buffer(2)]],      // [head_dim]
    const device bfloat* q_idx_norm_w [[buffer(3)]],  // [index_head_dim]
    const device int* kv_positions [[buffer(4)]],     // [M]
    const device int* rope_pos_3d [[buffer(5)]],      // [3, M] (when has_3d_pos != 0)
    device bfloat* Q_out [[buffer(6)]],               // [M, num_q_heads, head_dim]
    device bfloat* Gate_out [[buffer(7)]],            // [M, num_q_heads, head_dim]
    device bfloat* K_cache [[buffer(8)]],             // [max_seq, num_kv_heads, head_dim]
    device bfloat* V_cache [[buffer(9)]],             // [max_seq, num_kv_heads, head_dim]
    device bfloat* Q_idx_out [[buffer(10)]],          // [M, index_n_heads, index_head_dim]
    device bfloat* K_idx_raw_out [[buffer(11)]],      // [M, index_head_dim]
    constant QsaPrepArgs& a [[buffer(12)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint item = tgid.x;
    const uint m = tgid.y;
    const uint total_items = a.num_q_heads + a.num_kv_heads + a.index_n_heads + 1u;
    if (item >= total_items || m >= a.M) return;

    const int kv_pos = kv_positions[m];
    int pt = kv_pos, ph = kv_pos, pw = kv_pos;
    if (a.has_3d_pos != 0u) {
        pt = rope_pos_3d[m];
        ph = rope_pos_3d[a.M + m];
        pw = rope_pos_3d[2u * a.M + m];
    }

    const device bfloat* row = qkv_idx + ulong(m) * ulong(a.qkv_stride);
    threadgroup float sg_sums[4];
    threadgroup float rot_smem[64];

    const uint q_proj_dim = a.num_q_heads * a.head_dim * 2u;
    const uint kv_dim = a.num_kv_heads * a.head_dim;

    if (item < a.num_q_heads) {
        // Head-interleaved [Q_h (head_dim), Gate_h (head_dim)] inside [0 .. q_proj_dim-1]
        const uint hq = item;
        const device bfloat* q_src = row + ulong(hq) * ulong(a.head_dim * 2u);
        const device bfloat* g_src = q_src + ulong(a.head_dim);
        const ulong out_off = (ulong(m) * ulong(a.num_q_heads) + ulong(hq)) * ulong(a.head_dim);

        hm_norm_and_partial_mrope(
            q_src, q_norm_w, Q_out + out_off,
            a.head_dim, a.rotary_dim, pt, ph, pw, a.mrope_sec1, a.mrope_sec2,
            a.eps, a.inv_freq, sg_sums, rot_smem, tid, sgid, lane
        );

        device bfloat* g_dst = Gate_out + out_off;
        for (uint d = tid; d < a.head_dim; d += 128u) {
            g_dst[d] = g_src[d];
        }
    } else if (item < a.num_q_heads + a.num_kv_heads) {
        const uint hk = item - a.num_q_heads;
        const device bfloat* k_src = row + ulong(q_proj_dim) + ulong(hk) * ulong(a.head_dim);
        const device bfloat* v_src = row + ulong(q_proj_dim + kv_dim) + ulong(hk) * ulong(a.head_dim);
        const ulong cache_off = (ulong(kv_pos) * ulong(a.num_kv_heads) + ulong(hk)) * ulong(a.head_dim);

        hm_norm_and_partial_mrope(
            k_src, k_norm_w, K_cache + cache_off,
            a.head_dim, a.rotary_dim, pt, ph, pw, a.mrope_sec1, a.mrope_sec2,
            a.eps, a.inv_freq, sg_sums, rot_smem, tid, sgid, lane
        );

        device bfloat* v_dst = V_cache + cache_off;
        for (uint d = tid; d < a.head_dim; d += 128u) {
            v_dst[d] = v_src[d];
        }
    } else if (item < a.num_q_heads + a.num_kv_heads + a.index_n_heads) {
        const uint hi = item - (a.num_q_heads + a.num_kv_heads);
        const uint idx_q_base = q_proj_dim + 2u * kv_dim;
        const device bfloat* qi_src = row + ulong(idx_q_base) + ulong(hi) * ulong(a.index_head_dim);
        const ulong out_off = (ulong(m) * ulong(a.index_n_heads) + ulong(hi)) * ulong(a.index_head_dim);

        hm_norm_and_partial_mrope(
            qi_src, q_idx_norm_w, Q_idx_out + out_off,
            a.index_head_dim, a.rotary_dim, pt, ph, pw, a.mrope_sec1, a.mrope_sec2,
            a.eps, a.inv_freq, sg_sums, rot_smem, tid, sgid, lane
        );
    } else {
        // Raw indexer K (1 head x 128): unnormed, unrotated
        const uint idx_k_base = q_proj_dim + 2u * kv_dim + a.index_n_heads * a.index_head_dim;
        const device bfloat* ki_src = row + ulong(idx_k_base);
        device bfloat* ki_dst = K_idx_raw_out + ulong(m) * ulong(a.index_head_dim);
        for (uint d = tid; d < a.index_head_dim; d += 128u) {
            ki_dst[d] = ki_src[d];
        }
    }
}

// ============================================================================
// 5. QSA Sparse Indexer: 4-Token Key Compression + Causal Scoring + Exact Top-512
//    Verified against Qwen4MoeTextQSAIndexer & select_compression_indices:
//      - Complete blocks: mean_4(k_raw) -> bf16 -> k_layernorm(1+w) -> MRoPE(group_start_pos)
//      - Tail (<4 tokens) retained across calls in idx_tail_k [4, 128] + idx_tail_pos [4, 3]
//      - Scores: sum_{h=0..3} relu(q_idx[m, h] . k_comp[b]) / sqrt(128)
//      - Causal mask: only complete blocks b in [0, (q_pos + 1) / 4) are eligible
//      - Exact deterministic top-K (K=512) via streaming bitonic top-512 with threshold pruning
// ============================================================================
struct QsaIdxCompressArgs {
    uint M;
    uint past_len;
    uint index_head_dim; // 128
    uint compress_ratio; // 4
    uint rotary_dim;     // 64
    uint has_3d_pos;     // 0 or 1
    uint mrope_sec0;     // 11
    uint mrope_sec1;     // 11
    uint mrope_sec2;     // 10
    float eps;           // 1e-6
    float inv_freq[32];
};

// Grid: (max(1, new_blocks), 1, 1), TG: (128, 1, 1)
// Race-free invariant: ONLY block b == past_blocks (tgid == 0) reads idx_tail_k/idx_tail_pos,
// and TG 0 updates the tail ONLY after threadgroup_barrier once block past_blocks is finished!
kernel void hm_qsa_indexer_compress(
    const device bfloat* k_idx_raw [[buffer(0)]],    // [M, index_head_dim]
    const device bfloat* k_idx_norm_w [[buffer(1)]], // [index_head_dim]
    const device int* rope_pos_3d [[buffer(2)]],     // [3, M] (when has_3d_pos != 0)
    device bfloat* idx_k_comp [[buffer(3)]],         // [max_blocks, index_head_dim]
    device bfloat* idx_tail_k [[buffer(4)]],         // [compress_ratio, index_head_dim]
    device int* idx_tail_pos [[buffer(5)]],          // [compress_ratio, 3]
    constant QsaIdxCompressArgs& a [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint D = a.index_head_dim;
    const uint cr = a.compress_ratio;
    const uint past_blocks = a.past_len / cr;
    const uint total_len = a.past_len + a.M;
    const uint total_blocks = total_len / cr;
    const uint new_blocks = total_blocks - past_blocks;

    threadgroup float sg_sums[4];
    threadgroup float rot_smem[64];

    if (tgid < new_blocks) {
        const uint b = past_blocks + tgid;
        const uint g0 = b * cr;
        const uint tail_base_g = past_blocks * cr;

        // 1. Mean of compress_ratio (4) raw keys -> rounded to BF16 (matches PyTorch mean.to(bf16))
        //    Supports D up to 256 with 128 threads in SSA registers (zero stack alloca).
        float sq = 0.0f;
        float mk0 = 0.0f;
        float mk1 = 0.0f;
        if (tid < D) {
            float sum = 0.0f;
            for (uint s = 0u; s < cr; ++s) {
                const uint g = g0 + s;
                if (g < a.past_len) {
                    sum += float(idx_tail_k[ulong(g - tail_base_g) * ulong(D) + ulong(tid)]);
                } else {
                    sum += float(k_idx_raw[ulong(g - a.past_len) * ulong(D) + ulong(tid)]);
                }
            }
            mk0 = float(bfloat(sum / float(cr)));
            sq = fma(mk0, mk0, sq);
        }
        const uint d1 = tid + 128u;
        if (d1 < D) {
            float sum = 0.0f;
            for (uint s = 0u; s < cr; ++s) {
                const uint g = g0 + s;
                if (g < a.past_len) {
                    sum += float(idx_tail_k[ulong(g - tail_base_g) * ulong(D) + ulong(d1)]);
                } else {
                    sum += float(k_idx_raw[ulong(g - a.past_len) * ulong(D) + ulong(d1)]);
                }
            }
            mk1 = float(bfloat(sum / float(cr)));
            sq = fma(mk1, mk1, sq);
        }

        const float sg_s = simd_sum(sq);
        if (lane == 0u) sg_sums[sgid] = sg_s;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float inv_rms = rsqrt((sg_sums[0] + sg_sums[1] + sg_sums[2] + sg_sums[3]) / float(D) + a.eps);

        // 2. k_layernorm (1+w)
        device bfloat* dst = idx_k_comp + ulong(b) * ulong(D);
        if (tid < D) {
            const float nv = float(bfloat(mk0 * inv_rms * (1.0f + float(k_idx_norm_w[tid]))));
            if (tid < a.rotary_dim) {
                rot_smem[tid] = nv;
            } else {
                dst[tid] = bfloat(nv);
            }
        }
        if (d1 < D) {
            const float nv = float(bfloat(mk1 * inv_rms * (1.0f + float(k_idx_norm_w[d1]))));
            if (d1 < a.rotary_dim) {
                rot_smem[d1] = nv;
            } else {
                dst[d1] = bfloat(nv);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Partial 3D MRoPE at group-start position g0
        int pt, ph, pw;
        if (g0 < a.past_len) {
            // Only possible when b == past_blocks (tgid == 0), so slot is 0
            pt = idx_tail_pos[0];
            ph = idx_tail_pos[1];
            pw = idx_tail_pos[2];
        } else {
            const uint m0 = g0 - a.past_len;
            if (a.has_3d_pos != 0u) {
                pt = rope_pos_3d[m0];
                ph = rope_pos_3d[a.M + m0];
                pw = rope_pos_3d[2u * a.M + m0];
            } else {
                pt = int(g0); ph = int(g0); pw = int(g0);
            }
        }

        const uint half_rot = a.rotary_dim >> 1u;
        if (tid < half_rot) {
            const int p = hm_mrope_axis_pos(tid, pt, ph, pw, a.mrope_sec1, a.mrope_sec2);
            const float theta = float(p) * a.inv_freq[tid];
            const float c = cos(theta);
            const float s = sin(theta);
            const float x0 = rot_smem[tid];
            const float x1 = rot_smem[tid + half_rot];
            dst[tid]            = bfloat(fma(x0, c, -x1 * s));
            dst[tid + half_rot] = bfloat(fma(x1, c,  x0 * s));
        }
    }

    // 4. Update residual tail (<4 tokens) in TG 0 after barrier
    if (tgid == 0u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint new_tail_len = total_len - total_blocks * cr;
        const uint start_slot = (total_blocks == past_blocks) ? (a.past_len - past_blocks * cr) : 0u;
        for (uint s = start_slot; s < new_tail_len; ++s) {
            const uint g = total_blocks * cr + s;
            const uint m_src = g - a.past_len;
            for (uint d = tid; d < D; d += 128u) {
                idx_tail_k[ulong(s) * ulong(D) + ulong(d)] = k_idx_raw[ulong(m_src) * ulong(D) + ulong(d)];
            }
            if (tid == 0u) {
                if (a.has_3d_pos != 0u) {
                    idx_tail_pos[s * 3u + 0u] = rope_pos_3d[m_src];
                    idx_tail_pos[s * 3u + 1u] = rope_pos_3d[a.M + m_src];
                    idx_tail_pos[s * 3u + 2u] = rope_pos_3d[2u * a.M + m_src];
                } else {
                    idx_tail_pos[s * 3u + 0u] = int(g);
                    idx_tail_pos[s * 3u + 1u] = int(g);
                    idx_tail_pos[s * 3u + 2u] = int(g);
                }
            }
        }
    }
}

// --- Bitonic Top-512 Helpers (256 threads, deterministic lower-index tie-break) ---

inline bool hm_score_better(float sA, uint idA, float sB, uint idB) {
    return (sA > sB) || (sA == sB && idA < idB);
}

inline void hm_bitonic_sort_512(
    threadgroup float* sc,
    threadgroup uint* id,
    uint offset,
    bool descending,
    uint tid
) {
    for (uint k = 2u; k <= 512u; k <<= 1u) {
        for (uint j = k >> 1u; j >= 1u; j >>= 1u) {
            const uint low = tid & (j - 1u);
            const uint p = ((tid - low) << 1u) | low;
            const uint q = p | j;
            const bool dir_desc = ((p & k) == 0u) ? descending : !descending;

            const float sP = sc[offset + p];
            const uint idP = id[offset + p];
            const float sQ = sc[offset + q];
            const uint idQ = id[offset + q];

            const bool do_swap = dir_desc ? hm_score_better(sQ, idQ, sP, idP)
                                          : hm_score_better(sP, idP, sQ, idQ);
            if (do_swap) {
                sc[offset + p] = sQ; id[offset + p] = idQ;
                sc[offset + q] = sP; id[offset + q] = idP;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// Merges candidates in [512..1023] (first cand_count valid) into descending top-512 in [0..511].
inline void hm_bitonic_merge_top512(
    threadgroup float* sc,
    threadgroup uint* id,
    uint cand_count,
    uint tid
) {
    // Pad unused candidate slots with (-INF, 0xFFFFFFFF)
    if (tid >= cand_count) {
        sc[512u + tid] = -INFINITY;
        id[512u + tid] = 0xFFFFFFFFu;
    }
    if ((tid + 256u) >= cand_count) {
        sc[512u + tid + 256u] = -INFINITY;
        id[512u + tid + 256u] = 0xFFFFFFFFu;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Sort candidate half [512..1023] ascending -> [0..1023] is bitonic
    hm_bitonic_sort_512(sc, id, 512u, false, tid);

    // Keep better of (i, i+512) in [0..511] (produces bitonic sequence of top-512)
    #pragma unroll
    for (uint pass = 0u; pass < 2u; ++pass) {
        const uint i = tid + pass * 256u;
        const float sB = sc[512u + i];
        const uint idB = id[512u + i];
        if (hm_score_better(sB, idB, sc[i], id[i])) {
            sc[i] = sB;
            id[i] = idB;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 9-stage descending bitonic merge on [0..511]
    for (uint j = 256u; j >= 1u; j >>= 1u) {
        const uint low = tid & (j - 1u);
        const uint p = ((tid - low) << 1u) | low;
        const uint q = p | j;
        const float sP = sc[p];
        const uint idP = id[p];
        const float sQ = sc[q];
        const uint idQ = id[q];
        if (hm_score_better(sQ, idQ, sP, idP)) {
            sc[p] = sQ; id[p] = idQ;
            sc[q] = sP; id[q] = idP;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

struct QsaIdxScoreArgs {
    uint M;
    uint past_len;
    uint max_blocks;      // total complete blocks = (past_len + M) / compress_ratio
    uint index_n_heads;   // 4
    uint index_head_dim;  // 128
    uint compress_ratio;  // 4
    uint group_budget;    // 512 (= token_budget / compress_ratio)
    uint append_tail;     // 0: stride=group_budget; 1: stride=group_budget+1, slot K = unfinished tail block or -1
};

inline __attribute__((always_inline)) float hm_qsa_score_block(
    const threadgroup float (*q_smem)[128],
    const device uint4* k_u4,
    uint b,
    uint sub,
    uint n_vec,
    float inv_sqrt_d
) {
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const ulong k_row = ulong(b) * ulong(n_vec);
    for (uint v = sub; v < n_vec; v += 8u) {
        const HmFloat8 kf = hm_unpack_u4_bf16_8(k_u4[k_row + ulong(v)]);
        const uint base_d = v * 8u;

        d0 = fma(q_smem[0][base_d + 0u], kf.lo.x, d0);
        d1 = fma(q_smem[1][base_d + 0u], kf.lo.x, d1);
        d2 = fma(q_smem[2][base_d + 0u], kf.lo.x, d2);
        d3 = fma(q_smem[3][base_d + 0u], kf.lo.x, d3);

        d0 = fma(q_smem[0][base_d + 1u], kf.lo.y, d0);
        d1 = fma(q_smem[1][base_d + 1u], kf.lo.y, d1);
        d2 = fma(q_smem[2][base_d + 1u], kf.lo.y, d2);
        d3 = fma(q_smem[3][base_d + 1u], kf.lo.y, d3);

        d0 = fma(q_smem[0][base_d + 2u], kf.lo.z, d0);
        d1 = fma(q_smem[1][base_d + 2u], kf.lo.z, d1);
        d2 = fma(q_smem[2][base_d + 2u], kf.lo.z, d2);
        d3 = fma(q_smem[3][base_d + 2u], kf.lo.z, d3);

        d0 = fma(q_smem[0][base_d + 3u], kf.lo.w, d0);
        d1 = fma(q_smem[1][base_d + 3u], kf.lo.w, d1);
        d2 = fma(q_smem[2][base_d + 3u], kf.lo.w, d2);
        d3 = fma(q_smem[3][base_d + 3u], kf.lo.w, d3);

        d0 = fma(q_smem[0][base_d + 4u], kf.hi.x, d0);
        d1 = fma(q_smem[1][base_d + 4u], kf.hi.x, d1);
        d2 = fma(q_smem[2][base_d + 4u], kf.hi.x, d2);
        d3 = fma(q_smem[3][base_d + 4u], kf.hi.x, d3);

        d0 = fma(q_smem[0][base_d + 5u], kf.hi.y, d0);
        d1 = fma(q_smem[1][base_d + 5u], kf.hi.y, d1);
        d2 = fma(q_smem[2][base_d + 5u], kf.hi.y, d2);
        d3 = fma(q_smem[3][base_d + 5u], kf.hi.y, d3);

        d0 = fma(q_smem[0][base_d + 6u], kf.hi.z, d0);
        d1 = fma(q_smem[1][base_d + 6u], kf.hi.z, d1);
        d2 = fma(q_smem[2][base_d + 6u], kf.hi.z, d2);
        d3 = fma(q_smem[3][base_d + 6u], kf.hi.z, d3);

        d0 = fma(q_smem[0][base_d + 7u], kf.hi.w, d0);
        d1 = fma(q_smem[1][base_d + 7u], kf.hi.w, d1);
        d2 = fma(q_smem[2][base_d + 7u], kf.hi.w, d2);
        d3 = fma(q_smem[3][base_d + 7u], kf.hi.w, d3);
    }
    // Reduce across the 8 sub-lanes (within same 32-lane simdgroup!)
    d0 += simd_shuffle_xor(d0, 4u); d0 += simd_shuffle_xor(d0, 2u); d0 += simd_shuffle_xor(d0, 1u);
    d1 += simd_shuffle_xor(d1, 4u); d1 += simd_shuffle_xor(d1, 2u); d1 += simd_shuffle_xor(d1, 1u);
    d2 += simd_shuffle_xor(d2, 4u); d2 += simd_shuffle_xor(d2, 2u); d2 += simd_shuffle_xor(d2, 1u);
    d3 += simd_shuffle_xor(d3, 4u); d3 += simd_shuffle_xor(d3, 2u); d3 += simd_shuffle_xor(d3, 1u);
    return (max(d0, 0.0f) + max(d1, 0.0f) + max(d2, 0.0f) + max(d3, 0.0f)) * inv_sqrt_d;
}

// 5A. Fused zero-scratch 1-TG-per-query scorer + streaming bitonic top-512!
//     Uses 8 threads per compressed block for 100% coalesced uint4 reads (32 blocks / iter).
//     Grid: (M, 1, 1), TG: (256, 1, 1), TG-SRAM: ~10 KiB.
kernel void hm_qsa_indexer_score_topk_fused(
    const device bfloat* Q_idx [[buffer(0)]],       // [M, 4, 128]
    const device bfloat* idx_k_comp [[buffer(1)]],  // [max_blocks, 128]
    device int* topk_blocks [[buffer(2)]],          // [M, group_budget]
    constant QsaIdxScoreArgs& a [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint m = tgid;
    if (m >= a.M) return;

    const uint q_pos = a.past_len + m;
    const uint complete_groups = (q_pos + 1u) / a.compress_ratio;
    const uint K = a.group_budget; // <= 512
    const uint row_stride = K + ((a.append_tail != 0u) ? 1u : 0u);
    device int* out_row = topk_blocks + ulong(m) * ulong(row_stride);

    // Fast path: all causal complete blocks fit within budget!
    if (complete_groups <= K) {
        for (uint i = tid; i < K; i += 256u) {
            out_row[i] = (i < complete_groups) ? int(i) : -1;
        }
        if (a.append_tail != 0u && tid == 0u) {
            const bool has_tail = ((q_pos + 1u) != complete_groups * a.compress_ratio);
            out_row[K] = has_tail ? int(complete_groups) : -1;
        }
        return;
    }

    const uint D = a.index_head_dim; // 128
    const uint n_vec = D >> 3u;      // 16 uint4s
    const float inv_sqrt_d = rsqrt(float(D));

    // Load Q_idx[m, 0..3, 0..127] into TG-SRAM (2 KiB)
    threadgroup float q_smem[4][128];
    const device bfloat* q_base = Q_idx + ulong(m) * ulong(a.index_n_heads * D);
    for (uint idx = tid; idx < a.index_n_heads * D; idx += 256u) {
        const uint h = idx / D;
        const uint d = idx - h * D;
        q_smem[h][d] = float(q_base[idx]);
    }

    threadgroup float tg_sc[1024];
    threadgroup uint  tg_id[1024];
    threadgroup atomic_uint tg_cand_cnt;

    if (tid == 0u) atomic_store_explicit(&tg_cand_cnt, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 256 threads = 32 groups of 8 sub-lanes (each sub-lane loads 2 uint4 = 16 bf16 -> 128 dims!)
    const uint grp = tid >> 3u;      // 0..31
    const uint sub = tid & 7u;       // 0..7
    const device uint4* k_u4 = (const device uint4*)idx_k_comp;

    // Phase 1: Score initial 512 blocks [0..511] (16 iterations x 32 blocks = 512)
    for (uint it = 0u; it < 16u; ++it) {
        const uint b = it * 32u + grp;
        if (b < complete_groups) {
            const float sc = hm_qsa_score_block(q_smem, k_u4, b, sub, n_vec, inv_sqrt_d);
            if (sub == 0u) {
                tg_sc[b] = sc;
                tg_id[b] = b;
            }
        } else if (sub == 0u) {
            tg_sc[b] = -INFINITY;
            tg_id[b] = 0xFFFFFFFFu;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Sort initial [0..511] descending
    hm_bitonic_sort_512(tg_sc, tg_id, 0u, true, tid);

    // Phase 2: Stream remaining blocks [512 .. complete_groups - 1] in chunks of 256 (8 iters x 32)
    float thr_sc = tg_sc[K - 1u];
    uint  thr_id = tg_id[K - 1u];

    for (uint base = 512u; base < complete_groups; base += 256u) {
        for (uint it = 0u; it < 8u; ++it) {
            const uint b = base + it * 32u + grp;
            if (b < complete_groups) {
                const float sc = hm_qsa_score_block(q_smem, k_u4, b, sub, n_vec, inv_sqrt_d);
                if (sub == 0u && hm_score_better(sc, b, thr_sc, thr_id)) {
                    const uint slot = atomic_fetch_add_explicit(&tg_cand_cnt, 1u, memory_order_relaxed);
                    tg_sc[512u + slot] = sc;
                    tg_id[512u + slot] = b;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint cnt = atomic_load_explicit(&tg_cand_cnt, memory_order_relaxed);
        // Ensure all threads observe the identical `cnt` before any thread enters
        // either the merge branch or the next iteration's atomic_fetch_add.
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (cnt > 256u) {
            hm_bitonic_merge_top512(tg_sc, tg_id, cnt, tid);
            if (tid == 0u) atomic_store_explicit(&tg_cand_cnt, 0u, memory_order_relaxed);
            thr_sc = tg_sc[K - 1u];
            thr_id = tg_id[K - 1u];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Final flush if any candidates remain
    const uint rem_cnt = atomic_load_explicit(&tg_cand_cnt, memory_order_relaxed);
    if (rem_cnt > 0u) {
        hm_bitonic_merge_top512(tg_sc, tg_id, rem_cnt, tid);
    }

    // Write exact top-K block indices
    for (uint i = tid; i < K; i += 256u) {
        out_row[i] = int(tg_id[i]);
    }
    if (a.append_tail != 0u && tid == 0u) {
        const bool has_tail = ((q_pos + 1u) != complete_groups * a.compress_ratio);
        out_row[K] = has_tail ? int(complete_groups) : -1;
    }
}

// 5B. Multi-TG Scorer (for M <= 8 and huge context > 2048 blocks, saturates all 40 cores!)
//     Grid: ((max_blocks + 31) / 32, M, 1), TG: (256, 1, 1)
kernel void hm_qsa_indexer_score(
    const device bfloat* Q_idx [[buffer(0)]],      // [M, 4, 128]
    const device bfloat* idx_k_comp [[buffer(1)]], // [max_blocks, 128]
    device float* scores_out [[buffer(2)]],        // [M, max_blocks]
    constant QsaIdxScoreArgs& a [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint m = tgid.y;
    const uint b_base = tgid.x * 32u;
    if (m >= a.M || b_base >= a.max_blocks) return;

    const uint D = a.index_head_dim;
    const uint n_vec = D >> 3u;
    const float inv_sqrt_d = rsqrt(float(D));

    threadgroup float q_smem[4][128];
    const device bfloat* q_base = Q_idx + ulong(m) * ulong(a.index_n_heads * D);
    for (uint idx = tid; idx < a.index_n_heads * D; idx += 256u) {
        const uint h = idx / D;
        const uint d = idx - h * D;
        q_smem[h][d] = float(q_base[idx]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint grp = tid >> 3u;
    const uint sub = tid & 7u;
    const uint b = b_base + grp;
    if (b >= a.max_blocks) return;

    const device uint4* k_u4 = (const device uint4*)idx_k_comp;
    const float sc = hm_qsa_score_block(q_smem, k_u4, b, sub, n_vec, inv_sqrt_d);
    if (sub == 0u) {
        scores_out[ulong(m) * ulong(a.max_blocks) + ulong(b)] = sc;
    }
}

// 5C. Streaming Bitonic Top-512 over precomputed scores [M, max_blocks] (bit-identical to 5A!)
//     Grid: (M, 1, 1), TG: (256, 1, 1)
kernel void hm_qsa_indexer_topk512(
    const device float* scores [[buffer(0)]],  // [M, max_blocks]
    device int* topk_blocks [[buffer(1)]],     // [M, group_budget]
    constant QsaIdxScoreArgs& a [[buffer(2)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint m = tgid;
    if (m >= a.M) return;

    const uint q_pos = a.past_len + m;
    const uint complete_groups = (q_pos + 1u) / a.compress_ratio;
    const uint K = a.group_budget;
    const uint row_stride = K + ((a.append_tail != 0u) ? 1u : 0u);
    device int* out_row = topk_blocks + ulong(m) * ulong(row_stride);

    if (complete_groups <= K) {
        for (uint i = tid; i < K; i += 256u) {
            out_row[i] = (i < complete_groups) ? int(i) : -1;
        }
        if (a.append_tail != 0u && tid == 0u) {
            const bool has_tail = ((q_pos + 1u) != complete_groups * a.compress_ratio);
            out_row[K] = has_tail ? int(complete_groups) : -1;
        }
        return;
    }

    const device float* row_sc = scores + ulong(m) * ulong(a.max_blocks);
    threadgroup float tg_sc[1024];
    threadgroup uint  tg_id[1024];
    threadgroup atomic_uint tg_cand_cnt;

    if (tid == 0u) atomic_store_explicit(&tg_cand_cnt, 0u, memory_order_relaxed);

    // Load initial [0..511]
    #pragma unroll
    for (uint pass = 0u; pass < 2u; ++pass) {
        const uint b = tid + pass * 256u;
        if (b < complete_groups) {
            tg_sc[b] = row_sc[b];
            tg_id[b] = b;
        } else {
            tg_sc[b] = -INFINITY;
            tg_id[b] = 0xFFFFFFFFu;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    hm_bitonic_sort_512(tg_sc, tg_id, 0u, true, tid);

    float thr_sc = tg_sc[K - 1u];
    uint  thr_id = tg_id[K - 1u];

    for (uint base = 512u; base < complete_groups; base += 256u) {
        const uint b = base + tid;
        if (b < complete_groups) {
            const float sc = row_sc[b];
            if (hm_score_better(sc, b, thr_sc, thr_id)) {
                const uint slot = atomic_fetch_add_explicit(&tg_cand_cnt, 1u, memory_order_relaxed);
                tg_sc[512u + slot] = sc;
                tg_id[512u + slot] = b;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint cnt = atomic_load_explicit(&tg_cand_cnt, memory_order_relaxed);
        // Ensure all threads observe the identical `cnt` before any thread enters
        // either the merge branch or the next iteration's atomic_fetch_add.
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (cnt > 256u) {
            hm_bitonic_merge_top512(tg_sc, tg_id, cnt, tid);
            if (tid == 0u) atomic_store_explicit(&tg_cand_cnt, 0u, memory_order_relaxed);
            thr_sc = tg_sc[K - 1u];
            thr_id = tg_id[K - 1u];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const uint rem_cnt = atomic_load_explicit(&tg_cand_cnt, memory_order_relaxed);
    if (rem_cnt > 0u) {
        hm_bitonic_merge_top512(tg_sc, tg_id, rem_cnt, tid);
    }

    for (uint i = tid; i < K; i += 256u) {
        out_row[i] = int(tg_id[i]);
    }
    if (a.append_tail != 0u && tid == 0u) {
        const bool has_tail = ((q_pos + 1u) != complete_groups * a.compress_ratio);
        out_row[K] = has_tail ? int(complete_groups) : -1;
    }
}

// ============================================================================
// 6. QSA GQA-8 Sparse / Full Causal Attention (BF16 KV, FP32 Online Softmax) + Sigmoid Gate
//    - 16 Q heads, 2 KV heads (GQA ratio 8), head_dim = 256, scale = 1/16
//    - 1 TG (256 threads = 8 simdgroups) owns 1 KV head & ALL 8 Q heads in its GQA group!
//      -> 8x DRAM/L2 reduction on K & V; 4 KiB TG-SRAM (4-token block tile); 100% coalesced uint4!
//    - Supports both direct 1-pass (hm_qsa_attn_bf16_gated) AND Split-K for low-M decode
//      (hm_qsa_attn_bf16_splitk + hm_qsa_attn_splitk_reduce_gated).
// ============================================================================
struct QsaAttnArgs {
    uint M;
    uint num_q_heads;    // 16
    uint num_kv_heads;   // 2
    uint head_dim;       // 256
    uint compress_ratio; // 4
    uint group_budget;   // 512
    uint use_topk;       // 1: use topk_blocks when complete_groups > group_budget, 0: always full causal
    uint num_splits;     // 1 for direct, >1 for Split-K
    float scale;         // 1.0 / sqrt(256) = 0.0625
    uint _pad;
};

// Direct 1-pass GQA-8 attention + sigmoid(gate) -> attn_out [M, 4096] BF16
// Grid: (num_kv_heads = 2, M, 1), TG: (256, 1, 1)
kernel void hm_qsa_attn_bf16_gated(
    const device bfloat* Q [[buffer(0)]],          // [M, 16, 256]
    const device bfloat* Gate [[buffer(1)]],       // [M, 16, 256]
    const device bfloat* K_cache [[buffer(2)]],    // [max_seq, 2, 256]
    const device bfloat* V_cache [[buffer(3)]],    // [max_seq, 2, 256]
    const device int* topk_blocks [[buffer(4)]],   // [M, group_budget]
    const device int* kv_positions [[buffer(5)]],  // [M]
    device bfloat* attn_out [[buffer(6)]],         // [M, 16, 256]
    constant QsaAttnArgs& a [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint hk = tgid.x;
    const uint m = tgid.y;
    if (hk >= a.num_kv_heads || m >= a.M) return;

    const uint gqa = a.num_q_heads / a.num_kv_heads; // 8
    const bool active_sg = (sgid < gqa);
    const uint hq = hk * gqa + sgid;

    const uint q_pos = uint(kv_positions[m]);
    const uint cr = a.compress_ratio; // 4
    const uint complete_groups = (q_pos + 1u) / cr;
    const uint tail_start = complete_groups * cr;
    const uint tail_len = (q_pos + 1u) - tail_start; // 0..3
    const bool is_sparse = (a.use_topk != 0u) && (complete_groups > a.group_budget);
    const uint n_blocks = is_sparse ? a.group_budget : complete_groups;
    const uint total_units = n_blocks + ((tail_len > 0u) ? 1u : 0u);

    const device uint4* Q_u4 = (const device uint4*)Q;
    const device uint4* G_u4 = (const device uint4*)Gate;
    const device uint4* K_u4 = (const device uint4*)K_cache;
    const device uint4* V_u4 = (const device uint4*)V_cache;
    device uint4* O_u4 = (device uint4*)attn_out;

    // Load Q[m, hq] into SSA float4 registers (8 dims/lane x 32 lanes = 256 dims, zero stack alloca!)
    float4 q0 = float4(0.0f), q1 = float4(0.0f);
    float4 o0 = float4(0.0f), o1 = float4(0.0f);
    if (active_sg) {
        const ulong q_off = (ulong(m) * ulong(a.num_q_heads) + ulong(hq)) * 32ul + ulong(lane);
        const HmFloat8 qv = hm_unpack_u4_bf16_8(Q_u4[q_off]);
        q0 = qv.lo;
        q1 = qv.hi;
    }

    float m_i = -INFINITY;
    float l_i = 0.0f;

    // Shared 4-token KV tile (2 KiB K + 2 KiB V = 4 KiB total TG-SRAM!)
    threadgroup uint4 k_smem_u4[4 * 32];
    threadgroup uint4 v_smem_u4[4 * 32];

    const device int* topk_row = topk_blocks + ulong(m) * ulong(a.group_budget);

    for (uint u = 0u; u < total_units; ++u) {
        uint tok_base = 0u;
        uint valid_cnt = 0u;
        if (u < n_blocks) {
            const int blk = is_sparse ? topk_row[u] : int(u);
            if (blk < 0) continue;
            tok_base = uint(blk) * cr;
            valid_cnt = cr;
        } else {
            tok_base = tail_start;
            valid_cnt = tail_len;
        }

        // Cooperative 100% coalesced uint4 load: tid 0..127 load K, tid 128..255 load V
        if (tid < 128u) {
            const uint j = tid >> 5u;
            const uint vec = tid & 31u;
            if (j < valid_cnt) {
                const ulong tok = ulong(tok_base + j);
                k_smem_u4[j * 32u + vec] = K_u4[(tok * ulong(a.num_kv_heads) + ulong(hk)) * 32ul + ulong(vec)];
            }
        } else {
            const uint j = (tid - 128u) >> 5u;
            const uint vec = tid & 31u;
            if (j < valid_cnt) {
                const ulong tok = ulong(tok_base + j);
                v_smem_u4[j * 32u + vec] = V_u4[(tok * ulong(a.num_kv_heads) + ulong(hk)) * 32ul + ulong(vec)];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active_sg) {
            for (uint j = 0u; j < valid_cnt; ++j) {
                const HmFloat8 kv = hm_unpack_u4_bf16_8(k_smem_u4[j * 32u + lane]);
                float partial = fma(q0.x, kv.lo.x, 0.0f);
                partial = fma(q0.y, kv.lo.y, partial);
                partial = fma(q0.z, kv.lo.z, partial);
                partial = fma(q0.w, kv.lo.w, partial);
                partial = fma(q1.x, kv.hi.x, partial);
                partial = fma(q1.y, kv.hi.y, partial);
                partial = fma(q1.z, kv.hi.z, partial);
                partial = fma(q1.w, kv.hi.w, partial);
                const float score = simd_sum(partial) * a.scale;

                const float m_new = max(m_i, score);
                const float alpha = (l_i > 0.0f) ? exp(m_i - m_new) : 0.0f;
                const float p = exp(score - m_new);
                l_i = fma(l_i, alpha, p);
                m_i = m_new;

                const HmFloat8 vv = hm_unpack_u4_bf16_8(v_smem_u4[j * 32u + lane]);
                o0 = fma(o0, float4(alpha), p * vv.lo);
                o1 = fma(o1, float4(alpha), p * vv.hi);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (active_sg) {
        const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        const ulong off = (ulong(m) * ulong(a.num_q_heads) + ulong(hq)) * 32ul + ulong(lane);
        const HmFloat8 gv = hm_unpack_u4_bf16_8(G_u4[off]);
        const float4 o0_n = o0 * inv_l;
        const float4 o1_n = o1 * inv_l;
        // Exact Qwen4 cast order: bf16(attn_out) * sigmoid(gate) -> bf16
        const float4 out0 = float4(
            float(bfloat(o0_n.x)) * hm_e4_sigmoid(gv.lo.x),
            float(bfloat(o0_n.y)) * hm_e4_sigmoid(gv.lo.y),
            float(bfloat(o0_n.z)) * hm_e4_sigmoid(gv.lo.z),
            float(bfloat(o0_n.w)) * hm_e4_sigmoid(gv.lo.w)
        );
        const float4 out1 = float4(
            float(bfloat(o1_n.x)) * hm_e4_sigmoid(gv.hi.x),
            float(bfloat(o1_n.y)) * hm_e4_sigmoid(gv.hi.y),
            float(bfloat(o1_n.z)) * hm_e4_sigmoid(gv.hi.z),
            float(bfloat(o1_n.w)) * hm_e4_sigmoid(gv.hi.w)
        );
        O_u4[off] = hm_pack_u4_bf16_8(out0, out1);
    }
}

// Split-K Pass 1 for low-M decode (saturates all 40 M5 Max cores even at M=1!)
// Grid: (num_splits, num_kv_heads = 2, M), TG: (256, 1, 1)
kernel void hm_qsa_attn_bf16_splitk(
    const device bfloat* Q [[buffer(0)]],          // [M, 16, 256]
    const device bfloat* K_cache [[buffer(1)]],    // [max_seq, 2, 256]
    const device bfloat* V_cache [[buffer(2)]],    // [max_seq, 2, 256]
    const device int* topk_blocks [[buffer(3)]],   // [M, group_budget]
    const device int* kv_positions [[buffer(4)]],  // [M]
    device float* partial_o [[buffer(5)]],         // [num_splits, M, 16, 256] float
    device float2* partial_ml [[buffer(6)]],       // [num_splits, M, 16] float2 (m_i, l_i)
    constant QsaAttnArgs& a [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint split_id = tgid.x;
    const uint hk = tgid.y;
    const uint m = tgid.z;
    if (split_id >= a.num_splits || hk >= a.num_kv_heads || m >= a.M) return;

    const uint gqa = a.num_q_heads / a.num_kv_heads;
    const bool active_sg = (sgid < gqa);
    const uint hq = hk * gqa + sgid;

    const uint q_pos = uint(kv_positions[m]);
    const uint cr = a.compress_ratio;
    const uint complete_groups = (q_pos + 1u) / cr;
    const uint tail_start = complete_groups * cr;
    const uint tail_len = (q_pos + 1u) - tail_start;
    const bool is_sparse = (a.use_topk != 0u) && (complete_groups > a.group_budget);
    const uint n_blocks = is_sparse ? a.group_budget : complete_groups;
    const uint total_units = n_blocks + ((tail_len > 0u) ? 1u : 0u);

    const uint u_start = (total_units * split_id) / a.num_splits;
    const uint u_end   = (total_units * (split_id + 1u)) / a.num_splits;

    float4 q0 = float4(0.0f), q1 = float4(0.0f);
    float4 o0 = float4(0.0f), o1 = float4(0.0f);

    float m_i = -INFINITY;
    float l_i = 0.0f;

    if (u_start < u_end) {
        const device uint4* Q_u4 = (const device uint4*)Q;
        const device uint4* K_u4 = (const device uint4*)K_cache;
        const device uint4* V_u4 = (const device uint4*)V_cache;

        if (active_sg) {
            const ulong q_off = (ulong(m) * ulong(a.num_q_heads) + ulong(hq)) * 32ul + ulong(lane);
            const HmFloat8 qv = hm_unpack_u4_bf16_8(Q_u4[q_off]);
            q0 = qv.lo;
            q1 = qv.hi;
        }

        threadgroup uint4 k_smem_u4[4 * 32];
        threadgroup uint4 v_smem_u4[4 * 32];
        const device int* topk_row = topk_blocks + ulong(m) * ulong(a.group_budget);

        for (uint u = u_start; u < u_end; ++u) {
            uint tok_base = 0u;
            uint valid_cnt = 0u;
            if (u < n_blocks) {
                const int blk = is_sparse ? topk_row[u] : int(u);
                if (blk < 0) continue;
                tok_base = uint(blk) * cr;
                valid_cnt = cr;
            } else {
                tok_base = tail_start;
                valid_cnt = tail_len;
            }

            if (tid < 128u) {
                const uint j = tid >> 5u;
                const uint vec = tid & 31u;
                if (j < valid_cnt) {
                    const ulong tok = ulong(tok_base + j);
                    k_smem_u4[j * 32u + vec] = K_u4[(tok * ulong(a.num_kv_heads) + ulong(hk)) * 32ul + ulong(vec)];
                }
            } else {
                const uint j = (tid - 128u) >> 5u;
                const uint vec = tid & 31u;
                if (j < valid_cnt) {
                    const ulong tok = ulong(tok_base + j);
                    v_smem_u4[j * 32u + vec] = V_u4[(tok * ulong(a.num_kv_heads) + ulong(hk)) * 32ul + ulong(vec)];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (active_sg) {
                for (uint j = 0u; j < valid_cnt; ++j) {
                    const HmFloat8 kv = hm_unpack_u4_bf16_8(k_smem_u4[j * 32u + lane]);
                    float partial = fma(q0.x, kv.lo.x, 0.0f);
                    partial = fma(q0.y, kv.lo.y, partial);
                    partial = fma(q0.z, kv.lo.z, partial);
                    partial = fma(q0.w, kv.lo.w, partial);
                    partial = fma(q1.x, kv.hi.x, partial);
                    partial = fma(q1.y, kv.hi.y, partial);
                    partial = fma(q1.z, kv.hi.z, partial);
                    partial = fma(q1.w, kv.hi.w, partial);
                    const float score = simd_sum(partial) * a.scale;

                    const float m_new = max(m_i, score);
                    const float alpha = (l_i > 0.0f) ? exp(m_i - m_new) : 0.0f;
                    const float p = exp(score - m_new);
                    l_i = fma(l_i, alpha, p);
                    m_i = m_new;

                    const HmFloat8 vv = hm_unpack_u4_bf16_8(v_smem_u4[j * 32u + lane]);
                    o0 = fma(o0, float4(alpha), p * vv.lo);
                    o1 = fma(o1, float4(alpha), p * vv.hi);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (active_sg) {
        const ulong ml_idx = (ulong(split_id) * ulong(a.M) + ulong(m)) * ulong(a.num_q_heads) + ulong(hq);
        if (lane == 0u) {
            partial_ml[ml_idx] = float2(m_i, l_i);
        }
        device float* o_dst = partial_o + ml_idx * 256ul + ulong(lane) * 8ul;
        if ((uintptr_t(partial_o) & 15ul) == 0ul) {
            device float4* o_dst4 = (device float4*)o_dst;
            o_dst4[0] = o0;
            o_dst4[1] = o1;
        } else {
            o_dst[0] = o0.x; o_dst[1] = o0.y; o_dst[2] = o0.z; o_dst[3] = o0.w;
            o_dst[4] = o1.x; o_dst[5] = o1.y; o_dst[6] = o1.z; o_dst[7] = o1.w;
        }
    }
}

// Split-K Pass 2: Exact LSE reduction across splits + sigmoid(gate) -> attn_out [M, 4096] BF16
// Grid: (num_q_heads = 16, M, 1), TG: (256, 1, 1) (1 thread per head_dim!)
kernel void hm_qsa_attn_splitk_reduce_gated(
    const device float* partial_o [[buffer(0)]],   // [num_splits, M, 16, 256]
    const device float2* partial_ml [[buffer(1)]], // [num_splits, M, 16]
    const device bfloat* Gate [[buffer(2)]],       // [M, 16, 256]
    device bfloat* attn_out [[buffer(3)]],         // [M, 16, 256]
    constant QsaAttnArgs& a [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint hq = tgid.x;
    const uint m = tgid.y;
    if (hq >= a.num_q_heads || m >= a.M || tid >= a.head_dim) return;

    const ulong stride_split = ulong(a.M) * ulong(a.num_q_heads);
    const ulong mh = ulong(m) * ulong(a.num_q_heads) + ulong(hq);

    float m_max = -INFINITY;
    for (uint s = 0u; s < a.num_splits; ++s) {
        const float2 ml = partial_ml[ulong(s) * stride_split + mh];
        if (ml.y > 0.0f) m_max = max(m_max, ml.x);
    }

    float l_tot = 0.0f;
    float o_tot = 0.0f;
    for (uint s = 0u; s < a.num_splits; ++s) {
        const ulong idx = ulong(s) * stride_split + mh;
        const float2 ml = partial_ml[idx];
        if (ml.y > 0.0f) {
            const float w = exp(ml.x - m_max);
            l_tot = fma(w, ml.y, l_tot);
            o_tot = fma(w, partial_o[idx * ulong(a.head_dim) + ulong(tid)], o_tot);
        }
    }

    const float o_bf = float(bfloat((l_tot > 0.0f) ? (o_tot / l_tot) : 0.0f));
    const ulong out_off = mh * ulong(a.head_dim) + ulong(tid);
    attn_out[out_off] = bfloat(o_bf * hm_e4_sigmoid(float(Gate[out_off])));
}

// ============================================================================
// 7. Fast GPU Argmax over [M, vocab_size] FP32 Logits (deterministic lower-idx tie-break)
//    Grid: (M, 1, 1), TG: (512, 1, 1) (16 simdgroups, float4 vectorized)
// ============================================================================
struct ArgmaxArgs {
    uint M;
    uint vocab_size; // 248320
    uint write_vals; // 0 or 1
    uint _pad;
};

kernel void hm_argmax_f32(
    const device float* logits [[buffer(0)]], // [M, vocab_size]
    device int* out_ids [[buffer(1)]],        // [M]
    device float* out_vals [[buffer(2)]],     // [M] (written if write_vals != 0)
    constant ArgmaxArgs& a [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint m = tgid;
    if (m >= a.M) return;

    const device float* row = logits + ulong(m) * ulong(a.vocab_size);
    float best_v = -INFINITY;
    uint  best_i = 0xFFFFFFFFu;

    if ((uintptr_t(row) & 15ul) == 0ul) {
        const uint vec_end = a.vocab_size >> 2u;
        const device float4* row4 = (const device float4*)row;
        for (uint vi = tid; vi < vec_end; vi += 512u) {
            const float4 v4 = row4[vi];
            const uint base = vi << 2u;
            if (v4.x > best_v || (v4.x == best_v && base < best_i)) { best_v = v4.x; best_i = base; }
            if (v4.y > best_v || (v4.y == best_v && (base + 1u) < best_i)) { best_v = v4.y; best_i = base + 1u; }
            if (v4.z > best_v || (v4.z == best_v && (base + 2u) < best_i)) { best_v = v4.z; best_i = base + 2u; }
            if (v4.w > best_v || (v4.w == best_v && (base + 3u) < best_i)) { best_v = v4.w; best_i = base + 3u; }
        }
        // Tail elements (if vocab_size not divisible by 4)
        const uint tail_start = vec_end << 2u;
        for (uint i = tail_start + tid; i < a.vocab_size; i += 512u) {
            const float v = row[i];
            if (v > best_v || (v == best_v && i < best_i)) {
                best_v = v;
                best_i = i;
            }
        }
    } else {
        for (uint i = tid; i < a.vocab_size; i += 512u) {
            const float v = row[i];
            if (v > best_v || (v == best_v && i < best_i)) {
                best_v = v;
                best_i = i;
            }
        }
    }

    // Simdgroup butterfly argmax reduction
    #pragma unroll
    for (uint off = 16u; off >= 1u; off >>= 1u) {
        const float ov = simd_shuffle_xor(best_v, off);
        const uint  oi = simd_shuffle_xor(best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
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
            const float ov = simd_shuffle_xor(v, off);
            const uint  oi = simd_shuffle_xor(i, off);
            if (ov > v || (ov == v && oi < i)) {
                v = ov;
                i = oi;
            }
        }
        if (lane == 0u) {
            out_ids[m] = (i == 0xFFFFFFFFu) ? 0 : int(i);
            if (a.write_vals != 0u) out_vals[m] = v;
        }
    }
}

// Mapped GPU argmax for vocab-pruned draft lm_head: finds argmax over [M, active_vocab]
// and immediately translates shortlist index -> original Qwen4 vocab_id via vocab_map[best_i]!
kernel void hm_argmax_mapped_f32(
    const device float* logits [[buffer(0)]],   // [M, vocab_size]
    const device int* vocab_map [[buffer(1)]],  // [vocab_size] -> original vocab ID
    device int* out_ids [[buffer(2)]],          // [M] original vocab IDs
    device float* out_vals [[buffer(3)]],       // [M] (written if write_vals != 0)
    constant ArgmaxArgs& a [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint m = tgid;
    if (m >= a.M) return;

    const device float* row = logits + ulong(m) * ulong(a.vocab_size);
    float best_v = -INFINITY;
    uint  best_i = 0xFFFFFFFFu;

    if ((uintptr_t(row) & 15ul) == 0ul) {
        const uint vec_end = a.vocab_size >> 2u;
        const device float4* row4 = (const device float4*)row;
        for (uint vi = tid; vi < vec_end; vi += 512u) {
            const float4 v4 = row4[vi];
            const uint base = vi << 2u;
            if (v4.x > best_v || (v4.x == best_v && base < best_i)) { best_v = v4.x; best_i = base; }
            if (v4.y > best_v || (v4.y == best_v && (base + 1u) < best_i)) { best_v = v4.y; best_i = base + 1u; }
            if (v4.z > best_v || (v4.z == best_v && (base + 2u) < best_i)) { best_v = v4.z; best_i = base + 2u; }
            if (v4.w > best_v || (v4.w == best_v && (base + 3u) < best_i)) { best_v = v4.w; best_i = base + 3u; }
        }
        const uint tail_start = vec_end << 2u;
        for (uint i = tail_start + tid; i < a.vocab_size; i += 512u) {
            const float v = row[i];
            if (v > best_v || (v == best_v && i < best_i)) {
                best_v = v;
                best_i = i;
            }
        }
    } else {
        for (uint i = tid; i < a.vocab_size; i += 512u) {
            const float v = row[i];
            if (v > best_v || (v == best_v && i < best_i)) {
                best_v = v;
                best_i = i;
            }
        }
    }

    #pragma unroll
    for (uint off = 16u; off >= 1u; off >>= 1u) {
        const float ov = simd_shuffle_xor(best_v, off);
        const uint  oi = simd_shuffle_xor(best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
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
            const float ov = simd_shuffle_xor(v, off);
            const uint  oi = simd_shuffle_xor(i, off);
            if (ov > v || (ov == v && oi < i)) {
                v = ov;
                i = oi;
            }
        }
        if (lane == 0u) {
            out_ids[m] = (i == 0xFFFFFFFFu) ? 0 : vocab_map[i];
            if (a.write_vals != 0u) out_vals[m] = v;
        }
    }
}

struct ScatterShortlistArgs {
    uint M;
    uint active_vocab;
    uint full_vocab;
    uint _pad;
};

// Fill [M * full_vocab] FP32 logits with -INFINITY using coalesced float4 stores.
kernel void hm_fill_neg_inf_f32(
    device float* dst [[buffer(0)]],
    constant uint& total_elems [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    const uint base = gid * 4u;
    if (base + 3u < total_elems) {
        ((device float4*)dst)[gid] = float4(-INFINITY);
    } else {
        for (uint i = base; i < total_elems; ++i) {
            dst[i] = -INFINITY;
        }
    }
}

// Scatter [M, active_vocab] shortlist logits into [M, full_vocab] via vocab_map[0..active_vocab-1].
// Grid: ((active_vocab + 255) / 256, M, 1), TG: (256, 1, 1).
kernel void hm_scatter_shortlist_logits_f32(
    const device float* src [[buffer(0)]],
    const device int* vocab_map [[buffer(1)]],
    device float* dst [[buffer(2)]],
    constant ScatterShortlistArgs& a [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint idx = gid.x;
    const uint m = gid.y;
    if (idx >= a.active_vocab || m >= a.M) return;
    const int orig_id = vocab_map[idx];
    if (orig_id >= 0 && uint(orig_id) < a.full_vocab) {
        dst[ulong(m) * ulong(a.full_vocab) + ulong(orig_id)] =
            src[ulong(m) * ulong(a.active_vocab) + ulong(idx)];
    }
}

// ============================================================================
// 8. Exact GPU Top-K Extraction + Optional Fused Stochastic Sampling (K <= 64)
//    Theorem: Let T be the K-th largest of the 512 disjoint per-thread maxima.
//    Then the true K-th largest element in the entire row is guaranteed >= T!
//    - Pass 1: 1 pure coalesced float4 scan (ZERO atomics!) -> 512 maxima -> bitonic sort -> T.
//    - Pass 2: 1 pure coalesced float4 scan -> atomic-collect only elements >= T (~21..70 hits!).
//    - Step 3: Exact bitonic sort (val desc, orig_id asc) -> emit top-K (raw logits or softmax+top_p+sample).
//    - Overflow (>1024 ties at T): selects exact ranks with deterministic orig_id tie-break;
//      do_sample==0 writes out_keep[m]=0 (CPU fallback) plus exact argmax in out_sampled_ids[m];
//      do_sample==1 computes the exact top-K distribution and sampled token.
//    Grid: (M, 1, 1), TG: (512, 1, 1). TG SRAM: 8.2 KB.
// ============================================================================
struct RowSamplingParams {
    float inv_temp;
    float top_p;
    uint top_k;
    uint _pad;
};

struct TopKSampleArgs {
    uint M;
    uint vocab_size;
    uint row_stride;
    uint out_stride;     // <= 64 (typically 64)
    uint top_k;          // uniform top_k in [1, 64] when per_row_params == 0
    uint use_vocab_map;  // 1 if vocab_map translates idx -> orig_id
    uint do_sample;      // 0 = raw sorted top-k (vals, ids) + argmax; 1 = softmax + top_p + sample
    uint per_row_params; // 1 = read (inv_temp, top_p, top_k) from row_params[m]
    float inv_temp;
    float top_p;
    uint _pad0;
    uint _pad1;
};

inline bool hm_topk_better(float av, int ai, float bv, int bi) {
    return (av > bv) || (av == bv && ai < bi);
}

inline void hm_topk_push_cand(
    float v,
    uint idx,
    float thresh,
    bool finite_only,
    uint use_vocab_map,
    const device int* vocab_map,
    threadgroup atomic_uint* tg_count,
    threadgroup float* tg_cval,
    threadgroup int* tg_cid
) {
    const bool keep = finite_only ? isfinite(v) : (v >= thresh);
    if (keep) {
        const uint slot = atomic_fetch_add_explicit(tg_count, 1u, memory_order_relaxed);
        if (slot < 1024u) {
            tg_cval[slot] = v;
            tg_cid[slot] = (use_vocab_map != 0u) ? vocab_map[idx] : int(idx);
        }
    }
}

kernel void hm_topk_sample_f32(
    const device float* logits [[buffer(0)]],             // [M, row_stride]
    const device int* vocab_map [[buffer(1)]],            // [vocab_size] (used if use_vocab_map != 0)
    const device float* rand_u [[buffer(2)]],             // [M] uniform [0, 1) (used if do_sample != 0)
    const device RowSamplingParams* row_params [[buffer(3)]], // [M] (used if per_row_params != 0)
    device int* out_ids [[buffer(4)]],                    // [M, out_stride] orig vocab IDs
    device float* out_vals [[buffer(5)]],                 // [M, out_stride] raw logits (do_sample==0) or probs (do_sample==1)
    device uint* out_keep [[buffer(6)]],                  // [M] count written (0 = overflow/fallback when do_sample==0)
    device int* out_sampled_ids [[buffer(7)]],            // [M] argmax (do_sample==0) or sampled token (do_sample==1)
    constant TopKSampleArgs& a [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint m = tgid;
    if (m >= a.M || a.vocab_size == 0u) return;

    const uint raw_k = (a.per_row_params != 0u) ? row_params[m].top_k : a.top_k;
    const uint eff_k_top = min(min(raw_k, a.out_stride), min(64u, a.vocab_size));
    const float inv_temp = (a.per_row_params != 0u) ? row_params[m].inv_temp : a.inv_temp;
    const float top_p = (a.per_row_params != 0u) ? row_params[m].top_p : a.top_p;

    if (eff_k_top == 0u) {
        if (tid == 0u) {
            out_keep[m] = 0u;
            out_sampled_ids[m] = (a.use_vocab_map != 0u) ? vocab_map[0] : 0;
        }
        return;
    }

    const device float* row = logits + ulong(m) * ulong(a.row_stride);
    const bool aligned4 = ((uintptr_t(row) & 15ul) == 0ul);

    threadgroup float tg_cval[1024];
    threadgroup int   tg_cid[1024];
    threadgroup atomic_uint tg_count;

    // Pass 1: Pure coalesced float4 scan for per-thread maximum (ZERO atomics!)
    float t_max = -INFINITY;
    if (aligned4) {
        const uint vec_end = a.vocab_size >> 2u;
        const device float4* row4 = (const device float4*)row;
        for (uint vi = tid; vi < vec_end; vi += 512u) {
            const float4 v4 = row4[vi];
            const float x0 = isnan(v4.x) ? -INFINITY : v4.x;
            const float x1 = isnan(v4.y) ? -INFINITY : v4.y;
            const float x2 = isnan(v4.z) ? -INFINITY : v4.z;
            const float x3 = isnan(v4.w) ? -INFINITY : v4.w;
            t_max = max(t_max, max(max(x0, x1), max(x2, x3)));
        }
        const uint tail_start = vec_end << 2u;
        for (uint i = tail_start + tid; i < a.vocab_size; i += 512u) {
            const float r = row[i];
            const float v = isnan(r) ? -INFINITY : r;
            t_max = max(t_max, v);
        }
    } else {
        for (uint i = tid; i < a.vocab_size; i += 512u) {
            const float r = row[i];
            const float v = isnan(r) ? -INFINITY : r;
            t_max = max(t_max, v);
        }
    }

    if (tid == 0u) atomic_store_explicit(&tg_count, 0u, memory_order_relaxed);

    // Keep each lane's maximum in a register. Only the ten compare-exchange
    // steps spanning SIMD groups need SRAM. Alternate halves so no thread
    // overwrites a value a slower SIMD group is still reading.
    uint bank = 0u;
    #pragma unroll
    for (uint k = 2u; k <= 512u; k <<= 1u) {
        #pragma unroll
        for (uint j = k >> 1u; j > 0u; j >>= 1u) {
            float peer;
            if (j < 32u) {
                peer = simd_shuffle_xor(t_max, ushort(j));
            } else {
                tg_cval[bank + tid] = t_max;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                peer = tg_cval[bank + (tid ^ j)];
                bank ^= 512u;
            }
            const bool high = ((tid & k) == 0u) == ((tid & j) == 0u);
            t_max = high ? max(t_max, peer) : min(t_max, peer);
        }
    }
    if (tid < 64u) tg_cval[bank + tid] = t_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float row_max = tg_cval[bank];
    const float thresh = tg_cval[bank + eff_k_top - 1u];
    const bool finite_only = !isfinite(thresh);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Degenerate row where every logit is -inf/NaN
    if (!isfinite(row_max)) {
        if (tid == 0u) {
            if (a.do_sample == 0u) {
                out_keep[m] = 0u; // exact CPU fallback
                out_sampled_ids[m] = (a.use_vocab_map != 0u) ? vocab_map[0] : 0;
            } else {
                const int id0 = (a.use_vocab_map != 0u) ? vocab_map[0] : 0;
                out_ids[ulong(m) * ulong(a.out_stride)] = id0;
                out_vals[ulong(m) * ulong(a.out_stride)] = 1.0f;
                out_keep[m] = 1u;
                out_sampled_ids[m] = id0;
            }
        }
        return;
    }

    // Pass 2: Coalesced float4 scan collecting ONLY candidates >= thresh (~21..70 elements total!)
    if (aligned4) {
        const uint vec_end = a.vocab_size >> 2u;
        const device float4* row4 = (const device float4*)row;
        for (uint vi = tid; vi < vec_end; vi += 512u) {
            const float4 v4 = row4[vi];
            const float x0 = isnan(v4.x) ? -INFINITY : v4.x;
            const float x1 = isnan(v4.y) ? -INFINITY : v4.y;
            const float x2 = isnan(v4.z) ? -INFINITY : v4.z;
            const float x3 = isnan(v4.w) ? -INFINITY : v4.w;
            const float vmax = max(max(x0, x1), max(x2, x3));
            if (finite_only ? isfinite(vmax) : (vmax >= thresh)) {
                const uint base = vi << 2u;
                hm_topk_push_cand(x0, base + 0u, thresh, finite_only, a.use_vocab_map, vocab_map, &tg_count, tg_cval, tg_cid);
                hm_topk_push_cand(x1, base + 1u, thresh, finite_only, a.use_vocab_map, vocab_map, &tg_count, tg_cval, tg_cid);
                hm_topk_push_cand(x2, base + 2u, thresh, finite_only, a.use_vocab_map, vocab_map, &tg_count, tg_cval, tg_cid);
                hm_topk_push_cand(x3, base + 3u, thresh, finite_only, a.use_vocab_map, vocab_map, &tg_count, tg_cval, tg_cid);
            }
        }
        const uint tail_start = vec_end << 2u;
        for (uint i = tail_start + tid; i < a.vocab_size; i += 512u) {
            const float r = row[i];
            const float v = isnan(r) ? -INFINITY : r;
            hm_topk_push_cand(v, i, thresh, finite_only, a.use_vocab_map, vocab_map, &tg_count, tg_cval, tg_cid);
        }
    } else {
        for (uint i = tid; i < a.vocab_size; i += 512u) {
            const float r = row[i];
            const float v = isnan(r) ? -INFINITY : r;
            hm_topk_push_cand(v, i, thresh, finite_only, a.use_vocab_map, vocab_map, &tg_count, tg_cval, tg_cid);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint n_cand = atomic_load_explicit(&tg_count, memory_order_relaxed);
    if (n_cand == 0u) {
        if (tid == 0u) {
            out_keep[m] = 0u;
            out_sampled_ids[m] = (a.use_vocab_map != 0u) ? vocab_map[0] : 0;
        }
        return;
    }

    // Atomic insertion order is arbitrary. With more candidates than SRAM
    // slots, truncation can lose even the unique maximum. The extraction
    // API signals CPU fallback, but still needs a correct greedy ID for
    // mixed batches. Draft sampling must produce the whole distribution.
    const bool overflow = n_cand > 1024u;
    if (overflow) {
        const uint lane = tid & 31u;
        const uint sg = tid >> 5u;
        const uint ranks = a.do_sample != 0u ? eff_k_top : 1u;
        float prev = INFINITY;
        int prev_id = -1;
        for (uint r = 0u; r < ranks; ++r) {
            float best = -INFINITY;
            int id = 0x7FFFFFFF;
            for (uint i = tid; i < a.vocab_size; i += 512u) {
                const float v = row[i];
                if (!isfinite(v) || v < best || v > prev) continue;
                const int orig = a.use_vocab_map != 0u ? vocab_map[i] : int(i);
                if (v == prev && orig <= prev_id) continue;
                if (hm_topk_better(v, orig, best, id)) {
                    best = v;
                    id = orig;
                }
            }
            const float win = simd_max(best);
            const int win_id = simd_min(best == win ? id : 0x7FFFFFFF);
            if (lane == 0u) {
                tg_cval[64u + sg] = win;
                tg_cid[64u + sg] = win_id;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            best = lane < 16u ? tg_cval[64u + lane] : -INFINITY;
            prev = simd_max(best);
            prev_id = simd_min(lane < 16u && best == prev ? tg_cid[64u + lane] : 0x7FFFFFFF);
            if (tid == 0u) {
                tg_cval[r] = prev;
                tg_cid[r] = prev_id;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (a.do_sample == 0u) {
            if (tid == 0u) {
                out_keep[m] = 0u;
                out_sampled_ids[m] = tg_cid[0];
            }
            return;
        }
        n_cand = ranks;
    }

    // Step 3: Exact parallel bitonic sort of n_cand candidates (val desc, orig_id asc)
    uint sort_n = 2u;
    while (sort_n < n_cand) sort_n <<= 1u;

    if (overflow) {
        // Already selected in rank order.
    } else if (sort_n <= 32u) {
        // A typical K=20 candidate set fits in one SIMD group.
        if (tid < 32u) {
            float v = tid < n_cand ? tg_cval[tid] : -INFINITY;
            int id = tid < n_cand ? tg_cid[tid] : 0x7FFFFFFF;
            #pragma unroll
            for (uint k = 2u; k <= 32u; k <<= 1u) {
                #pragma unroll
                for (uint j = k >> 1u; j > 0u; j >>= 1u) {
                    const float ov = simd_shuffle_xor(v, ushort(j));
                    const int oid = simd_shuffle_xor(id, ushort(j));
                    const bool high = ((tid & k) == 0u) == ((tid & j) == 0u);
                    if (hm_topk_better(ov, oid, v, id) == high) {
                        v = ov;
                        id = oid;
                    }
                }
            }
            tg_cval[tid] = v;
            tg_cid[tid] = id;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else if (sort_n <= 512u) {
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
                        const bool b_better = hm_topk_better(bv, bi, av, ai);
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
        // sort_n == 1024 (2 elements per thread, race-free across all stages)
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
                        const bool b_better = hm_topk_better(bv, bi, av, ai);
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

    const uint keep_k = min(n_cand, eff_k_top);
    const ulong out_base = ulong(m) * ulong(a.out_stride);

    if (a.do_sample == 0u) {
        if (tid < keep_k) {
            out_ids[out_base + tid] = tg_cid[tid];
            out_vals[out_base + tid] = tg_cval[tid];
        }
        if (tid == 0u) {
            out_keep[m] = keep_k;
            out_sampled_ids[m] = tg_cid[0];
        }
        return;
    }

    // Step 4 (do_sample == 1): Exact softmax + top_p + categorical draw using rand_u[m]
    if (tid == 0u) {
        const float max_l = tg_cval[0];
        float probs[64];
        float sum = 0.0f;
        if (isfinite(max_l)) {
            for (uint i = 0u; i < keep_k; ++i) {
                const float v = tg_cval[i];
                const float pr = isfinite(v) ? exp((v - max_l) * inv_temp) : 0.0f;
                probs[i] = pr;
                sum += pr;
            }
        } else {
            for (uint i = 0u; i < keep_k; ++i) probs[i] = 0.0f;
        }
        if (sum > 0.0f && isfinite(sum)) {
            const float inv_sum = 1.0f / sum;
            for (uint i = 0u; i < keep_k; ++i) probs[i] *= inv_sum;
        } else {
            const float unif = 1.0f / float(keep_k);
            for (uint i = 0u; i < keep_k; ++i) probs[i] = unif;
        }

        uint keep = keep_k;
        if (top_p > 0.0f && top_p < 1.0f) {
            float cum = 0.0f;
            for (uint i = 0u; i < keep_k; ++i) {
                cum += probs[i];
                if (cum >= top_p) {
                    keep = i + 1u;
                    break;
                }
            }
        }

        float kept_sum = 0.0f;
        for (uint i = 0u; i < keep; ++i) kept_sum += probs[i];
        const bool valid_kept = (kept_sum > 0.0f && isfinite(kept_sum));
        const float inv_kept = valid_kept ? (1.0f / kept_sum) : (1.0f / float(keep));

        const float r = rand_u[m];
        float acc = 0.0f;
        int sampled = tg_cid[keep - 1u];
        bool picked = false;
        for (uint i = 0u; i < keep; ++i) {
            const float pr = valid_kept ? (probs[i] * inv_kept) : inv_kept;
            out_ids[out_base + i] = tg_cid[i];
            out_vals[out_base + i] = pr;
            acc += pr;
            if (!picked && r < acc) {
                sampled = tg_cid[i];
                picked = true;
            }
        }
        out_keep[m] = keep;
        out_sampled_ids[m] = sampled;
    }
}
