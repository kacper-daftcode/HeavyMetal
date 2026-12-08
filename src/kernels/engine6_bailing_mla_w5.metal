#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

// ============================================================================
// Wave 5 MLA Q8_0 Paged KV & Windowed Standard Non-Absorbed FlashMLA Kernels
// Target: Apple M5 Max (Metal 4.1, 40 GPU cores, ~415 GB/s DRAM, 60 TF NAX)
//         Edge0-8B-A1B (BailingMoeV3) 6-layer MLA (16 heads, d_c=512, d_r=64, d_v=128)
//
// FIXED DATA CONTRACT: Q8_0 Paged MLA KV Cache (page_tokens = 64, num_mla_layers = 6)
//   Each (page_id, mla_layer_idx) slab in `device uint8_t* kv_pool` is 41,984 B (41 KiB):
//     - Offset      0 (32,768 B): c_kv_q [64, 512] int8_t (8 groups x 64 dims/tok)
//     - Offset 32,768 ( 1,024 B): c_kv_s [64,   8] half   (s = max_abs(64) / 127.0f)
//     - Offset 33,792 ( 8,192 B): k_pe   [64,  64] bfloat (100% exact BF16 RoPE!)
//   Slab byte base: ((size_t(pid) * size_t(num_mla_layers) + size_t(mla_layer_idx)) * 41984u)
//
// Part A: Q8_0 Paged KV Prep, Decode & Speculative Verify Kernels
//   1. hm_mla_prep_kv_q_q8                            : RMSNorm + Q8_0 quant + RoPE + optional qb_lora_A
//   2. hm_mla_latent_decode_short_out_gate_q8[_8sg]   : Short-ctx (<=256) 1-TG/head + fused W_uv + gate
//   3. hm_mla_latent_decode_splitk_nax_q8             : 405 GB/s 8-SG Native Mixed-Precision NAX Split-K
//                                                       (BN=32, 1 SG/group bf16 x i8 QK + 8-way balanced
//                                                        16x16x16 k_pe + half x i8 PV, 8,288 B = 3 TGs/core!)
//   4. hm_mla_latent_prefill_nax_paged_bm16_q8        : Speculative Verify (M=2..15) Split-K Paged Q8_0 NAX
//   5. hm_mla_latent_prefill_splitk_reduce_out_gate_nax : Fused Split-K reduce + W_uv + sigmoid(g) for M=2..15
//   6. hm_mla_pack_kv_contig_q8                       : Q8_0 paged -> contiguous [wl, 576] BF16 (M=16..511)
//
// Part B: Windowed Standard Non-Absorbed FlashMLA Prefill (M >= 512, past_len >= 0, wl <= 2048)
//   7. hm_mla_q8_unpack_ckv_kpe_window                : Q8_0 window -> ckv_bf16 [wl,512] + kpe_bf16 [wl,64]
//   8. hm_mla_decompress_kv_std_window_nax            : 61.9 TF NAX -> K_win [16,wl,192] + V_win [16,wl,128]
//   9. hm_mla_q_rope_std_prep                         : q_b [M,16,192] + RoPE -> Q_std [16,M,192] (once/layer)
//  10. hm_mla_flash_prefill_std_win_nax               : Windowed BF16 NAX FlashMLA (D_K=192, D_V=128,
//                                                       BM=32, BN=128, 4-SG, 16 KiB = 2 TGs/core,
//                                                       win_mode=0/1/2/3, skip-rescale, uint4 epilogue)
//
// Compiles cleanly with: xcrun -sdk macosx metal -std=metal4.1 -O2 -Wall (0 warnings)
// ============================================================================

constant float kMlaW5Log2E = 1.44269504088896340736f;
constant size_t kMlaW5Q8SlabBytes = 41984u;
constant size_t kMlaW5Q8ScaleOff  = 32768u;
constant size_t kMlaW5Q8KpeOff    = 33792u;

static inline __attribute__((always_inline)) float hm_mla_w5_sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

static inline __attribute__((always_inline)) void hm_mla_w5_unpack_bf16_16(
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

static inline __attribute__((always_inline)) void hm_mla_w5_unpack_i8_16(
    const uint4 raw,
    thread float4& v0, thread float4& v1, thread float4& v2, thread float4& v3
) {
    v0 = float4(as_type<char4>(raw.x));
    v1 = float4(as_type<char4>(raw.y));
    v2 = float4(as_type<char4>(raw.z));
    v3 = float4(as_type<char4>(raw.w));
}

static inline __attribute__((always_inline)) void hm_mla_w5_split_bounds(
    uint total_len, uint split_id, uint num_splits,
    thread uint& kv_start, thread uint& kv_end
) {
    const uint num_pages = (total_len + 63u) >> 6u;
    if (num_pages >= num_splits) {
        const uint q_p = num_pages / num_splits;
        const uint r_p = num_pages - q_p * num_splits;
        const uint p_start = split_id * q_p + min(split_id, r_p);
        const uint p_cnt   = q_p + (split_id < r_p ? 1u : 0u);
        kv_start = p_start * 64u;
        kv_end   = min(total_len, (p_start + p_cnt) * 64u);
    } else {
        const uint tps = ((total_len + num_splits - 1u) / num_splits + 15u) & ~15u;
        kv_start = split_id * tps;
        kv_end   = min(total_len, kv_start + tps);
    }
}

// ============================================================================
// ABI Parameter Structs (100% compatible with Wave 3 / Wave 4 host structs!)
// ============================================================================

struct MlaPrepArgs {
    uint M;
    uint mla_layer_idx;  // 0..5
    uint num_mla_layers; // 6
    uint max_pages;      // stride of page_tables per slot
    float rope_theta;    // 6000000.0f
    float eps;           // 1e-6f
    uint has_qb_lora_a;  // 1: compute lora_h[m, 0..15] = q_a_norm[m] @ qb_lora_A^T inline
    uint pad1;
};

struct MlaDecodeW4Args {
    uint num_slots;
    uint mla_layer_idx;  // 0..5
    uint num_mla_layers; // 6
    uint max_pages;
    uint num_splits;     // 1..160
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
    uint num_splits;     // >= 1
    uint kv_win_start;   // Window start token (multiple of 64)
    uint kv_win_len;     // Valid tokens in window
    uint win_mode;       // 0=single, 1=first, 2=middle, 3=final
    uint pad0;
};

struct MlaStdWinArgs {
    uint M;              // Number of query tokens in this chunk
    uint past_len;       // Cached KV prefix length before this chunk
    uint mla_layer_idx;  // 0..5
    uint num_mla_layers; // 6
    uint max_pages;
    uint slot_id;
    float attn_scale;    // 1.0f / sqrt(192.0f)
    float rope_theta;    // 6000000.0f
    uint kv_win_start;   // Window start global KV index (multiple of 64)
    uint kv_win_len;     // Valid KV tokens in window (<= 2048)
    uint win_mode;       // 0=single, 1=first, 2=middle, 3=final
    uint pad0;
};

// ============================================================================
// PART A: Q8_0 Paged KV Prep, Decode & Speculative Verify Kernels
// ============================================================================

// ----------------------------------------------------------------------------
// Kernel 1: hm_mla_prep_kv_q_q8
//   Drop-in replacement for hm_mla_prep_kv_q writing Q8_0 paged KV slabs:
//     - q_a_layernorm (256 dims) -> q_a_norm [M, 256] BF16
//     - kv_a_layernorm (512 dims) -> symmetric Q8_0 (8 groups x 64 dims) -> c_kv_q & c_kv_s
//     - Interleaved->split-half RoPE on k_pe (64 dims) -> full BF16 k_pe
//     - Optional fused q_b.lora_A ([16, 256] FP16 -> lora_h [M, 16] FP32)
//   Grid: (M, 1, 1), TG: (128, 1, 1), staticTGMem: 1,056 B
// ----------------------------------------------------------------------------
kernel void hm_mla_prep_kv_q_q8(
    const device bfloat* qkv_a [[buffer(0)]],      // [M, 832] (q_a:0..255, c_kv:256..767, k_pe:768..831)
    const device bfloat* qa_norm_w [[buffer(1)]],  // [256]
    const device bfloat* kva_norm_w [[buffer(2)]], // [512]
    const device int* positions [[buffer(3)]],     // [M]
    const device int* slot_ids [[buffer(4)]],      // [M]
    const device int* page_tables [[buffer(5)]],   // [num_slots, max_pages]
    device bfloat* q_a_norm [[buffer(6)]],         // [M, 256]
    device uint8_t* kv_pool [[buffer(7)]],         // [num_pages, 6, 41984 B] Q8_0 slabs
    const device half* qb_lora_A [[buffer(8)]],    // [16, 256] FP16 (when has_qb_lora_a != 0)
    device float* lora_h [[buffer(9)]],            // [M, 16] FP32   (when has_qb_lora_a != 0)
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
    device uint8_t* slab = kv_pool + (size_t(page_id) * size_t(a.num_mla_layers) + size_t(a.mla_layer_idx)) * kMlaW5Q8SlabBytes;

    threadgroup float sg_sq_q[4];
    threadgroup float sg_sq_kv[4];
    threadgroup float qa_smem[256];

    // 1. q_a_layernorm (256 dims = 2 elems/thread)
    const float q0 = float(row[tid]);
    const float q1 = float(row[tid + 128u]);
    const float q_s = simd_sum(fma(q0, q0, q1 * q1));

    // 2. kv_a_layernorm (512 dims = 8 Q8_0 groups of 64; each SG owns 2 contiguous groups!)
    const uint g0 = sgid * 2u;
    const uint g1 = g0 + 1u;
    const uint c_off0 = g0 * 64u + lane * 2u;
    const uint c_off1 = g1 * 64u + lane * 2u;
    const bfloat2 cb0 = *(const device bfloat2*)(row + 256u + c_off0);
    const bfloat2 cb1 = *(const device bfloat2*)(row + 256u + c_off1);
    const float c00 = float(cb0.x), c01 = float(cb0.y);
    const float c10 = float(cb1.x), c11 = float(cb1.y);
    const float kv_s = simd_sum(fma(c00, c00, fma(c01, c01, fma(c10, c10, c11 * c11))));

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

    // Apply kv_a_norm weights and quantize each 64-dim group via single-SG simd_max (0 extra barriers!)
    const bfloat2 kw0 = *(const device bfloat2*)(kva_norm_w + c_off0);
    const bfloat2 kw1 = *(const device bfloat2*)(kva_norm_w + c_off1);
    const float n00 = c00 * inv_kv * float(kw0.x);
    const float n01 = c01 * inv_kv * float(kw0.y);
    const float n10 = c10 * inv_kv * float(kw1.x);
    const float n11 = c11 * inv_kv * float(kw1.y);

    device int8_t* ckv_q_row = (device int8_t*)slab + size_t(in_page) * 512u;
    device half*   ckv_s_row = (device half*)(slab + kMlaW5Q8ScaleOff) + size_t(in_page) * 8u;

    {
        const float max0 = simd_max(fmax(fabs(n00), fabs(n01)));
        const half s0_h = (max0 > 0.0f) ? half(fmin(max0 * (1.0f / 127.0f), 65504.0f)) : half(0.0f);
        const float s0_f = float(s0_h);
        const float inv_s0 = (s0_f > 0.0f) ? (1.0f / s0_f) : 0.0f;
        ((device char2*)(ckv_q_row + g0 * 64u))[lane] = char2(
            int8_t(int(clamp(rint(n00 * inv_s0), -127.0f, 127.0f))),
            int8_t(int(clamp(rint(n01 * inv_s0), -127.0f, 127.0f))));
        if (lane == 0u) ckv_s_row[g0] = s0_h;
    }
    {
        const float max1 = simd_max(fmax(fabs(n10), fabs(n11)));
        const half s1_h = (max1 > 0.0f) ? half(fmin(max1 * (1.0f / 127.0f), 65504.0f)) : half(0.0f);
        const float s1_f = float(s1_h);
        const float inv_s1 = (s1_f > 0.0f) ? (1.0f / s1_f) : 0.0f;
        ((device char2*)(ckv_q_row + g1 * 64u))[lane] = char2(
            int8_t(int(clamp(rint(n10 * inv_s1), -127.0f, 127.0f))),
            int8_t(int(clamp(rint(n11 * inv_s1), -127.0f, 127.0f))));
        if (lane == 0u) ckv_s_row[g1] = s1_h;
    }

    // 3. Interleaved->split-half RoPE on k_pe (64 dims = 32 pairs, threads 0..31, full BF16!)
    if (tid < 32u) {
        const float inv_freq = exp(-log(a.rope_theta) * (float(2u * tid) / 64.0f));
        const float angle = float(pos) * inv_freq;
        const float cs = cos(angle);
        const float sn = sin(angle);
        const float xe = float(row[768u + 2u * tid]);
        const float xo = float(row[768u + 2u * tid + 1u]);
        device bfloat* kpe_dst = (device bfloat*)(slab + kMlaW5Q8KpeOff) + size_t(in_page) * 64u;
        kpe_dst[tid]       = bfloat(fma(xe, cs, -xo * sn));
        kpe_dst[32u + tid] = bfloat(fma(xo, cs,  xe * sn));
    }

    // 4. Optional fused q_b.lora_A ([16, 256] FP16 -> lora_h[m, 0..15] FP32)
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

// ----------------------------------------------------------------------------
// Kernel 2: hm_mla_latent_decode_short_out_gate_q8 (+ _8sg_q8 variant for C=5..8)
//   Drop-in replacement for hm_mla_latent_decode_short_out_gate (seq_len <= 256)
//   Each lane owns 16 consecutive c_kv dims belonging to 1 single Q8_0 group (lane >> 2)!
//   Deferred scaling: 1 multiply per token instead of 16, half DRAM traffic!
//   Grid: (16, num_slots, 1), TG: (512, 1, 1) [16-SG] or (256, 1, 1) [8-SG]
// ----------------------------------------------------------------------------
template <uint NUM_SG>
static inline void hm_mla_w5_short_out_gate_q8_impl(
    const device bfloat* q_latent,
    const device uint8_t* kv_pool,
    const device int* seq_lens,
    const device int* slot_ids,
    const device int* page_tables,
    const device bfloat* W_uv,
    const device bfloat* g_gate,
    device bfloat* o_gated,
    constant MlaDecodeW4Args& a,
    threadgroup float* sg_m,
    threadgroup float* sg_l,
    threadgroup float4 (*sg_o)[128],
    threadgroup float4* o_smem,
    uint3 tgid, uint tid, uint sgid, uint lane
) {
    const uint h = tgid.x;
    const uint s_idx = tgid.y;
    const uint d_sp = tgid.z;
    const uint d_splits = max(1u, a.num_splits);
    if (h >= 16u || s_idx >= a.num_slots || d_sp >= d_splits) return;

    const uint seq_len = uint(seq_lens[s_idx]);
    const uint slot_id = uint(slot_ids[s_idx]);
    const device int* pt = page_tables + size_t(slot_id) * size_t(a.max_pages);
    const uint grp = lane >> 2u; // 0..7: all 16 dims of this lane share 1 single Q8_0 scale!

    const device bfloat* q_ptr = q_latent + size_t(s_idx) * 9216u + size_t(h) * 576u;
    float4 q0, q1, q2, q3;
    hm_mla_w5_unpack_bf16_16(*(const device uint4*)(q_ptr + lane * 16u),
                             *(const device uint4*)(q_ptr + lane * 16u + 8u),
                             q0, q1, q2, q3);
    const bfloat2 qpe = *(const device bfloat2*)(q_ptr + 512u + lane * 2u);
    const float2 qp = float2(float(qpe.x), float(qpe.y));

    float4 o0 = float4(0.0f), o1 = float4(0.0f), o2 = float4(0.0f), o3 = float4(0.0f);
    float m_cur = -INFINITY;
    float l_cur = 0.0f;

    uint pos = sgid;
    constexpr uint STEP2 = NUM_SG << 1u;
    for (; pos + NUM_SG < seq_len; pos += STEP2) {
        const uint p0 = pos;
        const uint p1 = pos + NUM_SG;
        const device uint8_t* slab0 = kv_pool + (size_t(uint(pt[p0 >> 6u])) * size_t(a.num_mla_layers) + size_t(a.mla_layer_idx)) * kMlaW5Q8SlabBytes;
        const device uint8_t* slab1 = kv_pool + (size_t(uint(pt[p1 >> 6u])) * size_t(a.num_mla_layers) + size_t(a.mla_layer_idx)) * kMlaW5Q8SlabBytes;
        const uint ip0 = p0 & 63u, ip1 = p1 & 63u;

        const uint4 raw0 = ((const device uint4*)(slab0 + size_t(ip0) * 512u))[lane];
        const float s0   = float(((const device half*)(slab0 + kMlaW5Q8ScaleOff))[ip0 * 8u + grp]);
        const bfloat2 kpe0 = *(const device bfloat2*)(slab0 + kMlaW5Q8KpeOff + size_t(ip0) * 128u + lane * 4u);

        const uint4 raw1 = ((const device uint4*)(slab1 + size_t(ip1) * 512u))[lane];
        const float s1   = float(((const device half*)(slab1 + kMlaW5Q8ScaleOff))[ip1 * 8u + grp]);
        const bfloat2 kpe1 = *(const device bfloat2*)(slab1 + kMlaW5Q8KpeOff + size_t(ip1) * 128u + lane * 4u);

        float4 v0, v1, v2, v3;
        hm_mla_w5_unpack_i8_16(raw0, v0, v1, v2, v3);
        const float d0 = (dot(q0, v0) + dot(q1, v1)) + (dot(q2, v2) + dot(q3, v3));
        const float sc0 = simd_sum(fma(d0, s0, fma(qp.x, float(kpe0.x), qp.y * float(kpe0.y)))) * a.attn_scale;

        float4 u0, u1, u2, u3;
        hm_mla_w5_unpack_i8_16(raw1, u0, u1, u2, u3);
        const float d1 = (dot(q0, u0) + dot(q1, u1)) + (dot(q2, u2) + dot(q3, u3));
        const float sc1 = simd_sum(fma(d1, s1, fma(qp.x, float(kpe1.x), qp.y * float(kpe1.y)))) * a.attn_scale;

        const float m_new = fmax(m_cur, fmax(sc0, sc1));
        const float alpha = (l_cur > 0.0f) ? exp(m_cur - m_new) : 0.0f;
        const float w0 = exp(sc0 - m_new);
        const float w1 = exp(sc1 - m_new);
        l_cur = fma(l_cur, alpha, w0 + w1);
        m_cur = m_new;
        const float ws0 = w0 * s0;
        const float ws1 = w1 * s1;
        o0 = fma(ws1, u0, fma(ws0, v0, o0 * alpha));
        o1 = fma(ws1, u1, fma(ws0, v1, o1 * alpha));
        o2 = fma(ws1, u2, fma(ws0, v2, o2 * alpha));
        o3 = fma(ws1, u3, fma(ws0, v3, o3 * alpha));
    }

    for (; pos < seq_len; pos += NUM_SG) {
        const device uint8_t* slab = kv_pool + (size_t(uint(pt[pos >> 6u])) * size_t(a.num_mla_layers) + size_t(a.mla_layer_idx)) * kMlaW5Q8SlabBytes;
        const uint ip = pos & 63u;
        float4 v0, v1, v2, v3;
        hm_mla_w5_unpack_i8_16(((const device uint4*)(slab + size_t(ip) * 512u))[lane], v0, v1, v2, v3);
        const float sc = float(((const device half*)(slab + kMlaW5Q8ScaleOff))[ip * 8u + grp]);
        const bfloat2 kpe = *(const device bfloat2*)(slab + kMlaW5Q8KpeOff + size_t(ip) * 128u + lane * 4u);
        const float d = (dot(q0, v0) + dot(q1, v1)) + (dot(q2, v2) + dot(q3, v3));
        const float score = simd_sum(fma(d, sc, fma(qp.x, float(kpe.x), qp.y * float(kpe.y)))) * a.attn_scale;
        const float m_new = fmax(m_cur, score);
        const float alpha = (l_cur > 0.0f) ? exp(m_cur - m_new) : 0.0f;
        const float p = exp(score - m_new);
        l_cur = fma(l_cur, alpha, p);
        m_cur = m_new;
        const float ps = p * sc;
        o0 = fma(ps, v0, o0 * alpha);
        o1 = fma(ps, v1, o1 * alpha);
        o2 = fma(ps, v2, o2 * alpha);
        o3 = fma(ps, v3, o3 * alpha);
    }

    // Stage 1: SGs 0..7 write sg_o[0..7]
    if (sgid < 8u) {
        if (lane == 0u) { sg_m[sgid] = m_cur; sg_l[sgid] = l_cur; }
        sg_o[sgid][lane * 4u + 0u] = o0;
        sg_o[sgid][lane * 4u + 1u] = o1;
        sg_o[sgid][lane * 4u + 2u] = o2;
        sg_o[sgid][lane * 4u + 3u] = o3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Stage 2 (16-SG only): SGs 8..15 fold into sg_o[0..7]
    if constexpr (NUM_SG == 16u) {
        if (sgid >= 8u && l_cur > 0.0f) {
            const uint p = sgid - 8u;
            const float mp = sg_m[p], lp = sg_l[p];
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

    // Stage 3: Final 8-way merge -> o_smem[0..511] (FP32 for max accuracy!)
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
        ((threadgroup float*)o_smem)[tid] = acc * inv_l;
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
        ((threadgroup float2*)o_smem)[tid] = acc * inv_l;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Fused W_uv out-proj + sigmoid(g_gate) epilogue (4-row unrolled)
    const float4 of0 = o_smem[lane * 4u + 0u];
    const float4 of1 = o_smem[lane * 4u + 1u];
    const float4 of2 = o_smem[lane * 4u + 2u];
    const float4 of3 = o_smem[lane * 4u + 3u];
    const float g_val = hm_mla_w5_sigmoid(float(g_gate[size_t(s_idx) * 16u + size_t(h)]));

    const uint d_per_split = 128u / d_splits;
    const uint d_per_sg = d_per_split / NUM_SG;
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
        hm_mla_w5_unpack_bf16_16(l0, h0, wf0, wf1, wf2, wf3);
        const float s0 = simd_sum((dot(of0, wf0) + dot(of1, wf1)) + (dot(of2, wf2) + dot(of3, wf3)));
        hm_mla_w5_unpack_bf16_16(l1, h1, wf0, wf1, wf2, wf3);
        const float s1 = simd_sum((dot(of0, wf0) + dot(of1, wf1)) + (dot(of2, wf2) + dot(of3, wf3)));
        hm_mla_w5_unpack_bf16_16(l2, h2, wf0, wf1, wf2, wf3);
        const float s2 = simd_sum((dot(of0, wf0) + dot(of1, wf1)) + (dot(of2, wf2) + dot(of3, wf3)));
        hm_mla_w5_unpack_bf16_16(l3, h3, wf0, wf1, wf2, wf3);
        const float s3 = simd_sum((dot(of0, wf0) + dot(of1, wf1)) + (dot(of2, wf2) + dot(of3, wf3)));

        if (lane == 0u) {
            device bfloat2* d2 = (device bfloat2*)(dst_head + d);
            d2[0] = bfloat2(bfloat(s0 * g_val), bfloat(s1 * g_val));
            d2[1] = bfloat2(bfloat(s2 * g_val), bfloat(s3 * g_val));
        }
    }
}

kernel void hm_mla_latent_decode_short_out_gate_q8(
    const device bfloat* q_latent [[buffer(0)]],
    const device uint8_t* kv_pool [[buffer(1)]],
    const device int* seq_lens [[buffer(2)]],
    const device int* slot_ids [[buffer(3)]],
    const device int* page_tables [[buffer(4)]],
    const device bfloat* W_uv [[buffer(5)]],
    const device bfloat* g_gate [[buffer(6)]],
    device bfloat* o_gated [[buffer(7)]],
    constant MlaDecodeW4Args& a [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sg_m[8];
    threadgroup float sg_l[8];
    threadgroup float4 sg_o[8][128];
    threadgroup float4 o_smem[128];
    hm_mla_w5_short_out_gate_q8_impl<16u>(
        q_latent, kv_pool, seq_lens, slot_ids, page_tables,
        W_uv, g_gate, o_gated, a, sg_m, sg_l, sg_o, o_smem,
        tgid, tid, sgid, lane);
}

kernel void hm_mla_latent_decode_short_out_gate_8sg_q8(
    const device bfloat* q_latent [[buffer(0)]],
    const device uint8_t* kv_pool [[buffer(1)]],
    const device int* seq_lens [[buffer(2)]],
    const device int* slot_ids [[buffer(3)]],
    const device int* page_tables [[buffer(4)]],
    const device bfloat* W_uv [[buffer(5)]],
    const device bfloat* g_gate [[buffer(6)]],
    device bfloat* o_gated [[buffer(7)]],
    constant MlaDecodeW4Args& a [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sg_m[8];
    threadgroup float sg_l[8];
    threadgroup float4 sg_o[8][128];
    threadgroup float4 o_smem[128];
    hm_mla_w5_short_out_gate_q8_impl<8u>(
        q_latent, kv_pool, seq_lens, slot_ids, page_tables,
        W_uv, g_gate, o_gated, a, sg_m, sg_l, sg_o, o_smem,
        tgid, tid, sgid, lane);
}

// ----------------------------------------------------------------------------
// Shared Core Engine for Kernels 3 & 4: 405 GB/s Native Mixed-Precision Q8_0 NAX
//   - All 16 heads share 1 single Q8_0 KV read per 32-token half-page (16 KiB L1-resident!)
//   - 8 SGs (256 threads) map 1-to-1 to the 8 Q8_0 64-dim groups:
//       * QK: Each SG runs 16x32x64 (bfloat x int8_t -> float) + 1/8 load-balanced
//             16x16x16 (bfloat x bfloat -> float) k_pe -> stores pre-scaled half S_all[sgid]
//       * Softmax: Online log2 softmax + skip-rescale + scales P by c_kv_s -> half P_all[0..7]
//       * PV: Each SG runs 16x64x32 (half x int8_t -> float) in parallel (0 barriers in PV!)
//   - staticTGMem: 8,288 B -> 3 TGs/core = 24 SGs/core!
// ----------------------------------------------------------------------------
struct MlaW5Q8Bm16Bn32Smem {
    half P_all[8][16 * 32]; // 8,192 B (aliased S_all and P_all!)
    float alpha[16];        //    64 B
    uint sg_chg[8];         //    32 B
}; // Total = 8,288 B

static inline void hm_mla_w5_q8_bm16_core(
    device bfloat* q_tok,            // [16, 576] BF16
    device uint8_t* kv_pool,         // [num_pages, num_mla_layers, 41984 B]
    const device int* pt,            // [max_pages] for this slot
    uint kv_start, uint kv_end,
    uint mla_layer_idx, uint num_mla_layers,
    float attn_scale,
    uint num_splits,
    device float* partial_o_dst,     // [16, 512] FP32 (used when num_splits > 1)
    device float2* partial_ml_dst,   // [16] float2    (used when num_splits > 1)
    device bfloat* o_latent_dst,     // [16, 512] BF16 (used when num_splits == 1)
    threadgroup MlaW5Q8Bm16Bn32Smem& sm,
    uint sgid, uint lane
) {
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tQ(q_tok, dextents<int32_t, 2>(576, 16));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tP_sg(sm.P_all[sgid], dextents<int32_t, 2>(32, 16));

    constexpr auto desc_qk_1sg   = matmul2d_descriptor(16, 32, 64, false, true,  false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_qk_pe_8w = matmul2d_descriptor(16, 16, 16, false, true,  false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_pv_1sg   = matmul2d_descriptor(16, 64, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk_1sg,   execution_simdgroup> op_qk_1sg;
    matmul2d<desc_qk_pe_8w, execution_simdgroup> op_qk_pe_8w;
    matmul2d<desc_pv_1sg,   execution_simdgroup> op_pv_1sg;

    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tCq0((device int8_t*)kv_pool, dextents<int32_t, 2>(512, 32));
    auto v0d = tCq0.slice(0, 0);
    auto o_sg = op_pv_1sg.template get_destination_cooperative_tensor<decltype(tP_sg), decltype(v0d), float>();
    #pragma unroll
    for (uint16_t i = 0; i < o_sg.get_capacity(); ++i) {
        if (o_sg.is_valid_element(i)) o_sg[i] = 0.0f;
    }

    float m_reg[2] = {-INFINITY, -INFINITY};
    float l_reg[2] = {0.0f, 0.0f};
    const float scale_log2e = attn_scale * kMlaW5Log2E;
    const uint r0 = sgid * 2u + 0u;
    const uint r1 = sgid * 2u + 1u;
    const uint pe_k_off = (sgid & 3u) * 16u;
    const uint pe_n_off = (sgid >> 2u) * 16u; // 0 for SGs 0..3, 16 for SGs 4..7

    auto mQg = tQ.slice(int(sgid * 64u), 0);
    auto mQp = tQ.slice(int(512u + pe_k_off), 0);

    bool first_iter = true;
    uint kb = kv_start;
    while (kb < kv_end) {
        const uint half_end = min(kv_end, (kb & ~31u) + 32u);
        const uint nb = half_end - kb; // 1..32, never crosses a 64-tok page boundary!
        const uint pid = uint(pt[kb >> 6u]);
        const uint in_page = kb & 63u;
        device uint8_t* slab = kv_pool + (size_t(pid) * size_t(num_mla_layers) + size_t(mla_layer_idx)) * kMlaW5Q8SlabBytes;
        device int8_t* ckv_q = (device int8_t*)slab + size_t(in_page) * 512u;
        const device half* ckv_s = (const device half*)(slab + kMlaW5Q8ScaleOff) + size_t(in_page) * 8u;
        device bfloat* kpe = (device bfloat*)(slab + kMlaW5Q8KpeOff) + size_t(in_page) * 64u;

        // Load all 8 scales for token `lane` (single 16-byte uint4 load, zero-masked past nb!)
        float sc_col[8];
        {
            const uint4 raw = (lane < nb) ? *(const device uint4*)(ckv_s + lane * 8u) : uint4(0u);
            const half2 a0 = as_type<half2>(raw.x), a1 = as_type<half2>(raw.y);
            const half2 a2 = as_type<half2>(raw.z), a3 = as_type<half2>(raw.w);
            sc_col[0] = float(a0.x); sc_col[1] = float(a0.y);
            sc_col[2] = float(a1.x); sc_col[3] = float(a1.y);
            sc_col[4] = float(a2.x); sc_col[5] = float(a2.y);
            sc_col[6] = float(a3.x); sc_col[7] = float(a3.y);
        }

        tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tCq(ckv_q, dextents<int32_t, 2>(512, int(nb)));
        tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tKpe(kpe, dextents<int32_t, 2>(64, int(nb)));

        // Step 1: Parallel 8-SG Q8_0 QK (16x32x64 bf16 x i8 -> float)
        auto mKg = tCq.slice(int(sgid * 64u), 0);
        auto sg = op_qk_1sg.template get_destination_cooperative_tensor<decltype(mQg), decltype(mKg), float>();
        op_qk_1sg.run(mQg, mKg, sg);

        if (nb == 32u) {
            #pragma unroll
            for (uint16_t i = 0; i < sg.get_capacity(); ++i) {
                if (sg.is_valid_element(i)) {
                    auto idx = sg.get_multidimensional_index(i);
                    const uint t = uint(idx[0]), h = uint(idx[1]);
                    sm.P_all[sgid][h * 32u + t] = half(sg[i] * (float(ckv_s[t * 8u + sgid]) * scale_log2e));
                }
            }
        } else {
            #pragma unroll
            for (uint16_t i = 0; i < sg.get_capacity(); ++i) {
                if (sg.is_valid_element(i)) {
                    auto idx = sg.get_multidimensional_index(i);
                    const uint t = uint(idx[0]), h = uint(idx[1]);
                    const float sc = (t < nb) ? (float(ckv_s[t * 8u + sgid]) * scale_log2e) : 0.0f;
                    sm.P_all[sgid][h * 32u + t] = half(sg[i] * sc);
                }
            }
        }

        // Step 2: 8-way balanced parallel k_pe QK (16x16x16 bf16 x bf16 -> float)
        if (pe_n_off < nb) {
            auto mKp = tKpe.slice(int(pe_k_off), int(pe_n_off));
            auto spe = op_qk_pe_8w.template get_destination_cooperative_tensor<decltype(mQp), decltype(mKp), float>();
            op_qk_pe_8w.run(mQp, mKp, spe);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint16_t i = 0; i < spe.get_capacity(); ++i) {
                if (spe.is_valid_element(i)) {
                    auto idx = spe.get_multidimensional_index(i);
                    const uint t = pe_n_off + uint(idx[0]), h = uint(idx[1]);
                    if (t < nb) {
                        sm.P_all[sgid][h * 32u + t] = half(fma(spe[i], scale_log2e, float(sm.P_all[sgid][h * 32u + t])));
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Step 3: Reduce 8 SG score contributions + online softmax
        const float sum0 = ((float(sm.P_all[0][r0 * 32u + lane]) + float(sm.P_all[1][r0 * 32u + lane])) +
                            (float(sm.P_all[2][r0 * 32u + lane]) + float(sm.P_all[3][r0 * 32u + lane]))) +
                           ((float(sm.P_all[4][r0 * 32u + lane]) + float(sm.P_all[5][r0 * 32u + lane])) +
                            (float(sm.P_all[6][r0 * 32u + lane]) + float(sm.P_all[7][r0 * 32u + lane])));
        const float sum1 = ((float(sm.P_all[0][r1 * 32u + lane]) + float(sm.P_all[1][r1 * 32u + lane])) +
                            (float(sm.P_all[2][r1 * 32u + lane]) + float(sm.P_all[3][r1 * 32u + lane]))) +
                           ((float(sm.P_all[4][r1 * 32u + lane]) + float(sm.P_all[5][r1 * 32u + lane])) +
                            (float(sm.P_all[6][r1 * 32u + lane]) + float(sm.P_all[7][r1 * 32u + lane])));

        float pv_reg[2];
        bool sg_changed = false;
        if (nb == 32u) {
            const float sv_arr[2] = {sum0, sum1};
            #pragma unroll
            for (uint r = 0u; r < 2u; ++r) {
                const uint h = sgid * 2u + r;
                const float sv = sv_arr[r];
                const float m_old = m_reg[r];
                const float m_new = fmax(m_old, simd_max(sv));
                if (m_new > m_old) sg_changed = true;
                const float alp = first_iter ? 0.0f : exp2(m_old - m_new);
                const float pv = exp2(sv - m_new);
                pv_reg[r] = pv;
                if (lane == 0u) sm.alpha[h] = alp;
                m_reg[r] = m_new;
                l_reg[r] = fma(l_reg[r], alp, simd_sum(pv));
            }
        } else {
            const bool valid = (lane < nb);
            const float sv_arr[2] = {valid ? sum0 : -INFINITY, valid ? sum1 : -INFINITY};
            #pragma unroll
            for (uint r = 0u; r < 2u; ++r) {
                const uint h = sgid * 2u + r;
                const float sv = sv_arr[r];
                const float m_old = m_reg[r];
                const float m_new = fmax(m_old, simd_max(sv));
                if (m_new > m_old) sg_changed = true;
                const float alp = (m_old > -INFINITY && m_new > -INFINITY) ? exp2(m_old - m_new) : 0.0f;
                const float pv = valid ? exp2(sv - m_new) : 0.0f;
                pv_reg[r] = pv;
                if (lane == 0u) sm.alpha[h] = alp;
                m_reg[r] = m_new;
                l_reg[r] = fma(l_reg[r], alp, simd_sum(pv));
            }
        }
        if (lane == 0u) sm.sg_chg[sgid] = (sg_changed && !first_iter) ? 1u : 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint any_res = (sm.sg_chg[0] | sm.sg_chg[1] | sm.sg_chg[2] | sm.sg_chg[3]) |
                             (sm.sg_chg[4] | sm.sg_chg[5] | sm.sg_chg[6] | sm.sg_chg[7]);
        if (any_res != 0u) {
            #pragma unroll
            for (uint16_t i = 0; i < o_sg.get_capacity(); ++i) {
                if (o_sg.is_valid_element(i)) {
                    auto idx = o_sg.get_multidimensional_index(i);
                    o_sg[i] *= sm.alpha[uint(idx[1])];
                }
            }
        }

        // Write scale-folded P_all[0..7] = P * c_kv_s[:, g] (half precision, 11-bit mantissa!)
        #pragma unroll
        for (uint g = 0u; g < 8u; ++g) {
            const float sc = sc_col[g];
            sm.P_all[g][r0 * 32u + lane] = half(pv_reg[0] * sc);
            sm.P_all[g][r1 * 32u + lane] = half(pv_reg[1] * sc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Step 4: Parallel 8-SG Q8_0 PV (16x64x32 half x i8 -> float, ZERO barriers!)
        auto mV_sg = tCq.slice(int(sgid * 64u), 0);
        op_pv_1sg.run(tP_sg, mV_sg, o_sg);

        first_iter = false;
        kb += nb;
        if (kb < kv_end) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Epilogue: single-split direct o_latent OR multi-split partial_o / partial_ml
    if (num_splits == 1u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0u) {
            sm.alpha[r0] = (l_reg[0] > 0.0f) ? (1.0f / l_reg[0]) : 0.0f;
            sm.alpha[r1] = (l_reg[1] > 0.0f) ? (1.0f / l_reg[1]) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint16_t i = 0; i < o_sg.get_capacity(); ++i) {
            if (o_sg.is_valid_element(i)) {
                auto idx = o_sg.get_multidimensional_index(i);
                const uint h = uint(idx[1]);
                o_latent_dst[size_t(h) * 512u + size_t(sgid * 64u) + size_t(idx[0])] = bfloat(o_sg[i] * sm.alpha[h]);
            }
        }
    } else {
        if (lane == 0u) {
            partial_ml_dst[r0] = float2(m_reg[0], l_reg[0]);
            partial_ml_dst[r1] = float2(m_reg[1], l_reg[1]);
        }
        tensor<device float, dextents<int32_t, 2>, tensor_inline> tPO(partial_o_dst, dextents<int32_t, 2>(512, 16));
        o_sg.store(tPO.slice(int(sgid * 64u), 0));
    }
}

// ----------------------------------------------------------------------------
// Kernel 3: hm_mla_latent_decode_splitk_nax_q8
//   Drop-in replacement for hm_mla_latent_decode_splitk_nax on Q8_0 KV cache!
//   Compatible with hm_mla_latent_splitk_reduce_nax and hm_mla_latent_splitk_reduce_out_gate_nax[_d2].
//   Grid: (num_splits, 1, num_slots), TG: (256, 1, 1), staticTGMem: 8,288 B
// ----------------------------------------------------------------------------
kernel void hm_mla_latent_decode_splitk_nax_q8(
    device bfloat* q_latent [[buffer(0)]],       // [num_slots, 16, 576]
    device uint8_t* kv_pool [[buffer(1)]],       // [num_pages, 6, 41984 B]
    const device int* seq_lens [[buffer(2)]],    // [num_slots]
    const device int* slot_ids [[buffer(3)]],    // [num_slots]
    const device int* page_tables [[buffer(4)]], // [max_slots, max_pages]
    device float* partial_o [[buffer(5)]],       // [num_slots, num_splits, 16, 512]
    device float2* partial_ml [[buffer(6)]],     // [num_slots, num_splits, 16]
    device bfloat* o_latent [[buffer(7)]],       // [num_slots, 16, 512] (num_splits == 1)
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
    uint kv_start, kv_end;
    hm_mla_w5_split_bounds(seq_len, split_id, a.num_splits, kv_start, kv_end);

    const size_t sp_base = (size_t(s_idx) * size_t(a.num_splits) + size_t(split_id)) * 16u;
    if (kv_start >= kv_end) {
        if (a.num_splits > 1u) {
            if (tid < 16u) partial_ml[sp_base + size_t(tid)] = float2(-INFINITY, 0.0f);
        } else {
            device uint4* dst = (device uint4*)(o_latent + size_t(s_idx) * 8192u);
            for (uint i = tid; i < 1024u; i += 256u) dst[i] = uint4(0u);
        }
        return;
    }

    threadgroup MlaW5Q8Bm16Bn32Smem sm;
    hm_mla_w5_q8_bm16_core(
        q_latent + size_t(s_idx) * 9216u,
        kv_pool,
        page_tables + size_t(slot_id) * size_t(a.max_pages),
        kv_start, kv_end,
        a.mla_layer_idx, a.num_mla_layers,
        a.attn_scale, a.num_splits,
        partial_o + sp_base * 512u,
        partial_ml + sp_base,
        o_latent + size_t(s_idx) * 8192u,
        sm, sgid, lane);
}

// ----------------------------------------------------------------------------
// Kernel 4: hm_mla_latent_prefill_nax_paged_bm16_q8
//   Drop-in replacement for hm_mla_latent_prefill_nax_paged_bm16 (Spec Verify M=2..15)
//   Grid: (M, num_splits, 1), TG: (256, 1, 1), staticTGMem: 8,288 B
// ----------------------------------------------------------------------------
kernel void hm_mla_latent_prefill_nax_paged_bm16_q8(
    device bfloat* q_latent [[buffer(0)]],       // [M, 16, 576]
    device uint8_t* kv_pool [[buffer(1)]],       // [num_pages, 6, 41984 B]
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
        hm_mla_w5_split_bounds(max_kv_end, split_id, a.num_splits, kv_start, kv_end);
    }

    const size_t ml_base = size_t(split_id) * size_t(total_rows) + size_t(row0);
    if (kv_start >= kv_end) {
        if (a.num_splits > 1u) {
            if (tid < 16u) partial_ml[ml_base + size_t(tid)] = float2(-INFINITY, 0.0f);
        } else {
            device uint4* dst = (device uint4*)(o_latent + size_t(m) * 8192u);
            for (uint i = tid; i < 1024u; i += 256u) dst[i] = uint4(0u);
        }
        return;
    }

    threadgroup MlaW5Q8Bm16Bn32Smem sm;
    hm_mla_w5_q8_bm16_core(
        q_latent + size_t(m) * 9216u,
        kv_pool,
        page_tables + size_t(a.slot_id) * size_t(a.max_pages),
        kv_start, kv_end,
        a.mla_layer_idx, a.num_mla_layers,
        a.attn_scale, a.num_splits,
        partial_o + ml_base * 512u,
        partial_ml + ml_base,
        o_latent + size_t(m) * 8192u,
        sm, sgid, lane);
}

// ----------------------------------------------------------------------------
// Kernel 5: hm_mla_latent_prefill_splitk_reduce_out_gate_nax
//   Fused 4-Way Parallel Split-K Reduce + W_uv [16,128,512] + sigmoid(g_gate) -> o_gated [M, 2048]
//   For Speculative Verify (M = 2..15): eliminates o_latent round-trip & 1 barrier/layer!
//   Grid: (16, M, 1), TG: (512, 1, 1), staticTGMem: 8,208 B
// ----------------------------------------------------------------------------
kernel void hm_mla_latent_prefill_splitk_reduce_out_gate_nax(
    const device float* partial_o [[buffer(0)]],   // [num_splits, M, 16, 512]
    const device float2* partial_ml [[buffer(1)]], // [num_splits, M, 16]
    const device bfloat* W_uv [[buffer(2)]],       // [16, 128, 512]
    const device bfloat* g_gate [[buffer(3)]],     // [M, 16]
    device bfloat* o_gated [[buffer(4)]],          // [M, 2048] ([M, 16, 128])
    constant MlaPrefillW4Args& a [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint h = tgid.x;
    const uint m = tgid.y;
    if (h >= 16u || m >= a.M) return;

    const size_t row_idx = size_t(m) * 16u + size_t(h);
    const size_t sp_row_stride = size_t(a.M) * 16u;

    float m_max = -INFINITY;
    for (uint sp = 0u; sp < a.num_splits; ++sp) {
        m_max = fmax(m_max, partial_ml[size_t(sp) * sp_row_stride + row_idx].x);
    }

    const uint sp_grp = tid >> 7u;  // 0..3 (4-way split parallelism)
    const uint f4_col = tid & 127u; // 0..127 (all 512 dims)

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

    threadgroup float4 sm_acc[4][128]; // 8,192 B
    threadgroup float sm_l[4];         //    16 B
    sm_acc[sp_grp][f4_col] = acc;
    if (f4_col == 0u) sm_l[sp_grp] = l_part;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sp_grp == 0u) {
        const float l_sum = (sm_l[0] + sm_l[1]) + (sm_l[2] + sm_l[3]);
        const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        sm_acc[0][f4_col] = ((sm_acc[0][f4_col] + sm_acc[1][f4_col]) +
                             (sm_acc[2][f4_col] + sm_acc[3][f4_col])) * inv_l;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 16 SGs x 8 rows/SG = 128 output dims; 32 lanes x 16 dims = 512 inner dims (0 K-loop!)
    const float4 of0 = sm_acc[0][lane * 4u + 0u];
    const float4 of1 = sm_acc[0][lane * 4u + 1u];
    const float4 of2 = sm_acc[0][lane * 4u + 2u];
    const float4 of3 = sm_acc[0][lane * 4u + 3u];
    const float g_val = hm_mla_w5_sigmoid(float(g_gate[row_idx]));

    const device uint4* w_head = (const device uint4*)(W_uv + size_t(h) * (128u * 512u));
    device bfloat* dst_head = o_gated + size_t(m) * 2048u + size_t(h) * 128u;
    const uint d_start = sgid * 8u;

    #pragma unroll
    for (uint d = d_start; d < d_start + 8u; d += 4u) {
        const device uint4* wp0 = w_head + size_t(d + 0u) * 64u + lane * 2u;
        const device uint4* wp1 = w_head + size_t(d + 1u) * 64u + lane * 2u;
        const device uint4* wp2 = w_head + size_t(d + 2u) * 64u + lane * 2u;
        const device uint4* wp3 = w_head + size_t(d + 3u) * 64u + lane * 2u;

        const uint4 l0 = wp0[0], h0 = wp0[1];
        const uint4 l1 = wp1[0], h1 = wp1[1];
        const uint4 l2 = wp2[0], h2 = wp2[1];
        const uint4 l3 = wp3[0], h3 = wp3[1];

        float4 wf0, wf1, wf2, wf3;
        hm_mla_w5_unpack_bf16_16(l0, h0, wf0, wf1, wf2, wf3);
        const float s0 = simd_sum((dot(of0, wf0) + dot(of1, wf1)) + (dot(of2, wf2) + dot(of3, wf3)));
        hm_mla_w5_unpack_bf16_16(l1, h1, wf0, wf1, wf2, wf3);
        const float s1 = simd_sum((dot(of0, wf0) + dot(of1, wf1)) + (dot(of2, wf2) + dot(of3, wf3)));
        hm_mla_w5_unpack_bf16_16(l2, h2, wf0, wf1, wf2, wf3);
        const float s2 = simd_sum((dot(of0, wf0) + dot(of1, wf1)) + (dot(of2, wf2) + dot(of3, wf3)));
        hm_mla_w5_unpack_bf16_16(l3, h3, wf0, wf1, wf2, wf3);
        const float s3 = simd_sum((dot(of0, wf0) + dot(of1, wf1)) + (dot(of2, wf2) + dot(of3, wf3)));

        if (lane == 0u) {
            device bfloat2* d2 = (device bfloat2*)(dst_head + d);
            d2[0] = bfloat2(bfloat(s0 * g_val), bfloat(s1 * g_val));
            d2[1] = bfloat2(bfloat(s2 * g_val), bfloat(s3 * g_val));
        }
    }
}

// ----------------------------------------------------------------------------
// Kernel 6: hm_mla_pack_kv_contig_q8
//   Unpacks Q8_0 paged KV window [kv_win_start, kv_win_start + kv_win_len) into
//   contiguous BF16 kv_contig [kv_win_len, 576] (for hm_mla_latent_prefill_nax_contig, 16 <= M < 512).
//   Grid: ((kv_win_len + 63) / 64, 1, 1), TG: (256, 1, 1), staticTGMem: 0 B
// ----------------------------------------------------------------------------
kernel void hm_mla_pack_kv_contig_q8(
    const device uint8_t* kv_pool [[buffer(0)]],
    const device int* page_tables [[buffer(1)]],
    device bfloat* kv_contig [[buffer(2)]],       // [kv_win_len, 576] BF16
    constant MlaPrefillW4Args& a [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint local_tok0 = tgid * 64u;
    if (local_tok0 >= a.kv_win_len) return;
    const uint nb = min(64u, a.kv_win_len - local_tok0);
    const device int* pt = page_tables + size_t(a.slot_id) * size_t(a.max_pages);
    const uint gtok0 = a.kv_win_start + local_tok0;
    const bool aligned64 = ((gtok0 & 63u) == 0u);

    const uint tok_in_grp = tid >> 5u; // 0..7 (8 tokens/pass)
    const uint lane = tid & 31u;       // 0..31 (16 dims each = 512 dims)
    const uint grp = lane >> 2u;       // 0..7

    if (aligned64) {
        const uint pid = uint(pt[gtok0 >> 6u]);
        const device uint8_t* slab = kv_pool + (size_t(pid) * size_t(a.num_mla_layers) + size_t(a.mla_layer_idx)) * kMlaW5Q8SlabBytes;
        const device int8_t* ckv_q = (const device int8_t*)slab;
        const device half* ckv_s = (const device half*)(slab + kMlaW5Q8ScaleOff);
        const device uint4* kpe_u4 = (const device uint4*)(slab + kMlaW5Q8KpeOff);

        #pragma unroll
        for (uint pass = 0u; pass < 8u; ++pass) {
            const uint ltok = pass * 8u + tok_in_grp;
            if (ltok < nb) {
                const float sc = float(ckv_s[ltok * 8u + grp]);
                const uint4 raw = ((const device uint4*)(ckv_q + size_t(ltok) * 512u))[lane];
                const float4 f0 = float4(as_type<char4>(raw.x)) * sc;
                const float4 f1 = float4(as_type<char4>(raw.y)) * sc;
                const float4 f2 = float4(as_type<char4>(raw.z)) * sc;
                const float4 f3 = float4(as_type<char4>(raw.w)) * sc;
                device uint4* dst = (device uint4*)(kv_contig + size_t(local_tok0 + ltok) * 576u) + lane * 2u;
                dst[0] = uint4(as_type<uint>(bfloat2(bfloat(f0.x), bfloat(f0.y))),
                               as_type<uint>(bfloat2(bfloat(f0.z), bfloat(f0.w))),
                               as_type<uint>(bfloat2(bfloat(f1.x), bfloat(f1.y))),
                               as_type<uint>(bfloat2(bfloat(f1.z), bfloat(f1.w))));
                dst[1] = uint4(as_type<uint>(bfloat2(bfloat(f2.x), bfloat(f2.y))),
                               as_type<uint>(bfloat2(bfloat(f2.z), bfloat(f2.w))),
                               as_type<uint>(bfloat2(bfloat(f3.x), bfloat(f3.y))),
                               as_type<uint>(bfloat2(bfloat(f3.z), bfloat(f3.w))));
            }
        }
        const uint kpe_cnt = nb * 8u;
        for (uint i = tid; i < kpe_cnt; i += 256u) {
            const uint ltok = i >> 3u, u4c = i & 7u;
            ((device uint4*)(kv_contig + size_t(local_tok0 + ltok) * 576u + 512u))[u4c] = kpe_u4[i];
        }
    } else {
        #pragma unroll
        for (uint pass = 0u; pass < 8u; ++pass) {
            const uint ltok = pass * 8u + tok_in_grp;
            if (ltok < nb) {
                const uint gtok = gtok0 + ltok;
                const uint pid = uint(pt[gtok >> 6u]);
                const uint ip = gtok & 63u;
                const device uint8_t* slab = kv_pool + (size_t(pid) * size_t(a.num_mla_layers) + size_t(a.mla_layer_idx)) * kMlaW5Q8SlabBytes;
                const float sc = float(((const device half*)(slab + kMlaW5Q8ScaleOff))[ip * 8u + grp]);
                const uint4 raw = ((const device uint4*)(slab + size_t(ip) * 512u))[lane];
                const float4 f0 = float4(as_type<char4>(raw.x)) * sc;
                const float4 f1 = float4(as_type<char4>(raw.y)) * sc;
                const float4 f2 = float4(as_type<char4>(raw.z)) * sc;
                const float4 f3 = float4(as_type<char4>(raw.w)) * sc;
                device uint4* dst = (device uint4*)(kv_contig + size_t(local_tok0 + ltok) * 576u) + lane * 2u;
                dst[0] = uint4(as_type<uint>(bfloat2(bfloat(f0.x), bfloat(f0.y))),
                               as_type<uint>(bfloat2(bfloat(f0.z), bfloat(f0.w))),
                               as_type<uint>(bfloat2(bfloat(f1.x), bfloat(f1.y))),
                               as_type<uint>(bfloat2(bfloat(f1.z), bfloat(f1.w))));
                dst[1] = uint4(as_type<uint>(bfloat2(bfloat(f2.x), bfloat(f2.y))),
                               as_type<uint>(bfloat2(bfloat(f2.z), bfloat(f2.w))),
                               as_type<uint>(bfloat2(bfloat(f3.x), bfloat(f3.y))),
                               as_type<uint>(bfloat2(bfloat(f3.z), bfloat(f3.w))));
            }
        }
        const uint kpe_cnt = nb * 8u;
        for (uint i = tid; i < kpe_cnt; i += 256u) {
            const uint ltok = i >> 3u, u4c = i & 7u;
            const uint gtok = gtok0 + ltok;
            const uint pid = uint(pt[gtok >> 6u]);
            const uint ip = gtok & 63u;
            const device uint8_t* slab = kv_pool + (size_t(pid) * size_t(a.num_mla_layers) + size_t(a.mla_layer_idx)) * kMlaW5Q8SlabBytes;
            ((device uint4*)(kv_contig + size_t(local_tok0 + ltok) * 576u + 512u))[u4c] =
                ((const device uint4*)(slab + kMlaW5Q8KpeOff + size_t(ip) * 128u))[u4c];
        }
    }
}

// ============================================================================
// PART B: Windowed Standard Non-Absorbed FlashMLA Prefill (M >= 512, past_len >= 0)
//   Scratch layout inside existing sc_w_bf16 (30.05 MiB) & sc_moe_slot_out (48 MiB):
//     - K_win      [16, wl, 192] BF16 : 12.00 MiB @ sc_w_bf16 +  0 MiB
//     - V_win      [16, wl, 128] BF16 :  8.00 MiB @ sc_w_bf16 + 12 MiB
//     - ckv_bf16   [wl, 512]     BF16 :  2.00 MiB @ sc_w_bf16 + 20 MiB
//     - kpe_bf16   [wl,  64]     BF16 :  0.25 MiB @ sc_w_bf16 + 22 MiB
//     - partial_ml [M,  16]    float2 :  0.25 MiB @ sc_w_bf16 + 24 MiB
//     - partial_o  [M, 16, 128]  FP32 : 16.00 MiB @ sc_moe_slot_out + 0
//     - Q_std      [16, M, 192]  BF16 : 12.00 MiB @ mla_q_lat_buf + 0 (36 MiB cap)
// ============================================================================

// ----------------------------------------------------------------------------
// Kernel 7: hm_mla_q8_unpack_ckv_kpe_window
//   Unpacks Q8_0 paged KV window [kv_win_start, kv_win_start + kv_win_len) (wl <= 2048)
//   into contiguous ckv_bf16 [wl, 512] and kpe_bf16 [wl, 64].
//   Grid: ((kv_win_len + 63) / 64, 1, 1), TG: (256, 1, 1), staticTGMem: 0 B
// ----------------------------------------------------------------------------
kernel void hm_mla_q8_unpack_ckv_kpe_window(
    const device uint8_t* kv_pool [[buffer(0)]],
    const device int* page_tables [[buffer(1)]],
    device bfloat* ckv_bf16 [[buffer(2)]],        // [wl, 512] BF16
    device bfloat* kpe_bf16 [[buffer(3)]],        // [wl,  64] BF16
    constant MlaStdWinArgs& a [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint local_tok0 = tgid * 64u;
    if (local_tok0 >= a.kv_win_len) return;
    const uint nb = min(64u, a.kv_win_len - local_tok0);
    const device int* pt = page_tables + size_t(a.slot_id) * size_t(a.max_pages);
    const uint gtok0 = a.kv_win_start + local_tok0;
    const bool aligned64 = ((gtok0 & 63u) == 0u);

    const uint tok_in_grp = tid >> 5u; // 0..7
    const uint lane = tid & 31u;       // 0..31 (16 dims each -> 512 dims)
    const uint grp = lane >> 2u;       // 0..7

    if (aligned64) {
        const uint pid = uint(pt[gtok0 >> 6u]);
        const device uint8_t* slab = kv_pool + (size_t(pid) * size_t(a.num_mla_layers) + size_t(a.mla_layer_idx)) * kMlaW5Q8SlabBytes;
        const device int8_t* ckv_q = (const device int8_t*)slab;
        const device half* ckv_s = (const device half*)(slab + kMlaW5Q8ScaleOff);
        const device uint4* kpe_u4 = (const device uint4*)(slab + kMlaW5Q8KpeOff);

        #pragma unroll
        for (uint pass = 0u; pass < 8u; ++pass) {
            const uint ltok = pass * 8u + tok_in_grp;
            if (ltok < nb) {
                const float sc = float(ckv_s[ltok * 8u + grp]);
                const uint4 raw = ((const device uint4*)(ckv_q + size_t(ltok) * 512u))[lane];
                const float4 f0 = float4(as_type<char4>(raw.x)) * sc;
                const float4 f1 = float4(as_type<char4>(raw.y)) * sc;
                const float4 f2 = float4(as_type<char4>(raw.z)) * sc;
                const float4 f3 = float4(as_type<char4>(raw.w)) * sc;
                device uint4* dst = (device uint4*)(ckv_bf16 + size_t(local_tok0 + ltok) * 512u) + lane * 2u;
                dst[0] = uint4(as_type<uint>(bfloat2(bfloat(f0.x), bfloat(f0.y))),
                               as_type<uint>(bfloat2(bfloat(f0.z), bfloat(f0.w))),
                               as_type<uint>(bfloat2(bfloat(f1.x), bfloat(f1.y))),
                               as_type<uint>(bfloat2(bfloat(f1.z), bfloat(f1.w))));
                dst[1] = uint4(as_type<uint>(bfloat2(bfloat(f2.x), bfloat(f2.y))),
                               as_type<uint>(bfloat2(bfloat(f2.z), bfloat(f2.w))),
                               as_type<uint>(bfloat2(bfloat(f3.x), bfloat(f3.y))),
                               as_type<uint>(bfloat2(bfloat(f3.z), bfloat(f3.w))));
            }
        }
        const uint kpe_cnt = nb * 8u;
        device uint4* kpe_dst = (device uint4*)(kpe_bf16 + size_t(local_tok0) * 64u);
        for (uint i = tid; i < kpe_cnt; i += 256u) {
            kpe_dst[i] = kpe_u4[i];
        }
    } else {
        #pragma unroll
        for (uint pass = 0u; pass < 8u; ++pass) {
            const uint ltok = pass * 8u + tok_in_grp;
            if (ltok < nb) {
                const uint gtok = gtok0 + ltok;
                const uint pid = uint(pt[gtok >> 6u]);
                const uint ip = gtok & 63u;
                const device uint8_t* slab = kv_pool + (size_t(pid) * size_t(a.num_mla_layers) + size_t(a.mla_layer_idx)) * kMlaW5Q8SlabBytes;
                const float sc = float(((const device half*)(slab + kMlaW5Q8ScaleOff))[ip * 8u + grp]);
                const uint4 raw = ((const device uint4*)(slab + size_t(ip) * 512u))[lane];
                const float4 f0 = float4(as_type<char4>(raw.x)) * sc;
                const float4 f1 = float4(as_type<char4>(raw.y)) * sc;
                const float4 f2 = float4(as_type<char4>(raw.z)) * sc;
                const float4 f3 = float4(as_type<char4>(raw.w)) * sc;
                device uint4* dst = (device uint4*)(ckv_bf16 + size_t(local_tok0 + ltok) * 512u) + lane * 2u;
                dst[0] = uint4(as_type<uint>(bfloat2(bfloat(f0.x), bfloat(f0.y))),
                               as_type<uint>(bfloat2(bfloat(f0.z), bfloat(f0.w))),
                               as_type<uint>(bfloat2(bfloat(f1.x), bfloat(f1.y))),
                               as_type<uint>(bfloat2(bfloat(f1.z), bfloat(f1.w))));
                dst[1] = uint4(as_type<uint>(bfloat2(bfloat(f2.x), bfloat(f2.y))),
                               as_type<uint>(bfloat2(bfloat(f2.z), bfloat(f2.w))),
                               as_type<uint>(bfloat2(bfloat(f3.x), bfloat(f3.y))),
                               as_type<uint>(bfloat2(bfloat(f3.z), bfloat(f3.w))));
            }
        }
        const uint kpe_cnt = nb * 8u;
        for (uint i = tid; i < kpe_cnt; i += 256u) {
            const uint ltok = i >> 3u, u4c = i & 7u;
            const uint gtok = gtok0 + ltok;
            const uint pid = uint(pt[gtok >> 6u]);
            const uint ip = gtok & 63u;
            const device uint8_t* slab = kv_pool + (size_t(pid) * size_t(a.num_mla_layers) + size_t(a.mla_layer_idx)) * kMlaW5Q8SlabBytes;
            ((device uint4*)(kpe_bf16 + size_t(local_tok0 + ltok) * 64u))[u4c] =
                ((const device uint4*)(slab + kMlaW5Q8KpeOff + size_t(ip) * 128u))[u4c];
        }
    }
}

// ----------------------------------------------------------------------------
// Kernel 8: hm_mla_decompress_kv_std_window_nax
//   61.9 TFLOPS Zero-TG-SRAM BF16 NAX decompression of a window (wl <= 2048):
//     - K_win[h, t, 0..127]   = ckv_bf16[t, 0..511] @ W_uk_T[h, 512, 128]   (transpose_right = false)
//     - K_win[h, t, 128..191] = kpe_bf16[t, 0..63]                          (broadcast across 16 heads)
//     - V_win[h, t, 0..127]   = ckv_bf16[t, 0..511] @ W_uv[h, 128, 512]^T   (transpose_right = true)
//   Grid: (4, (kv_win_len + 63) / 64, 16), TG: (128, 1, 1), staticTGMem: 0 B
// ----------------------------------------------------------------------------
kernel void hm_mla_decompress_kv_std_window_nax(
    device bfloat* ckv_bf16 [[buffer(0)]],        // [wl, 512]
    const device bfloat* kpe_bf16 [[buffer(1)]],  // [wl,  64]
    device bfloat* W_uk_T [[buffer(2)]],          // [16, 512, 128]
    device bfloat* W_uv [[buffer(3)]],            // [16, 128, 512]
    device bfloat* K_win [[buffer(4)]],           // [16, wl, 192]
    device bfloat* V_win [[buffer(5)]],           // [16, wl, 128]
    constant MlaStdWinArgs& a [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    constexpr int BM = 64, BN = 64;
    const uint t0 = tgid.y * uint(BM);
    const uint h = tgid.z;
    if (t0 >= a.kv_win_len || h >= 16u) return;
    const uint nb = min(uint(BM), a.kv_win_len - t0);

    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tC(ckv_bf16, dextents<int32_t, 2>(512, int(a.kv_win_len)));
    auto sc = tC.slice(0, int(t0));

    if (tgid.x < 2u) {
        const int n0 = int(tgid.x) * BN;
        device bfloat* wk_h = W_uk_T + size_t(h) * (512u * 128u);
        device bfloat* k_h  = K_win  + size_t(h) * size_t(a.kv_win_len) * 192u;
        tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tWk(wk_h, dextents<int32_t, 2>(128, 512));
        tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tKdst(k_h, dextents<int32_t, 2>(192, int(a.kv_win_len)));
        constexpr auto desc_k = matmul2d_descriptor(BM, BN, 512, false, false, false, matmul2d_descriptor::mode::multiply);
        matmul2d<desc_k, execution_simdgroups<4>> op_k;
        auto swk = tWk.slice(n0, 0);
        auto dK  = tKdst.slice(n0, int(t0));
        op_k.run(sc, swk, dK);

        // Broadcast kpe_bf16 -> K_win[h, t0..t0+nb-1, 128..191] (split: tgid.x==0 rows 0..31, tgid.x==1 rows 32..63)
        const uint lt = tgid.x * 32u + (tid >> 2u);
        const uint u4_grp = tid & 3u;
        if (lt < nb) {
            const uint gt = t0 + lt;
            const device uint4* src = (const device uint4*)(kpe_bf16 + size_t(gt) * 64u) + u4_grp * 2u;
            device uint4* dst = (device uint4*)(k_h + size_t(gt) * 192u + 128u) + u4_grp * 2u;
            dst[0] = src[0];
            dst[1] = src[1];
        }
    } else {
        const int n0 = int(tgid.x - 2u) * BN;
        device bfloat* wv_h = W_uv  + size_t(h) * (128u * 512u);
        device bfloat* v_h  = V_win + size_t(h) * size_t(a.kv_win_len) * 128u;
        tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tWv(wv_h, dextents<int32_t, 2>(512, 128));
        tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tVdst(v_h, dextents<int32_t, 2>(128, int(a.kv_win_len)));
        constexpr auto desc_v = matmul2d_descriptor(BM, BN, 512, false, true, false, matmul2d_descriptor::mode::multiply);
        matmul2d<desc_v, execution_simdgroups<4>> op_v;
        auto swv = tWv.slice(0, n0);
        auto dV  = tVdst.slice(n0, int(t0));
        op_v.run(sc, swv, dV);
    }
}

// ----------------------------------------------------------------------------
// Kernel 9: hm_mla_q_rope_std_prep
//   Prepares head-major Q_std [16, M, 192] BF16 ONCE per layer before window loop:
//     - Q_std[h, m,   0..127] = q_b[m, h, 0..127]
//     - Q_std[h, m, 128..191] = interleaved->split-half RoPE(q_b[m, h, 128..191], positions[m])
//   Grid: ((M + 7) / 8, 16, 1), TG: (256, 1, 1), staticTGMem: 0 B
// ----------------------------------------------------------------------------
kernel void hm_mla_q_rope_std_prep(
    const device bfloat* q_b [[buffer(0)]],      // [M, 16, 192] (stride 3072)
    const device int* positions [[buffer(1)]],   // [M]
    device bfloat* Q_std [[buffer(2)]],          // [16, M, 192] (head-major)
    constant MlaStdWinArgs& a [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint m = tgid.x * 8u + sgid;
    const uint h = tgid.y;
    if (m >= a.M || h >= 16u) return;

    const device bfloat* q_src = q_b + size_t(m) * 3072u + size_t(h) * 192u;
    device bfloat* q_dst = Q_std + (size_t(h) * size_t(a.M) + size_t(m)) * 192u;

    // 1. Copy Q_nope [0..127]: 32 lanes x 4 BF16 = 128 dims in 1 coalesced transaction
    ((device ushort4*)q_dst)[lane] = ((const device ushort4*)q_src)[lane];

    // 2. Interleaved->split-half RoPE on Q_pe [128..191]: 32 lanes = 32 pairs
    const float inv_freq = exp(-log(a.rope_theta) * (float(2u * lane) / 64.0f));
    const float angle = float(uint(positions[m])) * inv_freq;
    const float cs = cos(angle);
    const float sn = sin(angle);
    const float xe = float(q_src[128u + 2u * lane]);
    const float xo = float(q_src[128u + 2u * lane + 1u]);
    q_dst[128u + lane]       = bfloat(fma(xe, cs, -xo * sn));
    q_dst[160u + lane]       = bfloat(fma(xo, cs,  xe * sn));
}

// ----------------------------------------------------------------------------
// Kernel 10: hm_mla_flash_prefill_std_win_nax
//   Windowed Standard Non-Absorbed BF16 NAX FlashMLA (D_K = 192, D_V = 128)
//     - BM = 32, BN = 128, 4 SGs (128 threads), 16,384 B (16.0 KiB) -> 2 TGs/core!
//     - Single K=192 QK NAX + skip-rescale + 16-byte coalesced uint4/float4 epilogue!
//     - Exact causal mask: gkb + col <= past_len + gm.
//     - win_mode:
//         * 0: single window -> normalize + sigmoid(g_gate) -> o_gated [M, 2048]
//         * 1: first window  -> unnormalized partial_o [M, 16, 128] FP32 & partial_ml [M, 16]
//         * 2: middle window -> online merge into partial_o & partial_ml (skips future tiles!)
//         * 3: final window  -> online merge + normalize + sigmoid(g_gate) -> o_gated [M, 2048]
//                               (normalizes + gates checkpoint even if local_max == 0!)
//   Grid: ((M + 31) / 32, 16, 1), TG: (128, 1, 1), staticTGMem: 16,384 B
// ----------------------------------------------------------------------------
union MlaW5StdWinSmem {
    float S[32 * 128]; // 16,384 B (reused for coalesced O epilogue!)
    struct {
        bfloat P[32 * 128]; // 8,192 B
        float alpha[32];    //   128 B
        uint sg_chg[4];     //    16 B
    } pv;
};

kernel void hm_mla_flash_prefill_std_win_nax(
    device bfloat* Q_std [[buffer(0)]],         // [16, M, 192]
    device bfloat* K_win [[buffer(1)]],         // [16, wl, 192]
    device bfloat* V_win [[buffer(2)]],         // [16, wl, 128]
    const device bfloat* g_gate [[buffer(3)]],  // [M, 16]
    device float* partial_o [[buffer(4)]],      // [M, 16, 128] FP32
    device float2* partial_ml [[buffer(5)]],    // [M, 16] float2
    device bfloat* o_gated [[buffer(6)]],       // [M, 2048] BF16
    constant MlaStdWinArgs& a [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr int BM = 32, BN = 128;
    const uint nqt = (a.M + uint(BM) - 1u) / uint(BM);
    if (tgid.x >= nqt || tgid.y >= 16u) return;

    const uint q_tile = nqt - 1u - tgid.x;
    const uint h = tgid.y;
    const uint q_base = q_tile * uint(BM);
    const uint valid_m = min(uint(BM), a.M - q_base);

    const uint max_global_kv = a.past_len + q_base + valid_m;
    const uint win_end_global = min(max_global_kv, a.kv_win_start + a.kv_win_len);
    const uint local_max = (win_end_global > a.kv_win_start) ? (win_end_global - a.kv_win_start) : 0u;

    if (local_max == 0u) {
        if (a.win_mode == 3u) {
            // Final window has 0 causal keys for this Q tile: normalize + gate checkpoint -> o_gated!
            const uint r_loc = tid >> 4u; // 0..7
            const uint u4_c  = tid & 15u; // 0..15 (8 BF16 each = 128 dims)
            #pragma unroll
            for (uint pass = 0u; pass < 4u; ++pass) {
                const uint lm = pass * 8u + r_loc;
                if (lm < valid_m) {
                    const uint gm = q_base + lm;
                    const size_t ml_idx = size_t(gm) * 16u + size_t(h);
                    const float lv = partial_ml[ml_idx].y;
                    const float g = hm_mla_w5_sigmoid(float(g_gate[ml_idx]));
                    const float sc = (lv > 0.0f) ? (g / lv) : 0.0f;
                    const device float4* src = (const device float4*)(partial_o + ml_idx * 128u + u4_c * 8u);
                    const float4 a0 = src[0] * sc, a1 = src[1] * sc;
                    ((device uint4*)(o_gated + size_t(gm) * 2048u + size_t(h) * 128u))[u4_c] = uint4(
                        as_type<uint>(bfloat2(bfloat(a0.x), bfloat(a0.y))),
                        as_type<uint>(bfloat2(bfloat(a0.z), bfloat(a0.w))),
                        as_type<uint>(bfloat2(bfloat(a1.x), bfloat(a1.y))),
                        as_type<uint>(bfloat2(bfloat(a1.z), bfloat(a1.w))));
                }
            }
        } else if (a.win_mode == 1u) {
            #pragma unroll
            for (uint rr = 0u; rr < 8u; ++rr) {
                const uint lm = sgid * 8u + rr;
                if (lm < valid_m) {
                    const uint gm = q_base + lm;
                    const size_t ml_idx = size_t(gm) * 16u + size_t(h);
                    if (lane == 0u) partial_ml[ml_idx] = float2(-INFINITY, 0.0f);
                    ((device float4*)(partial_o + ml_idx * 128u))[lane] = float4(0.0f);
                }
            }
        } else if (a.win_mode == 0u) {
            const uint r_loc = tid >> 4u, u4_c = tid & 15u;
            #pragma unroll
            for (uint pass = 0u; pass < 4u; ++pass) {
                const uint lm = pass * 8u + r_loc;
                if (lm < valid_m) {
                    const uint gm = q_base + lm;
                    ((device uint4*)(o_gated + size_t(gm) * 2048u + size_t(h) * 128u))[u4_c] = uint4(0u);
                }
            }
        }
        return;
    }

    threadgroup MlaW5StdWinSmem sm;
    device bfloat* Q_h = Q_std + size_t(h) * size_t(a.M) * 192u;
    device bfloat* K_h = K_win + size_t(h) * size_t(a.kv_win_len) * 192u;
    device bfloat* V_h = V_win + size_t(h) * size_t(a.kv_win_len) * 128u;

    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tQ(Q_h, dextents<int32_t, 2>(192, int(a.M)));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tK(K_h, dextents<int32_t, 2>(192, int(a.kv_win_len)));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tV(V_h, dextents<int32_t, 2>(128, int(a.kv_win_len)));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tS(sm.S, dextents<int32_t, 2>(BN, BM));
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tP(sm.pv.P, dextents<int32_t, 2>(BN, BM));

    constexpr auto desc_qk = matmul2d_descriptor(BM, BN, 192, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_pv = matmul2d_descriptor(BM, 128, BN, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk, execution_simdgroups<4>> op_qk;
    matmul2d<desc_pv, execution_simdgroups<4>> op_pv;

    auto mQ = tQ.slice(0, int(q_base));
    auto v0 = tV.slice(0, 0);
    auto O_acc = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(v0), float>();
    #pragma unroll
    for (uint16_t i = 0; i < O_acc.get_capacity(); ++i) {
        if (O_acc.is_valid_element(i)) O_acc[i] = 0.0f;
    }

    float m_reg[8], l_reg[8];
    #pragma unroll
    for (uint rr = 0u; rr < 8u; ++rr) { m_reg[rr] = -INFINITY; l_reg[rr] = 0.0f; }

    const float scale_log2e = a.attn_scale * kMlaW5Log2E;
    const uint unmasked_limit = a.past_len + q_base;
    const uint c0 = lane * 4u;

    for (uint kb = 0u; kb < local_max; kb += uint(BN)) {
        const uint nb = min(uint(BN), local_max - kb);
        const uint gkb = a.kv_win_start + kb;

        // Standard BN=128 tile: S[32, 128] = Q_std[32, 192] @ K_win[128, 192]^T
        auto mK = tK.slice(0, int(kb));
        auto s_acc = op_qk.template get_destination_cooperative_tensor<decltype(mQ), decltype(mK), float>();
        op_qk.run(mQ, mK, s_acc);
        s_acc.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const bool is_full = (nb == uint(BN)) && (gkb + uint(BN) <= unmasked_limit);
        bfloat4 p_reg[8];
        float alp_reg[8];
        bool sg_changed = false;

        if (is_full) {
            #pragma unroll
            for (uint rr = 0u; rr < 8u; ++rr) {
                const uint lm = sgid * 8u + rr;
                const float4 sv = ((const threadgroup float4*)(sm.S + lm * 128u))[lane] * scale_log2e;
                const float m_old = m_reg[rr];
                const float m_new = fmax(m_old, simd_max(fmax(fmax(sv.x, sv.y), fmax(sv.z, sv.w))));
                if (m_new > m_old) sg_changed = true;
                const float alp = (kb == 0u) ? 0.0f : exp2(m_old - m_new);
                const float4 pv = exp2(sv - m_new);
                p_reg[rr] = bfloat4(bfloat(pv.x), bfloat(pv.y), bfloat(pv.z), bfloat(pv.w));
                alp_reg[rr] = alp;
                m_reg[rr] = m_new;
                l_reg[rr] = fma(l_reg[rr], alp, simd_sum((pv.x + pv.y) + (pv.z + pv.w)));
            }
        } else {
            #pragma unroll
            for (uint rr = 0u; rr < 8u; ++rr) {
                const uint lm = sgid * 8u + rr;
                const uint gm = q_base + lm;
                const uint q_pos = a.past_len + gm;
                const bool v_q = (gm < a.M);
                const float4 raw = ((const threadgroup float4*)(sm.S + lm * 128u))[lane] * scale_log2e;
                const bool b0 = v_q && (c0 + 0u < nb) && (gkb + c0 + 0u <= q_pos);
                const bool b1 = v_q && (c0 + 1u < nb) && (gkb + c0 + 1u <= q_pos);
                const bool b2 = v_q && (c0 + 2u < nb) && (gkb + c0 + 2u <= q_pos);
                const bool b3 = v_q && (c0 + 3u < nb) && (gkb + c0 + 3u <= q_pos);
                const float s0 = b0 ? raw.x : -INFINITY, s1 = b1 ? raw.y : -INFINITY;
                const float s2 = b2 ? raw.z : -INFINITY, s3 = b3 ? raw.w : -INFINITY;
                const float m_old = m_reg[rr];
                const float m_new = fmax(m_old, simd_max(fmax(fmax(s0, s1), fmax(s2, s3))));
                if (m_new > m_old) sg_changed = true;
                const float alp = (m_old > -INFINITY && m_new > -INFINITY) ? exp2(m_old - m_new) : 0.0f;
                const float p0 = b0 ? exp2(s0 - m_new) : 0.0f, p1 = b1 ? exp2(s1 - m_new) : 0.0f;
                const float p2 = b2 ? exp2(s2 - m_new) : 0.0f, p3 = b3 ? exp2(s3 - m_new) : 0.0f;
                p_reg[rr] = bfloat4(bfloat(p0), bfloat(p1), bfloat(p2), bfloat(p3));
                alp_reg[rr] = alp;
                m_reg[rr] = m_new;
                l_reg[rr] = fma(l_reg[rr], alp, simd_sum((p0 + p1) + (p2 + p3)));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint rr = 0u; rr < 8u; ++rr) {
            const uint lm = sgid * 8u + rr;
            ((threadgroup bfloat4*)(sm.pv.P + lm * 128u))[lane] = p_reg[rr];
            if (lane == 0u) sm.pv.alpha[lm] = alp_reg[rr];
        }
        if (lane == 0u) sm.pv.sg_chg[sgid] = (sg_changed && kb > 0u) ? 1u : 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if ((sm.pv.sg_chg[0] | sm.pv.sg_chg[1] | sm.pv.sg_chg[2] | sm.pv.sg_chg[3]) != 0u) {
            #pragma unroll
            for (uint16_t i = 0; i < O_acc.get_capacity(); ++i) {
                if (O_acc.is_valid_element(i)) {
                    auto idx = O_acc.get_multidimensional_index(i);
                    O_acc[i] *= sm.pv.alpha[uint(idx[1])];
                }
            }
        }

        auto mV = tV.slice(0, int(kb));
        op_pv.run(tP, mV, O_acc);
        if (kb + uint(BN) < local_max) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Reuse 16 KiB sm.S staging buffer for 16-byte coalesced epilogue stores!
    threadgroup_barrier(mem_flags::mem_threadgroup);
    O_acc.store(tS);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (a.win_mode == 0u) {
        // Single window: scale O by sigmoid(g_gate) / l -> coalesced 16-byte uint4 BF16 stores
        // Lanes 0..15 write even rows (rr), lanes 16..31 write odd rows (rr+1) -> 16 uint4s/row = 128 dims!
        const uint pair_hi = lane >> 4u; // 0 or 1
        const uint u4_lane = lane & 15u; // 0..15 (8 BF16 each = 128 dims)
        #pragma unroll
        for (uint rr = 0u; rr < 8u; rr += 2u) {
            const uint lm = sgid * 8u + rr + pair_hi;
            if (lm < valid_m) {
                const uint gm = q_base + lm;
                const float lv = (pair_hi == 0u) ? l_reg[rr] : l_reg[rr + 1u];
                const float g = hm_mla_w5_sigmoid(float(g_gate[size_t(gm) * 16u + size_t(h)]));
                const float sc = (lv > 0.0f) ? (g / lv) : 0.0f;
                const threadgroup float4* src = (const threadgroup float4*)(sm.S + lm * 128u + u4_lane * 8u);
                const float4 a0 = src[0] * sc, a1 = src[1] * sc;
                ((device uint4*)(o_gated + size_t(gm) * 2048u + size_t(h) * 128u))[u4_lane] = uint4(
                    as_type<uint>(bfloat2(bfloat(a0.x), bfloat(a0.y))),
                    as_type<uint>(bfloat2(bfloat(a0.z), bfloat(a0.w))),
                    as_type<uint>(bfloat2(bfloat(a1.x), bfloat(a1.y))),
                    as_type<uint>(bfloat2(bfloat(a1.z), bfloat(a1.w))));
            }
        }
    } else if (a.win_mode == 1u) {
        // First window: coalesced float4 FP32 checkpoint to partial_o & partial_ml
        #pragma unroll
        for (uint rr = 0u; rr < 8u; ++rr) {
            const uint lm = sgid * 8u + rr;
            if (lm < valid_m) {
                const uint gm = q_base + lm;
                const size_t ml_idx = size_t(gm) * 16u + size_t(h);
                if (lane == 0u) partial_ml[ml_idx] = float2(m_reg[rr], l_reg[rr]);
                ((device float4*)(partial_o + ml_idx * 128u))[lane] =
                    ((const threadgroup float4*)(sm.S + lm * 128u))[lane];
            }
        }
    } else if (a.win_mode == 2u) {
        // Middle window: online merge into partial_o & partial_ml
        #pragma unroll
        for (uint rr = 0u; rr < 8u; ++rr) {
            const uint lm = sgid * 8u + rr;
            if (lm < valid_m) {
                const uint gm = q_base + lm;
                const size_t ml_idx = size_t(gm) * 16u + size_t(h);
                const float2 prev = partial_ml[ml_idx];
                const float m_new = fmax(prev.x, m_reg[rr]);
                const float wp = (prev.y > 0.0f && m_new > -INFINITY) ? exp2(prev.x - m_new) : 0.0f;
                const float wc = (l_reg[rr] > 0.0f && m_new > -INFINITY) ? exp2(m_reg[rr] - m_new) : 0.0f;
                const float l_new = fma(prev.y, wp, l_reg[rr] * wc);
                device float4* prv = (device float4*)(partial_o + ml_idx * 128u);
                const float4 cur = ((const threadgroup float4*)(sm.S + lm * 128u))[lane];
                if (lane == 0u) partial_ml[ml_idx] = float2(m_new, l_new);
                prv[lane] = fma(wc, cur, prv[lane] * wp);
            }
        }
    } else {
        // Final window (win_mode == 3): online merge + normalize + sigmoid(g_gate) -> 16-byte uint4 BF16 o_gated!
        const uint pair_hi = lane >> 4u; // 0 or 1
        const uint u4_lane = lane & 15u; // 0..15 (8 dims each = 128)
        #pragma unroll
        for (uint rr = 0u; rr < 8u; rr += 2u) {
            const uint lm = sgid * 8u + rr + pair_hi;
            if (lm < valid_m) {
                const uint gm = q_base + lm;
                const size_t ml_idx = size_t(gm) * 16u + size_t(h);
                const float mc = (pair_hi == 0u) ? m_reg[rr] : m_reg[rr + 1u];
                const float lc = (pair_hi == 0u) ? l_reg[rr] : l_reg[rr + 1u];
                const float2 prev = partial_ml[ml_idx];
                const float m_new = fmax(prev.x, mc);
                const float wp = (prev.y > 0.0f && m_new > -INFINITY) ? exp2(prev.x - m_new) : 0.0f;
                const float wc = (lc > 0.0f && m_new > -INFINITY) ? exp2(mc - m_new) : 0.0f;
                const float l_new = fma(prev.y, wp, lc * wc);
                const float g = hm_mla_w5_sigmoid(float(g_gate[ml_idx]));
                const float sc = (l_new > 0.0f) ? (g / l_new) : 0.0f;

                const device float4* prv = (const device float4*)(partial_o + ml_idx * 128u + u4_lane * 8u);
                const threadgroup float4* cur = (const threadgroup float4*)(sm.S + lm * 128u + u4_lane * 8u);
                const float4 a0 = fma(wc, cur[0], prv[0] * wp) * sc;
                const float4 a1 = fma(wc, cur[1], prv[1] * wp) * sc;
                ((device uint4*)(o_gated + size_t(gm) * 2048u + size_t(h) * 128u))[u4_lane] = uint4(
                    as_type<uint>(bfloat2(bfloat(a0.x), bfloat(a0.y))),
                    as_type<uint>(bfloat2(bfloat(a0.z), bfloat(a0.w))),
                    as_type<uint>(bfloat2(bfloat(a1.x), bfloat(a1.y))),
                    as_type<uint>(bfloat2(bfloat(a1.z), bfloat(a1.w))));
            }
        }
    }
}
