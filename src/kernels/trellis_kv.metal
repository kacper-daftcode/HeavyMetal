#include <metal_stdlib>
#include "common.metal"

using namespace metal;

// ============================================================================
// Engine 4: 4-bit L=12 (128-state) Trellis-KV Quantizer + 1M Sparse QSA
//           Strictly <= 32,768 B TG-SRAM on Apple M5 Max
//
// Mathematical Architecture:
//   1. Orthogonal Rotation (FWHT-256):
//        x_rot = (1/16) * H_256 * (s (x) x),  s_i in {-1, +1}
//        inv:  x = s (x) ((1/16) * H_256 * x_rot)
//      Because Q_mat = (1/16) * H_256 * diag(s) is orthogonal:
//        (Q_mat q)^T (Q_mat k) == q^T k
//      Attention scores Q.K are computed directly in the rotated basis,
//      accumulating V_rot and applying ONE inverse FWHT-256 per Q head!
//
//   2. 128-State 4-bit Viterbi Trellis (132 B/vec = 33 x uint32):
//        - Header (word 0): low 16b = IEEE fp16 RMS scale; high 16b = s_0 (7b)
//        - Payload (words 1..32): 256 x 4-bit symbols u[0..255] (128 B)
//        - Transition: key_t = (s_t << 4) | u_t  (11b -> 2048-entry fp16 LUT)
//                      s_{t+1} = key_t & 0x7F    (7b -> 128 states)
//        - Predecessor of s_next: s_prev(p) = (p << 3) | (s_next >> 4), p in 0..15
//                                 key(p, s_next) = (p << 7) | s_next
//        - Key hardware wins:
//            (a) Register-resident codebook: thread `sn` only ever accesses
//                `lut[(p << 7) | sn]` for p=0..15 across all 256 steps!
//            (b) 4-bit packed backpointers (2 steps/byte): ALL 256 steps fit
//                in 16,384 B TG-SRAM -> single-pass exact Viterbi in ~18.1 KiB!
//            (c) 100% O(1) parallel decoding across 32 lanes: for t >= 2,
//                s_t = ((u[t-2] & 7) << 4) | u[t-1], fetched via 1-cycle
//                `simd_shuffle_up` from the neighboring lane!
//
//   3. 3-Path Block Deduplication + Split-K GQA-8 Attention:
//        - Paged head-major KV cache: each 4-token block = 528 B = 33 x uint4
//          (16-byte aligned for 100% coalesced 128-bit uint4 DRAM reads).
//        - 8 simdgroups (256 threads) decode all 4 K + 4 V vectors ONCE per
//          block in parallel (8 LUT lookups/thread) and share them across all
//          8 GQA Q heads x up to 4 deduplicated queries (32 Q heads/block!).
// ============================================================================

constant uint HM_TKV_VEC_U32 = 33u;
constant uint HM_TKV_BLOCK_U32 = 132u; // 4 tokens * 33 u32 = 528 B = 33 x uint4
constant uint HM_TKV_BLOCK_U4 = 33u;

// Nothing-up-my-sleeve SHA-256 IV constants: deterministic 256-bit Rademacher sign mask
constant uint HM_TKV_SIGN_MASK[8] = {
    0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
    0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
};

inline float hm_tkv_sign(uint idx) {
    uint bit = (HM_TKV_SIGN_MASK[idx >> 5u] >> (idx & 31u)) & 1u;
    return (bit != 0u) ? -1.0f : 1.0f;
}

inline float hm_tkv_sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

// Normalized 256-point Walsh-Hadamard transform (1/16 * H_256) in registers
// across 1 simdgroup (32 lanes x 8 elements = 256 elements). Zero TG-SRAM.
// Matches canonical iterative len = 1, 2, 4, 8, 16, 32, 64, 128 butterfly bit-for-bit.
inline void hm_tkv_hadamard256_sg(thread float v[8], uint lane) {
    // Stage 1: stride 1 (in-register)
    #pragma unroll
    for (uint i = 0u; i < 8u; i += 2u) {
        float a = v[i], b = v[i + 1u];
        v[i] = a + b;
        v[i + 1u] = a - b;
    }
    // Stage 2: stride 2 (in-register)
    #pragma unroll
    for (uint i = 0u; i < 8u; i += 4u) {
        float a0 = v[i],      b0 = v[i + 2u];
        float a1 = v[i + 1u], b1 = v[i + 3u];
        v[i]      = a0 + b0; v[i + 2u] = a0 - b0;
        v[i + 1u] = a1 + b1; v[i + 3u] = a1 - b1;
    }
    // Stage 3: stride 4 (in-register)
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        float a = v[i], b = v[i + 4u];
        v[i] = a + b;
        v[i + 4u] = a - b;
    }
    // Stages 4..8: strides 8, 16, 32, 64, 128 across 32 lanes via simd_shuffle_xor
    #pragma unroll
    for (uint mask = 1u; mask <= 16u; mask <<= 1u) {
        const bool upper = (lane & mask) != 0u;
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            float cur = v[i];
            float other = simd_shuffle_xor(cur, ushort(mask));
            v[i] = upper ? (other - cur) : (cur + other);
        }
    }
    // Normalize by 1/sqrt(256) = 1/16 = 0.0625f (exact power of 2)
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        v[i] *= 0.0625f;
    }
}

// Forward orthogonal transform: y = (1/16) * H_256 * (s (x) x)
inline void hm_tkv_fwht256_fwd_sg(thread float v[8], uint lane) {
    const uint base = lane * 8u;
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        v[i] *= hm_tkv_sign(base + i);
    }
    hm_tkv_hadamard256_sg(v, lane);
}

// Inverse orthogonal transform: x = s (x) ((1/16) * H_256 * y)
inline void hm_tkv_fwht256_inv_sg(thread float v[8], uint lane) {
    hm_tkv_hadamard256_sg(v, lane);
    const uint base = lane * 8u;
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        v[i] *= hm_tkv_sign(base + i);
    }
}

// Load 8 BF16 elements for lane `lane` (elements lane*8 .. lane*8+7) into float[8]
inline void hm_tkv_load_bf16_8(const device bfloat* ptr, uint lane, thread float out[8]) {
    const device ushort* p = (const device ushort*)(ptr + lane * 8u);
    // Use coalesced uint4 load when 16-byte aligned (all head_dim=256 rows are 512 B aligned)
    if ((uintptr_t(ptr) & 15ul) == 0ul) {
        uint4 v4 = ((const device uint4*)ptr)[lane];
        out[0] = hm_bf16_to_f32(ushort(v4.x & 0xFFFFu));
        out[1] = hm_bf16_to_f32(ushort(v4.x >> 16u));
        out[2] = hm_bf16_to_f32(ushort(v4.y & 0xFFFFu));
        out[3] = hm_bf16_to_f32(ushort(v4.y >> 16u));
        out[4] = hm_bf16_to_f32(ushort(v4.z & 0xFFFFu));
        out[5] = hm_bf16_to_f32(ushort(v4.z >> 16u));
        out[6] = hm_bf16_to_f32(ushort(v4.w & 0xFFFFu));
        out[7] = hm_bf16_to_f32(ushort(v4.w >> 16u));
    } else {
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) out[i] = hm_bf16_to_f32(p[i]);
    }
}

// ============================================================================
// Kernel 1a / 1b: hm_trellis_kv_store_fused (128-thr prefill) &
//                 hm_trellis_kv_store_fused_small (512-thr low-latency MTP3)
//   Fused K & V encoder: BF16 -> FWHT-256 -> RMS -> 128-state 4-bit Viterbi
//   -> coalesced 33 x uint32 write into paged head-major cache.
//
//   Grid: (H_kv * 2, M, 1)  — tgid.x < H_kv encodes K, tgid.x >= H_kv encodes V
//   - Small M (<=16): 512 threads (4 threads/state, 2-cycle simd_shuffle_xor)
//                     minimizes single-wave latency (~49 us/L for M=4 MTP3!).
//   - Large M (>16):  128 threads (1 thread/state, 4-way ILP inner loop)
//                     maximizes multi-TG core throughput (~1M layer-tok/s!).
//   TG-SRAM: 18,608 B (18.17 KiB, strictly <= 32,768 B on Apple M5 Max!)
// ============================================================================
struct TrellisStoreArgs {
    uint M;
    uint H_kv;
    uint page_size;
    uint page_stride_u32;
    uint k_tok_stride;
    uint v_tok_stride;
    uint base_pos;
    uint use_positions;
};

// Throughput-optimized 128-thread kernel (1 thread/state, 4-way ILP) for prefill (M > 16)
kernel void hm_trellis_kv_store_fused(
    const device bfloat* K_in [[buffer(0)]],
    const device bfloat* V_in [[buffer(1)]],
    const device half* lut [[buffer(2)]],
    device uint* k_cache [[buffer(3)]],
    device uint* v_cache [[buffer(4)]],
    const device int* page_table [[buffer(5)]],
    const device uint* positions [[buffer(6)]],
    constant TrellisStoreArgs& a [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint m = tgid.y;
    if (m >= a.M || tgid.x >= a.H_kv * 2u) return;

    const bool is_v = (tgid.x >= a.H_kv);
    const uint h = is_v ? (tgid.x - a.H_kv) : tgid.x;
    const uint pos = (a.use_positions != 0u) ? positions[m] : (a.base_pos + m);
    const uint logical_page = pos / a.page_size;
    const uint slot_in_page = pos - logical_page * a.page_size;
    const int phys_page = page_table[logical_page];
    if (phys_page < 0) return;

    const size_t dst_off =
        size_t(phys_page) * size_t(a.page_stride_u32) +
        size_t(h) * size_t(a.page_size) * size_t(HM_TKV_VEC_U32) +
        size_t(slot_in_page) * size_t(HM_TKV_VEC_U32);
    device uint* dst = (is_v ? v_cache : k_cache) + dst_off;

    // Static TG-SRAM: 18,608 bytes (18.17 KiB, strictly <= 32,768 B M5 Max limit)
    threadgroup uchar tg_bp[128u * 128u];   // 16,384 B (4-bit backpointers, 2 steps/byte)
    threadgroup float tg_x[256u];           //  1,024 B (rotated normalized vector)
    threadgroup float tg_cost[2u][128u];    //  1,024 B (ping-pong FP32 Viterbi path costs)
    threadgroup float tg_min_val[4u];       //     16 B
    threadgroup uint  tg_min_idx[4u];       //     16 B
    threadgroup uint  tg_out[34u];          //    136 B (tg_out[33] = rms_bits)

    const uint sn = tid;
    float my_val[16];
    #pragma unroll
    for (uint p = 0u; p < 16u; ++p) {
        my_val[p] = float(lut[(p << 7u) | sn]);
    }

    if (sgid == 0u) {
        const device bfloat* src = is_v
            ? (V_in + size_t(m) * size_t(a.v_tok_stride) + size_t(h) * 256ul)
            : (K_in + size_t(m) * size_t(a.k_tok_stride) + size_t(h) * 256ul);
        float v[8];
        hm_tkv_load_bf16_8(src, lane, v);
        hm_tkv_fwht256_fwd_sg(v, lane);

        float ss = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) ss = fma(v[i], v[i], ss);
        float total_ss = simd_sum(ss);
        float rms_f = sqrt(total_ss * (1.0f / 256.0f) + 1e-8f);
        half rms_h = (total_ss == 0.0f) ? half(0.0f) : half(min(rms_f, 65504.0f));
        float rms_quant = float(rms_h);
        float inv_rms = (rms_quant > 0.0f) ? (1.0f / rms_quant) : 0.0f;

        if (lane == 0u) tg_out[33u] = uint(as_type<ushort>(rms_h));
        const uint base = lane * 8u;
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) tg_x[base + i] = v[i] * inv_rms;
    }

    tg_cost[0][sn] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tg_out[33u] == 0u) {
        if (tid < HM_TKV_VEC_U32) dst[tid] = 0u;
        return;
    }

    const uint base_sp = sn >> 4u;
    for (uint k = 0u; k < 128u; ++k) {
        // Even step t = 2*k (4-way parallel reduction for ILP across p = 0..15)
        const float x0 = tg_x[2u * k];
        float bc0 = 1e30f, bc1 = 1e30f, bc2 = 1e30f, bc3 = 1e30f;
        uint  bp0 = 0u,    bp1 = 4u,    bp2 = 8u,    bp3 = 12u;
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            float d0 = my_val[r]       - x0;
            float d1 = my_val[r + 4u]  - x0;
            float d2 = my_val[r + 8u]  - x0;
            float d3 = my_val[r + 12u] - x0;
            float c0 = fma(d0, d0, tg_cost[0][(r << 3u) | base_sp]);
            float c1 = fma(d1, d1, tg_cost[0][((r + 4u) << 3u) | base_sp]);
            float c2 = fma(d2, d2, tg_cost[0][((r + 8u) << 3u) | base_sp]);
            float c3 = fma(d3, d3, tg_cost[0][((r + 12u) << 3u) | base_sp]);
            if (c0 < bc0) { bc0 = c0; bp0 = r; }
            if (c1 < bc1) { bc1 = c1; bp1 = r + 4u; }
            if (c2 < bc2) { bc2 = c2; bp2 = r + 8u; }
            if (c3 < bc3) { bc3 = c3; bp3 = r + 12u; }
        }
        if (bc1 < bc0) { bc0 = bc1; bp0 = bp1; }
        if (bc3 < bc2) { bc2 = bc3; bp2 = bp3; }
        if (bc2 < bc0) { bc0 = bc2; bp0 = bp2; }
        const uint best_p0 = bp0;
        tg_cost[1][sn] = bc0;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Odd step t = 2*k + 1
        const float x1 = tg_x[2u * k + 1u];
        bc0 = 1e30f; bc1 = 1e30f; bc2 = 1e30f; bc3 = 1e30f;
        bp0 = 0u;    bp1 = 4u;    bp2 = 8u;    bp3 = 12u;
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            float d0 = my_val[r]       - x1;
            float d1 = my_val[r + 4u]  - x1;
            float d2 = my_val[r + 8u]  - x1;
            float d3 = my_val[r + 12u] - x1;
            float c0 = fma(d0, d0, tg_cost[1][(r << 3u) | base_sp]);
            float c1 = fma(d1, d1, tg_cost[1][((r + 4u) << 3u) | base_sp]);
            float c2 = fma(d2, d2, tg_cost[1][((r + 8u) << 3u) | base_sp]);
            float c3 = fma(d3, d3, tg_cost[1][((r + 12u) << 3u) | base_sp]);
            if (c0 < bc0) { bc0 = c0; bp0 = r; }
            if (c1 < bc1) { bc1 = c1; bp1 = r + 4u; }
            if (c2 < bc2) { bc2 = c2; bp2 = r + 8u; }
            if (c3 < bc3) { bc3 = c3; bp3 = r + 12u; }
        }
        if (bc1 < bc0) { bc0 = bc1; bp0 = bp1; }
        if (bc3 < bc2) { bc2 = bc3; bp2 = bp3; }
        if (bc2 < bc0) { bc0 = bc2; bp0 = bp2; }
        tg_cost[0][sn] = bc0;
        tg_bp[k * 128u + sn] = uchar(best_p0 | (bp0 << 4u));
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float my_c = tg_cost[0][sn];
    uint my_idx = sn;
    #pragma unroll
    for (uint offset = 16u; offset >= 1u; offset >>= 1u) {
        float oc = simd_shuffle_down(my_c, ushort(offset));
        uint oi = simd_shuffle_down(my_idx, ushort(offset));
        if (oc < my_c || (oc == my_c && oi < my_idx)) { my_c = oc; my_idx = oi; }
    }
    if (lane == 0u) {
        tg_min_val[sgid] = my_c;
        tg_min_idx[sgid] = my_idx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float best_v = tg_min_val[0];
        uint s = tg_min_idx[0];
        for (uint g = 1u; g < 4u; ++g) {
            if (tg_min_val[g] < best_v || (tg_min_val[g] == best_v && tg_min_idx[g] < s)) {
                best_v = tg_min_val[g];
                s = tg_min_idx[g];
            }
        }
        for (int w = 31; w >= 0; --w) {
            uint packed = 0u;
            #pragma unroll
            for (int j = 3; j >= 0; --j) {
                const uint k_pair = uint(w * 4 + j);
                uint u_odd = s & 0xFu;
                uint p_odd = (uint(tg_bp[k_pair * 128u + s]) >> 4u) & 0xFu;
                s = (p_odd << 3u) | (s >> 4u);

                uint u_even = s & 0xFu;
                uint p_even = uint(tg_bp[k_pair * 128u + s]) & 0xFu;
                s = (p_even << 3u) | (s >> 4u);

                const uint shift = uint(j) * 8u;
                packed |= (u_even << shift) | (u_odd << (shift + 4u));
            }
            tg_out[1u + uint(w)] = packed;
        }
        tg_out[0] = tg_out[33u] | ((s & 0x7Fu) << 16u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < HM_TKV_VEC_U32) dst[tid] = tg_out[tid];
}

// Low-latency 512-thread kernel (4 threads/state) for decode/MTP3 (M <= 16)
kernel void hm_trellis_kv_store_fused_small(
    const device bfloat* K_in [[buffer(0)]],
    const device bfloat* V_in [[buffer(1)]],
    const device half* lut [[buffer(2)]],
    device uint* k_cache [[buffer(3)]],
    device uint* v_cache [[buffer(4)]],
    const device int* page_table [[buffer(5)]],
    const device uint* positions [[buffer(6)]],
    constant TrellisStoreArgs& a [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint m = tgid.y;
    if (m >= a.M || tgid.x >= a.H_kv * 2u) return;

    const bool is_v = (tgid.x >= a.H_kv);
    const uint h = is_v ? (tgid.x - a.H_kv) : tgid.x;
    const uint pos = (a.use_positions != 0u) ? positions[m] : (a.base_pos + m);
    const uint logical_page = pos / a.page_size;
    const uint slot_in_page = pos - logical_page * a.page_size;
    const int phys_page = page_table[logical_page];
    if (phys_page < 0) return;

    const size_t dst_off =
        size_t(phys_page) * size_t(a.page_stride_u32) +
        size_t(h) * size_t(a.page_size) * size_t(HM_TKV_VEC_U32) +
        size_t(slot_in_page) * size_t(HM_TKV_VEC_U32);
    device uint* dst = (is_v ? v_cache : k_cache) + dst_off;

    // Static TG-SRAM: 18,608 bytes (18.17 KiB, strictly <= 32,768 B M5 Max limit)
    threadgroup uchar tg_bp[128u * 128u];   // 16,384 B (4-bit backpointers, 2 steps/byte)
    threadgroup float tg_x[256u];           //  1,024 B (rotated normalized vector)
    threadgroup float tg_cost[2u][128u];    //  1,024 B (ping-pong FP32 Viterbi path costs)
    threadgroup float tg_min_val[4u];       //     16 B
    threadgroup uint  tg_min_idx[4u];       //     16 B
    threadgroup uint  tg_out[34u];          //    136 B (tg_out[33] = rms_bits)

    // 1. Each thread owns state `sn = tid >> 2` (0..127) and 4 predecessors `p = q*4 + 0..3`!
    //    Preload ONLY 4 codebook floats into registers ONCE!
    const uint sn = tid >> 2u;
    const uint q = tid & 3u;
    const uint p_base = q * 4u;
    const float v0 = float(lut[((p_base + 0u) << 7u) | sn]);
    const float v1 = float(lut[((p_base + 1u) << 7u) | sn]);
    const float v2 = float(lut[((p_base + 2u) << 7u) | sn]);
    const float v3 = float(lut[((p_base + 3u) << 7u) | sn]);

    // 2. Simdgroup 0 loads 256 BF16 values coalesced, runs FWHT-256 in registers,
    //    computes fp16 RMS scale, and writes normalized x_rot into tg_x[0..255].
    if (sgid == 0u) {
        const device bfloat* src = is_v
            ? (V_in + size_t(m) * size_t(a.v_tok_stride) + size_t(h) * 256ul)
            : (K_in + size_t(m) * size_t(a.k_tok_stride) + size_t(h) * 256ul);
        float v[8];
        hm_tkv_load_bf16_8(src, lane, v);
        hm_tkv_fwht256_fwd_sg(v, lane);

        float ss = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) ss = fma(v[i], v[i], ss);
        float total_ss = simd_sum(ss);
        float rms_f = sqrt(total_ss * (1.0f / 256.0f) + 1e-8f);
        half rms_h = (total_ss == 0.0f) ? half(0.0f) : half(min(rms_f, 65504.0f));
        float rms_quant = float(rms_h);
        float inv_rms = (rms_quant > 0.0f) ? (1.0f / rms_quant) : 0.0f;

        if (lane == 0u) {
            tg_out[33u] = uint(as_type<ushort>(rms_h));
        }
        const uint base = lane * 8u;
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            tg_x[base + i] = v[i] * inv_rms;
        }
    }

    if (q == 0u) tg_cost[0][sn] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Fast path for exact zero vectors
    if (tg_out[33u] == 0u) {
        if (tid < HM_TKV_VEC_U32) dst[tid] = 0u;
        return;
    }

    // 3. Single-pass 256-step 4-way-parallel Viterbi DP (4 threads/state!)
    const uint base_sp = sn >> 4u;
    const uint sp0 = ((p_base + 0u) << 3u) | base_sp;
    const uint sp1 = ((p_base + 1u) << 3u) | base_sp;
    const uint sp2 = ((p_base + 2u) << 3u) | base_sp;
    const uint sp3 = ((p_base + 3u) << 3u) | base_sp;

    for (uint k = 0u; k < 128u; ++k) {
        // ---- Even step t = 2*k (read tg_cost[0], write tg_cost[1]) ----
        const float x0 = tg_x[2u * k];
        float d0 = v0 - x0, d1 = v1 - x0, d2 = v2 - x0, d3 = v3 - x0;
        float c0 = fma(d0, d0, tg_cost[0][sp0]);
        float c1 = fma(d1, d1, tg_cost[0][sp1]);
        float c2 = fma(d2, d2, tg_cost[0][sp2]);
        float c3 = fma(d3, d3, tg_cost[0][sp3]);
        uint p0 = p_base, p2 = p_base + 2u;
        if (c1 < c0) { c0 = c1; p0 = p_base + 1u; }
        if (c3 < c2) { c2 = c3; p2 = p_base + 3u; }
        if (c2 < c0) { c0 = c2; p0 = p2; }

        // 2-cycle SIMD reduction across the 4 adjacent lanes owning state `sn`
        float oc = simd_shuffle_xor(c0, 1);
        uint  op = simd_shuffle_xor(p0, 1);
        if (oc < c0 || (oc == c0 && op < p0)) { c0 = oc; p0 = op; }
        oc = simd_shuffle_xor(c0, 2);
        op = simd_shuffle_xor(p0, 2);
        if (oc < c0 || (oc == c0 && op < p0)) { c0 = oc; p0 = op; }

        const uint bp_even = p0;
        if (q == 0u) tg_cost[1][sn] = c0;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // ---- Odd step t = 2*k + 1 (read tg_cost[1], write tg_cost[0]) ----
        const float x1 = tg_x[2u * k + 1u];
        d0 = v0 - x1; d1 = v1 - x1; d2 = v2 - x1; d3 = v3 - x1;
        c0 = fma(d0, d0, tg_cost[1][sp0]);
        c1 = fma(d1, d1, tg_cost[1][sp1]);
        c2 = fma(d2, d2, tg_cost[1][sp2]);
        c3 = fma(d3, d3, tg_cost[1][sp3]);
        p0 = p_base; p2 = p_base + 2u;
        if (c1 < c0) { c0 = c1; p0 = p_base + 1u; }
        if (c3 < c2) { c2 = c3; p2 = p_base + 3u; }
        if (c2 < c0) { c0 = c2; p0 = p2; }

        oc = simd_shuffle_xor(c0, 1);
        op = simd_shuffle_xor(p0, 1);
        if (oc < c0 || (oc == c0 && op < p0)) { c0 = oc; p0 = op; }
        oc = simd_shuffle_xor(c0, 2);
        op = simd_shuffle_xor(p0, 2);
        if (oc < c0 || (oc == c0 && op < p0)) { c0 = oc; p0 = op; }

        if (q == 0u) {
            tg_cost[0][sn] = c0;
            tg_bp[k * 128u + sn] = uchar(bp_even | (p0 << 4u));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 4. Deterministic argmin over final costs tg_cost[0][0..127] (first 128 threads)
    if (tid < 128u) {
        float my_c = tg_cost[0][tid];
        uint my_idx = tid;
        #pragma unroll
        for (uint offset = 16u; offset >= 1u; offset >>= 1u) {
            float oc = simd_shuffle_down(my_c, ushort(offset));
            uint oi = simd_shuffle_down(my_idx, ushort(offset));
            if (oc < my_c || (oc == my_c && oi < my_idx)) {
                my_c = oc;
                my_idx = oi;
            }
        }
        if (lane == 0u) {
            tg_min_val[sgid] = my_c;
            tg_min_idx[sgid] = my_idx;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 5. Traceback t = 255 down to 0 on thread 0 -> packs 32 payload u32 + 1 header u32
    if (tid == 0u) {
        float best_v = tg_min_val[0];
        uint s = tg_min_idx[0];
        for (uint g = 1u; g < 4u; ++g) {
            if (tg_min_val[g] < best_v ||
                (tg_min_val[g] == best_v && tg_min_idx[g] < s)) {
                best_v = tg_min_val[g];
                s = tg_min_idx[g];
            }
        }

        for (int w = 31; w >= 0; --w) {
            uint packed = 0u;
            #pragma unroll
            for (int j = 3; j >= 0; --j) {
                const uint k_pair = uint(w * 4 + j);
                uint u_odd = s & 0xFu;
                uint p_odd = (uint(tg_bp[k_pair * 128u + s]) >> 4u) & 0xFu;
                s = (p_odd << 3u) | (s >> 4u);

                uint u_even = s & 0xFu;
                uint p_even = uint(tg_bp[k_pair * 128u + s]) & 0xFu;
                s = (p_even << 3u) | (s >> 4u);

                const uint shift = uint(j) * 8u;
                packed |= (u_even << shift) | (u_odd << (shift + 4u));
            }
            tg_out[1u + uint(w)] = packed;
        }
        tg_out[0] = tg_out[33u] | ((s & 0x7Fu) << 16u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 6. Coalesced 33 x uint32 write to paged KV cache
    if (tid < HM_TKV_VEC_U32) {
        dst[tid] = tg_out[tid];
    }
}

// ============================================================================
// Kernel 2: hm_trellis_kv_decode_debug
//   Decodes paged trellis-kv vectors back to BF16 or FP32 (with optional
//   inverse FWHT-256) using the 32-lane O(1) parallel decoder.
//   Grid: (H_kv, M, 1), TG: (32, 1, 1)
// ============================================================================
struct TrellisDecodeArgs {
    uint M;
    uint H_kv;
    uint page_size;
    uint page_stride_u32;
    uint base_pos;
    uint use_positions;
    uint apply_inv_fwht;
    uint out_is_f32;
};

kernel void hm_trellis_kv_decode_debug(
    const device uint* cache [[buffer(0)]],
    constant half* lut [[buffer(1)]],
    const device int* page_table [[buffer(2)]],
    const device uint* positions [[buffer(3)]],
    device bfloat* out_bf16 [[buffer(4)]],
    device float* out_f32 [[buffer(5)]],
    constant TrellisDecodeArgs& a [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint h = tgid.x;
    const uint m = tgid.y;
    if (h >= a.H_kv || m >= a.M) return;

    const uint pos = (a.use_positions != 0u) ? positions[m] : (a.base_pos + m);
    const uint logical_page = pos / a.page_size;
    const uint slot_in_page = pos - logical_page * a.page_size;
    const int phys_page = page_table[logical_page];
    if (phys_page < 0) return;

    const size_t src_off =
        size_t(phys_page) * size_t(a.page_stride_u32) +
        size_t(h) * size_t(a.page_size) * size_t(HM_TKV_VEC_U32) +
        size_t(slot_in_page) * size_t(HM_TKV_VEC_U32);
    const device uint* src = cache + src_off;

    const uint hdr = src[0];
    const float rms = float(as_type<half>(ushort(hdr & 0xFFFFu)));
    uint w_cur = src[1u + lane];
    uint w_prev = simd_shuffle_up(w_cur, 1u);
    uint s = (lane == 0u)
        ? ((hdr >> 16u) & 0x7Fu)
        : ((((w_prev >> 24u) & 0x7u) << 4u) | (w_prev >> 28u));

    float v[8];
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
        uint key = (s << 4u) | (w_cur & 0xFu);
        v[j] = float(lut[key]) * rms;
        s = key & 0x7Fu;
        w_cur >>= 4u;
    }

    if (a.apply_inv_fwht != 0u) {
        hm_tkv_fwht256_inv_sg(v, lane);
    }

    const size_t out_off = (size_t(m) * size_t(a.H_kv) + size_t(h)) * 256ul + size_t(lane) * 8ul;
    if (a.out_is_f32 != 0u) {
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) out_f32[out_off + j] = v[j];
    } else {
        device ushort* dst_u16 = (device ushort*)(out_bf16 + out_off);
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) dst_u16[j] = hm_f32_to_bf16_rne(v[j]);
    }
}

// ============================================================================
// Kernels 3a / 3b / 3c: 3-Path Sparse Block Deduplication
//   - Path 1 (M == 1 or dense): direct (no dedup kernel needed)
//   - Path 2 (2 <= M <= 8, M*K <= 3072): 1-TG lock-free 4096-slot hash table
//             packing `(block_id << 8) | query_mask` into 16,384 B TG-SRAM!
//   - Path 3 (M > 6 or large M*K, up to M=32/tile): 32768-slot device hash
//             table in L2 cache (32-bit query mask per unique block).
// ============================================================================
struct TrellisDedupArgs {
    uint M;
    uint num_topk_blocks;
    uint topk_stride;
    uint m_offset;     // starting query index in topk_blocks for this tile
    uint ht_capacity;  // 32768 for device hash
    uint _p0;
    uint _p1;
    uint _p2;
};

inline uint hm_tkv_hash32(uint x) {
    x ^= x >> 16u;
    x *= 0x7feb352du;
    x ^= x >> 15u;
    x *= 0x846ca68bu;
    x ^= x >> 16u;
    return x;
}

// Path 2: Per-4-query-tile lock-free hash dedup (each TG handles up to 4 queries,
//         4 * K <= 3072 -> guaranteed <= 0.75 load factor in 4096-slot 16 KiB TG-SRAM!).
// Grid: (num_tiles, 1, 1), TG: (256, 1, 1)
// Output slice for tile `t`:
//   unique_blocks[t * tile_cap ..], unique_masks[t * tile_cap ..], unique_count[t]
kernel void hm_trellis_kv_dedup_small(
    const device int* topk_blocks [[buffer(0)]],
    device uint* unique_blocks [[buffer(1)]],
    device uint* unique_masks [[buffer(2)]],
    device uint* unique_count [[buffer(3)]],
    constant TrellisDedupArgs& a [[buffer(4)]],
    uint tile_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup atomic_uint ht[4096u];  // 16,384 B: (blk << 8) | mask8, empty = 0xFFFFFFFF
    threadgroup uint sg_counts[8u];     //     32 B

    const uint tile_m0 = tile_id * a._p0;
    if (tile_m0 >= a.M) return;
    const uint tile_m_cnt = min(a._p0, a.M - tile_m0);

    // 1. Clear 4096 slots (16 slots/thread)
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) {
        atomic_store_explicit(&ht[tid + i * 256u], 0xFFFFFFFFu, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Lock-free insert all tile_m_cnt * num_topk_blocks entries
    const uint total = tile_m_cnt * a.num_topk_blocks;
    for (uint idx = tid; idx < total; idx += 256u) {
        const uint q_in_tile = idx / a.num_topk_blocks;
        const uint k_idx = idx - q_in_tile * a.num_topk_blocks;
        const int blk_s = topk_blocks[(a.m_offset + tile_m0 + q_in_tile) * a.topk_stride + k_idx];
        if (blk_s < 0) continue;
        const uint blk = uint(blk_s);
        if (blk >= 0xFFFFFFu) continue;

        const uint bit = 1u << q_in_tile;
        const uint key_hi = blk << 8u;
        uint slot = hm_tkv_hash32(blk) & 4095u;
        for (uint probe = 0u; probe < 4096u; ++probe) {
            uint cur = atomic_load_explicit(&ht[slot], memory_order_relaxed);
            bool inserted = false;
            while (cur == 0xFFFFFFFFu) {
                if (atomic_compare_exchange_weak_explicit(
                        &ht[slot], &cur, key_hi | bit,
                        memory_order_relaxed, memory_order_relaxed)) {
                    inserted = true;
                    break;
                }
            }
            if (inserted) break;
            if ((cur & 0xFFFFFF00u) == key_hi) {
                atomic_fetch_or_explicit(&ht[slot], bit, memory_order_relaxed);
                break;
            }
            slot = (slot + 1u) & 4095u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Compact non-empty slots into tile's dedicated slice [tile_id * ht_capacity ..]
    uint local_cnt = 0u;
    uint local_vals[16];
    const uint base = tid * 16u;
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) {
        uint v = atomic_load_explicit(&ht[base + i], memory_order_relaxed);
        if (v != 0xFFFFFFFFu) {
            local_vals[local_cnt++] = v;
        }
    }

    uint lane_off = simd_prefix_exclusive_sum(local_cnt);
    uint sg_tot = simd_sum(local_cnt);
    if (lane == 0u) sg_counts[sgid] = sg_tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sg_base = 0u;
    for (uint g = 0u; g < sgid; ++g) sg_base += sg_counts[g];
    const uint tile_out_base = tile_id * a.ht_capacity;
    uint out_pos = tile_out_base + sg_base + lane_off;

    for (uint i = 0u; i < local_cnt; ++i) {
        uint v = local_vals[i];
        unique_blocks[out_pos + i] = v >> 8u;
        unique_masks[out_pos + i] = v & 0xFFu;
    }

    if (tid == 0u) {
        uint tot = 0u;
        for (uint g = 0u; g < 8u; ++g) tot += sg_counts[g];
        unique_count[tile_id] = tot;
    }
}

// Path 3a: Clear device hash table (32768 slots) + unique_count
// Grid: (ht_capacity / 256, 1, 1), TG: (256, 1, 1)
kernel void hm_trellis_kv_dedup_dev_clear(
    device uint* ht_keys [[buffer(0)]],
    device uint* ht_masks [[buffer(1)]],
    device uint* unique_count [[buffer(2)]],
    constant TrellisDedupArgs& a [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < a.ht_capacity) {
        ht_keys[gid] = 0xFFFFFFFFu;
        ht_masks[gid] = 0u;
    }
    if (gid == 0u) unique_count[0] = 0u;
}

// Path 3b: Lock-free device hash insert (supports up to 32 queries per tile)
// Grid: (ceil(M * K / 256), 1, 1), TG: (256, 1, 1)
kernel void hm_trellis_kv_dedup_dev_insert(
    const device int* topk_blocks [[buffer(0)]],
    device atomic_uint* ht_keys [[buffer(1)]],
    device atomic_uint* ht_masks [[buffer(2)]],
    constant TrellisDedupArgs& a [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    const uint total = a.M * a.num_topk_blocks;
    if (gid >= total) return;

    const uint q_local = gid / a.num_topk_blocks;
    const uint k_idx = gid - q_local * a.num_topk_blocks;
    const int blk_s = topk_blocks[(a.m_offset + q_local) * a.topk_stride + k_idx];
    if (blk_s < 0) return;

    const uint blk = uint(blk_s);
    const uint bit = 1u << q_local;
    const uint cap_mask = a.ht_capacity - 1u;
    uint slot = hm_tkv_hash32(blk) & cap_mask;

    for (uint probe = 0u; probe < a.ht_capacity; ++probe) {
        uint cur = atomic_load_explicit(&ht_keys[slot], memory_order_relaxed);
        while (cur == 0xFFFFFFFFu) {
            if (atomic_compare_exchange_weak_explicit(
                    &ht_keys[slot], &cur, blk,
                    memory_order_relaxed, memory_order_relaxed)) {
                atomic_fetch_or_explicit(&ht_masks[slot], bit, memory_order_relaxed);
                return;
            }
        }
        if (cur == blk) {
            atomic_fetch_or_explicit(&ht_masks[slot], bit, memory_order_relaxed);
            return;
        }
        slot = (slot + 1u) & cap_mask;
    }
}

// Path 3c: Compact device hash table into unique_blocks / unique_masks
// Grid: (ht_capacity / 256, 1, 1), TG: (256, 1, 1)
kernel void hm_trellis_kv_dedup_dev_compact(
    const device uint* ht_keys [[buffer(0)]],
    const device uint* ht_masks [[buffer(1)]],
    device uint* unique_blocks [[buffer(2)]],
    device uint* unique_masks [[buffer(3)]],
    device atomic_uint* unique_count [[buffer(4)]],
    constant TrellisDedupArgs& a [[buffer(5)]],
    uint gid [[thread_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup uint sg_counts[8u];
    threadgroup uint tg_base;

    uint k = (gid < a.ht_capacity) ? ht_keys[gid] : 0xFFFFFFFFu;
    uint m = (gid < a.ht_capacity) ? ht_masks[gid] : 0u;
    uint valid = (k != 0xFFFFFFFFu && m != 0u) ? 1u : 0u;

    uint lane_off = simd_prefix_exclusive_sum(valid);
    uint sg_tot = simd_sum(valid);
    if (lane == 0u) sg_counts[sgid] = sg_tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint tot = 0u;
        for (uint g = 0u; g < 8u; ++g) tot += sg_counts[g];
        tg_base = (tot > 0u)
            ? atomic_fetch_add_explicit(&unique_count[0], tot, memory_order_relaxed)
            : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (valid != 0u) {
        uint sg_off = 0u;
        for (uint g = 0u; g < sgid; ++g) sg_off += sg_counts[g];
        uint dst = tg_base + sg_off + lane_off;
        unique_blocks[dst] = k;
        unique_masks[dst] = m;
    }
}

// ============================================================================
// Kernel 4: hm_trellis_kv_qsa_attn (Split-K / Direct GQA-8 Attention)
//   Operates directly in the rotated FWHT-256 basis!
//     - Rotates Q once in registers per simdgroup (0 TG-SRAM).
//     - Coalesced 128-bit `uint4` loads of 4-token K & V blocks (66 x uint4 = 1,056 B).
//     - 8 simdgroups decode all 4 K + 4 V vectors ONCE in parallel (8 LUT ops/lane!).
//     - All 8 GQA Q heads x M_TILE (1 or 4) queries share the decoded K & V block.
//     - Online softmax rescaled AT MOST ONCE per 4-token block.
//     - When num_splits == 1: applies ONE inverse FWHT-256 + sigmoid(gate) directly!
//     - When num_splits > 1: writes rotated partial (O_rot, m, l) to FP32 scratch
//       for `hm_trellis_kv_qsa_reduce` (so inv-FWHT-256 still runs ONCE/head!).
//
//   TG-SRAM: 528 (K raw) + 528 (V raw) + 2,048 (K dec) + 2,048 (V dec) + 32 (rms)
//            = 5,184 bytes (5.06 KiB -> high occupancy on Apple M5 Max!)
//   Grid: (H_kv, num_splits, num_m_tiles), TG: (256, 1, 1)
// ============================================================================
struct TrellisAttnArgs {
    uint M;                 // queries in this dispatch chunk (<= 32)
    uint H_q;               // 16
    uint H_kv;              // 2 (gqa_ratio = H_q / H_kv = 8)
    uint kv_len;            // total valid KV tokens
    uint page_size;         // 64
    uint page_stride_u32;   // stride between physical pages in uint32
    uint num_splits;        // flash-decoding splits
    uint mode;              // 0 = dense causal, 1 = direct sparse topk, 2 = per-tile dedup, 3 = global dedup
    uint num_topk_blocks;   // K (for mode 1) or tile slice capacity (for mode 2)
    uint topk_stride;       // row stride of topk_blocks
    uint q_tok_stride;      // bf16 stride between Q tokens
    uint q_head_stride;     // bf16 stride between Q heads
    uint gate_tok_stride;   // bf16 stride between gate tokens
    uint gate_head_stride;  // bf16 stride between gate heads
    uint out_tok_stride;    // bf16 stride between Out tokens
    uint base_pos;          // used when use_positions == 0
    uint use_positions;     // 1 = positions[m_offset + q_local], 0 = base_pos + m_offset + q_local
    uint has_gate;          // 1 = fuse out * sigmoid(gate)
    uint m_offset;          // global query offset for this chunk
    float scale;            // 1 / sqrt(256) = 0.0625f
};

struct TrellisAttnSmem {
    uint4 k_raw4[HM_TKV_BLOCK_U4]; //   528 B
    uint4 v_raw4[HM_TKV_BLOCK_U4]; //   528 B
    half4 k4[4u][64u];             // 2,048 B (4 tokens x 256 half)
    half4 v4[4u][64u];             // 2,048 B (4 tokens x 256 half)
    uint4 lut_u4[256u];            // 4,096 B (2048 fp16 LUT entries in 1-cycle TG-SRAM!)
    float rms_k[4u];               //    16 B
    float rms_v[4u];               //    16 B
};                                 // Total = 9,280 B (9.06 KiB -> 6 TGs/core!)

template <uint M_TILE>
inline void hm_tkv_qsa_attn_impl(
    const device bfloat* Q,
    const device bfloat* Gate,
    const device uint* k_cache,
    const device uint* v_cache,
    const device half* lut,
    const device int* page_table,
    const device uint* positions,
    const device int* topk_blocks,
    const device uint* unique_blocks,
    const device uint* unique_masks,
    const device uint* unique_count,
    device half* partial_o,
    device float2* partial_ml,
    device bfloat* Out,
    constant TrellisAttnArgs& a,
    threadgroup TrellisAttnSmem& smem,
    uint3 tgid,
    uint tid,
    uint sgid,
    uint lane
) {
    const uint h_kv = tgid.x;
    const uint split_id = tgid.y;
    const uint tile_id = tgid.z;
    const uint tile_m0 = tile_id * M_TILE;
    if (h_kv >= a.H_kv || split_id >= a.num_splits || tile_m0 >= a.M) return;

    // 0. Coalesced 1-instruction/thread preload of entire 4 KiB LUT into TG-SRAM!
    smem.lut_u4[tid] = ((const device uint4*)lut)[tid];

    const uint gqa = a.H_q / a.H_kv; // 8 for Qwen4 QSA
    const uint active_q_count = min(M_TILE, a.M - tile_m0);
    const uint tile_mask = ((active_q_count == 32u) ? 0xFFFFFFFFu : ((1u << active_q_count) - 1u)) << tile_m0;

    const threadgroup uint* tg_k_raw = (const threadgroup uint*)smem.k_raw4;
    const threadgroup uint* tg_v_raw = (const threadgroup uint*)smem.v_raw4;
    const threadgroup half* tg_lut   = (const threadgroup half*)smem.lut_u4;

    const uint q_head = h_kv * gqa + sgid;
    const bool valid_sg = (sgid < gqa);

    // 1. Load & forward-rotate Q once per query in this tile (pre-scaled by a.scale in half4!)
    //    Vectorized float4 O accumulators + half4 Q cuts registers in half (zero spilling!).
    half4 q_rot0[M_TILE];
    half4 q_rot1[M_TILE];
    float4 o_rot0[M_TILE];
    float4 o_rot1[M_TILE];
    float m_state[M_TILE];
    float l_state[M_TILE];
    uint q_pos[M_TILE];
    uint max_pos_in_tile = 0u;

    #pragma unroll
    for (uint qi = 0u; qi < M_TILE; ++qi) {
        m_state[qi] = -INFINITY;
        l_state[qi] = 0.0f;
        q_rot0[qi] = half4(0.0h);
        q_rot1[qi] = half4(0.0h);
        o_rot0[qi] = float4(0.0f);
        o_rot1[qi] = float4(0.0f);
        if (qi < active_q_count) {
            const uint gm = a.m_offset + tile_m0 + qi;
            uint p = (a.use_positions != 0u) ? positions[gm] : (a.base_pos + gm);
            q_pos[qi] = p;
            if (p > max_pos_in_tile) max_pos_in_tile = p;
            if (valid_sg) {
                float qf[8];
                const device bfloat* q_ptr = Q + size_t(gm) * size_t(a.q_tok_stride)
                                               + size_t(q_head) * size_t(a.q_head_stride);
                hm_tkv_load_bf16_8(q_ptr, lane, qf);
                hm_tkv_fwht256_fwd_sg(qf, lane);
                q_rot0[qi] = half4(half(qf[0] * a.scale), half(qf[1] * a.scale),
                                   half(qf[2] * a.scale), half(qf[3] * a.scale));
                q_rot1[qi] = half4(half(qf[4] * a.scale), half(qf[5] * a.scale),
                                   half(qf[6] * a.scale), half(qf[7] * a.scale));
            }
        } else {
            q_pos[qi] = 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup); // Ensures tg_lut is ready!

    // 2. Determine block iteration range [b_start, b_end) for this split
    uint total_blocks = 0u;
    uint tile_ub_base = 0u;
    if (a.mode == 0u) {
        uint max_tok = min(a.kv_len, max_pos_in_tile + 1u);
        total_blocks = (max_tok + 3u) >> 2u;
    } else if (a.mode == 1u) {
        total_blocks = a.num_topk_blocks;
    } else if (a.mode == 2u) {
        // Per-tile compacted unique list (100% active entries, zero cross-slot skips!)
        total_blocks = unique_count[tile_id];
        tile_ub_base = tile_id * a.num_topk_blocks; // num_topk_blocks holds tile_cap (= 4096)
    } else {
        // Global device-dedup list
        total_blocks = unique_count[0];
    }

    const uint b_start = (split_id * total_blocks) / a.num_splits;
    const uint b_end = ((split_id + 1u) * total_blocks) / a.num_splits;
    const uint blocks_per_page = a.page_size >> 2u;

    // 3. Main block loop
    for (uint bi = b_start; bi < b_end; ++bi) {
        uint blk = 0u;
        uint qmask_local = (1u << active_q_count) - 1u;

        if (a.mode == 0u) {
            blk = bi;
        } else if (a.mode == 1u) {
            int blk_s = topk_blocks[(a.m_offset + tile_m0) * a.topk_stride + bi];
            if (blk_s < 0) continue;
            blk = uint(blk_s);
        } else if (a.mode == 2u) {
            qmask_local = unique_masks[tile_ub_base + bi];
            blk = unique_blocks[tile_ub_base + bi];
        } else {
            uint umask = unique_masks[bi];
            if ((umask & tile_mask) == 0u) continue;
            qmask_local = (umask >> tile_m0) & ((1u << active_q_count) - 1u);
            blk = unique_blocks[bi];
        }

        const uint blk_tok0 = blk << 2u;
        if (blk_tok0 >= a.kv_len || blk_tok0 > max_pos_in_tile) continue;

        const uint logical_page = blk / blocks_per_page;
        const uint blk_in_page = blk - logical_page * blocks_per_page;
        const int phys_page = page_table[logical_page];
        if (phys_page < 0) continue;

        // Coalesced 128-bit uint4 load of 4-token K (33 x uint4) & V (33 x uint4)
        const size_t blk_u32_off =
            size_t(phys_page) * size_t(a.page_stride_u32) +
            size_t(h_kv) * size_t(a.page_size) * size_t(HM_TKV_VEC_U32) +
            size_t(blk_in_page) * size_t(HM_TKV_BLOCK_U32);
        const device uint4* k_src4 = (const device uint4*)(k_cache + blk_u32_off);
        const device uint4* v_src4 = (const device uint4*)(v_cache + blk_u32_off);

        if (sgid == 0u) {
            smem.k_raw4[lane] = k_src4[lane];
        } else if (sgid == 1u) {
            smem.v_raw4[lane] = v_src4[lane];
        } else if (tid == 64u) {
            smem.k_raw4[32u] = k_src4[32u];
        } else if (tid == 65u) {
            smem.v_raw4[32u] = v_src4[32u];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Parallel 8-SG decode: SG 0..3 decode K[0..3], SG 4..7 decode V[0..3] simultaneously!
        {
            const bool dec_v = (sgid >= 4u);
            const uint tok = sgid & 3u;
            const threadgroup uint* src_u = (dec_v ? tg_v_raw : tg_k_raw) + tok * HM_TKV_VEC_U32;
            const uint hdr = src_u[0];
            uint w_cur = src_u[1u + lane];
            uint w_prev = simd_shuffle_up(w_cur, 1u);
            uint s = (lane == 0u)
                ? ((hdr >> 16u) & 0x7Fu)
                : ((((w_prev >> 24u) & 0x7u) << 4u) | (w_prev >> 28u));

            if (lane == 0u) {
                float rms = float(as_type<half>(ushort(hdr & 0xFFFFu)));
                if (dec_v) smem.rms_v[tok] = rms;
                else       smem.rms_k[tok] = rms; // a.scale already baked into q_rot!
            }

            half dvals[8];
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                uint key = (s << 4u) | (w_cur & 0xFu);
                dvals[j] = tg_lut[key];
                s = key & 0x7Fu;
                w_cur >>= 4u;
            }
            if (dec_v) {
                smem.v4[tok][lane * 2u]      = half4(dvals[0], dvals[1], dvals[2], dvals[3]);
                smem.v4[tok][lane * 2u + 1u] = half4(dvals[4], dvals[5], dvals[6], dvals[7]);
            } else {
                smem.k4[tok][lane * 2u]      = half4(dvals[0], dvals[1], dvals[2], dvals[3]);
                smem.k4[tok][lane * 2u + 1u] = half4(dvals[4], dvals[5], dvals[6], dvals[7]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Score & online-softmax update across all active queries in this tile
        // Reuses single sw[M_TILE][4] array (scores -> weighted probs) to prevent register spill!
        if (valid_sg) {
            float sw[M_TILE][4];
            #pragma unroll
            for (uint qi = 0u; qi < M_TILE; ++qi) {
                sw[qi][0] = -INFINITY;
                sw[qi][1] = -INFINITY;
                sw[qi][2] = -INFINITY;
                sw[qi][3] = -INFINITY;
            }

            // Compute (Q_rot*scale) . K_rot for all 4 tokens in the block (vectorized float4 dot!)
            #pragma unroll
            for (uint tok = 0u; tok < 4u; ++tok) {
                const uint tok_pos = blk_tok0 + tok;
                if (tok_pos >= a.kv_len) break;
                const float4 ka = float4(smem.k4[tok][lane * 2u]);
                const float4 kb = float4(smem.k4[tok][lane * 2u + 1u]);
                const float rk = smem.rms_k[tok];

                #pragma unroll
                for (uint qi = 0u; qi < M_TILE; ++qi) {
                    if (((qmask_local >> qi) & 1u) != 0u && tok_pos <= q_pos[qi]) {
                        float acc = dot(float4(q_rot0[qi]), ka) + dot(float4(q_rot1[qi]), kb);
                        sw[qi][tok] = simd_sum(acc) * rk;
                    }
                }
            }

            // Block-level online softmax update (overwrite sw[qi][tok] in-place with p * rms_v!)
            uint any_valid_mask = 0u;
            #pragma unroll
            for (uint qi = 0u; qi < M_TILE; ++qi) {
                if (((qmask_local >> qi) & 1u) == 0u) {
                    sw[qi][0] = 0.0f; sw[qi][1] = 0.0f; sw[qi][2] = 0.0f; sw[qi][3] = 0.0f;
                    continue;
                }
                float s0 = sw[qi][0], s1 = sw[qi][1], s2 = sw[qi][2], s3 = sw[qi][3];
                float m_blk = max(max(s0, s1), max(s2, s3));
                if (m_blk == -INFINITY) {
                    sw[qi][0] = 0.0f; sw[qi][1] = 0.0f; sw[qi][2] = 0.0f; sw[qi][3] = 0.0f;
                    continue;
                }

                any_valid_mask |= (1u << qi);
                float m_new = max(m_state[qi], m_blk);
                if (m_state[qi] != -INFINITY) {
                    float alpha = exp(m_state[qi] - m_new);
                    l_state[qi] *= alpha;
                    o_rot0[qi] *= alpha;
                    o_rot1[qi] *= alpha;
                }
                m_state[qi] = m_new;

                float p0 = (s0 != -INFINITY) ? exp(s0 - m_new) : 0.0f;
                float p1 = (s1 != -INFINITY) ? exp(s1 - m_new) : 0.0f;
                float p2 = (s2 != -INFINITY) ? exp(s2 - m_new) : 0.0f;
                float p3 = (s3 != -INFINITY) ? exp(s3 - m_new) : 0.0f;
                l_state[qi] += (p0 + p1) + (p2 + p3);

                sw[qi][0] = p0 * smem.rms_v[0];
                sw[qi][1] = p1 * smem.rms_v[1];
                sw[qi][2] = p2 * smem.rms_v[2];
                sw[qi][3] = p3 * smem.rms_v[3];
            }

            // Accumulate weighted V_rot (vectorized float4 FMAs!)
            if (any_valid_mask != 0u) {
                #pragma unroll
                for (uint tok = 0u; tok < 4u; ++tok) {
                    if (blk_tok0 + tok >= a.kv_len) break;
                    const float4 va = float4(smem.v4[tok][lane * 2u]);
                    const float4 vb = float4(smem.v4[tok][lane * 2u + 1u]);

                    #pragma unroll
                    for (uint qi = 0u; qi < M_TILE; ++qi) {
                        float w = sw[qi][tok];
                        if (w != 0.0f) {
                            o_rot0[qi] = fma(w, va, o_rot0[qi]);
                            o_rot1[qi] = fma(w, vb, o_rot1[qi]);
                        }
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 4. Epilogue: write partials (num_splits > 1) or finalize with ONE inv-FWHT-256 + gate!
    if (!valid_sg) return;

    if (a.num_splits == 1u) {
        #pragma unroll
        for (uint qi = 0u; qi < M_TILE; ++qi) {
            if (qi >= active_q_count) break;
            const uint gm = a.m_offset + tile_m0 + qi;
            float inv_l = (l_state[qi] > 0.0f) ? (1.0f / l_state[qi]) : 0.0f;
            float4 oa = o_rot0[qi] * inv_l;
            float4 ob = o_rot1[qi] * inv_l;
            float of[8] = {oa.x, oa.y, oa.z, oa.w, ob.x, ob.y, ob.z, ob.w};

            // ONE inverse FWHT-256 per Q head!
            hm_tkv_fwht256_inv_sg(of, lane);

            if (a.has_gate != 0u) {
                float g[8];
                const device bfloat* g_ptr = Gate + size_t(gm) * size_t(a.gate_tok_stride)
                                                  + size_t(q_head) * size_t(a.gate_head_stride);
                hm_tkv_load_bf16_8(g_ptr, lane, g);
                #pragma unroll
                for (uint d = 0u; d < 8u; ++d) of[d] *= hm_tkv_sigmoid(g[d]);
            }

            device ushort* out_u16 = (device ushort*)(
                Out + size_t(gm) * size_t(a.out_tok_stride) + size_t(q_head) * 256ul + size_t(lane) * 8ul);
            #pragma unroll
            for (uint d = 0u; d < 8u; ++d) out_u16[d] = hm_f32_to_bf16_rne(of[d]);
        }
    } else {
        // Store normalized o_norm = o_rot / l as coalesced half4 (2x less scratch bandwidth!)
        #pragma unroll
        for (uint qi = 0u; qi < M_TILE; ++qi) {
            if (qi >= active_q_count) break;
            const uint q_local = tile_m0 + qi;
            const size_t slot_idx =
                (size_t(q_local) * size_t(a.H_q) + size_t(q_head)) * size_t(a.num_splits) + size_t(split_id);
            float inv_l = (l_state[qi] > 0.0f) ? (1.0f / l_state[qi]) : 0.0f;
            device half4* po4 = (device half4*)(partial_o + slot_idx * 256ul + size_t(lane) * 8ul);
            po4[0] = half4(o_rot0[qi] * inv_l);
            po4[1] = half4(o_rot1[qi] * inv_l);
            if (lane == 0u) {
                partial_ml[slot_idx] = float2(m_state[qi], l_state[qi]);
            }
        }
    }
}

kernel void hm_trellis_kv_qsa_attn_m1(
    const device bfloat* Q [[buffer(0)]],
    const device bfloat* Gate [[buffer(1)]],
    const device uint* k_cache [[buffer(2)]],
    const device uint* v_cache [[buffer(3)]],
    const device half* lut [[buffer(4)]],
    const device int* page_table [[buffer(5)]],
    const device uint* positions [[buffer(6)]],
    const device int* topk_blocks [[buffer(7)]],
    const device uint* unique_blocks [[buffer(8)]],
    const device uint* unique_masks [[buffer(9)]],
    const device uint* unique_count [[buffer(10)]],
    device half* partial_o [[buffer(11)]],
    device float2* partial_ml [[buffer(12)]],
    device bfloat* Out [[buffer(13)]],
    constant TrellisAttnArgs& a [[buffer(14)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup TrellisAttnSmem smem;
    hm_tkv_qsa_attn_impl<1u>(
        Q, Gate, k_cache, v_cache, lut, page_table, positions,
        topk_blocks, unique_blocks, unique_masks, unique_count,
        partial_o, partial_ml, Out, a, smem, tgid, tid, sgid, lane);
}

kernel void hm_trellis_kv_qsa_attn_m2(
    const device bfloat* Q [[buffer(0)]],
    const device bfloat* Gate [[buffer(1)]],
    const device uint* k_cache [[buffer(2)]],
    const device uint* v_cache [[buffer(3)]],
    const device half* lut [[buffer(4)]],
    const device int* page_table [[buffer(5)]],
    const device uint* positions [[buffer(6)]],
    const device int* topk_blocks [[buffer(7)]],
    const device uint* unique_blocks [[buffer(8)]],
    const device uint* unique_masks [[buffer(9)]],
    const device uint* unique_count [[buffer(10)]],
    device half* partial_o [[buffer(11)]],
    device float2* partial_ml [[buffer(12)]],
    device bfloat* Out [[buffer(13)]],
    constant TrellisAttnArgs& a [[buffer(14)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup TrellisAttnSmem smem;
    hm_tkv_qsa_attn_impl<2u>(
        Q, Gate, k_cache, v_cache, lut, page_table, positions,
        topk_blocks, unique_blocks, unique_masks, unique_count,
        partial_o, partial_ml, Out, a, smem, tgid, tid, sgid, lane);
}

kernel void hm_trellis_kv_qsa_attn_m4(
    const device bfloat* Q [[buffer(0)]],
    const device bfloat* Gate [[buffer(1)]],
    const device uint* k_cache [[buffer(2)]],
    const device uint* v_cache [[buffer(3)]],
    const device half* lut [[buffer(4)]],
    const device int* page_table [[buffer(5)]],
    const device uint* positions [[buffer(6)]],
    const device int* topk_blocks [[buffer(7)]],
    const device uint* unique_blocks [[buffer(8)]],
    const device uint* unique_masks [[buffer(9)]],
    const device uint* unique_count [[buffer(10)]],
    device half* partial_o [[buffer(11)]],
    device float2* partial_ml [[buffer(12)]],
    device bfloat* Out [[buffer(13)]],
    constant TrellisAttnArgs& a [[buffer(14)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup TrellisAttnSmem smem;
    hm_tkv_qsa_attn_impl<4u>(
        Q, Gate, k_cache, v_cache, lut, page_table, positions,
        topk_blocks, unique_blocks, unique_masks, unique_count,
        partial_o, partial_ml, Out, a, smem, tgid, tid, sgid, lane);
}

// ============================================================================
// Kernel 5: hm_trellis_kv_qsa_reduce
//   4-Simdgroup (128-thread) parallel Split-K reducer!
//   Each SG merges 1/4 of splits in parallel, merges 4 SG partials in 4.1 KiB
//   TG-SRAM, then SG 0 executes ONE inverse FWHT-256 + `* sigmoid(gate)`.
//   Grid: (H_q, M, 1), TG: (128, 1, 1)
// ============================================================================
kernel void hm_trellis_kv_qsa_reduce(
    const device half* partial_o [[buffer(0)]],
    const device float2* partial_ml [[buffer(1)]],
    const device bfloat* Gate [[buffer(2)]],
    device bfloat* Out [[buffer(3)]],
    constant TrellisAttnArgs& a [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint q_head = tgid.x;
    const uint q_local = tgid.y;
    if (q_head >= a.H_q || q_local >= a.M) return;

    threadgroup float4 tg_o0[4u][32u]; // 2,048 B
    threadgroup float4 tg_o1[4u][32u]; // 2,048 B
    threadgroup float2 tg_ml[4u];      //    32 B -> Total = 4,128 B TG-SRAM

    const size_t base_slot = (size_t(q_local) * size_t(a.H_q) + size_t(q_head)) * size_t(a.num_splits);

    // 1. Each of 4 SGs reduces its strided slice of splits
    float m_sg = -INFINITY;
    for (uint s = sgid; s < a.num_splits; s += 4u) {
        float2 ml = partial_ml[base_slot + s];
        if (ml.y > 0.0f && ml.x > m_sg) m_sg = ml.x;
    }

    float4 acc0 = float4(0.0f);
    float4 acc1 = float4(0.0f);
    float l_sg = 0.0f;
    if (m_sg != -INFINITY) {
        for (uint s = sgid; s < a.num_splits; s += 4u) {
            float2 ml = partial_ml[base_slot + s];
            if (ml.y <= 0.0f) continue;
            float w = exp(ml.x - m_sg) * ml.y;
            l_sg += w;
            const device half4* po4 = (const device half4*)(partial_o + (base_slot + s) * 256ul + size_t(lane) * 8ul);
            acc0 = fma(w, float4(po4[0]), acc0);
            acc1 = fma(w, float4(po4[1]), acc1);
        }
    }

    tg_o0[sgid][lane] = acc0;
    tg_o1[sgid][lane] = acc1;
    if (lane == 0u) tg_ml[sgid] = float2(m_sg, l_sg);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. SG 0 merges the 4 SG partials, runs ONE inv-FWHT-256 + sigmoid(gate)
    if (sgid != 0u) return;

    float m_global = -INFINITY;
    #pragma unroll
    for (uint g = 0u; g < 4u; ++g) {
        float2 ml = tg_ml[g];
        if (ml.y > 0.0f && ml.x > m_global) m_global = ml.x;
    }

    float4 tot0 = float4(0.0f);
    float4 tot1 = float4(0.0f);
    float l_global = 0.0f;
    if (m_global != -INFINITY) {
        #pragma unroll
        for (uint g = 0u; g < 4u; ++g) {
            float2 ml = tg_ml[g];
            if (ml.y <= 0.0f) continue;
            float alpha = exp(ml.x - m_global);
            l_global += alpha * ml.y;
            tot0 = fma(alpha, tg_o0[g][lane], tot0);
            tot1 = fma(alpha, tg_o1[g][lane], tot1);
        }
        float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;
        tot0 *= inv_l;
        tot1 *= inv_l;
    }

    float acc[8] = {tot0.x, tot0.y, tot0.z, tot0.w, tot1.x, tot1.y, tot1.z, tot1.w};
    if (m_global != -INFINITY) {
        hm_tkv_fwht256_inv_sg(acc, lane);
    }

    const uint gm = a.m_offset + q_local;
    if (a.has_gate != 0u) {
        float g[8];
        const device bfloat* g_ptr = Gate + size_t(gm) * size_t(a.gate_tok_stride)
                                          + size_t(q_head) * size_t(a.gate_head_stride);
        hm_tkv_load_bf16_8(g_ptr, lane, g);
        #pragma unroll
        for (uint d = 0u; d < 8u; ++d) acc[d] *= hm_tkv_sigmoid(g[d]);
    }

    device ushort* out_u16 = (device ushort*)(
        Out + size_t(gm) * size_t(a.out_tok_stride) + size_t(q_head) * 256ul + size_t(lane) * 8ul);
    #pragma unroll
    for (uint d = 0u; d < 8u; ++d) out_u16[d] = hm_f32_to_bf16_rne(acc[d]);
}
