#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "common.metal"

using namespace metal;
using namespace mpp::tensor_ops;

// ============================================================================
// Engine 1: Deduplicated Fused Affine 6b (and 8b) Routed MoE
//
// Qwen4-35B-A3B MoE geometry:
//   num_experts = 256, top_k = 8, hidden = 2048, moe_inter = 512
//   gate_up_proj : [256, 1024, 2048]  (rows 0..511 = gate, 512..1023 = up)
//   down_proj    : [256, 2048, 512]
//
// Pipeline (100% deterministic, zero device atomics in output accumulation):
//   1. hm_moe_router_topk8       : BF16 router + softmax + top-8 renorm + shared_expert_gate
//   2. hm_moe_dedup_sort         : TG counting sort -> expert_offsets[257], sorted_tok_slot, sorted_weights
//   3. hm_moe_gate_up_silu_*     : Fused gate+up+SiLU per active expert (GEMV cnt<8, NAX i8 cnt>=8)
//   4. hm_moe_down_*             : Expert down_proj * routing_weight -> slot_out[M*8, 2048]
//   5. hm_moe_gather_add_shared  : Deterministic k=0..7 sum + shared_gate * shared_out
// ============================================================================

struct MoeRouterArgs {
    uint M;
    uint hidden;       // 2048
    uint num_experts;  // 256
    uint has_shared_gate;
};

struct MoeSortArgs {
    uint M;
    uint num_experts;  // 256
    uint top_k;        // 8
    uint nax_thresh;   // e.g. 8
    uint hidden;       // 2048
    uint inter;        // 512
    uint _pad0;
    uint _pad1;
};

struct MoeExpertArgs {
    uint hidden;       // 2048
    uint inter;        // 512
    uint num_experts;  // 256
    uint nax_thresh;   // cnt >= nax_thresh handled by NAX i8 kernel (e.g. 8)
};

struct MoeGatherArgs {
    uint M;
    uint hidden;       // 2048
    uint top_k;        // 8
    uint add_shared;
};

inline float hm_silu(float x) {
    return x / (1.0f + exp(-x));
}

inline float hm_sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

// Helper: unpack 16 weights for lane_in_grp (0..3) from a 48-byte AFFINE6_G64 group (lo4+hi2)
// Group memory layout (12 x uint32):
//   words 0..7 : lo4 (8 weights per uint32 -> 2 words per 16 weights)
//   words 8..11: hi2 (16 weights per uint32 -> 1 word per 16 weights)
inline void hm_load_affine6_16(
    const device uint* grp_u32,
    uint lane_in_grp,
    float sc,
    float bi,
    thread float wv[16]
) {
    const uint lo0 = grp_u32[lane_in_grp * 2u + 0u];
    const uint lo1 = grp_u32[lane_in_grp * 2u + 1u];
    const uint hi  = grp_u32[8u + lane_in_grp];

    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        uint q0 = ((lo0 >> (i * 4u)) & 0xFu) | (((hi >> (i * 2u)) & 0x3u) << 4u);
        wv[i] = fma(float(q0), sc, bi);
    }
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        uint q1 = ((lo1 >> (i * 4u)) & 0xFu) | (((hi >> ((i + 8u) * 2u)) & 0x3u) << 4u);
        wv[8u + i] = fma(float(q1), sc, bi);
    }
}

// Helper: unpack 16 weights for lane_in_grp (0..3) from a 64-byte AFFINE8_G64 group (4 x uint4)
inline void hm_load_affine8_16(
    const device uint4* grp_u4,
    uint lane_in_grp,
    float sc,
    float bi,
    thread float wv[16]
) {
    const uint4 raw = grp_u4[lane_in_grp];
    const uchar4 u0 = as_type<uchar4>(raw.x);
    const uchar4 u1 = as_type<uchar4>(raw.y);
    const uchar4 u2 = as_type<uchar4>(raw.z);
    const uchar4 u3 = as_type<uchar4>(raw.w);
    wv[0]  = fma(float(u0.x), sc, bi); wv[1]  = fma(float(u0.y), sc, bi);
    wv[2]  = fma(float(u0.z), sc, bi); wv[3]  = fma(float(u0.w), sc, bi);
    wv[4]  = fma(float(u1.x), sc, bi); wv[5]  = fma(float(u1.y), sc, bi);
    wv[6]  = fma(float(u1.z), sc, bi); wv[7]  = fma(float(u1.w), sc, bi);
    wv[8]  = fma(float(u2.x), sc, bi); wv[9]  = fma(float(u2.y), sc, bi);
    wv[10] = fma(float(u2.z), sc, bi); wv[11] = fma(float(u2.w), sc, bi);
    wv[12] = fma(float(u3.x), sc, bi); wv[13] = fma(float(u3.y), sc, bi);
    wv[14] = fma(float(u3.z), sc, bi); wv[15] = fma(float(u3.w), sc, bi);
}

// Helper: load 16 bfloat inputs via 2 x uint4 and dot with 16 float weights
inline float hm_dot_bf16_16(const device bfloat* x16, thread const float wv[16]) {
    const uint4 x_lo = *(const device uint4*)(x16);
    const uint4 x_hi = *(const device uint4*)(x16 + 8u);
    const bfloat2 b0 = as_type<bfloat2>(x_lo.x);
    const bfloat2 b1 = as_type<bfloat2>(x_lo.y);
    const bfloat2 b2 = as_type<bfloat2>(x_lo.z);
    const bfloat2 b3 = as_type<bfloat2>(x_lo.w);
    const bfloat2 b4 = as_type<bfloat2>(x_hi.x);
    const bfloat2 b5 = as_type<bfloat2>(x_hi.y);
    const bfloat2 b6 = as_type<bfloat2>(x_hi.z);
    const bfloat2 b7 = as_type<bfloat2>(x_hi.w);

    float s0 = fma(float(b0.x), wv[0],  fma(float(b0.y), wv[1],  0.0f));
    float s1 = fma(float(b1.x), wv[2],  fma(float(b1.y), wv[3],  0.0f));
    s0 = fma(float(b2.x), wv[4],  fma(float(b2.y), wv[5],  s0));
    s1 = fma(float(b3.x), wv[6],  fma(float(b3.y), wv[7],  s1));
    s0 = fma(float(b4.x), wv[8],  fma(float(b4.y), wv[9],  s0));
    s1 = fma(float(b5.x), wv[10], fma(float(b5.y), wv[11], s1));
    s0 = fma(float(b6.x), wv[12], fma(float(b6.y), wv[13], s0));
    s1 = fma(float(b7.x), wv[14], fma(float(b7.y), wv[15], s1));
    return s0 + s1;
}

// ----------------------------------------------------------------------------
// 1A. Parallel Multi-TG Router Logits GEMV + Shared Expert Gate
//     Grid: (num_experts / 16 = 16, M, 1), TG: (128, 1, 1) (4 simdgroups, 4 rows/SG)
//     Saturates 16+ GPU cores even at M=1 (15x faster than 1-TG router!)
// ----------------------------------------------------------------------------
kernel void hm_moe_router_logits(
    const device bfloat* X [[buffer(0)]],              // [M, 2048]
    const device bfloat* W_gate [[buffer(1)]],         // [256, 2048]
    const device bfloat* W_shared_gate [[buffer(2)]],  // [1, 2048] (optional)
    device float* router_logits [[buffer(3)]],         // [M, 256]
    device float* shared_gate_out [[buffer(4)]],       // [M]
    constant MoeRouterArgs& a [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint m = tgid.y;
    if (m >= a.M) return;

    const device bfloat* x_tok = X + size_t(m) * size_t(a.hidden);
    const uint e_base = tgid.x * 16u;

    // Each simdgroup computes 4 expert rows (16 rows per TG)
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        const uint e = e_base + sgid * 4u + r;
        if (e < a.num_experts) {
            const device bfloat* w_row = W_gate + size_t(e) * size_t(a.hidden);
            float acc = 0.0f;
            for (uint k = lane * 8u; k < a.hidden; k += 256u) {
                const uint4 xv = *(const device uint4*)(x_tok + k);
                const uint4 wv = *(const device uint4*)(w_row + k);
                const bfloat2 x0 = as_type<bfloat2>(xv.x), w0 = as_type<bfloat2>(wv.x);
                const bfloat2 x1 = as_type<bfloat2>(xv.y), w1 = as_type<bfloat2>(wv.y);
                const bfloat2 x2 = as_type<bfloat2>(xv.z), w2 = as_type<bfloat2>(wv.z);
                const bfloat2 x3 = as_type<bfloat2>(xv.w), w3 = as_type<bfloat2>(wv.w);
                acc = fma(float(x0.x), float(w0.x), fma(float(x0.y), float(w0.y), acc));
                acc = fma(float(x1.x), float(w1.x), fma(float(x1.y), float(w1.y), acc));
                acc = fma(float(x2.x), float(w2.x), fma(float(x2.y), float(w2.y), acc));
                acc = fma(float(x3.x), float(w3.x), fma(float(x3.y), float(w3.y), acc));
            }
            float sum = simd_sum(acc);
            if (lane == 0u) router_logits[size_t(m) * size_t(a.num_experts) + e] = sum;
        }
    }

    // TG 0 computes fused shared_expert_gate scalar dot while x_tok is in L1
    if (tgid.x == 0u && a.has_shared_gate != 0u && sgid == 0u) {
        float acc = 0.0f;
        for (uint k = lane * 8u; k < a.hidden; k += 256u) {
            const uint4 xv = *(const device uint4*)(x_tok + k);
            const uint4 wv = *(const device uint4*)(W_shared_gate + k);
            const bfloat2 x0 = as_type<bfloat2>(xv.x), w0 = as_type<bfloat2>(wv.x);
            const bfloat2 x1 = as_type<bfloat2>(xv.y), w1 = as_type<bfloat2>(wv.y);
            const bfloat2 x2 = as_type<bfloat2>(xv.z), w2 = as_type<bfloat2>(wv.z);
            const bfloat2 x3 = as_type<bfloat2>(xv.w), w3 = as_type<bfloat2>(wv.w);
            acc = fma(float(x0.x), float(w0.x), fma(float(x0.y), float(w0.y), acc));
            acc = fma(float(x1.x), float(w1.x), fma(float(x1.y), float(w1.y), acc));
            acc = fma(float(x2.x), float(w2.x), fma(float(x2.y), float(w2.y), acc));
            acc = fma(float(x3.x), float(w3.x), fma(float(x3.y), float(w3.y), acc));
        }
        float sg_dot = simd_sum(acc);
        if (lane == 0u) shared_gate_out[m] = hm_sigmoid(sg_dot);
    }
}

// ----------------------------------------------------------------------------
// 1B. Fused Softmax + Top-8 + Dedup Counting Sort + Indirect Dispatch Builder
//     Grid: (1, 1, 1), TG: (256, 1, 1) (8 simdgroups process up to 8 tokens in parallel!)
//     Eliminates an entire barrier/kernel launch between router and sort!
// ----------------------------------------------------------------------------
kernel void hm_moe_topk8_dedup_sort(
    const device float* router_logits [[buffer(0)]],    // [M, num_experts]
    device ushort* topk_ids [[buffer(1)]],              // [M * 8]
    device float* topk_weights [[buffer(2)]],           // [M * 8]
    device uint* expert_offsets [[buffer(3)]],          // [257]
    device uint* sorted_tok_slot [[buffer(4)]],         // [M * 8]
    device float* sorted_weights [[buffer(5)]],         // [M * 8]
    device uint* active_gemv_ids [[buffer(6)]],         // [256]
    device uint* active_nax_ids [[buffer(7)]],          // [256]
    device uint* indirect_args [[buffer(8)]],           // [12]
    constant MoeSortArgs& a [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup atomic_uint counts[256];
    threadgroup uint offsets_s[257];
    threadgroup atomic_uint write_pos[256];

    if (tid < 256u) {
        atomic_store_explicit(&counts[tid], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 8 simdgroups cooperatively compute exact FP32 softmax + top-8 across all M tokens
    for (uint m = sgid; m < a.M; m += 8u) {
        const device float* lg = router_logits + size_t(m) * size_t(a.num_experts);
        float vals[8];
        float local_max = -INFINITY;
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            uint e = lane + i * 32u;
            float v = (e < a.num_experts) ? lg[e] : -INFINITY;
            vals[i] = v;
            local_max = fmax(local_max, v);
        }
        float global_max = simd_max(local_max);

        float local_sum = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            uint e = lane + i * 32u;
            float p = (e < a.num_experts) ? exp(vals[i] - global_max) : 0.0f;
            vals[i] = p;
            local_sum += p;
        }
        float inv_sum = 1.0f / simd_sum(local_sum);
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) vals[i] *= inv_sum;

        ushort chosen_id[8];
        float chosen_w[8];
        float w_sum = 0.0f;

        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) {
            float lmax = -1.0f;
            uint le = 9999u;
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                uint e = lane + i * 32u;
                if (vals[i] > lmax || (vals[i] == lmax && e < le)) {
                    lmax = vals[i];
                    le = e;
                }
            }
            float gmax = simd_max(lmax);
            uint cand_e = (lmax == gmax) ? le : 9999u;
            uint win_e = simd_min(cand_e);
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                if (lane + i * 32u == win_e) vals[i] = -2.0f;
            }
            if (lane == 0u) {
                chosen_id[k] = ushort(win_e);
                chosen_w[k] = gmax;
                w_sum += gmax;
            }
        }

        if (lane == 0u) {
            float inv_w = (w_sum > 0.0f) ? (1.0f / w_sum) : 1.0f;
            const size_t base = size_t(m) * 8u;
            #pragma unroll
            for (uint k = 0u; k < 8u; ++k) {
                topk_ids[base + k] = chosen_id[k];
                topk_weights[base + k] = float(bfloat(chosen_w[k] * inv_w));
                atomic_fetch_add_explicit(&counts[chosen_id[k]], 1u, memory_order_relaxed);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Prefix sum + active expert compaction + indirect dispatch args
    if (tid == 0u) {
        uint acc = 0u;
        uint n_gemv = 0u;
        uint n_nax = 0u;
        uint max_nax_cnt = 0u;
        for (uint e = 0u; e < 256u; ++e) {
            offsets_s[e] = acc;
            uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
            acc += c;
            if (c > 0u) {
                if (c < a.nax_thresh) {
                    active_gemv_ids[n_gemv++] = e;
                } else {
                    active_nax_ids[n_nax++] = e;
                    if (c > max_nax_cnt) max_nax_cnt = c;
                }
            }
        }
        offsets_s[256] = acc;
        uint max_mtiles = (max_nax_cnt + 63u) >> 6u;
        indirect_args[0]  = (a.inter + 3u) >> 2u;   indirect_args[1]  = 1u;         indirect_args[2]  = n_gemv;
        indirect_args[3]  = (a.hidden + 3u) >> 2u;  indirect_args[4]  = 1u;         indirect_args[5]  = n_gemv;
        indirect_args[6]  = (a.inter + 63u) >> 6u;  indirect_args[7]  = max_mtiles; indirect_args[8]  = n_nax;
        indirect_args[9]  = (a.hidden + 63u) >> 6u; indirect_args[10] = max_mtiles; indirect_args[11] = n_nax;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 256u) {
        expert_offsets[tid] = offsets_s[tid];
        atomic_store_explicit(&write_pos[tid], offsets_s[tid], memory_order_relaxed);
    }
    if (tid == 0u) expert_offsets[256] = offsets_s[256];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint total_slots = a.M * a.top_k;
    for (uint s = tid; s < total_slots; s += 256u) {
        uint e = uint(topk_ids[s]);
        uint dst = atomic_fetch_add_explicit(&write_pos[e], 1u, memory_order_relaxed);
        sorted_tok_slot[dst] = s;
        sorted_weights[dst] = topk_weights[s];
    }
}

// ----------------------------------------------------------------------------
// 1. Legacy single-TG Router BF16 GEMV + FP32 Softmax + Top-8 (kept for reference)
//    Grid: (M, 1, 1), TG: (128, 1, 1) (4 simdgroups)
// ----------------------------------------------------------------------------
kernel void hm_moe_router_topk8(
    const device bfloat* X [[buffer(0)]],              // [M, 2048]
    const device bfloat* W_gate [[buffer(1)]],         // [256, 2048]
    const device bfloat* W_shared_gate [[buffer(2)]],  // [1, 2048] (optional)
    device ushort* topk_ids [[buffer(3)]],             // [M, 8]
    device float* topk_weights [[buffer(4)]],          // [M, 8]
    device float* shared_gate_out [[buffer(5)]],       // [M]
    constant MoeRouterArgs& a [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (tgid >= a.M) return;

    const device bfloat* x_tok = X + size_t(tgid) * size_t(a.hidden);
    threadgroup float logits[256];

    // 4 simdgroups compute 256 router logits (64 rows per simdgroup)
    for (uint e = sgid; e < a.num_experts; e += 4u) {
        const device bfloat* w_row = W_gate + size_t(e) * size_t(a.hidden);
        float acc = 0.0f;
        for (uint k = lane * 8u; k < a.hidden; k += 256u) {
            const uint4 xv = *(const device uint4*)(x_tok + k);
            const uint4 wv = *(const device uint4*)(w_row + k);
            const bfloat2 x0 = as_type<bfloat2>(xv.x), w0 = as_type<bfloat2>(wv.x);
            const bfloat2 x1 = as_type<bfloat2>(xv.y), w1 = as_type<bfloat2>(wv.y);
            const bfloat2 x2 = as_type<bfloat2>(xv.z), w2 = as_type<bfloat2>(wv.z);
            const bfloat2 x3 = as_type<bfloat2>(xv.w), w3 = as_type<bfloat2>(wv.w);
            acc = fma(float(x0.x), float(w0.x), fma(float(x0.y), float(w0.y), acc));
            acc = fma(float(x1.x), float(w1.x), fma(float(x1.y), float(w1.y), acc));
            acc = fma(float(x2.x), float(w2.x), fma(float(x2.y), float(w2.y), acc));
            acc = fma(float(x3.x), float(w3.x), fma(float(x3.y), float(w3.y), acc));
        }
        float sum = simd_sum(acc);
        if (lane == 0u) logits[e] = sum;
    }

    // Fused shared_expert_gate scalar dot product while x_tok is hot in L1!
    if (a.has_shared_gate != 0u && sgid == 0u) {
        float acc = 0.0f;
        for (uint k = lane * 8u; k < a.hidden; k += 256u) {
            const uint4 xv = *(const device uint4*)(x_tok + k);
            const uint4 wv = *(const device uint4*)(W_shared_gate + k);
            const bfloat2 x0 = as_type<bfloat2>(xv.x), w0 = as_type<bfloat2>(wv.x);
            const bfloat2 x1 = as_type<bfloat2>(xv.y), w1 = as_type<bfloat2>(wv.y);
            const bfloat2 x2 = as_type<bfloat2>(xv.z), w2 = as_type<bfloat2>(wv.z);
            const bfloat2 x3 = as_type<bfloat2>(xv.w), w3 = as_type<bfloat2>(wv.w);
            acc = fma(float(x0.x), float(w0.x), fma(float(x0.y), float(w0.y), acc));
            acc = fma(float(x1.x), float(w1.x), fma(float(x1.y), float(w1.y), acc));
            acc = fma(float(x2.x), float(w2.x), fma(float(x2.y), float(w2.y), acc));
            acc = fma(float(x3.x), float(w3.x), fma(float(x3.y), float(w3.y), acc));
        }
        float sg_dot = simd_sum(acc);
        if (lane == 0u) shared_gate_out[tgid] = hm_sigmoid(sg_dot);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Simdgroup 0 performs exact FP32 softmax + deterministic top-8 selection & renorm
    if (sgid == 0u) {
        // Each of 32 lanes owns 8 experts: lane + i*32
        float vals[8];
        float local_max = -INFINITY;
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            uint e = lane + i * 32u;
            float v = (e < a.num_experts) ? logits[e] : -INFINITY;
            vals[i] = v;
            local_max = fmax(local_max, v);
        }
        float global_max = simd_max(local_max);

        float local_sum = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            uint e = lane + i * 32u;
            float p = (e < a.num_experts) ? exp(vals[i] - global_max) : 0.0f;
            vals[i] = p;
            local_sum += p;
        }
        float inv_sum = 1.0f / simd_sum(local_sum);
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) vals[i] *= inv_sum;

        ushort chosen_id[8];
        float chosen_w[8];
        float w_sum = 0.0f;

        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) {
            float lmax = -1.0f;
            uint le = 9999u;
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                uint e = lane + i * 32u;
                if (vals[i] > lmax || (vals[i] == lmax && e < le)) {
                    lmax = vals[i];
                    le = e;
                }
            }
            float gmax = simd_max(lmax);
            uint cand_e = (lmax == gmax) ? le : 9999u;
            uint win_e = simd_min(cand_e);

            // Mask out the winning expert in its owning lane
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                if (lane + i * 32u == win_e) vals[i] = -2.0f;
            }
            if (lane == 0u) {
                chosen_id[k] = ushort(win_e);
                chosen_w[k] = gmax;
                w_sum += gmax;
            }
        }

        if (lane == 0u) {
            float inv_w = (w_sum > 0.0f) ? (1.0f / w_sum) : 1.0f;
            const size_t base = size_t(tgid) * 8u;
            #pragma unroll
            for (uint k = 0u; k < 8u; ++k) {
                topk_ids[base + k] = chosen_id[k];
                // Match Qwen4MoeTextTopKRouter: router_top_value = (w / sum).to(bfloat16)
                topk_weights[base + k] = float(bfloat(chosen_w[k] * inv_w));
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 2. Single-TG Expert Counting Sort, Deduplication & Indirect Dispatch Builder
//    Eliminates 100% of empty expert threadgroups via GPU indirect dispatch!
//    indirect_args[12] = 4 x MTLDispatchThreadgroupsIndirectArguments:
//      [0..2]  : gate_up GEMV  { inter/4,   1,             n_gemv }
//      [3..5]  : down    GEMV  { hidden/4,  1,             n_gemv }
//      [6..8]  : gate_up NAX   { inter/64,  max_nax_tiles, n_nax  }
//      [9..11] : down    NAX   { hidden/64, max_nax_tiles, n_nax  }
//    Grid: (1, 1, 1), TG: (256, 1, 1)
// ----------------------------------------------------------------------------
kernel void hm_moe_dedup_sort(
    const device ushort* topk_ids [[buffer(0)]],        // [M * 8]
    const device float* topk_weights [[buffer(1)]],     // [M * 8]
    device uint* expert_offsets [[buffer(2)]],          // [257]
    device uint* sorted_tok_slot [[buffer(3)]],         // [M * 8]
    device float* sorted_weights [[buffer(4)]],         // [M * 8]
    device uint* active_gemv_ids [[buffer(5)]],         // [256]
    device uint* active_nax_ids [[buffer(6)]],          // [256]
    device uint* indirect_args [[buffer(7)]],           // [12]
    constant MoeSortArgs& a [[buffer(8)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup atomic_uint counts[256];
    threadgroup uint offsets_s[257];
    threadgroup atomic_uint write_pos[256];

    const uint total_slots = a.M * a.top_k;
    if (tid < 256u) {
        atomic_store_explicit(&counts[tid], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = tid; s < total_slots; s += 256u) {
        uint e = uint(topk_ids[s]);
        atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Exclusive prefix sum + compact active expert lists + indirect dispatch args (< 0.3 us)
    if (tid == 0u) {
        uint acc = 0u;
        uint n_gemv = 0u;
        uint n_nax = 0u;
        uint max_nax_cnt = 0u;
        for (uint e = 0u; e < 256u; ++e) {
            offsets_s[e] = acc;
            uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
            acc += c;
            if (c > 0u) {
                if (c < a.nax_thresh) {
                    active_gemv_ids[n_gemv++] = e;
                } else {
                    active_nax_ids[n_nax++] = e;
                    if (c > max_nax_cnt) max_nax_cnt = c;
                }
            }
        }
        offsets_s[256] = acc;
        uint max_mtiles = (max_nax_cnt + 63u) >> 6u;
        // 0: gate_up GEMV
        indirect_args[0] = (a.inter + 3u) >> 2u;
        indirect_args[1] = 1u;
        indirect_args[2] = n_gemv;
        // 1: down GEMV
        indirect_args[3] = (a.hidden + 3u) >> 2u;
        indirect_args[4] = 1u;
        indirect_args[5] = n_gemv;
        // 2: gate_up NAX
        indirect_args[6] = (a.inter + 63u) >> 6u;
        indirect_args[7] = max_mtiles;
        indirect_args[8] = n_nax;
        // 3: down NAX
        indirect_args[9]  = (a.hidden + 63u) >> 6u;
        indirect_args[10] = max_mtiles;
        indirect_args[11] = n_nax;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 256u) {
        expert_offsets[tid] = offsets_s[tid];
        atomic_store_explicit(&write_pos[tid], offsets_s[tid], memory_order_relaxed);
    }
    if (tid == 0u) {
        expert_offsets[256] = offsets_s[256];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = tid; s < total_slots; s += 256u) {
        uint e = uint(topk_ids[s]);
        uint dst = atomic_fetch_add_explicit(&write_pos[e], 1u, memory_order_relaxed);
        sorted_tok_slot[dst] = s;
        sorted_weights[dst] = topk_weights[s];
    }
}

// ----------------------------------------------------------------------------
// 3a. Fused gate+up+SiLU GEMV per Active Expert (Affine 6b or Affine 8b)
//     Launched via indirect dispatch: Grid = (inter/4, 1, n_active_gemv) -> ZERO idle TGs!
// ----------------------------------------------------------------------------
template <bool IS_6B>
inline void moe_gate_up_silu_gemv_impl(
    const device bfloat* X,
    const device uint* W_q,
    const device HmScaleBias* W_sb,
    const device uint* expert_offsets,
    const device uint* sorted_tok_slot,
    const device uint* active_ids,
    device bfloat* mid_out,
    constant MoeExpertArgs& a,
    uint3 tgid,
    uint sgid,
    uint lane
) {
    const uint e = active_ids[tgid.z];
    const uint off = expert_offsets[e];
    const uint cnt = expert_offsets[e + 1u] - off;

    const uint r = tgid.x * 4u + sgid; // 0 .. inter-1
    if (r >= a.inter) return;

    const uint K = a.hidden;
    const uint n_grp = K >> 6u;
    const uint row_stride_u32 = IS_6B ? (n_grp * 12u) : (n_grp * 16u);
    const size_t exp_rows = size_t(2u * a.inter);

    const size_t gate_row_idx = size_t(e) * exp_rows + size_t(r);
    const size_t up_row_idx   = gate_row_idx + size_t(a.inter);

    const device uint* wg_row = W_q + gate_row_idx * size_t(row_stride_u32);
    const device uint* wu_row = W_q + up_row_idx   * size_t(row_stride_u32);
    const device HmScaleBias* sbg_row = W_sb + gate_row_idx * size_t(n_grp);
    const device HmScaleBias* sbu_row = W_sb + up_row_idx   * size_t(n_grp);

    const uint lane_in_grp = lane & 3u;

    // Fast path for cnt == 1 (common in M=1 and M=4 MTP3 — half the register pressure!)
    if (cnt == 1u) {
        const uint tok0 = sorted_tok_slot[off] >> 3u;
        const device bfloat* x0 = X + size_t(tok0) * size_t(K);
        float ga = 0.0f, ua = 0.0f;
        for (uint kbase = 0u; kbase < K; kbase += 512u) {
            const uint k0 = kbase + lane * 16u;
            if (k0 < K) {
                const uint g = k0 >> 6u;
                const float2 sbg = hm_unpack_sb(sbg_row[g]);
                const float2 sbu = hm_unpack_sb(sbu_row[g]);
                float wg[16], wu[16];
                if constexpr (IS_6B) {
                    hm_load_affine6_16(wg_row + g * 12u, lane_in_grp, sbg.x, sbg.y, wg);
                    hm_load_affine6_16(wu_row + g * 12u, lane_in_grp, sbu.x, sbu.y, wu);
                } else {
                    hm_load_affine8_16((const device uint4*)(wg_row + g * 16u), lane_in_grp, sbg.x, sbg.y, wg);
                    hm_load_affine8_16((const device uint4*)(wu_row + g * 16u), lane_in_grp, sbu.x, sbu.y, wu);
                }
                ga += hm_dot_bf16_16(x0 + k0, wg);
                ua += hm_dot_bf16_16(x0 + k0, wu);
            }
        }
        float gv = simd_sum(ga);
        float uv = simd_sum(ua);
        if (lane == 0u) mid_out[size_t(off) * size_t(a.inter) + size_t(r)] = bfloat(hm_silu(gv) * uv);
        return;
    }

    for (uint t0 = 0u; t0 < cnt; t0 += 4u) {
        const uint ntok = min(4u, cnt - t0);
        uint tok_ids[4];
        #pragma unroll
        for (uint m = 0u; m < 4u; ++m) {
            tok_ids[m] = (m < ntok) ? (sorted_tok_slot[off + t0 + m] >> 3u) : 0u;
        }

        float g_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float u_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        for (uint kbase = 0u; kbase < K; kbase += 512u) {
            const uint k0 = kbase + lane * 16u;
            if (k0 < K) {
                const uint g = k0 >> 6u;

                const float2 sbg = hm_unpack_sb(sbg_row[g]);
                const float2 sbu = hm_unpack_sb(sbu_row[g]);

                float wg[16], wu[16];
                if constexpr (IS_6B) {
                    hm_load_affine6_16(wg_row + g * 12u, lane_in_grp, sbg.x, sbg.y, wg);
                    hm_load_affine6_16(wu_row + g * 12u, lane_in_grp, sbu.x, sbu.y, wu);
                } else {
                    hm_load_affine8_16((const device uint4*)(wg_row + g * 16u), lane_in_grp, sbg.x, sbg.y, wg);
                    hm_load_affine8_16((const device uint4*)(wu_row + g * 16u), lane_in_grp, sbu.x, sbu.y, wu);
                }

                #pragma unroll
                for (uint m = 0u; m < 4u; ++m) {
                    if (m < ntok) {
                        const device bfloat* xm = X + size_t(tok_ids[m]) * size_t(K) + k0;
                        g_acc[m] += hm_dot_bf16_16(xm, wg);
                        u_acc[m] += hm_dot_bf16_16(xm, wu);
                    }
                }
            }
        }

        #pragma unroll
        for (uint m = 0u; m < 4u; ++m) {
            if (m < ntok) {
                float gv = simd_sum(g_acc[m]);
                float uv = simd_sum(u_acc[m]);
                if (lane == 0u) {
                    mid_out[size_t(off + t0 + m) * size_t(a.inter) + size_t(r)] = bfloat(hm_silu(gv) * uv);
                }
            }
        }
    }
}

kernel void hm_moe_gate_up_silu_affine6_gemv(
    const device bfloat* X [[buffer(0)]],
    const device uint* W_q [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    const device uint* expert_offsets [[buffer(3)]],
    const device uint* sorted_tok_slot [[buffer(4)]],
    const device uint* active_ids [[buffer(5)]],
    device bfloat* mid_out [[buffer(6)]],
    constant MoeExpertArgs& a [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    moe_gate_up_silu_gemv_impl<true>(X, W_q, W_sb, expert_offsets, sorted_tok_slot, active_ids, mid_out, a, tgid, sgid, lane);
}

kernel void hm_moe_gate_up_silu_affine8_gemv(
    const device bfloat* X [[buffer(0)]],
    const device uint* W_q [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    const device uint* expert_offsets [[buffer(3)]],
    const device uint* sorted_tok_slot [[buffer(4)]],
    const device uint* active_ids [[buffer(5)]],
    device bfloat* mid_out [[buffer(6)]],
    constant MoeExpertArgs& a [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    moe_gate_up_silu_gemv_impl<false>(X, W_q, W_sb, expert_offsets, sorted_tok_slot, active_ids, mid_out, a, tgid, sgid, lane);
}

// ----------------------------------------------------------------------------
// 3b. Fused gate+up+SiLU NAX int8 x int8 (122 TOPS) for Hot Experts (cnt >= nax_thresh)
//     Grid: (inter / 64 = 8, max_m_tiles, num_experts = 256), TG: (128, 1, 1)
//     Each TG loops over BM=64 token slice for one BN=64 slice of BOTH gate and up,
//     computing silu(gate) * up in registers without writing gate/up to DRAM!
// ----------------------------------------------------------------------------
template <bool IS_6B>
inline void hm_unpack_row_i8(
    const device uint* grp_u32,
    threadgroup int8_t* dst64
) {
    if constexpr (IS_6B) {
        // Unpack 64 x 6-bit [0..63] -> int8 [-32..31]
        #pragma unroll
        for (uint w = 0u; w < 8u; ++w) {
            uint lo = grp_u32[w];
            uint hi = (grp_u32[8u + (w >> 1u)] >> ((w & 1u) * 16u)) & 0xFFFFu;
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                int q = int(((lo >> (i * 4u)) & 0xFu) | (((hi >> (i * 2u)) & 0x3u) << 4u));
                dst64[w * 8u + i] = int8_t(q - 32);
            }
        }
    } else {
        // Flip MSB of 64 x uint8 [0..255] -> int8 [-128..127] via 4 x uint4 XOR
        const device uint4* src4 = (const device uint4*)grp_u32;
        threadgroup uint4* dst4 = (threadgroup uint4*)dst64;
        const uint4 mask = uint4(0x80808080u);
        dst4[0] = src4[0] ^ mask;
        dst4[1] = src4[1] ^ mask;
        dst4[2] = src4[2] ^ mask;
        dst4[3] = src4[3] ^ mask;
    }
}

struct MoeNaxSmem {
    int8_t A_smem[64 * 64];
    int8_t B_smem[64 * 64];
    float s_a[64];
    float sum_a[64];
    float2 sb_w[64];
    uint slot_cache[64];
    float rw_cache[64];
};

template <bool IS_6B>
inline void moe_gate_up_silu_nax_i8_impl(
    const device bfloat* X,
    const device uint* W_q,
    const device HmScaleBias* W_sb,
    const device uint* expert_offsets,
    const device uint* sorted_tok_slot,
    const device uint* active_ids,
    device bfloat* mid_out,
    constant MoeExpertArgs& a,
    threadgroup MoeNaxSmem& sm,
    uint3 tgid,
    uint tid
) {
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 64;
    constexpr float kWeightZeroOffset = IS_6B ? 32.0f : 128.0f;

    const uint e = active_ids[tgid.z];
    const uint off = expert_offsets[e];
    const uint cnt = expert_offsets[e + 1u] - off;

    const uint m0 = tgid.y * uint(BM);
    if (m0 >= cnt) return;
    const uint n0 = tgid.x * uint(BN);
    if (n0 >= a.inter) return;

    const uint K = a.hidden;
    const uint n_grp = K >> 6u;
    const uint row_stride_u32 = IS_6B ? (n_grp * 12u) : (n_grp * 16u);
    const size_t exp_base_row = size_t(e) * size_t(2u * a.inter);

    threadgroup int8_t* A_smem = sm.A_smem;
    threadgroup int8_t* B_smem = sm.B_smem;
    threadgroup float* s_a = sm.s_a;
    threadgroup float* sum_a = sm.sum_a;
    threadgroup float2* sb_w = sm.sb_w;
    threadgroup uint* tok_cache = sm.slot_cache;

    if (tid < uint(BM)) {
        const uint pos = m0 + tid;
        tok_cache[tid] = (pos < cnt) ? (sorted_tok_slot[off + pos] >> 3u) : 0u;
    }

    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tA(A_smem, dextents<int32_t, 2>(BK, BM));
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tB(B_smem, dextents<int32_t, 2>(BK, BN));

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto dot_i32 = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), int32_t>();
    float acc_gate[64];
    float acc_up[64];
    #pragma unroll
    for (uint16_t i = 0; i < dot_i32.get_capacity(); ++i) {
        acc_gate[i] = 0.0f;
        acc_up[i] = 0.0f;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint htid = tid & 63u;
    const bool upper = (tid >= 64u);

    for (uint g = 0u; g < n_grp; ++g) {
        const uint k0 = g * uint(BK);

        // Load & quantize A_smem (threads 0..63) AND gate weights B_smem (threads 64..127) concurrently!
        if (!upper) {
            const uint lm = htid;
            threadgroup int8_t* a_dst = A_smem + lm * BK;
            if (m0 + lm < cnt) {
                const device bfloat* xr = X + size_t(tok_cache[lm]) * size_t(K) + k0;
                float vals[BK];
                float amax = 0.0f;
                #pragma unroll
                for (int k = 0; k < BK; ++k) {
                    float v = float(xr[k]);
                    vals[k] = v;
                    amax = fmax(amax, fabs(v));
                }
                const float sa = amax * (1.0f / 127.0f);
                const float inv_sa = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                int32_t sa_sum = 0;
                #pragma unroll
                for (int k = 0; k < BK; ++k) {
                    int32_t q = clamp(int32_t(rint(vals[k] * inv_sa)), -127, 127);
                    a_dst[k] = int8_t(q);
                    sa_sum += q;
                }
                s_a[lm] = sa;
                sum_a[lm] = float(sa_sum);
            } else {
                #pragma unroll
                for (int k = 0; k < BK; ++k) a_dst[k] = 0;
                s_a[lm] = 0.0f;
                sum_a[lm] = 0.0f;
            }
        } else {
            const uint ln = htid;
            const size_t row_idx = exp_base_row + size_t(n0 + ln);
            const device uint* grp = W_q + row_idx * size_t(row_stride_u32) + g * (IS_6B ? 12u : 16u);
            hm_unpack_row_i8<IS_6B>(grp, B_smem + ln * BK);
            sb_w[ln] = hm_unpack_sb(W_sb[row_idx * size_t(n_grp) + g]);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Pass 1: Gate matmul on 122-TOPS int8 NAX
        op.run(tA, tB, dot_i32);
        #pragma unroll
        for (uint16_t i = 0; i < dot_i32.get_capacity(); ++i) {
            if (dot_i32.is_valid_element(i)) {
                auto idx = dot_i32.get_multidimensional_index(i);
                const float2 sb = sb_w[uint(idx[0])];
                const float sa = s_a[uint(idx[1])];
                const float corr = fma(kWeightZeroOffset, sb.x, sb.y) * sum_a[uint(idx[1])];
                acc_gate[i] = fma(sa, fma(float(dot_i32[i]), sb.x, corr), acc_gate[i]);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Load Up weights into B_smem (A_smem stays hot in TG-SRAM!)
        if (upper) {
            const uint ln = htid;
            const size_t row_idx = exp_base_row + size_t(a.inter + n0 + ln);
            const device uint* grp = W_q + row_idx * size_t(row_stride_u32) + g * (IS_6B ? 12u : 16u);
            hm_unpack_row_i8<IS_6B>(grp, B_smem + ln * BK);
            sb_w[ln] = hm_unpack_sb(W_sb[row_idx * size_t(n_grp) + g]);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Pass 2: Up matmul on 122-TOPS int8 NAX
        op.run(tA, tB, dot_i32);
        #pragma unroll
        for (uint16_t i = 0; i < dot_i32.get_capacity(); ++i) {
            if (dot_i32.is_valid_element(i)) {
                auto idx = dot_i32.get_multidimensional_index(i);
                const float2 sb = sb_w[uint(idx[0])];
                const float sa = s_a[uint(idx[1])];
                const float corr = fma(kWeightZeroOffset, sb.x, sb.y) * sum_a[uint(idx[1])];
                acc_up[i] = fma(sa, fma(float(dot_i32[i]), sb.x, corr), acc_up[i]);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Epilogue: fused silu(gate) * up straight to mid_out
    #pragma unroll
    for (uint16_t i = 0; i < dot_i32.get_capacity(); ++i) {
        if (dot_i32.is_valid_element(i)) {
            auto idx = dot_i32.get_multidimensional_index(i);
            const uint ln = uint(idx[0]);
            const uint lm = uint(idx[1]);
            if (m0 + lm < cnt && n0 + ln < a.inter) {
                mid_out[size_t(off + m0 + lm) * size_t(a.inter) + size_t(n0 + ln)] =
                    bfloat(hm_silu(acc_gate[i]) * acc_up[i]);
            }
        }
    }
}

kernel void hm_moe_gate_up_silu_affine6_nax_i8(
    const device bfloat* X [[buffer(0)]],
    const device uint* W_q [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    const device uint* expert_offsets [[buffer(3)]],
    const device uint* sorted_tok_slot [[buffer(4)]],
    const device uint* active_ids [[buffer(5)]],
    device bfloat* mid_out [[buffer(6)]],
    constant MoeExpertArgs& a [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup MoeNaxSmem sm;
    moe_gate_up_silu_nax_i8_impl<true>(X, W_q, W_sb, expert_offsets, sorted_tok_slot, active_ids, mid_out, a, sm, tgid, tid);
}

kernel void hm_moe_gate_up_silu_affine8_nax_i8(
    const device bfloat* X [[buffer(0)]],
    const device uint* W_q [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    const device uint* expert_offsets [[buffer(3)]],
    const device uint* sorted_tok_slot [[buffer(4)]],
    const device uint* active_ids [[buffer(5)]],
    device bfloat* mid_out [[buffer(6)]],
    constant MoeExpertArgs& a [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup MoeNaxSmem sm;
    moe_gate_up_silu_nax_i8_impl<false>(X, W_q, W_sb, expert_offsets, sorted_tok_slot, active_ids, mid_out, a, sm, tgid, tid);
}

// ----------------------------------------------------------------------------
// 4a. Expert down_proj * routing_weight GEMV (indirect dispatch: ZERO idle TGs!)
// ----------------------------------------------------------------------------
template <bool IS_6B>
inline void moe_down_gemv_impl(
    const device bfloat* mid_in,
    const device uint* W_q,
    const device HmScaleBias* W_sb,
    const device uint* expert_offsets,
    const device uint* sorted_tok_slot,
    const device float* sorted_weights,
    const device uint* active_ids,
    device bfloat* slot_out,
    constant MoeExpertArgs& a,
    uint3 tgid,
    uint sgid,
    uint lane
) {
    const uint e = active_ids[tgid.z];
    const uint off = expert_offsets[e];
    const uint cnt = expert_offsets[e + 1u] - off;

    const uint row = tgid.x * 4u + sgid;
    if (row >= a.hidden) return;

    const uint K = a.inter;
    const uint n_grp = K >> 6u;
    const uint row_stride_u32 = IS_6B ? (n_grp * 12u) : (n_grp * 16u);
    const size_t row_idx = size_t(e) * size_t(a.hidden) + size_t(row);

    const device uint* w_row = W_q + row_idx * size_t(row_stride_u32);
    const device HmScaleBias* sb_row = W_sb + row_idx * size_t(n_grp);
    const uint lane_in_grp = lane & 3u;

    if (cnt == 1u) {
        float acc0 = 0.0f;
        for (uint kbase = 0u; kbase < K; kbase += 512u) {
            const uint k0 = kbase + lane * 16u;
            if (k0 < K) {
                const uint g = k0 >> 6u;
                const float2 sb = hm_unpack_sb(sb_row[g]);
                float wv[16];
                if constexpr (IS_6B) {
                    hm_load_affine6_16(w_row + g * 12u, lane_in_grp, sb.x, sb.y, wv);
                } else {
                    hm_load_affine8_16((const device uint4*)(w_row + g * 16u), lane_in_grp, sb.x, sb.y, wv);
                }
                acc0 += hm_dot_bf16_16(mid_in + size_t(off) * size_t(K) + k0, wv);
            }
        }
        float sum = simd_sum(acc0);
        if (lane == 0u) {
            const uint orig_slot = sorted_tok_slot[off];
            slot_out[size_t(orig_slot) * size_t(a.hidden) + size_t(row)] = bfloat(sum * sorted_weights[off]);
        }
        return;
    }

    for (uint t0 = 0u; t0 < cnt; t0 += 4u) {
        const uint ntok = min(4u, cnt - t0);
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        for (uint kbase = 0u; kbase < K; kbase += 512u) {
            const uint k0 = kbase + lane * 16u;
            if (k0 < K) {
                const uint g = k0 >> 6u;
                const float2 sb = hm_unpack_sb(sb_row[g]);

                float wv[16];
                if constexpr (IS_6B) {
                    hm_load_affine6_16(w_row + g * 12u, lane_in_grp, sb.x, sb.y, wv);
                } else {
                    hm_load_affine8_16((const device uint4*)(w_row + g * 16u), lane_in_grp, sb.x, sb.y, wv);
                }

                #pragma unroll
                for (uint m = 0u; m < 4u; ++m) {
                    if (m < ntok) {
                        const device bfloat* xm = mid_in + size_t(off + t0 + m) * size_t(K) + k0;
                        acc[m] += hm_dot_bf16_16(xm, wv);
                    }
                }
            }
        }

        #pragma unroll
        for (uint m = 0u; m < 4u; ++m) {
            if (m < ntok) {
                float sum = simd_sum(acc[m]);
                if (lane == 0u) {
                    const uint orig_slot = sorted_tok_slot[off + t0 + m];
                    const float rw = sorted_weights[off + t0 + m];
                    slot_out[size_t(orig_slot) * size_t(a.hidden) + size_t(row)] = bfloat(sum * rw);
                }
            }
        }
    }
}

kernel void hm_moe_down_affine6_gemv(
    const device bfloat* mid_in [[buffer(0)]],
    const device uint* W_q [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    const device uint* expert_offsets [[buffer(3)]],
    const device uint* sorted_tok_slot [[buffer(4)]],
    const device float* sorted_weights [[buffer(5)]],
    const device uint* active_ids [[buffer(6)]],
    device bfloat* slot_out [[buffer(7)]],
    constant MoeExpertArgs& a [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    moe_down_gemv_impl<true>(mid_in, W_q, W_sb, expert_offsets, sorted_tok_slot, sorted_weights, active_ids, slot_out, a, tgid, sgid, lane);
}

kernel void hm_moe_down_affine8_gemv(
    const device bfloat* mid_in [[buffer(0)]],
    const device uint* W_q [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    const device uint* expert_offsets [[buffer(3)]],
    const device uint* sorted_tok_slot [[buffer(4)]],
    const device float* sorted_weights [[buffer(5)]],
    const device uint* active_ids [[buffer(6)]],
    device bfloat* slot_out [[buffer(7)]],
    constant MoeExpertArgs& a [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    moe_down_gemv_impl<false>(mid_in, W_q, W_sb, expert_offsets, sorted_tok_slot, sorted_weights, active_ids, slot_out, a, tgid, sgid, lane);
}

// ----------------------------------------------------------------------------
// 4b. Expert down_proj * routing_weight NAX int8 x int8 (indirect dispatch!)
// ----------------------------------------------------------------------------
template <bool IS_6B>
inline void moe_down_nax_i8_impl(
    const device bfloat* mid_in,
    const device uint* W_q,
    const device HmScaleBias* W_sb,
    const device uint* expert_offsets,
    const device uint* sorted_tok_slot,
    const device float* sorted_weights,
    const device uint* active_ids,
    device bfloat* slot_out,
    constant MoeExpertArgs& a,
    threadgroup MoeNaxSmem& sm,
    uint3 tgid,
    uint tid
) {
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 64;
    constexpr float kWeightZeroOffset = IS_6B ? 32.0f : 128.0f;

    const uint e = active_ids[tgid.z];
    const uint off = expert_offsets[e];
    const uint cnt = expert_offsets[e + 1u] - off;

    const uint m0 = tgid.y * uint(BM);
    if (m0 >= cnt) return;
    const uint n0 = tgid.x * uint(BN);
    if (n0 >= a.hidden) return;

    const uint K = a.inter;
    const uint n_grp = K >> 6u;
    const uint row_stride_u32 = IS_6B ? (n_grp * 12u) : (n_grp * 16u);
    const size_t exp_base_row = size_t(e) * size_t(a.hidden);

    threadgroup int8_t* A_smem = sm.A_smem;
    threadgroup int8_t* B_smem = sm.B_smem;
    threadgroup float* s_a = sm.s_a;
    threadgroup float* sum_a = sm.sum_a;
    threadgroup float2* sb_w = sm.sb_w;
    threadgroup uint* orig_slot_cache = sm.slot_cache;
    threadgroup float* rw_cache = sm.rw_cache;

    if (tid < uint(BM)) {
        const uint pos = m0 + tid;
        if (pos < cnt) {
            orig_slot_cache[tid] = sorted_tok_slot[off + pos];
            rw_cache[tid] = sorted_weights[off + pos];
        } else {
            orig_slot_cache[tid] = 0u;
            rw_cache[tid] = 0.0f;
        }
    }

    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tA(A_smem, dextents<int32_t, 2>(BK, BM));
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tB(B_smem, dextents<int32_t, 2>(BK, BN));

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto dot_i32 = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), int32_t>();
    float acc_f32[64];
    #pragma unroll
    for (uint16_t i = 0; i < dot_i32.get_capacity(); ++i) acc_f32[i] = 0.0f;

    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint htid = tid & 63u;
    const bool upper = (tid >= 64u);

    for (uint g = 0u; g < n_grp; ++g) {
        const uint k0 = g * uint(BK);
        if (!upper) {
            const uint lm = htid;
            threadgroup int8_t* a_dst = A_smem + lm * BK;
            if (m0 + lm < cnt) {
                const device bfloat* xr = mid_in + size_t(off + m0 + lm) * size_t(K) + k0;
                float vals[BK];
                float amax = 0.0f;
                #pragma unroll
                for (int k = 0; k < BK; ++k) {
                    float v = float(xr[k]);
                    vals[k] = v;
                    amax = fmax(amax, fabs(v));
                }
                const float sa = amax * (1.0f / 127.0f);
                const float inv_sa = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                int32_t sa_sum = 0;
                #pragma unroll
                for (int k = 0; k < BK; ++k) {
                    int32_t q = clamp(int32_t(rint(vals[k] * inv_sa)), -127, 127);
                    a_dst[k] = int8_t(q);
                    sa_sum += q;
                }
                s_a[lm] = sa;
                sum_a[lm] = float(sa_sum);
            } else {
                #pragma unroll
                for (int k = 0; k < BK; ++k) a_dst[k] = 0;
                s_a[lm] = 0.0f;
                sum_a[lm] = 0.0f;
            }
        } else {
            const uint ln = htid;
            const size_t row_idx = exp_base_row + size_t(n0 + ln);
            const device uint* grp = W_q + row_idx * size_t(row_stride_u32) + g * (IS_6B ? 12u : 16u);
            hm_unpack_row_i8<IS_6B>(grp, B_smem + ln * BK);
            sb_w[ln] = hm_unpack_sb(W_sb[row_idx * size_t(n_grp) + g]);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, dot_i32);

        #pragma unroll
        for (uint16_t i = 0; i < dot_i32.get_capacity(); ++i) {
            if (dot_i32.is_valid_element(i)) {
                auto idx = dot_i32.get_multidimensional_index(i);
                const float2 sb = sb_w[uint(idx[0])];
                const float sa = s_a[uint(idx[1])];
                const float corr = fma(kWeightZeroOffset, sb.x, sb.y) * sum_a[uint(idx[1])];
                acc_f32[i] = fma(sa, fma(float(dot_i32[i]), sb.x, corr), acc_f32[i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint16_t i = 0; i < dot_i32.get_capacity(); ++i) {
        if (dot_i32.is_valid_element(i)) {
            auto idx = dot_i32.get_multidimensional_index(i);
            const uint ln = uint(idx[0]);
            const uint lm = uint(idx[1]);
            if (m0 + lm < cnt && n0 + ln < a.hidden) {
                const uint orig_slot = orig_slot_cache[lm];
                slot_out[size_t(orig_slot) * size_t(a.hidden) + size_t(n0 + ln)] =
                    bfloat(acc_f32[i] * rw_cache[lm]);
            }
        }
    }
}

kernel void hm_moe_down_affine6_nax_i8(
    const device bfloat* mid_in [[buffer(0)]],
    const device uint* W_q [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    const device uint* expert_offsets [[buffer(3)]],
    const device uint* sorted_tok_slot [[buffer(4)]],
    const device float* sorted_weights [[buffer(5)]],
    const device uint* active_ids [[buffer(6)]],
    device bfloat* slot_out [[buffer(7)]],
    constant MoeExpertArgs& a [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup MoeNaxSmem sm;
    moe_down_nax_i8_impl<true>(mid_in, W_q, W_sb, expert_offsets, sorted_tok_slot, sorted_weights, active_ids, slot_out, a, sm, tgid, tid);
}

kernel void hm_moe_down_affine8_nax_i8(
    const device bfloat* mid_in [[buffer(0)]],
    const device uint* W_q [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    const device uint* expert_offsets [[buffer(3)]],
    const device uint* sorted_tok_slot [[buffer(4)]],
    const device float* sorted_weights [[buffer(5)]],
    const device uint* active_ids [[buffer(6)]],
    device bfloat* slot_out [[buffer(7)]],
    constant MoeExpertArgs& a [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup MoeNaxSmem sm;
    moe_down_nax_i8_impl<false>(mid_in, W_q, W_sb, expert_offsets, sorted_tok_slot, sorted_weights, active_ids, slot_out, a, sm, tgid, tid);
}

// ----------------------------------------------------------------------------
// 5. Deterministic Gather (k=0..7) + Shared Expert Gate Add (Zero Atomics!)
//    Grid: (hidden, M, 1) threads
// ----------------------------------------------------------------------------
kernel void hm_moe_gather_add_shared(
    const device bfloat* slot_out [[buffer(0)]],      // [M * 8, hidden]
    const device bfloat* shared_out [[buffer(1)]],    // [M, hidden] (optional)
    const device float* shared_gate [[buffer(2)]],    // [M] (optional)
    device bfloat* Y [[buffer(3)]],                   // [M, hidden]
    constant MoeGatherArgs& a [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint d = gid.x;
    const uint m = gid.y;
    if (d >= a.hidden || m >= a.M) return;

    const size_t base = size_t(m) * size_t(a.top_k);
    float sum = 0.0f;
    #pragma unroll
    for (uint k = 0u; k < 8u; ++k) {
        if (k < a.top_k) {
            sum += float(slot_out[(base + k) * size_t(a.hidden) + size_t(d)]);
        }
    }
    if (a.add_shared != 0u) {
        sum = fma(shared_gate[m], float(shared_out[size_t(m) * size_t(a.hidden) + size_t(d)]), sum);
    }
    Y[size_t(m) * size_t(a.hidden) + size_t(d)] = bfloat(sum);
}
