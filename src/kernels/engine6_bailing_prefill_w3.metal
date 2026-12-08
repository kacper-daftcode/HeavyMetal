// ============================================================================
// HeavyMetal Wave 3 Track B — Prefill Metal 4.1 NAX Kernel Upgrades (M5 Max)
// ============================================================================
// Self-contained, drop-in Metal 4.1 kernels ready to integrate into
// `src/kernels/engine6_bailing.metal` (compiled with `-std=metal4.1 -O2 -I src/kernels`).
//
// Contents:
//   [Upgrade 1] Native Fused 4-bit->BF16 NAX (BM=64, BN=64, BK=64) + LoRA-B Epilogue
//               + Hardware Dynamic-K NAX + LoRA-B Epilogue + Fast NAX LoRA-A
//     - hm_bailing_lora_a_nax_m64                 (TG-SRAM:  4,096 B)
//     - hm_bailing_affine4_nax_bf16_m64           (TG-SRAM:  8,192 B, zero w_bf16 scratch, pipelined)
//     - hm_bailing_affine4_nax_bf16_m64_lora      (TG-SRAM:  8,192 B, zero w_bf16 scratch, pipelined)
//     - hm_bailing_nax_bf16_dynamic_lora          (TG-SRAM:  4,096 B, 2-pass large-M peak 64 TF)
//
//   [Upgrade 2] 23x MoE Prefill (Pipelined BK=32 Split-GU + Pipelined BK=64 Direct-tA Down)
//     - hm_bailing_moe_dedup_scatter_split        (TG-SRAM:  1,072 B, indirect_args[8] = 2)
//     - hm_bailing_moe_gate_up_split_nax_bf16_m64 (TG-SRAM:  8,192 B, 4 TGs/core, adaptive 64/32/16)
//     - hm_bailing_moe_gate_up_split_nax_bf16_m32 (TG-SRAM:  8,192 B, 4 TGs/core, adaptive 32/16)
//     - hm_bailing_moe_swiglu_merge_bf16          (TG-SRAM:      0 B, vectorized uint4 SwiGLU)
//     - hm_bailing_moe_down_nax_bf16_adapt64      (TG-SRAM:  8,192 B, 4 TGs/core, deterministic slot_out)
//     - hm_bailing_moe_down_nax_bf16_adapt32      (TG-SRAM:  8,192 B, 4 TGs/core, deterministic slot_out)
//     - hm_bailing_moe_down_atomic_nax_bf16_adapt64 (TG-SRAM: 8,192 B, optional direct FP32 atomic y_f32)
//     - hm_bailing_moe_down_atomic_nax_bf16_adapt32 (TG-SRAM: 8,192 B, optional direct FP32 atomic y_f32)
//     - hm_bailing_moe_down_gemv_atomic           (TG-SRAM:      0 B, GEMV companion for atomic y_f32)
//     - hm_bailing_f32_to_bf16                    (TG-SRAM:      0 B, vectorized float4->uint4 cast)
//
//   [Upgrade 3] 2-Stage BF16 NAX WY-KDA with BT=32 (Overflow-Proof + 1-Wave Direct Stage 2)
//     - hm_kda_wy_stage1_nax_bt32                 (TG-SRAM: 10,112 B, 3 TGs/core, 2x16 shifted + NAX Schur)
//     - hm_kda_wy_stage2_nax_bt32                 (TG-SRAM: 12,800 B, 2 TGs/core = 1 wave, direct-device)
// ============================================================================

#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "common.metal"

using namespace metal;
using namespace mpp::tensor_ops;

// ----------------------------------------------------------------------------
// Shared Argument Structs (byte-for-byte identical to engine6_bailing.metal)
// ----------------------------------------------------------------------------
struct BailingLoraAArgs {
    uint M;
    uint R_total;
    uint K;
    uint pad;
};

struct BailingAffine4LoraArgs {
    uint M;
    uint N;
    uint K;
    uint out_is_f32;
    uint lora_num_slots;
    uint lora_slot_rows;
    float lora_scale;
    uint pad;
};

struct BailingMoeRouteArgs {
    uint M;
    uint num_experts;
    uint top_k;
    uint n_group;
    uint topk_group;
    uint nax_thresh;
    uint hidden;
    uint inter;
    float scaling_factor;
    uint nax_bm;
};

struct BailingMoeExpertArgs {
    uint M;
    uint hidden;
    uint inter;
    uint num_experts;
};

struct KdaStepArgs {
    uint M;
    uint num_heads;
    uint head_dim;
    uint conv_dim;
    uint qkvfgb_stride;
    uint slot_stride;
    float lower_bound;
    float eps;
};

// ----------------------------------------------------------------------------
// Shared Fast Helpers
// ----------------------------------------------------------------------------
static inline __attribute__((always_inline)) float2 hm_w3_unpack_sb_u32(uint packed) {
    return float2(as_type<float>((packed & 0xFFFFu) << 16u), as_type<float>(packed & 0xFFFF0000u));
}

static inline __attribute__((always_inline)) float hm_w3_silu(float x) {
    return x / (1.0f + exp(-x));
}

static inline __attribute__((always_inline)) float hm_w3_sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

static inline __attribute__((always_inline)) uint4 hm_w3_a4_unpack_8_bf16(uint w, float sc, float bi) {
    const float4 v0 = fma(float4(float(w & 0xFu), float((w >> 4u) & 0xFu),
                                 float((w >> 8u) & 0xFu), float((w >> 12u) & 0xFu)), sc, bi);
    const float4 v1 = fma(float4(float((w >> 16u) & 0xFu), float((w >> 20u) & 0xFu),
                                 float((w >> 24u) & 0xFu), float((w >> 28u) & 0xFu)), sc, bi);
    return uint4(
        as_type<uint>(bfloat2(bfloat(v0.x), bfloat(v0.y))),
        as_type<uint>(bfloat2(bfloat(v0.z), bfloat(v0.w))),
        as_type<uint>(bfloat2(bfloat(v1.x), bfloat(v1.y))),
        as_type<uint>(bfloat2(bfloat(v1.z), bfloat(v1.w)))
    );
}

// ============================================================================
// UPGRADE 1: Fast NAX LoRA-A + Zero-Scratch Pipelined A4-NAX + Fused Dynamic-LoRA
// ============================================================================

// 1A. Fast BF16 NAX LoRA-A GEMM: H[M, R_total] (FP32) = X[M, K] (BF16) @ A[R_total, K]^T (FP16)
//     Grid: ((R_total + 15) / 16, (M + 63) / 64, 1), TG: (128, 1, 1), TG-SRAM: 4,096 B
kernel void hm_bailing_lora_a_nax_m64(
    device bfloat* X [[buffer(0)]],
    const device half* A [[buffer(1)]],
    device float* H [[buffer(2)]],
    constant BailingLoraAArgs& a [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    constexpr int BM = 64, BN = 16, BK = 64;
    const int r0 = int(tgid.x) * BN;
    const int m0 = int(tgid.y) * BM;
    const int M = int(a.M), R = int(a.R_total), K = int(a.K);
    if (r0 >= R || m0 >= M) return;

    threadgroup uint4 B_u4[2][(BN * BK) / 8]; // 4 KiB double-buffered!
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA(X, dextents<int32_t, 2>(K, M));
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tB0((threadgroup bfloat*)B_u4[0], dextents<int32_t, 2>(BK, BN));
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tB1((threadgroup bfloat*)B_u4[1], dextents<int32_t, 2>(BK, BN));

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto mA0 = tA.slice(0, m0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(mA0), decltype(tB0), float>();
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    const uint n_grp = a.K >> 6u;
    const uint lr = tid >> 3u;     // 0..15
    const uint ch = tid & 7u;      // 0..7 (8 halfs = 1 uint4)
    const int gr = r0 + int(lr);

    auto load_a_tile = [&](uint g, threadgroup uint4* dst) {
        if (gr < R) {
            const uint4 raw = *(const device uint4*)(A + size_t(gr) * size_t(K) + size_t(g) * 64u + ch * 8u);
            const half2 h0 = as_type<half2>(raw.x), h1 = as_type<half2>(raw.y);
            const half2 h2 = as_type<half2>(raw.z), h3 = as_type<half2>(raw.w);
            dst[lr * 8u + ch] = uint4(
                as_type<uint>(bfloat2(bfloat(h0.x), bfloat(h0.y))),
                as_type<uint>(bfloat2(bfloat(h1.x), bfloat(h1.y))),
                as_type<uint>(bfloat2(bfloat(h2.x), bfloat(h2.y))),
                as_type<uint>(bfloat2(bfloat(h3.x), bfloat(h3.y)))
            );
        } else {
            dst[lr * 8u + ch] = uint4(0u);
        }
    };

    if (n_grp > 0u) {
        load_a_tile(0u, B_u4[0]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint g = 0u; g < n_grp; ++g) {
            const uint cur = g & 1u;
            const uint nxt = cur ^ 1u;
            if (g + 1u < n_grp) load_a_tile(g + 1u, B_u4[nxt]);
            auto sA = tA.slice(int(g * 64u), m0);
            if (cur == 0u) op.run(sA, tB0, acc);
            else           op.run(sA, tB1, acc);
            if (g + 1u < n_grp) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    tensor<device float, dextents<int32_t, 2>, tensor_inline> tC(H, dextents<int32_t, 2>(R, M));
    auto mC = tC.slice(r0, m0);
    acc.store(mC);
}

// Helper: Fused NAX LoRA-B epilogue (accumulates lora_scale * H_lora @ lora_B^T directly into acc!)
// Reuses 4 KiB of threadgroup scratch (`scratch_u4`: 256 uint4s).
template <int BM, int BN, typename AccT>
static inline void hm_w3_apply_lora_b_nax_epilogue(
    thread AccT& acc,
    const device float* H_lora,
    const device half* lora_B,
    threadgroup uint4* scratch_u4,
    int m0, int n0, int M, int N,
    constant BailingAffine4LoraArgs& a,
    uint tid
) {
    const uint n_last = uint(min(n0 + BN - 1, N - 1));
    const uint sl0 = (a.lora_slot_rows > 0u) ? min(uint(n0) / a.lora_slot_rows, a.lora_num_slots - 1u) : 0u;
    const uint sl1 = (a.lora_slot_rows > 0u) ? min(n_last / a.lora_slot_rows, a.lora_num_slots - 1u) : 0u;
    const size_t h_stride = size_t(a.lora_num_slots) * 16u;

    if (sl0 == sl1) {
        threadgroup bfloat* H_bf = (threadgroup bfloat*)scratch_u4;
        threadgroup bfloat* B_bf = H_bf + BM * 16;

        if (tid < uint(BM)) {
            threadgroup uint4* dst = (threadgroup uint4*)(H_bf + tid * 16u);
            if (m0 + int(tid) < M) {
                const device float4* src = (const device float4*)(H_lora + size_t(m0 + int(tid)) * h_stride + size_t(sl0) * 16u);
                const float4 h0 = src[0] * a.lora_scale, h1 = src[1] * a.lora_scale;
                const float4 h2 = src[2] * a.lora_scale, h3 = src[3] * a.lora_scale;
                dst[0] = uint4(as_type<uint>(bfloat2(bfloat(h0.x), bfloat(h0.y))), as_type<uint>(bfloat2(bfloat(h0.z), bfloat(h0.w))),
                               as_type<uint>(bfloat2(bfloat(h1.x), bfloat(h1.y))), as_type<uint>(bfloat2(bfloat(h1.z), bfloat(h1.w))));
                dst[1] = uint4(as_type<uint>(bfloat2(bfloat(h2.x), bfloat(h2.y))), as_type<uint>(bfloat2(bfloat(h2.z), bfloat(h2.w))),
                               as_type<uint>(bfloat2(bfloat(h3.x), bfloat(h3.y))), as_type<uint>(bfloat2(bfloat(h3.z), bfloat(h3.w))));
            } else { dst[0] = uint4(0u); dst[1] = uint4(0u); }
        } else {
            const uint ln = tid - uint(BM);
            if (ln < uint(BN)) {
                threadgroup uint4* dst = (threadgroup uint4*)(B_bf + ln * 16u);
                if (n0 + int(ln) < N) {
                    const device uint4* src = (const device uint4*)(lora_B + size_t(n0 + int(ln)) * 16u);
                    const uint4 u0 = src[0], u1 = src[1];
                    const half2 h0 = as_type<half2>(u0.x), h1 = as_type<half2>(u0.y);
                    const half2 h2 = as_type<half2>(u0.z), h3 = as_type<half2>(u0.w);
                    const half2 h4 = as_type<half2>(u1.x), h5 = as_type<half2>(u1.y);
                    const half2 h6 = as_type<half2>(u1.z), h7 = as_type<half2>(u1.w);
                    dst[0] = uint4(as_type<uint>(bfloat2(bfloat(h0.x), bfloat(h0.y))), as_type<uint>(bfloat2(bfloat(h1.x), bfloat(h1.y))),
                                   as_type<uint>(bfloat2(bfloat(h2.x), bfloat(h2.y))), as_type<uint>(bfloat2(bfloat(h3.x), bfloat(h3.y))));
                    dst[1] = uint4(as_type<uint>(bfloat2(bfloat(h4.x), bfloat(h4.y))), as_type<uint>(bfloat2(bfloat(h5.x), bfloat(h5.y))),
                                   as_type<uint>(bfloat2(bfloat(h6.x), bfloat(h6.y))), as_type<uint>(bfloat2(bfloat(h7.x), bfloat(h7.y))));
                } else { dst[0] = uint4(0u); dst[1] = uint4(0u); }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tH(H_bf, dextents<int32_t, 2>(16, BM));
        tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tLB(B_bf, dextents<int32_t, 2>(16, BN));
        constexpr auto desc_l = matmul2d_descriptor(
            BM, BN, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc_l, execution_simdgroups<4>> op_l;
        op_l.run(tH, tLB, acc);
    } else {
        // Fallback when a 64-row tile straddles two LoRA slots
        #pragma unroll
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) {
                auto idx = acc.get_multidimensional_index(i);
                const int n = n0 + int(idx[0]), m = m0 + int(idx[1]);
                if (m < M && n < N) {
                    const uint sl = min(uint(n) / a.lora_slot_rows, a.lora_num_slots - 1u);
                    const device float4* hp = (const device float4*)(H_lora + size_t(m) * h_stride + size_t(sl) * 16u);
                    const device half4*  bp = (const device half4*)(lora_B + size_t(n) * 16u);
                    const float ldot = dot(hp[0], float4(bp[0])) + dot(hp[1], float4(bp[1])) +
                                       dot(hp[2], float4(bp[2])) + dot(hp[3], float4(bp[3]));
                    acc[i] = fma(ldot, a.lora_scale, acc[i]);
                }
            }
        }
    }
}

template <int BM, int BN, typename AccT>
static inline void hm_w3_store_acc(
    thread AccT& acc,
    device bfloat* Y_bf16,
    device float* Y_f32,
    int m0, int n0, int M, int N,
    uint out_is_f32
) {
    if (out_is_f32 != 0u) {
        tensor<device float, dextents<int32_t, 2>, tensor_inline> tC(Y_f32, dextents<int32_t, 2>(N, M));
        auto mC = tC.slice(n0, m0);
        acc.store(mC);
    } else if (n0 + BN <= N && ((N & 3) == 0)) {
        #pragma unroll
        for (uint16_t i = 0; i < acc.get_capacity(); i += 4) {
            auto idx0 = acc.get_multidimensional_index(i);
            const int n = n0 + int(idx0[0]), m = m0 + int(idx0[1]);
            if (m < M) {
                *(device uint2*)(Y_bf16 + size_t(m) * size_t(N) + size_t(n)) = uint2(
                    as_type<uint>(bfloat2(bfloat(acc[i + 0]), bfloat(acc[i + 1]))),
                    as_type<uint>(bfloat2(bfloat(acc[i + 2]), bfloat(acc[i + 3])))
                );
            }
        }
    } else {
        #pragma unroll
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) {
                auto idx = acc.get_multidimensional_index(i);
                const int n = n0 + int(idx[0]), m = m0 + int(idx[1]);
                if (m < M && n < N) Y_bf16[size_t(m) * size_t(N) + size_t(n)] = bfloat(acc[i]);
            }
        }
    }
}

// 1B. Single-Pass ZERO-w_bf16-Scratch Pipelined 4-bit->BF16 NAX (BM=64, BN=64, BK=64) + Optional Fused LoRA-B
//     Grid: ((N + 63) / 64, (M + 63) / 64, 1), TG: (128, 1, 1), TG-SRAM: 8,192 B (4 TGs/core!)
//     Recommended for 48 <= M < 256 (beats 2/3-pass pipeline by up to 1.6x!) and whenever w_bf16 scratch is null.
template <bool FUSED_LORA>
inline void hm_bailing_affine4_nax_bf16_m64_impl(
    device bfloat* X,
    const device uint4* W_q4,
    const device uint* W_sb_u32,
    const device float* H_lora,
    const device half* lora_B,
    device bfloat* Y_bf16,
    device float* Y_f32,
    constant BailingAffine4LoraArgs& a,
    threadgroup uint4* B_u4, // 512 uint4 = 8,192 B exact!
    uint2 tgid,
    uint tid
) {
    constexpr int BM = 64, BN = 64, BK = 64;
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

    const uint ln = tid >> 1u;
    const uint half_i = tid & 1u;
    const int gn = n0 + int(ln);
    const bool b_valid = (gn < N);
    const device uint4* w_q_row = b_valid ? (W_q4 + size_t(gn) * row_u4) : W_q4;
    const device uint* w_sb_row = b_valid ? (W_sb_u32 + size_t(gn) * size_t(n_grp)) : W_sb_u32;
    threadgroup uint4* dst4 = B_u4 + ln * 8u + half_i * 4u;

    // Software-pipelined K-loop: prefetch g+1 raw weights & scale/bias into registers during op.run!
    uint4 raw = uint4(0u);
    float2 sb = float2(0.0f);
    if (b_valid && n_grp > 0u) {
        raw = w_q_row[half_i];
        sb = hm_w3_unpack_sb_u32(w_sb_row[0]);
    }

    for (uint g = 0u; g < n_grp; ++g) {
        if (b_valid) {
            dst4[0] = hm_w3_a4_unpack_8_bf16(raw.x, sb.x, sb.y);
            dst4[1] = hm_w3_a4_unpack_8_bf16(raw.y, sb.x, sb.y);
            dst4[2] = hm_w3_a4_unpack_8_bf16(raw.z, sb.x, sb.y);
            dst4[3] = hm_w3_a4_unpack_8_bf16(raw.w, sb.x, sb.y);
        } else {
            dst4[0] = uint4(0u); dst4[1] = uint4(0u); dst4[2] = uint4(0u); dst4[3] = uint4(0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint g_next = g + 1u;
        if (g_next < n_grp && b_valid) {
            raw = w_q_row[size_t(g_next) * 2u + half_i];
            sb = hm_w3_unpack_sb_u32(w_sb_row[g_next]);
        }
        auto sA = tA.slice(int(g * 64u), m0);
        op.run(sA, tB, acc);
        if (g_next < n_grp || FUSED_LORA) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if constexpr (FUSED_LORA) {
        hm_w3_apply_lora_b_nax_epilogue<BM, BN>(acc, H_lora, lora_B, B_u4, m0, n0, M, N, a, tid);
    }
    hm_w3_store_acc<BM, BN>(acc, Y_bf16, Y_f32, m0, n0, M, N, a.out_is_f32);
}

kernel void hm_bailing_affine4_nax_bf16_m64(
    device bfloat* X [[buffer(0)]],
    const device uint4* W_q4 [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    device bfloat* Y_bf16 [[buffer(3)]],
    device float* Y_f32 [[buffer(4)]],
    constant BailingAffine4LoraArgs& a [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup uint4 B_u4[(64 * 64) / 8]; // 8,192 B
    hm_bailing_affine4_nax_bf16_m64_impl<false>(
        X, W_q4, (const device uint*)W_sb, nullptr, nullptr, Y_bf16, Y_f32, a, B_u4, tgid, tid);
}

kernel void hm_bailing_affine4_nax_bf16_m64_lora(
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
    threadgroup uint4 B_u4[(64 * 64) / 8]; // 8,192 B
    hm_bailing_affine4_nax_bf16_m64_impl<true>(
        X, W_q4, (const device uint*)W_sb, H_lora, lora_B, Y_bf16, Y_f32, a, B_u4, tgid, tid);
}

// 1C. Large-M 2-Pass Dynamic-K BF16 NAX + Fused NAX LoRA-B Epilogue
//     Eliminates standalone hm_bailing_lora_b_add pass + 1.51 GB DRAM roundtrip across 18 KDA layers!
//     Grid: ((N + 63) / 64, (M + 63) / 64, 1), TG: (128, 1, 1), TG-SRAM: 4,096 B
//     Recommended for M >= 256 (paired with concurrent dequant_a4_bf16 || hm_bailing_lora_a_nax_m64).
kernel void hm_bailing_nax_bf16_dynamic_lora(
    device bfloat* X [[buffer(0)]],
    device bfloat* W_bf16 [[buffer(1)]],
    const device float* H_lora [[buffer(2)]],
    const device half* lora_B [[buffer(3)]],
    device bfloat* Y_bf16 [[buffer(4)]],
    device float* Y_f32 [[buffer(5)]],
    constant BailingAffine4LoraArgs& a [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    constexpr int BM = 64, BN = 64;
    const int M = int(a.M), N = int(a.N), K = int(a.K);
    const int m0 = int(tgid.y) * BM, n0 = int(tgid.x) * BN;
    if (m0 >= M || n0 >= N) return;

    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA(X, dextents<int32_t, 2>(K, M));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tB(W_bf16, dextents<int32_t, 2>(K, N));
    constexpr auto desc = matmul2d_descriptor(
        BM, BN, static_cast<int>(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mA = tA.slice(0, m0), mB = tB.slice(0, n0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    op.run(mA, mB, acc);

    threadgroup uint4 lora_u4[256]; // 4,096 B (H_bf[64x16] + B_bf[64x16])
    hm_w3_apply_lora_b_nax_epilogue<BM, BN>(acc, H_lora, lora_B, lora_u4, m0, n0, M, N, a, tid);
    hm_w3_store_acc<BM, BN>(acc, Y_bf16, Y_f32, m0, n0, M, N, a.out_is_f32);
}

// ============================================================================
// UPGRADE 2: 23x MoE Prefill (Pipelined 8 KiB BK=32 Split-GU + Pipelined 8 KiB Direct-tA Down)
// ============================================================================

// 2A. Dedup + Counting Sort + Indirect Dispatch Args for Split-GU (`indirect_args[8] = 2`)
//     Grid: (1, 1, 1), TG: (128, 1, 1)
kernel void hm_bailing_moe_dedup_scatter_split(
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
    threadgroup uint sg_c_tot[4], sg_g_tot[4], sg_n_tot[4];

    atomic_store_explicit(&counts[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint total = a.M * a.top_k;
    for (uint idx = tid; idx < total; idx += 128u) {
        const uint e = uint(topk_ids[idx]);
        atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint c = atomic_load_explicit(&counts[tid], memory_order_relaxed);
    const uint is_gemv = (c > 0u && c <= a.nax_thresh) ? 1u : 0u;
    const uint my_nax_tiles = (c > a.nax_thresh) ? ((c + a.nax_bm - 1u) / a.nax_bm) : 0u;

    const uint c_exc = simd_prefix_exclusive_sum(c);
    const uint g_exc = simd_prefix_exclusive_sum(is_gemv);
    const uint t_exc = simd_prefix_exclusive_sum(my_nax_tiles);

    if (lane == 31u) {
        sg_c_tot[sgid] = c_exc + c;
        sg_g_tot[sgid] = g_exc + is_gemv;
        sg_n_tot[sgid] = t_exc + my_nax_tiles;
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
        // [0..2]: gate_up GEMV
        indirect_args[0] = (n_gemv > 0u) ? ((a.inter + 3u) >> 2u) : 0u;
        indirect_args[1] = (n_gemv > 0u) ? 1u : 0u;
        indirect_args[2] = n_gemv;
        // [3..5]: down GEMV
        indirect_args[3] = (n_gemv > 0u) ? ((a.hidden + 7u) >> 3u) : 0u;
        indirect_args[4] = (n_gemv > 0u) ? 1u : 0u;
        indirect_args[5] = n_gemv;
        // [6..8]: Split-GU BF16 NAX (inter/64, tot_tasks, 2) -> z=0 Gate, z=1 Up!
        indirect_args[6] = (tot_tasks > 0u) ? ((a.inter + 63u) >> 6u) : 0u;
        indirect_args[7] = tot_tasks;
        indirect_args[8] = (tot_tasks > 0u) ? 2u : 0u;
        // [9..11]: Down BF16 NAX (hidden/64, tot_tasks, 1)
        indirect_args[9]  = (tot_tasks > 0u) ? ((a.hidden + 63u) >> 6u) : 0u;
        indirect_args[10] = tot_tasks;
        indirect_args[11] = (tot_tasks > 0u) ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < total; idx += 128u) {
        const uint e = uint(topk_ids[idx]);
        const uint pos = atomic_fetch_add_explicit(&cursor[e], 1u, memory_order_relaxed);
        sorted_tok_slot[pos] = idx;
        sorted_weights[pos]  = topk_weights[idx];
    }
}

// 2B. Software-Pipelined BK=32 Zero-Pregather Split Gate/Up BF16 NAX (8,192 B exact -> 4 TGs/core!)
//     - Zero X_sorted pregather (6.3 MB X stays 100% hot in L2/SLC!)
//     - Adaptive BM=64/32/16 eliminates partial M-tile waste across ragged experts
//     - Loads W_sb & W_q (both BK=32 halves) ONCE per g=64 group, prefetched during op.run
//     - Indirect grid: indirect_args[6..8] = (inter/64, tot_tasks, 2), TG: (128, 1, 1)
//     - gate_out = sc.moe_mid, up_out = sc.moe_slot_out (offset 0, 16.8 MB << 50.3 MB, free in Wave 3!)
template <int BM>
inline void hm_bailing_moe_gu_split_pipe_run(
    const device bfloat* X,
    const device uint* W_q,
    const device uint* W_sb,
    const device uint* sorted_tok_slot,
    size_t row_base, uint off, uint cnt, uint m0, uint n0,
    constant BailingMoeExpertArgs& a,
    device bfloat* dst_out,
    threadgroup uint4* A_u4, // 256 uint4 = 4,096 B
    threadgroup uint4* B_u4, // 256 uint4 = 4,096 B (Total = 8,192 B -> 4 TGs/core!)
    uint tid
) {
    constexpr int BN = 64, BK = 32;
    const uint K = a.hidden, n_grp = K >> 6u, row_stride_u32 = n_grp * 8u;
    const uint a_lr = (BM == 64) ? (tid >> 1u) : (BM == 32) ? (tid >> 2u) : (tid >> 3u);
    const uint a_hi = (BM == 64) ? (tid & 1u)  : (BM == 32) ? (tid & 3u)  : (tid & 7u);
    const bool a_valid = (m0 + a_lr < cnt);
    const device uint4* a_row_base = a_valid
        ? (const device uint4*)(X + size_t(sorted_tok_slot[off + m0 + a_lr] >> 3u) * size_t(K))
        : (const device uint4*)X;

    const uint b_ln = tid >> 1u, b_hi = tid & 1u;
    const bool b_valid = (n0 + b_ln < a.inter);
    const size_t b_row_idx = row_base + size_t(n0 + b_ln);
    const device uint* w_sb_row = W_sb + b_row_idx * size_t(n_grp);
    const device uint2* w_q_row = (const device uint2*)(W_q + b_row_idx * size_t(row_stride_u32));
    threadgroup uint4* bd = B_u4 + b_ln * 4u + b_hi * 2u;

    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tA((threadgroup bfloat*)A_u4, dextents<int32_t, 2>(BK, BM));
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tB((threadgroup bfloat*)B_u4, dextents<int32_t, 2>(BK, BN));

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto acc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;

    float2 sb = float2(0.0f);
    uint2 raw0 = uint2(0u), raw1 = uint2(0u);
    if (b_valid) {
        sb = hm_w3_unpack_sb_u32(w_sb_row[0]);
        raw0 = w_q_row[b_hi];
        raw1 = w_q_row[2u + b_hi];
    }
    uint4 a0_0 = uint4(0u), a0_1 = uint4(0u);
    if constexpr (BM == 64) {
        if (a_valid) { a0_0 = a_row_base[a_hi * 2u]; a0_1 = a_row_base[a_hi * 2u + 1u]; }
    } else if constexpr (BM == 32) {
        if (a_valid) a0_0 = a_row_base[a_hi];
    }

    for (uint g = 0u; g < n_grp; ++g) {
        if constexpr (BM == 64) {
            threadgroup uint4* ad = A_u4 + a_lr * 4u + a_hi * 2u;
            ad[0] = a0_0; ad[1] = a0_1;
        } else if constexpr (BM == 32) {
            A_u4[a_lr * 4u + a_hi] = a0_0;
        } else if (tid < 64u) {
            const uint r = tid >> 2u, c = tid & 3u;
            if (m0 + r < cnt) A_u4[tid] = ((const device uint4*)(X + size_t(sorted_tok_slot[off + m0 + r] >> 3u) * size_t(K)))[size_t(g) * 8u + c];
            else              A_u4[tid] = uint4(0u);
        }
        if (b_valid) { bd[0] = hm_w3_a4_unpack_8_bf16(raw0.x, sb.x, sb.y); bd[1] = hm_w3_a4_unpack_8_bf16(raw0.y, sb.x, sb.y); }
        else         { bd[0] = uint4(0u); bd[1] = uint4(0u); }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint4 a1_0 = uint4(0u), a1_1 = uint4(0u);
        if constexpr (BM == 64) {
            if (a_valid) { const device uint4* as = a_row_base + size_t(g) * 8u + 4u + a_hi * 2u; a1_0 = as[0]; a1_1 = as[1]; }
        } else if constexpr (BM == 32) {
            if (a_valid) a1_0 = a_row_base[size_t(g) * 8u + 4u + a_hi];
        }
        op.run(tA, tB, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if constexpr (BM == 64) {
            threadgroup uint4* ad = A_u4 + a_lr * 4u + a_hi * 2u;
            ad[0] = a1_0; ad[1] = a1_1;
        } else if constexpr (BM == 32) {
            A_u4[a_lr * 4u + a_hi] = a1_0;
        } else if (tid < 64u) {
            const uint r = tid >> 2u, c = tid & 3u;
            if (m0 + r < cnt) A_u4[tid] = ((const device uint4*)(X + size_t(sorted_tok_slot[off + m0 + r] >> 3u) * size_t(K)))[size_t(g) * 8u + 4u + c];
            else              A_u4[tid] = uint4(0u);
        }
        if (b_valid) { bd[0] = hm_w3_a4_unpack_8_bf16(raw1.x, sb.x, sb.y); bd[1] = hm_w3_a4_unpack_8_bf16(raw1.y, sb.x, sb.y); }
        else         { bd[0] = uint4(0u); bd[1] = uint4(0u); }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint gn = g + 1u;
        if (gn < n_grp) {
            if (b_valid) {
                sb = hm_w3_unpack_sb_u32(w_sb_row[gn]);
                const device uint2* w2 = w_q_row + size_t(gn) * 4u;
                raw0 = w2[b_hi]; raw1 = w2[2u + b_hi];
            }
            if constexpr (BM == 64) {
                if (a_valid) { const device uint4* as = a_row_base + size_t(gn) * 8u + a_hi * 2u; a0_0 = as[0]; a0_1 = as[1]; }
            } else if constexpr (BM == 32) {
                if (a_valid) a0_0 = a_row_base[size_t(gn) * 8u + a_hi];
            }
        }
        op.run(tA, tB, acc);
        if (gn < n_grp) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); i += 4) {
        auto idx = acc.get_multidimensional_index(i);
        const uint ln = uint(idx[0]), lm = uint(idx[1]);
        if (m0 + lm < cnt && n0 + ln + 3u < a.inter) {
            *(device uint2*)(dst_out + size_t(off + m0 + lm) * size_t(a.inter) + size_t(n0 + ln)) = uint2(
                as_type<uint>(bfloat2(bfloat(acc[i + 0]), bfloat(acc[i + 1]))),
                as_type<uint>(bfloat2(bfloat(acc[i + 2]), bfloat(acc[i + 3])))
            );
        }
    }
}

kernel void hm_bailing_moe_gate_up_split_nax_bf16_m64(
    const device bfloat* X [[buffer(0)]],
    const device uint* W_q [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    const device uint* expert_offsets [[buffer(3)]],
    const device uint* sorted_tok_slot [[buffer(4)]],
    const device uint* nax_tasks [[buffer(5)]],
    device bfloat* gate_out [[buffer(6)]],
    device bfloat* up_out [[buffer(7)]],
    constant BailingMoeExpertArgs& a [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint task = nax_tasks[tgid.y];
    const uint e = task >> 16u, m0 = (task & 0xFFFFu) * 64u, n0 = tgid.x * 64u;
    const bool is_up = (tgid.z != 0u);
    const uint off = expert_offsets[e], cnt = expert_offsets[e + 1u] - off;
    if (m0 >= cnt || n0 >= a.inter) return;
    const uint rem = cnt - m0;
    const size_t row_base = size_t(e) * size_t(2u * a.inter) + (is_up ? size_t(a.inter) : 0ul);
    device bfloat* dst = is_up ? up_out : gate_out;
    threadgroup uint4 A_u4[256], B_u4[256]; // 8,192 B exact
    if (rem > 32u)      hm_bailing_moe_gu_split_pipe_run<64>(X, W_q, (const device uint*)W_sb, sorted_tok_slot, row_base, off, cnt, m0, n0, a, dst, A_u4, B_u4, tid);
    else if (rem > 16u) hm_bailing_moe_gu_split_pipe_run<32>(X, W_q, (const device uint*)W_sb, sorted_tok_slot, row_base, off, cnt, m0, n0, a, dst, A_u4, B_u4, tid);
    else                hm_bailing_moe_gu_split_pipe_run<16>(X, W_q, (const device uint*)W_sb, sorted_tok_slot, row_base, off, cnt, m0, n0, a, dst, A_u4, B_u4, tid);
}

kernel void hm_bailing_moe_gate_up_split_nax_bf16_m32(
    const device bfloat* X [[buffer(0)]],
    const device uint* W_q [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    const device uint* expert_offsets [[buffer(3)]],
    const device uint* sorted_tok_slot [[buffer(4)]],
    const device uint* nax_tasks [[buffer(5)]],
    device bfloat* gate_out [[buffer(6)]],
    device bfloat* up_out [[buffer(7)]],
    constant BailingMoeExpertArgs& a [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint task = nax_tasks[tgid.y];
    const uint e = task >> 16u, m0 = (task & 0xFFFFu) * 32u, n0 = tgid.x * 64u;
    const bool is_up = (tgid.z != 0u);
    const uint off = expert_offsets[e], cnt = expert_offsets[e + 1u] - off;
    if (m0 >= cnt || n0 >= a.inter) return;
    const uint rem = cnt - m0;
    const size_t row_base = size_t(e) * size_t(2u * a.inter) + (is_up ? size_t(a.inter) : 0ul);
    device bfloat* dst = is_up ? up_out : gate_out;
    threadgroup uint4 A_u4[256], B_u4[256]; // 8,192 B exact
    if (rem > 16u) hm_bailing_moe_gu_split_pipe_run<32>(X, W_q, (const device uint*)W_sb, sorted_tok_slot, row_base, off, cnt, m0, n0, a, dst, A_u4, B_u4, tid);
    else           hm_bailing_moe_gu_split_pipe_run<16>(X, W_q, (const device uint*)W_sb, sorted_tok_slot, row_base, off, cnt, m0, n0, a, dst, A_u4, B_u4, tid);
}

// 2C. Vectorized In-Place SwiGLU Merge: gate_mid[i] = silu(gate_mid[i]) * up_buf[i]
//     Dispatch threads: ((M * 8 * inter) / 8, 1, 1), TG: (128, 1, 1)
//     Note: Run BEFORE moe_gu_gemv (or only on NAX experts); moe_gu_gemv overwrites GEMV expert slices.
kernel void hm_bailing_moe_swiglu_merge_bf16(
    device uint4* gate_mid [[buffer(0)]],
    const device uint4* up_buf [[buffer(1)]],
    constant BailingMoeExpertArgs& a [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    const uint total_u4 = (a.M * 8u * a.inter) >> 3u;
    if (gid >= total_u4) return;
    const uint4 gv = gate_mid[gid];
    const uint4 uv = up_buf[gid];
    const bfloat2 g0 = as_type<bfloat2>(gv.x), g1 = as_type<bfloat2>(gv.y);
    const bfloat2 g2 = as_type<bfloat2>(gv.z), g3 = as_type<bfloat2>(gv.w);
    const bfloat2 u0 = as_type<bfloat2>(uv.x), u1 = as_type<bfloat2>(uv.y);
    const bfloat2 u2 = as_type<bfloat2>(uv.z), u3 = as_type<bfloat2>(uv.w);
    gate_mid[gid] = uint4(
        as_type<uint>(bfloat2(bfloat(hm_w3_silu(float(g0.x)) * float(u0.x)), bfloat(hm_w3_silu(float(g0.y)) * float(u0.y)))),
        as_type<uint>(bfloat2(bfloat(hm_w3_silu(float(g1.x)) * float(u1.x)), bfloat(hm_w3_silu(float(g1.y)) * float(u1.y)))),
        as_type<uint>(bfloat2(bfloat(hm_w3_silu(float(g2.x)) * float(u2.x)), bfloat(hm_w3_silu(float(g2.y)) * float(u2.y)))),
        as_type<uint>(bfloat2(bfloat(hm_w3_silu(float(g3.x)) * float(u3.x)), bfloat(hm_w3_silu(float(g3.y)) * float(u3.y))))
    );
}

// 2D. Software-Pipelined BK=64 Direct-tA MoE Down BF16 NAX (8,192 B exact -> 4 TGs/core!)
//     - ZERO A_smem: reads contiguous mid_out[off..off+cnt-1, K] directly via device tensor slice
//     - Aliases slot_cache & rw_cache into dead B_u4 -> keeps TG-SRAM at exact 8,192 B (4 TGs/core!)
//     - Adaptive BM=64/32/16 + software-pipelined g+1 W_q/W_sb prefetch
//     - Supports BOTH deterministic slot_out (ATOMIC_OUT=false) and direct FP32 atomic y_f32 (ATOMIC_OUT=true)
//     Indirect grid: indirect_args[9..11] = (hidden/64, tot_tasks, 1), TG: (128, 1, 1)
template <int BM, bool ATOMIC_OUT>
inline void hm_bailing_moe_dn_pipe_run(
    device bfloat* mid_out,
    const device uint* W_q,
    const device uint* W_sb,
    const device uint* sorted_tok_slot,
    const device float* sorted_weights,
    size_t exp_base_row, uint off, uint cnt, uint m0, uint n0,
    constant BailingMoeExpertArgs& a,
    device bfloat* slot_out,
    device atomic_float* y_f32,
    threadgroup uint4* B_u4, // 512 uint4 = 8,192 B exact!
    uint tid
) {
    constexpr int BN = 64, BK = 64;
    const uint K = a.inter, n_grp = K >> 6u, row_stride_u32 = n_grp * 8u;
    const uint b_ln = tid >> 1u, b_hi = tid & 1u;
    const bool b_valid = (n0 + b_ln < a.hidden);
    const size_t b_row_idx = exp_base_row + size_t(n0 + b_ln);
    const device uint* w_sb_row = W_sb + b_row_idx * size_t(n_grp);
    const device uint4* w_q_row = (const device uint4*)(W_q + b_row_idx * size_t(row_stride_u32));
    threadgroup uint4* bd = B_u4 + b_ln * 8u + b_hi * 4u;

    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA(
        mid_out + size_t(off) * size_t(K), dextents<int32_t, 2>(int(K), int(cnt)));
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tB(
        (threadgroup bfloat*)B_u4, dextents<int32_t, 2>(BK, BN));

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mA0 = tA.slice(0, int(m0));
    auto acc = op.template get_destination_cooperative_tensor<decltype(mA0), decltype(tB), float>();
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;

    uint4 raw = uint4(0u);
    float2 sb = float2(0.0f);
    if (b_valid) {
        raw = w_q_row[b_hi];
        sb = hm_w3_unpack_sb_u32(w_sb_row[0]);
    }

    for (uint g = 0u; g < n_grp; ++g) {
        if (b_valid) {
            bd[0] = hm_w3_a4_unpack_8_bf16(raw.x, sb.x, sb.y);
            bd[1] = hm_w3_a4_unpack_8_bf16(raw.y, sb.x, sb.y);
            bd[2] = hm_w3_a4_unpack_8_bf16(raw.z, sb.x, sb.y);
            bd[3] = hm_w3_a4_unpack_8_bf16(raw.w, sb.x, sb.y);
        } else {
            bd[0] = uint4(0u); bd[1] = uint4(0u); bd[2] = uint4(0u); bd[3] = uint4(0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint gn = g + 1u;
        if (gn < n_grp && b_valid) {
            raw = w_q_row[size_t(gn) * 2u + b_hi];
            sb = hm_w3_unpack_sb_u32(w_sb_row[gn]);
        }
        auto sA = tA.slice(int(g * 64u), int(m0));
        op.run(sA, tB, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup uint* slot_cache = (threadgroup uint*)B_u4;
    threadgroup float* rw_cache = (threadgroup float*)(slot_cache + BM);
    if (tid < uint(BM)) {
        const uint pos = m0 + tid;
        slot_cache[tid] = (pos < cnt) ? (ATOMIC_OUT ? (sorted_tok_slot[off + pos] >> 3u) : sorted_tok_slot[off + pos]) : 0u;
        rw_cache[tid]   = (pos < cnt) ? sorted_weights[off + pos] : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if constexpr (ATOMIC_OUT) {
        #pragma unroll
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) {
                auto idx = acc.get_multidimensional_index(i);
                const uint ln = uint(idx[0]), lm = uint(idx[1]);
                if (m0 + lm < cnt && n0 + ln < a.hidden) {
                    atomic_fetch_add_explicit(
                        y_f32 + size_t(slot_cache[lm]) * size_t(a.hidden) + size_t(n0 + ln),
                        acc[i] * rw_cache[lm], memory_order_relaxed);
                }
            }
        }
    } else {
        #pragma unroll
        for (uint16_t i = 0; i < acc.get_capacity(); i += 4) {
            auto idx = acc.get_multidimensional_index(i);
            const uint ln = uint(idx[0]), lm = uint(idx[1]);
            if (m0 + lm < cnt && n0 + ln + 3u < a.hidden) {
                const uint ts = slot_cache[lm];
                const float rw = rw_cache[lm];
                *(device uint2*)(slot_out + size_t(ts) * size_t(a.hidden) + size_t(n0 + ln)) = uint2(
                    as_type<uint>(bfloat2(bfloat(acc[i + 0] * rw), bfloat(acc[i + 1] * rw))),
                    as_type<uint>(bfloat2(bfloat(acc[i + 2] * rw), bfloat(acc[i + 3] * rw)))
                );
            }
        }
    }
}

kernel void hm_bailing_moe_down_nax_bf16_adapt64(
    device bfloat* mid_out [[buffer(0)]],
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
    const uint task = nax_tasks[tgid.y];
    const uint e = task >> 16u, m0 = (task & 0xFFFFu) * 64u, n0 = tgid.x * 64u;
    const uint off = expert_offsets[e], cnt = expert_offsets[e + 1u] - off;
    if (m0 >= cnt || n0 >= a.hidden) return;
    const uint rem = cnt - m0;
    threadgroup uint4 B_u4[512]; // 8,192 B exact
    const size_t base = size_t(e) * size_t(a.hidden);
    if (rem > 32u)      hm_bailing_moe_dn_pipe_run<64, false>(mid_out, W_q, (const device uint*)W_sb, sorted_tok_slot, sorted_weights, base, off, cnt, m0, n0, a, slot_out, nullptr, B_u4, tid);
    else if (rem > 16u) hm_bailing_moe_dn_pipe_run<32, false>(mid_out, W_q, (const device uint*)W_sb, sorted_tok_slot, sorted_weights, base, off, cnt, m0, n0, a, slot_out, nullptr, B_u4, tid);
    else                hm_bailing_moe_dn_pipe_run<16, false>(mid_out, W_q, (const device uint*)W_sb, sorted_tok_slot, sorted_weights, base, off, cnt, m0, n0, a, slot_out, nullptr, B_u4, tid);
}

kernel void hm_bailing_moe_down_nax_bf16_adapt32(
    device bfloat* mid_out [[buffer(0)]],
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
    const uint task = nax_tasks[tgid.y];
    const uint e = task >> 16u, m0 = (task & 0xFFFFu) * 32u, n0 = tgid.x * 64u;
    const uint off = expert_offsets[e], cnt = expert_offsets[e + 1u] - off;
    if (m0 >= cnt || n0 >= a.hidden) return;
    const uint rem = cnt - m0;
    threadgroup uint4 B_u4[512]; // 8,192 B exact
    const size_t base = size_t(e) * size_t(a.hidden);
    if (rem > 16u) hm_bailing_moe_dn_pipe_run<32, false>(mid_out, W_q, (const device uint*)W_sb, sorted_tok_slot, sorted_weights, base, off, cnt, m0, n0, a, slot_out, nullptr, B_u4, tid);
    else           hm_bailing_moe_dn_pipe_run<16, false>(mid_out, W_q, (const device uint*)W_sb, sorted_tok_slot, sorted_weights, base, off, cnt, m0, n0, a, slot_out, nullptr, B_u4, tid);
}

// 2E. Optional Direct FP32 Atomic-Accumulate MoE Down Path (eliminates 50.3 MB slot_out traffic!)
kernel void hm_bailing_moe_down_atomic_nax_bf16_adapt64(
    device bfloat* mid_out [[buffer(0)]],
    const device uint* W_q [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    const device uint* expert_offsets [[buffer(3)]],
    const device uint* sorted_tok_slot [[buffer(4)]],
    const device float* sorted_weights [[buffer(5)]],
    const device uint* nax_tasks [[buffer(6)]],
    device atomic_float* y_f32 [[buffer(7)]],
    constant BailingMoeExpertArgs& a [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint task = nax_tasks[tgid.y];
    const uint e = task >> 16u, m0 = (task & 0xFFFFu) * 64u, n0 = tgid.x * 64u;
    const uint off = expert_offsets[e], cnt = expert_offsets[e + 1u] - off;
    if (m0 >= cnt || n0 >= a.hidden) return;
    const uint rem = cnt - m0;
    threadgroup uint4 B_u4[512]; // 8,192 B exact
    const size_t base = size_t(e) * size_t(a.hidden);
    if (rem > 32u)      hm_bailing_moe_dn_pipe_run<64, true>(mid_out, W_q, (const device uint*)W_sb, sorted_tok_slot, sorted_weights, base, off, cnt, m0, n0, a, nullptr, y_f32, B_u4, tid);
    else if (rem > 16u) hm_bailing_moe_dn_pipe_run<32, true>(mid_out, W_q, (const device uint*)W_sb, sorted_tok_slot, sorted_weights, base, off, cnt, m0, n0, a, nullptr, y_f32, B_u4, tid);
    else                hm_bailing_moe_dn_pipe_run<16, true>(mid_out, W_q, (const device uint*)W_sb, sorted_tok_slot, sorted_weights, base, off, cnt, m0, n0, a, nullptr, y_f32, B_u4, tid);
}

kernel void hm_bailing_moe_down_atomic_nax_bf16_adapt32(
    device bfloat* mid_out [[buffer(0)]],
    const device uint* W_q [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    const device uint* expert_offsets [[buffer(3)]],
    const device uint* sorted_tok_slot [[buffer(4)]],
    const device float* sorted_weights [[buffer(5)]],
    const device uint* nax_tasks [[buffer(6)]],
    device atomic_float* y_f32 [[buffer(7)]],
    constant BailingMoeExpertArgs& a [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint task = nax_tasks[tgid.y];
    const uint e = task >> 16u, m0 = (task & 0xFFFFu) * 32u, n0 = tgid.x * 64u;
    const uint off = expert_offsets[e], cnt = expert_offsets[e + 1u] - off;
    if (m0 >= cnt || n0 >= a.hidden) return;
    const uint rem = cnt - m0;
    threadgroup uint4 B_u4[512]; // 8,192 B exact
    const size_t base = size_t(e) * size_t(a.hidden);
    if (rem > 16u) hm_bailing_moe_dn_pipe_run<32, true>(mid_out, W_q, (const device uint*)W_sb, sorted_tok_slot, sorted_weights, base, off, cnt, m0, n0, a, nullptr, y_f32, B_u4, tid);
    else           hm_bailing_moe_dn_pipe_run<16, true>(mid_out, W_q, (const device uint*)W_sb, sorted_tok_slot, sorted_weights, base, off, cnt, m0, n0, a, nullptr, y_f32, B_u4, tid);
}

kernel void hm_bailing_moe_down_gemv_atomic(
    const device bfloat* mid_out [[buffer(0)]],
    const device uint2* W_q4 [[buffer(1)]],
    const device HmScaleBias* W_sb [[buffer(2)]],
    const device uint* expert_offsets [[buffer(3)]],
    const device uint* sorted_tok_slot [[buffer(4)]],
    const device float* sorted_weights [[buffer(5)]],
    const device uint* active_gemv_ids [[buffer(6)]],
    device atomic_float* y_f32 [[buffer(7)]],
    constant BailingMoeExpertArgs& a [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint e = active_gemv_ids[tgid.z];
    const uint off = expert_offsets[e];
    const uint cnt = expert_offsets[e + 1u] - off;
    if (cnt == 0u) return;

    const uint row0 = tgid.x * 8u + sgid * 2u;
    const uint K = a.inter;
    const uint n_grp = K >> 6u;
    const size_t row_u2 = size_t(K >> 4u);
    const size_t base0 = size_t(e) * size_t(a.hidden) + size_t(row0);
    const device uint* sb_u32 = (const device uint*)W_sb;

    for (uint t = 0u; t < cnt; ++t) {
        const uint tok = sorted_tok_slot[off + t] >> 3u;
        const float rw = sorted_weights[off + t];
        const device bfloat* mp = mid_out + size_t(off + t) * size_t(K);
        float acc0 = 0.0f, acc1 = 0.0f;
        for (uint kb = 0u; kb < K; kb += 512u) {
            const uint k0 = kb + lane * 16u;
            const uint wi = k0 >> 4u;
            const uint g  = k0 >> 6u;
            const device uint4* xp = (const device uint4*)(mp + k0);
            const uint4 x0 = xp[0], x1 = xp[1];
            const bfloat2 b0 = as_type<bfloat2>(x0.x), b1 = as_type<bfloat2>(x0.y);
            const bfloat2 b2 = as_type<bfloat2>(x0.z), b3 = as_type<bfloat2>(x0.w);
            const bfloat2 b4 = as_type<bfloat2>(x1.x), b5 = as_type<bfloat2>(x1.y);
            const bfloat2 b6 = as_type<bfloat2>(x1.z), b7 = as_type<bfloat2>(x1.w);
            const float4 f0 = float4(float(b0.x), float(b0.y), float(b1.x), float(b1.y));
            const float4 f1 = float4(float(b2.x), float(b2.y), float(b3.x), float(b3.y));
            const float4 f2 = float4(float(b4.x), float(b4.y), float(b5.x), float(b5.y));
            const float4 f3 = float4(float(b6.x), float(b6.y), float(b7.x), float(b7.y));
            const float sx = dot(f0 + f1 + f2 + f3, float4(1.0f));

            auto dot16 = [&](uint2 r) -> float {
                const float4 q0 = float4(float(r.x & 0xFu), float((r.x >> 4u) & 0xFu), float((r.x >> 8u) & 0xFu), float((r.x >> 12u) & 0xFu));
                const float4 q1 = float4(float((r.x >> 16u) & 0xFu), float((r.x >> 20u) & 0xFu), float((r.x >> 24u) & 0xFu), float((r.x >> 28u) & 0xFu));
                const float4 q2 = float4(float(r.y & 0xFu), float((r.y >> 4u) & 0xFu), float((r.y >> 8u) & 0xFu), float((r.y >> 12u) & 0xFu));
                const float4 q3 = float4(float((r.y >> 16u) & 0xFu), float((r.y >> 20u) & 0xFu), float((r.y >> 24u) & 0xFu), float((r.y >> 28u) & 0xFu));
                return dot(f0, q0) + dot(f1, q1) + dot(f2, q2) + dot(f3, q3);
            };

            if (row0 < a.hidden) {
                const uint2 r0 = W_q4[base0 * row_u2 + wi];
                const float2 s0 = hm_w3_unpack_sb_u32(sb_u32[base0 * size_t(n_grp) + g]);
                acc0 += fma(dot16(r0), s0.x, sx * s0.y);
            }
            if (row0 + 1u < a.hidden) {
                const uint2 r1 = W_q4[(base0 + 1ul) * row_u2 + wi];
                const float2 s1 = hm_w3_unpack_sb_u32(sb_u32[(base0 + 1ul) * size_t(n_grp) + g]);
                acc1 += fma(dot16(r1), s1.x, sx * s1.y);
            }
        }
        const float v0 = simd_sum(acc0) * rw;
        const float v1 = simd_sum(acc1) * rw;
        if (lane == 0u) {
            if (row0 < a.hidden)      atomic_fetch_add_explicit(y_f32 + size_t(tok) * size_t(a.hidden) + size_t(row0), v0, memory_order_relaxed);
            if (row0 + 1u < a.hidden) atomic_fetch_add_explicit(y_f32 + size_t(tok) * size_t(a.hidden) + size_t(row0 + 1u), v1, memory_order_relaxed);
        }
    }
}

kernel void hm_bailing_f32_to_bf16(
    const device float4* src [[buffer(0)]],
    device uint4* dst [[buffer(1)]],
    constant uint& n_vec8 [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= n_vec8) return;
    const float4 a = src[gid * 2u + 0u];
    const float4 b = src[gid * 2u + 1u];
    dst[gid] = uint4(
        as_type<uint>(bfloat2(bfloat(a.x), bfloat(a.y))),
        as_type<uint>(bfloat2(bfloat(a.z), bfloat(a.w))),
        as_type<uint>(bfloat2(bfloat(b.x), bfloat(b.y))),
        as_type<uint>(bfloat2(bfloat(b.z), bfloat(b.w)))
    );
}

// ============================================================================
// UPGRADE 3: 2-Stage 64 TFLOPS BF16 NAX WY-KDA with BT=32
// ============================================================================
// Scratch layout inside sc.moe_slot_out (24,576 * M bytes; fits ALL M >= 6!):
//   num_chunks = (M + 31) >> 5
//   mat_bytes  = M * 2048 * 2                         (4,096 * M bytes each)
//   W_buf      = offset 0
//   U_buf      = offset mat_bytes
//   Kdec_buf   = offset 2 * mat_bytes
//   Qdec_buf   = offset 3 * mat_bytes
//   exp_last   = offset 4 * mat_bytes                 (num_chunks * 16 * 128 * 4 bytes)
//   A_qk       = offset exp_last + num_chunks * 8192  (num_chunks * 16 * 1024 * 2 bytes)
//   Total      = 16,384 * M + 40,960 * num_chunks     (M=2048: 36.18 MB <= 50.33 MB!)

struct KdaWyS1Bt32Smem {
    bfloat Kp[16][128];  // 4,096 B
    bfloat Km[16][128];  // 4,096 B
    float A16[16][16];   // 1,024 B (reused for Block (0,0) then Block (1,1))
    bfloat A10[16][16];  //   512 B (Cross-block (1,0))
    float beta[32];      //   128 B
    float q_inv[32];     //   128 B
    float k_inv[32];     //   128 B
};                       // Total: 10,112 B (< 10 KiB -> 3 TGs/core!)

// 3A. Stage 1 (BT=32): 100% Parallel across (ceil(M/32), 16) TGs, TG: (128, 1, 1)
//     - 2x16 block-shifted Gram matrices: |exp_arg| <= 37.5 in diagonal blocks, <= 0 in cross block
//       and all Kdec/Qdec/W_init -> 100% overflow/underflow-proof even at g = -5.0 every step!
//     - NAX-accelerated Schur cross-term A_10 @ W0 and A_10 @ U0 + exact FP32 16-row diagonal solves.
kernel void hm_kda_wy_stage1_nax_bt32(
    const device bfloat* qkv_conv [[buffer(0)]],
    const device bfloat* qkvfgb [[buffer(1)]],
    const device bfloat* A_log [[buffer(2)]],
    const device bfloat* dt_bias [[buffer(3)]],
    device bfloat* W_out [[buffer(4)]],       // [M, 2048]
    device bfloat* U_out [[buffer(5)]],       // [M, 2048]
    device bfloat* Kdec_out [[buffer(6)]],    // [M, 2048]
    device bfloat* Qdec_out [[buffer(7)]],    // [M, 2048]
    device float* exp_last_out [[buffer(8)]], // [num_chunks, 16, 128]
    device bfloat* A_qk_out [[buffer(9)]],    // [num_chunks, 16, 1024]
    constant KdaStepArgs& a [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint c = tgid.x, h = tgid.y, t0 = c * 32u;
    if (t0 >= a.M || h >= 16u) return;
    const uint c_len = min(32u, a.M - t0);
    const uint last_i = c_len - 1u;
    const uint n0_last = min(15u, last_i);

    const float exp_A = exp(float(A_log[h]));
    const float dt_b_tid = float(dt_bias[h * 128u + tid]);
    const float inv_sqrt_d = rsqrt(128.0f);
    const uint q_off_base = h * 128u, k_off_base = 2048u + h * 128u;
    const uint v_off_base = 4096u + h * 128u, f_off_base = 6144u + h * 128u;
    const uint b_off = 10240u + h;

    threadgroup KdaWyS1Bt32Smem sm;
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tKp(&sm.Kp[0][0], dextents<int32_t, 2>(128, 16));
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tKm(&sm.Km[0][0], dextents<int32_t, 2>(128, 16));
    constexpr auto desc_a = matmul2d_descriptor(16, 16, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc_a, execution_simdgroups<4>> op_a;

    // 1. Per-row L2 norms (q_inv, k_inv), beta, and zero upper-right A_qk_out
    for (uint r = 0u; r < 8u; ++r) {
        const uint i = sgid * 8u + r;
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
            if (lane == 0u) { sm.q_inv[i] = rsqrt(q_sq + a.eps) * inv_sqrt_d; sm.k_inv[i] = rsqrt(k_sq + a.eps); }
        } else if (lane == 0u) { sm.q_inv[i] = 0.0f; sm.k_inv[i] = 0.0f; }
    }
    if (tid < 32u) {
        sm.beta[tid] = (tid < c_len) ? hm_w3_sigmoid(float(qkvfgb[size_t(t0 + tid) * size_t(a.qkvfgb_stride) + b_off])) : 0.0f;
    }
    device bfloat* aqk_dst = A_qk_out + (size_t(c) * 16u + size_t(h)) * 1024u;
    {
        const uint r0 = tid >> 3u, c0 = 16u + (tid & 7u) * 2u;
        *(device uint*)(aqk_dst + r0 * 32u + c0) = 0u;
        if (c_len <= 16u) {
            const uint r1 = 16u + (tid >> 3u), c1 = (tid & 7u) * 4u;
            *(device uint2*)(aqk_dst + r1 * 32u + c1) = uint2(0u);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Phase A: Half 0 (tokens 0..15)
    float g_run = 0.0f, g_first0 = 0.0f, g_last0 = 0.0f;
    float ep0[16];
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) {
        if (i < c_len) {
            const float fv = float(qkvfgb[size_t(t0 + i) * size_t(a.qkvfgb_stride) + f_off_base + tid]);
            g_run += a.lower_bound * hm_w3_sigmoid(exp_A * (fv + dt_b_tid));
        }
        ep0[i] = g_run;
        if (i == 0u)      g_first0 = g_run;
        if (i == n0_last) g_last0  = g_run;
    }
    const float g_m0 = 0.5f * (g_first0 + g_last0);
    const float exp_m0 = exp(g_m0);

    #pragma unroll
    for (uint r = 0u; r < 16u; ++r) {
        if (r < c_len) {
            const float e_v = exp(ep0[r] - g_m0);
            ep0[r] = e_v;
            const float kn = float(qkv_conv[size_t(t0 + r) * size_t(a.conv_dim) + k_off_base + tid]) * sm.k_inv[r];
            sm.Kp[r][tid] = bfloat(kn * e_v);
            sm.Km[r][tid] = bfloat(kn / e_v);
        } else {
            ep0[r] = 0.0f;
            sm.Kp[r][tid] = bfloat(0.0f);
            sm.Km[r][tid] = bfloat(0.0f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // A_kk (0,0) -> sm.A16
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

    // Solve W0 & U0 in exact FP32 (unrolled 16 regs, zero stack spills!)
    {
        float w0[16], u0[16];
        #pragma unroll
        for (uint i = 0u; i < 16u; ++i) {
            if (i < c_len) {
                const float bi = sm.beta[i];
                float wi = bi * (float(sm.Kp[i][tid]) * exp_m0);
                float ui = bi * float(qkv_conv[size_t(t0 + i) * size_t(a.conv_dim) + v_off_base + tid]);
                #pragma unroll
                for (uint j = 0u; j < i; ++j) {
                    const float aij = sm.A16[i][j];
                    wi = fma(-aij, w0[j], wi);
                    ui = fma(-aij, u0[j], ui);
                }
                w0[i] = wi; u0[i] = ui;
                W_out[size_t(t0 + i) * 2048u + size_t(h) * 128u + tid] = bfloat(wi);
                U_out[size_t(t0 + i) * 2048u + size_t(h) * 128u + tid] = bfloat(ui);
            } else { w0[i] = 0.0f; u0[i] = 0.0f; }
        }
    }

    // Q0 -> sm.Kp & Qdec_out[0..15]
    #pragma unroll
    for (uint r = 0u; r < 16u; ++r) {
        if (r < c_len) {
            const float qn = float(qkv_conv[size_t(t0 + r) * size_t(a.conv_dim) + q_off_base + tid]) * sm.q_inv[r];
            const float qp = qn * ep0[r];
            sm.Kp[r][tid] = bfloat(qp);
            Qdec_out[size_t(t0 + r) * 2048u + size_t(h) * 128u + tid] = bfloat(qp * exp_m0);
        } else { sm.Kp[r][tid] = bfloat(0.0f); }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // A_qk (0,0) -> aqk_dst[0..15][0..15]
    {
        auto acc = op_a.template get_destination_cooperative_tensor<decltype(tKp), decltype(tKm), float>();
        op_a.run(tKp, tKm, acc);
        #pragma unroll
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) {
                auto idx = acc.get_multidimensional_index(i);
                const uint col = uint(idx[0]), row = uint(idx[1]);
                aqk_dst[row * 32u + col] = bfloat((row >= col && row < c_len) ? acc[i] : 0.0f);
            }
        }
    }

    // Fast exit for short tail chunks (c_len <= 16)
    if (c_len <= 16u) {
        const float exp_end_m0 = exp(g_last0 - g_m0);
        exp_last_out[(size_t(c) * 16u + size_t(h)) * 128u + tid] = exp(g_last0);
        #pragma unroll
        for (uint r = 0u; r < 16u; ++r) {
            if (r < c_len) Kdec_out[size_t(t0 + r) * 2048u + size_t(h) * 128u + tid] = bfloat(float(sm.Km[r][tid]) * exp_end_m0);
        }
        return;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Phase B: Half 1 (tokens 16..31)
    float g_first1 = 0.0f, g_last = 0.0f;
    float G1[16];
    #pragma unroll
    for (uint r = 0u; r < 16u; ++r) {
        const uint i = 16u + r;
        if (i < c_len) {
            const float fv = float(qkvfgb[size_t(t0 + i) * size_t(a.qkvfgb_stride) + f_off_base + tid]);
            g_run += a.lower_bound * hm_w3_sigmoid(exp_A * (fv + dt_b_tid));
        }
        G1[r] = g_run;
        if (r == 0u)     g_first1 = g_run;
        if (i == last_i) g_last   = g_run;
    }
    exp_last_out[(size_t(c) * 16u + size_t(h)) * 128u + tid] = exp(g_last);

    const float g_m1 = 0.5f * (g_first1 + g_last);
    const float scale_bnd = exp(g_last0 - g_m0);
    const float scale_m1_bnd = exp(g_m1 - g_last0);
    const float exp_end_bnd = exp(g_last - g_last0);
    const float exp_end_m1 = exp(g_last - g_m1);
    const float exp_last0 = exp(g_last0);
    float ep1[16], w_init1[16];

    #pragma unroll
    for (uint r = 0u; r < 16u; ++r) {
        const float km_bnd = float(sm.Km[r][tid]) * scale_bnd;
        sm.Km[r][tid] = bfloat(km_bnd);
        Kdec_out[size_t(t0 + r) * 2048u + size_t(h) * 128u + tid] = bfloat(km_bnd * exp_end_bnd);
        const uint ri = 16u + r;
        if (ri < c_len) {
            const float e_1 = exp(G1[r] - g_m1);
            ep1[r] = e_1;
            const float kn_i = float(qkv_conv[size_t(t0 + ri) * size_t(a.conv_dim) + k_off_base + tid]) * sm.k_inv[ri];
            const float kp_b = (kn_i * e_1) * scale_m1_bnd;
            sm.Kp[r][tid] = bfloat(kp_b);
            w_init1[r] = sm.beta[ri] * (kp_b * exp_last0);
        } else {
            ep1[r] = 0.0f;
            sm.Kp[r][tid] = bfloat(0.0f);
            w_init1[r] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // A_kk (1,0) -> sm.A10
    {
        auto acc = op_a.template get_destination_cooperative_tensor<decltype(tKp), decltype(tKm), float>();
        op_a.run(tKp, tKm, acc);
        #pragma unroll
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) {
                auto idx = acc.get_multidimensional_index(i);
                const uint col = uint(idx[0]), row = uint(idx[1]);
                sm.A10[row][col] = bfloat((16u + row < c_len) ? (sm.beta[16u + row] * acc[i]) : 0.0f);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Q1 for Cross-block (1,0) + Qdec_out[16..31]
    #pragma unroll
    for (uint r = 0u; r < 16u; ++r) {
        const uint ri = 16u + r;
        if (ri < c_len) {
            const float qn = float(qkv_conv[size_t(t0 + ri) * size_t(a.conv_dim) + q_off_base + tid]) * sm.q_inv[ri];
            const float qp_b = (qn * ep1[r]) * scale_m1_bnd;
            sm.Kp[r][tid] = bfloat(qp_b);
            Qdec_out[size_t(t0 + ri) * 2048u + size_t(h) * 128u + tid] = bfloat(qp_b * exp_last0);
        } else { sm.Kp[r][tid] = bfloat(0.0f); }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // A_qk (1,0) -> aqk_dst[16..31][0..15]
    {
        auto acc = op_a.template get_destination_cooperative_tensor<decltype(tKp), decltype(tKm), float>();
        op_a.run(tKp, tKm, acc);
        #pragma unroll
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) {
                auto idx = acc.get_multidimensional_index(i);
                const uint col = uint(idx[0]), row = uint(idx[1]);
                aqk_dst[(16u + row) * 32u + col] = bfloat((16u + row < c_len) ? acc[i] : 0.0f);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Block (1,1): K1 -> sm.Kp, sm.Km & Kdec_out[16..31]
    #pragma unroll
    for (uint r = 0u; r < 16u; ++r) {
        const uint ri = 16u + r;
        if (ri < c_len) {
            const float e_1 = ep1[r];
            const float kn = float(qkv_conv[size_t(t0 + ri) * size_t(a.conv_dim) + k_off_base + tid]) * sm.k_inv[ri];
            const float km_1 = kn / e_1;
            sm.Kp[r][tid] = bfloat(kn * e_1);
            sm.Km[r][tid] = bfloat(km_1);
            Kdec_out[size_t(t0 + ri) * 2048u + size_t(h) * 128u + tid] = bfloat(km_1 * exp_end_m1);
        } else {
            sm.Kp[r][tid] = bfloat(0.0f);
            sm.Km[r][tid] = bfloat(0.0f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // A_kk (1,1) -> sm.A16
    {
        auto acc = op_a.template get_destination_cooperative_tensor<decltype(tKp), decltype(tKm), float>();
        op_a.run(tKp, tKm, acc);
        #pragma unroll
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) {
                auto idx = acc.get_multidimensional_index(i);
                const uint col = uint(idx[0]), row = uint(idx[1]);
                sm.A16[row][col] = (row > col && 16u + row < c_len) ? (sm.beta[16u + row] * acc[i]) : 0.0f;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Q1 -> sm.Kp for A_qk (1,1)
    #pragma unroll
    for (uint r = 0u; r < 16u; ++r) {
        const uint ri = 16u + r;
        if (ri < c_len) {
            const float qn = float(qkv_conv[size_t(t0 + ri) * size_t(a.conv_dim) + q_off_base + tid]) * sm.q_inv[ri];
            sm.Kp[r][tid] = bfloat(qn * ep1[r]);
        } else { sm.Kp[r][tid] = bfloat(0.0f); }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // A_qk (1,1) -> aqk_dst[16..31][16..31]
    {
        auto acc = op_a.template get_destination_cooperative_tensor<decltype(tKp), decltype(tKm), float>();
        op_a.run(tKp, tKm, acc);
        #pragma unroll
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) {
                auto idx = acc.get_multidimensional_index(i);
                const uint col = uint(idx[0]), row = uint(idx[1]);
                aqk_dst[(16u + row) * 32u + (16u + col)] = bfloat((row >= col && 16u + row < c_len) ? acc[i] : 0.0f);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    // Schur Cross-terms via 64 TF BF16 NAX: Cross_W = A10 @ W0, Cross_U = A10 @ U0
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tA10(&sm.A10[0][0], dextents<int32_t, 2>(16, 16));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tWdev(W_out, dextents<int32_t, 2>(2048, int(a.M)));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tUdev(U_out, dextents<int32_t, 2>(2048, int(a.M)));
    constexpr auto desc_c = matmul2d_descriptor(16, 64, 16, false, false, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc_c, execution_simdgroups<4>> op_c;
    {
        auto sW0 = tWdev.slice(int(h * 128u), int(t0));
        auto sW1 = tWdev.slice(int(h * 128u + 64u), int(t0));
        auto cw0 = op_c.template get_destination_cooperative_tensor<decltype(tA10), decltype(sW0), float>();
        auto cw1 = op_c.template get_destination_cooperative_tensor<decltype(tA10), decltype(sW1), float>();
        op_c.run(tA10, sW0, cw0);
        op_c.run(tA10, sW1, cw1);

        auto sU0 = tUdev.slice(int(h * 128u), int(t0));
        auto sU1 = tUdev.slice(int(h * 128u + 64u), int(t0));
        auto cu0 = op_c.template get_destination_cooperative_tensor<decltype(tA10), decltype(sU0), float>();
        auto cu1 = op_c.template get_destination_cooperative_tensor<decltype(tA10), decltype(sU1), float>();
        op_c.run(tA10, sU0, cu0);
        op_c.run(tA10, sU1, cu1);

        #pragma unroll
        for (uint16_t i = 0; i < cw0.get_capacity(); ++i) {
            if (cw0.is_valid_element(i)) {
                auto idx = cw0.get_multidimensional_index(i);
                const uint ld = uint(idx[0]), lr = uint(idx[1]);
                sm.Kp[lr][ld]       = bfloat(cw0[i]);
                sm.Kp[lr][64u + ld] = bfloat(cw1[i]);
                sm.Km[lr][ld]       = bfloat(cu0[i]);
                sm.Km[lr][64u + ld] = bfloat(cu1[i]);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Solve W1 & U1 in exact FP32 (unrolled 16 regs, zero stack spills!)
    {
        float w1[16], u1[16];
        #pragma unroll
        for (uint r = 0u; r < 16u; ++r) {
            const uint i = 16u + r;
            if (i < c_len) {
                float wi = w_init1[r] - float(sm.Kp[r][tid]);
                float ui = sm.beta[i] * float(qkv_conv[size_t(t0 + i) * size_t(a.conv_dim) + v_off_base + tid]) - float(sm.Km[r][tid]);
                #pragma unroll
                for (uint j = 0u; j < r; ++j) {
                    const float aij = sm.A16[r][j];
                    wi = fma(-aij, w1[j], wi);
                    ui = fma(-aij, u1[j], ui);
                }
                w1[r] = wi; u1[r] = ui;
                W_out[size_t(t0 + i) * 2048u + size_t(h) * 128u + tid] = bfloat(wi);
                U_out[size_t(t0 + i) * 2048u + size_t(h) * 128u + tid] = bfloat(ui);
            } else { w1[r] = 0.0f; u1[r] = 0.0f; }
        }
    }
}

// 3B. Stage 2 (BT=32): 1-Wave 12.5 KiB Direct-Device Vectorized BF16 NAX State Propagation
//     - Grid: (4, 16, 1) = 64 TGs -> runs in ONE SINGLE WAVE on 40 cores (12,800 B <= 16 KiB -> 2 TGs/core!)
//     - TG: (128, 1, 1)
//     - ZERO X_bf TG-SRAM: reads W_in, Qdec_in, Kdec_in directly from device tensors (SLC-hot!)
//     - ONLY 3 barriers/chunk (4x fewer barriers than BT=16!) + vectorized uint2/float4 ops
struct KdaWyS2Bt32Smem {
    bfloat S_bf[128][32];  // 8,192 B
    bfloat D_bf[32][32];   // 2,048 B
    bfloat A_bf[32][32];   // 2,048 B
    float el[128];         //   512 B
};                         // Total: 12,800 B (12.5 KiB -> 2 TGs/core!)

kernel void hm_kda_wy_stage2_nax_bt32(
    device bfloat* W_in [[buffer(0)]],
    const device bfloat* U_in [[buffer(1)]],
    device bfloat* Kdec_in [[buffer(2)]],
    device bfloat* Qdec_in [[buffer(3)]],
    const device float* exp_last_in [[buffer(4)]],
    const device bfloat* A_qk_in [[buffer(5)]],
    device float* S_state [[buffer(6)]],
    device bfloat* core_out [[buffer(7)]],
    constant KdaStepArgs& a [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint v_block = tgid.x, h = tgid.y;
    if (v_block >= 4u || h >= 16u || a.M == 0u) return;
    const uint v_base = v_block * 32u;
    device float* s_head = S_state + size_t(h) * (128u * 128u);

    threadgroup KdaWyS2Bt32Smem sm;
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tW(W_in, dextents<int32_t, 2>(2048, int(a.M)));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tQ(Qdec_in, dextents<int32_t, 2>(2048, int(a.M)));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tK(Kdec_in, dextents<int32_t, 2>(2048, int(a.M)));
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tS(&sm.S_bf[0][0], dextents<int32_t, 2>(32, 128));
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tD(&sm.D_bf[0][0], dextents<int32_t, 2>(32, 32));
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tA(&sm.A_bf[0][0], dextents<int32_t, 2>(32, 32));

    constexpr auto desc_xs  = matmul2d_descriptor(32, 32, 128, false, false, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_ad  = matmul2d_descriptor(32, 32,  32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_upd = matmul2d_descriptor(64, 32,  32, true,  false, false, matmul2d_descriptor::mode::multiply_accumulate);

    matmul2d<desc_xs,  execution_simdgroups<4>> op_xs;
    matmul2d<desc_ad,  execution_simdgroups<4>> op_ad;
    matmul2d<desc_upd, execution_simdgroups<4>> op_upd;

    auto sK0_init = tK.slice(int(h * 128u), 0);
    auto S_hi = op_upd.template get_destination_cooperative_tensor<decltype(sK0_init), decltype(tD), float>();
    auto S_lo = op_upd.template get_destination_cooperative_tensor<decltype(sK0_init), decltype(tD), float>();

    #pragma unroll
    for (uint16_t i = 0; i < S_hi.get_capacity(); i += 4) {
        auto idx = S_hi.get_multidimensional_index(i);
        const uint lv = uint(idx[0]), lk = uint(idx[1]);
        const float4 hi = *(const device float4*)(s_head + size_t(lk) * 128u + size_t(v_base + lv));
        const float4 lo = *(const device float4*)(s_head + size_t(64u + lk) * 128u + size_t(v_base + lv));
        S_hi[i + 0] = hi.x; S_hi[i + 1] = hi.y; S_hi[i + 2] = hi.z; S_hi[i + 3] = hi.w;
        S_lo[i + 0] = lo.x; S_lo[i + 1] = lo.y; S_lo[i + 2] = lo.z; S_lo[i + 3] = lo.w;
    }

    const uint num_chunks = (a.M + 31u) >> 5u;
    for (uint c = 0u; c < num_chunks; ++c) {
        const uint t0 = c * 32u;
        const uint c_len = min(32u, a.M - t0);

        #pragma unroll
        for (uint16_t i = 0; i < S_hi.get_capacity(); i += 4) {
            auto idx = S_hi.get_multidimensional_index(i);
            const uint lv = uint(idx[0]), lk = uint(idx[1]);
            *(threadgroup uint2*)(&sm.S_bf[lk][lv]) = uint2(
                as_type<uint>(bfloat2(bfloat(S_hi[i + 0]), bfloat(S_hi[i + 1]))),
                as_type<uint>(bfloat2(bfloat(S_hi[i + 2]), bfloat(S_hi[i + 3])))
            );
            *(threadgroup uint2*)(&sm.S_bf[64u + lk][lv]) = uint2(
                as_type<uint>(bfloat2(bfloat(S_lo[i + 0]), bfloat(S_lo[i + 1]))),
                as_type<uint>(bfloat2(bfloat(S_lo[i + 2]), bfloat(S_lo[i + 3])))
            );
        }
        sm.el[tid] = exp_last_in[(size_t(c) * 16u + size_t(h)) * 128u + tid];
        ((threadgroup uint4*)(&sm.A_bf[0][0]))[tid] = ((const device uint4*)(A_qk_in + (size_t(c) * 16u + size_t(h)) * 1024u))[tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            auto sW = tW.slice(int(h * 128u), int(t0));
            auto ws = op_xs.template get_destination_cooperative_tensor<decltype(sW), decltype(tS), float>();
            op_xs.run(sW, tS, ws);
            #pragma unroll
            for (uint16_t i = 0; i < ws.get_capacity(); i += 4) {
                auto idx = ws.get_multidimensional_index(i);
                const uint lv = uint(idx[0]), lr = uint(idx[1]);
                if (lr < c_len) {
                    const uint2 uv = *(const device uint2*)(U_in + size_t(t0 + lr) * 2048u + size_t(h) * 128u + v_base + lv);
                    const bfloat2 u01 = as_type<bfloat2>(uv.x), u23 = as_type<bfloat2>(uv.y);
                    *(threadgroup uint2*)(&sm.D_bf[lr][lv]) = uint2(
                        as_type<uint>(bfloat2(bfloat(float(u01.x) - ws[i + 0]), bfloat(float(u01.y) - ws[i + 1]))),
                        as_type<uint>(bfloat2(bfloat(float(u23.x) - ws[i + 2]), bfloat(float(u23.y) - ws[i + 3])))
                    );
                } else {
                    *(threadgroup uint2*)(&sm.D_bf[lr][lv]) = uint2(0u);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            auto sQ = tQ.slice(int(h * 128u), int(t0));
            auto out_t = op_xs.template get_destination_cooperative_tensor<decltype(sQ), decltype(tS), float>();
            op_xs.run(sQ, tS, out_t);
            op_ad.run(tA, tD, out_t);
            #pragma unroll
            for (uint16_t i = 0; i < out_t.get_capacity(); i += 4) {
                auto idx = out_t.get_multidimensional_index(i);
                const uint lv = uint(idx[0]), lr = uint(idx[1]);
                if (lr < c_len) {
                    *(device uint2*)(core_out + size_t(t0 + lr) * 2048u + size_t(h) * 128u + v_base + lv) = uint2(
                        as_type<uint>(bfloat2(bfloat(out_t[i + 0]), bfloat(out_t[i + 1]))),
                        as_type<uint>(bfloat2(bfloat(out_t[i + 2]), bfloat(out_t[i + 3])))
                    );
                }
            }
        }

        #pragma unroll
        for (uint16_t i = 0; i < S_hi.get_capacity(); i += 4) {
            auto idx = S_hi.get_multidimensional_index(i);
            const uint lk = uint(idx[1]);
            const float e_hi = sm.el[lk];
            const float e_lo = sm.el[64u + lk];
            S_hi[i + 0] *= e_hi; S_hi[i + 1] *= e_hi; S_hi[i + 2] *= e_hi; S_hi[i + 3] *= e_hi;
            S_lo[i + 0] *= e_lo; S_lo[i + 1] *= e_lo; S_lo[i + 2] *= e_lo; S_lo[i + 3] *= e_lo;
        }
        auto sK0 = tK.slice(int(h * 128u), int(t0));
        auto sK1 = tK.slice(int(h * 128u + 64u), int(t0));
        op_upd.run(sK0, tD, S_hi);
        op_upd.run(sK1, tD, S_lo);
        if (c + 1u < num_chunks) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint16_t i = 0; i < S_hi.get_capacity(); i += 4) {
        auto idx = S_hi.get_multidimensional_index(i);
        const uint lv = uint(idx[0]), lk = uint(idx[1]);
        *(device float4*)(s_head + size_t(lk) * 128u + size_t(v_base + lv)) = float4(S_hi[i + 0], S_hi[i + 1], S_hi[i + 2], S_hi[i + 3]);
        *(device float4*)(s_head + size_t(64u + lk) * 128u + size_t(v_base + lv)) = float4(S_lo[i + 0], S_lo[i + 1], S_lo[i + 2], S_lo[i + 3]);
    }
}
