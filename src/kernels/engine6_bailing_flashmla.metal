#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

// ============================================================================
// Standard (Non-Absorbed) Metal 4.1 BF16 NAX FlashMLA Prefill for Apple M5 Max
//
// Target: Edge0-8B-A1B (BailingMoeV3) 6-layer MLA prefill (past_len == 0, M >= 64)
//   - num_heads = 16, kv_lora_rank = 512, qk_nope_head_dim = 128,
//     qk_rope_head_dim = 64, v_head_dim = 128, attn_scale = 1 / sqrt(192)
//   - 2-kernel pipeline replacing 4-kernel absorbed prefill:
//       1. hm_mla_expand_kv_nax         : c_kv -> K_nope [16,M,128], V [16,M,128],
//                                         K_pe [M,64], fused Q_pe RoPE [16,M,64]
//                                         (0 B TG-SRAM, BK=512 zero-copy NAX, ~60 TF)
//       2. hm_mla_flash_prefill_nax_std : Causal FlashAttention-2 (BM=32, BN=128,
//                                         D_K=192, D_V=128, 16.0 KiB TG-SRAM = 2 TGs/core,
//                                         head-coalesced reversed-Q grid, half-width BN=64
//                                         diagonal tile, coalesced uint4 sigmoid-gated output)
//   - Zero extra VRAM: K_nope + Q_pe + K_pe (6272*M B) fit inside existing mla_q_lat_buf
//     (18432*M B); V (4096*M B) fits inside existing mla_o_lat_buf (16384*M B).
//   - Compiles cleanly with: xcrun -sdk macosx metal -std=metal4.1 -O2
// ============================================================================

constant float kMlaStdLog2E = 1.44269504088896340736f;

static inline __attribute__((always_inline)) float hm_mla_std_sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

struct MlaExpandKvArgs {
    uint M;              // Number of prefill tokens (positions 0..M-1, past_len == 0)
    uint mla_layer_idx;  // 0..5
    uint num_mla_layers; // 6
    uint max_pages;      // Stride of page_tables per slot
    uint slot_id;        // Slot index into page_tables
    float rope_theta;    // 6000000.0f
    uint pad0;
    uint pad1;
};

struct MlaFlashStdArgs {
    uint M;              // Number of prefill tokens (past_len == 0)
    uint past_len;       // Reserved (0 for non-absorbed prefill)
    uint mla_layer_idx;  // 0..5 (unused in kernel, kept for ABI symmetry)
    uint num_mla_layers; // 6
    uint max_pages;
    uint slot_id;
    float attn_scale;    // 1.0f / sqrt(192.0f)
    float rope_theta;    // 6000000.0f
};

// ----------------------------------------------------------------------------
// Kernel 1: hm_mla_expand_kv_nax
//   Expands paged latent c_kv [page, layer, 64, 0..511] via 64 TF BF16 NAX:
//     - K_nope[h, m, 0..127] = c_kv[m, 0..511] @ W_uk_T[h, 512, 128]      (transpose_right = false)
//     - V_out[h, m, 0..127]  = c_kv[m, 0..511] @ W_uv[h, 128, 512]^T      (transpose_right = true)
//     - K_pe_pack[m, 0..63]  = kv_pool[..., 512..575] (packed once by h=0, tgid.x=0)
//     - Q_pe_out[h, m, 0..63]= interleaved_rope(q_b[m, h, 128..191], positions[m])
//
// Grid: (4, (M + 63) / 64, 16), TG: (128, 1, 1), staticTGMem: 0 B
// ----------------------------------------------------------------------------
kernel void hm_mla_expand_kv_nax(
    device bfloat* kv_pool [[buffer(0)]],        // [num_pages, 6, 64, 576]
    const device int* page_tables [[buffer(1)]], // [max_slots, max_pages]
    device bfloat* W_uk_T [[buffer(2)]],         // [16, 512, 128]
    device bfloat* W_uv [[buffer(3)]],           // [16, 128, 512]
    const device bfloat* q_b [[buffer(4)]],      // [M, 16, 192] (stride 3072)
    const device int* positions [[buffer(5)]],   // [M]
    device bfloat* K_nope [[buffer(6)]],         // [16, M, 128] (head-major)
    device bfloat* V_out [[buffer(7)]],          // [16, M, 128] (head-major)
    device bfloat* K_pe_pack [[buffer(8)]],      // [M, 64] (shared across all 16 heads)
    device bfloat* Q_pe_out [[buffer(9)]],       // [16, M, 64] (head-major, RoPE applied)
    constant MlaExpandKvArgs& a [[buffer(10)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr int BM = 64;
    constexpr int BN = 64;
    const uint m0 = tgid.y * uint(BM);
    const uint h = tgid.z;
    if (m0 >= a.M || h >= 16u) return;

    const uint nb = min(uint(BM), a.M - m0);
    const device int* pt = page_tables + size_t(a.slot_id) * size_t(a.max_pages);
    const uint page_id = uint(pt[m0 >> 6u]);
    device bfloat* page_kv = kv_pool + (size_t(page_id) * size_t(a.num_mla_layers) + size_t(a.mla_layer_idx)) * (64u * 576u);

    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tC(page_kv, dextents<int32_t, 2>(576, int(nb)));
    auto sc = tC.slice(0, 0);

    if (tgid.x < 2u) {
        // K_nope [M, 128] = c_kv [M, 512] @ W_uk_T[h, 512, 128]
        const int n0 = int(tgid.x) * BN;
        device bfloat* wk_h = W_uk_T + size_t(h) * (512u * 128u);
        device bfloat* k_h  = K_nope + size_t(h) * size_t(a.M) * 128u;
        tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tWk(wk_h, dextents<int32_t, 2>(128, 512));
        tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tKdst(k_h, dextents<int32_t, 2>(128, int(a.M)));
        constexpr auto desc_k = matmul2d_descriptor(
            BM, BN, 512, false, false, false, matmul2d_descriptor::mode::multiply);
        matmul2d<desc_k, execution_simdgroups<4>> op_k;
        auto swk = tWk.slice(n0, 0);
        auto dK = tKdst.slice(n0, int(m0));
        op_k.run(sc, swk, dK);

        // Pack shared K_pe [M, 64] once (h == 0, tgid.x == 0)
        if (h == 0u && tgid.x == 0u) {
            const uint lm = tid >> 1u;
            const uint hi = tid & 1u;
            if (lm < nb) {
                const device uint4* src = (const device uint4*)(page_kv + size_t(lm) * 576u + 512u) + hi * 4u;
                device uint4* dst = (device uint4*)(K_pe_pack + size_t(m0 + lm) * 64u) + hi * 4u;
                dst[0] = src[0]; dst[1] = src[1]; dst[2] = src[2]; dst[3] = src[3];
            }
        }

        // Fused Q_pe interleaved RoPE split across tgid.x == 0 (rows 0..31) & tgid.x == 1 (rows 32..63)
        const uint r_off = tgid.x * 32u + sgid * 8u;
        const float inv_freq = exp(-log(a.rope_theta) * (float(2u * lane) / 64.0f));
        device bfloat* qp_h = Q_pe_out + size_t(h) * size_t(a.M) * 64u;
        #pragma unroll
        for (uint rr = 0u; rr < 8u; ++rr) {
            const uint lm = r_off + rr;
            if (lm < nb) {
                const uint gm = m0 + lm;
                const device bfloat* qpe = q_b + size_t(gm) * 3072u + size_t(h) * 192u + 128u;
                const float angle = float(uint(positions[gm])) * inv_freq;
                const float cs = cos(angle);
                const float sn = sin(angle);
                const float xe = float(qpe[2u * lane]);
                const float xo = float(qpe[2u * lane + 1u]);
                device bfloat* qdst = qp_h + size_t(gm) * 64u;
                qdst[lane]       = bfloat(fma(xe, cs, -xo * sn));
                qdst[32u + lane] = bfloat(fma(xo, cs,  xe * sn));
            }
        }
    } else {
        // V [M, 128] = c_kv [M, 512] @ W_uv[h, 128, 512]^T
        const int n0 = int(tgid.x - 2u) * BN;
        device bfloat* wv_h = W_uv  + size_t(h) * (128u * 512u);
        device bfloat* v_h  = V_out + size_t(h) * size_t(a.M) * 128u;
        tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tWv(wv_h, dextents<int32_t, 2>(512, 128));
        tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tVdst(v_h, dextents<int32_t, 2>(128, int(a.M)));
        constexpr auto desc_v = matmul2d_descriptor(
            BM, BN, 512, false, true, false, matmul2d_descriptor::mode::multiply);
        matmul2d<desc_v, execution_simdgroups<4>> op_v;
        auto swv = tWv.slice(0, n0);
        auto dV = tVdst.slice(n0, int(m0));
        op_v.run(sc, swv, dV);
    }
}

// ----------------------------------------------------------------------------
// Kernel 2: hm_mla_flash_prefill_nax_std
//   Metal 4.1 64 TFLOPS BF16 NAX Causal FlashAttention-2 (D_K = 192, D_V = 128)
//     - BM = 32, BN = 128, 4 SGs (128 threads), 16,384 B (16.0 KiB) aliased TG-SRAM -> 2 TGs/core!
//     - Reads q_nope directly from q_b (zero copy!), Q_pe [16, M, 64],
//       K_nope [16, M, 128], shared K_pe_pack [M, 64], V [16, M, 128].
//     - Head-coalesced reversed-Q 2D grid: (ceil(M/32), 16, 1) -> 1-2 heads in L2 + longest tiles first!
//     - Half-width BN = 64 diagonal tile when (max_kv_end - kb <= 64).
//     - Fused sigmoid(g_gate[m, h]) output gate + coalesced uint4 BF16 stores to o_gated [M, 2048].
//
// Grid: ((M + 31) / 32, 16, 1), TG: (128, 1, 1), staticTGMem: 16384 B
// ----------------------------------------------------------------------------
union MlaFlashStdSmem {
    float S[32 * 128]; // 16,384 B (reused for coalesced O epilogue!)
    struct {
        bfloat P[32 * 128];  // 8,192 B
        float alpha[32];     //   128 B
        float scale_out[32]; //   128 B
    } pv;
};

kernel void hm_mla_flash_prefill_nax_std(
    device bfloat* q_b [[buffer(0)]],            // [M, 16, 192] (stride 3072)
    device bfloat* Q_pe [[buffer(1)]],           // [16, M, 64]  (head-major, RoPEd)
    device bfloat* K_nope [[buffer(2)]],         // [16, M, 128] (head-major)
    device bfloat* K_pe_pack [[buffer(3)]],      // [M, 64]      (shared across heads)
    device bfloat* V_in [[buffer(4)]],           // [16, M, 128] (head-major)
    const device bfloat* g_gate [[buffer(5)]],   // [M, 16]
    device bfloat* o_gated [[buffer(6)]],        // [M, 2048]
    constant MlaFlashStdArgs& a [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr int BM = 32;
    constexpr int BN = 128;
    const uint nqt = (a.M + uint(BM) - 1u) / uint(BM);
    if (tgid.x >= nqt || tgid.y >= 16u) return;

    const uint q_tile = nqt - 1u - tgid.x;
    const uint h = tgid.y;
    const uint q_base = q_tile * uint(BM);
    if (q_base >= a.M) return;

    const uint max_kv_end = min(a.M, q_base + uint(BM));

    threadgroup MlaFlashStdSmem sm;

    device bfloat* Qp_h = Q_pe   + size_t(h) * size_t(a.M) * 64u;
    device bfloat* Kn_h = K_nope + size_t(h) * size_t(a.M) * 128u;
    device bfloat* V_h  = V_in   + size_t(h) * size_t(a.M) * 128u;

    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tQb(q_b, dextents<int32_t, 2>(3072, int(a.M)));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tQp(Qp_h, dextents<int32_t, 2>(64, int(a.M)));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tKn(Kn_h, dextents<int32_t, 2>(128, int(a.M)));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tKp(K_pe_pack, dextents<int32_t, 2>(64, int(a.M)));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tV(V_h, dextents<int32_t, 2>(128, int(a.M)));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tS(sm.S, dextents<int32_t, 2>(BN, BM));
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tP(sm.pv.P, dextents<int32_t, 2>(BN, BM));

    constexpr auto desc_qk0 = matmul2d_descriptor(
        BM, BN, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_qk1 = matmul2d_descriptor(
        BM, BN, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_pv = matmul2d_descriptor(
        BM, 128, BN, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk0, execution_simdgroups<4>> op_qk0;
    matmul2d<desc_qk1, execution_simdgroups<4>> op_qk1;
    matmul2d<desc_pv,  execution_simdgroups<4>> op_pv;

    auto mQn = tQb.slice(int(h * 192u), int(q_base));
    auto mQp = tQp.slice(0, int(q_base));
    auto v0 = tV.slice(0, 0);
    auto O_acc = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(v0), float>();
    #pragma unroll
    for (uint16_t i = 0; i < O_acc.get_capacity(); ++i) {
        if (O_acc.is_valid_element(i)) O_acc[i] = 0.0f;
    }

    float m_reg[8];
    float l_reg[8];
    #pragma unroll
    for (uint rr = 0u; rr < 8u; ++rr) {
        m_reg[rr] = -INFINITY;
        l_reg[rr] = 0.0f;
    }

    const float scale_log2e = a.attn_scale * kMlaStdLog2E;
    const uint c0 = lane * 4u;

    for (uint kb = 0u; kb < max_kv_end; kb += uint(BN)) {
        // Half-width BN=64 fast path on final diagonal tile when <= 64 KV columns remain
        if (max_kv_end - kb <= 64u) {
            tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tS64(sm.S, dextents<int32_t, 2>(64, BM));
            tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tP64(sm.pv.P, dextents<int32_t, 2>(64, BM));
            constexpr auto desc_qk0_64 = matmul2d_descriptor(BM, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply);
            constexpr auto desc_qk1_64 = matmul2d_descriptor(BM, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
            constexpr auto desc_pv_64  = matmul2d_descriptor(BM, 128, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
            matmul2d<desc_qk0_64, execution_simdgroups<4>> op_qk0_64;
            matmul2d<desc_qk1_64, execution_simdgroups<4>> op_qk1_64;
            matmul2d<desc_pv_64,  execution_simdgroups<4>> op_pv_64;

            auto mKn = tKn.slice(0, int(kb));
            auto mKp = tKp.slice(0, int(kb));
            auto s_acc = op_qk0_64.template get_destination_cooperative_tensor<decltype(mQn), decltype(mKn), float>();
            op_qk0_64.run(mQn, mKn, s_acc);
            op_qk1_64.run(mQp, mKp, s_acc);
            s_acc.store(tS64);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint hc0 = lane * 2u;
            bfloat2 p_reg[8];
            float alp_reg[8];
            #pragma unroll
            for (uint rr = 0u; rr < 8u; ++rr) {
                const uint lm = sgid * 8u + rr;
                const uint q_pos = q_base + lm;
                const bool v_q = (q_pos < a.M);
                const float2 raw = ((const threadgroup float2*)(sm.S + lm * 64u))[lane] * scale_log2e;
                const bool b0 = v_q && (kb + hc0 + 0u <= q_pos);
                const bool b1 = v_q && (kb + hc0 + 1u <= q_pos);
                const float s0 = b0 ? raw.x : -INFINITY;
                const float s1 = b1 ? raw.y : -INFINITY;
                const float m_old = m_reg[rr];
                const float m_new = fmax(m_old, simd_max(fmax(s0, s1)));
                const float alp = (m_old > -INFINITY && m_new > -INFINITY) ? exp2(m_old - m_new) : 0.0f;
                const float p0 = b0 ? exp2(s0 - m_new) : 0.0f;
                const float p1 = b1 ? exp2(s1 - m_new) : 0.0f;
                p_reg[rr] = bfloat2(bfloat(p0), bfloat(p1));
                alp_reg[rr] = alp;
                m_reg[rr] = m_new;
                l_reg[rr] = fma(l_reg[rr], alp, simd_sum(p0 + p1));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint rr = 0u; rr < 8u; ++rr) {
                const uint lm = sgid * 8u + rr;
                ((threadgroup bfloat2*)(sm.pv.P + lm * 64u))[lane] = p_reg[rr];
                if (lane == 0u) sm.pv.alpha[lm] = alp_reg[rr];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (kb > 0u) {
                #pragma unroll
                for (uint16_t i = 0; i < O_acc.get_capacity(); ++i) {
                    if (O_acc.is_valid_element(i)) {
                        auto idx = O_acc.get_multidimensional_index(i);
                        O_acc[i] *= sm.pv.alpha[uint(idx[1])];
                    }
                }
            }
            auto mV = tV.slice(0, int(kb));
            op_pv_64.run(tP64, mV, O_acc);
            break;
        }

        // Standard BN=128 tile: S[32, 128] = Q_nope @ K_nope^T + Q_pe @ K_pe^T
        auto mKn = tKn.slice(0, int(kb));
        auto mKp = tKp.slice(0, int(kb));
        auto s_acc = op_qk0.template get_destination_cooperative_tensor<decltype(mQn), decltype(mKn), float>();
        op_qk0.run(mQn, mKn, s_acc);
        op_qk1.run(mQp, mKp, s_acc);
        s_acc.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const bool is_full = (kb + uint(BN) <= q_base);
        bfloat4 p_reg[8];
        float alp_reg[8];

        if (is_full) {
            #pragma unroll
            for (uint rr = 0u; rr < 8u; ++rr) {
                const uint lm = sgid * 8u + rr;
                const float4 sv = ((const threadgroup float4*)(sm.S + lm * 128u))[lane] * scale_log2e;
                const float m_old = m_reg[rr];
                const float m_new = fmax(m_old, simd_max(fmax(fmax(sv.x, sv.y), fmax(sv.z, sv.w))));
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
                const uint q_pos = q_base + lm;
                const bool v_q = (q_pos < a.M);
                const float4 raw = ((const threadgroup float4*)(sm.S + lm * 128u))[lane] * scale_log2e;
                const bool b0 = v_q && (kb + c0 + 0u <= q_pos);
                const bool b1 = v_q && (kb + c0 + 1u <= q_pos);
                const bool b2 = v_q && (kb + c0 + 2u <= q_pos);
                const bool b3 = v_q && (kb + c0 + 3u <= q_pos);
                const float s0 = b0 ? raw.x : -INFINITY;
                const float s1 = b1 ? raw.y : -INFINITY;
                const float s2 = b2 ? raw.z : -INFINITY;
                const float s3 = b3 ? raw.w : -INFINITY;
                const float m_old = m_reg[rr];
                const float m_new = fmax(m_old, simd_max(fmax(fmax(s0, s1), fmax(s2, s3))));
                const float alp = (m_old > -INFINITY && m_new > -INFINITY) ? exp2(m_old - m_new) : 0.0f;
                const float p0 = b0 ? exp2(s0 - m_new) : 0.0f;
                const float p1 = b1 ? exp2(s1 - m_new) : 0.0f;
                const float p2 = b2 ? exp2(s2 - m_new) : 0.0f;
                const float p3 = b3 ? exp2(s3 - m_new) : 0.0f;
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
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (kb > 0u) {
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
        if (kb + uint(BN) < max_kv_end) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Fused output normalization + sigmoid(g_gate) epilogue via coalesced uint4 BF16 stores
    if (lane == 0u) {
        #pragma unroll
        for (uint rr = 0u; rr < 8u; ++rr) {
            const uint lm = sgid * 8u + rr;
            const uint gm = q_base + lm;
            const float g = (gm < a.M) ? hm_mla_std_sigmoid(float(g_gate[size_t(gm) * 16u + size_t(h)])) : 0.0f;
            const float lv = l_reg[rr];
            sm.pv.scale_out[lm] = (lv > 0.0f) ? (g / lv) : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (uint16_t i = 0; i < O_acc.get_capacity(); ++i) {
        if (O_acc.is_valid_element(i)) {
            auto idx = O_acc.get_multidimensional_index(i);
            O_acc[i] *= sm.pv.scale_out[uint(idx[1])];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Reuse 16 KiB sm.S staging buffer for 16-byte coalesced BF16 output writes
    O_acc.store(tS);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint r_loc = tid >> 4u;  // 0..7
    const uint u4_c  = tid & 15u;  // 0..15 (8 BF16 each = 128 dims)
    #pragma unroll
    for (uint pass = 0u; pass < 4u; ++pass) {
        const uint lm = pass * 8u + r_loc;
        const uint gm = q_base + lm;
        if (gm < a.M) {
            const threadgroup float4* src = (const threadgroup float4*)(sm.S + lm * 128u + u4_c * 8u);
            const float4 a0 = src[0];
            const float4 a1 = src[1];
            const uint4 out4 = uint4(
                as_type<uint>(bfloat2(bfloat(a0.x), bfloat(a0.y))),
                as_type<uint>(bfloat2(bfloat(a0.z), bfloat(a0.w))),
                as_type<uint>(bfloat2(bfloat(a1.x), bfloat(a1.y))),
                as_type<uint>(bfloat2(bfloat(a1.z), bfloat(a1.w))));
            ((device uint4*)(o_gated + size_t(gm) * 2048u + size_t(h) * 128u))[u4_c] = out4;
        }
    }
}
