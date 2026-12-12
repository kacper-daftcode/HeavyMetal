#pragma once

#include "hm/loader.hpp"
#include "hm/metal_context.hpp"
#include "hm/types.hpp"

#include <cstdint>

namespace hm {

using WeightView = LoadedTensor;

// Shared-memory GPU scratch arena used across Engine 1/2/3 calls within a single forward pass.
// All pointers are opaque bridged id<MTLBuffer> handles managed by the runtime.
struct MoeScratchBuffers {
    void* router_logits = nullptr;   // [M, 256] float
    void* topk_ids = nullptr;        // [M, 8] uint16
    void* topk_weights = nullptr;    // [M, 8] float
    void* shared_gate_out = nullptr; // [M] float
    void* expert_offsets = nullptr;  // [257] uint32
    void* sorted_tok_slot = nullptr; // [M * 8] uint32
    void* sorted_weights = nullptr;  // [M * 8] float
    void* active_gemv_ids = nullptr; // [256] uint32 packed GEMV work (expert, offset, count)
    void* active_nax_ids = nullptr;  // [256] uint32
    void* indirect_args = nullptr;   // [12] uint32
    void* mid_out = nullptr;         // [M * 8, 512] bf16
    void* slot_out = nullptr;        // [M * 8, 2048] bf16
};

struct PrefillScratchBuffers {
    void* w_bf16 = nullptr; // max [12288, 2048] bf16 (~48 MiB) for lossless full-K NAX prefill
    void* x_i8 = nullptr;   // [M, max_K] int8
    void* w_i8 = nullptr;   // [max_N, max_K] int8
    void* s_a = nullptr;    // [M, max_K/64] float (per-group-64) or [M] float (per-row fallback)
    void* s_w = nullptr;    // [max_N] float
    void* sum_a = nullptr;  // [M, max_K/64] float (per-group-64 activation sum for lossless INT8 NAX)
};

struct QuantizedAffine4Matrix {
    void* w_q4_buf = nullptr;
    void* w_sb_buf = nullptr;
    uint64_t w_q4_off = 0;
    uint64_t w_sb_off = 0;
    uint32_t N = 0;
    uint32_t K = 0;
};

struct QuantizedAffine8Matrix {
    void* w_q_buf = nullptr;
    void* w_sb_buf = nullptr;
    uint64_t w_q_off = 0;
    uint64_t w_sb_off = 0;
    uint32_t N = 0;
    uint32_t K = 0;
};

// Low-overhead encoder helpers for encoding Engine 1 / 2 / 3 dispatches into an active
// id<MTLComputeCommandEncoder> (passed as opaque void* for pure C++ callers).
class KernelDispatcher {
public:
    explicit KernelDispatcher(const MetalContext& ctx);

    // Engine 2: Affine 8b g=64 (v1 or progressive v2) linear projection Y = X @ W^T.
    // Automatically selects GEMV (M<=8), NAX bf16xu8 m16 (9<=M<=31), or full-K/g64 NAX (M>=32).
    // On HMQ v2 progressive tensors with profile == Lite, reads ONLY W_base (4-bit) + W_sb!
    void encode_affine8_linear(
        void* mtl_encoder_raw,
        void* x_buf, uint64_t x_off,
        const LoadedTensor& weight,
        void* y_bf16_buf, uint64_t y_bf16_off,
        void* y_f32_buf, uint64_t y_f32_off,
        uint32_t M,
        bool out_is_f32,
        const PrefillScratchBuffers* scratch = nullptr,
        bool fast_i8_prefill = false,
        ModelProfile profile = ModelProfile::Full
    ) const;

    // Engine 2: Runtime AFFINE8_G64 -> AFFINE4_G64 re-quantizer & 4-bit GEMV (e.g. draft lm_head)
    void encode_requant_affine8_to_affine4(
        void* mtl_encoder_raw,
        const LoadedTensor& src_a8,
        const QuantizedAffine4Matrix& dst_a4
    ) const;

    // Engine 2: Indexed AFFINE8_G64 -> compact AFFINE4_G64 re-quantizer for vocab shortlist rows
    void encode_requant_affine8_to_affine4_indexed(
        void* mtl_encoder_raw,
        const LoadedTensor& src_a8,
        void* row_ids_buf, uint64_t row_ids_off,
        const QuantizedAffine4Matrix& dst_a4
    ) const;

    void encode_affine4_linear(
        void* mtl_encoder_raw,
        void* x_buf, uint64_t x_off,
        const QuantizedAffine4Matrix& w_a4,
        void* y_bf16_buf, uint64_t y_bf16_off,
        void* y_f32_buf, uint64_t y_f32_off,
        uint32_t M,
        bool out_is_f32,
        uint32_t out_stride = 0,
        uint32_t col_offset = 0
    ) const;

    // Engine 2: Indexed AFFINE8_G64 / AFFINE8_PROG_G64 GEMV -> FP32 for prompt-augmented dynamic shortlist rows
    void encode_affine8_indexed_gemv_f32(
        void* mtl_encoder_raw,
        void* x_buf, uint64_t x_off,
        const LoadedTensor& src_a8,
        void* row_ids_buf, uint64_t row_ids_off,
        void* y_f32_buf, uint64_t y_f32_off,
        uint32_t M,
        uint32_t num_rows,
        uint32_t out_stride,
        uint32_t col_offset,
        ModelProfile profile = ModelProfile::Full
    ) const;

    // Engine 1: Routed MoE (contiguous 6b/8b, progressive 6b or RHT 2b/3b) + optional shared expert add
    void encode_moe_block(
        void* mtl_encoder_raw,
        void* x_buf, uint64_t x_off,
        const LoadedTensor& w_gate,
        const LoadedTensor& w_shared_gate,
        const LoadedTensor& w_gate_up,
        const LoadedTensor& w_down,
        void* shared_out_buf, uint64_t shared_out_off,
        void* y_out_buf, uint64_t y_out_off,
        const MoeScratchBuffers& sc,
        uint32_t M,
        uint32_t hidden = 2048,
        uint32_t inter = 512,
        uint32_t num_experts = 256,
        uint32_t nax_thresh = 8,
        uint32_t top_k = 8,
        ModelProfile profile = ModelProfile::Full
    ) const;

    // Engine 1+2: Concurrent-encoder-friendly fused Shared Expert + Routed MoE
    // Overlaps shared_gate_up || router, swiglu || sort (|| act quant),
    // shared_down || moe_gate_up (gemv || nax), and moe_down (gemv || nax) with minimal barriers!
    void encode_moe_with_shared_concurrent(
        void* mtl_encoder_raw,
        void* x_buf, uint64_t x_off,
        const WeightView& shared_gate_up,
        const WeightView& shared_down,
        void* sh_gu_buf, uint64_t sh_gu_off,
        void* sh_mid_buf, uint64_t sh_mid_off,
        void* sh_out_buf, uint64_t sh_out_off,
        const WeightView& w_gate,
        const WeightView& w_shared_gate,
        const WeightView& w_experts_gu,
        const WeightView& w_experts_dn,
        void* y_buf, uint64_t y_off,
        const MoeScratchBuffers& moe_sc,
        const PrefillScratchBuffers* prefill_sc,
        bool fast_i8_prefill,
        uint32_t M,
        uint32_t hidden = 2048,
        uint32_t inter = 512,
        uint32_t num_experts = 256,
        uint32_t top_k = 8,
        uint32_t nax_thresh = 8,
        ModelProfile profile = ModelProfile::Full
    ) const;

    // Engine 3: Exact BF16 micro-linear projection Y = X @ W^T (GEMV M<=4, NAX M>=5)
    void encode_bf16_linear(
        void* mtl_encoder_raw,
        void* x_buf, uint64_t x_off,
        const LoadedTensor& weight,
        void* y_bf16_buf, uint64_t y_bf16_off,
        void* y_f32_buf, uint64_t y_f32_off,
        uint32_t M,
        bool out_is_f32 = false
    ) const;

    // Engine 3: Qwen4MoeTextRMSNorm (with group_size and optional 1.0 + weight)
    void encode_rmsnorm(
        void* mtl_encoder_raw,
        void* x_buf, uint64_t x_off,
        const LoadedTensor& norm_w,
        void* y_buf, uint64_t y_off,
        uint32_t M,
        uint32_t total_dim,
        uint32_t group_size,
        float eps = 1e-6f,
        bool add_one = true
    ) const;

    // Engine 3: 4-stream Hyper-Connection fused post-down/inject, stream mix, and residual inject
    void encode_hc_post_down_inject(
        void* mtl_encoder_raw,
        void* down_inject_buf, uint64_t di_off,
        void* down_act_buf, uint64_t da_off,
        void* inject_w_buf, uint64_t iw_off,
        uint32_t M,
        bool has_inject,
        uint32_t hidden = 2048,
        uint32_t hc_count = 4,
        uint32_t hc_lowrank = 256
    ) const;

    void encode_hc_mix_streams(
        void* mtl_encoder_raw,
        void* up_logits_buf, uint64_t up_off,
        void* h_norm_buf, uint64_t hn_off,
        void* mixed_out_buf, uint64_t out_off,
        uint32_t M,
        uint32_t hidden = 2048,
        uint32_t hc_count = 4
    ) const;

    void encode_hc_inject_residual(
        void* mtl_encoder_raw,
        void* h_streams_buf, uint64_t h_off,
        void* block_out_buf, uint64_t blk_off,
        void* inject_w_buf, uint64_t iw_off,
        uint32_t M,
        uint32_t hidden = 2048,
        uint32_t hc_count = 4
    ) const;

    // Engine 3: Fused 4-stream Hyper-Connection projections (eliminate intermediate DRAM & launches)
    //   down_act[m, 0..lr-1] = bfloat(silu((h_norm @ W_di^T)[m, c] / hc_count))
    //   inject_w[m, 0..hc-1] = 2.0 * sigmoid((h_norm @ W_di^T)[m, lr + s] / hc_count)  (if has_inject)
    void encode_hc_down_inject_fused(
        void* mtl_encoder_raw,
        void* h_norm_buf, uint64_t hn_off,
        const LoadedTensor& mix_down_inject,
        void* down_act_buf, uint64_t da_off,
        void* inject_w_buf, uint64_t iw_off,
        uint32_t M,
        bool has_inject,
        uint32_t hidden = 2048,
        uint32_t hc_count = 4,
        uint32_t hc_lowrank = 256
    ) const;

    //   mixed_out[m, d] = bfloat(mean_s(sigmoid((down_act @ W_up^T)[m, s*H + d]) * h_norm[m, s*H + d]))
    void encode_hc_up_mix_fused(
        void* mtl_encoder_raw,
        void* down_act_buf, uint64_t da_off,
        const LoadedTensor& mix_up,
        void* h_norm_buf, uint64_t hn_off,
        void* mixed_out_buf, uint64_t out_off,
        uint32_t M,
        uint32_t hidden = 2048,
        uint32_t hc_count = 4,
        uint32_t hc_lowrank = 256
    ) const;

    // Engine 3: Runtime BF16 -> AFFINE8_G64 quantizer & fused AFFINE8_G64 Hyper-Connection kernels
    void encode_quantize_bf16_to_affine8(
        void* mtl_encoder_raw,
        const LoadedTensor& src_bf16,
        const QuantizedAffine8Matrix& dst_a8
    ) const;

    void encode_hc_down_inject_fused_a8(
        void* mtl_encoder_raw,
        void* h_norm_buf, uint64_t hn_off,
        const QuantizedAffine8Matrix& mix_down_inject_a8,
        void* down_act_buf, uint64_t da_off,
        void* inject_w_buf, uint64_t iw_off,
        uint32_t M,
        bool has_inject,
        uint32_t hidden = 2048,
        uint32_t hc_count = 4,
        uint32_t hc_lowrank = 256
    ) const;

    void encode_hc_up_mix_fused_a8(
        void* mtl_encoder_raw,
        void* down_act_buf, uint64_t da_off,
        const QuantizedAffine8Matrix& mix_up_a8,
        void* h_norm_buf, uint64_t hn_off,
        void* mixed_out_buf, uint64_t out_off,
        uint32_t M,
        uint32_t hidden = 2048,
        uint32_t hc_count = 4,
        uint32_t hc_lowrank = 256
    ) const;

    // Engine 3: Fused HC residual inject (in-place h_streams update) + next block Qwen4 RMSNorm (h_norm)
    void encode_hc_inject_and_rmsnorm(
        void* mtl_encoder_raw,
        void* h_streams_buf, uint64_t hs_off,
        void* block_out_buf, uint64_t bo_off,
        void* inject_w_buf, uint64_t iw_off,
        const LoadedTensor& next_norm_w,
        void* h_norm_buf, uint64_t hn_off,
        uint32_t M,
        float eps = 1e-6f,
        uint32_t hidden = 2048,
        uint32_t hc_count = 4
    ) const;

    // Engine 3: SwiGLU split activation for Shared Expert ([M, 2*inter] -> [M, inter])
    void encode_swiglu_split(
        void* mtl_encoder_raw,
        void* gate_up_buf, uint64_t gate_up_off,
        void* out_buf, uint64_t out_off,
        uint32_t M,
        uint32_t inter = 512
    ) const;

    // Engine 3: Full GDN core (conv1d+SiLU -> delta recurrence -> RMSNormGated)
    // Automatically selects chunked WY-transform NAX prefill for M >= 32 and
    // register-resident sequential recurrence for M < 32.
    void encode_gdn_core(
        void* mtl_encoder_raw,
        void* qkvz_buf, uint64_t qkvz_off,
        void* ab_buf, uint64_t ab_off,
        const LoadedTensor& conv_w,
        const LoadedTensor& a_log,
        const LoadedTensor& dt_bias,
        const LoadedTensor& norm_w,
        void* conv_state_buf, uint64_t conv_state_off,
        void* s_state_buf, uint64_t s_state_off,
        void* qkv_conv_scratch, uint64_t qkv_conv_off,
        void* core_out_scratch, uint64_t core_out_off,
        void* y_out_buf, uint64_t y_out_off,
        uint32_t M,
        float eps = 1e-6f
    ) const;

    // Engine 3: Chunked WY-Transform GDN prefill delta recurrence (C=32, zero scratch, Metal 4.1 NAX)
    // Direct entry point for single-sequence M >= 32 prefill (also used automatically by encode_gdn_core).
    void encode_gdn_delta_wy_prefill(
        void* mtl_encoder_raw,
        void* qkv_conv_buf, uint64_t qkv_conv_off,
        void* ab_buf, uint64_t ab_off,
        const LoadedTensor& a_log,
        const LoadedTensor& dt_bias,
        void* s_state_buf, uint64_t s_state_off,
        void* core_out_buf, uint64_t core_out_off,
        uint32_t M,
        float eps = 1e-6f,
        uint32_t num_k_heads = 16u,
        uint32_t num_v_heads = 32u,
        uint32_t head_dim = 128u,
        uint32_t conv_dim = 8192u,
        uint32_t ab_stride = 64u
    ) const;

private:
    struct MoePipelines {
        void* gu_gemv;
        void* gu_nax;
        void* dn_gemv;
        void* dn_nax;
        bool rht = false;
        bool use_delta = false;
    };
    MoePipelines select_moe_pipelines(const HmqTensorEntry& gate_up, const HmqTensorEntry& down,
                                      ModelProfile profile, bool m16) const;

    struct PsoCache {
        void* affine8_gemv_m1 = nullptr;
        void* affine8_gemv_m4 = nullptr;
        void* affine8_gemv_m8 = nullptr;
        void* affine8_nax_bf16_m16 = nullptr;
        void* affine8_nax_i8_m64 = nullptr;
        void* quantize_rows_sym_i8 = nullptr;
        void* dequant_affine8_to_row_i8 = nullptr;
        void* nax_i8_dynamic = nullptr;
        void* dequant_affine8_g64_fast = nullptr;
        void* nax_bf16_dynamic = nullptr;
        void* quantize_act_i8_g64 = nullptr;
        void* requant_affine8_to_affine4_g64 = nullptr;
        void* requant_affine8_to_affine4_g64_indexed = nullptr;
        void* affine4_gemv_m1 = nullptr;
        void* affine4_gemv_m4 = nullptr;
        void* affine4_gemv_m8 = nullptr;
        void* affine8_indexed_gemv_f32 = nullptr;

        // HMQ v2 Progressive Dense PSOs (Full W_base+W_delta & Lite W_base-only)
        void* dequant_affine8_prog_g64_fast = nullptr;
        void* dequant_affine4_prog_g64_fast = nullptr;
        void* affine8_prog_gemv_m1 = nullptr;
        void* affine8_prog_gemv_m4 = nullptr;
        void* affine8_prog_gemv_m8 = nullptr;
        void* affine8_prog_nax_bf16_m16 = nullptr;
        void* affine8_prog_nax_i8_m64 = nullptr;
        void* affine8_prog_indexed_gemv_f32 = nullptr;
        void* requant_affine8_prog_to_affine4_g64_indexed = nullptr;
        void* affine4_prog_gemv_m1 = nullptr;
        void* affine4_prog_gemv_m4 = nullptr;
        void* affine4_prog_gemv_m8 = nullptr;
        void* affine4_prog_indexed_gemv_f32 = nullptr;

        void* moe_router_logits = nullptr;
        void* moe_topk8_dedup_sort = nullptr;
        void* moe_topk_softmax_parallel = nullptr;
        void* moe_dedup_scatter_from_topk = nullptr;
        void* moe_gu_a6_gemv = nullptr;
        void* moe_gu_a8_gemv = nullptr;
        void* moe_gu_a6_nax_preq = nullptr;
        void* moe_gu_a8_nax_preq = nullptr;
        void* moe_gu_a6_nax_preq_m16 = nullptr;
        void* moe_gu_a8_nax_preq_m16 = nullptr;
        void* moe_dn_a6_gemv = nullptr;
        void* moe_dn_a8_gemv = nullptr;
        void* moe_dn_a6_nax = nullptr;
        void* moe_dn_a8_nax = nullptr;
        void* moe_dn_a6_nax_m16 = nullptr;
        void* moe_dn_a8_nax_m16 = nullptr;
        // HMQ v2 Progressive MoE PSOs (Full 6b prog + Lite 4b base-only)
        void* moe_gu_a6_prog_gemv = nullptr;
        void* moe_gu_a6_prog_nax_preq = nullptr;
        void* moe_gu_a6_prog_nax_preq_m16 = nullptr;
        void* moe_dn_a6_prog_gemv = nullptr;
        void* moe_dn_a6_prog_nax = nullptr;
        void* moe_dn_a6_prog_nax_m16 = nullptr;
        void* moe_gu_a4_prog_gemv = nullptr;
        void* moe_gu_a4_prog_nax_preq = nullptr;
        void* moe_gu_a4_prog_nax_preq_m16 = nullptr;
        void* moe_dn_a4_prog_gemv = nullptr;
        void* moe_dn_a4_prog_nax = nullptr;
        void* moe_dn_a4_prog_nax_m16 = nullptr;
        // Low-RAM 1D RHT-64 + 3-bit / 2-bit Lloyd-Max MoE PSOs
        void* rht64_bf16 = nullptr;
        void* moe_gu_lm3_gemv = nullptr;
        void* moe_gu_lm3_nax_preq = nullptr;
        void* moe_gu_lm3_nax_preq_m16 = nullptr;
        void* moe_gu_lm2_gemv = nullptr;
        void* moe_gu_lm2_nax_preq = nullptr;
        void* moe_gu_lm2_nax_preq_m16 = nullptr;
        void* moe_dn_lm3_gemv = nullptr;
        void* moe_dn_lm3_nax = nullptr;
        void* moe_dn_lm3_nax_m16 = nullptr;
        void* moe_dn_lm2_gemv = nullptr;
        void* moe_dn_lm2_nax = nullptr;
        void* moe_dn_lm2_nax_m16 = nullptr;
        void* moe_gather_add_shared = nullptr;

        void* bf16_gemv_m1 = nullptr;
        void* bf16_gemv_m4 = nullptr;
        void* bf16_nax_m16 = nullptr;
        void* bf16_nax_m64 = nullptr;
        void* rmsnorm_bf16 = nullptr;
        void* hc_post_down_inject = nullptr;
        void* hc_mix_streams = nullptr;
        void* hc_inject_residual = nullptr;
        void* hc_down_inject_fused_m1 = nullptr;
        void* hc_down_inject_fused_m4 = nullptr;
        void* hc_down_inject_fused_m8 = nullptr;
        void* hc_down_inject_fused_nax_m16 = nullptr;
        void* hc_down_inject_fused_nax_m64 = nullptr;
        void* hc_up_mix_fused_m1 = nullptr;
        void* hc_up_mix_fused_m4 = nullptr;
        void* hc_up_mix_fused_m8 = nullptr;
        void* hc_up_mix_fused_nax_m16 = nullptr;
        void* hc_up_mix_fused_nax_m64 = nullptr;
        void* quantize_bf16_to_affine8_g64 = nullptr;
        void* hc_down_inject_a8_fused_m1 = nullptr;
        void* hc_down_inject_a8_fused_m4 = nullptr;
        void* hc_down_inject_a8_fused_m8 = nullptr;
        void* hc_up_mix_a8_fused_m1 = nullptr;
        void* hc_up_mix_a8_fused_m4 = nullptr;
        void* hc_up_mix_a8_fused_m8 = nullptr;
        void* hc_inject_and_rmsnorm_bf16 = nullptr;
        void* swiglu_split_bf16 = nullptr;
        void* gdn_conv1d_silu = nullptr;
        void* gdn_delta_recurrent = nullptr;
        void* gdn_delta_wy_prefill = nullptr;
        void* gdn_rmsnorm_gated = nullptr;
    };

    const MetalContext& ctx_;
    PsoCache pso_{};
};

} // namespace hm
