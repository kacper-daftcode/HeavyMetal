#pragma once

#include "hm/loader.hpp"
#include "hm/metal_context.hpp"
#include "hm/types.hpp"

#include <cstdint>

namespace hm {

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
    void* active_gemv_ids = nullptr; // [256] uint32
    void* active_nax_ids = nullptr;  // [256] uint32
    void* indirect_args = nullptr;   // [12] uint32
    void* mid_out = nullptr;         // [M * 8, 512] bf16
    void* slot_out = nullptr;        // [M * 8, 2048] bf16
};

struct PrefillScratchBuffers {
    void* w_bf16 = nullptr; // max [12288, 2048] bf16 (~48 MiB) for lossless full-K NAX prefill
    void* x_i8 = nullptr;   // [M, max_K] int8
    void* w_i8 = nullptr;   // [max_N, max_K] int8
    void* s_a = nullptr;    // [M] float
    void* s_w = nullptr;    // [max_N] float
};

// Low-overhead encoder helpers for encoding Engine 1 / 2 / 3 dispatches into an active
// id<MTLComputeCommandEncoder> (passed as opaque void* for pure C++ callers).
class KernelDispatcher {
public:
    explicit KernelDispatcher(const MetalContext& ctx);

    // Engine 2: Affine 8b g=64 linear projection Y = X @ W^T
    // Automatically selects GEMV (M<=4), NAX bf16xu8 (5<=M<=32), or full-K NAX (M>=33).
    void encode_affine8_linear(
        void* mtl_encoder_raw,
        void* x_buf, uint64_t x_off,
        const LoadedTensor& weight,
        void* y_bf16_buf, uint64_t y_bf16_off,
        void* y_f32_buf, uint64_t y_f32_off,
        uint32_t M,
        bool out_is_f32,
        const PrefillScratchBuffers* scratch = nullptr,
        bool fast_i8_prefill = false
    ) const;

    // Engine 1: Full 5-stage deduplicated fused MoE (Affine 6b or 8b) + optional shared expert add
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
        uint32_t nax_thresh = 8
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

    // Engine 3: SwiGLU split activation for Shared Expert ([M, 2*inter] -> [M, inter])
    void encode_swiglu_split(
        void* mtl_encoder_raw,
        void* gate_up_buf, uint64_t gate_up_off,
        void* out_buf, uint64_t out_off,
        uint32_t M,
        uint32_t inter = 512
    ) const;

    // Engine 3: Full GDN core (conv1d+SiLU -> register-resident delta recurrence -> RMSNormGated)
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

private:
    const MetalContext& ctx_;
};

} // namespace hm
