#pragma once

#include "hm/loader.hpp"
#include "hm/metal_context.hpp"
#include "hm/types.hpp"

#include <cstdint>

namespace hm {

// Recover-LoRA adapter pair attached to a dense AFFINE4_G64 weight
struct BailingLoraAdapter {
    const LoadedTensor* lora_A = nullptr; // [num_slots * 16, K] FP16
    const LoadedTensor* lora_B = nullptr; // [N, 16] FP16
    uint32_t num_slots = 0;               // 0 = no LoRA, 1 = single, 2 = gate_up, 6 = qkvfgb
    uint32_t slot_rows = 0;               // 0 -> slot 0; 4608 for L0 gate_up; 2048 for KDA qkvfgb
    float scale = 2.0f;                   // alpha / r = 32 / 16 = 2.0
};

struct BailingScratchBuffers {
    // LoRA intermediate H_lora [max_M, 96] FP32
    void* lora_h = nullptr;
    // Dequant scratch for lossless BF16 NAX prefill: max [10256, 1536] BF16 (~31.5 MB)
    void* w_bf16 = nullptr;
    // MoE pre-quantized X_i8 [max_M, 1536] int8 + S_a / Sum_a [max_M, 24] float
    void* x_i8 = nullptr;
    void* s_a = nullptr;
    void* sum_a = nullptr;
    // MoE router & dedup buffers
    void* router_logits = nullptr;   // [max_M, 128] float
    void* topk_ids = nullptr;        // [max_M, 8] uint16
    void* topk_weights = nullptr;    // [max_M, 8] float
    void* expert_offsets = nullptr;  // [129] uint32
    void* sorted_tok_slot = nullptr; // [max_M * 8] uint32
    void* sorted_weights = nullptr;  // [max_M * 8] float
    void* active_gemv_ids = nullptr; // [128] uint32
    void* active_nax_ids = nullptr;  // [128] uint32
    void* indirect_args = nullptr;   // [12] uint32
    void* moe_mid = nullptr;         // [max_M * 8, 512] bf16
    void* moe_slot_out = nullptr;    // [max_M * 8, 1536] bf16
    // Shared expert scratch
    void* sh_gu = nullptr;           // [max_M, 1024] bf16
    void* sh_mid = nullptr;          // [max_M, 512] bf16
    void* sh_out = nullptr;          // [max_M, 1536] bf16
};

class BailingKernelDispatcher {
public:
    explicit BailingKernelDispatcher(const MetalContext& ctx);

    // 1. Native AFFINE4_G64 embedding lookup
    void encode_embed_affine4(
        void* mtl_encoder_raw,
        void* token_ids_buf, uint64_t token_ids_off,
        const LoadedTensor& embed_w,
        void* out_buf, uint64_t out_off,
        uint32_t M
    ) const;

    // 2. Fused residual-add (optional) + RMSNorm (add_one = false!)
    void encode_residual_add_rmsnorm(
        void* mtl_encoder_raw,
        void* h_buf, uint64_t h_off,
        void* blk_buf, uint64_t blk_off, // may be same as h_buf when do_add == false
        const LoadedTensor& norm_w,
        void* y_buf, uint64_t y_off,
        uint32_t M,
        uint32_t hidden,
        bool do_add,
        float eps = 1e-6f
    ) const;

    // 2b. Standalone Recover-LoRA-A projection (overlapped CONCURRENTLY with o_proj / dense / l0_down!)
    void encode_lora_a(
        void* mtl_encoder_raw,
        void* x_buf, uint64_t x_off,
        const BailingLoraAdapter& lora,
        void* lora_h_buf, uint64_t lora_h_off,
        uint32_t M
    ) const;

    // 2c. Fused In-Place ResidualAdd + Recover-LoRA-B (r=16) + RMSNorm (eliminates 25 barriers/step!)
    void encode_residual_add_lora_rmsnorm(
        void* mtl_encoder_raw,
        void* h_buf, uint64_t h_off,
        void* blk_buf, uint64_t blk_off,
        const BailingLoraAdapter& lora,
        void* lora_h_buf, uint64_t lora_h_off,
        const LoadedTensor& norm_w,
        void* y_buf, uint64_t y_off,
        uint32_t M,
        uint32_t hidden,
        float eps = 1e-6f
    ) const;

    // 3. Native AFFINE4_G64 linear projection + optional Recover-LoRA (r=16)
    //    - M <= 8 : Fused NR=2 pure-SSA GEMV + Recover-LoRA epilogue (0 extra DRAM pass!)
    //    - 9..47  : Zero-scratch Metal 4.1 BF16 NAX m16 + LoRA-B add
    //    - M >= 48: Coalesced dequant -> 64 TFLOPS hm_nax_bf16_dynamic + LoRA-B add
    //    Note: assumes concurrent encoder; inserts internal buffer barriers where required.
    void encode_affine4_lora_linear(
        void* mtl_encoder_raw,
        void* x_buf, uint64_t x_off,
        const LoadedTensor& weight,
        const BailingLoraAdapter* lora, // nullptr if no LoRA
        void* lora_h_buf, uint64_t lora_h_off,
        void* w_bf16_scratch, uint64_t w_bf16_off,
        void* y_bf16_buf, uint64_t y_bf16_off,
        void* y_f32_buf, uint64_t y_f32_off,
        uint32_t M,
        bool out_is_f32 = false,
        bool lora_a_precomputed = false
    ) const;

    // 4. Exact BF16 linear projection (router gate [128, 1536] & MLA g_proj [16, 1536])
    void encode_bf16_linear(
        void* mtl_encoder_raw,
        void* x_buf, uint64_t x_off,
        const LoadedTensor& weight,
        void* y_bf16_buf, uint64_t y_bf16_off,
        void* y_f32_buf, uint64_t y_f32_off,
        uint32_t M,
        bool out_is_f32 = false
    ) const;

    // 5. SwiGLU split (inter = 4608 for L0 dense MLP, 512 for shared expert)
    void encode_swiglu_split(
        void* mtl_encoder_raw,
        void* gate_up_buf, uint64_t gate_up_off,
        void* out_buf, uint64_t out_off,
        uint32_t M,
        uint32_t inter
    ) const;

    // 6. KDA Kernels (18 layers)
    void encode_kda_conv1d_silu(
        void* mtl_encoder_raw,
        void* qkvfgb_buf, uint64_t qkvfgb_off,
        const LoadedTensor& conv_w,
        void* conv_state_buf, uint64_t conv_state_off,
        void* qkv_out_buf, uint64_t qkv_out_off,
        uint32_t M,
        uint32_t conv_dim = 6144,
        uint32_t in_stride = 10256,
        void* conv_out_buf = nullptr, uint64_t conv_out_off = 0
    ) const;

    void encode_kda_conv1d_silu_batched(
        void* mtl_encoder_raw,
        void* qkvfgb_buf, uint64_t qkvfgb_off,
        const LoadedTensor& conv_w,
        void* conv_state_pool_buf, uint64_t conv_state_layer_off,
        void* slot_ids_buf, uint64_t slot_ids_off,
        void* qkv_out_buf, uint64_t qkv_out_off,
        uint32_t num_slots,
        uint32_t slot_stride_elems,
        uint32_t conv_dim = 6144,
        uint32_t in_stride = 10256
    ) const;

    void encode_kda_delta(
        void* mtl_encoder_raw,
        void* qkv_conv_buf, uint64_t qkv_conv_off,
        void* qkvfgb_buf, uint64_t qkvfgb_off,
        const LoadedTensor& a_log,
        const LoadedTensor& dt_bias,
        void* s_state_buf, uint64_t s_state_off,
        void* core_out_buf, uint64_t core_out_off,
        uint32_t M,
        bool use_wy_prefill = true,
        float lower_bound = -5.0f,
        float eps = 1e-6f,
        void* wy_scratch_buf = nullptr, uint64_t wy_scratch_off = 0
    ) const;

    void encode_kda_conv1d_silu_spec(
        void* mtl_encoder_raw,
        void* qkvfgb_buf, uint64_t qkvfgb_off,
        const LoadedTensor& conv_w,
        void* conv_in_buf, uint64_t conv_in_off,
        void* conv_out_buf, uint64_t conv_out_off,
        void* conv_snaps_buf, uint64_t conv_snaps_layer_off,
        void* qkv_out_buf, uint64_t qkv_out_off,
        uint32_t M,
        uint32_t snap_slot_stride_elems,
        uint32_t conv_dim = 6144,
        uint32_t in_stride = 10256
    ) const;

    void encode_kda_delta_spec(
        void* mtl_encoder_raw,
        void* qkv_conv_buf, uint64_t qkv_conv_off,
        void* qkvfgb_buf, uint64_t qkvfgb_off,
        const LoadedTensor& a_log,
        const LoadedTensor& dt_bias,
        void* s_state_buf, uint64_t s_state_off,
        void* s_snaps_buf, uint64_t s_snaps_layer_off,
        void* core_out_buf, uint64_t core_out_off,
        uint32_t M,
        uint32_t snap_slot_stride_elems,
        float lower_bound = -5.0f,
        float eps = 1e-6f
    ) const;

    void encode_kda_conv1d_silu_spec_batched(
        void* mtl_encoder_raw,
        void* qkvfgb_buf, uint64_t qkvfgb_off,
        const LoadedTensor& conv_w,
        void* conv_bank0_buf, uint64_t conv_bank0_layer_off,
        void* conv_bank1_buf, uint64_t conv_bank1_layer_off,
        void* conv_snaps_buf, uint64_t conv_snaps_layer_off,
        void* slot_descs_buf, uint64_t slot_descs_off,
        void* qkv_out_buf, uint64_t qkv_out_off,
        uint32_t num_slots,
        uint32_t slot_stride_elems,
        uint32_t conv_dim = 6144,
        uint32_t in_stride = 10256
    ) const;

    void encode_kda_delta_spec_batched(
        void* mtl_encoder_raw,
        void* qkv_conv_buf, uint64_t qkv_conv_off,
        void* qkvfgb_buf, uint64_t qkvfgb_off,
        const LoadedTensor& a_log,
        const LoadedTensor& dt_bias,
        void* s_pool_buf, uint64_t s_layer_off,
        void* s_snaps_buf, uint64_t s_snaps_layer_off,
        void* slot_descs_buf, uint64_t slot_descs_off,
        void* core_out_buf, uint64_t core_out_off,
        uint32_t num_slots,
        uint32_t slot_stride_elems,
        float lower_bound = -5.0f,
        float eps = 1e-6f
    ) const;

    void encode_kda_delta_batched(
        void* mtl_encoder_raw,
        void* qkv_conv_buf, uint64_t qkv_conv_off,
        void* qkvfgb_buf, uint64_t qkvfgb_off,
        const LoadedTensor& a_log,
        const LoadedTensor& dt_bias,
        void* s_pool_buf, uint64_t s_layer_off,
        void* slot_ids_buf, uint64_t slot_ids_off,
        void* core_out_buf, uint64_t core_out_off,
        uint32_t num_slots,
        uint32_t slot_stride_elems,
        float lower_bound = -5.0f,
        float eps = 1e-6f
    ) const;

    void encode_kda_conv_delta_fused(
        void* mtl_encoder_raw,
        void* qkvfgb_buf, uint64_t qkvfgb_off,
        const LoadedTensor& conv_w,
        void* conv_in_buf, uint64_t conv_in_off,
        void* conv_out_buf, uint64_t conv_out_off,
        const LoadedTensor& a_log,
        const LoadedTensor& dt_bias,
        void* s_state_buf, uint64_t s_state_off,
        void* core_out_buf, uint64_t core_out_off,
        float lower_bound = -5.0f,
        float eps = 1e-6f,
        const BailingLoraAdapter* qkvfgb_lora = nullptr,
        void* lora_h_buf = nullptr,
        uint64_t lora_h_off = 0
    ) const;

    void encode_kda_conv_delta_fused_batched(
        void* mtl_encoder_raw,
        void* qkvfgb_buf, uint64_t qkvfgb_off,
        const LoadedTensor& conv_w,
        void* conv_bank0_buf, uint64_t conv_bank0_layer_off,
        void* conv_bank1_buf, uint64_t conv_bank1_layer_off,
        const LoadedTensor& a_log,
        const LoadedTensor& dt_bias,
        void* s_pool_buf, uint64_t s_layer_off,
        void* packed_slot_ids_buf, uint64_t packed_slot_ids_off,
        void* core_out_buf, uint64_t core_out_off,
        uint32_t num_slots,
        uint32_t conv_slot_stride_elems,
        uint32_t s_slot_stride_elems,
        float lower_bound = -5.0f,
        float eps = 1e-6f,
        const BailingLoraAdapter* qkvfgb_lora = nullptr,
        void* lora_h_buf = nullptr,
        uint64_t lora_h_off = 0
    ) const;

    void encode_kda_conv_delta_norm_gate_fused(
        void* mtl_encoder_raw,
        void* qkvfgb_buf, uint64_t qkvfgb_off,
        const LoadedTensor& conv_w,
        void* conv_in_buf, uint64_t conv_in_off,
        void* conv_out_buf, uint64_t conv_out_off,
        const LoadedTensor& a_log,
        const LoadedTensor& dt_bias,
        const LoadedTensor& o_norm_w,
        void* s_state_buf, uint64_t s_state_off,
        void* attn_out_in_buf, uint64_t attn_out_in_off,
        float lower_bound = -5.0f,
        float eps = 1e-6f,
        const BailingLoraAdapter* qkvfgb_lora = nullptr,
        void* lora_h_buf = nullptr,
        uint64_t lora_h_off = 0
    ) const;

    void encode_kda_conv_delta_norm_gate_fused_batched(
        void* mtl_encoder_raw,
        void* qkvfgb_buf, uint64_t qkvfgb_off,
        const LoadedTensor& conv_w,
        void* conv_bank0_buf, uint64_t conv_bank0_layer_off,
        void* conv_bank1_buf, uint64_t conv_bank1_layer_off,
        const LoadedTensor& a_log,
        const LoadedTensor& dt_bias,
        const LoadedTensor& o_norm_w,
        void* s_pool_buf, uint64_t s_layer_off,
        void* packed_slot_ids_buf, uint64_t packed_slot_ids_off,
        void* attn_out_in_buf, uint64_t attn_out_in_off,
        uint32_t num_slots,
        uint32_t conv_slot_stride_elems,
        uint32_t s_slot_stride_elems,
        float lower_bound = -5.0f,
        float eps = 1e-6f,
        const BailingLoraAdapter* qkvfgb_lora = nullptr,
        void* lora_h_buf = nullptr,
        uint64_t lora_h_off = 0
    ) const;

    void encode_kda_rmsnorm_sigmoid_gate(
        void* mtl_encoder_raw,
        void* core_out_buf, uint64_t core_out_off,
        void* qkvfgb_buf, uint64_t qkvfgb_off,
        const LoadedTensor& o_norm_w,
        void* out_buf, uint64_t out_off,
        uint32_t M,
        float eps = 1e-6f,
        const BailingLoraAdapter* qkvfgb_lora = nullptr,
        void* lora_h_buf = nullptr,
        uint64_t lora_h_off = 0
    ) const;

    // 7. Compressed-Latent Absorbed MLA Kernels (6 layers)
    void encode_mla_prep_kv_q(
        void* mtl_encoder_raw,
        void* qkv_a_buf, uint64_t qkv_a_off,
        const LoadedTensor& qa_norm_w,
        const LoadedTensor& kva_norm_w,
        void* positions_buf, uint64_t positions_off,
        void* slot_ids_buf, uint64_t slot_ids_off,
        void* page_tables_buf, uint64_t page_tables_off,
        void* q_a_norm_buf, uint64_t q_a_norm_off,
        void* kv_pool_buf, uint64_t kv_pool_off,
        uint32_t M,
        uint32_t mla_layer_idx,
        uint32_t num_mla_layers,
        uint32_t max_pages,
        float rope_theta = 6000000.0f,
        float eps = 1e-6f,
        const LoadedTensor* qb_lora_a = nullptr,
        void* lora_h_buf = nullptr,
        uint64_t lora_h_off = 0
    ) const;

    void encode_mla_q_rope_absorb(
        void* mtl_encoder_raw,
        void* q_b_buf, uint64_t q_b_off,
        const LoadedTensor& w_uk_t,
        void* positions_buf, uint64_t positions_off,
        void* q_latent_buf, uint64_t q_latent_off,
        uint32_t M,
        float rope_theta = 6000000.0f
    ) const;

    void encode_mla_latent_decode(
        void* mtl_encoder_raw,
        void* q_latent_buf, uint64_t q_latent_off,
        void* kv_pool_buf, uint64_t kv_pool_off,
        void* seq_lens_buf, uint64_t seq_lens_off,
        void* slot_ids_buf, uint64_t slot_ids_off,
        void* page_tables_buf, uint64_t page_tables_off,
        void* partial_o_buf, uint64_t partial_o_off,
        void* partial_ml_buf, uint64_t partial_ml_off,
        void* o_latent_buf, uint64_t o_latent_off,
        uint32_t num_slots,
        uint32_t max_seq_len_in_batch,
        uint32_t mla_layer_idx,
        uint32_t num_mla_layers,
        uint32_t max_pages,
        float attn_scale,
        uint32_t max_splits_cap = 32u
    ) const;

    // Wave 4 Track 4A: 16-Head Shared-KV BF16 NAX Split-K MLA Decode + Fused W_uv Out-Proj + Sigmoid Gate!
    // Uses 1x KV read (vs 4x), 6,240 B TG-SRAM (4 TGs/core), eliminates o_latent round-trip & 1 barrier/layer.
    void encode_mla_latent_decode_nax_out_gate(
        void* mtl_encoder_raw,
        void* q_latent_buf, uint64_t q_latent_off,
        void* kv_pool_buf, uint64_t kv_pool_off,
        void* seq_lens_buf, uint64_t seq_lens_off,
        void* slot_ids_buf, uint64_t slot_ids_off,
        void* page_tables_buf, uint64_t page_tables_off,
        void* partial_o_buf, uint64_t partial_o_off,
        void* partial_ml_buf, uint64_t partial_ml_off,
        const LoadedTensor& w_uv,
        void* g_gate_buf, uint64_t g_gate_off,
        void* o_gated_buf, uint64_t o_gated_off,
        uint32_t num_slots,
        uint32_t max_seq_len_in_batch,
        uint32_t mla_layer_idx,
        uint32_t num_mla_layers,
        uint32_t max_pages,
        float attn_scale,
        uint32_t max_splits_cap = 100u
    ) const;

    // Wave 4 Track 4B: Absorbed BF16 NAX FlashMLA Prefill (past_len > 0) & Speculative Verify (M = 2..15)!
    // - M <= 15: Zero-pack Split-K paged BM=16 NAX (up to 23x faster at 32K ctx!)
    // - M >= 16: Zero-transpose head-batched BM=32, BN=256 NAX (up to 56 TFLOPS) with infinite-context windowed merge!
    // Reuses existing free kv_scratch_buf (sc_w_bf16 >= 30 MiB) + optional partial_o_scratch (sc_moe_slot_out) -> 0 extra VRAM!
    void encode_mla_latent_prefill_nax(
        void* mtl_encoder_raw,
        void* q_latent_buf, uint64_t q_latent_off,
        void* kv_pool_buf, uint64_t kv_pool_off,
        void* page_tables_buf, uint64_t page_tables_off,
        void* o_latent_buf, uint64_t o_latent_off,
        void* kv_scratch_buf, uint64_t kv_scratch_off,
        void* partial_o_buf, uint64_t partial_o_off, size_t partial_o_bytes,
        void* partial_ml_buf, uint64_t partial_ml_off,
        uint32_t M,
        uint32_t past_len,
        uint32_t slot_id,
        uint32_t mla_layer_idx,
        uint32_t num_mla_layers,
        uint32_t max_pages,
        float attn_scale
    ) const;

    void encode_mla_latent_prefill(
        void* mtl_encoder_raw,
        void* q_latent_buf, uint64_t q_latent_off,
        void* kv_pool_buf, uint64_t kv_pool_off,
        void* page_tables_buf, uint64_t page_tables_off,
        void* o_latent_buf, uint64_t o_latent_off,
        uint32_t M,
        uint32_t past_len,
        uint32_t slot_id,
        uint32_t mla_layer_idx,
        uint32_t num_mla_layers,
        uint32_t max_pages,
        float attn_scale
    ) const;

    void encode_mla_out_proj_gate(
        void* mtl_encoder_raw,
        void* o_latent_buf, uint64_t o_latent_off,
        const LoadedTensor& w_uv,
        void* g_gate_buf, uint64_t g_gate_off,
        void* o_gated_buf, uint64_t o_gated_off,
        uint32_t M
    ) const;

    // Wave 3 Track C: Fused short-context (max_seq_len <= 256) MLA decode + W_uv out-proj + sigmoid gate!
    void encode_mla_latent_decode_short_out_gate(
        void* mtl_encoder_raw,
        void* q_latent_buf, uint64_t q_latent_off,
        void* kv_pool_buf, uint64_t kv_pool_off,
        void* seq_lens_buf, uint64_t seq_lens_off,
        void* slot_ids_buf, uint64_t slot_ids_off,
        void* page_tables_buf, uint64_t page_tables_off,
        const LoadedTensor& w_uv,
        void* g_gate_buf, uint64_t g_gate_off,
        void* o_gated_buf, uint64_t o_gated_off,
        uint32_t num_slots,
        uint32_t mla_layer_idx,
        uint32_t num_mla_layers,
        uint32_t max_pages,
        float attn_scale
    ) const;

    // Wave 3 Track A: Non-Absorbed Standard 64 TFLOPS BF16 NAX FlashMLA Prefill (past_len == 0 && M >= 64)
    // Reuses mla_q_lat_buf (K_nope + Q_pe + K_pe_pack) and mla_o_lat_buf (V_out) with ZERO extra VRAM!
    void encode_mla_flash_prefill_std(
        void* mtl_encoder_raw,
        void* kv_pool_buf, uint64_t kv_pool_off,
        void* page_tables_buf, uint64_t page_tables_off,
        const LoadedTensor& w_uk_t,
        const LoadedTensor& w_uv,
        void* q_b_buf, uint64_t q_b_off,
        void* positions_buf, uint64_t positions_off,
        void* g_gate_buf, uint64_t g_gate_off,
        void* scratch_q_lat_buf, uint64_t scratch_q_lat_off,
        void* scratch_o_lat_buf, uint64_t scratch_o_lat_off,
        void* o_gated_buf, uint64_t o_gated_off,
        uint32_t M,
        uint32_t slot_id,
        uint32_t mla_layer_idx,
        uint32_t num_mla_layers,
        uint32_t max_pages,
        float attn_scale,
        float rope_theta = 6000000.0f
    ) const;

    // 7b. Wave 5 Q8_0 Paged MLA KV Cache (41,984 B/layer = 1.756x smaller, full BF16 k_pe!)
    //     + Windowed Standard Non-Absorbed FlashMLA Prefill (past_len >= 0, 2.45x-2.65x faster!)
    void encode_mla_prep_kv_q_q8(
        void* mtl_encoder_raw,
        void* qkv_a_buf, uint64_t qkv_a_off,
        const LoadedTensor& qa_norm_w,
        const LoadedTensor& kva_norm_w,
        void* positions_buf, uint64_t positions_off,
        void* slot_ids_buf, uint64_t slot_ids_off,
        void* page_tables_buf, uint64_t page_tables_off,
        void* q_a_norm_buf, uint64_t q_a_norm_off,
        void* kv_pool_q8_buf, uint64_t kv_pool_q8_off,
        uint32_t M,
        uint32_t mla_layer_idx,
        uint32_t num_mla_layers,
        uint32_t max_pages,
        float rope_theta = 6000000.0f,
        float eps = 1e-6f,
        const LoadedTensor* qb_lora_a = nullptr,
        void* lora_h_buf = nullptr,
        uint64_t lora_h_off = 0
    ) const;

    void encode_mla_latent_decode_short_out_gate_q8(
        void* mtl_encoder_raw,
        void* q_latent_buf, uint64_t q_latent_off,
        void* kv_pool_q8_buf, uint64_t kv_pool_q8_off,
        void* seq_lens_buf, uint64_t seq_lens_off,
        void* slot_ids_buf, uint64_t slot_ids_off,
        void* page_tables_buf, uint64_t page_tables_off,
        const LoadedTensor& w_uv,
        void* g_gate_buf, uint64_t g_gate_off,
        void* o_gated_buf, uint64_t o_gated_off,
        uint32_t num_slots,
        uint32_t mla_layer_idx,
        uint32_t num_mla_layers,
        uint32_t max_pages,
        float attn_scale
    ) const;

    void encode_mla_latent_decode_nax_out_gate_q8(
        void* mtl_encoder_raw,
        void* q_latent_buf, uint64_t q_latent_off,
        void* kv_pool_q8_buf, uint64_t kv_pool_q8_off,
        void* seq_lens_buf, uint64_t seq_lens_off,
        void* slot_ids_buf, uint64_t slot_ids_off,
        void* page_tables_buf, uint64_t page_tables_off,
        void* partial_o_buf, uint64_t partial_o_off,
        void* partial_ml_buf, uint64_t partial_ml_off,
        const LoadedTensor& w_uv,
        void* g_gate_buf, uint64_t g_gate_off,
        void* o_gated_buf, uint64_t o_gated_off,
        uint32_t num_slots,
        uint32_t max_seq_len_in_batch,
        uint32_t mla_layer_idx,
        uint32_t num_mla_layers,
        uint32_t max_pages,
        float attn_scale,
        uint32_t max_splits_cap = 160u
    ) const;

    void encode_mla_spec_verify_out_gate_q8(
        void* mtl_encoder_raw,
        void* q_latent_buf, uint64_t q_latent_off,
        void* kv_pool_q8_buf, uint64_t kv_pool_q8_off,
        void* page_tables_buf, uint64_t page_tables_off,
        void* o_latent_scratch_buf, uint64_t o_latent_scratch_off,
        void* partial_o_buf, uint64_t partial_o_off, size_t partial_o_bytes,
        void* partial_ml_buf, uint64_t partial_ml_off,
        const LoadedTensor& w_uv,
        void* g_gate_buf, uint64_t g_gate_off,
        void* o_gated_buf, uint64_t o_gated_off,
        uint32_t M,
        uint32_t past_len,
        uint32_t slot_id,
        uint32_t mla_layer_idx,
        uint32_t num_mla_layers,
        uint32_t max_pages,
        float attn_scale
    ) const;

    void encode_mla_latent_prefill_nax_q8(
        void* mtl_encoder_raw,
        void* q_latent_buf, uint64_t q_latent_off,
        void* kv_pool_q8_buf, uint64_t kv_pool_q8_off,
        void* page_tables_buf, uint64_t page_tables_off,
        void* o_latent_buf, uint64_t o_latent_off,
        void* kv_scratch_buf, uint64_t kv_scratch_off,
        void* partial_o_buf, uint64_t partial_o_off, size_t partial_o_bytes,
        void* partial_ml_buf, uint64_t partial_ml_off,
        uint32_t M,
        uint32_t past_len,
        uint32_t slot_id,
        uint32_t mla_layer_idx,
        uint32_t num_mla_layers,
        uint32_t max_pages,
        float attn_scale
    ) const;

    void encode_mla_flash_prefill_std_win_q8(
        void* mtl_encoder_raw,
        void* kv_pool_q8_buf, uint64_t kv_pool_q8_off,
        void* page_tables_buf, uint64_t page_tables_off,
        const LoadedTensor& w_uk_t,
        const LoadedTensor& w_uv,
        void* q_b_buf, uint64_t q_b_off,
        void* positions_buf, uint64_t positions_off,
        void* g_gate_buf, uint64_t g_gate_off,
        void* q_std_scratch_buf, uint64_t q_std_scratch_off,
        void* kv_std_scratch_buf, uint64_t kv_std_scratch_off,
        void* partial_o_buf, uint64_t partial_o_off,
        void* o_gated_buf, uint64_t o_gated_off,
        uint32_t M,
        uint32_t past_len,
        uint32_t slot_id,
        uint32_t mla_layer_idx,
        uint32_t num_mla_layers,
        uint32_t max_pages,
        float attn_scale,
        float rope_theta = 6000000.0f
    ) const;

    // 8. Concurrent Fused Shared Expert + Native AFFINE4_G64 Bailing MoE (23 layers)
    //    When `next_norm_w != nullptr`, fuses Gather + AddShared + In-Place ResidualAdd(h_buf) + RMSNorm(next_norm_out)!
    void encode_moe_with_shared_concurrent(
        void* mtl_encoder_raw,
        void* x_buf, uint64_t x_off,
        const LoadedTensor& shared_gu,
        const LoadedTensor& shared_down,
        const LoadedTensor& w_gate,
        const LoadedTensor& expert_bias,
        const LoadedTensor& experts_gu,
        const LoadedTensor& experts_down,
        void* y_out_buf, uint64_t y_out_off,
        const BailingScratchBuffers& sc,
        uint32_t M,
        uint32_t hidden = 1536,
        uint32_t inter = 512,
        uint32_t num_experts = 128,
        uint32_t top_k = 8,
        uint32_t n_group = 8,
        uint32_t topk_group = 4,
        float scaling_factor = 2.5f,
        uint32_t nax_thresh = 8,
        void* h_residual_buf = nullptr,
        uint64_t h_residual_off = 0,
        const LoadedTensor* next_norm_w = nullptr,
        void* next_norm_out_buf = nullptr,
        uint64_t next_norm_out_off = 0,
        float rms_eps = 1e-6f
    ) const;

    // 9. GPU Argmax over [M, vocab_size] FP32 logits (reuses hm_argmax_f32!)
    void encode_argmax_f32(
        void* mtl_encoder_raw,
        void* logits_buf, uint64_t logits_off,
        void* out_ids_buf, uint64_t out_ids_off,
        void* out_vals_buf, uint64_t out_vals_off,
        uint32_t M,
        uint32_t vocab_size
    ) const;

    // 9b. Wave 3 Track C: Fused Greedy M=1 LM Head + Top-1 Argmax (560+ GB/s, 0 extra buffers!)
    //     Reuses `pairs_scratch_buf` (= logits_buf) for 76.8 KiB packed pairs -> bit-exact argmax!
    void encode_lm_head_argmax_m1(
        void* mtl_encoder_raw,
        void* x_buf, uint64_t x_off,
        const LoadedTensor& lm_head_w,
        void* pairs_scratch_buf, uint64_t pairs_scratch_off,
        void* out_ids_buf, uint64_t out_ids_off,
        void* out_vals_buf, uint64_t out_vals_off
    ) const;

    // 9c. Wave 4 Track 4C: 100% Exact GPU Top-64 + Softmax Exp-Sum Extractor (eliminates 157K CPU scans!)
    void encode_topk64_softmax_f32(
        void* mtl_encoder_raw,
        void* logits_buf, uint64_t logits_off,
        void* row_inv_temps_buf, uint64_t row_inv_temps_off,
        void* out_ids_buf, uint64_t out_ids_off,
        void* out_vals_buf, uint64_t out_vals_off,
        void* out_counts_buf, uint64_t out_counts_off,
        void* out_exp_sums_buf, uint64_t out_exp_sums_off,
        void* out_argmax_buf, uint64_t out_argmax_off,
        uint32_t M,
        uint32_t vocab_size,
        uint32_t out_stride = 64u,
        uint32_t top_k_cap = 64u
    ) const;

    // 9d. Wave 5 Track 5D: Fused M=1 LM-Head + Exact GPU Stochastic/Greedy Burst Sampler (0 CPU round-trips!)
    //     Reuses `scratch_buf` (sc_w_bf16 >= 80 KiB) for argmax pairs (76.8 KiB) or tg_max (39.3 KiB).
    void encode_lm_head_burst_sample_m1(
        void* mtl_encoder_raw,
        void* x_buf, uint64_t x_off,
        const LoadedTensor& lm_head_w,
        void* logits_buf, uint64_t logits_off,
        void* scratch_buf, uint64_t scratch_off,
        void* tok_ids_buf, uint64_t tok_ids_off,
        void* pos_buf, uint64_t pos_off,
        void* seq_lens_buf, uint64_t seq_lens_off,
        void* burst_out_tokens_buf, uint64_t burst_out_tokens_off,
        void* burst_flags_buf, uint64_t burst_flags_off,
        uint32_t step_idx,
        uint32_t base_pos,
        uint32_t base_seq_len,
        float inv_temp,
        uint32_t top_k,
        float top_p,
        uint64_t rng_seed
    ) const;

    void encode_burst_sample_f32(
        void* mtl_encoder_raw,
        void* logits_buf, uint64_t logits_off,
        void* tok_ids_buf, uint64_t tok_ids_off,
        void* pos_buf, uint64_t pos_off,
        void* seq_lens_buf, uint64_t seq_lens_off,
        void* burst_out_tokens_buf, uint64_t burst_out_tokens_off,
        void* burst_flags_buf, uint64_t burst_flags_off,
        uint32_t vocab_size,
        uint32_t step_idx,
        uint32_t base_pos,
        uint32_t base_seq_len,
        float inv_temp,
        uint32_t top_k,
        float top_p,
        uint64_t rng_seed
    ) const;

    // 10. Autonomous GPU Greedy Decode Step Advancer (multi-step single-CB decode)
    void encode_advance_greedy_step(
        void* mtl_encoder_raw,
        void* argmax_id_buf, uint64_t argmax_id_off,
        void* tok_ids_buf, uint64_t tok_ids_off,
        void* pos_buf, uint64_t pos_off,
        void* seqlen_buf, uint64_t seqlen_off,
        void* out_tokens_buf, uint64_t out_tokens_off,
        uint32_t step_idx
    ) const;

private:
    const MetalContext& ctx_;

    struct PsoTable {
        void* embed_affine4 = nullptr;
        void* residual_add_rmsnorm = nullptr;
        void* residual_add_lora_rmsnorm = nullptr;
        void* lora_a_gemv = nullptr;
        void* lora_a_gemm = nullptr;
        void* lora_a_nax_m64 = nullptr;
        void* a4_lora_gemv_m1 = nullptr;
        void* a4_lora_gemv_m1_nr2 = nullptr;
        void* a4_lora_gemv_m4 = nullptr;
        void* a4_lora_gemv_m8 = nullptr;
        void* dequant_a4_bf16 = nullptr;
        void* a4_nax_bf16_m16 = nullptr;
        void* a4_nax_bf16_m16_lora = nullptr;
        void* a4_nax_bf16_m64 = nullptr;
        void* a4_nax_bf16_m64_lora = nullptr;
        void* nax_bf16_dynamic = nullptr;
        void* nax_bf16_dynamic_lora = nullptr;
        void* lora_b_add = nullptr;
        void* bf16_gemv_m1 = nullptr;
        void* bf16_gemv_m4 = nullptr;
        void* bf16_gemv_m8 = nullptr;
        void* bf16_nax_m16 = nullptr;
        void* bf16_nax_m64 = nullptr;
        void* swiglu_split = nullptr;
        void* quant_act_i8_g64 = nullptr;
        void* kda_conv1d = nullptr;
        void* kda_conv1d_tiled = nullptr;
        void* kda_conv1d_spec = nullptr;
        void* kda_conv1d_spec_batched = nullptr;
        void* kda_conv1d_batched = nullptr;
        void* kda_recurrent = nullptr;
        void* kda_recurrent_spec = nullptr;
        void* kda_recurrent_spec_batched = nullptr;
        void* kda_recurrent_batched = nullptr;
        void* kda_conv_delta_fused = nullptr;
        void* kda_conv_delta_fused_batched = nullptr;
        void* kda_conv_delta_norm_gate_fused = nullptr;
        void* kda_conv_delta_norm_gate_fused_batched = nullptr;
        void* kda_wy_prefill = nullptr;
        void* kda_wy_stage1_nax = nullptr;
        void* kda_wy_stage2_nax = nullptr;
        void* kda_wy_stage1_nax_bt32 = nullptr;
        void* kda_wy_stage2_nax_bt32 = nullptr;
        void* kda_norm_gate = nullptr;
        void* mla_prep_kv_q = nullptr;
        void* mla_q_rope_absorb_gemv = nullptr;
        void* mla_q_rope_only = nullptr;
        void* mla_q_absorb_nax = nullptr;
        void* mla_decode_short = nullptr;
        void* mla_decode_short_out_gate = nullptr;
        void* mla_decode_short_out_gate_8sg = nullptr;
        void* mla_decode_splitk = nullptr;
        void* mla_splitk_reduce = nullptr;
        void* mla_decode_splitk_nax = nullptr;
        void* mla_splitk_reduce_nax = nullptr;
        void* mla_splitk_reduce_out_gate_nax = nullptr;
        void* mla_splitk_reduce_out_gate_nax_d2 = nullptr;
        void* mla_pack_kv_contig = nullptr;
        void* mla_prefill_nax_contig = nullptr;
        void* mla_prefill_nax_paged_bm16 = nullptr;
        void* mla_prefill_splitk_reduce_nax = nullptr;
        void* mla_prefill = nullptr;
        void* mla_expand_kv_nax = nullptr;
        void* mla_flash_prefill_nax_std = nullptr;
        void* mla_prep_kv_q_q8 = nullptr;
        void* mla_decode_short_out_gate_q8 = nullptr;
        void* mla_decode_short_out_gate_8sg_q8 = nullptr;
        void* mla_decode_splitk_nax_q8 = nullptr;
        void* mla_prefill_nax_paged_bm16_q8 = nullptr;
        void* mla_prefill_splitk_reduce_out_gate_nax = nullptr;
        void* mla_pack_kv_contig_q8 = nullptr;
        void* mla_q8_unpack_ckv_kpe_window = nullptr;
        void* mla_decompress_kv_std_window_nax = nullptr;
        void* mla_q_rope_std_prep = nullptr;
        void* mla_flash_prefill_std_win_nax = nullptr;
        void* mla_out_proj_gate_gemv = nullptr;
        void* mla_out_proj_gate_nax = nullptr;
        void* moe_route_m1_1sg = nullptr;
        void* moe_route_dedup_sort = nullptr;
        void* moe_route_parallel = nullptr;
        void* moe_dedup_scatter = nullptr;
        void* moe_dedup_scatter_split = nullptr;
        void* shared_gu_silu_gemv = nullptr;
        void* moe_gu_direct9_m1 = nullptr;
        void* moe_dn_sum_direct9_m1 = nullptr;
        void* moe_gate_gemv_m1_sk3 = nullptr;
        void* moe_gu_direct9_route_m1 = nullptr;
        void* moe_dn_split9_f32_m1 = nullptr;
        void* moe_gather9_res_rmsnorm_m1 = nullptr;
        void* moe_gather9_only_m1 = nullptr;
        void* moe_gu_gemv = nullptr;
        void* moe_dn_gemv = nullptr;
        void* moe_gu_nax_bf16_m16 = nullptr;
        void* moe_gu_nax_bf16_m32 = nullptr;
        void* moe_gu_nax_bf16_m64 = nullptr;
        void* moe_gu_split_nax_bf16_m32 = nullptr;
        void* moe_gu_split_nax_bf16_m64 = nullptr;
        void* moe_swiglu_merge_bf16 = nullptr;
        void* moe_dn_nax_bf16_m16 = nullptr;
        void* moe_dn_nax_bf16_m32 = nullptr;
        void* moe_dn_nax_bf16_m64 = nullptr;
        void* moe_dn_nax_bf16_adapt32 = nullptr;
        void* moe_dn_nax_bf16_adapt64 = nullptr;
        void* moe_gather_add_shared = nullptr;
        void* moe_gather_residual_rmsnorm = nullptr;
        void* argmax_f32 = nullptr;
        void* lm_head_argmax_m1 = nullptr;
        void* argmax_reduce_pairs = nullptr;
        void* topk64_softmax_f32 = nullptr;
        void* burst_sample_f32 = nullptr;
        void* argmax_burst_reduce = nullptr;
        void* lm_head_f32_tgmax_m1 = nullptr;
        void* burst_sample_tgmax_f32 = nullptr;
        void* advance_greedy_step = nullptr;
    } pso_;
};

} // namespace hm
