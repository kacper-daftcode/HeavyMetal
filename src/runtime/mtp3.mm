#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "hm/mtp3.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace hm {
namespace {

struct MtpBroadcastAddArgs {
    uint32_t M;
    uint32_t hidden;
    uint32_t hc_count;
    uint32_t _pad;
};
static_assert(sizeof(MtpBroadcastAddArgs) == 16);

struct GdnConvBatchedArgs {
    uint32_t num_slots;
    uint32_t conv_dim;
    uint32_t src_stride;
    uint32_t kernel_sz;
    uint32_t conv_state_stride;
    uint32_t _pad0;
    uint32_t _pad1;
    uint32_t _pad2;
};
static_assert(sizeof(GdnConvBatchedArgs) == 32);

struct GdnStepBatchedArgs {
    uint32_t num_slots;
    uint32_t num_k_heads;
    uint32_t num_v_heads;
    uint32_t head_dim;
    uint32_t conv_dim;
    uint32_t ab_stride;
    uint32_t state_slot_stride;
    float eps;
};
static_assert(sizeof(GdnStepBatchedArgs) == 32);

struct GdnSnapshotCopyArgs {
    uint64_t src_base_u4;
    uint64_t dst_base_u4;
    uint64_t src_layer_stride_u4;
    uint64_t dst_layer_stride_u4;
    uint32_t num_u4_per_layer;
    uint32_t num_layers;
    uint32_t _pad0;
    uint32_t _pad1;
};
static_assert(sizeof(GdnSnapshotCopyArgs) == 48);

struct SelectedLogprobArgs {
    uint32_t K;
    uint32_t vocab_size;
    uint32_t _pad0;
    uint32_t _pad1;
};
static_assert(sizeof(SelectedLogprobArgs) == 16);

struct GdnNormGateArgs {
    uint32_t M;
    uint32_t num_v_heads;
    uint32_t head_dim;
    uint32_t z_stride;
    uint32_t z_offset;
    float eps;
    uint32_t use_silu;
    uint32_t _pad;
};
static_assert(sizeof(GdnNormGateArgs) == 32);

inline id<MTLComputePipelineState> pso(const MetalContext& ctx, const char* name) {
    return (__bridge id<MTLComputePipelineState>)ctx.mtl_pipeline_raw(name);
}

inline id<MTLBuffer> alloc_shared(id<MTLDevice> dev, size_t nbytes) {
    id<MTLBuffer> b = [dev newBufferWithLength:std::max<size_t>(nbytes, 64)
                                       options:MTLResourceStorageModeShared];
    if (!b) {
        throw std::runtime_error("Mtp3 Metal buffer allocation failed (" + std::to_string(nbytes) + " bytes)");
    }
    return b;
}

struct MtpHcWeights {
    LoadedTensor hc_norm;
    LoadedTensor mix_down_inject; // [260, 8192] or [256, 8192] for final mixer
    LoadedTensor mix_up;          // [8192, 256]
};

struct MtpSlotCache {
    uint32_t cur_seq_len = 0;
    id<MTLBuffer> k_cache = nil;        // [max_seq_len, 2, 256] bf16
    id<MTLBuffer> v_cache = nil;        // [max_seq_len, 2, 256] bf16
    id<MTLBuffer> idx_k_comp = nil;     // [max_blocks, 128] bf16
    id<MTLBuffer> idx_tail_k = nil;     // [4, 128] bf16
    id<MTLBuffer> idx_tail_pos = nil;   // [4, 3] int32
    id<MTLBuffer> k_idx_raw_hist = nil; // [max_seq_len, 128] bf16 (exact arbitrary rollback)
    std::vector<int32_t> rope_pos_hist; // [max_seq_len * 3] int32 (t, h, w) per position

    QsaLayerCache view() const {
        return QsaLayerCache{
            (__bridge void*)k_cache, 0,
            (__bridge void*)v_cache, 0,
            (__bridge void*)idx_k_comp, 0,
            (__bridge void*)idx_tail_k, 0,
            (__bridge void*)idx_tail_pos, 0,
        };
    }
};

} // namespace

// ============================================================================
// MtpBatchDispatcher
// ============================================================================

MtpBatchDispatcher::MtpBatchDispatcher(const MetalContext& ctx) : ctx_(ctx) {}

void MtpBatchDispatcher::encode_mtp_broadcast_add_hc4(
    void* mtl_encoder_raw,
    void* e_buf, uint64_t e_off,
    void* hs_buf, uint64_t hs_off,
    void* x_mtp_buf, uint64_t x_mtp_off,
    uint32_t M,
    uint32_t hidden,
    uint32_t hc_count
) const {
    if (M == 0u || hidden == 0u || hc_count == 0u) return;
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_encoder_raw;
    MtpBroadcastAddArgs args{M, hidden, hc_count, 0u};

    [enc setComputePipelineState:pso(ctx_, "hm_mtp_broadcast_add_hc4")];
    [enc setBuffer:(__bridge id<MTLBuffer>)e_buf offset:e_off atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)hs_buf offset:hs_off atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)x_mtp_buf offset:x_mtp_off atIndex:2];
    [enc setBytes:&args length:sizeof(args) atIndex:3];
    [enc dispatchThreads:MTLSizeMake(hidden, M, 1)
        threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>(hidden, 128u), 1, 1)];
}

void MtpBatchDispatcher::encode_gdn_conv1d_silu_batched(
    void* mtl_encoder_raw,
    void* qkvz_buf, uint64_t qkvz_off,
    const LoadedTensor& conv_w,
    void* conv_state_pool_buf, uint64_t conv_state_pool_off,
    void* qkv_out_buf, uint64_t qkv_out_off,
    void* slot_ids_buf, uint64_t slot_ids_off,
    void* slot_offsets_buf, uint64_t slot_offsets_off,
    uint32_t num_slots,
    uint32_t conv_dim,
    uint32_t src_stride,
    uint32_t conv_state_stride
) const {
    if (num_slots == 0u || conv_dim == 0u) return;
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_encoder_raw;
    GdnConvBatchedArgs args{num_slots, conv_dim, src_stride, 4u, conv_state_stride, 0u, 0u, 0u};

    [enc setComputePipelineState:pso(ctx_, "hm_gdn_conv1d_silu_batched")];
    [enc setBuffer:(__bridge id<MTLBuffer>)qkvz_buf offset:qkvz_off atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)conv_w.mtl_buffer_raw offset:conv_w.data_offset atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)conv_state_pool_buf offset:conv_state_pool_off atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)qkv_out_buf offset:qkv_out_off atIndex:3];
    [enc setBuffer:(__bridge id<MTLBuffer>)slot_ids_buf offset:slot_ids_off atIndex:4];
    [enc setBuffer:(__bridge id<MTLBuffer>)slot_offsets_buf offset:slot_offsets_off atIndex:5];
    [enc setBytes:&args length:sizeof(args) atIndex:6];
    [enc dispatchThreads:MTLSizeMake(conv_dim, num_slots, 1)
        threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>(conv_dim, 128u), 1, 1)];
}

void MtpBatchDispatcher::encode_gdn_delta_recurrent_batched(
    void* mtl_encoder_raw,
    void* qkv_conv_buf, uint64_t qkv_conv_off,
    void* ab_buf, uint64_t ab_off,
    const LoadedTensor& a_log,
    const LoadedTensor& dt_bias,
    void* s_state_pool_buf, uint64_t s_state_pool_off,
    void* core_out_buf, uint64_t core_out_off,
    void* slot_ids_buf, uint64_t slot_ids_off,
    void* slot_offsets_buf, uint64_t slot_offsets_off,
    uint32_t num_slots,
    uint32_t num_k_heads,
    uint32_t num_v_heads,
    uint32_t head_dim,
    uint32_t conv_dim,
    uint32_t ab_stride,
    uint32_t state_slot_stride,
    float eps
) const {
    if (num_slots == 0u || num_v_heads == 0u) return;
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_encoder_raw;
    GdnStepBatchedArgs args{
        num_slots, num_k_heads, num_v_heads, head_dim,
        conv_dim, ab_stride, state_slot_stride, eps
    };

    [enc setComputePipelineState:pso(ctx_, "hm_gdn_delta_recurrent_batched")];
    [enc setBuffer:(__bridge id<MTLBuffer>)qkv_conv_buf offset:qkv_conv_off atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)ab_buf offset:ab_off atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)a_log.mtl_buffer_raw offset:a_log.data_offset atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)dt_bias.mtl_buffer_raw offset:dt_bias.data_offset atIndex:3];
    [enc setBuffer:(__bridge id<MTLBuffer>)s_state_pool_buf offset:s_state_pool_off atIndex:4];
    [enc setBuffer:(__bridge id<MTLBuffer>)core_out_buf offset:core_out_off atIndex:5];
    [enc setBuffer:(__bridge id<MTLBuffer>)slot_ids_buf offset:slot_ids_off atIndex:6];
    [enc setBuffer:(__bridge id<MTLBuffer>)slot_offsets_buf offset:slot_offsets_off atIndex:7];
    [enc setBytes:&args length:sizeof(args) atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake(4, num_v_heads, num_slots)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void MtpBatchDispatcher::encode_gdn_core_batched(
    void* mtl_encoder_raw,
    void* qkvz_buf, uint64_t qkvz_off,
    void* ab_buf, uint64_t ab_off,
    const LoadedTensor& conv_w,
    const LoadedTensor& a_log,
    const LoadedTensor& dt_bias,
    const LoadedTensor& norm_w,
    void* conv_state_pool_buf, uint64_t conv_state_pool_off,
    void* s_state_pool_buf, uint64_t s_state_pool_off,
    void* qkv_conv_scratch, uint64_t qkv_conv_off,
    void* core_out_scratch, uint64_t core_out_off,
    void* y_out_buf, uint64_t y_out_off,
    void* slot_ids_buf, uint64_t slot_ids_off,
    void* slot_offsets_buf, uint64_t slot_offsets_off,
    uint32_t num_slots,
    uint32_t total_tokens,
    float eps
) const {
    if (num_slots == 0u || total_tokens == 0u) return;
    constexpr uint32_t CONV_DIM = 8192u, QKVZ_DIM = 12288u, NK = 16u, NV = 32u, HD = 128u;

    encode_gdn_conv1d_silu_batched(
        mtl_encoder_raw, qkvz_buf, qkvz_off, conv_w,
        conv_state_pool_buf, conv_state_pool_off,
        qkv_conv_scratch, qkv_conv_off,
        slot_ids_buf, slot_ids_off, slot_offsets_buf, slot_offsets_off,
        num_slots, CONV_DIM, QKVZ_DIM, CONV_DIM * 3u
    );

    encode_gdn_delta_recurrent_batched(
        mtl_encoder_raw, qkv_conv_scratch, qkv_conv_off, ab_buf, ab_off,
        a_log, dt_bias, s_state_pool_buf, s_state_pool_off,
        core_out_scratch, core_out_off,
        slot_ids_buf, slot_ids_off, slot_offsets_buf, slot_offsets_off,
        num_slots, NK, NV, HD, CONV_DIM, 64u, NV * HD * HD, eps
    );

    // Token-wise RMSNormGated across all packed M = total_tokens rows (Engine 3)
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_encoder_raw;
    GdnNormGateArgs nga{total_tokens, NV, HD, QKVZ_DIM, CONV_DIM, eps, 0u, 0u};
    [enc setComputePipelineState:pso(ctx_, "hm_gdn_rmsnorm_gated")];
    [enc setBuffer:(__bridge id<MTLBuffer>)core_out_scratch offset:core_out_off atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)qkvz_buf offset:qkvz_off atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)norm_w.mtl_buffer_raw offset:norm_w.data_offset atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)y_out_buf offset:y_out_off atIndex:3];
    [enc setBytes:&nga length:sizeof(nga) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(NV, total_tokens, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

void MtpBatchDispatcher::encode_gdn_state_snapshot_copy(
    void* mtl_encoder_raw,
    void* src_buf, uint64_t src_off,
    void* dst_buf, uint64_t dst_off,
    uint64_t src_base_bytes,
    uint64_t dst_base_bytes,
    uint64_t src_layer_stride_bytes,
    uint64_t dst_layer_stride_bytes,
    uint32_t bytes_per_layer,
    uint32_t num_layers
) const {
    if (bytes_per_layer == 0u || num_layers == 0u) return;
    if ((src_base_bytes & 15ull) != 0ull || (dst_base_bytes & 15ull) != 0ull ||
        (src_layer_stride_bytes & 15ull) != 0ull || (dst_layer_stride_bytes & 15ull) != 0ull ||
        (bytes_per_layer & 15u) != 0u) {
        throw std::invalid_argument("encode_gdn_state_snapshot_copy requires 16-byte aligned sizes and strides");
    }

    const uint32_t num_u4 = bytes_per_layer >> 4u;
    GdnSnapshotCopyArgs args{
        src_base_bytes >> 4u,
        dst_base_bytes >> 4u,
        src_layer_stride_bytes >> 4u,
        dst_layer_stride_bytes >> 4u,
        num_u4,
        num_layers,
        0u,
        0u
    };

    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_encoder_raw;
    [enc setComputePipelineState:pso(ctx_, "hm_gdn_state_snapshot_copy")];
    [enc setBuffer:(__bridge id<MTLBuffer>)src_buf offset:src_off atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)dst_buf offset:dst_off atIndex:1];
    [enc setBytes:&args length:sizeof(args) atIndex:2];
    [enc dispatchThreads:MTLSizeMake(num_u4, num_layers, 1)
        threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>(num_u4, 256u), 1, 1)];
}

void MtpBatchDispatcher::encode_selected_logprob_f32(
    void* mtl_encoder_raw,
    void* logits_f32_buf, uint64_t logits_f32_off,
    void* selected_ids_buf, uint64_t selected_ids_off,
    void* max_vals_buf, uint64_t max_vals_off,
    void* out_logprobs_buf, uint64_t out_logprobs_off,
    uint32_t K,
    uint32_t vocab_size
) const {
    if (K == 0u || vocab_size == 0u) return;
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_encoder_raw;
    SelectedLogprobArgs args{K, vocab_size, 0u, 0u};

    [enc setComputePipelineState:pso(ctx_, "hm_selected_logprob_f32")];
    [enc setBuffer:(__bridge id<MTLBuffer>)logits_f32_buf offset:logits_f32_off atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)selected_ids_buf offset:selected_ids_off atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)max_vals_buf offset:max_vals_off atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)out_logprobs_buf offset:out_logprobs_off atIndex:3];
    [enc setBytes:&args length:sizeof(args) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(K, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

// ============================================================================
// Mtp3Drafter::Impl
// ============================================================================

struct Mtp3Drafter::Impl {
    const MetalContext* ctx = nullptr;
    Mtp3Config cfg{};
    Qwen4Config model_cfg{};
    bool initialized = false;

    std::unique_ptr<KernelDispatcher> kd;
    std::unique_ptr<QsaPleDispatcher> qd;
    std::unique_ptr<MtpBatchDispatcher> md;

    // Shared trunk weights
    LoadedTensor embed_tokens;
    LoadedTensor lm_head;

    // MTP pre-FC & projection weights
    LoadedTensor pre_fc_norm_embedding; // [2048] bf16 (group_size=2048, 1+w)
    LoadedTensor pre_fc_norm_hidden;    // [8192] bf16 (group_size=8192, 1+w!)
    LoadedTensor fc_embedding;          // [2048, 2048] affine8_g64
    LoadedTensor fc_hidden;             // [2048, 2048] affine8_g64

    // mtp.layers.0 (full QSA + MoE layer)
    MtpHcWeights attn_hc;
    LoadedTensor qkv_idx_proj;
    LoadedTensor q_norm;
    LoadedTensor k_norm;
    LoadedTensor q_idx_norm;
    LoadedTensor k_idx_norm;
    LoadedTensor o_proj;

    MtpHcWeights mlp_hc;
    LoadedTensor shared_gate_up;
    LoadedTensor shared_down;
    LoadedTensor moe_gate;
    LoadedTensor moe_shared_gate;
    LoadedTensor moe_experts_gu;
    LoadedTensor moe_experts_dn;

    // mtp.hyper_connection_mixer
    MtpHcWeights final_mixer;

    // Per-slot MTP QSA KV caches
    std::vector<MtpSlotCache> slots;

    // Scratch buffers sized for max_m
    uint32_t scratch_max_m = 0;
    uint32_t logits_cap = 0;
    id<MTLBuffer> b_tok_ids = nil;        // [max(cap, max_draft_k + 1)] int32
    id<MTLBuffer> b_kv_pos = nil;         // [max(cap, max_draft_k)] int32
    id<MTLBuffer> b_rope_3d = nil;        // [cap, 3] int32
    id<MTLBuffer> b_h_in = nil;           // [cap, 8192] bf16 (host upload staging)
    id<MTLBuffer> b_emb = nil;            // [cap, 2048] bf16
    id<MTLBuffer> b_emb_norm = nil;       // [cap, 2048] bf16
    id<MTLBuffer> b_e = nil;              // [cap, 2048] bf16
    id<MTLBuffer> b_hs = nil;             // [cap * 4, 2048] bf16
    id<MTLBuffer> b_h_streams = nil;      // [cap, 8192] bf16 (holds x_mtp -> y_mtp!)
    id<MTLBuffer> b_h_norm = nil;         // [cap, 8192] bf16
    id<MTLBuffer> b_hc_di = nil;          // [cap, 260] bf16
    id<MTLBuffer> b_hc_down_act = nil;    // [cap, 256] bf16
    id<MTLBuffer> b_hc_inj_w = nil;       // [cap, 4] float
    id<MTLBuffer> b_hc_up = nil;          // [cap, 8192] bf16
    id<MTLBuffer> b_x_mid = nil;          // [cap, 2048] bf16
    id<MTLBuffer> b_blk_out = nil;        // [cap, 2048] bf16
    id<MTLBuffer> b_attn_out = nil;       // [cap, 4096] bf16
    id<MTLBuffer> b_qkv_idx = nil;        // [cap, 9856] bf16
    id<MTLBuffer> b_sh_gu = nil;          // [cap, 1024] bf16
    id<MTLBuffer> b_sh_mid = nil;         // [cap, 512] bf16
    id<MTLBuffer> b_sh_out = nil;         // [cap, 2048] bf16

    // QSA scratch
    id<MTLBuffer> b_qsa_q = nil;
    id<MTLBuffer> b_qsa_gate = nil;
    id<MTLBuffer> b_qsa_qidx = nil;
    id<MTLBuffer> b_qsa_topk = nil;
    id<MTLBuffer> b_qsa_idx_scores = nil;
    id<MTLBuffer> b_qsa_splitk_o = nil;
    id<MTLBuffer> b_qsa_splitk_ml = nil;

    // MoE scratch
    id<MTLBuffer> b_moe_logits = nil;
    id<MTLBuffer> b_moe_topk_ids = nil;
    id<MTLBuffer> b_moe_topk_w = nil;
    id<MTLBuffer> b_moe_sg_out = nil;
    id<MTLBuffer> b_moe_offsets = nil;
    id<MTLBuffer> b_moe_sorted_slot = nil;
    id<MTLBuffer> b_moe_sorted_w = nil;
    id<MTLBuffer> b_moe_act_gemv = nil;
    id<MTLBuffer> b_moe_act_nax = nil;
    id<MTLBuffer> b_moe_indirect = nil;
    id<MTLBuffer> b_moe_mid = nil;
    id<MTLBuffer> b_moe_slot_out = nil;

    // Prefill NAX scratch
    id<MTLBuffer> b_pf_w_bf16 = nil;
    id<MTLBuffer> b_pf_x_i8 = nil;
    id<MTLBuffer> b_pf_w_i8 = nil;
    id<MTLBuffer> b_pf_s_a = nil;
    id<MTLBuffer> b_pf_s_w = nil;

    // Draft logits & argmax / logprob buffers
    id<MTLBuffer> b_logits_f32 = nil;     // [logits_cap, vocab_size] float
    id<MTLBuffer> b_draft_max_vals = nil; // [logits_cap] float
    id<MTLBuffer> b_draft_logprobs = nil; // [logits_cap] float

    void check_slot(uint32_t slot_id) const {
        if (!initialized) throw std::runtime_error("Mtp3Drafter is not initialized");
        if (slot_id >= slots.size()) {
            throw std::out_of_range("Mtp3Drafter slot_id out of range: " + std::to_string(slot_id));
        }
    }

    void ensure_scratch(uint32_t M, uint32_t need_logits_rows) {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx->mtl_device_raw();
        const uint32_t max_blocks = (cfg.max_seq_len + 3u) / 4u;

        if (M > scratch_max_m) {
            const uint32_t cap = std::max<uint32_t>({M, cfg.prefill_chunk, 16u});
            scratch_max_m = cap;

            b_tok_ids = alloc_shared(dev, size_t(std::max<uint32_t>(cap, cfg.max_draft_k + 4u)) * 4);
            b_kv_pos = alloc_shared(dev, size_t(std::max<uint32_t>(cap, cfg.max_draft_k + 4u)) * 4);
            b_rope_3d = alloc_shared(dev, size_t(cap) * 3 * 4);
            b_h_in = alloc_shared(dev, size_t(cap) * 8192 * 2);
            b_emb = alloc_shared(dev, size_t(cap) * 2048 * 2);
            b_emb_norm = alloc_shared(dev, size_t(cap) * 2048 * 2);
            b_e = alloc_shared(dev, size_t(cap) * 2048 * 2);
            b_hs = alloc_shared(dev, size_t(cap) * 4 * 2048 * 2);
            b_h_streams = alloc_shared(dev, size_t(cap) * 8192 * 2);
            b_h_norm = alloc_shared(dev, size_t(cap) * 8192 * 2);
            b_hc_di = alloc_shared(dev, size_t(cap) * 260 * 2);
            b_hc_down_act = alloc_shared(dev, size_t(cap) * 256 * 2);
            b_hc_inj_w = alloc_shared(dev, size_t(cap) * 4 * 4);
            b_hc_up = alloc_shared(dev, size_t(cap) * 8192 * 2);
            b_x_mid = alloc_shared(dev, size_t(cap) * 2048 * 2);
            b_blk_out = alloc_shared(dev, size_t(cap) * 2048 * 2);
            b_attn_out = alloc_shared(dev, size_t(cap) * 4096 * 2);
            b_qkv_idx = alloc_shared(dev, size_t(cap) * 9856 * 2);
            b_sh_gu = alloc_shared(dev, size_t(cap) * 1024 * 2);
            b_sh_mid = alloc_shared(dev, size_t(cap) * 512 * 2);
            b_sh_out = alloc_shared(dev, size_t(cap) * 2048 * 2);

            b_qsa_q = alloc_shared(dev, size_t(cap) * 4096 * 2);
            b_qsa_gate = alloc_shared(dev, size_t(cap) * 4096 * 2);
            b_qsa_qidx = alloc_shared(dev, size_t(cap) * 512 * 2);
            b_qsa_topk = alloc_shared(dev, size_t(cap) * 512 * 4);
            if (max_blocks > 2048u) {
                b_qsa_idx_scores = alloc_shared(dev, size_t(std::min<uint32_t>(cap, 8u)) * size_t(max_blocks) * 4);
            }
            b_qsa_splitk_o = alloc_shared(dev, 16ull * std::min<uint32_t>(cap, 8u) * 16 * 256 * 4);
            b_qsa_splitk_ml = alloc_shared(dev, 16ull * std::min<uint32_t>(cap, 8u) * 16 * 2 * 4);

            b_moe_logits = alloc_shared(dev, size_t(cap) * 256 * 4);
            b_moe_topk_ids = alloc_shared(dev, size_t(cap) * 8 * 2);
            b_moe_topk_w = alloc_shared(dev, size_t(cap) * 8 * 4);
            b_moe_sg_out = alloc_shared(dev, size_t(cap) * 4);
            b_moe_offsets = alloc_shared(dev, 257 * 4);
            b_moe_sorted_slot = alloc_shared(dev, size_t(cap) * 8 * 4);
            b_moe_sorted_w = alloc_shared(dev, size_t(cap) * 8 * 4);
            b_moe_act_gemv = alloc_shared(dev, 256 * 4);
            b_moe_act_nax = alloc_shared(dev, 256 * 4);
            b_moe_indirect = alloc_shared(dev, 12 * 4);
            b_moe_mid = alloc_shared(dev, size_t(cap) * 8 * 512 * 2);
            b_moe_slot_out = alloc_shared(dev, size_t(cap) * 8 * 2048 * 2);

            // Max dense matrix in MTP: qkv_idx_proj [9856, 2048] (and fc_hidden runs with M*4!)
            b_pf_w_bf16 = alloc_shared(dev, 9856ull * 2048 * 2);
            b_pf_x_i8 = alloc_shared(dev, size_t(cap) * 4 * 4096);
            b_pf_w_i8 = alloc_shared(dev, 9856ull * 2048);
            b_pf_s_a = alloc_shared(dev, size_t(cap) * 4 * 4);
            b_pf_s_w = alloc_shared(dev, 9856ull * 4);
        }

        if (need_logits_rows > logits_cap) {
            logits_cap = std::max<uint32_t>(need_logits_rows, cfg.max_draft_k);
            b_logits_f32 = alloc_shared(dev, size_t(logits_cap) * size_t(model_cfg.vocab_size) * 4);
            b_draft_max_vals = alloc_shared(dev, size_t(logits_cap) * 4);
            b_draft_logprobs = alloc_shared(dev, size_t(logits_cap) * 4);
        }
    }

    void encode_linear_auto(
        void* e_raw,
        void* x_buf, uint64_t x_off,
        const LoadedTensor& weight,
        void* y_bf16_buf, uint64_t y_bf16_off,
        void* y_f32_buf, uint64_t y_f32_off,
        uint32_t M,
        bool out_is_f32,
        const PrefillScratchBuffers* pf_sc
    ) const {
        if (weight.entry->dtype == DType::BF16) {
            kd->encode_bf16_linear(e_raw, x_buf, x_off, weight,
                                   y_bf16_buf, y_bf16_off, y_f32_buf, y_f32_off, M, out_is_f32);
        } else {
            kd->encode_affine8_linear(e_raw, x_buf, x_off, weight,
                                      y_bf16_buf, y_bf16_off, y_f32_buf, y_f32_off,
                                      M, out_is_f32, pf_sc, cfg.fast_i8_prefill);
        }
    }

    void encode_hc_pre(
        void* e_raw,
        const MtpHcWeights& hc,
        bool has_inject,
        uint32_t M,
        float eps
    ) const {
        kd->encode_rmsnorm(e_raw, (__bridge void*)b_h_streams, 0, hc.hc_norm,
                           (__bridge void*)b_h_norm, 0, M, 8192, 2048, eps, true);
        kd->encode_bf16_linear(e_raw, (__bridge void*)b_h_norm, 0, hc.mix_down_inject,
                               (__bridge void*)b_hc_di, 0, nullptr, 0, M, false);
        kd->encode_hc_post_down_inject(e_raw, (__bridge void*)b_hc_di, 0,
                                       (__bridge void*)b_hc_down_act, 0,
                                       has_inject ? (__bridge void*)b_hc_inj_w : nullptr, 0,
                                       M, has_inject);
        kd->encode_bf16_linear(e_raw, (__bridge void*)b_hc_down_act, 0, hc.mix_up,
                               (__bridge void*)b_hc_up, 0, nullptr, 0, M, false);
        kd->encode_hc_mix_streams(e_raw, (__bridge void*)b_hc_up, 0,
                                  (__bridge void*)b_h_norm, 0,
                                  (__bridge void*)b_x_mid, 0, M);
    }

    // Encode exact Qwen4 MTP forward steps 1..6 (and optionally 7: mixer + lm_head) for M tokens.
    // Leaves y_mtp [M, 8192] intact in `b_h_streams` for chained drafting!
    void encode_mtp_forward(
        void* e_raw,
        MtpSlotCache& slot,
        void* h_in_buf, uint64_t h_in_off,
        void* tok_ids_buf, uint64_t tok_ids_off,
        void* kv_pos_buf, uint64_t kv_pos_off,
        void* rope_3d_buf, uint64_t rope_3d_off,
        uint32_t M,
        uint32_t past_len,
        bool run_head,
        void* logits_f32_buf, uint64_t logits_f32_off
    ) const {
        const float eps = model_cfg.rms_norm_eps;
        QsaRopeConfig rope_cfg{};
        rope_cfg.rotary_dim = static_cast<uint32_t>(model_cfg.head_dim * model_cfg.partial_rotary_factor);
        rope_cfg.rope_theta = model_cfg.rope_theta;

        PrefillScratchBuffers pf_sc{
            (__bridge void*)b_pf_w_bf16,
            (__bridge void*)b_pf_x_i8,
            (__bridge void*)b_pf_w_i8,
            (__bridge void*)b_pf_s_a,
            (__bridge void*)b_pf_s_w,
        };

        QsaScratchBuffers qsa_sc{};
        qsa_sc.q_buf = (__bridge void*)b_qsa_q;
        qsa_sc.gate_buf = (__bridge void*)b_qsa_gate;
        qsa_sc.q_idx_buf = (__bridge void*)b_qsa_qidx;
        // Write raw indexer keys directly into persistent history buffer for exact rollback_to(pos)!
        qsa_sc.k_idx_raw_buf = (__bridge void*)slot.k_idx_raw_hist;
        qsa_sc.k_idx_raw_off = uint64_t(past_len) * 128ull * 2ull;
        qsa_sc.topk_blocks = (__bridge void*)b_qsa_topk;
        qsa_sc.idx_scores = (__bridge void*)b_qsa_idx_scores;
        qsa_sc.splitk_o = (__bridge void*)b_qsa_splitk_o;
        qsa_sc.splitk_ml = (__bridge void*)b_qsa_splitk_ml;
        qsa_sc.max_splits = (M <= 4u) ? 16u : 0u;

        MoeScratchBuffers moe_sc{
            (__bridge void*)b_moe_logits,
            (__bridge void*)b_moe_topk_ids,
            (__bridge void*)b_moe_topk_w,
            (__bridge void*)b_moe_sg_out,
            (__bridge void*)b_moe_offsets,
            (__bridge void*)b_moe_sorted_slot,
            (__bridge void*)b_moe_sorted_w,
            (__bridge void*)b_moe_act_gemv,
            (__bridge void*)b_moe_act_nax,
            (__bridge void*)b_moe_indirect,
            (__bridge void*)b_moe_mid,
            (__bridge void*)b_moe_slot_out,
        };

        // Step 1: emb = embed_tokens[next_token_ids] ([M, 2048] BF16)
        qd->encode_embed_tokens_bf16(e_raw, tok_ids_buf, tok_ids_off,
                                     embed_tokens, (__bridge void*)b_emb, 0, M,
                                     static_cast<uint32_t>(model_cfg.hidden_size),
                                     static_cast<uint32_t>(model_cfg.vocab_size));

        // Step 2: e = fc_embedding(pre_fc_norm_embedding(emb)) ([M, 2048] BF16)
        kd->encode_rmsnorm(e_raw, (__bridge void*)b_emb, 0, pre_fc_norm_embedding,
                           (__bridge void*)b_emb_norm, 0, M, 2048, 2048, eps, true);
        encode_linear_auto(e_raw, (__bridge void*)b_emb_norm, 0, fc_embedding,
                           (__bridge void*)b_e, 0, nullptr, 0, M, false, &pf_sc);

        // Step 3: h_n = pre_fc_norm_hidden(h_last_4stream) ([M, 8192], group_size=8192 — all 4 streams as ONE row!)
        kd->encode_rmsnorm(e_raw, h_in_buf, h_in_off, pre_fc_norm_hidden,
                           (__bridge void*)b_h_norm, 0, M, 8192, 8192, eps, true);

        // Step 4: Reshape h_n [M, 8192] -> [M * 4, 2048], run hs = fc_hidden(h_n) ([M * 4, 2048])
        encode_linear_auto(e_raw, (__bridge void*)b_h_norm, 0, fc_hidden,
                           (__bridge void*)b_hs, 0, nullptr, 0, M * 4u, false, &pf_sc);

        // Step 5: Fuse x_mtp[m, s, d] = e[m, d] + hs[m * 4 + s, d] ([M, 8192]) into b_h_streams
        md->encode_mtp_broadcast_add_hc4(e_raw, (__bridge void*)b_e, 0,
                                         (__bridge void*)b_hs, 0,
                                         (__bridge void*)b_h_streams, 0, M, 2048, 4);

        // Step 6: mtp.layers.0 (Attn HC -> QSA -> Residual -> MLP HC -> Shared+Routed MoE -> Residual)
        const auto qsa_view = slot.view();
        encode_hc_pre(e_raw, attn_hc, true, M, eps);
        encode_linear_auto(e_raw, (__bridge void*)b_x_mid, 0, qkv_idx_proj,
                           (__bridge void*)b_qkv_idx, 0, nullptr, 0, M, false, &pf_sc);
        qd->encode_qsa_prep_qkv_rope(e_raw, (__bridge void*)b_qkv_idx, 0,
                                     q_norm, k_norm, q_idx_norm,
                                     kv_pos_buf, kv_pos_off, rope_3d_buf, rope_3d_off,
                                     qsa_view, qsa_sc, M, rope_cfg, eps);
        qd->encode_qsa_indexer_compress_and_score(e_raw, k_idx_norm, rope_3d_buf, rope_3d_off,
                                                  qsa_view, qsa_sc, M, past_len,
                                                  rope_cfg, eps);
        qd->encode_qsa_attn_bf16_gated(e_raw, kv_pos_buf, kv_pos_off,
                                       qsa_view, qsa_sc, (__bridge void*)b_attn_out, 0,
                                       M, past_len + M, true);
        encode_linear_auto(e_raw, (__bridge void*)b_attn_out, 0, o_proj,
                           (__bridge void*)b_blk_out, 0, nullptr, 0, M, false, &pf_sc);
        kd->encode_hc_inject_residual(e_raw, (__bridge void*)b_h_streams, 0,
                                      (__bridge void*)b_blk_out, 0,
                                      (__bridge void*)b_hc_inj_w, 0, M);

        encode_hc_pre(e_raw, mlp_hc, true, M, eps);
        encode_linear_auto(e_raw, (__bridge void*)b_x_mid, 0, shared_gate_up,
                           (__bridge void*)b_sh_gu, 0, nullptr, 0, M, false, &pf_sc);
        kd->encode_swiglu_split(e_raw, (__bridge void*)b_sh_gu, 0,
                                (__bridge void*)b_sh_mid, 0, M, 512);
        encode_linear_auto(e_raw, (__bridge void*)b_sh_mid, 0, shared_down,
                           (__bridge void*)b_sh_out, 0, nullptr, 0, M, false, &pf_sc);
        kd->encode_moe_block(e_raw, (__bridge void*)b_x_mid, 0,
                             moe_gate, moe_shared_gate,
                             moe_experts_gu, moe_experts_dn,
                             (__bridge void*)b_sh_out, 0,
                             (__bridge void*)b_blk_out, 0,
                             moe_sc, M, 2048, 512, 256, 8);
        kd->encode_hc_inject_residual(e_raw, (__bridge void*)b_h_streams, 0,
                                      (__bridge void*)b_blk_out, 0,
                                      (__bridge void*)b_hc_inj_w, 0, M);
        // NOTE: b_h_streams now holds y_mtp [M, 8192]!

        // Step 7: mtp.hyper_connection_mixer(y_mtp) -> out [M, 2048] -> lm_head(out) -> logits [M, vocab]
        if (run_head) {
            encode_hc_pre(e_raw, final_mixer, false, M, eps);
            // Note: do NOT pass pf_sc to lm_head (248320*2048 would exceed b_pf_w_bf16); M<=32 uses GEMV/NAX directly.
            for (uint32_t m0 = 0; m0 < M; m0 += 32u) {
                const uint32_t mc = std::min<uint32_t>(32u, M - m0);
                const uint64_t x_off = uint64_t(m0) * 2048ull * 2ull;
                const uint64_t y_off = logits_f32_off + uint64_t(m0) * uint64_t(model_cfg.vocab_size) * 4ull;
                encode_linear_auto(e_raw, (__bridge void*)b_x_mid, x_off, lm_head,
                                   nullptr, 0, logits_f32_buf, y_off, mc, true, nullptr);
            }
        }
    }

    void rollback_slot_to(MtpSlotCache& slot, uint32_t pos) {
        if (pos > cfg.max_seq_len) {
            throw std::out_of_range("Mtp3Drafter::rollback_to pos exceeds max_seq_len");
        }
        if (pos == 0u) {
            slot.cur_seq_len = 0u;
            std::memset([slot.idx_tail_k contents], 0, [slot.idx_tail_k length]);
            std::memset([slot.idx_tail_pos contents], 0, [slot.idx_tail_pos length]);
            return;
        }
        if (pos > slot.cur_seq_len) {
            // Forward jump (synthetic caller without prior prefill): zero tail safely
            slot.cur_seq_len = pos;
            std::memset([slot.idx_tail_k contents], 0, [slot.idx_tail_k length]);
            std::memset([slot.idx_tail_pos contents], 0, [slot.idx_tail_pos length]);
            return;
        }

        // Exact QSA indexer tail reconstruction for any pos in [0, cur_seq_len]:
        //   - idx_k_comp[0 .. pos/4 - 1] and k_cache/v_cache[0 .. pos - 1] are already intact!
        //   - idx_tail_k[0 .. tail_len - 1] and idx_tail_pos[0 .. tail_len - 1] are restored
        //     from k_idx_raw_hist and rope_pos_hist!
        const uint32_t cr = static_cast<uint32_t>(model_cfg.indexer_compress_ratio);
        const uint32_t idx_dim = static_cast<uint32_t>(model_cfg.indexer_head_dim);
        const uint32_t tail_base = (pos / cr) * cr;
        const uint32_t tail_len = pos - tail_base;

        std::memset([slot.idx_tail_k contents], 0, [slot.idx_tail_k length]);
        std::memset([slot.idx_tail_pos contents], 0, [slot.idx_tail_pos length]);

        if (tail_len > 0u) {
            const uint8_t* src_k = static_cast<const uint8_t*>([slot.k_idx_raw_hist contents]);
            uint8_t* dst_k = static_cast<uint8_t*>([slot.idx_tail_k contents]);
            std::memcpy(dst_k, src_k + size_t(tail_base) * size_t(idx_dim) * 2u,
                        size_t(tail_len) * size_t(idx_dim) * 2u);

            int32_t* dst_p = static_cast<int32_t*>([slot.idx_tail_pos contents]);
            for (uint32_t s = 0u; s < tail_len; ++s) {
                const size_t p_idx = size_t(tail_base + s) * 3u;
                dst_p[s * 3u + 0u] = slot.rope_pos_hist[p_idx + 0u];
                dst_p[s * 3u + 1u] = slot.rope_pos_hist[p_idx + 1u];
                dst_p[s * 3u + 2u] = slot.rope_pos_hist[p_idx + 2u];
            }
        }
        slot.cur_seq_len = pos;
    }

    void record_rope_positions(MtpSlotCache& slot, uint32_t past_len, uint32_t M, const int32_t* rope_pos_3d) {
        for (uint32_t m = 0; m < M; ++m) {
            const size_t idx = size_t(past_len + m) * 3u;
            if (rope_pos_3d) {
                slot.rope_pos_hist[idx + 0u] = rope_pos_3d[m];
                slot.rope_pos_hist[idx + 1u] = rope_pos_3d[M + m];
                slot.rope_pos_hist[idx + 2u] = rope_pos_3d[2u * M + m];
            } else {
                const int32_t p = static_cast<int32_t>(past_len + m);
                slot.rope_pos_hist[idx + 0u] = p;
                slot.rope_pos_hist[idx + 1u] = p;
                slot.rope_pos_hist[idx + 2u] = p;
            }
        }
    }
};

// ============================================================================
// Mtp3Drafter Public Methods
// ============================================================================

Mtp3Drafter::Mtp3Drafter() : impl_(std::make_unique<Impl>()) {}
Mtp3Drafter::~Mtp3Drafter() = default;

bool Mtp3Drafter::has_mtp_weights(const HmqManifest& manifest) noexcept {
    return manifest.find("mtp.pre_fc_norm_embedding.weight") != nullptr &&
           manifest.find("mtp.pre_fc_norm_hidden.weight") != nullptr &&
           manifest.find("mtp.fc_embedding.weight") != nullptr &&
           manifest.find("mtp.fc_hidden.weight") != nullptr &&
           manifest.find("mtp.layers.0.self_attn.qkv_idx_proj.weight") != nullptr &&
           manifest.find("mtp.hyper_connection_mixer.hc_norm.weight") != nullptr;
}

void Mtp3Drafter::init(const MetalContext& ctx, const HmqModelLoader& loader, Mtp3Config cfg) {
    impl_->ctx = &ctx;
    impl_->cfg = cfg;
    impl_->cfg.max_slots = std::max<uint32_t>(1u, cfg.max_slots);
    impl_->cfg.max_draft_k = std::max<uint32_t>(1u, cfg.max_draft_k);
    impl_->cfg.prefill_chunk = std::max<uint32_t>(1u, cfg.prefill_chunk);
    impl_->model_cfg = loader.manifest().config;

    impl_->kd = std::make_unique<KernelDispatcher>(ctx);
    impl_->qd = std::make_unique<QsaPleDispatcher>(ctx);
    impl_->md = std::make_unique<MtpBatchDispatcher>(ctx);

    // Bind shared embed_tokens + lm_head
    impl_->embed_tokens = loader.get_tensor("model.language_model.embed_tokens.weight");
    impl_->lm_head = loader.get_tensor("lm_head.weight");

    // Bind MTP pre-FC norms & projections
    impl_->pre_fc_norm_embedding = loader.get_tensor("mtp.pre_fc_norm_embedding.weight");
    impl_->pre_fc_norm_hidden = loader.get_tensor("mtp.pre_fc_norm_hidden.weight");
    impl_->fc_embedding = loader.get_tensor("mtp.fc_embedding.weight");
    impl_->fc_hidden = loader.get_tensor("mtp.fc_hidden.weight");

    // Bind mtp.layers.0 (full QSA + MoE layer)
    const std::string p = "mtp.layers.0.";
    impl_->attn_hc.hc_norm = loader.get_tensor(p + "attn_hyper_connection.hc_norm.weight");
    impl_->attn_hc.mix_down_inject = loader.get_tensor(p + "attn_hyper_connection.input_mix_down_inject.weight");
    impl_->attn_hc.mix_up = loader.get_tensor(p + "attn_hyper_connection.input_mix_weight_up.weight");

    impl_->qkv_idx_proj = loader.get_tensor(p + "self_attn.qkv_idx_proj.weight");
    impl_->q_norm = loader.get_tensor(p + "self_attn.q_norm.weight");
    impl_->k_norm = loader.get_tensor(p + "self_attn.k_norm.weight");
    impl_->q_idx_norm = loader.get_tensor(p + "self_attn.indexer.q_layernorm.weight");
    impl_->k_idx_norm = loader.get_tensor(p + "self_attn.indexer.k_layernorm.weight");
    impl_->o_proj = loader.get_tensor(p + "self_attn.o_proj.weight");

    impl_->mlp_hc.hc_norm = loader.get_tensor(p + "mlp_hyper_connection.hc_norm.weight");
    impl_->mlp_hc.mix_down_inject = loader.get_tensor(p + "mlp_hyper_connection.input_mix_down_inject.weight");
    impl_->mlp_hc.mix_up = loader.get_tensor(p + "mlp_hyper_connection.input_mix_weight_up.weight");

    impl_->shared_gate_up = loader.get_tensor(p + "mlp.shared_expert.gate_up_proj.weight");
    impl_->shared_down = loader.get_tensor(p + "mlp.shared_expert.down_proj.weight");
    impl_->moe_gate = loader.get_tensor(p + "mlp.gate.weight");
    impl_->moe_shared_gate = loader.get_tensor(p + "mlp.shared_expert_gate.weight");
    impl_->moe_experts_gu = loader.get_tensor(p + "mlp.experts.gate_up_proj");
    impl_->moe_experts_dn = loader.get_tensor(p + "mlp.experts.down_proj");

    // Bind mtp.hyper_connection_mixer
    impl_->final_mixer.hc_norm = loader.get_tensor("mtp.hyper_connection_mixer.hc_norm.weight");
    impl_->final_mixer.mix_down_inject = loader.get_tensor("mtp.hyper_connection_mixer.input_mix_weight_down.weight");
    impl_->final_mixer.mix_up = loader.get_tensor("mtp.hyper_connection_mixer.input_mix_weight_up.weight");

    // Allocate per-slot QSA KV caches
    id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx.mtl_device_raw();
    const uint32_t max_seq = impl_->cfg.max_seq_len;
    const uint32_t max_blocks = (max_seq + 3u) / 4u;

    impl_->slots.resize(impl_->cfg.max_slots);
    for (auto& sl : impl_->slots) {
        sl.k_cache = alloc_shared(dev, uint64_t(max_seq) * 2 * 256 * 2);
        sl.v_cache = alloc_shared(dev, uint64_t(max_seq) * 2 * 256 * 2);
        sl.idx_k_comp = alloc_shared(dev, uint64_t(max_blocks) * 128 * 2);
        sl.idx_tail_k = alloc_shared(dev, 4 * 128 * 2);
        sl.idx_tail_pos = alloc_shared(dev, 4 * 3 * 4);
        sl.k_idx_raw_hist = alloc_shared(dev, uint64_t(max_seq) * 128 * 2);
        sl.rope_pos_hist.assign(size_t(max_seq) * 3u, 0);
        sl.cur_seq_len = 0u;
    }

    impl_->ensure_scratch(std::min<uint32_t>(impl_->cfg.prefill_chunk, 64u), impl_->cfg.max_draft_k);
    impl_->initialized = true;
    for (uint32_t s = 0; s < impl_->cfg.max_slots; ++s) {
        reset(s);
    }
}

bool Mtp3Drafter::is_initialized() const noexcept { return impl_->initialized; }
const Mtp3Config& Mtp3Drafter::config() const noexcept { return impl_->cfg; }
uint32_t Mtp3Drafter::vocab_size() const noexcept { return static_cast<uint32_t>(impl_->model_cfg.vocab_size); }

void Mtp3Drafter::reset(uint32_t slot_id) {
    impl_->check_slot(slot_id);
    auto& sl = impl_->slots[slot_id];
    sl.cur_seq_len = 0u;
    std::memset([sl.k_cache contents], 0, [sl.k_cache length]);
    std::memset([sl.v_cache contents], 0, [sl.v_cache length]);
    std::memset([sl.idx_k_comp contents], 0, [sl.idx_k_comp length]);
    std::memset([sl.idx_tail_k contents], 0, [sl.idx_tail_k length]);
    std::memset([sl.idx_tail_pos contents], 0, [sl.idx_tail_pos length]);
    std::memset([sl.k_idx_raw_hist contents], 0, [sl.k_idx_raw_hist length]);
    std::fill(sl.rope_pos_hist.begin(), sl.rope_pos_hist.end(), 0);
}

void Mtp3Drafter::rollback_to(uint32_t pos, uint32_t slot_id) {
    impl_->check_slot(slot_id);
    impl_->rollback_slot_to(impl_->slots[slot_id], pos);
}

uint32_t Mtp3Drafter::seq_len(uint32_t slot_id) const noexcept {
    if (!impl_->initialized || slot_id >= impl_->slots.size()) return 0u;
    return impl_->slots[slot_id].cur_seq_len;
}

void Mtp3Drafter::prefill_mtp(
    const bf16_t* h_streams_4,
    const int32_t* next_tokens,
    uint32_t M,
    uint32_t past_len,
    uint32_t slot_id,
    const int32_t* rope_pos_3d
) {
    if (M == 0u) return;
    impl_->check_slot(slot_id);
    if (past_len + M > impl_->cfg.max_seq_len) {
        throw std::runtime_error("Mtp3Drafter::prefill_mtp exceeds max_seq_len");
    }

    auto& sl = impl_->slots[slot_id];
    if (past_len != sl.cur_seq_len) {
        impl_->rollback_slot_to(sl, past_len);
    }

    const uint32_t chunk = impl_->cfg.prefill_chunk;
    impl_->ensure_scratch(std::min(M, chunk), 1u);

    for (uint32_t off = 0; off < M; off += chunk) {
        const uint32_t c = std::min(chunk, M - off);
        std::memcpy([impl_->b_h_in contents], h_streams_4 + size_t(off) * 8192u, size_t(c) * 8192u * sizeof(bf16_t));
        const int32_t* chunk_r3d = rope_pos_3d ? (rope_pos_3d + size_t(off) * 3u) : nullptr;
        prefill_mtp_gpu((__bridge void*)impl_->b_h_in, 0, next_tokens + off, c, past_len + off, slot_id, chunk_r3d);
    }
}

void Mtp3Drafter::prefill_mtp_gpu(
    void* h_streams_buf,
    uint64_t h_streams_off,
    const int32_t* next_tokens,
    uint32_t M,
    uint32_t past_len,
    uint32_t slot_id,
    const int32_t* rope_pos_3d
) {
    if (M == 0u) return;
    impl_->check_slot(slot_id);
    if (past_len + M > impl_->cfg.max_seq_len) {
        throw std::runtime_error("Mtp3Drafter::prefill_mtp_gpu exceeds max_seq_len");
    }

    auto& sl = impl_->slots[slot_id];
    if (past_len != sl.cur_seq_len) {
        impl_->rollback_slot_to(sl, past_len);
    }

    const uint32_t chunk = impl_->cfg.prefill_chunk;
    for (uint32_t off = 0; off < M; off += chunk) {
        const uint32_t c = std::min(chunk, M - off);
        const uint32_t cur_past = past_len + off;
        impl_->ensure_scratch(c, 1u);

        std::memcpy([impl_->b_tok_ids contents], next_tokens + off, size_t(c) * 4u);
        int32_t* kvp = static_cast<int32_t*>([impl_->b_kv_pos contents]);
        for (uint32_t i = 0; i < c; ++i) kvp[i] = static_cast<int32_t>(cur_past + i);

        void* r3d_buf = nullptr;
        if (rope_pos_3d) {
            std::memcpy([impl_->b_rope_3d contents], rope_pos_3d + size_t(off) * 3u, size_t(c) * 3u * 4u);
            r3d_buf = (__bridge void*)impl_->b_rope_3d;
        }
        impl_->record_rope_positions(sl, cur_past, c, rope_pos_3d ? (rope_pos_3d + size_t(off) * 3u) : nullptr);

        @autoreleasepool {
            id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)impl_->ctx->mtl_queue_raw();
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            impl_->encode_mtp_forward(
                (__bridge void*)enc, sl,
                h_streams_buf, h_streams_off + uint64_t(off) * 8192ull * 2ull,
                (__bridge void*)impl_->b_tok_ids, 0,
                (__bridge void*)impl_->b_kv_pos, 0,
                r3d_buf, 0,
                c, cur_past,
                /*run_head=*/false,
                nullptr, 0
            );

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if ([cb status] != MTLCommandBufferStatusCompleted) {
                NSError* err = [cb error];
                std::string msg = err ? [[err localizedDescription] UTF8String] : "command buffer failed";
                throw std::runtime_error("Mtp3Drafter prefill_mtp failed: " + msg);
            }
        }
        sl.cur_seq_len = cur_past + c;
    }
}

MtpDraftResult Mtp3Drafter::draft_k(
    const bf16_t* h_last_4stream,
    int32_t committed_token,
    uint32_t pos,
    uint32_t K,
    bool return_logits,
    const SamplingParams* sampling,
    std::mt19937_64* rng,
    const std::unordered_map<int32_t, int32_t>* seen_counts,
    uint32_t slot_id
) {
    impl_->check_slot(slot_id);
    if (K == 0u) {
        MtpDraftResult empty{};
        empty.start_pos = pos;
        empty.end_pos = pos;
        return empty;
    }
    impl_->ensure_scratch(1u, K);
    std::memcpy([impl_->b_h_in contents], h_last_4stream, 8192u * sizeof(bf16_t));
    return draft_k_gpu((__bridge void*)impl_->b_h_in, 0, committed_token, pos, K,
                       return_logits, sampling, rng, seen_counts, slot_id);
}

MtpDraftResult Mtp3Drafter::draft_k_gpu(
    void* h_last_buf,
    uint64_t h_last_off,
    int32_t committed_token,
    uint32_t pos,
    uint32_t K,
    bool return_logits,
    const SamplingParams* sampling,
    std::mt19937_64* rng,
    const std::unordered_map<int32_t, int32_t>* seen_counts,
    uint32_t slot_id
) {
    impl_->check_slot(slot_id);
    MtpDraftResult res{};
    res.start_pos = pos;
    res.end_pos = pos;
    if (K == 0u) return res;

    if (pos + K > impl_->cfg.max_seq_len) {
        throw std::runtime_error("Mtp3Drafter::draft_k exceeds max_seq_len");
    }

    auto& sl = impl_->slots[slot_id];
    if (pos != sl.cur_seq_len) {
        impl_->rollback_slot_to(sl, pos);
    }

    impl_->ensure_scratch(1u, K);
    const size_t vocab = static_cast<size_t>(impl_->model_cfg.vocab_size);
    const bool has_penalties = (sampling != nullptr &&
                                (sampling->presence_penalty != 0.0f || sampling->repetition_penalty != 1.0f));
    const bool use_fused_gpu_greedy = (sampling == nullptr ||
                                       (sampling->temperature <= 0.0f && !has_penalties));

    const auto t0 = std::chrono::steady_clock::now();

    if (use_fused_gpu_greedy) {
        // ULTRA-FAST PATH: Encode ALL K chained MTP steps + GPU argmax + exact GPU logprob
        // into ONE SINGLE Metal command buffer (ZERO intermediate CPU-GPU syncs!).
        int32_t* tok_ids = static_cast<int32_t*>([impl_->b_tok_ids contents]);
        tok_ids[0] = committed_token;
        int32_t* kvp = static_cast<int32_t*>([impl_->b_kv_pos contents]);
        for (uint32_t k = 0; k < K; ++k) {
            kvp[k] = static_cast<int32_t>(pos + k);
        }
        impl_->record_rope_positions(sl, pos, K, nullptr);

        @autoreleasepool {
            id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)impl_->ctx->mtl_queue_raw();
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            void* e_raw = (__bridge void*)enc;

            for (uint32_t k = 0; k < K; ++k) {
                void* step_h_buf = (k == 0u) ? h_last_buf : (__bridge void*)impl_->b_h_streams;
                const uint64_t step_h_off = (k == 0u) ? h_last_off : 0ull;
                // Reuse row 0 of b_logits_f32 when full logits are not requested to keep it hot in L2/SLC
                const uint64_t logits_off = return_logits ? (uint64_t(k) * uint64_t(vocab) * 4ull) : 0ull;

                impl_->encode_mtp_forward(
                    e_raw, sl,
                    step_h_buf, step_h_off,
                    (__bridge void*)impl_->b_tok_ids, uint64_t(k) * 4ull,
                    (__bridge void*)impl_->b_kv_pos, uint64_t(k) * 4ull,
                    nullptr, 0,
                    1u, pos + k,
                    /*run_head=*/true,
                    (__bridge void*)impl_->b_logits_f32, logits_off
                );

                // Argmax directly into b_tok_ids[k + 1] so step k + 1 reads it with zero CPU sync!
                impl_->qd->encode_argmax_f32(
                    e_raw,
                    (__bridge void*)impl_->b_logits_f32, logits_off,
                    (__bridge void*)impl_->b_tok_ids, uint64_t(k + 1u) * 4ull,
                    (__bridge void*)impl_->b_draft_max_vals, uint64_t(k) * 4ull,
                    1u, static_cast<uint32_t>(vocab)
                );

                // Compute exact log_softmax(logits)[draft_tok[k]] immediately while logits are hot in L2/SLC
                impl_->md->encode_selected_logprob_f32(
                    e_raw,
                    (__bridge void*)impl_->b_logits_f32, logits_off,
                    (__bridge void*)impl_->b_tok_ids, uint64_t(k + 1u) * 4ull,
                    (__bridge void*)impl_->b_draft_max_vals, uint64_t(k) * 4ull,
                    (__bridge void*)impl_->b_draft_logprobs, uint64_t(k) * 4ull,
                    1u, static_cast<uint32_t>(vocab)
                );
            }

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if ([cb status] != MTLCommandBufferStatusCompleted) {
                NSError* err = [cb error];
                std::string msg = err ? [[err localizedDescription] UTF8String] : "command buffer failed";
                throw std::runtime_error("Mtp3Drafter draft_k (fused greedy) failed: " + msg);
            }
        }

        sl.cur_seq_len = pos + K;
        res.end_pos = pos + K;
        res.draft_tokens.resize(K);
        res.draft_logprobs.resize(K);
        const int32_t* out_ids = static_cast<const int32_t*>([impl_->b_tok_ids contents]);
        const float* out_lp = static_cast<const float*>([impl_->b_draft_logprobs contents]);
        for (uint32_t k = 0; k < K; ++k) {
            res.draft_tokens[k] = out_ids[k + 1u];
            res.draft_logprobs[k] = out_lp[k];
        }
        if (return_logits) {
            res.draft_logits.resize(size_t(K) * vocab);
            std::memcpy(res.draft_logits.data(), [impl_->b_logits_f32 contents], size_t(K) * vocab * 4u);
        }
    } else {
        // Stochastic (or penalized greedy) path: sample each draft token from the exact filtered
        // distribution so verify_speculative() achieves 100% lossless target distribution parity!
        std::mt19937_64 local_rng(sampling->seed);
        std::mt19937_64& active_rng = rng ? *rng : local_rng;
        std::unordered_map<int32_t, int32_t> local_seen;
        if (seen_counts) local_seen = *seen_counts;

        res.draft_tokens.reserve(K);
        res.draft_logprobs.reserve(K);
        if (return_logits) res.draft_logits.resize(size_t(K) * vocab);

        int32_t cur_tok = committed_token;
        for (uint32_t k = 0; k < K; ++k) {
            int32_t* tok_ids = static_cast<int32_t*>([impl_->b_tok_ids contents]);
            tok_ids[0] = cur_tok;
            int32_t* kvp = static_cast<int32_t*>([impl_->b_kv_pos contents]);
            kvp[0] = static_cast<int32_t>(pos + k);
            impl_->record_rope_positions(sl, pos + k, 1u, nullptr);

            void* step_h_buf = (k == 0u) ? h_last_buf : (__bridge void*)impl_->b_h_streams;
            const uint64_t step_h_off = (k == 0u) ? h_last_off : 0ull;

            @autoreleasepool {
                id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)impl_->ctx->mtl_queue_raw();
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

                impl_->encode_mtp_forward(
                    (__bridge void*)enc, sl,
                    step_h_buf, step_h_off,
                    (__bridge void*)impl_->b_tok_ids, 0,
                    (__bridge void*)impl_->b_kv_pos, 0,
                    nullptr, 0,
                    1u, pos + k,
                    /*run_head=*/true,
                    (__bridge void*)impl_->b_logits_f32, 0
                );

                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if ([cb status] != MTLCommandBufferStatusCompleted) {
                    NSError* err = [cb error];
                    std::string msg = err ? [[err localizedDescription] UTF8String] : "command buffer failed";
                    throw std::runtime_error("Mtp3Drafter draft_k (stochastic) failed: " + msg);
                }
            }

            const float* row = static_cast<const float*>([impl_->b_logits_f32 contents]);
            if (return_logits) {
                std::memcpy(res.draft_logits.data() + size_t(k) * vocab, row, vocab * 4u);
            }

            int32_t sampled = 0;
            float lp = 0.0f;
            if (sampling->temperature <= 0.0f) {
                sampled = detail::greedy_argmax_penalized(row, vocab, *sampling, &local_seen);
                // Compute exact logprob of selected token
                float max_v = row[0];
                for (size_t v = 1; v < vocab; ++v) max_v = std::max(max_v, row[v]);
                double z = 0.0;
                for (size_t v = 0; v < vocab; ++v) z += std::exp(double(row[v] - max_v));
                lp = static_cast<float>(double(row[sampled] - max_v) - std::log(std::max(z, 1e-30)));
            } else {
                auto q_dist = detail::build_filtered_distribution(row, vocab, *sampling, &local_seen);
                sampled = q_dist.sample(active_rng);
                const double p_s = q_dist.prob_of(sampled);
                lp = static_cast<float>(std::log(std::max(p_s, 1e-30)));
            }

            res.draft_tokens.push_back(sampled);
            res.draft_logprobs.push_back(lp);
            ++local_seen[sampled];
            cur_tok = sampled;
            sl.cur_seq_len = pos + k + 1u;
        }
        res.end_pos = pos + K;
    }

    const auto t1 = std::chrono::steady_clock::now();
    res.draft_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return res;
}

} // namespace hm
