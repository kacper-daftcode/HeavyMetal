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

struct GdnRollbackBatchArgs {
    uint32_t num_slots;
    uint32_t u4_per_slot;
    uint32_t hist_per_slot;
    uint32_t _pad;
};
static_assert(sizeof(GdnRollbackBatchArgs) == 16);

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

inline id<MTLBuffer> alloc_shared(id<MTLDevice> dev, size_t nbytes) {
    id<MTLBuffer> b = [dev newBufferWithLength:std::max<size_t>(nbytes, 64)
                                       options:MTLResourceStorageModeShared];
    if (!b) {
        throw std::runtime_error("Mtp3 Metal buffer allocation failed (" + std::to_string(nbytes) + " bytes)");
    }
    return b;
}

inline id<MTLBuffer> alloc_private(id<MTLDevice> dev, size_t nbytes) {
    id<MTLBuffer> b = [dev newBufferWithLength:std::max<size_t>(nbytes, 64)
                                       options:MTLResourceStorageModePrivate];
    if (!b) {
        throw std::runtime_error("Mtp3 Metal private buffer allocation failed (" + std::to_string(nbytes) + " bytes)");
    }
    return b;
}

struct MtpHcWeights {
    LoadedTensor hc_norm;
    LoadedTensor mix_down_inject; // [260, 8192] or [256, 8192] for final mixer
    LoadedTensor mix_up;          // [8192, 256]

    // On-the-fly Private Affine8 (g=64) quantized weights for fast M<=8 drafting
    id<MTLBuffer> mix_down_inject_q = nil;
    id<MTLBuffer> mix_down_inject_sb = nil;
    QuantizedAffine8Matrix mix_down_inject_a8{};

    id<MTLBuffer> mix_up_q = nil;
    id<MTLBuffer> mix_up_sb = nil;
    QuantizedAffine8Matrix mix_up_a8{};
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
// MtpBatchDispatcher (Eagerly Cached PSOs — Zero pipe_mtx Locks / Allocs!)
// ============================================================================

MtpBatchDispatcher::MtpBatchDispatcher(const MetalContext& ctx)
    : ctx_(ctx),
      pso_mtp_broadcast_add_hc4_(ctx.mtl_pipeline_raw("hm_mtp_broadcast_add_hc4")),
      pso_gdn_conv1d_silu_batched_(ctx.mtl_pipeline_raw("hm_gdn_conv1d_silu_batched")),
      pso_gdn_delta_recurrent_batched_(ctx.mtl_pipeline_raw("hm_gdn_delta_recurrent_batched")),
      pso_gdn_rmsnorm_gated_(ctx.mtl_pipeline_raw("hm_gdn_rmsnorm_gated")),
      pso_gdn_state_snapshot_copy_(ctx.mtl_pipeline_raw("hm_gdn_state_snapshot_copy")),
      pso_gdn_state_rollback_batch_(ctx.mtl_pipeline_raw("hm_gdn_state_rollback_batch")),
      pso_selected_logprob_f32_(ctx.mtl_pipeline_raw("hm_selected_logprob_f32")) {}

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
    const bool vec8_ok = ((hidden & 7u) == 0u) && (((e_off | hs_off | x_mtp_off) & 15ull) == 0ull);
    const uint32_t grid_x = (hidden + 7u) >> 3u;
    MtpBroadcastAddArgs args{M, hidden, hc_count, vec8_ok ? 0u : 1u};

    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)pso_mtp_broadcast_add_hc4_];
    [enc setBuffer:(__bridge id<MTLBuffer>)e_buf offset:e_off atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)hs_buf offset:hs_off atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)x_mtp_buf offset:x_mtp_off atIndex:2];
    [enc setBytes:&args length:sizeof(args) atIndex:3];
    [enc dispatchThreads:MTLSizeMake(grid_x, M, 1)
        threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>(grid_x, 128u), 1, 1)];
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

    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)pso_gdn_conv1d_silu_batched_];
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

    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)pso_gdn_delta_recurrent_batched_];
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

    // Concurrent-safe barrier: delta recurrence reads qkv_conv_scratch written by conv1d_silu.
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_encoder_raw;
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    encode_gdn_delta_recurrent_batched(
        mtl_encoder_raw, qkv_conv_scratch, qkv_conv_off, ab_buf, ab_off,
        a_log, dt_bias, s_state_pool_buf, s_state_pool_off,
        core_out_scratch, core_out_off,
        slot_ids_buf, slot_ids_off, slot_offsets_buf, slot_offsets_off,
        num_slots, NK, NV, HD, CONV_DIM, 64u, NV * HD * HD, eps
    );

    // Concurrent-safe barrier: rmsnorm_gated reads core_out_scratch written by delta recurrence.
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    // Token-wise RMSNormGated across all packed M = total_tokens rows (Engine 3)
    GdnNormGateArgs nga{total_tokens, NV, HD, QKVZ_DIM, CONV_DIM, eps, 0u, 0u};
    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)pso_gdn_rmsnorm_gated_];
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
    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)pso_gdn_state_snapshot_copy_];
    [enc setBuffer:(__bridge id<MTLBuffer>)src_buf offset:src_off atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)dst_buf offset:dst_off atIndex:1];
    [enc setBytes:&args length:sizeof(args) atIndex:2];
    [enc dispatchThreads:MTLSizeMake(num_u4, num_layers, 1)
        threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>(num_u4, 256u), 1, 1)];
}

void MtpBatchDispatcher::encode_gdn_state_rollback_batch(
    void* mtl_encoder_raw,
    void* src_hist_buf, uint64_t src_hist_off,
    void* dst_state_buf, uint64_t dst_state_off,
    void* slot_ids_buf, uint64_t slot_ids_off,
    void* accepted_counts_buf, uint64_t accepted_counts_off,
    uint32_t num_slots,
    uint32_t bytes_per_slot,
    uint32_t hist_per_slot
) const {
    if (num_slots == 0u || bytes_per_slot == 0u || hist_per_slot == 0u) return;
    if ((bytes_per_slot & 15u) != 0u) {
        throw std::invalid_argument("encode_gdn_state_rollback_batch requires 16-byte aligned bytes_per_slot");
    }

    const uint32_t u4_per_slot = bytes_per_slot >> 4u;
    GdnRollbackBatchArgs args{num_slots, u4_per_slot, hist_per_slot, 0u};

    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_encoder_raw;
    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)pso_gdn_state_rollback_batch_];
    [enc setBuffer:(__bridge id<MTLBuffer>)src_hist_buf offset:src_hist_off atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)dst_state_buf offset:dst_state_off atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)slot_ids_buf offset:slot_ids_off atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)accepted_counts_buf offset:accepted_counts_off atIndex:3];
    [enc setBytes:&args length:sizeof(args) atIndex:4];
    [enc dispatchThreads:MTLSizeMake(u4_per_slot, num_slots, 1)
        threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>(u4_per_slot, 256u), 1, 1)];
}

void MtpBatchDispatcher::encode_selected_logprob_f32(
    void* mtl_encoder_raw,
    void* logits_f32_buf, uint64_t logits_f32_off,
    void* selected_ids_buf, uint64_t selected_ids_off,
    void* max_vals_buf, uint64_t max_vals_off,
    void* out_logprobs_buf, uint64_t out_logprobs_off,
    uint32_t K,
    uint32_t vocab_size,
    bool use_max_as_selected
) const {
    if (K == 0u || vocab_size == 0u) return;
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_encoder_raw;
    SelectedLogprobArgs args{K, vocab_size, use_max_as_selected ? 1u : 0u, 0u};

    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)pso_selected_logprob_f32_];
    [enc setBuffer:(__bridge id<MTLBuffer>)logits_f32_buf offset:logits_f32_off atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)(selected_ids_buf ? selected_ids_buf : out_logprobs_buf)
            offset:(selected_ids_buf ? selected_ids_off : 0) atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)max_vals_buf offset:max_vals_off atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)out_logprobs_buf offset:out_logprobs_off atIndex:3];
    [enc setBytes:&args length:sizeof(args) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(K, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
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
    // On-the-fly Private Affine4 (g=64) draft lm_head (0 target KL loss, ~2x-5x less DRAM!)
    id<MTLBuffer> b_lm_head_q4 = nil;
    id<MTLBuffer> b_lm_head_sb4 = nil;
    QuantizedAffine4Matrix lm_head_a4{};
    // Optional Core + Prompt-Unique dynamic vocab shortlist (0 target KL loss via exact trunk verify!)
    bool has_shortlist = false;
    uint32_t core_vocab_size = 0;
    uint32_t lite_core_vocab_size = 0;
    uint32_t max_extra_vocab = 4096;
    std::vector<int32_t> core_vocab_ids;
    std::vector<uint8_t> core_vocab_mask;
    std::vector<uint8_t> lite_core_vocab_mask;
    id<MTLBuffer> b_shortlist_ids = nil;      // Shared [core_vocab_size + max_extra_vocab] int32
    id<MTLBuffer> b_lite_shortlist_ids = nil; // Shared [lite_core_vocab_size + max_extra_vocab] int32
    std::vector<uint8_t> extra_dedup_mark;
    std::vector<int32_t> extra_dedup_touched;

    // Populate [active_core .. active_core + extra_count) in the profile's shortlist ID buffer with unique
    // prompt/context token IDs outside its core mask. Returns extra_count in [0, max_extra_vocab].
    uint32_t prepare_dynamic_extra(std::span<const std::span<const int32_t>> lists,
                                   ModelProfile profile = ModelProfile::Full) {
        const bool use_lite_sub = (profile == ModelProfile::Lite &&
                                   lite_core_vocab_size > 0u &&
                                   b_lite_shortlist_ids != nil);
        id<MTLBuffer> target_buf = use_lite_sub ? b_lite_shortlist_ids : b_shortlist_ids;
        const uint32_t base_core = use_lite_sub ? lite_core_vocab_size : core_vocab_size;
        const auto& mask = use_lite_sub ? lite_core_vocab_mask : core_vocab_mask;
        if (!has_shortlist || target_buf == nil || max_extra_vocab == 0u) return 0u;
        const int32_t vocab = static_cast<int32_t>(model_cfg.vocab_size);
        int32_t* dst = static_cast<int32_t*>([target_buf contents]) + base_core;
        uint32_t count = 0u;
        extra_dedup_touched.clear();
        for (const auto& sp : lists) {
            for (int32_t id : sp) {
                if (id < 0 || id >= vocab) continue;
                const size_t uid = static_cast<size_t>(id);
                if (mask[uid] != 0u || extra_dedup_mark[uid] != 0u) continue;
                extra_dedup_mark[uid] = 1u;
                extra_dedup_touched.push_back(id);
                dst[count++] = id;
                if (count >= max_extra_vocab) break;
            }
            if (count >= max_extra_vocab) break;
        }
        for (int32_t id : extra_dedup_touched) {
            extra_dedup_mark[static_cast<size_t>(id)] = 0u;
        }
        return count;
    }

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
    uint32_t tok_meta_cap = 0;
    uint32_t logits_cap = 0;
    uint32_t lp_meta_cap = 0;
    uint32_t sync_cap = 0;
    id<MTLBuffer> b_tok_ids = nil;        // [max(cap, max_draft_k + 1)] int32
    id<MTLBuffer> b_kv_pos = nil;         // [max(cap, max_draft_k)] int32
    id<MTLBuffer> b_rope_3d = nil;        // [cap, 3] int32
    id<MTLBuffer> b_h_in = nil;           // [cap, 8192] bf16 (host upload staging)
    id<MTLBuffer> b_h_sync = nil;         // [sync_cap, 8192] bf16 (fused 1-token sync upload)
    id<MTLBuffer> b_sync_tok_ids = nil;   // [sync_cap] int32
    id<MTLBuffer> b_sync_kv_pos = nil;    // [sync_cap] int32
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
    id<MTLBuffer> b_pf_sum_a = nil;
    id<MTLBuffer> b_pf_s_w = nil;

    // Draft logits & argmax / logprob / fused GPU top-k sampling buffers
    static constexpr uint32_t kGpuTopKStride = 64u;
    uint32_t topk_meta_cap = 0;
    id<MTLBuffer> b_logits_f32 = nil;      // [logits_cap, vocab_size] float
    id<MTLBuffer> b_draft_max_vals = nil;  // [logits_cap] float
    id<MTLBuffer> b_draft_logprobs = nil;  // [logits_cap] float
    id<MTLBuffer> b_topk_ids = nil;        // Shared [topk_meta_cap * 64] int32
    id<MTLBuffer> b_topk_probs = nil;      // Shared [topk_meta_cap * 64] float
    id<MTLBuffer> b_topk_keep = nil;       // Shared [topk_meta_cap] uint32
    id<MTLBuffer> b_topk_rand_u = nil;     // Shared [topk_meta_cap] float
    id<MTLBuffer> b_topk_row_params = nil; // Shared [topk_meta_cap] QsaPleDispatcher::RowSamplingParams

    void check_slot(uint32_t slot_id) const {
        if (!initialized) throw std::runtime_error("Mtp3Drafter is not initialized");
        if (slot_id >= slots.size()) {
            throw std::out_of_range("Mtp3Drafter slot_id out of range: " + std::to_string(slot_id));
        }
    }

    void ensure_scratch(uint32_t M, uint32_t need_logits_rows, uint32_t need_meta_elems = 0u) {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx->mtl_device_raw();
        const uint32_t max_blocks = (cfg.max_seq_len + 3u) / 4u;

        if (M > scratch_max_m) {
            const uint32_t cap = std::max<uint32_t>({M, cfg.prefill_chunk, 16u});
            scratch_max_m = cap;

            // CPU-written staging buffers remain Shared
            b_rope_3d = alloc_shared(dev, size_t(cap) * 3 * 4);
            b_h_in = alloc_shared(dev, size_t(cap) * 8192 * 2);

            // GPU-only activation & scratch buffers use Private storage (zero CPU cache snooping)
            b_emb = alloc_private(dev, size_t(cap) * 2048 * 2);
            b_emb_norm = alloc_private(dev, size_t(cap) * 2048 * 2);
            b_e = alloc_private(dev, size_t(cap) * 2048 * 2);
            b_hs = alloc_private(dev, size_t(cap) * 4 * 2048 * 2);
            b_h_streams = alloc_private(dev, size_t(cap) * 8192 * 2);
            b_h_norm = alloc_private(dev, size_t(cap) * 8192 * 2);
            b_hc_di = alloc_private(dev, size_t(cap) * 260 * 2);
            b_hc_down_act = alloc_private(dev, size_t(cap) * 256 * 2);
            b_hc_inj_w = alloc_private(dev, size_t(cap) * 4 * 4);
            b_hc_up = alloc_private(dev, size_t(cap) * 8192 * 2);
            b_x_mid = alloc_private(dev, size_t(cap) * 2048 * 2);
            b_blk_out = alloc_private(dev, size_t(cap) * 2048 * 2);
            b_attn_out = alloc_private(dev, size_t(cap) * 4096 * 2);
            b_qkv_idx = alloc_private(dev, size_t(cap) * 9856 * 2);
            b_sh_gu = alloc_private(dev, size_t(cap) * 1024 * 2);
            b_sh_mid = alloc_private(dev, size_t(cap) * 512 * 2);
            b_sh_out = alloc_private(dev, size_t(cap) * 2048 * 2);

            b_qsa_q = alloc_private(dev, size_t(cap) * 4096 * 2);
            b_qsa_gate = alloc_private(dev, size_t(cap) * 4096 * 2);
            b_qsa_qidx = alloc_private(dev, size_t(cap) * 512 * 2);
            b_qsa_topk = alloc_private(dev, size_t(cap) * 512 * 4);
            if (max_blocks > 2048u) {
                b_qsa_idx_scores = alloc_private(dev, size_t(std::min<uint32_t>(cap, 8u)) * size_t(max_blocks) * 4);
            }
            b_qsa_splitk_o = alloc_private(dev, 16ull * std::min<uint32_t>(cap, 8u) * 16 * 256 * 4);
            b_qsa_splitk_ml = alloc_private(dev, 16ull * std::min<uint32_t>(cap, 8u) * 16 * 2 * 4);

            b_moe_logits = alloc_private(dev, size_t(cap) * 256 * 4);
            b_moe_topk_ids = alloc_private(dev, size_t(cap) * 8 * 2);
            b_moe_topk_w = alloc_private(dev, size_t(cap) * 8 * 4);
            b_moe_sg_out = alloc_private(dev, size_t(cap) * 4);
            b_moe_offsets = alloc_private(dev, 257 * 4);
            b_moe_sorted_slot = alloc_private(dev, size_t(cap) * 8 * 4);
            b_moe_sorted_w = alloc_private(dev, size_t(cap) * 8 * 4);
            b_moe_act_gemv = alloc_private(dev, 256 * 4);
            b_moe_act_nax = alloc_private(dev, 256 * 4);
            b_moe_indirect = alloc_private(dev, 12 * 4);
            b_moe_mid = alloc_private(dev, size_t(cap) * 8 * 512 * 2);
            b_moe_slot_out = alloc_private(dev, size_t(cap) * 8 * 2048 * 2);

            // Max dense matrix in MTP: qkv_idx_proj [9856, 2048] (and fc_hidden runs with M*4!)
            b_pf_w_bf16 = alloc_private(dev, 9856ull * 2048 * 2);
            if (cfg.fast_i8_prefill) {
                b_pf_x_i8 = alloc_private(dev, size_t(cap) * 4 * 4096);
                b_pf_w_i8 = alloc_private(dev, 9856ull * 2048);
                b_pf_s_a = alloc_private(dev, size_t(cap) * 4 * 64u * sizeof(float));
                b_pf_sum_a = alloc_private(dev, size_t(cap) * 4 * 64u * sizeof(float));
                b_pf_s_w = alloc_private(dev, 9856ull * 4);
            } else {
                b_pf_x_i8 = nil;
                b_pf_w_i8 = nil;
                b_pf_s_a = nil;
                b_pf_sum_a = nil;
                b_pf_s_w = nil;
            }
        }

        const uint32_t req_tok_meta = std::max<uint32_t>({scratch_max_m, cfg.max_draft_k + 4u, need_meta_elems});
        if (req_tok_meta > tok_meta_cap) {
            tok_meta_cap = req_tok_meta;
            b_tok_ids = alloc_shared(dev, size_t(tok_meta_cap) * 4);
            b_kv_pos = alloc_shared(dev, size_t(tok_meta_cap) * 4);
        }

        if (need_logits_rows > logits_cap) {
            logits_cap = std::max<uint32_t>(need_logits_rows, cfg.max_draft_k);
            b_logits_f32 = alloc_shared(dev, size_t(logits_cap) * size_t(model_cfg.vocab_size) * 4);
        }

        const uint32_t req_lp_meta = std::max<uint32_t>({logits_cap, cfg.max_draft_k, need_meta_elems});
        if (req_lp_meta > lp_meta_cap) {
            lp_meta_cap = req_lp_meta;
            b_draft_max_vals = alloc_shared(dev, size_t(lp_meta_cap) * 4);
            b_draft_logprobs = alloc_shared(dev, size_t(lp_meta_cap) * 4);
        }

        if (req_lp_meta > topk_meta_cap) {
            topk_meta_cap = std::max<uint32_t>(req_lp_meta, 16u);
            b_topk_ids = alloc_shared(dev, size_t(topk_meta_cap) * size_t(kGpuTopKStride) * sizeof(int32_t));
            b_topk_probs = alloc_shared(dev, size_t(topk_meta_cap) * size_t(kGpuTopKStride) * sizeof(float));
            b_topk_keep = alloc_shared(dev, size_t(topk_meta_cap) * sizeof(uint32_t));
            b_topk_rand_u = alloc_shared(dev, size_t(topk_meta_cap) * sizeof(float));
            b_topk_row_params = alloc_shared(
                dev, size_t(topk_meta_cap) * sizeof(QsaPleDispatcher::RowSamplingParams));
        }
    }

    void ensure_sync_scratch(uint32_t C_sync) {
        if (C_sync == 0u) return;
        if (C_sync > sync_cap) {
            id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx->mtl_device_raw();
            sync_cap = std::max<uint32_t>(C_sync, cfg.max_slots);
            b_h_sync = alloc_shared(dev, size_t(sync_cap) * 8192u * sizeof(bf16_t));
            b_sync_tok_ids = alloc_shared(dev, size_t(sync_cap) * sizeof(int32_t));
            b_sync_kv_pos = alloc_shared(dev, size_t(sync_cap) * sizeof(int32_t));
        }
    }

    static inline void enc_barrier(void* e_raw) {
        id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)e_raw;
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }

    void encode_linear_auto(
        void* e_raw,
        void* x_buf, uint64_t x_off,
        const LoadedTensor& weight,
        void* y_bf16_buf, uint64_t y_bf16_off,
        void* y_f32_buf, uint64_t y_f32_off,
        uint32_t M,
        bool out_is_f32,
        const PrefillScratchBuffers* pf_sc,
        ModelProfile profile = ModelProfile::Full
    ) const {
        if (weight.entry->dtype == DType::BF16) {
            kd->encode_bf16_linear(e_raw, x_buf, x_off, weight,
                                   y_bf16_buf, y_bf16_off, y_f32_buf, y_f32_off, M, out_is_f32);
        } else {
            kd->encode_affine8_linear(e_raw, x_buf, x_off, weight,
                                      y_bf16_buf, y_bf16_off, y_f32_buf, y_f32_off,
                                      M, out_is_f32, pf_sc, cfg.fast_i8_prefill, profile);
        }
    }

    void encode_hc_pre(
        void* e_raw,
        const MtpHcWeights& hc,
        bool has_inject,
        uint32_t M,
        float eps,
        bool skip_rmsnorm = false
    ) const {
        if (!skip_rmsnorm) {
            kd->encode_rmsnorm(e_raw, (__bridge void*)b_h_streams, 0, hc.hc_norm,
                               (__bridge void*)b_h_norm, 0, M, 8192, 2048, eps, true);
            enc_barrier(e_raw);
        }
        if (M <= 8u && hc.mix_down_inject_a8.w_q_buf != nullptr) {
            kd->encode_hc_down_inject_fused_a8(e_raw, (__bridge void*)b_h_norm, 0, hc.mix_down_inject_a8,
                                               (__bridge void*)b_hc_down_act, 0,
                                               has_inject ? (__bridge void*)b_hc_inj_w : nullptr, 0,
                                               M, has_inject, 2048, 4, 256);
        } else {
            kd->encode_hc_down_inject_fused(e_raw, (__bridge void*)b_h_norm, 0, hc.mix_down_inject,
                                            (__bridge void*)b_hc_down_act, 0,
                                            has_inject ? (__bridge void*)b_hc_inj_w : nullptr, 0,
                                            M, has_inject);
        }
        enc_barrier(e_raw);
        if (M <= 8u && hc.mix_up_a8.w_q_buf != nullptr) {
            kd->encode_hc_up_mix_fused_a8(e_raw, (__bridge void*)b_hc_down_act, 0, hc.mix_up_a8,
                                          (__bridge void*)b_h_norm, 0,
                                          (__bridge void*)b_x_mid, 0, M, 2048, 4, 256);
        } else {
            kd->encode_hc_up_mix_fused(e_raw, (__bridge void*)b_hc_down_act, 0, hc.mix_up,
                                       (__bridge void*)b_h_norm, 0,
                                       (__bridge void*)b_x_mid, 0, M);
        }
    }

    void encode_mlp_moe(
        void* e_raw,
        const MoeScratchBuffers& moe_sc,
        const PrefillScratchBuffers& pf_sc,
        uint32_t M,
        ModelProfile profile = ModelProfile::Full
    ) const {
        const uint32_t top_k = (profile == ModelProfile::Lite)
                                   ? std::clamp<uint32_t>(cfg.lite_moe_topk, 1u, 8u)
                                   : 8u;
        kd->encode_moe_with_shared_concurrent(
            e_raw, (__bridge void*)b_x_mid, 0,
            shared_gate_up, shared_down,
            (__bridge void*)b_sh_gu, 0,
            (__bridge void*)b_sh_mid, 0,
            (__bridge void*)b_sh_out, 0,
            moe_gate, moe_shared_gate,
            moe_experts_gu, moe_experts_dn,
            (__bridge void*)b_blk_out, 0,
            moe_sc, &pf_sc, cfg.fast_i8_prefill,
            M, 2048, 512, 256, top_k, 8, profile);
    }

    // Encode exact Qwen4 MTP forward steps 1..6 (and optionally 7: mixer + lm_head) for M tokens.
    // Leaves y_mtp [M, 8192] intact in `b_h_streams` for chained drafting when `run_head == true`.
    // When `run_head == false` (KV prefill / fused 1-token sync), returns right after updating
    // `slot` QSA KV + indexer state (0-ULP identical KV cache, skips dead attn/o_proj/MoE).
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
        void* logits_f32_buf, uint64_t logits_f32_off,
        bool use_shortlist = false,
        uint32_t shortlist_extra = 0u,
        ModelProfile profile = ModelProfile::Full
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
            (__bridge void*)b_pf_sum_a,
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
        qsa_sc.compress_only = !run_head || (past_len + M) / 4u <= 512u;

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

        // Steps 1-4 (Concurrent 2-branch overlap):
        //   Wave A: embed_tokens_bf16 || pre_fc_norm_hidden (disjoint buffers!)
        qd->encode_embed_tokens_bf16(e_raw, tok_ids_buf, tok_ids_off,
                                     embed_tokens, (__bridge void*)b_emb, 0, M,
                                     static_cast<uint32_t>(model_cfg.hidden_size),
                                     static_cast<uint32_t>(model_cfg.vocab_size));
        kd->encode_rmsnorm(e_raw, h_in_buf, h_in_off, pre_fc_norm_hidden,
                           (__bridge void*)b_h_norm, 0, M, 8192, 8192, eps, true);
        enc_barrier(e_raw);

        //   Wave B: pre_fc_norm_embedding || fc_hidden (disjoint buffers; only fc_hidden touches pf_sc!)
        kd->encode_rmsnorm(e_raw, (__bridge void*)b_emb, 0, pre_fc_norm_embedding,
                           (__bridge void*)b_emb_norm, 0, M, 2048, 2048, eps, true);
        encode_linear_auto(e_raw, (__bridge void*)b_h_norm, 0, fc_hidden,
                           (__bridge void*)b_hs, 0, nullptr, 0, M * 4u, false, &pf_sc, profile);
        enc_barrier(e_raw);

        //   Wave C: fc_embedding (safe to reuse pf_sc after Wave B barrier!)
        encode_linear_auto(e_raw, (__bridge void*)b_emb_norm, 0, fc_embedding,
                           (__bridge void*)b_e, 0, nullptr, 0, M, false, &pf_sc, profile);
        enc_barrier(e_raw);

        // Step 5: Fuse x_mtp[m, s, d] = e[m, d] + hs[m * 4 + s, d] ([M, 8192]) into b_h_streams
        md->encode_mtp_broadcast_add_hc4(e_raw, (__bridge void*)b_e, 0,
                                         (__bridge void*)b_hs, 0,
                                         (__bridge void*)b_h_streams, 0, M, 2048, 4);
        enc_barrier(e_raw);

        // Step 6: mtp.layers.0 (Attn HC -> QSA -> Residual -> MLP HC -> Shared+Routed MoE -> Residual)
        const auto qsa_view = slot.view();
        encode_hc_pre(e_raw, attn_hc, true, M, eps);
        enc_barrier(e_raw);
        encode_linear_auto(e_raw, (__bridge void*)b_x_mid, 0, qkv_idx_proj,
                           (__bridge void*)b_qkv_idx, 0, nullptr, 0, M, false, &pf_sc, profile);
        enc_barrier(e_raw);
        qd->encode_qsa_prep_qkv_rope(e_raw, (__bridge void*)b_qkv_idx, 0,
                                     q_norm, k_norm, q_idx_norm,
                                     kv_pos_buf, kv_pos_off, rope_3d_buf, rope_3d_off,
                                     qsa_view, qsa_sc, M, rope_cfg, eps);
        enc_barrier(e_raw);
        qd->encode_qsa_indexer_compress_and_score(e_raw, k_idx_norm, rope_3d_buf, rope_3d_off,
                                                  qsa_view, qsa_sc, M, past_len,
                                                  rope_cfg, eps);
        if (!run_head) return;

        enc_barrier(e_raw);
        qd->encode_qsa_attn_bf16_gated(e_raw, kv_pos_buf, kv_pos_off,
                                       qsa_view, qsa_sc, (__bridge void*)b_attn_out, 0,
                                       M, past_len + M, true);
        enc_barrier(e_raw);
        encode_linear_auto(e_raw, (__bridge void*)b_attn_out, 0, o_proj,
                           (__bridge void*)b_blk_out, 0, nullptr, 0, M, false, &pf_sc, profile);
        enc_barrier(e_raw);
        kd->encode_hc_inject_and_rmsnorm(e_raw, (__bridge void*)b_h_streams, 0,
                                         (__bridge void*)b_blk_out, 0,
                                         (__bridge void*)b_hc_inj_w, 0,
                                         mlp_hc.hc_norm, (__bridge void*)b_h_norm, 0,
                                         M, eps, 2048, 4);
        enc_barrier(e_raw);

        encode_hc_pre(e_raw, mlp_hc, true, M, eps, /*skip_rmsnorm=*/true);
        enc_barrier(e_raw);
        encode_mlp_moe(e_raw, moe_sc, pf_sc, M, profile);
        enc_barrier(e_raw);
        kd->encode_hc_inject_and_rmsnorm(e_raw, (__bridge void*)b_h_streams, 0,
                                         (__bridge void*)b_blk_out, 0,
                                         (__bridge void*)b_hc_inj_w, 0,
                                         final_mixer.hc_norm, (__bridge void*)b_h_norm, 0,
                                         M, eps, 2048, 4);
        enc_barrier(e_raw);
        // NOTE: b_h_streams now holds y_mtp [M, 8192] and b_h_norm holds final_mixer.hc_norm(y_mtp)!

        // Step 7: mtp.hyper_connection_mixer(y_mtp) -> out [M, 2048] -> lm_head(out) -> logits [M, vocab]
        encode_hc_pre(e_raw, final_mixer, false, M, eps, /*skip_rmsnorm=*/true);
        enc_barrier(e_raw);
        if (use_shortlist && has_shortlist && lm_head_a4.w_q4_buf != nullptr) {
            // Core 96K (Full) or Core 48K prefix (Lite) 4-bit contiguous GEMV || Prompt-Unique extra rows
            const bool use_lite_sub = (profile == ModelProfile::Lite &&
                                       lite_core_vocab_size > 0u &&
                                       b_lite_shortlist_ids != nil);
            const uint32_t base_core = use_lite_sub ? lite_core_vocab_size : core_vocab_size;
            id<MTLBuffer> sl_ids_buf = use_lite_sub ? b_lite_shortlist_ids : b_shortlist_ids;
            QuantizedAffine4Matrix head_view = lm_head_a4;
            head_view.N = base_core;
            const uint32_t active_vocab = base_core + shortlist_extra;
            for (uint32_t m0 = 0; m0 < M; m0 += 32u) {
                const uint32_t mc = std::min<uint32_t>(32u, M - m0);
                const uint64_t x_off = uint64_t(m0) * 2048ull * 2ull;
                const uint64_t y_off = logits_f32_off + uint64_t(m0) * uint64_t(active_vocab) * 4ull;
                kd->encode_affine4_linear(e_raw, (__bridge void*)b_x_mid, x_off, head_view,
                                          nullptr, 0, logits_f32_buf, y_off, mc, true,
                                          active_vocab, 0u);
                if (shortlist_extra > 0u) {
                    kd->encode_affine8_indexed_gemv_f32(
                        e_raw, (__bridge void*)b_x_mid, x_off, lm_head,
                        (__bridge void*)sl_ids_buf, uint64_t(base_core) * 4ull,
                        logits_f32_buf, y_off, mc, shortlist_extra,
                        active_vocab, base_core, profile);
                }
            }
        } else {
            // Full 248,320 vocab head: 4-bit AFFINE4_G64 for M<=2 (when full-vocab q4 built), else 8-bit/prog
            const bool use_a4_head = (lm_head_a4.w_q4_buf != nullptr &&
                                      lm_head_a4.N == static_cast<uint32_t>(model_cfg.vocab_size) &&
                                      M <= 2u);
            for (uint32_t m0 = 0; m0 < M; m0 += 32u) {
                const uint32_t mc = std::min<uint32_t>(32u, M - m0);
                const uint64_t x_off = uint64_t(m0) * 2048ull * 2ull;
                const uint64_t y_off = logits_f32_off + uint64_t(m0) * uint64_t(model_cfg.vocab_size) * 4ull;
                if (use_a4_head) {
                    kd->encode_affine4_linear(e_raw, (__bridge void*)b_x_mid, x_off, lm_head_a4,
                                              nullptr, 0, logits_f32_buf, y_off, mc, true);
                } else {
                    encode_linear_auto(e_raw, (__bridge void*)b_x_mid, x_off, lm_head,
                                       nullptr, 0, logits_f32_buf, y_off, mc, true, nullptr, profile);
                }
            }
        }
    }

    struct BatchSlotStep {
        MtpSlotCache* slot = nullptr;
        uint32_t past_len = 0;
        bool active = true;
    };

    // Unified M=C MTP forward across C concurrent slots:
    //   - Dense projections, hyper-connections, MoE, and lm_head (540 MB!) run ONCE with M = C!
    //   - All C slots' qsa_prep_qkv_rope run concurrently, then per-slot indexer + attn.
    //   - Leaves y_mtp [C, 8192] in `b_h_streams` for chained step k+1 when `run_head == true`.
    //   - When `run_head == false` (fused 1-token sync), returns right after updating QSA KV + indexer state!
    void encode_mtp_forward_batch(
        void* e_raw,
        std::span<const BatchSlotStep> step_slots,
        void* h_in_buf, uint64_t h_in_off,
        void* tok_ids_buf, uint64_t tok_ids_off,
        void* kv_pos_buf, uint64_t kv_pos_off,
        bool run_head,
        void* logits_f32_buf, uint64_t logits_f32_off,
        bool use_shortlist = false,
        uint32_t shortlist_extra = 0u,
        ModelProfile profile = ModelProfile::Full
    ) const {
        const uint32_t C = static_cast<uint32_t>(step_slots.size());
        if (C == 0u) return;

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
            (__bridge void*)b_pf_sum_a,
        };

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

        // Steps 1-5: Unified across all C slots with concurrent 2-branch overlap
        //   Wave A: embed_tokens_bf16 || pre_fc_norm_hidden
        qd->encode_embed_tokens_bf16(e_raw, tok_ids_buf, tok_ids_off,
                                     embed_tokens, (__bridge void*)b_emb, 0, C,
                                     static_cast<uint32_t>(model_cfg.hidden_size),
                                     static_cast<uint32_t>(model_cfg.vocab_size));
        kd->encode_rmsnorm(e_raw, h_in_buf, h_in_off, pre_fc_norm_hidden,
                           (__bridge void*)b_h_norm, 0, C, 8192, 8192, eps, true);
        enc_barrier(e_raw);

        //   Wave B: pre_fc_norm_embedding || fc_hidden
        kd->encode_rmsnorm(e_raw, (__bridge void*)b_emb, 0, pre_fc_norm_embedding,
                           (__bridge void*)b_emb_norm, 0, C, 2048, 2048, eps, true);
        encode_linear_auto(e_raw, (__bridge void*)b_h_norm, 0, fc_hidden,
                           (__bridge void*)b_hs, 0, nullptr, 0, C * 4u, false,
                           (C * 4u <= 16u) ? nullptr : &pf_sc, profile);
        enc_barrier(e_raw);

        //   Wave C: fc_embedding
        encode_linear_auto(e_raw, (__bridge void*)b_emb_norm, 0, fc_embedding,
                           (__bridge void*)b_e, 0, nullptr, 0, C, false, &pf_sc, profile);
        enc_barrier(e_raw);

        md->encode_mtp_broadcast_add_hc4(e_raw, (__bridge void*)b_e, 0,
                                         (__bridge void*)b_hs, 0,
                                         (__bridge void*)b_h_streams, 0, C, 2048, 4);
        enc_barrier(e_raw);

        // Step 6: Unified Attn HC & qkv_idx_proj -> concurrent qsa_prep_qkv_rope -> per-slot indexer+attn
        encode_hc_pre(e_raw, attn_hc, true, C, eps);
        enc_barrier(e_raw);
        encode_linear_auto(e_raw, (__bridge void*)b_x_mid, 0, qkv_idx_proj,
                           (__bridge void*)b_qkv_idx, 0, nullptr, 0, C, false, &pf_sc, profile);
        enc_barrier(e_raw);

        auto make_slot_qsa_sc = [&](uint32_t i, MtpSlotCache& sl, uint32_t cur_past) -> QsaScratchBuffers {
            const uint64_t q_off = uint64_t(i) * 4096ull * 2ull;
            const uint64_t qidx_off = uint64_t(i) * 512ull * 2ull;
            const uint64_t topk_off = uint64_t(i) * 512ull * 4ull;
            QsaScratchBuffers qsa_sc{};
            qsa_sc.q_buf = (__bridge void*)b_qsa_q;
            qsa_sc.q_off = q_off;
            qsa_sc.gate_buf = (__bridge void*)b_qsa_gate;
            qsa_sc.gate_off = q_off;
            qsa_sc.q_idx_buf = (__bridge void*)b_qsa_qidx;
            qsa_sc.q_idx_off = qidx_off;
            qsa_sc.k_idx_raw_buf = (__bridge void*)sl.k_idx_raw_hist;
            qsa_sc.k_idx_raw_off = uint64_t(cur_past) * 128ull * 2ull;
            qsa_sc.topk_blocks = (__bridge void*)b_qsa_topk;
            qsa_sc.topk_blocks_off = topk_off;
            qsa_sc.idx_scores = (__bridge void*)b_qsa_idx_scores;
            qsa_sc.splitk_o = (__bridge void*)b_qsa_splitk_o;
            qsa_sc.splitk_ml = (__bridge void*)b_qsa_splitk_ml;
            qsa_sc.max_splits = 16u;
            qsa_sc.compress_only = !run_head || (cur_past + 1u) / 4u <= 512u;
            return qsa_sc;
        };

        // Pass 1: All C active slots' encode_qsa_prep_qkv_rope run CONCURRENTLY (disjoint slot caches & offsets!)
        for (uint32_t i = 0; i < C; ++i) {
            if (!step_slots[i].active) continue;
            MtpSlotCache& sl = *step_slots[i].slot;
            const uint32_t cur_past = step_slots[i].past_len;
            const uint64_t qkv_off = uint64_t(i) * 9856ull * 2ull;
            const uint64_t pos_off = kv_pos_off + uint64_t(i) * 4ull;
            const auto qsa_view = sl.view();
            const auto qsa_sc = make_slot_qsa_sc(i, sl, cur_past);

            qd->encode_qsa_prep_qkv_rope(e_raw, (__bridge void*)b_qkv_idx, qkv_off,
                                         q_norm, k_norm, q_idx_norm,
                                         kv_pos_buf, pos_off, nullptr, 0,
                                         qsa_view, qsa_sc, 1u, rope_cfg, eps);
        }
        enc_barrier(e_raw);

        // Pass 2: Per-slot indexer compress/score + gated attn (barrier between indexer->attn and between slots
        // since b_qsa_idx_scores / b_qsa_splitk_o / b_qsa_splitk_ml are shared across slots)
        bool any_prev_slot = false;
        for (uint32_t i = 0; i < C; ++i) {
            if (!step_slots[i].active) continue;
            if (any_prev_slot) {
                enc_barrier(e_raw);
            }
            any_prev_slot = true;

            MtpSlotCache& sl = *step_slots[i].slot;
            const uint32_t cur_past = step_slots[i].past_len;
            const uint64_t q_off = uint64_t(i) * 4096ull * 2ull;
            const uint64_t pos_off = kv_pos_off + uint64_t(i) * 4ull;
            const auto qsa_view = sl.view();
            const auto qsa_sc = make_slot_qsa_sc(i, sl, cur_past);

            qd->encode_qsa_indexer_compress_and_score(e_raw, k_idx_norm, nullptr, 0,
                                                      qsa_view, qsa_sc, 1u, cur_past,
                                                      rope_cfg, eps);
            if (run_head) {
                enc_barrier(e_raw);
                qd->encode_qsa_attn_bf16_gated(e_raw, kv_pos_buf, pos_off,
                                               qsa_view, qsa_sc, (__bridge void*)b_attn_out, q_off,
                                               1u, cur_past + 1u, true);
            }
        }
        if (!run_head) return;

        enc_barrier(e_raw);
        encode_linear_auto(e_raw, (__bridge void*)b_attn_out, 0, o_proj,
                           (__bridge void*)b_blk_out, 0, nullptr, 0, C, false, &pf_sc, profile);
        enc_barrier(e_raw);
        kd->encode_hc_inject_and_rmsnorm(e_raw, (__bridge void*)b_h_streams, 0,
                                         (__bridge void*)b_blk_out, 0,
                                         (__bridge void*)b_hc_inj_w, 0,
                                         mlp_hc.hc_norm, (__bridge void*)b_h_norm, 0,
                                         C, eps, 2048, 4);
        enc_barrier(e_raw);

        encode_hc_pre(e_raw, mlp_hc, true, C, eps, /*skip_rmsnorm=*/true);
        enc_barrier(e_raw);
        encode_mlp_moe(e_raw, moe_sc, pf_sc, C, profile);
        enc_barrier(e_raw);
        kd->encode_hc_inject_and_rmsnorm(e_raw, (__bridge void*)b_h_streams, 0,
                                         (__bridge void*)b_blk_out, 0,
                                         (__bridge void*)b_hc_inj_w, 0,
                                         final_mixer.hc_norm, (__bridge void*)b_h_norm, 0,
                                         C, eps, 2048, 4);
        enc_barrier(e_raw);

        // Step 7: Unified final mixer + lm_head (weights read ONCE for all C slots; disjoint m0 chunks overlap!)
        encode_hc_pre(e_raw, final_mixer, false, C, eps, /*skip_rmsnorm=*/true);
        enc_barrier(e_raw);
        if (use_shortlist && has_shortlist && lm_head_a4.w_q4_buf != nullptr) {
            const bool use_lite_sub = (profile == ModelProfile::Lite &&
                                       lite_core_vocab_size > 0u &&
                                       b_lite_shortlist_ids != nil);
            const uint32_t base_core = use_lite_sub ? lite_core_vocab_size : core_vocab_size;
            id<MTLBuffer> sl_ids_buf = use_lite_sub ? b_lite_shortlist_ids : b_shortlist_ids;
            QuantizedAffine4Matrix head_view = lm_head_a4;
            head_view.N = base_core;
            const uint32_t active_vocab = base_core + shortlist_extra;
            for (uint32_t m0 = 0; m0 < C; m0 += 32u) {
                const uint32_t mc = std::min<uint32_t>(32u, C - m0);
                const uint64_t x_off = uint64_t(m0) * 2048ull * 2ull;
                const uint64_t y_off = logits_f32_off + uint64_t(m0) * uint64_t(active_vocab) * 4ull;
                kd->encode_affine4_linear(e_raw, (__bridge void*)b_x_mid, x_off, head_view,
                                          nullptr, 0, logits_f32_buf, y_off, mc, true,
                                          active_vocab, 0u);
                if (shortlist_extra > 0u) {
                    kd->encode_affine8_indexed_gemv_f32(
                        e_raw, (__bridge void*)b_x_mid, x_off, lm_head,
                        (__bridge void*)sl_ids_buf, uint64_t(base_core) * 4ull,
                        logits_f32_buf, y_off, mc, shortlist_extra,
                        active_vocab, base_core, profile);
                }
            }
        } else {
            const bool use_a4_head = (lm_head_a4.w_q4_buf != nullptr &&
                                      lm_head_a4.N == static_cast<uint32_t>(model_cfg.vocab_size) &&
                                      C <= 2u);
            for (uint32_t m0 = 0; m0 < C; m0 += 32u) {
                const uint32_t mc = std::min<uint32_t>(32u, C - m0);
                const uint64_t x_off = uint64_t(m0) * 2048ull * 2ull;
                const uint64_t y_off = logits_f32_off + uint64_t(m0) * uint64_t(model_cfg.vocab_size) * 4ull;
                if (use_a4_head) {
                    kd->encode_affine4_linear(e_raw, (__bridge void*)b_x_mid, x_off, lm_head_a4,
                                              nullptr, 0, logits_f32_buf, y_off, mc, true);
                } else {
                    encode_linear_auto(e_raw, (__bridge void*)b_x_mid, x_off, lm_head,
                                       nullptr, 0, logits_f32_buf, y_off, mc, true, nullptr, profile);
                }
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

        const uint32_t cr = static_cast<uint32_t>(model_cfg.indexer_compress_ratio);
        const uint32_t idx_dim = static_cast<uint32_t>(model_cfg.indexer_head_dim);

        if (pos > slot.cur_seq_len) {
            // Forward jump (synthetic caller without prior prefill): explicitly zero the gap
            // [old_len, pos) in k_cache, v_cache, idx_k_comp, and k_idx_raw_hist so no stale or
            // uninitialized memory can ever pollute QSA attention or indexer scores!
            const uint32_t old_len = slot.cur_seq_len;
            const uint32_t gap = pos - old_len;
            const uint32_t kv_row_bytes =
                static_cast<uint32_t>(model_cfg.num_key_value_heads * model_cfg.head_dim * sizeof(bf16_t));

            std::memset(static_cast<uint8_t*>([slot.k_idx_raw_hist contents]) +
                            size_t(old_len) * size_t(idx_dim) * 2u,
                        0, size_t(gap) * size_t(idx_dim) * 2u);
            for (uint32_t p = old_len; p < pos; ++p) {
                const size_t p_idx = size_t(p) * 3u;
                slot.rope_pos_hist[p_idx + 0u] = static_cast<int32_t>(p);
                slot.rope_pos_hist[p_idx + 1u] = static_cast<int32_t>(p);
                slot.rope_pos_hist[p_idx + 2u] = static_cast<int32_t>(p);
            }

            @autoreleasepool {
                id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)ctx->mtl_queue_raw();
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                const NSUInteger kv_off = NSUInteger(old_len) * NSUInteger(kv_row_bytes);
                const NSUInteger kv_len = NSUInteger(gap) * NSUInteger(kv_row_bytes);
                if (kv_len > 0) {
                    [blit fillBuffer:slot.k_cache range:NSMakeRange(kv_off, kv_len) value:0];
                    [blit fillBuffer:slot.v_cache range:NSMakeRange(kv_off, kv_len) value:0];
                }
                const uint32_t b_start = old_len / cr;
                const uint32_t b_end = pos / cr;
                if (b_end > b_start) {
                    const NSUInteger comp_off = NSUInteger(b_start) * NSUInteger(idx_dim) * 2u;
                    const NSUInteger comp_len = NSUInteger(b_end - b_start) * NSUInteger(idx_dim) * 2u;
                    [blit fillBuffer:slot.idx_k_comp range:NSMakeRange(comp_off, comp_len) value:0];
                }
                [blit endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if ([cb status] != MTLCommandBufferStatusCompleted) {
                    NSError* err = [cb error];
                    std::string msg = err ? [[err localizedDescription] UTF8String] : "blit zero failed";
                    throw std::runtime_error("Mtp3Drafter rollback_slot_to gap zero failed: " + msg);
                }
            }
        }

        // Exact QSA indexer tail reconstruction for any pos in [0, cur_seq_len] (and forward-zeroed gaps):
        //   - idx_k_comp[0 .. pos/4 - 1] and k_cache/v_cache[0 .. pos - 1] are intact/zeroed!
        //   - idx_tail_k[0 .. tail_len - 1] and idx_tail_pos[0 .. tail_len - 1] are restored
        //     from k_idx_raw_hist and rope_pos_hist!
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

    MtpDraftResult draft_k_single_impl(
        const bf16_t* h_last_4stream,
        void* h_last_buf,
        uint64_t h_last_off,
        int32_t committed_token,
        uint32_t pos,
        uint32_t K,
        bool return_logits,
        const SamplingParams* sampling,
        std::mt19937_64* rng,
        const std::unordered_map<int32_t, int32_t>* seen_counts,
        uint32_t slot_id,
        bool has_sync_step,
        const bf16_t* sync_h_4stream,
        int32_t sync_token,
        uint32_t sync_pos,
        bool need_logprobs,
        std::span<const int32_t> extra_vocab_ids = {},
        ModelProfile profile = ModelProfile::Full
    ) {
        check_slot(slot_id);
        MtpDraftResult res{};
        res.start_pos = pos;
        res.end_pos = pos;
        if (K == 0u) return res;

        const bool do_sync = (has_sync_step && sync_h_4stream != nullptr);
        if (do_sync && sync_pos + 1u != pos) {
            throw std::invalid_argument("Mtp3Drafter::draft_k fused sync requires sync_pos + 1 == pos");
        }
        if (pos + K > cfg.max_seq_len) {
            throw std::runtime_error("Mtp3Drafter::draft_k exceeds max_seq_len");
        }
        if (!h_last_buf && !h_last_4stream) {
            throw std::invalid_argument("Mtp3Drafter::draft_k missing h_last_4stream / h_last_buf");
        }

        auto& sl = slots[slot_id];
        const uint32_t align_pos = do_sync ? sync_pos : pos;
        if (align_pos != sl.cur_seq_len) {
            rollback_slot_to(sl, align_pos);
        }

        ensure_scratch(1u, return_logits ? K : 1u, K + 1u);
        if (!h_last_buf) {
            std::memcpy([b_h_in contents], h_last_4stream, 8192u * sizeof(bf16_t));
            h_last_buf = (__bridge void*)b_h_in;
            h_last_off = 0ull;
        }
        if (do_sync) {
            ensure_sync_scratch(1u);
            std::memcpy([b_h_sync contents], sync_h_4stream, 8192u * sizeof(bf16_t));
            static_cast<int32_t*>([b_sync_tok_ids contents])[0] = sync_token;
            static_cast<int32_t*>([b_sync_kv_pos contents])[0] = static_cast<int32_t>(sync_pos);
            record_rope_positions(sl, sync_pos, 1u, nullptr);
        }

        const size_t vocab = static_cast<size_t>(model_cfg.vocab_size);
        const bool use_shortlist = has_shortlist && !return_logits;
        const bool use_lite_sub = (use_shortlist && profile == ModelProfile::Lite &&
                                   lite_core_vocab_size > 0u && b_lite_shortlist_ids != nil);
        id<MTLBuffer> active_sl_buf = use_lite_sub ? b_lite_shortlist_ids : b_shortlist_ids;
        const uint32_t active_core = use_lite_sub ? lite_core_vocab_size : core_vocab_size;
        uint32_t shortlist_extra = 0u;
        if (use_shortlist && !extra_vocab_ids.empty()) {
            const std::span<const int32_t> single_list[1] = {extra_vocab_ids};
            shortlist_extra = prepare_dynamic_extra(single_list, profile);
        }
        const uint32_t active_vocab = use_shortlist ? (active_core + shortlist_extra)
                                                    : static_cast<uint32_t>(vocab);
        const bool has_penalties = (sampling != nullptr &&
                                    (sampling->presence_penalty != 0.0f || sampling->repetition_penalty != 1.0f));
        const bool use_fused_gpu_greedy = (sampling == nullptr ||
                                           (sampling->temperature <= 0.0f && !has_penalties));
        const bool use_fused_gpu_stoch = (
            !use_fused_gpu_greedy &&
            !return_logits &&
            sampling != nullptr &&
            sampling->temperature > 0.0f &&
            !has_penalties &&
            sampling->top_k > 0 &&
            sampling->top_k <= static_cast<int32_t>(kGpuTopKStride)
        );

        const auto t0 = std::chrono::steady_clock::now();

        if (use_fused_gpu_greedy) {
            // ULTRA-FAST PATH: Encode optional fused 1-token sync + ALL K chained MTP steps +
            // GPU argmax (+ optional exact GPU logprob) into ONE SINGLE concurrent Metal CB!
            int32_t* tok_ids = static_cast<int32_t*>([b_tok_ids contents]);
            tok_ids[0] = committed_token;
            int32_t* kvp = static_cast<int32_t*>([b_kv_pos contents]);
            for (uint32_t k = 0; k < K; ++k) {
                kvp[k] = static_cast<int32_t>(pos + k);
            }
            record_rope_positions(sl, pos, K, nullptr);

            @autoreleasepool {
                id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)ctx->mtl_queue_raw();
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc =
                    [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                void* e_raw = (__bridge void*)enc;

                if (do_sync) {
                    encode_mtp_forward(
                        e_raw, sl,
                        (__bridge void*)b_h_sync, 0,
                        (__bridge void*)b_sync_tok_ids, 0,
                        (__bridge void*)b_sync_kv_pos, 0,
                        nullptr, 0,
                        1u, sync_pos,
                        /*run_head=*/false,
                        nullptr, 0,
                        false, 0u, profile
                    );
                    enc_barrier(e_raw);
                }

                for (uint32_t k = 0; k < K; ++k) {
                    void* step_h_buf = (k == 0u) ? h_last_buf : (__bridge void*)b_h_streams;
                    const uint64_t step_h_off = (k == 0u) ? h_last_off : 0ull;
                    // Reuse row 0 of b_logits_f32 when full logits are not requested to keep it hot in L2/SLC
                    const uint64_t logits_off = return_logits ? (uint64_t(k) * uint64_t(vocab) * 4ull) : 0ull;

                    encode_mtp_forward(
                        e_raw, sl,
                        step_h_buf, step_h_off,
                        (__bridge void*)b_tok_ids, uint64_t(k) * 4ull,
                        (__bridge void*)b_kv_pos, uint64_t(k) * 4ull,
                        nullptr, 0,
                        1u, pos + k,
                        /*run_head=*/true,
                        (__bridge void*)b_logits_f32, logits_off,
                        use_shortlist, shortlist_extra, profile
                    );
                    enc_barrier(e_raw);

                    // Argmax directly into b_tok_ids[k + 1] so step k + 1 reads it with zero CPU sync!
                    if (use_shortlist) {
                        qd->encode_argmax_mapped_f32(
                            e_raw,
                            (__bridge void*)b_logits_f32, logits_off,
                            (__bridge void*)active_sl_buf, 0,
                            (__bridge void*)b_tok_ids, uint64_t(k + 1u) * 4ull,
                            need_logprobs ? (__bridge void*)b_draft_max_vals : nullptr,
                            need_logprobs ? (uint64_t(k) * 4ull) : 0ull,
                            1u, active_vocab
                        );
                    } else {
                        qd->encode_argmax_f32(
                            e_raw,
                            (__bridge void*)b_logits_f32, logits_off,
                            (__bridge void*)b_tok_ids, uint64_t(k + 1u) * 4ull,
                            need_logprobs ? (__bridge void*)b_draft_max_vals : nullptr,
                            need_logprobs ? (uint64_t(k) * 4ull) : 0ull,
                            1u, active_vocab
                        );
                    }

                    if (need_logprobs) {
                        enc_barrier(e_raw);
                        // Compute exact log_softmax(logits)[draft_tok[k]] immediately while logits are hot in L2/SLC
                        md->encode_selected_logprob_f32(
                            e_raw,
                            (__bridge void*)b_logits_f32, logits_off,
                            (__bridge void*)b_tok_ids, uint64_t(k + 1u) * 4ull,
                            (__bridge void*)b_draft_max_vals, uint64_t(k) * 4ull,
                            (__bridge void*)b_draft_logprobs, uint64_t(k) * 4ull,
                            1u, active_vocab, use_shortlist
                        );
                    }

                    if (k + 1u < K) {
                        enc_barrier(e_raw);
                    }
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
            const int32_t* out_ids = static_cast<const int32_t*>([b_tok_ids contents]);
            const float* out_lp = need_logprobs ? static_cast<const float*>([b_draft_logprobs contents]) : nullptr;
            for (uint32_t k = 0; k < K; ++k) {
                res.draft_tokens[k] = out_ids[k + 1u];
                res.draft_logprobs[k] = need_logprobs ? out_lp[k] : 0.0f;
            }
            if (return_logits) {
                res.draft_logits.resize(size_t(K) * vocab);
                std::memcpy(res.draft_logits.data(), [b_logits_f32 contents], size_t(K) * vocab * 4u);
            }
        } else if (use_fused_gpu_stoch) {
            // ULTRA-FAST 1-CB FUSED STOCHASTIC PATH:
            // Pre-draw K uniform samples on CPU, then encode optional sync + ALL K chained MTP steps +
            // exact GPU Top-K/softmax/top-p/categorical sampling into ONE SINGLE Metal command buffer!
            std::mt19937_64 local_rng(sampling->seed);
            std::mt19937_64& active_rng = rng ? *rng : local_rng;
            std::uniform_real_distribution<double> u01(0.0, 1.0);

            int32_t* tok_ids = static_cast<int32_t*>([b_tok_ids contents]);
            tok_ids[0] = committed_token;
            int32_t* kvp = static_cast<int32_t*>([b_kv_pos contents]);
            float* rand_u = static_cast<float*>([b_topk_rand_u contents]);
            for (uint32_t k = 0; k < K; ++k) {
                kvp[k] = static_cast<int32_t>(pos + k);
                rand_u[k] = std::min(0.99999994f, static_cast<float>(u01(active_rng)));
            }
            record_rope_positions(sl, pos, K, nullptr);

            @autoreleasepool {
                id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)ctx->mtl_queue_raw();
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc =
                    [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                void* e_raw = (__bridge void*)enc;

                if (do_sync) {
                    encode_mtp_forward(
                        e_raw, sl,
                        (__bridge void*)b_h_sync, 0,
                        (__bridge void*)b_sync_tok_ids, 0,
                        (__bridge void*)b_sync_kv_pos, 0,
                        nullptr, 0,
                        1u, sync_pos,
                        /*run_head=*/false,
                        nullptr, 0,
                        false, 0u, profile
                    );
                    enc_barrier(e_raw);
                }

                for (uint32_t k = 0; k < K; ++k) {
                    void* step_h_buf = (k == 0u) ? h_last_buf : (__bridge void*)b_h_streams;
                    const uint64_t step_h_off = (k == 0u) ? h_last_off : 0ull;

                    encode_mtp_forward(
                        e_raw, sl,
                        step_h_buf, step_h_off,
                        (__bridge void*)b_tok_ids, uint64_t(k) * 4ull,
                        (__bridge void*)b_kv_pos, uint64_t(k) * 4ull,
                        nullptr, 0,
                        1u, pos + k,
                        /*run_head=*/true,
                        (__bridge void*)b_logits_f32, 0ull,
                        use_shortlist, shortlist_extra, profile
                    );
                    enc_barrier(e_raw);

                    qd->encode_topk_sample_f32(
                        e_raw,
                        (__bridge void*)b_logits_f32, 0ull,
                        use_shortlist ? (__bridge void*)active_sl_buf : nullptr, 0ull,
                        (__bridge void*)b_topk_rand_u, uint64_t(k) * sizeof(float),
                        nullptr, 0ull,
                        (__bridge void*)b_topk_ids, uint64_t(k) * uint64_t(kGpuTopKStride) * sizeof(int32_t),
                        (__bridge void*)b_topk_probs, uint64_t(k) * uint64_t(kGpuTopKStride) * sizeof(float),
                        (__bridge void*)b_topk_keep, uint64_t(k) * sizeof(uint32_t),
                        (__bridge void*)b_tok_ids, uint64_t(k + 1u) * sizeof(int32_t),
                        1u, active_vocab, active_vocab, kGpuTopKStride,
                        static_cast<uint32_t>(sampling->top_k),
                        /*do_sample=*/true,
                        sampling->temperature,
                        sampling->top_p
                    );

                    if (k + 1u < K) {
                        enc_barrier(e_raw);
                    }
                }

                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if ([cb status] != MTLCommandBufferStatusCompleted) {
                    NSError* err = [cb error];
                    std::string msg = err ? [[err localizedDescription] UTF8String] : "command buffer failed";
                    throw std::runtime_error("Mtp3Drafter draft_k (fused stochastic) failed: " + msg);
                }
            }

            sl.cur_seq_len = pos + K;
            res.end_pos = pos + K;
            res.draft_tokens.resize(K);
            res.draft_logprobs.resize(K);
            res.draft_dists.resize(K);

            const int32_t* out_ids = static_cast<const int32_t*>([b_tok_ids contents]);
            const int32_t* tk_ids = static_cast<const int32_t*>([b_topk_ids contents]);
            const float* tk_probs = static_cast<const float*>([b_topk_probs contents]);
            const uint32_t* tk_keep = static_cast<const uint32_t*>([b_topk_keep contents]);

            for (uint32_t k = 0; k < K; ++k) {
                const int32_t sampled = out_ids[k + 1u];
                res.draft_tokens[k] = sampled;
                const uint32_t keep = std::min<uint32_t>(tk_keep[k], kGpuTopKStride);
                auto& qd_k = res.draft_dists[k];
                qd_k.dense = false;
                qd_k.ids.resize(keep);
                qd_k.probs.resize(keep);
                const size_t base = size_t(k) * size_t(kGpuTopKStride);
                for (uint32_t j = 0; j < keep; ++j) {
                    qd_k.ids[j] = tk_ids[base + j];
                    qd_k.probs[j] = static_cast<double>(tk_probs[base + j]);
                }
                if (need_logprobs) {
                    const double p_s = qd_k.prob_of(sampled);
                    res.draft_logprobs[k] = static_cast<float>(std::log(std::max(p_s, 1e-30)));
                } else {
                    res.draft_logprobs[k] = 0.0f;
                }
            }
        } else {
            // Stochastic (or penalized greedy) path: sample each draft token from the exact filtered
            // distribution so verify_speculative() achieves 100% lossless target distribution parity!
            std::mt19937_64 local_rng(sampling->seed);
            std::mt19937_64& active_rng = rng ? *rng : local_rng;
            std::unordered_map<int32_t, int32_t> local_seen;
            const std::unordered_map<int32_t, int32_t>* active_seen = nullptr;
            if (has_penalties) {
                if (seen_counts) local_seen = *seen_counts;
                active_seen = &local_seen;
            }

            res.draft_tokens.reserve(K);
            res.draft_logprobs.reserve(K);
            if (sampling->temperature > 0.0f) res.draft_dists.reserve(K);
            if (return_logits) res.draft_logits.resize(size_t(K) * vocab);

            int32_t cur_tok = committed_token;
            for (uint32_t k = 0; k < K; ++k) {
                int32_t* tok_ids = static_cast<int32_t*>([b_tok_ids contents]);
                tok_ids[0] = cur_tok;
                int32_t* kvp = static_cast<int32_t*>([b_kv_pos contents]);
                kvp[0] = static_cast<int32_t>(pos + k);
                record_rope_positions(sl, pos + k, 1u, nullptr);

                void* step_h_buf = (k == 0u) ? h_last_buf : (__bridge void*)b_h_streams;
                const uint64_t step_h_off = (k == 0u) ? h_last_off : 0ull;

                @autoreleasepool {
                    id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)ctx->mtl_queue_raw();
                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc =
                        [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                    void* e_raw = (__bridge void*)enc;

                    if (k == 0u && do_sync) {
                        encode_mtp_forward(
                            e_raw, sl,
                            (__bridge void*)b_h_sync, 0,
                            (__bridge void*)b_sync_tok_ids, 0,
                            (__bridge void*)b_sync_kv_pos, 0,
                            nullptr, 0,
                            1u, sync_pos,
                            /*run_head=*/false,
                            nullptr, 0,
                            false, 0u, profile
                        );
                        enc_barrier(e_raw);
                    }

                    encode_mtp_forward(
                        e_raw, sl,
                        step_h_buf, step_h_off,
                        (__bridge void*)b_tok_ids, 0,
                        (__bridge void*)b_kv_pos, 0,
                        nullptr, 0,
                        1u, pos + k,
                        /*run_head=*/true,
                        (__bridge void*)b_logits_f32, 0,
                        use_shortlist, shortlist_extra, profile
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

                const float* row = static_cast<const float*>([b_logits_f32 contents]);
                const int32_t* id_map = use_shortlist
                                            ? static_cast<const int32_t*>([active_sl_buf contents])
                                            : nullptr;
                if (return_logits) {
                    std::memcpy(res.draft_logits.data() + size_t(k) * vocab, row, vocab * 4u);
                }

                int32_t sampled = 0;
                float lp = 0.0f;
                if (sampling->temperature <= 0.0f) {
                    // Penalized greedy: skip slow std::exp() loop (greedy verify never uses draft_logprobs!)
                    sampled = detail::greedy_argmax_penalized(row, active_vocab, *sampling, active_seen, id_map);
                    lp = 0.0f;
                } else {
                    auto q_dist = detail::build_filtered_distribution(row, active_vocab, *sampling, active_seen, id_map);
                    sampled = q_dist.sample(active_rng);
                    const double p_s = q_dist.prob_of(sampled);
                    lp = static_cast<float>(std::log(std::max(p_s, 1e-30)));
                    res.draft_dists.push_back(std::move(q_dist));
                }

                res.draft_tokens.push_back(sampled);
                res.draft_logprobs.push_back(lp);
                if (has_penalties) ++local_seen[sampled];
                cur_tok = sampled;
                sl.cur_seq_len = pos + k + 1u;
            }
            res.end_pos = pos + K;
        }

        const auto t1 = std::chrono::steady_clock::now();
        res.draft_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        return res;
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

    // On-the-fly startup weight quantization in ONE single MTLDispatchTypeConcurrent CB:
    //   - Optional 4-bit draft lm_head (either Core shortlist ~56 MB OR full 248K ~286 MB, 0 target KL!)
    //   - Optional 8-bit HC weights (6 BF16 matrices -> Private Affine8 g=64, ~25 MB -> ~13 MB!)
    impl_->b_lm_head_q4 = nil;
    impl_->b_lm_head_sb4 = nil;
    impl_->lm_head_a4 = {};
    impl_->has_shortlist = false;
    impl_->core_vocab_size = 0u;
    impl_->lite_core_vocab_size = 0u;
    impl_->core_vocab_ids.clear();
    impl_->core_vocab_mask.clear();
    impl_->lite_core_vocab_mask.clear();
    impl_->extra_dedup_mark.clear();
    impl_->b_shortlist_ids = nil;
    impl_->b_lite_shortlist_ids = nil;
    bool do_lm_head_q4 = false;
    bool do_lm_head_q4_indexed = false;
    if (impl_->cfg.use_affine4_draft_head &&
        impl_->lm_head.entry != nullptr &&
        (impl_->lm_head.entry->dtype == DType::AFFINE8_G64 ||
         impl_->lm_head.entry->dtype == DType::AFFINE8_PROG_G64) &&
        impl_->lm_head.entry->shape.size() == 2) {
        const uint32_t full_N = static_cast<uint32_t>(impl_->lm_head.entry->shape[0]);
        const uint32_t K = static_cast<uint32_t>(impl_->lm_head.entry->shape[1]);
        if (full_N > 0u && K > 0u && (K % 64u) == 0u) {
            if (!impl_->cfg.draft_vocab_core_ids.empty()) {
                impl_->core_vocab_mask.assign(full_N, 0u);
                impl_->extra_dedup_mark.assign(full_N, 0u);
                impl_->core_vocab_ids.reserve(impl_->cfg.draft_vocab_core_ids.size());
                for (int32_t id : impl_->cfg.draft_vocab_core_ids) {
                    if (id >= 0 && static_cast<uint32_t>(id) < full_N &&
                        impl_->core_vocab_mask[static_cast<size_t>(id)] == 0u) {
                        impl_->core_vocab_mask[static_cast<size_t>(id)] = 1u;
                        impl_->core_vocab_ids.push_back(id);
                    }
                }
                if (!impl_->core_vocab_ids.empty() && impl_->core_vocab_ids.size() < size_t(full_N)) {
                    const uint32_t V_core = static_cast<uint32_t>(impl_->core_vocab_ids.size());
                    const uint32_t max_ext = std::min<uint32_t>(
                        impl_->cfg.max_dynamic_extra_vocab,
                        full_N - V_core);
                    impl_->core_vocab_size = V_core;
                    impl_->max_extra_vocab = max_ext;
                    impl_->has_shortlist = true;
                    impl_->b_shortlist_ids = alloc_shared(dev, size_t(V_core + max_ext) * sizeof(int32_t));
                    std::memcpy([impl_->b_shortlist_ids contents],
                                impl_->core_vocab_ids.data(),
                                size_t(V_core) * sizeof(int32_t));
                    if (impl_->cfg.lite_core_vocab_size > 0u && impl_->cfg.lite_core_vocab_size <= V_core) {
                        const uint32_t V_lite = impl_->cfg.lite_core_vocab_size;
                        impl_->lite_core_vocab_size = V_lite;
                        impl_->lite_core_vocab_mask.assign(full_N, 0u);
                        for (uint32_t i = 0; i < V_lite; ++i) {
                            impl_->lite_core_vocab_mask[static_cast<size_t>(impl_->core_vocab_ids[i])] = 1u;
                        }
                        impl_->b_lite_shortlist_ids = alloc_shared(dev, size_t(V_lite + max_ext) * sizeof(int32_t));
                        std::memcpy([impl_->b_lite_shortlist_ids contents],
                                    impl_->core_vocab_ids.data(),
                                    size_t(V_lite) * sizeof(int32_t));
                    }
                    impl_->b_lm_head_q4 = alloc_private(dev, size_t(V_core) * (size_t(K) / 2u));
                    impl_->b_lm_head_sb4 = alloc_private(dev, size_t(V_core) * (size_t(K) / 64u) * 4u);
                    impl_->lm_head_a4.w_q4_buf = (__bridge void*)impl_->b_lm_head_q4;
                    impl_->lm_head_a4.w_sb_buf = (__bridge void*)impl_->b_lm_head_sb4;
                    impl_->lm_head_a4.w_q4_off = 0ull;
                    impl_->lm_head_a4.w_sb_off = 0ull;
                    impl_->lm_head_a4.N = V_core;
                    impl_->lm_head_a4.K = K;
                    do_lm_head_q4_indexed = true;
                }
            }
            if (!do_lm_head_q4_indexed) {
                impl_->b_lm_head_q4 = alloc_private(dev, size_t(full_N) * (size_t(K) / 2u));
                impl_->b_lm_head_sb4 = alloc_private(dev, size_t(full_N) * (size_t(K) / 64u) * 4u);
                impl_->lm_head_a4.w_q4_buf = (__bridge void*)impl_->b_lm_head_q4;
                impl_->lm_head_a4.w_sb_buf = (__bridge void*)impl_->b_lm_head_sb4;
                impl_->lm_head_a4.w_q4_off = 0ull;
                impl_->lm_head_a4.w_sb_off = 0ull;
                impl_->lm_head_a4.N = full_N;
                impl_->lm_head_a4.K = K;
                do_lm_head_q4 = true;
            }
        }
    }

    auto prep_hc_a8 = [&](const LoadedTensor& src,
                          __strong id<MTLBuffer>& q_buf,
                          __strong id<MTLBuffer>& sb_buf,
                          QuantizedAffine8Matrix& dst_a8) -> bool {
        q_buf = nil;
        sb_buf = nil;
        dst_a8 = {};
        if (!impl_->cfg.quantize_hc_affine8 ||
            src.entry == nullptr ||
            src.entry->dtype != DType::BF16 ||
            src.entry->shape.size() != 2) {
            return false;
        }
        const uint32_t N = static_cast<uint32_t>(src.entry->shape[0]);
        const uint32_t K = static_cast<uint32_t>(src.entry->shape[1]);
        if (N == 0u || K == 0u || (K % 64u) != 0u) return false;
        q_buf = alloc_private(dev, size_t(N) * size_t(K));
        sb_buf = alloc_private(dev, size_t(N) * (size_t(K) / 64u) * 4u);
        dst_a8.w_q_buf = (__bridge void*)q_buf;
        dst_a8.w_sb_buf = (__bridge void*)sb_buf;
        dst_a8.w_q_off = 0ull;
        dst_a8.w_sb_off = 0ull;
        dst_a8.N = N;
        dst_a8.K = K;
        return true;
    };

    const bool q_attn_di = prep_hc_a8(impl_->attn_hc.mix_down_inject,
                                      impl_->attn_hc.mix_down_inject_q,
                                      impl_->attn_hc.mix_down_inject_sb,
                                      impl_->attn_hc.mix_down_inject_a8);
    const bool q_attn_up = prep_hc_a8(impl_->attn_hc.mix_up,
                                      impl_->attn_hc.mix_up_q,
                                      impl_->attn_hc.mix_up_sb,
                                      impl_->attn_hc.mix_up_a8);
    const bool q_mlp_di  = prep_hc_a8(impl_->mlp_hc.mix_down_inject,
                                      impl_->mlp_hc.mix_down_inject_q,
                                      impl_->mlp_hc.mix_down_inject_sb,
                                      impl_->mlp_hc.mix_down_inject_a8);
    const bool q_mlp_up  = prep_hc_a8(impl_->mlp_hc.mix_up,
                                      impl_->mlp_hc.mix_up_q,
                                      impl_->mlp_hc.mix_up_sb,
                                      impl_->mlp_hc.mix_up_a8);
    const bool q_fin_di  = prep_hc_a8(impl_->final_mixer.mix_down_inject,
                                      impl_->final_mixer.mix_down_inject_q,
                                      impl_->final_mixer.mix_down_inject_sb,
                                      impl_->final_mixer.mix_down_inject_a8);
    const bool q_fin_up  = prep_hc_a8(impl_->final_mixer.mix_up,
                                      impl_->final_mixer.mix_up_q,
                                      impl_->final_mixer.mix_up_sb,
                                      impl_->final_mixer.mix_up_a8);

    if (do_lm_head_q4 || do_lm_head_q4_indexed ||
        q_attn_di || q_attn_up || q_mlp_di || q_mlp_up || q_fin_di || q_fin_up) {
        @autoreleasepool {
            id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)ctx.mtl_queue_raw();
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc =
                [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            void* e_raw = (__bridge void*)enc;

            if (do_lm_head_q4_indexed) {
                impl_->kd->encode_requant_affine8_to_affine4_indexed(
                    e_raw, impl_->lm_head, (__bridge void*)impl_->b_shortlist_ids, 0, impl_->lm_head_a4);
            } else if (do_lm_head_q4) {
                impl_->kd->encode_requant_affine8_to_affine4(e_raw, impl_->lm_head, impl_->lm_head_a4);
            }
            if (q_attn_di) {
                impl_->kd->encode_quantize_bf16_to_affine8(
                    e_raw, impl_->attn_hc.mix_down_inject, impl_->attn_hc.mix_down_inject_a8);
            }
            if (q_attn_up) {
                impl_->kd->encode_quantize_bf16_to_affine8(
                    e_raw, impl_->attn_hc.mix_up, impl_->attn_hc.mix_up_a8);
            }
            if (q_mlp_di) {
                impl_->kd->encode_quantize_bf16_to_affine8(
                    e_raw, impl_->mlp_hc.mix_down_inject, impl_->mlp_hc.mix_down_inject_a8);
            }
            if (q_mlp_up) {
                impl_->kd->encode_quantize_bf16_to_affine8(
                    e_raw, impl_->mlp_hc.mix_up, impl_->mlp_hc.mix_up_a8);
            }
            if (q_fin_di) {
                impl_->kd->encode_quantize_bf16_to_affine8(
                    e_raw, impl_->final_mixer.mix_down_inject, impl_->final_mixer.mix_down_inject_a8);
            }
            if (q_fin_up) {
                impl_->kd->encode_quantize_bf16_to_affine8(
                    e_raw, impl_->final_mixer.mix_up, impl_->final_mixer.mix_up_a8);
            }

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if ([cb status] != MTLCommandBufferStatusCompleted) {
                NSError* err = [cb error];
                std::string msg = err ? [[err localizedDescription] UTF8String] : "command buffer failed";
                throw std::runtime_error("Mtp3Drafter startup weight quantization failed: " + msg);
            }
        }
    }
    const uint32_t max_seq = impl_->cfg.max_seq_len;
    const uint32_t max_blocks = (max_seq + 3u) / 4u;

    impl_->slots.resize(impl_->cfg.max_slots);
    for (auto& sl : impl_->slots) {
        sl.k_cache = alloc_private(dev, uint64_t(max_seq) * 2 * 256 * 2);
        sl.v_cache = alloc_private(dev, uint64_t(max_seq) * 2 * 256 * 2);
        sl.idx_k_comp = alloc_private(dev, uint64_t(max_blocks) * 128 * 2);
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
bool Mtp3Drafter::has_vocab_shortlist() const noexcept { return impl_->has_shortlist; }
uint32_t Mtp3Drafter::core_shortlist_size() const noexcept { return impl_->core_vocab_size; }
bool Mtp3Drafter::is_in_core_shortlist(int32_t token_id) const noexcept {
    if (!impl_->has_shortlist || token_id < 0) return false;
    const size_t uid = static_cast<size_t>(token_id);
    return uid < impl_->core_vocab_mask.size() && impl_->core_vocab_mask[uid] != 0u;
}
uint32_t Mtp3Drafter::lite_core_shortlist_size() const noexcept { return impl_->lite_core_vocab_size; }
bool Mtp3Drafter::is_in_lite_core_shortlist(int32_t token_id) const noexcept {
    if (impl_->lite_core_vocab_size == 0u || token_id < 0) return false;
    const size_t uid = static_cast<size_t>(token_id);
    return uid < impl_->lite_core_vocab_mask.size() && impl_->lite_core_vocab_mask[uid] != 0u;
}
const QuantizedAffine4Matrix& Mtp3Drafter::shared_lm_head_a4() const noexcept { return impl_->lm_head_a4; }
const std::vector<int32_t>& Mtp3Drafter::core_vocab_ids() const noexcept { return impl_->core_vocab_ids; }

void Mtp3Drafter::reset(uint32_t slot_id) {
    impl_->check_slot(slot_id);
    auto& sl = impl_->slots[slot_id];
    sl.cur_seq_len = 0u;
    // Only reset the tiny unfinished 4-token indexer tail; k_cache, v_cache, idx_k_comp,
    // k_idx_raw_hist, and rope_pos_hist are strictly written before read for [0, cur_seq_len),
    // keeping unused 1M-context virtual pages unfaulted in macOS physical RAM!
    std::memset([sl.idx_tail_k contents], 0, [sl.idx_tail_k length]);
    std::memset([sl.idx_tail_pos contents], 0, [sl.idx_tail_pos length]);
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
    const int32_t* rope_pos_3d,
    ModelProfile profile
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

    std::vector<int32_t> chunk_r3d_buf;
    if (rope_pos_3d && M > chunk) {
        chunk_r3d_buf.resize(size_t(chunk) * 3u);
    }

    for (uint32_t off = 0; off < M; off += chunk) {
        const uint32_t c = std::min(chunk, M - off);
        std::memcpy([impl_->b_h_in contents], h_streams_4 + size_t(off) * 8192u, size_t(c) * 8192u * sizeof(bf16_t));
        const int32_t* chunk_r3d = nullptr;
        if (rope_pos_3d) {
            if (off == 0u && c == M) {
                chunk_r3d = rope_pos_3d;
            } else {
                // Properly slice axis-major [3, M] -> [3, c] (T, H, W planes separately!)
                std::memcpy(chunk_r3d_buf.data() + 0u * size_t(c),
                            rope_pos_3d + 0u * size_t(M) + size_t(off), size_t(c) * sizeof(int32_t));
                std::memcpy(chunk_r3d_buf.data() + 1u * size_t(c),
                            rope_pos_3d + 1u * size_t(M) + size_t(off), size_t(c) * sizeof(int32_t));
                std::memcpy(chunk_r3d_buf.data() + 2u * size_t(c),
                            rope_pos_3d + 2u * size_t(M) + size_t(off), size_t(c) * sizeof(int32_t));
                chunk_r3d = chunk_r3d_buf.data();
            }
        }
        prefill_mtp_gpu((__bridge void*)impl_->b_h_in, 0, next_tokens + off, c, past_len + off, slot_id, chunk_r3d, profile);
    }
}

void Mtp3Drafter::prefill_mtp_gpu(
    void* h_streams_buf,
    uint64_t h_streams_off,
    const int32_t* next_tokens,
    uint32_t M,
    uint32_t past_len,
    uint32_t slot_id,
    const int32_t* rope_pos_3d,
    ModelProfile profile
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
            // Properly copy axis-major [3, M] chunk [off..off+c) into [3, c]
            int32_t* dst_r3d = static_cast<int32_t*>([impl_->b_rope_3d contents]);
            std::memcpy(dst_r3d + 0u * size_t(c),
                        rope_pos_3d + 0u * size_t(M) + size_t(off), size_t(c) * sizeof(int32_t));
            std::memcpy(dst_r3d + 1u * size_t(c),
                        rope_pos_3d + 1u * size_t(M) + size_t(off), size_t(c) * sizeof(int32_t));
            std::memcpy(dst_r3d + 2u * size_t(c),
                        rope_pos_3d + 2u * size_t(M) + size_t(off), size_t(c) * sizeof(int32_t));
            r3d_buf = (__bridge void*)impl_->b_rope_3d;
            impl_->record_rope_positions(sl, cur_past, c, dst_r3d);
        } else {
            impl_->record_rope_positions(sl, cur_past, c, nullptr);
        }

        @autoreleasepool {
            id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)impl_->ctx->mtl_queue_raw();
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc =
                [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

            impl_->encode_mtp_forward(
                (__bridge void*)enc, sl,
                h_streams_buf, h_streams_off + uint64_t(off) * 8192ull * 2ull,
                (__bridge void*)impl_->b_tok_ids, 0,
                (__bridge void*)impl_->b_kv_pos, 0,
                r3d_buf, 0,
                c, cur_past,
                /*run_head=*/false,
                nullptr, 0,
                false, 0u, profile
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
    return impl_->draft_k_single_impl(
        h_last_4stream, nullptr, 0, committed_token, pos, K,
        return_logits, sampling, rng, seen_counts, slot_id,
        /*has_sync_step=*/false, nullptr, 0, 0, /*need_logprobs=*/true);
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
    return impl_->draft_k_single_impl(
        nullptr, h_last_buf, h_last_off, committed_token, pos, K,
        return_logits, sampling, rng, seen_counts, slot_id,
        /*has_sync_step=*/false, nullptr, 0, 0, /*need_logprobs=*/true);
}

std::vector<MtpDraftResult> Mtp3Drafter::draft_k_batch(std::span<const MtpBatchDraftItem> items) {
    std::vector<MtpDraftResult> results(items.size());
    if (items.empty()) return results;

    if (!impl_->initialized) {
        throw std::runtime_error("Mtp3Drafter is not initialized");
    }

    // Collect active items (k > 0) and validate slots/bounds/uniqueness
    std::vector<size_t> active_indices;
    std::vector<size_t> sync_indices;
    active_indices.reserve(items.size());
    sync_indices.reserve(items.size());
    uint32_t max_k = 0u;
    bool all_greedy_no_pen = true;
    bool all_fused_gpu_stoch = true;
    bool any_want_logits = false;
    bool any_gpu_h = false;
    bool any_need_logprobs = false;

    for (size_t idx = 0; idx < items.size(); ++idx) {
        const auto& it = items[idx];
        impl_->check_slot(it.slot_id);
        results[idx].start_pos = it.pos;
        results[idx].end_pos = it.pos;
        if (it.k == 0u) continue;

        if (!it.h_last_buf && !it.h_last_4stream) {
            throw std::invalid_argument("Mtp3Drafter::draft_k_batch item missing h_last_4stream / h_last_buf");
        }
        const bool do_sync = (it.has_sync_step && it.sync_h_4stream != nullptr);
        if (do_sync && it.sync_pos + 1u != it.pos) {
            throw std::invalid_argument("Mtp3Drafter::draft_k_batch fused sync requires sync_pos + 1 == pos");
        }
        if (it.pos + it.k > impl_->cfg.max_seq_len) {
            throw std::runtime_error("Mtp3Drafter::draft_k_batch exceeds max_seq_len");
        }
        for (size_t prev_idx : active_indices) {
            if (items[prev_idx].slot_id == it.slot_id) {
                throw std::invalid_argument("Mtp3Drafter::draft_k_batch duplicate slot_id in batch");
            }
        }

        active_indices.push_back(idx);
        if (do_sync) sync_indices.push_back(idx);
        max_k = std::max(max_k, it.k);
        const bool has_pen = (it.sampling != nullptr &&
                              (it.sampling->presence_penalty != 0.0f || it.sampling->repetition_penalty != 1.0f));
        const bool is_greedy_no_pen = (it.sampling == nullptr ||
                                       (it.sampling->temperature <= 0.0f && !has_pen));
        if (!is_greedy_no_pen) all_greedy_no_pen = false;
        const bool is_gpu_stoch = (it.sampling != nullptr &&
                                   it.sampling->temperature > 0.0f &&
                                   !has_pen &&
                                   it.sampling->top_k > 0 &&
                                   it.sampling->top_k <= static_cast<int32_t>(Impl::kGpuTopKStride));
        if (!is_gpu_stoch) all_fused_gpu_stoch = false;
        if (it.return_logits && !it.return_dists) any_want_logits = true;
        if (it.h_last_buf != nullptr) any_gpu_h = true;
        if (it.need_logprobs) any_need_logprobs = true;
    }

    if (active_indices.empty()) return results;

    // Single-slot fast path: preserve fused sync + need_logprobs without extra staging copies
    if (active_indices.size() == 1u) {
        const size_t idx = active_indices[0];
        const auto& it = items[idx];
        const bool want_logits = it.return_logits && !it.return_dists;
        results[idx] = impl_->draft_k_single_impl(
            it.h_last_4stream, it.h_last_buf, it.h_last_off,
            it.committed_token, it.pos, it.k,
            want_logits, it.sampling, it.rng, it.seen_counts, it.slot_id,
            it.has_sync_step, it.sync_h_4stream, it.sync_token, it.sync_pos,
            it.need_logprobs, it.extra_vocab_ids, it.profile);
        return results;
    }

    const uint32_t C = static_cast<uint32_t>(active_indices.size());
    const uint32_t C_sync = static_cast<uint32_t>(sync_indices.size());
    const ModelProfile batch_profile = items[active_indices[0]].profile;
    const size_t vocab = static_cast<size_t>(impl_->model_cfg.vocab_size);
    const bool use_shortlist = impl_->has_shortlist && !any_want_logits;
    const bool use_lite_sub = (use_shortlist && batch_profile == ModelProfile::Lite &&
                               impl_->lite_core_vocab_size > 0u && impl_->b_lite_shortlist_ids != nil);
    id<MTLBuffer> active_sl_buf = use_lite_sub ? impl_->b_lite_shortlist_ids : impl_->b_shortlist_ids;
    const uint32_t active_core = use_lite_sub ? impl_->lite_core_vocab_size : impl_->core_vocab_size;
    uint32_t shortlist_extra = 0u;
    if (use_shortlist) {
        std::vector<std::span<const int32_t>> extra_lists;
        extra_lists.reserve(C);
        for (uint32_t i = 0; i < C; ++i) {
            const auto& it = items[active_indices[i]];
            if (!it.extra_vocab_ids.empty()) extra_lists.push_back(it.extra_vocab_ids);
        }
        if (!extra_lists.empty()) {
            shortlist_extra = impl_->prepare_dynamic_extra(extra_lists, batch_profile);
        }
    }
    const uint32_t active_vocab = use_shortlist ? (active_core + shortlist_extra)
                                                : static_cast<uint32_t>(vocab);

    // Align every active slot's MTP QSA KV cache to sync_pos (if fused sync) or item.pos
    for (uint32_t i = 0; i < C; ++i) {
        const auto& it = items[active_indices[i]];
        auto& sl = impl_->slots[it.slot_id];
        const bool do_sync = (it.has_sync_step && it.sync_h_4stream != nullptr);
        const uint32_t align_pos = do_sync ? it.sync_pos : it.pos;
        if (align_pos != sl.cur_seq_len) {
            impl_->rollback_slot_to(sl, align_pos);
        }
    }

    // Prepare compact fused 1-token sync batch (M = C_sync <= C)
    std::vector<Impl::BatchSlotStep> sync_step_slots;
    if (C_sync > 0u) {
        impl_->ensure_sync_scratch(C_sync);
        sync_step_slots.resize(C_sync);
        auto* h_sync_dst = static_cast<bf16_t*>([impl_->b_h_sync contents]);
        auto* sync_toks = static_cast<int32_t*>([impl_->b_sync_tok_ids contents]);
        auto* sync_kvp = static_cast<int32_t*>([impl_->b_sync_kv_pos contents]);
        for (uint32_t s = 0; s < C_sync; ++s) {
            const auto& it = items[sync_indices[s]];
            auto& sl = impl_->slots[it.slot_id];
            std::memcpy(h_sync_dst + size_t(s) * 8192u, it.sync_h_4stream, 8192u * sizeof(bf16_t));
            sync_toks[s] = it.sync_token;
            sync_kvp[s] = static_cast<int32_t>(it.sync_pos);
            sync_step_slots[s].slot = &sl;
            sync_step_slots[s].past_len = it.sync_pos;
            sync_step_slots[s].active = true;
            impl_->record_rope_positions(sl, it.sync_pos, 1u, nullptr);
        }
    }

    const auto t0 = std::chrono::steady_clock::now();

    if (all_greedy_no_pen) {
        // ULTRA-FAST BATCHED PATH: Encode optional fused sync (M = C_sync) + ALL max_k chained MTP
        // steps across ALL C slots (M = C) into ONE SINGLE concurrent Metal command buffer!
        const uint32_t need_logits_rows = any_want_logits ? (C * max_k) : C;
        impl_->ensure_scratch(C, need_logits_rows, C * (max_k + 1u));

        // Upload CPU-backed h_last_4stream slices into b_h_in [C, 8192]
        auto* h_in_dst = static_cast<bf16_t*>([impl_->b_h_in contents]);
        auto* tok_ids = static_cast<int32_t*>([impl_->b_tok_ids contents]);
        auto* kvp = static_cast<int32_t*>([impl_->b_kv_pos contents]);

        for (uint32_t i = 0; i < C; ++i) {
            const auto& it = items[active_indices[i]];
            auto& sl = impl_->slots[it.slot_id];
            if (!it.h_last_buf) {
                std::memcpy(h_in_dst + size_t(i) * 8192u, it.h_last_4stream, 8192u * sizeof(bf16_t));
            }
            tok_ids[i] = it.committed_token;
            for (uint32_t k = 0; k < max_k; ++k) {
                kvp[size_t(k) * C + i] = (k < it.k) ? static_cast<int32_t>(it.pos + k) : 0;
            }
            impl_->record_rope_positions(sl, it.pos, it.k, nullptr);
        }

        std::vector<Impl::BatchSlotStep> step_slots(C);

        @autoreleasepool {
            id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)impl_->ctx->mtl_queue_raw();
            id<MTLCommandBuffer> cb = [queue commandBuffer];

            if (any_gpu_h) {
                id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                for (uint32_t i = 0; i < C; ++i) {
                    const auto& it = items[active_indices[i]];
                    if (it.h_last_buf != nullptr) {
                        [blit copyFromBuffer:(__bridge id<MTLBuffer>)it.h_last_buf
                                sourceOffset:it.h_last_off
                                    toBuffer:impl_->b_h_in
                           destinationOffset:NSUInteger(i) * 8192u * sizeof(bf16_t)
                                        size:8192u * sizeof(bf16_t)];
                    }
                }
                [blit endEncoding];
            }

            id<MTLComputeCommandEncoder> enc =
                [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            void* e_raw = (__bridge void*)enc;

            if (C_sync > 0u) {
                impl_->encode_mtp_forward_batch(
                    e_raw, sync_step_slots,
                    (__bridge void*)impl_->b_h_sync, 0,
                    (__bridge void*)impl_->b_sync_tok_ids, 0,
                    (__bridge void*)impl_->b_sync_kv_pos, 0,
                    /*run_head=*/false,
                    nullptr, 0,
                    false, 0u, batch_profile
                );
                Impl::enc_barrier(e_raw);
            }

            for (uint32_t k = 0; k < max_k; ++k) {
                for (uint32_t i = 0; i < C; ++i) {
                    const auto& it = items[active_indices[i]];
                    step_slots[i].slot = &impl_->slots[it.slot_id];
                    step_slots[i].past_len = it.pos + k;
                    step_slots[i].active = (k < it.k);
                }

                void* step_h_buf = (k == 0u) ? (__bridge void*)impl_->b_h_in
                                             : (__bridge void*)impl_->b_h_streams;
                const uint64_t tok_in_off = uint64_t(k) * uint64_t(C) * 4ull;
                const uint64_t tok_out_off = uint64_t(k + 1u) * uint64_t(C) * 4ull;
                const uint64_t kv_off = uint64_t(k) * uint64_t(C) * 4ull;
                const uint64_t lp_off = uint64_t(k) * uint64_t(C) * 4ull;
                const uint64_t logits_off = any_want_logits
                                                ? (uint64_t(k) * uint64_t(C) * uint64_t(vocab) * 4ull)
                                                : 0ull;

                impl_->encode_mtp_forward_batch(
                    e_raw, step_slots,
                    step_h_buf, 0,
                    (__bridge void*)impl_->b_tok_ids, tok_in_off,
                    (__bridge void*)impl_->b_kv_pos, kv_off,
                    /*run_head=*/true,
                    (__bridge void*)impl_->b_logits_f32, logits_off,
                    use_shortlist, shortlist_extra, batch_profile
                );
                Impl::enc_barrier(e_raw);

                if (use_shortlist) {
                    impl_->qd->encode_argmax_mapped_f32(
                        e_raw,
                        (__bridge void*)impl_->b_logits_f32, logits_off,
                        (__bridge void*)active_sl_buf, 0,
                        (__bridge void*)impl_->b_tok_ids, tok_out_off,
                        any_need_logprobs ? (__bridge void*)impl_->b_draft_max_vals : nullptr,
                        any_need_logprobs ? lp_off : 0ull,
                        C, active_vocab
                    );
                } else {
                    impl_->qd->encode_argmax_f32(
                        e_raw,
                        (__bridge void*)impl_->b_logits_f32, logits_off,
                        (__bridge void*)impl_->b_tok_ids, tok_out_off,
                        any_need_logprobs ? (__bridge void*)impl_->b_draft_max_vals : nullptr,
                        any_need_logprobs ? lp_off : 0ull,
                        C, active_vocab
                    );
                }

                if (any_need_logprobs) {
                    Impl::enc_barrier(e_raw);
                    impl_->md->encode_selected_logprob_f32(
                        e_raw,
                        (__bridge void*)impl_->b_logits_f32, logits_off,
                        (__bridge void*)impl_->b_tok_ids, tok_out_off,
                        (__bridge void*)impl_->b_draft_max_vals, lp_off,
                        (__bridge void*)impl_->b_draft_logprobs, lp_off,
                        C, active_vocab, use_shortlist
                    );
                }

                if (k + 1u < max_k) {
                    Impl::enc_barrier(e_raw);
                }
            }

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if ([cb status] != MTLCommandBufferStatusCompleted) {
                NSError* err = [cb error];
                std::string msg = err ? [[err localizedDescription] UTF8String] : "command buffer failed";
                throw std::runtime_error("Mtp3Drafter draft_k_batch (fused greedy) failed: " + msg);
            }
        }

        const int32_t* out_ids = static_cast<const int32_t*>([impl_->b_tok_ids contents]);
        const float* out_lp = any_need_logprobs
                                  ? static_cast<const float*>([impl_->b_draft_logprobs contents])
                                  : nullptr;
        const float* logits_base = any_want_logits
                                       ? static_cast<const float*>([impl_->b_logits_f32 contents])
                                       : nullptr;

        for (uint32_t i = 0; i < C; ++i) {
            const size_t idx = active_indices[i];
            const auto& it = items[idx];
            auto& sl = impl_->slots[it.slot_id];
            auto& res = results[idx];

            sl.cur_seq_len = it.pos + it.k;
            res.end_pos = it.pos + it.k;
            res.draft_tokens.resize(it.k);
            res.draft_logprobs.resize(it.k);
            const bool want_logits = it.return_logits && !it.return_dists;
            if (want_logits) res.draft_logits.resize(size_t(it.k) * vocab);

            for (uint32_t k = 0; k < it.k; ++k) {
                res.draft_tokens[k] = out_ids[size_t(k + 1u) * C + i];
                res.draft_logprobs[k] = any_need_logprobs ? out_lp[size_t(k) * C + i] : 0.0f;
                if (want_logits && logits_base) {
                    std::memcpy(res.draft_logits.data() + size_t(k) * vocab,
                                logits_base + (size_t(k) * C + i) * vocab,
                                vocab * 4u);
                }
            }
        }
    } else if (all_fused_gpu_stoch && !any_want_logits) {
        // ULTRA-FAST BATCHED 1-CB STOCHASTIC PATH:
        // Encode optional fused sync (M = C_sync) + ALL max_k chained stochastic MTP steps
        // across ALL C slots into ONE SINGLE Metal command buffer (ZERO 98K CPU scans!)
        impl_->ensure_scratch(C, C, C * (max_k + 1u));

        auto* h_in_dst = static_cast<bf16_t*>([impl_->b_h_in contents]);
        auto* tok_ids = static_cast<int32_t*>([impl_->b_tok_ids contents]);
        auto* kvp = static_cast<int32_t*>([impl_->b_kv_pos contents]);
        auto* rand_u = static_cast<float*>([impl_->b_topk_rand_u contents]);
        auto* rparams = static_cast<QsaPleDispatcher::RowSamplingParams*>([impl_->b_topk_row_params contents]);
        std::vector<std::mt19937_64> local_rngs(C);
        std::uniform_real_distribution<double> u01(0.0, 1.0);

        for (uint32_t i = 0; i < C; ++i) {
            const auto& it = items[active_indices[i]];
            auto& sl = impl_->slots[it.slot_id];
            if (!it.h_last_buf) {
                std::memcpy(h_in_dst + size_t(i) * 8192u, it.h_last_4stream, 8192u * sizeof(bf16_t));
            }
            tok_ids[i] = it.committed_token;
            local_rngs[i].seed(it.sampling->seed);
            std::mt19937_64& active_rng = it.rng ? *it.rng : local_rngs[i];
            rparams[i] = QsaPleDispatcher::RowSamplingParams{
                1.0f / std::max(it.sampling->temperature, 1e-6f),
                it.sampling->top_p,
                static_cast<uint32_t>(it.sampling->top_k),
                0u
            };
            for (uint32_t k = 0; k < max_k; ++k) {
                kvp[size_t(k) * C + i] = (k < it.k) ? static_cast<int32_t>(it.pos + k) : 0;
                rand_u[size_t(k) * C + i] =
                    (k < it.k) ? std::min(0.99999994f, static_cast<float>(u01(active_rng))) : 0.0f;
            }
            impl_->record_rope_positions(sl, it.pos, it.k, nullptr);
        }

        std::vector<Impl::BatchSlotStep> step_slots(C);

        @autoreleasepool {
            id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)impl_->ctx->mtl_queue_raw();
            id<MTLCommandBuffer> cb = [queue commandBuffer];

            if (any_gpu_h) {
                id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                for (uint32_t i = 0; i < C; ++i) {
                    const auto& it = items[active_indices[i]];
                    if (it.h_last_buf != nullptr) {
                        [blit copyFromBuffer:(__bridge id<MTLBuffer>)it.h_last_buf
                                sourceOffset:it.h_last_off
                                    toBuffer:impl_->b_h_in
                           destinationOffset:NSUInteger(i) * 8192u * sizeof(bf16_t)
                                        size:8192u * sizeof(bf16_t)];
                    }
                }
                [blit endEncoding];
            }

            id<MTLComputeCommandEncoder> enc =
                [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            void* e_raw = (__bridge void*)enc;

            if (C_sync > 0u) {
                impl_->encode_mtp_forward_batch(
                    e_raw, sync_step_slots,
                    (__bridge void*)impl_->b_h_sync, 0,
                    (__bridge void*)impl_->b_sync_tok_ids, 0,
                    (__bridge void*)impl_->b_sync_kv_pos, 0,
                    /*run_head=*/false,
                    nullptr, 0,
                    false, 0u, batch_profile
                );
                Impl::enc_barrier(e_raw);
            }

            for (uint32_t k = 0; k < max_k; ++k) {
                for (uint32_t i = 0; i < C; ++i) {
                    const auto& it = items[active_indices[i]];
                    step_slots[i].slot = &impl_->slots[it.slot_id];
                    step_slots[i].past_len = it.pos + k;
                    step_slots[i].active = (k < it.k);
                }

                void* step_h_buf = (k == 0u) ? (__bridge void*)impl_->b_h_in
                                             : (__bridge void*)impl_->b_h_streams;
                const uint64_t tok_in_off = uint64_t(k) * uint64_t(C) * 4ull;
                const uint64_t tok_out_off = uint64_t(k + 1u) * uint64_t(C) * 4ull;
                const uint64_t kv_off = uint64_t(k) * uint64_t(C) * 4ull;
                const uint64_t step_row_off = uint64_t(k) * uint64_t(C);

                impl_->encode_mtp_forward_batch(
                    e_raw, step_slots,
                    step_h_buf, 0,
                    (__bridge void*)impl_->b_tok_ids, tok_in_off,
                    (__bridge void*)impl_->b_kv_pos, kv_off,
                    /*run_head=*/true,
                    (__bridge void*)impl_->b_logits_f32, 0ull,
                    use_shortlist, shortlist_extra, batch_profile
                );
                Impl::enc_barrier(e_raw);

                impl_->qd->encode_topk_sample_f32(
                    e_raw,
                    (__bridge void*)impl_->b_logits_f32, 0ull,
                    use_shortlist ? (__bridge void*)active_sl_buf : nullptr, 0ull,
                    (__bridge void*)impl_->b_topk_rand_u, step_row_off * sizeof(float),
                    (__bridge void*)impl_->b_topk_row_params, 0ull,
                    (__bridge void*)impl_->b_topk_ids, step_row_off * uint64_t(Impl::kGpuTopKStride) * sizeof(int32_t),
                    (__bridge void*)impl_->b_topk_probs, step_row_off * uint64_t(Impl::kGpuTopKStride) * sizeof(float),
                    (__bridge void*)impl_->b_topk_keep, step_row_off * sizeof(uint32_t),
                    (__bridge void*)impl_->b_tok_ids, tok_out_off,
                    C, active_vocab, active_vocab, Impl::kGpuTopKStride,
                    Impl::kGpuTopKStride,
                    /*do_sample=*/true
                );

                if (k + 1u < max_k) {
                    Impl::enc_barrier(e_raw);
                }
            }

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if ([cb status] != MTLCommandBufferStatusCompleted) {
                NSError* err = [cb error];
                std::string msg = err ? [[err localizedDescription] UTF8String] : "command buffer failed";
                throw std::runtime_error("Mtp3Drafter draft_k_batch (fused stochastic) failed: " + msg);
            }
        }

        const int32_t* out_ids = static_cast<const int32_t*>([impl_->b_tok_ids contents]);
        const int32_t* tk_ids = static_cast<const int32_t*>([impl_->b_topk_ids contents]);
        const float* tk_probs = static_cast<const float*>([impl_->b_topk_probs contents]);
        const uint32_t* tk_keep = static_cast<const uint32_t*>([impl_->b_topk_keep contents]);

        for (uint32_t i = 0; i < C; ++i) {
            const size_t idx = active_indices[i];
            const auto& it = items[idx];
            auto& sl = impl_->slots[it.slot_id];
            auto& res = results[idx];

            sl.cur_seq_len = it.pos + it.k;
            res.end_pos = it.pos + it.k;
            res.draft_tokens.resize(it.k);
            res.draft_logprobs.resize(it.k);
            res.draft_dists.resize(it.k);

            for (uint32_t k = 0; k < it.k; ++k) {
                const size_t row_idx = size_t(k) * C + i;
                const int32_t sampled = out_ids[size_t(k + 1u) * C + i];
                res.draft_tokens[k] = sampled;
                const uint32_t keep = std::min<uint32_t>(tk_keep[row_idx], Impl::kGpuTopKStride);
                auto& qd_k = res.draft_dists[k];
                qd_k.dense = false;
                qd_k.ids.resize(keep);
                qd_k.probs.resize(keep);
                const size_t base = row_idx * size_t(Impl::kGpuTopKStride);
                for (uint32_t j = 0; j < keep; ++j) {
                    qd_k.ids[j] = tk_ids[base + j];
                    qd_k.probs[j] = static_cast<double>(tk_probs[base + j]);
                }
                if (it.need_logprobs) {
                    const double p_s = qd_k.prob_of(sampled);
                    res.draft_logprobs[k] = static_cast<float>(std::log(std::max(p_s, 1e-30)));
                } else {
                    res.draft_logprobs[k] = 0.0f;
                }
            }
        }
    } else {
        // Stochastic / penalized / mixed batched path: ONE M=C command buffer per k-step (K CBs instead of C*K!)
        impl_->ensure_scratch(C, C, C);

        auto* h_in_dst = static_cast<bf16_t*>([impl_->b_h_in contents]);
        std::vector<int32_t> cur_toks(C);
        std::vector<std::mt19937_64> local_rngs(C);
        std::vector<bool> has_pen(C, false);
        std::vector<std::unordered_map<int32_t, int32_t>> local_seens(C);
        std::vector<bool> want_logits(C, false);

        for (uint32_t i = 0; i < C; ++i) {
            const size_t idx = active_indices[i];
            const auto& it = items[idx];
            auto& res = results[idx];

            if (!it.h_last_buf) {
                std::memcpy(h_in_dst + size_t(i) * 8192u, it.h_last_4stream, 8192u * sizeof(bf16_t));
            }
            cur_toks[i] = it.committed_token;
            local_rngs[i].seed(it.sampling ? it.sampling->seed : 42ull);
            has_pen[i] = (it.sampling != nullptr &&
                          (it.sampling->presence_penalty != 0.0f || it.sampling->repetition_penalty != 1.0f));
            if (has_pen[i] && it.seen_counts) {
                local_seens[i] = *it.seen_counts;
            }
            want_logits[i] = it.return_logits && !it.return_dists;

            res.draft_tokens.reserve(it.k);
            res.draft_logprobs.reserve(it.k);
            if (it.sampling && it.sampling->temperature > 0.0f) {
                res.draft_dists.reserve(it.k);
            }
            if (want_logits[i]) {
                res.draft_logits.resize(size_t(it.k) * vocab);
            }
        }

        std::vector<Impl::BatchSlotStep> step_slots(C);

        for (uint32_t k = 0; k < max_k; ++k) {
            auto* tok_ids = static_cast<int32_t*>([impl_->b_tok_ids contents]);
            auto* kvp = static_cast<int32_t*>([impl_->b_kv_pos contents]);

            for (uint32_t i = 0; i < C; ++i) {
                const auto& it = items[active_indices[i]];
                auto& sl = impl_->slots[it.slot_id];
                const bool act = (k < it.k);
                tok_ids[i] = cur_toks[i];
                kvp[i] = act ? static_cast<int32_t>(it.pos + k) : 0;
                step_slots[i].slot = &sl;
                step_slots[i].past_len = it.pos + k;
                step_slots[i].active = act;
                if (act) {
                    impl_->record_rope_positions(sl, it.pos + k, 1u, nullptr);
                }
            }

            void* step_h_buf = (k == 0u) ? (__bridge void*)impl_->b_h_in
                                         : (__bridge void*)impl_->b_h_streams;

            @autoreleasepool {
                id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)impl_->ctx->mtl_queue_raw();
                id<MTLCommandBuffer> cb = [queue commandBuffer];

                if (k == 0u && any_gpu_h) {
                    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                    for (uint32_t i = 0; i < C; ++i) {
                        const auto& it = items[active_indices[i]];
                        if (it.h_last_buf != nullptr) {
                            [blit copyFromBuffer:(__bridge id<MTLBuffer>)it.h_last_buf
                                    sourceOffset:it.h_last_off
                                        toBuffer:impl_->b_h_in
                               destinationOffset:NSUInteger(i) * 8192u * sizeof(bf16_t)
                                            size:8192u * sizeof(bf16_t)];
                        }
                    }
                    [blit endEncoding];
                }

                id<MTLComputeCommandEncoder> enc =
                    [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                void* e_raw = (__bridge void*)enc;

                if (k == 0u && C_sync > 0u) {
                    impl_->encode_mtp_forward_batch(
                        e_raw, sync_step_slots,
                        (__bridge void*)impl_->b_h_sync, 0,
                        (__bridge void*)impl_->b_sync_tok_ids, 0,
                        (__bridge void*)impl_->b_sync_kv_pos, 0,
                        /*run_head=*/false,
                        nullptr, 0,
                        false, 0u, batch_profile
                    );
                    Impl::enc_barrier(e_raw);
                }

                impl_->encode_mtp_forward_batch(
                    e_raw, step_slots,
                    step_h_buf, 0,
                    (__bridge void*)impl_->b_tok_ids, 0,
                    (__bridge void*)impl_->b_kv_pos, 0,
                    /*run_head=*/true,
                    (__bridge void*)impl_->b_logits_f32, 0,
                    use_shortlist, shortlist_extra, batch_profile
                );
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if ([cb status] != MTLCommandBufferStatusCompleted) {
                    NSError* err = [cb error];
                    std::string msg = err ? [[err localizedDescription] UTF8String] : "command buffer failed";
                    throw std::runtime_error("Mtp3Drafter draft_k_batch (stochastic) failed: " + msg);
                }
            }

            const float* logits_base = static_cast<const float*>([impl_->b_logits_f32 contents]);
            const int32_t* id_map = use_shortlist
                                        ? static_cast<const int32_t*>([active_sl_buf contents])
                                        : nullptr;
            const SamplingParams default_greedy{};

            for (uint32_t i = 0; i < C; ++i) {
                const size_t idx = active_indices[i];
                const auto& it = items[idx];
                if (k >= it.k) continue;

                auto& sl = impl_->slots[it.slot_id];
                auto& res = results[idx];
                const float* row = logits_base + size_t(i) * size_t(active_vocab);

                if (want_logits[i]) {
                    std::memcpy(res.draft_logits.data() + size_t(k) * vocab, row, vocab * 4u);
                }

                const std::unordered_map<int32_t, int32_t>* active_seen =
                    has_pen[i] ? &local_seens[i] : nullptr;
                int32_t sampled = 0;
                float lp = 0.0f;

                if (!it.sampling || it.sampling->temperature <= 0.0f) {
                    const SamplingParams& sp = it.sampling ? *it.sampling : default_greedy;
                    sampled = detail::greedy_argmax_penalized(row, active_vocab, sp, active_seen, id_map);
                    lp = 0.0f;
                } else {
                    std::mt19937_64& active_rng = it.rng ? *it.rng : local_rngs[i];
                    auto q_dist = detail::build_filtered_distribution(row, active_vocab, *it.sampling, active_seen, id_map);
                    sampled = q_dist.sample(active_rng);
                    const double p_s = q_dist.prob_of(sampled);
                    lp = static_cast<float>(std::log(std::max(p_s, 1e-30)));
                    res.draft_dists.push_back(std::move(q_dist));
                }

                res.draft_tokens.push_back(sampled);
                res.draft_logprobs.push_back(lp);
                if (has_pen[i]) ++local_seens[i][sampled];
                cur_toks[i] = sampled;
                sl.cur_seq_len = it.pos + k + 1u;
            }
        }

        for (uint32_t i = 0; i < C; ++i) {
            const size_t idx = active_indices[i];
            results[idx].end_pos = items[idx].pos + items[idx].k;
        }
    }

    const double elapsed_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
    for (uint32_t i = 0; i < C; ++i) {
        results[active_indices[i]].draft_ms = elapsed_ms;
    }
    return results;
}

} // namespace hm
