#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dispatch/dispatch.h>
#include <malloc/malloc.h>

#include "hm/config.hpp"
#include "hm/logging.hpp"
#include "hm/quant_spec.hpp"
#include "hm/server_backend.hpp"
#include "hm/structured_output.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <sys/mman.h>
#include <thread>
#include <unordered_map>
#include <vector>

namespace hm {
namespace {

constexpr int32_t kImageTokenId = 248056;
constexpr int32_t kEosTokenId = 248044;
constexpr int32_t kImEndTokenId = 248046;
constexpr uint32_t kAnchorMagic = 0x414D4851u; // "QHMA"
constexpr uint32_t kAnchorVersion = 1u;

struct AnchorHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t seq_len;
    int32_t rope_delta;
    int32_t ple_prev_0;
    int32_t ple_prev_1;
    uint32_t num_gdn;
    uint32_t num_qsa;
};
static_assert(sizeof(AnchorHeader) == 32);

struct GdnConvBatchedRingArgs {
    uint32_t num_slots;
    uint32_t conv_dim;
    uint32_t src_stride;
    uint32_t kernel_sz;
    uint32_t conv_state_stride;
    uint32_t ring_stride;
    uint32_t save_hist;
    uint32_t _pad0;
};
static_assert(sizeof(GdnConvBatchedRingArgs) == 32);

struct GdnStepBatchedRingArgs {
    uint32_t num_slots;
    uint32_t num_k_heads;
    uint32_t num_v_heads;
    uint32_t head_dim;
    uint32_t conv_dim;
    uint32_t ab_stride;
    uint32_t state_slot_stride;
    float eps;
    uint32_t ring_stride;
    uint32_t save_hist;
    uint32_t _pad0;
    uint32_t _pad1;
};
static_assert(sizeof(GdnStepBatchedRingArgs) == 48);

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

id<MTLBuffer> alloc_shared(id<MTLDevice> dev, size_t nbytes) {
    id<MTLBuffer> b = [dev newBufferWithLength:std::max<size_t>(nbytes, 64)
                                       options:MTLResourceStorageModeShared];
    if (!b) throw std::runtime_error("Metal buffer allocation failed (" + std::to_string(nbytes) + " bytes)");
    return b;
}

id<MTLBuffer> alloc_private(id<MTLDevice> dev, size_t nbytes) {
    id<MTLBuffer> b = [dev newBufferWithLength:std::max<size_t>(nbytes, 64)
                                       options:MTLResourceStorageModePrivate];
    if (!b) throw std::runtime_error("Metal private buffer allocation failed (" + std::to_string(nbytes) + " bytes)");
    return b;
}

// Unified-memory KvPageStorageAdapter storing 10-layer Trellis-KV + 10-layer QSA idx_k_comp per 64-tok page.
class BatchTrellisKvStorageAdapter final : public KvPageStorageAdapter {
public:
    BatchTrellisKvStorageAdapter(TrellisKvPool* pool, uint32_t idx_blocks_per_page = 16, uint32_t idx_dim = 128)
        : pool_(pool),
          num_layers_(pool->config().num_layers),
          max_pages_(pool->config().max_pages),
          idx_bytes_per_layer_(size_t(idx_blocks_per_page) * size_t(idx_dim) * sizeof(bf16_t)),
          idx_bytes_all_layers_(size_t(num_layers_) * idx_bytes_per_layer_),
          kv_bytes_all_layers_(pool->page_bytes()),
          total_page_bytes_(kv_bytes_all_layers_ + idx_bytes_all_layers_),
          idx_pool_bytes_(std::max<size_t>(size_t(max_pages_) * idx_bytes_all_layers_, 4096u)) {
        // Direct anonymous mmap: zero physical RAM faulted until pages are written,
        // and munmap() returns 100% of pages straight to macOS on idle unload!
        void* p = ::mmap(nullptr, idx_pool_bytes_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        if (p == MAP_FAILED) {
            throw std::bad_alloc();
        }
        idx_k_pool_ = static_cast<uint8_t*>(p);
    }

    ~BatchTrellisKvStorageAdapter() override {
        if (idx_k_pool_) {
            ::munmap(idx_k_pool_, idx_pool_bytes_);
            idx_k_pool_ = nullptr;
        }
    }

    size_t page_bytes() const noexcept { return total_page_bytes_; }
    size_t idx_bytes_per_layer() const noexcept { return idx_bytes_per_layer_; }

    uint8_t* idx_page_layer_ptr(uint32_t page_id, uint32_t layer) noexcept {
        return idx_k_pool_ + size_t(page_id) * idx_bytes_all_layers_ + size_t(layer) * idx_bytes_per_layer_;
    }

    const uint8_t* idx_page_layer_ptr(uint32_t page_id, uint32_t layer) const noexcept {
        return idx_k_pool_ + size_t(page_id) * idx_bytes_all_layers_ + size_t(layer) * idx_bytes_per_layer_;
    }

    void read_page_bytes(uint32_t page_id, void* dst, size_t byte_len) override {
        if (page_id >= max_pages_ || byte_len != total_page_bytes_) {
            throw std::out_of_range("BatchTrellisKvStorageAdapter::read_page_bytes invalid page or size");
        }
        auto* out = static_cast<uint8_t*>(dst);
        const auto* kv_base = static_cast<const uint8_t*>(pool_->pool_host_ptr());
        const size_t lbytes = pool_->page_bytes_per_layer();
        for (uint32_t l = 0; l < num_layers_; ++l) {
            std::memcpy(out + size_t(l) * lbytes, kv_base + pool_->page_byte_offset(l, page_id), lbytes);
        }
        std::memcpy(out + kv_bytes_all_layers_,
                    idx_k_pool_ + size_t(page_id) * idx_bytes_all_layers_,
                    idx_bytes_all_layers_);
    }

    void write_page_bytes(uint32_t page_id, const void* src, size_t byte_len) override {
        if (page_id >= max_pages_ || byte_len != total_page_bytes_) {
            throw std::out_of_range("BatchTrellisKvStorageAdapter::write_page_bytes invalid page or size");
        }
        const auto* in = static_cast<const uint8_t*>(src);
        auto* kv_base = static_cast<uint8_t*>(pool_->pool_host_ptr());
        const size_t lbytes = pool_->page_bytes_per_layer();
        for (uint32_t l = 0; l < num_layers_; ++l) {
            std::memcpy(kv_base + pool_->page_byte_offset(l, page_id), in + size_t(l) * lbytes, lbytes);
        }
        std::memcpy(idx_k_pool_ + size_t(page_id) * idx_bytes_all_layers_,
                    in + kv_bytes_all_layers_,
                    idx_bytes_all_layers_);
    }

private:
    TrellisKvPool* pool_ = nullptr;
    uint32_t num_layers_ = 0;
    uint32_t max_pages_ = 0;
    size_t idx_bytes_per_layer_ = 0;
    size_t idx_bytes_all_layers_ = 0;
    size_t kv_bytes_all_layers_ = 0;
    size_t total_page_bytes_ = 0;
    size_t idx_pool_bytes_ = 0;
    uint8_t* idx_k_pool_ = nullptr;
};

struct GdnWeights {
    LoadedTensor in_proj_qkvz;
    LoadedTensor in_proj_ab;
    LoadedTensor conv_w;
    LoadedTensor a_log;
    LoadedTensor dt_bias;
    LoadedTensor norm_w;
    LoadedTensor out_proj;
};

struct QsaWeights {
    LoadedTensor qkv_idx_proj;
    LoadedTensor q_norm;
    LoadedTensor k_norm;
    LoadedTensor q_idx_norm;
    LoadedTensor k_idx_norm;
    LoadedTensor o_proj;
};

struct HcWeights {
    LoadedTensor hc_norm;
    LoadedTensor mix_down_inject;
    LoadedTensor mix_up;
    QuantizedAffine8Matrix mix_down_inject_a8{};
    QuantizedAffine8Matrix mix_up_a8{};
};

struct TrunkLayerWeights {
    bool is_full_attn = false;
    int sub_idx = 0;
    HcWeights attn_hc;
    HcWeights mlp_hc;
    GdnWeights gdn;
    QsaWeights qsa;
    LoadedTensor shared_gate_up;
    LoadedTensor shared_down;
    LoadedTensor moe_gate;
    LoadedTensor moe_shared_gate;
    LoadedTensor moe_experts_gu;
    LoadedTensor moe_experts_dn;
};

struct PleWeights {
    bool present = false;
    int layer_id = 1;
    LoadedTensor multipliers;
    LoadedTensor vocab_sizes;
    LoadedTensor offsets;
    LoadedTensor table;
    LoadedTensor kv_proj;
    LoadedTensor norm_key;
    LoadedTensor norm_query;
    LoadedTensor norm_conv;
    LoadedTensor conv_w;
};

struct GdnPoolLayer {
    id<MTLBuffer> conv_state_pool = nil; // [max_slots * gdn_ring_stride, 8192 * 3] bf16
    id<MTLBuffer> s_state_pool = nil;    // [max_slots * gdn_ring_stride, 32 * 128 * 128] float
};

struct SlotQsaLayerState {
    id<MTLBuffer> idx_k_comp = nil;   // [max_blocks, 128] bf16
    id<MTLBuffer> idx_tail_k = nil;   // [4, 128] bf16
    id<MTLBuffer> idx_tail_pos = nil; // [4, 3] int32

    // Pre-verify snapshot for exact 1 us rollback on MTP rejection
    std::vector<bf16_t> pre_tail_k;     // [4 * 128]
    std::vector<int32_t> pre_tail_pos;  // [4 * 3]
    std::vector<bf16_t> verify_k_raw;   // [4 * 128]

    QsaLayerCache view(id<MTLBuffer> tmp_k, id<MTLBuffer> tmp_v,
                       uint64_t tmp_k_off = 0, uint64_t tmp_v_off = 0) const {
        return QsaLayerCache{
            (__bridge void*)tmp_k, tmp_k_off,
            (__bridge void*)tmp_v, tmp_v_off,
            (__bridge void*)idx_k_comp, 0,
            (__bridge void*)idx_tail_k, 0,
            (__bridge void*)idx_tail_pos, 0,
        };
    }
};

struct BatchSlotState {
    uint32_t seq_len = 0;
    int32_t rope_delta = 0;
    uint32_t gdn_ring_idx = 0;  // Active GDN ring slice in [0, gdn_ring_stride - 1]
    uint32_t mtp_kv_origin = 0; // PrefixCache matched_tokens where MTP KV starts at 0
    bool has_last_h4 = false;
    std::vector<bf16_t> last_h4; // [8192] BF16 post-L39 4-stream hidden for MTP3

    // PLE recurrent state
    int32_t ple_prev_tokens[2] = {kEosTokenId, kEosTokenId};
    id<MTLBuffer> ple_conv_state = nil; // [8192, 9] bf16

    // Pre-verify PLE rollback snapshot
    int32_t pre_ple_prev[2] = {kEosTokenId, kEosTokenId};
    std::vector<bf16_t> pre_ple_conv; // [8192 * 9]
    std::vector<bf16_t> verify_ple_gnorm; // [4 * 8192]
    std::vector<int32_t> verify_tokens;   // [1..4] ([committed, draft_0..K-1])
    std::vector<bf16_t> verify_h4;        // [4 * 8192]
    uint32_t verify_past_len = 0;
    uint32_t verify_num_tokens = 0;

    // QSA per-layer states & active page table
    std::vector<SlotQsaLayerState> qsa;
    uint32_t idx_blocks_cap = 0;
    uint32_t max_slot_pages = 0;
    std::vector<uint32_t> page_ids;
    std::vector<uint32_t> synced_pages;
    bool synced_disjoint_range = false;
    id<MTLBuffer> b_page_table = nil;
    uint32_t saved_idx_pages = 0;

    // Optional attached multimodal prompt data
    uint64_t bound_request_id = 0;
    bool has_multimodal = false;
    HeavyMetalBatchEngine::SlotMultimodalInput mm;

    // Prompt-augmented dynamic MTP3 shortlist (unique tokens outside Core 48K)
    std::vector<int32_t> mtp_extra_vocab_ids;
    std::unordered_set<int32_t> mtp_extra_vocab_set;
    size_t mtp_extra_scanned_prompt = 0;
};

} // namespace

// ============================================================================
// HeavyMetalBatchEngine::Impl
// ============================================================================

struct HeavyMetalBatchEngine::Impl {
    ServerEngineConfig cfg;
    std::unique_ptr<MetalContext> ctx;
    HmqModelLoader loader;
    Qwen4Tokenizer tokenizer;
    std::unique_ptr<KernelDispatcher> kd;
    std::unique_ptr<QsaPleDispatcher> qd;
    std::unique_ptr<TrellisKvPool> trellis_pool;
    std::unique_ptr<BatchTrellisKvStorageAdapter> kv_storage;
    std::unique_ptr<PrefixCache> prefix_cache;
    std::unique_ptr<Mtp3Drafter> mtp_drafter;
    std::unique_ptr<VisionEncoder> vision_encoder;

    LoadedTensor embed_tokens;
    LoadedTensor lm_head;
    // Lite trunk Core 48K 4-bit lm_head (+0 B weight RAM when shared with Mtp3Drafter!) + prompt-unique dynamic shortlist
    QuantizedAffine4Matrix lite_head_a4{};
    id<MTLBuffer> b_lite_head_q4_owned = nil; // Only allocated if Mtp3Drafter does not own shared Core 48K prefix
    id<MTLBuffer> b_lite_head_sb_owned = nil;
    std::vector<int32_t> lite_core_ids;
    std::vector<uint8_t> lite_core_mask;      // [vocab_size] 1 if in Lite Core 48K shortlist
    id<MTLBuffer> b_lite_shortlist_ids = nil; // Shared [lite_core_ids.size() + kMaxLiteExtraVocab] int32
    id<MTLBuffer> b_lite_logits_f32 = nil;    // Shared [lite_logits_cap, lite_core_ids.size() + kMaxLiteExtraVocab] float
    uint32_t lite_logits_cap = 0;
    uint32_t last_lite_active_v = 0;          // Active shortlist vocab stride of most recent Lite forward
    bool last_used_lite_head = false;         // Whether most recent forward wrote compact Lite shortlist logits
    static constexpr uint32_t kMaxLiteExtraVocab = 4096u;
    static constexpr uint32_t kGpuTopKStride = 64u;
    id<MTLBuffer> b_hc_a8_pool = nil; // Single contiguous Private pool for all 81 HC AFFINE8_G64 W_q + W_sb
    HcWeights final_mixer;
    PleWeights ple;
    std::vector<TrunkLayerWeights> layers;
    uint32_t num_gdn_layers = 0;
    uint32_t num_qsa_layers = 0;

    // Eagerly cached GDN ring PSOs (lock-free dispatch in encode_gdn_batched_layer)
    void* pso_gdn_conv1d_silu_batched_ring = nullptr;
    void* pso_gdn_delta_recurrent_batched_ring = nullptr;
    void* pso_gdn_rmsnorm_gated = nullptr;

    // Multi-slot state storage (C = 1..8) with zero-copy 4-ring speculative GDN rollback
    uint32_t gdn_ring_stride = 1; // 4 when mtp3_enabled, 1 otherwise
    std::vector<GdnPoolLayer> gdn_pools;
    std::vector<BatchSlotState> slots;

    // Thread-safe lazy initialization of VisionEncoder
    std::mutex vision_mu;

    // Pending multimodal payloads keyed by request_id (thread-safe handoff from HTTP threads)
    std::mutex mm_mu;
    std::unordered_map<uint64_t, SlotMultimodalInput> pending_mm;

    // Scratch buffers sized for max_m = max(prefill_chunk, 32)
    uint32_t scratch_max_m = 0;
    uint32_t logits_cap = 0;
    uint32_t mtp_stitch_cap = 0;
    id<MTLBuffer> b_tok_ids = nil;
    id<MTLBuffer> b_kv_pos = nil;
    id<MTLBuffer> b_tmp_kv_pos = nil;
    id<MTLBuffer> b_rope_3d = nil;       // [3, cap] (or per-slot packed in decode)
    id<MTLBuffer> b_slot_ids = nil;      // [16] uint32
    id<MTLBuffer> b_slot_rings = nil;    // [16] uint32 (active GDN ring slice per batch item)
    id<MTLBuffer> b_slot_offsets = nil;  // [16] uint32
    id<MTLBuffer> b_h_streams = nil;     // [cap, 8192] bf16 (Shared: vision scatter & last_h4/verify_h4 reads)
    id<MTLBuffer> b_mtp_stitch = nil;    // [mtp_stitch_cap, 8192] bf16 (Shared: multi-chunk MTP3 prefill stitch)
    id<MTLBuffer> b_h_norm = nil;        // Private
    id<MTLBuffer> b_hc_down_act = nil;   // Private
    id<MTLBuffer> b_hc_inj_w = nil;      // Private
    id<MTLBuffer> b_x_mid = nil;         // Private
    id<MTLBuffer> b_blk_out = nil;       // Private
    id<MTLBuffer> b_attn_out = nil;      // Private
    id<MTLBuffer> b_proj_big = nil;      // Private
    id<MTLBuffer> b_gdn_ab = nil;        // Private
    id<MTLBuffer> b_gdn_qkv_conv = nil;  // Private
    id<MTLBuffer> b_gdn_core = nil;      // Private
    id<MTLBuffer> b_ple_embed = nil;     // Shared: CPU PLE gather write
    id<MTLBuffer> b_ple_gval = nil;      // Private
    id<MTLBuffer> b_ple_gnorm = nil;     // Shared: CPU reads verify_ple_gnorm for rollback
    id<MTLBuffer> b_sh_gu = nil;         // Private
    id<MTLBuffer> b_sh_mid = nil;        // Private
    id<MTLBuffer> b_sh_out = nil;        // Private
    id<MTLBuffer> b_logits_f32 = nil;    // Shared: zero-copy target_logits_view / last_logits_view
    id<MTLBuffer> b_argmax_ids = nil;    // Shared: GPU hm_argmax_f32 token IDs
    id<MTLBuffer> b_topk_ids = nil;      // Shared: [logits_cap * 64] GPU sorted top-K orig vocab IDs
    id<MTLBuffer> b_topk_vals = nil;     // Shared: [logits_cap * 64] GPU sorted top-K raw logits
    id<MTLBuffer> b_topk_keep = nil;     // Shared: [logits_cap] GPU top-K count per row (0 = overflow/fallback)
    id<MTLBuffer> b_topk_row_params = nil; // Shared: [logits_cap] per-row top-K params for mixed C>1 batches

    // QSA scratch
    id<MTLBuffer> b_qsa_q = nil;
    id<MTLBuffer> b_qsa_gate = nil;
    id<MTLBuffer> b_qsa_k_tmp = nil;
    id<MTLBuffer> b_qsa_v_tmp = nil;
    id<MTLBuffer> b_qsa_qidx = nil;
    std::vector<id<MTLBuffer>> b_qsa_kidx_raw; // [10] each [cap, 128] bf16 (keeps all 10L for exact rollback!)
    id<MTLBuffer> b_qsa_topk = nil;            // [cap, 513] int32
    id<MTLBuffer> b_qsa_idx_scores = nil;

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

    VisionEncoder& ensure_vision() {
        std::lock_guard<std::mutex> lk(vision_mu);
        if (!vision_encoder) {
            if (loader.manifest().config.vision_depth == 0) {
                throw std::runtime_error(
                    "Vision encoder weights are not present in this checkpoint (converted with --no-vision)");
            }
            VisionEncoderConfig vcfg;
            if (!cfg.vision_cache_dir.empty()) vcfg.cache.disk_cache_dir = cfg.vision_cache_dir;
            vision_encoder = std::make_unique<VisionEncoder>(*ctx, loader, vcfg);
        }
        return *vision_encoder;
    }

    void build_hc_affine8_pool() {
        struct QuantItem {
            const LoadedTensor* src;
            QuantizedAffine8Matrix* dst;
        };
        std::vector<QuantItem> items;
        items.reserve(layers.size() * 4u + 2u);
        uint64_t total_bytes = 0;

        auto plan_tensor = [&](const LoadedTensor& src, QuantizedAffine8Matrix& dst) {
            dst = QuantizedAffine8Matrix{};
            if (!src.entry || src.entry->dtype != DType::BF16 || src.entry->shape.size() != 2) return;
            const uint32_t N = static_cast<uint32_t>(src.entry->shape[0]);
            const uint32_t K = static_cast<uint32_t>(src.entry->shape[1]);
            if (N == 0u || K == 0u || (K % kGroupSize) != 0u) return;
            const uint64_t q_bytes = uint64_t(N) * uint64_t(K);
            const uint64_t sb_bytes = uint64_t(N) * uint64_t(K / kGroupSize) * sizeof(AffineScaleBias);
            dst.w_q_off = total_bytes;
            total_bytes = static_cast<uint64_t>(align_up(static_cast<size_t>(total_bytes + q_bytes), kTensorAlign));
            dst.w_sb_off = total_bytes;
            total_bytes = static_cast<uint64_t>(align_up(static_cast<size_t>(total_bytes + sb_bytes), kTensorAlign));
            dst.N = N;
            dst.K = K;
            items.push_back(QuantItem{&src, &dst});
        };

        for (auto& lw : layers) {
            plan_tensor(lw.attn_hc.mix_down_inject, lw.attn_hc.mix_down_inject_a8);
            plan_tensor(lw.attn_hc.mix_up, lw.attn_hc.mix_up_a8);
            plan_tensor(lw.mlp_hc.mix_down_inject, lw.mlp_hc.mix_down_inject_a8);
            plan_tensor(lw.mlp_hc.mix_up, lw.mlp_hc.mix_up_a8);
        }
        plan_tensor(final_mixer.mix_down_inject, final_mixer.mix_down_inject_a8);
        plan_tensor(final_mixer.mix_up, final_mixer.mix_up_a8);

        if (items.empty() || total_bytes == 0u) {
            b_hc_a8_pool = nil;
            return;
        }

        id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx->mtl_device_raw();
        b_hc_a8_pool = alloc_private(dev, static_cast<size_t>(total_bytes));
        void* pool_raw = (__bridge void*)b_hc_a8_pool;
        for (const auto& it : items) {
            it.dst->w_q_buf = pool_raw;
            it.dst->w_sb_buf = pool_raw;
        }

        @autoreleasepool {
            id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)ctx->mtl_queue_raw();
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            // All 162 quantization dispatches write disjoint 128B-aligned slices of b_hc_a8_pool -> 0 barriers!
            id<MTLComputeCommandEncoder> enc =
                [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            void* e_raw = (__bridge void*)enc;
            for (const auto& it : items) {
                kd->encode_quantize_bf16_to_affine8(e_raw, *it.src, *it.dst);
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if ([cb status] != MTLCommandBufferStatusCompleted) {
                NSError* err = [cb error];
                std::string msg = err ? [[err localizedDescription] UTF8String] : "command buffer failed";
                throw std::runtime_error("HeavyMetalBatchEngine HC Affine8 quantization failed: " + msg);
            }
        }
    }

    void ensure_mtp_stitch(uint32_t M) {
        if (M <= mtp_stitch_cap) return;
        id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx->mtl_device_raw();
        mtp_stitch_cap = std::max<uint32_t>(M, cfg.prefill_chunk);
        b_mtp_stitch = alloc_shared(dev, size_t(mtp_stitch_cap) * 8192ull * sizeof(bf16_t));
    }

    void ensure_scratch(uint32_t M, uint32_t need_logits_rows) {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx->mtl_device_raw();
        const auto& mcfg = loader.manifest().config;
        if (M > scratch_max_m) {
            const uint32_t cap = std::max<uint32_t>({M, cfg.prefill_chunk, 32u});
            scratch_max_m = cap;

            // CPU-accessed buffers remain Shared
            b_tok_ids = alloc_shared(dev, size_t(cap) * 4);
            b_kv_pos = alloc_shared(dev, size_t(cap) * 4);
            b_tmp_kv_pos = alloc_shared(dev, size_t(cap) * 4);
            {
                auto* tp = static_cast<int32_t*>([b_tmp_kv_pos contents]);
                for (uint32_t i = 0; i < cap; ++i) tp[i] = static_cast<int32_t>(i);
            }
            b_rope_3d = alloc_shared(dev, size_t(cap) * 3 * 4);
            b_slot_ids = alloc_shared(dev, 16 * 4);
            b_slot_rings = alloc_shared(dev, 16 * 4);
            b_slot_offsets = alloc_shared(dev, 16 * 4);
            b_h_streams = alloc_shared(dev, size_t(cap) * 8192 * 2);
            b_ple_embed = alloc_shared(dev, size_t(cap) * 2048 * 2);
            b_ple_gnorm = alloc_shared(dev, size_t(cap) * 8192 * 2);

            // GPU-only activation & scratch buffers use Private storage (hardware lossless compression!)
            b_h_norm = alloc_private(dev, size_t(cap) * 8192 * 2);
            b_hc_down_act = alloc_private(dev, size_t(cap) * 256 * 2);
            b_hc_inj_w = alloc_private(dev, size_t(cap) * 4 * 4);
            b_x_mid = alloc_private(dev, size_t(cap) * 2048 * 2);
            b_blk_out = alloc_private(dev, size_t(cap) * 2048 * 2);
            b_attn_out = alloc_private(dev, size_t(cap) * 4096 * 2);
            b_proj_big = alloc_private(dev, size_t(cap) * 12288 * 2);
            b_gdn_ab = alloc_private(dev, size_t(cap) * 64 * 2);
            b_gdn_qkv_conv = alloc_private(dev, size_t(cap) * 8192 * 2);
            b_gdn_core = alloc_private(dev, size_t(cap) * 4096 * 2);
            b_ple_gval = alloc_private(dev, size_t(cap) * 8192 * 2);
            b_sh_gu = alloc_private(dev, size_t(cap) * 1024 * 2);
            b_sh_mid = alloc_private(dev, size_t(cap) * 512 * 2);
            b_sh_out = alloc_private(dev, size_t(cap) * 2048 * 2);

            b_qsa_q = alloc_private(dev, size_t(cap) * 4096 * 2);
            b_qsa_gate = alloc_private(dev, size_t(cap) * 4096 * 2);
            b_qsa_k_tmp = alloc_private(dev, size_t(cap) * 2 * 256 * 2);
            b_qsa_v_tmp = alloc_private(dev, size_t(cap) * 2 * 256 * 2);
            b_qsa_qidx = alloc_private(dev, size_t(cap) * 512 * 2);
            b_qsa_kidx_raw.resize(num_qsa_layers);
            for (uint32_t q = 0; q < num_qsa_layers; ++q) {
                b_qsa_kidx_raw[q] = alloc_shared(dev, size_t(cap) * 128 * 2);
            }
            b_qsa_topk = alloc_private(dev, size_t(cap) * 513 * 4);
            const uint32_t max_blocks = (cfg.max_seq_len + 3u) / 4u;
            // Size idx_scores for up to 32 concurrent decode tokens (disjoint per-slot slices in Wave 3!)
            b_qsa_idx_scores = alloc_private(dev, 32ull * std::max<uint32_t>(max_blocks, 64u) * 4);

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

            b_pf_w_bf16 = alloc_private(dev, 12288ull * 2048 * 2);
            if (cfg.fast_i8_prefill) {
                b_pf_x_i8 = alloc_private(dev, size_t(cap) * 4096);
                b_pf_w_i8 = alloc_private(dev, 12288ull * 2048);
                b_pf_s_a = alloc_private(dev, size_t(cap) * 64u * sizeof(float));
                b_pf_sum_a = alloc_private(dev, size_t(cap) * 64u * sizeof(float));
                b_pf_s_w = alloc_private(dev, 12288ull * 4);
            } else {
                b_pf_x_i8 = nil;
                b_pf_w_i8 = nil;
                b_pf_s_a = nil;
                b_pf_sum_a = nil;
                b_pf_s_w = nil;
            }
        }
        if (need_logits_rows > logits_cap) {
            logits_cap = std::max<uint32_t>(need_logits_rows, 32u);
            b_logits_f32 = alloc_shared(dev, size_t(logits_cap) * size_t(mcfg.vocab_size) * 4);
            b_argmax_ids = alloc_shared(dev, size_t(logits_cap) * sizeof(int32_t));
            b_topk_ids = alloc_shared(dev, size_t(logits_cap) * size_t(kGpuTopKStride) * sizeof(int32_t));
            b_topk_vals = alloc_shared(dev, size_t(logits_cap) * size_t(kGpuTopKStride) * sizeof(float));
            b_topk_keep = alloc_shared(dev, size_t(logits_cap) * sizeof(uint32_t));
            b_topk_row_params = alloc_shared(
                dev, size_t(logits_cap) * sizeof(QsaPleDispatcher::RowSamplingParams));
        }
    }

    // Validates and reserves everything first, so a throw leaves the slot's page table unchanged.
    void sync_slot_page_table(BatchSlotState& sl, std::span<const uint32_t> pages) {
        if (pages.size() > sl.max_slot_pages) {
            throw std::out_of_range("sync_slot_page_table: page count (" + std::to_string(pages.size()) +
                                    ") exceeds max_slot_pages (" + std::to_string(sl.max_slot_pages) + ")");
        }
        const size_t old_n = sl.synced_pages.size();
        size_t start_idx = 0;
        if (old_n > 0 && pages.size() >= old_n &&
            pages[0] == sl.synced_pages[0] &&
            pages[old_n - 1] == sl.synced_pages.back() &&
            std::memcmp(pages.data(), sl.synced_pages.data(), old_n * sizeof(uint32_t)) == 0) {
            start_idx = old_n;
        }
        for (size_t i = start_idx; i < pages.size(); ++i) {
            if (pages[i] >= cfg.kv_pool_pages) throw std::out_of_range("Qwen KV page outside pool");
        }
        if (pages.size() > sl.synced_pages.capacity()) {
            sl.synced_pages.reserve(std::max(pages.size(), sl.synced_pages.capacity() * 2u));
        }
        if (pages.size() > sl.page_ids.capacity()) {
            sl.page_ids.reserve(std::max(pages.size(), sl.page_ids.capacity() * 2u));
        }
        sl.synced_disjoint_range = false;
        if (start_idx < pages.size()) {
            auto* dst = static_cast<int32_t*>([sl.b_page_table contents]);
            for (size_t i = start_idx; i < pages.size(); ++i) {
                dst[i] = static_cast<int32_t>(pages[i]);
            }
        }
        if (start_idx == old_n) {
            if (pages.size() > old_n) {
                sl.synced_pages.insert(sl.synced_pages.end(),
                                       pages.begin() + static_cast<ptrdiff_t>(old_n), pages.end());
                sl.page_ids.insert(sl.page_ids.end(),
                                   pages.begin() + static_cast<ptrdiff_t>(old_n), pages.end());
            }
        } else {
            sl.synced_pages.assign(pages.begin(), pages.end());
            sl.page_ids.assign(pages.begin(), pages.end());
        }
    }

    void sync_or_build_slot_pages(
        BatchSlotState& sl,
        uint32_t slot_id,
        uint64_t needed_tokens,
        std::span<const uint32_t> kv_page_ids
    ) {
        if (!kv_page_ids.empty()) {
            if (needed_tokens > uint64_t(kv_page_ids.size()) * kTrellisPageSize) {
                throw std::out_of_range("Incomplete Qwen KV page table");
            }
            sync_slot_page_table(sl, kv_page_ids);
            return;
        }
        // PrefixCache disabled: partition physical KV pages disjointly per slot so multi-slot batches never collide!
        const uint32_t base_page = cfg.uncached_page_base(slot_id, needed_tokens);
        const size_t np = (needed_tokens + kTrellisPageSize - 1u) / kTrellisPageSize;
        if (sl.synced_disjoint_range && sl.synced_pages.size() == np) {
            return; // Fast path: identical contiguous partition already synced
        }
        std::vector<uint32_t> id_pages(np);
        std::iota(id_pages.begin(), id_pages.end(), base_page);
        sync_slot_page_table(sl, id_pages);
        sl.synced_disjoint_range = true;
    }

    uint32_t max_idx_blocks() const noexcept {
        return std::max<uint32_t>((cfg.max_seq_len + 3u) / 4u, 64u);
    }

    void ensure_slot_idx_capacity(BatchSlotState& sl, uint32_t needed_tokens) {
        const uint32_t need_blocks = std::max<uint32_t>((needed_tokens + 3u) / 4u, 64u);
        if (need_blocks <= sl.idx_blocks_cap) return;
        const uint32_t max_blocks = max_idx_blocks();
        if (need_blocks > max_blocks) {
            throw std::out_of_range("QSA index needs " + std::to_string(need_blocks) + " blocks, but max_seq_len (" +
                                    std::to_string(cfg.max_seq_len) + ") allows " + std::to_string(max_blocks));
        }
        uint32_t new_cap = std::min<uint32_t>(std::max<uint32_t>(sl.idx_blocks_cap, 8192u), max_blocks);
        while (new_cap < need_blocks) {
            new_cap = (new_cap > max_blocks / 2u) ? max_blocks : new_cap * 2u;
        }
        id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx->mtl_device_raw();
        const uint32_t copy_blocks = std::min<uint32_t>((sl.seq_len + 3u) / 4u, sl.idx_blocks_cap);
        const size_t copy_bytes = size_t(copy_blocks) * 128ull * 2ull;
        // Allocate every layer before replacing any, so a failed allocation changes nothing.
        std::vector<id<MTLBuffer>> grown(num_qsa_layers, nil);
        for (auto& buf : grown) buf = alloc_shared(dev, uint64_t(new_cap) * 128ull * 2ull);
        for (uint32_t q = 0; q < num_qsa_layers; ++q) {
            if (copy_bytes > 0 && sl.qsa[q].idx_k_comp != nil) {
                std::memcpy([grown[q] contents], [sl.qsa[q].idx_k_comp contents], copy_bytes);
            }
            sl.qsa[q].idx_k_comp = grown[q];
        }
        sl.idx_blocks_cap = new_cap;
    }

    void shrink_slot_idx_if_oversized(BatchSlotState& sl) {
        const uint32_t base_cap = std::min<uint32_t>(std::max<uint32_t>((cfg.max_seq_len + 3u) / 4u, 64u), 8192u);
        if (sl.idx_blocks_cap <= base_cap) return;
        id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx->mtl_device_raw();
        for (uint32_t q = 0; q < num_qsa_layers; ++q) {
            sl.qsa[q].idx_k_comp = alloc_shared(dev, uint64_t(base_cap) * 128ull * 2ull);
        }
        sl.idx_blocks_cap = base_cap;
    }

    void save_completed_idx_pages(BatchSlotState& sl, uint32_t new_seq_len) {
        if (!kv_storage) return;
        const uint32_t completed_pages = new_seq_len / kKvPageTokens;
        if (completed_pages <= sl.saved_idx_pages) return;
        const size_t chunk_bytes = kv_storage->idx_bytes_per_layer();
        for (uint32_t lp = sl.saved_idx_pages; lp < completed_pages && lp < sl.page_ids.size(); ++lp) {
            const uint32_t pid = sl.page_ids[lp];
            for (uint32_t q = 0; q < num_qsa_layers; ++q) {
                const auto* src = static_cast<const uint8_t*>([sl.qsa[q].idx_k_comp contents]) + size_t(lp) * chunk_bytes;
                auto* dst = kv_storage->idx_page_layer_ptr(pid, q);
                std::memcpy(dst, src, chunk_bytes);
            }
        }
        sl.saved_idx_pages = completed_pages;
    }

    void gather_ple_cpu_for_slice(
        const int32_t* tok_ids,
        uint32_t M_s,
        int32_t prev_tok[2],
        bf16_t* dst_ple_embed
    ) {
        if (!ple.present || M_s == 0u) return;
        const auto* mult = reinterpret_cast<const int64_t*>(ple.multipliers.data_cpu);
        const auto* vsizes = reinterpret_cast<const int64_t*>(ple.vocab_sizes.data_cpu);
        const auto* offs = reinterpret_cast<const int64_t*>(ple.offsets.data_cpu);
        const bool ple_is_q4 = (ple.table.entry && ple.table.entry->dtype == DType::AFFINE4_G128);
        const auto* ple_tbl = reinterpret_cast<const bf16_t*>(ple.table.data_cpu);
        const auto* ple_q4_tbl = reinterpret_cast<const uint8_t*>(ple.table.data_cpu);

        int32_t small_hist[66];
        std::vector<int32_t> large_hist;
        int32_t* hist = small_hist;
        if (M_s > 64u) {
            large_hist.resize(size_t(M_s) + 2u);
            hist = large_hist.data();
        }
        hist[0] = prev_tok[0];
        hist[1] = prev_tok[1];
        std::memcpy(hist + 2, tok_ids, size_t(M_s) * sizeof(int32_t));
        if (M_s == 1) {
            prev_tok[0] = prev_tok[1];
            prev_tok[1] = tok_ids[0];
        } else if (M_s >= 2) {
            prev_tok[0] = tok_ids[M_s - 2];
            prev_tok[1] = tok_ids[M_s - 1];
        }

        const uint64_t m0 = static_cast<uint64_t>(mult[0]);
        const uint64_t m1 = static_cast<uint64_t>(mult[1]);
        const uint64_t m2 = static_cast<uint64_t>(mult[2]);

        auto process_row = [hist, vsizes, offs, ple_is_q4, ple_tbl, ple_q4_tbl, dst_ple_embed, m0, m1, m2](uint32_t m) noexcept {
            const uint32_t p = 2u + m;
            bf16_t* dst_row = dst_ple_embed + size_t(m) * 2048u;

            // Compute bigram (h=0..7) and trigram (h=8..15) hashes ONCE per token in unsigned 64-bit
            // (eliminates signed int64 overflow UB and 14x redundant hash computations!)
            const uint64_t h0_u = static_cast<uint64_t>(int64_t(hist[p])) * m0;
            const int32_t pt1 = hist[p - 1u];
            const bool eos1 = (pt1 == kEosTokenId);
            const uint64_t s1_u = static_cast<uint64_t>(int64_t(eos1 ? kEosTokenId : pt1));
            const uint64_t mixed2_u = h0_u ^ (s1_u * m1);

            const int32_t pt2 = hist[p - 2u];
            const bool eos2 = eos1 || (pt2 == kEosTokenId);
            const uint64_t s2_u = static_cast<uint64_t>(int64_t(eos2 ? kEosTokenId : pt2));
            const uint64_t mixed3_u = mixed2_u ^ (s2_u * m2);

            const int64_t mixed2 = static_cast<int64_t>(mixed2_u);
            const int64_t mixed3 = static_cast<int64_t>(mixed3_u);

            // Precompute all 16 random row indices and issue software prefetches upfront to hide DRAM/page latency!
            uint64_t row_idx[16];
            for (uint32_t h = 0u; h < 8u; ++h) {
                const int64_t vs = vsizes[h];
                int64_t rem = mixed2 % vs;
                if (rem < 0) rem += vs;
                row_idx[h] = static_cast<uint64_t>(rem + offs[h]);
                if (ple_is_q4) {
                    __builtin_prefetch(ple_q4_tbl + row_idx[h] * uint64_t(kPleQ4RowBytes), 0, 0);
                } else {
                    __builtin_prefetch(ple_tbl + row_idx[h] * 128ull, 0, 0);
                    __builtin_prefetch(ple_tbl + row_idx[h] * 128ull + 64u, 0, 0);
                }
            }
            for (uint32_t h = 8u; h < 16u; ++h) {
                const int64_t vs = vsizes[h];
                int64_t rem = mixed3 % vs;
                if (rem < 0) rem += vs;
                row_idx[h] = static_cast<uint64_t>(rem + offs[h]);
                if (ple_is_q4) {
                    __builtin_prefetch(ple_q4_tbl + row_idx[h] * uint64_t(kPleQ4RowBytes), 0, 0);
                } else {
                    __builtin_prefetch(ple_tbl + row_idx[h] * 128ull, 0, 0);
                    __builtin_prefetch(ple_tbl + row_idx[h] * 128ull + 64u, 0, 0);
                }
            }
            if (ple_is_q4) {
                for (uint32_t h = 0u; h < 16u; ++h) {
                    dequantize_affine4_row128(
                        ple_q4_tbl + row_idx[h] * uint64_t(kPleQ4RowBytes),
                        dst_row + size_t(h) * 128u);
                }
            } else {
                for (uint32_t h = 0u; h < 16u; ++h) {
                    std::memcpy(dst_row + size_t(h) * 128u, ple_tbl + row_idx[h] * 128ull, 128u * sizeof(bf16_t));
                }
            }
        };

        if (M_s >= 64u) {
            const uint32_t num_threads = std::min<uint32_t>(8u, std::max<uint32_t>(2u, M_s / 32u));
            const uint32_t per_thread = (M_s + num_threads - 1u) / num_threads;
            dispatch_apply(num_threads, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t t) {
                const uint32_t m_start = static_cast<uint32_t>(t) * per_thread;
                const uint32_t m_end = std::min<uint32_t>(m_start + per_thread, M_s);
                for (uint32_t m = m_start; m < m_end; ++m) {
                    process_row(m);
                }
            });
        } else {
            for (uint32_t m = 0u; m < M_s; ++m) {
                process_row(m);
            }
        }
    }

    bool has_lite_shortlist() const noexcept {
        return !lite_core_ids.empty() && lite_head_a4.w_q4_buf != nullptr && b_lite_shortlist_ids != nil;
    }

    bool is_in_lite_core_shortlist(int32_t tid) const noexcept {
        return tid >= 0 && static_cast<size_t>(tid) < lite_core_mask.size() &&
               lite_core_mask[static_cast<size_t>(tid)] != 0u;
    }

    void add_slot_extra_vocab(BatchSlotState& sl, int32_t tid, ModelProfile prof, int32_t vocab_i) const {
        if (tid < 0 || tid >= vocab_i) return;
        if (prof == ModelProfile::Lite) {
            if (!has_lite_shortlist()) return;
            if (sl.mtp_extra_vocab_ids.size() >= size_t(kMaxLiteExtraVocab)) return;
            if (!is_in_lite_core_shortlist(tid) && sl.mtp_extra_vocab_set.insert(tid).second) {
                sl.mtp_extra_vocab_ids.push_back(tid);
            }
        } else {
            if (!mtp_drafter || !mtp_drafter->has_vocab_shortlist()) return;
            const uint32_t max_ext = mtp_drafter->config().max_dynamic_extra_vocab;
            if (sl.mtp_extra_vocab_ids.size() >= size_t(max_ext)) return;
            if (!mtp_drafter->is_in_core_shortlist(tid) && sl.mtp_extra_vocab_set.insert(tid).second) {
                sl.mtp_extra_vocab_ids.push_back(tid);
            }
        }
    }

    void ensure_lite_logits_scratch(uint32_t rows_needed) {
        if (!has_lite_shortlist() || rows_needed <= lite_logits_cap) return;
        id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx->mtl_device_raw();
        lite_logits_cap = std::max<uint32_t>(rows_needed, 32u);
        const size_t max_cols = lite_core_ids.size() + size_t(kMaxLiteExtraVocab);
        b_lite_logits_f32 = alloc_shared(dev, size_t(lite_logits_cap) * max_cols * sizeof(float));
    }

    void encode_hc_pre(
        id<MTLComputeCommandEncoder> enc,
        const HcWeights& hc,
        bool has_inject,
        uint32_t M,
        float eps,
        uint64_t h_streams_off = 0ull,
        bool skip_rmsnorm = false,
        ModelProfile profile = ModelProfile::Full
    ) {
        void* e = (__bridge void*)enc;
        if (!skip_rmsnorm) {
            kd->encode_rmsnorm(e, (__bridge void*)b_h_streams, h_streams_off, hc.hc_norm,
                               (__bridge void*)b_h_norm, 0, M, 8192, 2048, eps, true);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
        const bool use_hc_a8 = cfg.quantize_hc_affine8 || (profile == ModelProfile::Lite);
        if (M <= 8u && use_hc_a8 && hc.mix_down_inject_a8.w_q_buf != nullptr) {
            kd->encode_hc_down_inject_fused_a8(e, (__bridge void*)b_h_norm, 0, hc.mix_down_inject_a8,
                                               (__bridge void*)b_hc_down_act, 0,
                                               has_inject ? (__bridge void*)b_hc_inj_w : nullptr, 0,
                                               M, has_inject);
        } else {
            kd->encode_hc_down_inject_fused(e, (__bridge void*)b_h_norm, 0, hc.mix_down_inject,
                                            (__bridge void*)b_hc_down_act, 0,
                                            has_inject ? (__bridge void*)b_hc_inj_w : nullptr, 0,
                                            M, has_inject);
        }
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        if (M <= 4u && use_hc_a8 && hc.mix_up_a8.w_q_buf != nullptr) {
            kd->encode_hc_up_mix_fused_a8(e, (__bridge void*)b_hc_down_act, 0, hc.mix_up_a8,
                                          (__bridge void*)b_h_norm, 0,
                                          (__bridge void*)b_x_mid, 0, M);
        } else {
            kd->encode_hc_up_mix_fused(e, (__bridge void*)b_hc_down_act, 0, hc.mix_up,
                                       (__bridge void*)b_h_norm, 0,
                                       (__bridge void*)b_x_mid, 0, M);
        }
    }

    void encode_gdn_batched_layer(
        id<MTLComputeCommandEncoder> enc,
        const TrunkLayerWeights& lw,
        uint32_t num_slots,
        uint32_t total_M,
        bool save_spec_hist,
        float eps,
        uint32_t single_slot_id,
        uint32_t single_ring_idx
    ) {
        const auto& gp = gdn_pools[static_cast<size_t>(lw.sub_idx)];
        const uint32_t conv_dim = 8192u;
        const uint32_t num_v_heads = 32u;
        const uint32_t ring_stride = gdn_ring_stride;
        const uint32_t do_hist = (save_spec_hist && ring_stride == 4u) ? 1u : 0u;

        GdnConvBatchedRingArgs ca{
            num_slots, conv_dim, 12288u, 4u, conv_dim * 3u, ring_stride, do_hist, 0u
        };
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)pso_gdn_conv1d_silu_batched_ring];
        [enc setBuffer:b_proj_big offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)lw.gdn.conv_w.mtl_buffer_raw offset:lw.gdn.conv_w.data_offset atIndex:1];
        [enc setBuffer:gp.conv_state_pool offset:0 atIndex:2];
        [enc setBuffer:b_gdn_qkv_conv offset:0 atIndex:3];
        [enc setBuffer:b_slot_ids offset:0 atIndex:4];
        [enc setBuffer:b_slot_rings offset:0 atIndex:5];
        [enc setBuffer:b_slot_offsets offset:0 atIndex:6];
        [enc setBytes:&ca length:sizeof(ca) atIndex:7];
        [enc dispatchThreads:MTLSizeMake(conv_dim, num_slots, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        if (num_slots == 1u && !save_spec_hist && total_M >= 32u) {
            // Fast Chunked WY-Transform NAX prefill (C=32, pure FP32 matmuls, zero scratch!)
            const uint64_t active_entry = uint64_t(single_slot_id) * uint64_t(ring_stride) + uint64_t(single_ring_idx);
            const uint64_t s_byte_off = active_entry * 32ull * 128ull * 128ull * sizeof(float);
            kd->encode_gdn_delta_wy_prefill(
                (__bridge void*)enc,
                (__bridge void*)b_gdn_qkv_conv, 0,
                (__bridge void*)b_gdn_ab, 0,
                lw.gdn.a_log, lw.gdn.dt_bias,
                (__bridge void*)gp.s_state_pool, s_byte_off,
                (__bridge void*)b_gdn_core, 0,
                total_M, eps);
        } else {
            GdnStepBatchedRingArgs sa{
                num_slots, 16u, num_v_heads, 128u, conv_dim, 64u,
                num_v_heads * 128u * 128u, eps, ring_stride, do_hist, 0u, 0u
            };
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)pso_gdn_delta_recurrent_batched_ring];
            [enc setBuffer:b_gdn_qkv_conv offset:0 atIndex:0];
            [enc setBuffer:b_gdn_ab offset:0 atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)lw.gdn.a_log.mtl_buffer_raw offset:lw.gdn.a_log.data_offset atIndex:2];
            [enc setBuffer:(__bridge id<MTLBuffer>)lw.gdn.dt_bias.mtl_buffer_raw offset:lw.gdn.dt_bias.data_offset atIndex:3];
            [enc setBuffer:gp.s_state_pool offset:0 atIndex:4];
            [enc setBuffer:b_gdn_core offset:0 atIndex:5];
            [enc setBuffer:b_slot_ids offset:0 atIndex:6];
            [enc setBuffer:b_slot_rings offset:0 atIndex:7];
            [enc setBuffer:b_slot_offsets offset:0 atIndex:8];
            [enc setBytes:&sa length:sizeof(sa) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(4, num_v_heads, num_slots) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        GdnNormGateArgs na{total_M, num_v_heads, 128u, 12288u, 8192u, eps, 0u, 0u};
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)pso_gdn_rmsnorm_gated];
        [enc setBuffer:b_gdn_core offset:0 atIndex:0];
        [enc setBuffer:b_proj_big offset:0 atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)lw.gdn.norm_w.mtl_buffer_raw offset:lw.gdn.norm_w.data_offset atIndex:2];
        [enc setBuffer:b_attn_out offset:0 atIndex:3];
        [enc setBytes:&na length:sizeof(na) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(num_v_heads, total_M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }

    // Unified 40-layer forward pass supporting BOTH:
    //   - Single-slot chunked prefill (C=1, M up to prefill_chunk, optional vision embeds & 3D MRoPE)
    //   - Multi-slot continuous batching decode + MTP3 verify (C=1..8, M = sum(1 + K_s) <= 32, saves GDN/PLE/QSA history)
    struct SlotSliceDesc {
        uint32_t slot_id = 0;
        uint32_t past_len = 0;
        uint32_t tok_off = 0;
        uint32_t M_s = 0;
        uint64_t rope3d_byte_off = 0;
    };

    void run_unified_forward(
        const std::vector<SlotSliceDesc>& slices,
        uint32_t total_M,
        bool cpu_embed_filled,
        bool save_spec_hist,
        bool compute_logits_all,
        bool compute_logits_last,
        ModelProfile profile = ModelProfile::Full,
        uint32_t gpu_top_k = 0u,
        bool use_per_row_topk = false,
        bool scatter_lite_to_full = true
    ) {
        const auto& mcfg = loader.manifest().config;
        const uint32_t C = static_cast<uint32_t>(slices.size());
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(mcfg.head_dim));
        const uint32_t active_moe_topk =
            (profile == ModelProfile::Lite) ? std::clamp<uint32_t>(cfg.lite_moe_topk, 1u, 8u) : 8u;
        const bool use_lite_head =
            (profile == ModelProfile::Lite) && has_lite_shortlist() &&
            (compute_logits_all || compute_logits_last);
        uint32_t lite_extra_n = 0u;
        uint32_t lite_active_v = static_cast<uint32_t>(lite_core_ids.size());
        last_used_lite_head = use_lite_head;
        last_lite_active_v = 0u;
        if (use_lite_head) {
            const uint32_t rows_out = compute_logits_all ? total_M : 1u;
            ensure_lite_logits_scratch(rows_out);
            auto* map_ptr = static_cast<int32_t*>([b_lite_shortlist_ids contents]);
            const uint32_t v_core = static_cast<uint32_t>(lite_core_ids.size());
            if (slices.size() == 1u) {
                const auto& ex = slots[slices[0].slot_id].mtp_extra_vocab_ids;
                lite_extra_n = static_cast<uint32_t>(std::min<size_t>(ex.size(), size_t(kMaxLiteExtraVocab)));
                if (lite_extra_n > 0u) {
                    std::memcpy(map_ptr + v_core, ex.data(), size_t(lite_extra_n) * sizeof(int32_t));
                }
            } else {
                std::unordered_set<int32_t> seen_extra;
                for (const auto& slc : slices) {
                    for (int32_t tid : slots[slc.slot_id].mtp_extra_vocab_ids) {
                        if (lite_extra_n >= kMaxLiteExtraVocab) break;
                        if (seen_extra.insert(tid).second) {
                            map_ptr[v_core + lite_extra_n] = tid;
                            ++lite_extra_n;
                        }
                    }
                }
            }
            lite_active_v = v_core + lite_extra_n;
            last_lite_active_v = lite_active_v;
        }
        QsaRopeConfig rope_cfg{};
        rope_cfg.rotary_dim = static_cast<uint32_t>(mcfg.head_dim * mcfg.partial_rotary_factor);
        rope_cfg.rope_theta = mcfg.rope_theta;

        // Fill GPU slot_ids, slot_rings & slot_offsets buffers for batched GDN ring kernels
        auto* sids = static_cast<uint32_t*>([b_slot_ids contents]);
        auto* srings = static_cast<uint32_t*>([b_slot_rings contents]);
        auto* soffs = static_cast<uint32_t*>([b_slot_offsets contents]);
        for (uint32_t i = 0; i < C; ++i) {
            sids[i] = slices[i].slot_id;
            srings[i] = slots[slices[i].slot_id].gdn_ring_idx;
            soffs[i] = slices[i].tok_off;
        }
        soffs[C] = total_M;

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

        @autoreleasepool {
            id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)ctx->mtl_queue_raw();
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc =
                [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            void* e_raw = (__bridge void*)enc;

            // 1. Unified token embed -> 4-stream HC [total_M, 8192]
            if (!cpu_embed_filled) {
                qd->encode_embed_tokens_to_hc4(e_raw, (__bridge void*)b_tok_ids, 0,
                                               embed_tokens, (__bridge void*)b_h_streams, 0, total_M);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }

            // 2. 40 Transformer Layers
            bool h_norm_ready = false;
            for (int l = 0; l < mcfg.num_hidden_layers; ++l) {
                const auto& lw = layers[static_cast<size_t>(l)];

                // Lossless BF16 PLE at layer 1
                if (ple.present && l == ple.layer_id) {
                    kd->encode_affine8_linear(e_raw, (__bridge void*)b_ple_embed, 0, ple.kv_proj,
                                              (__bridge void*)b_proj_big, 0, nullptr, 0,
                                              total_M, false, &pf_sc, cfg.fast_i8_prefill, profile);
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    for (const auto& slc : slices) {
                        const auto& sl = slots[slc.slot_id];
                        const uint64_t kv_off = uint64_t(slc.tok_off) * 10240ull * 2ull;
                        const uint64_t h_off = uint64_t(slc.tok_off) * 8192ull * 2ull;
                        PleScratchBuffers ple_sc{
                            (__bridge void*)b_ple_gval, h_off,
                            (__bridge void*)b_ple_gnorm, h_off,
                        };
                        qd->encode_ple_gate_and_dilated_conv(
                            e_raw, (__bridge void*)b_proj_big, kv_off,
                            (__bridge void*)b_h_streams, h_off,
                            ple.norm_key, ple.norm_query, ple.norm_conv, ple.conv_w,
                            (__bridge void*)sl.ple_conv_state, 0, ple_sc,
                            slc.M_s, 2048, 4, mcfg.rms_norm_eps);
                    }
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    h_norm_ready = false;
                }

                // Unified Attn HC pre-block
                encode_hc_pre(enc, lw.attn_hc, true, total_M, mcfg.rms_norm_eps, 0ull, h_norm_ready, profile);
                h_norm_ready = false;
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                if (!lw.is_full_attn) {
                    // Unified GDN across ALL C slots: in_proj_ab || in_proj_qkvz concurrently (disjoint outputs, shared read-only b_x_mid!)
                    kd->encode_bf16_linear(e_raw, (__bridge void*)b_x_mid, 0, lw.gdn.in_proj_ab,
                                           (__bridge void*)b_gdn_ab, 0, nullptr, 0, total_M, false);
                    kd->encode_affine8_linear(e_raw, (__bridge void*)b_x_mid, 0, lw.gdn.in_proj_qkvz,
                                              (__bridge void*)b_proj_big, 0, nullptr, 0,
                                              total_M, false, &pf_sc, cfg.fast_i8_prefill, profile);
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    encode_gdn_batched_layer(enc, lw, C, total_M, save_spec_hist, mcfg.rms_norm_eps,
                                             slices[0].slot_id, slots[slices[0].slot_id].gdn_ring_idx);
                    kd->encode_affine8_linear(e_raw, (__bridge void*)b_attn_out, 0, lw.gdn.out_proj,
                                              (__bridge void*)b_blk_out, 0, nullptr, 0,
                                              total_M, false, &pf_sc, cfg.fast_i8_prefill, profile);
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                } else {
                    // Unified QSA qkv_idx_proj + concurrent per-slot prep/store + safe indexer/attn + unified o_proj
                    kd->encode_affine8_linear(e_raw, (__bridge void*)b_x_mid, 0, lw.qsa.qkv_idx_proj,
                                              (__bridge void*)b_proj_big, 0, nullptr, 0,
                                              total_M, false, &pf_sc, cfg.fast_i8_prefill, profile);
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                    id<MTLBuffer> b_kidx_layer = b_qsa_kidx_raw[static_cast<size_t>(lw.sub_idx)];

                    // Wave 1: All C slots' Q/K/V/idx prep & RoPE concurrently (disjoint token slices in all outputs!)
                    for (const auto& slc : slices) {
                        const auto& sl = slots[slc.slot_id];
                        const auto& qst = sl.qsa[static_cast<size_t>(lw.sub_idx)];
                        const uint64_t proj_off = uint64_t(slc.tok_off) * 9856ull * 2ull;
                        const uint64_t q_off = uint64_t(slc.tok_off) * 4096ull * 2ull;
                        const uint64_t kv_tmp_off = uint64_t(slc.tok_off) * 512ull * 2ull;
                        const uint64_t qidx_off = uint64_t(slc.tok_off) * 512ull * 2ull;
                        const uint64_t kidx_off = uint64_t(slc.tok_off) * 128ull * 2ull;
                        const uint64_t topk_off = uint64_t(slc.tok_off) * 513ull * 4ull;

                        QsaScratchBuffers qsa_sc{};
                        qsa_sc.q_buf = (__bridge void*)b_qsa_q;
                        qsa_sc.q_off = q_off;
                        qsa_sc.gate_buf = (__bridge void*)b_qsa_gate;
                        qsa_sc.gate_off = q_off;
                        qsa_sc.q_idx_buf = (__bridge void*)b_qsa_qidx;
                        qsa_sc.q_idx_off = qidx_off;
                        qsa_sc.k_idx_raw_buf = (__bridge void*)b_kidx_layer;
                        qsa_sc.k_idx_raw_off = kidx_off;
                        qsa_sc.topk_blocks = (__bridge void*)b_qsa_topk;
                        qsa_sc.topk_blocks_off = topk_off;

                        const auto tmp_view = qst.view(b_qsa_k_tmp, b_qsa_v_tmp, kv_tmp_off, kv_tmp_off);
                        qd->encode_qsa_prep_qkv_rope(
                            e_raw, (__bridge void*)b_proj_big, proj_off,
                            lw.qsa.q_norm, lw.qsa.k_norm, lw.qsa.q_idx_norm,
                            (__bridge void*)b_tmp_kv_pos, 0,
                            (__bridge void*)b_rope_3d, slc.rope3d_byte_off,
                            tmp_view, qsa_sc, slc.M_s, rope_cfg, mcfg.rms_norm_eps);
                    }
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                    // Wave 2: All C slots' Trellis-KV quantized stores concurrently (disjoint private uncommitted pages!)
                    for (const auto& slc : slices) {
                        const auto& sl = slots[slc.slot_id];
                        const uint64_t kv_tmp_off = uint64_t(slc.tok_off) * 512ull * 2ull;
                        const uint64_t pos_off = uint64_t(slc.tok_off) * 4ull;
                        trellis_pool->encode_store(
                            e_raw, static_cast<uint32_t>(lw.sub_idx),
                            (__bridge void*)b_qsa_k_tmp, kv_tmp_off,
                            (__bridge void*)b_qsa_v_tmp, kv_tmp_off,
                            (__bridge void*)sl.b_page_table, 0,
                            (__bridge void*)b_kv_pos, pos_off, slc.M_s);
                    }
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                    // Wave 3: Indexer + Trellis-KV attention.
                    // Multi-slot decode (slices.size() > 1, total_M <= 32): run ALL slots' attention
                    // threadgroups concurrently (Wave 3B) using per-token Split-K scratch partitioning,
                    // then ONE barrier + concurrent Split-K reduces (Wave 3C)!
                    const uint32_t idx_score_stride_blocks =
                        std::max<uint32_t>((cfg.max_seq_len + 3u) / 4u, 64u);
                    const bool concurrent_qsa =
                        (slices.size() > 1u) &&
                        (total_M <= std::min<uint32_t>(trellis_pool->config().max_batch_tokens, 32u));

                    if (concurrent_qsa) {
                        bool any_sparse = false;
                        // Wave 3A: Indexer compress (+ sparse topk scoring into disjoint idx_scores slices)
                        for (const auto& slc : slices) {
                            const auto& sl = slots[slc.slot_id];
                            const auto& qst = sl.qsa[static_cast<size_t>(lw.sub_idx)];
                            const uint32_t kv_len = slc.past_len + slc.M_s;
                            const bool sparse = (kv_len / static_cast<uint32_t>(mcfg.indexer_compress_ratio)) >
                                                static_cast<uint32_t>(mcfg.indexer_budget / mcfg.indexer_compress_ratio);
                            any_sparse = any_sparse || sparse;

                            const uint64_t q_off = uint64_t(slc.tok_off) * 4096ull * 2ull;
                            const uint64_t kv_tmp_off = uint64_t(slc.tok_off) * 512ull * 2ull;
                            const uint64_t qidx_off = uint64_t(slc.tok_off) * 512ull * 2ull;
                            const uint64_t kidx_off = uint64_t(slc.tok_off) * 128ull * 2ull;
                            const uint64_t topk_off = uint64_t(slc.tok_off) * 513ull * 4ull;

                            QsaScratchBuffers qsa_sc{};
                            qsa_sc.q_buf = (__bridge void*)b_qsa_q;
                            qsa_sc.q_off = q_off;
                            qsa_sc.gate_buf = (__bridge void*)b_qsa_gate;
                            qsa_sc.gate_off = q_off;
                            qsa_sc.q_idx_buf = (__bridge void*)b_qsa_qidx;
                            qsa_sc.q_idx_off = qidx_off;
                            qsa_sc.k_idx_raw_buf = (__bridge void*)b_kidx_layer;
                            qsa_sc.k_idx_raw_off = kidx_off;
                            qsa_sc.topk_blocks = (__bridge void*)b_qsa_topk;
                            qsa_sc.topk_blocks_off = topk_off;
                            qsa_sc.compress_only = !sparse;
                            qsa_sc.idx_scores = (sparse && slc.M_s <= 8u) ? (__bridge void*)b_qsa_idx_scores : nullptr;
                            qsa_sc.idx_scores_off = uint64_t(slc.tok_off) * uint64_t(idx_score_stride_blocks) * 4ull;

                            const auto tmp_view = qst.view(b_qsa_k_tmp, b_qsa_v_tmp, kv_tmp_off, kv_tmp_off);
                            qd->encode_qsa_indexer_compress_and_score(
                                e_raw, lw.qsa.k_idx_norm,
                                (__bridge void*)b_rope_3d, slc.rope3d_byte_off,
                                tmp_view, qsa_sc, slc.M_s, slc.past_len,
                                rope_cfg, mcfg.rms_norm_eps,
                                static_cast<uint32_t>(mcfg.indexer_n_heads),
                                static_cast<uint32_t>(mcfg.indexer_head_dim),
                                static_cast<uint32_t>(mcfg.indexer_compress_ratio),
                                static_cast<uint32_t>(mcfg.indexer_budget),
                                /*force_two_pass_indexer=*/false,
                                /*append_tail_block=*/true);
                        }
                        if (any_sparse) {
                            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        }

                        // Wave 3B: Launch ALL slots' Trellis-KV attention concurrently!
                        uint32_t slot_splits[kMaxBatchSlots]{};
                        bool any_splitk = false;
                        for (size_t si = 0; si < slices.size(); ++si) {
                            const auto& slc = slices[si];
                            const auto& sl = slots[slc.slot_id];
                            const uint32_t kv_len = slc.past_len + slc.M_s;
                            const bool sparse = (kv_len / static_cast<uint32_t>(mcfg.indexer_compress_ratio)) >
                                                static_cast<uint32_t>(mcfg.indexer_budget / mcfg.indexer_compress_ratio);
                            const uint64_t q_off = uint64_t(slc.tok_off) * 4096ull * 2ull;
                            const uint64_t pos_off = uint64_t(slc.tok_off) * 4ull;
                            const uint64_t topk_off = uint64_t(slc.tok_off) * 513ull * 4ull;

                            TrellisAttnParams tp{};
                            tp.layer = static_cast<uint32_t>(lw.sub_idx);
                            tp.M = slc.M_s;
                            tp.kv_len = kv_len;
                            tp.num_q_heads = static_cast<uint32_t>(mcfg.num_attention_heads);
                            tp.num_topk_blocks = sparse ? 513u : 0u;
                            tp.topk_stride = 513u;
                            tp.scale = attn_scale;
                            tp.dedup_mode = sparse ? 1u : 0u; // Direct sparse avoids shared unique_* scratch
                            tp.scratch_m_offset = slc.tok_off;
                            tp.splitk_phase = 1u;

                            uint32_t nsp = 1u;
                            trellis_pool->encode_attention(
                                e_raw,
                                (__bridge void*)b_qsa_q, q_off,
                                (__bridge void*)b_qsa_gate, q_off,
                                (__bridge void*)sl.b_page_table, 0,
                                (__bridge void*)b_kv_pos, pos_off,
                                sparse ? (__bridge void*)b_qsa_topk : nullptr, sparse ? topk_off : 0ull,
                                (__bridge void*)b_attn_out, q_off,
                                tp, &nsp);
                            slot_splits[si] = nsp;
                            if (nsp > 1u) any_splitk = true;
                        }

                        // Wave 3C: Single barrier + concurrent Split-K reduces across all slots with num_splits > 1
                        if (any_splitk) {
                            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                            for (size_t si = 0; si < slices.size(); ++si) {
                                if (slot_splits[si] <= 1u) continue;
                                const auto& slc = slices[si];
                                const auto& sl = slots[slc.slot_id];
                                const uint32_t kv_len = slc.past_len + slc.M_s;
                                const uint64_t q_off = uint64_t(slc.tok_off) * 4096ull * 2ull;
                                const uint64_t pos_off = uint64_t(slc.tok_off) * 4ull;

                                TrellisAttnParams tp{};
                                tp.layer = static_cast<uint32_t>(lw.sub_idx);
                                tp.M = slc.M_s;
                                tp.kv_len = kv_len;
                                tp.num_q_heads = static_cast<uint32_t>(mcfg.num_attention_heads);
                                tp.scale = attn_scale;
                                tp.force_splits = slot_splits[si];
                                tp.scratch_m_offset = slc.tok_off;
                                tp.splitk_phase = 2u;

                                trellis_pool->encode_attention(
                                    e_raw,
                                    (__bridge void*)b_qsa_q, q_off,
                                    (__bridge void*)b_qsa_gate, q_off,
                                    (__bridge void*)sl.b_page_table, 0,
                                    (__bridge void*)b_kv_pos, pos_off,
                                    nullptr, 0ull,
                                    (__bridge void*)b_attn_out, q_off,
                                    tp);
                            }
                        }
                        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    } else {
                        for (const auto& slc : slices) {
                            const auto& sl = slots[slc.slot_id];
                            const auto& qst = sl.qsa[static_cast<size_t>(lw.sub_idx)];
                            const uint32_t kv_len = slc.past_len + slc.M_s;
                            const bool sparse = (kv_len / static_cast<uint32_t>(mcfg.indexer_compress_ratio)) >
                                                static_cast<uint32_t>(mcfg.indexer_budget / mcfg.indexer_compress_ratio);

                            const uint64_t q_off = uint64_t(slc.tok_off) * 4096ull * 2ull;
                            const uint64_t kv_tmp_off = uint64_t(slc.tok_off) * 512ull * 2ull;
                            const uint64_t pos_off = uint64_t(slc.tok_off) * 4ull;
                            const uint64_t qidx_off = uint64_t(slc.tok_off) * 512ull * 2ull;
                            const uint64_t kidx_off = uint64_t(slc.tok_off) * 128ull * 2ull;
                            const uint64_t topk_off = uint64_t(slc.tok_off) * 513ull * 4ull;

                            QsaScratchBuffers qsa_sc{};
                            qsa_sc.q_buf = (__bridge void*)b_qsa_q;
                            qsa_sc.q_off = q_off;
                            qsa_sc.gate_buf = (__bridge void*)b_qsa_gate;
                            qsa_sc.gate_off = q_off;
                            qsa_sc.q_idx_buf = (__bridge void*)b_qsa_qidx;
                            qsa_sc.q_idx_off = qidx_off;
                            qsa_sc.k_idx_raw_buf = (__bridge void*)b_kidx_layer;
                            qsa_sc.k_idx_raw_off = kidx_off;
                            qsa_sc.topk_blocks = (__bridge void*)b_qsa_topk;
                            qsa_sc.topk_blocks_off = topk_off;
                            qsa_sc.compress_only = !sparse;
                            qsa_sc.idx_scores = (sparse && slc.M_s <= 8u) ? (__bridge void*)b_qsa_idx_scores : nullptr;

                            const auto tmp_view = qst.view(b_qsa_k_tmp, b_qsa_v_tmp, kv_tmp_off, kv_tmp_off);
                            qd->encode_qsa_indexer_compress_and_score(
                                e_raw, lw.qsa.k_idx_norm,
                                (__bridge void*)b_rope_3d, slc.rope3d_byte_off,
                                tmp_view, qsa_sc, slc.M_s, slc.past_len,
                                rope_cfg, mcfg.rms_norm_eps,
                                static_cast<uint32_t>(mcfg.indexer_n_heads),
                                static_cast<uint32_t>(mcfg.indexer_head_dim),
                                static_cast<uint32_t>(mcfg.indexer_compress_ratio),
                                static_cast<uint32_t>(mcfg.indexer_budget),
                                /*force_two_pass_indexer=*/false,
                                /*append_tail_block=*/true);

                            if (sparse) {
                                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                            }

                            TrellisAttnParams tp{};
                            tp.layer = static_cast<uint32_t>(lw.sub_idx);
                            tp.M = slc.M_s;
                            tp.kv_len = kv_len;
                            tp.num_q_heads = static_cast<uint32_t>(mcfg.num_attention_heads);
                            tp.num_topk_blocks = sparse ? 513u : 0u;
                            tp.topk_stride = 513u;
                            tp.scale = attn_scale;

                            trellis_pool->encode_attention(
                                e_raw,
                                (__bridge void*)b_qsa_q, q_off,
                                (__bridge void*)b_qsa_gate, q_off,
                                (__bridge void*)sl.b_page_table, 0,
                                (__bridge void*)b_kv_pos, pos_off,
                                sparse ? (__bridge void*)b_qsa_topk : nullptr, sparse ? topk_off : 0ull,
                                (__bridge void*)b_attn_out, q_off,
                                tp);

                            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        }
                    }

                    kd->encode_affine8_linear(e_raw, (__bridge void*)b_attn_out, 0, lw.qsa.o_proj,
                                              (__bridge void*)b_blk_out, 0, nullptr, 0,
                                              total_M, false, &pf_sc, cfg.fast_i8_prefill, profile);
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }

                // Unified Attn HC residual inject fused with MLP HC RMSNorm
                kd->encode_hc_inject_and_rmsnorm(
                    e_raw,
                    (__bridge void*)b_h_streams, 0,
                    (__bridge void*)b_blk_out, 0,
                    (__bridge void*)b_hc_inj_w, 0,
                    lw.mlp_hc.hc_norm,
                    (__bridge void*)b_h_norm, 0,
                    total_M, mcfg.rms_norm_eps);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                // Unified MLP HC pre-block (b_h_norm already populated by fused inject+rmsnorm!)
                encode_hc_pre(enc, lw.mlp_hc, true, total_M, mcfg.rms_norm_eps, 0ull, /*skip_rmsnorm=*/true, profile);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                // Unified Concurrent Shared Expert || Deduplicated Routed MoE across ALL C slots!
                kd->encode_moe_with_shared_concurrent(
                    e_raw,
                    (__bridge void*)b_x_mid, 0,
                    lw.shared_gate_up, lw.shared_down,
                    (__bridge void*)b_sh_gu, 0,
                    (__bridge void*)b_sh_mid, 0,
                    (__bridge void*)b_sh_out, 0,
                    lw.moe_gate, lw.moe_shared_gate,
                    lw.moe_experts_gu, lw.moe_experts_dn,
                    (__bridge void*)b_blk_out, 0,
                    moe_sc, &pf_sc, cfg.fast_i8_prefill,
                    total_M, 2048, 512, 256, active_moe_topk, 8, profile);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                // Unified MLP HC residual inject (fused with next Attn HC RMSNorm or final_mixer HC RMSNorm)
                if (l + 1 < mcfg.num_hidden_layers) {
                    if (ple.present && (l + 1) == ple.layer_id) {
                        // CRITICAL: Layer 1 PLE modifies b_h_streams BEFORE Layer 1 Attn RMSNorm -> never fuse here!
                        kd->encode_hc_inject_residual(e_raw, (__bridge void*)b_h_streams, 0,
                                                      (__bridge void*)b_blk_out, 0,
                                                      (__bridge void*)b_hc_inj_w, 0, total_M);
                        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        h_norm_ready = false;
                    } else {
                        kd->encode_hc_inject_and_rmsnorm(
                            e_raw,
                            (__bridge void*)b_h_streams, 0,
                            (__bridge void*)b_blk_out, 0,
                            (__bridge void*)b_hc_inj_w, 0,
                            layers[static_cast<size_t>(l + 1)].attn_hc.hc_norm,
                            (__bridge void*)b_h_norm, 0,
                            total_M, mcfg.rms_norm_eps);
                        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        h_norm_ready = true;
                    }
                } else {
                    const bool fuse_final_norm = compute_logits_all || (compute_logits_last && total_M == 1u);
                    if (fuse_final_norm) {
                        kd->encode_hc_inject_and_rmsnorm(
                            e_raw,
                            (__bridge void*)b_h_streams, 0,
                            (__bridge void*)b_blk_out, 0,
                            (__bridge void*)b_hc_inj_w, 0,
                            final_mixer.hc_norm,
                            (__bridge void*)b_h_norm, 0,
                            total_M, mcfg.rms_norm_eps);
                        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        h_norm_ready = true;
                    } else {
                        kd->encode_hc_inject_residual(e_raw, (__bridge void*)b_h_streams, 0,
                                                      (__bridge void*)b_blk_out, 0,
                                                      (__bridge void*)b_hc_inj_w, 0, total_M);
                        if (compute_logits_last) {
                            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        }
                        h_norm_ready = false;
                    }
                }
            }

            // 3. Final Hyper-Connection Mixer + lm_head + GPU Argmax
            if (compute_logits_all || compute_logits_last) {
                const uint32_t rows_out = compute_logits_all ? total_M : 1u;
                const uint64_t h_off_final = compute_logits_all ? 0ull : (uint64_t(total_M - 1u) * 8192ull * 2ull);
                encode_hc_pre(enc, final_mixer, false, rows_out, mcfg.rms_norm_eps, h_off_final, h_norm_ready, profile);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                if (use_lite_head) {
                    // Lite Core 96K/48K 4-bit lm_head (+0 B extra weight RAM!)
                    // + concurrent prompt-unique dynamic extra rows for exact PL/rare-token/JSON fidelity!
                    const uint32_t v_core = static_cast<uint32_t>(lite_core_ids.size());
                    kd->encode_affine4_linear(
                        e_raw, (__bridge void*)b_x_mid, 0, lite_head_a4,
                        nullptr, 0, (__bridge void*)b_lite_logits_f32, 0,
                        rows_out, /*out_is_f32=*/true, /*out_stride=*/lite_active_v, /*col_offset=*/0u);
                    if (lite_extra_n > 0u) {
                        kd->encode_affine8_indexed_gemv_f32(
                            e_raw, (__bridge void*)b_x_mid, 0, lm_head,
                            (__bridge void*)b_lite_shortlist_ids, uint64_t(v_core) * sizeof(int32_t),
                            (__bridge void*)b_lite_logits_f32, 0,
                            rows_out, lite_extra_n, lite_active_v, v_core, ModelProfile::Lite);
                    }
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    if (gpu_top_k > 0u || use_per_row_topk) {
                        // Exact GPU Top-K directly on compact Lite shortlist (ZERO 248K scatter & ZERO CPU scan!)
                        qd->encode_topk_sample_f32(
                            e_raw,
                            (__bridge void*)b_lite_logits_f32, 0,
                            (__bridge void*)b_lite_shortlist_ids, 0,
                            nullptr, 0,
                            use_per_row_topk ? (__bridge void*)b_topk_row_params : nullptr, 0,
                            (__bridge void*)b_topk_ids, 0,
                            (__bridge void*)b_topk_vals, 0,
                            (__bridge void*)b_topk_keep, 0,
                            (__bridge void*)b_argmax_ids, 0,
                            rows_out, lite_active_v, lite_active_v, kGpuTopKStride,
                            gpu_top_k, /*do_sample=*/false);
                    } else {
                        qd->encode_argmax_mapped_f32(
                            e_raw, (__bridge void*)b_lite_logits_f32, 0,
                            (__bridge void*)b_lite_shortlist_ids, 0,
                            (__bridge void*)b_argmax_ids, 0, nullptr, 0,
                            rows_out, lite_active_v);
                    }
                    if (scatter_lite_to_full) {
                        qd->encode_scatter_shortlist_logits_f32(
                            e_raw, (__bridge void*)b_lite_logits_f32, 0,
                            (__bridge void*)b_lite_shortlist_ids, 0,
                            (__bridge void*)b_logits_f32, 0,
                            rows_out, lite_active_v, static_cast<uint32_t>(mcfg.vocab_size));
                    }
                } else {
                    // Full 248K lm_head (exact 8-bit for Full; 4-bit base-only if Lite with --lite-shortlist 0)
                    for (uint32_t m0 = 0; m0 < rows_out; m0 += 32u) {
                        const uint32_t mc = std::min<uint32_t>(32u, rows_out - m0);
                        const uint64_t x_off = uint64_t(m0) * 2048ull * 2ull;
                        const uint64_t y_off = uint64_t(m0) * uint64_t(mcfg.vocab_size) * 4ull;
                        if (lm_head.entry->dtype == DType::BF16) {
                            kd->encode_bf16_linear(e_raw, (__bridge void*)b_x_mid, x_off, lm_head,
                                                   nullptr, 0, (__bridge void*)b_logits_f32, y_off, mc, true);
                        } else {
                            kd->encode_affine8_linear(e_raw, (__bridge void*)b_x_mid, x_off, lm_head,
                                                      nullptr, 0, (__bridge void*)b_logits_f32, y_off,
                                                      mc, true, nullptr, false, profile);
                        }
                    }
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    if (gpu_top_k > 0u || use_per_row_topk) {
                        qd->encode_topk_sample_f32(
                            e_raw,
                            (__bridge void*)b_logits_f32, 0,
                            nullptr, 0,
                            nullptr, 0,
                            use_per_row_topk ? (__bridge void*)b_topk_row_params : nullptr, 0,
                            (__bridge void*)b_topk_ids, 0,
                            (__bridge void*)b_topk_vals, 0,
                            (__bridge void*)b_topk_keep, 0,
                            (__bridge void*)b_argmax_ids, 0,
                            rows_out, static_cast<uint32_t>(mcfg.vocab_size),
                            static_cast<uint32_t>(mcfg.vocab_size), kGpuTopKStride,
                            gpu_top_k, /*do_sample=*/false);
                    } else {
                        qd->encode_argmax_f32(e_raw, (__bridge void*)b_logits_f32, 0,
                                              (__bridge void*)b_argmax_ids, 0,
                                              nullptr, 0, rows_out, static_cast<uint32_t>(mcfg.vocab_size));
                    }
                }
            }

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if ([cb status] != MTLCommandBufferStatusCompleted) {
                NSError* err = [cb error];
                std::string msg = err ? [[err localizedDescription] UTF8String] : "command buffer failed";
                throw std::runtime_error("HeavyMetalBatchEngine GPU forward failed: " + msg);
            }
        }
    }
};

// ============================================================================
// HeavyMetalBatchEngine Public Implementation
// ============================================================================

HeavyMetalBatchEngine::HeavyMetalBatchEngine() : impl_(std::make_unique<Impl>()) {}
HeavyMetalBatchEngine::~HeavyMetalBatchEngine() {
    flush_cache();
}

void HeavyMetalBatchEngine::init(const ServerEngineConfig& cfg) {
    impl_->cfg = cfg;
    impl_->cfg.max_slots = std::clamp<uint32_t>(cfg.max_slots, 1u, 8u);
    impl_->cfg.prefill_chunk = std::max<uint32_t>(cfg.prefill_chunk, 32u);

    impl_->ctx = std::make_unique<MetalContext>(cfg.metallib_path);
    impl_->loader.load(*impl_->ctx, cfg.model_dir, cfg.load_ple, /*ple_gpu_nocopy=*/false);
    impl_->tokenizer.load(cfg.model_dir);
    impl_->kd = std::make_unique<KernelDispatcher>(*impl_->ctx);
    impl_->qd = std::make_unique<QsaPleDispatcher>(*impl_->ctx);

    // Eagerly cache GDN ring batched PSOs for lock-free dispatch in encode_gdn_batched_layer()
    impl_->pso_gdn_conv1d_silu_batched_ring = impl_->ctx->mtl_pipeline_raw("hm_gdn_conv1d_silu_batched_ring");
    impl_->pso_gdn_delta_recurrent_batched_ring = impl_->ctx->mtl_pipeline_raw("hm_gdn_delta_recurrent_batched_ring");
    impl_->pso_gdn_rmsnorm_gated = impl_->ctx->mtl_pipeline_raw("hm_gdn_rmsnorm_gated");

    const auto& m = impl_->loader.manifest();
    const auto& mcfg = m.config;

    impl_->embed_tokens = impl_->loader.get_tensor("model.language_model.embed_tokens.weight");
    impl_->lm_head = impl_->loader.get_tensor("lm_head.weight");
    impl_->final_mixer.hc_norm = impl_->loader.get_tensor("model.language_model.hyper_connection_mixer.hc_norm.weight");
    impl_->final_mixer.mix_down_inject = impl_->loader.get_tensor("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight");
    impl_->final_mixer.mix_up = impl_->loader.get_tensor("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight");

    if (cfg.load_ple && impl_->loader.ple_cpu_mapped()) {
        const std::string pp = "model.language_model.layers." + std::to_string(mcfg.ple_layer_id) + ".ple.";
        impl_->ple.present = true;
        impl_->ple.layer_id = mcfg.ple_layer_id;
        impl_->ple.multipliers = impl_->loader.get_tensor(pp + "ple_embedding.layer_multipliers");
        impl_->ple.vocab_sizes = impl_->loader.get_tensor(pp + "ple_embedding.ngram_heads_vocab_sizes");
        impl_->ple.offsets = impl_->loader.get_tensor(pp + "ple_embedding.ngram_heads_offsets");
        impl_->ple.table = impl_->loader.get_tensor(pp + "ple_embedding.ngram_embedding.weight");
        impl_->ple.kv_proj = impl_->loader.get_tensor(pp + "kv_proj.weight");
        impl_->ple.norm_key = impl_->loader.get_tensor(pp + "norm_key.weight");
        impl_->ple.norm_query = impl_->loader.get_tensor(pp + "norm_query.weight");
        impl_->ple.norm_conv = impl_->loader.get_tensor(pp + "norm_conv.weight");
        impl_->ple.conv_w = impl_->loader.get_tensor(pp + "conv1d.weight");
    }

    impl_->layers.resize(static_cast<size_t>(mcfg.num_hidden_layers));
    int gdn_cnt = 0, qsa_cnt = 0;
    for (int l = 0; l < mcfg.num_hidden_layers; ++l) {
        auto& lw = impl_->layers[static_cast<size_t>(l)];
        const std::string p = "model.language_model.layers." + std::to_string(l) + ".";
        lw.is_full_attn = (l < static_cast<int>(mcfg.layer_types.size()) &&
                           mcfg.layer_types[static_cast<size_t>(l)] == "full_attention");
        lw.attn_hc.hc_norm = impl_->loader.get_tensor(p + "attn_hyper_connection.hc_norm.weight");
        lw.attn_hc.mix_down_inject = impl_->loader.get_tensor(p + "attn_hyper_connection.input_mix_down_inject.weight");
        lw.attn_hc.mix_up = impl_->loader.get_tensor(p + "attn_hyper_connection.input_mix_weight_up.weight");
        lw.mlp_hc.hc_norm = impl_->loader.get_tensor(p + "mlp_hyper_connection.hc_norm.weight");
        lw.mlp_hc.mix_down_inject = impl_->loader.get_tensor(p + "mlp_hyper_connection.input_mix_down_inject.weight");
        lw.mlp_hc.mix_up = impl_->loader.get_tensor(p + "mlp_hyper_connection.input_mix_weight_up.weight");

        if (!lw.is_full_attn) {
            lw.sub_idx = gdn_cnt++;
            lw.gdn.in_proj_qkvz = impl_->loader.get_tensor(p + "linear_attn.in_proj_qkvz.weight");
            lw.gdn.in_proj_ab = impl_->loader.get_tensor(p + "linear_attn.in_proj_ab.weight");
            lw.gdn.conv_w = impl_->loader.get_tensor(p + "linear_attn.conv1d.weight");
            lw.gdn.a_log = impl_->loader.get_tensor(p + "linear_attn.A_log");
            lw.gdn.dt_bias = impl_->loader.get_tensor(p + "linear_attn.dt_bias");
            lw.gdn.norm_w = impl_->loader.get_tensor(p + "linear_attn.norm.weight");
            lw.gdn.out_proj = impl_->loader.get_tensor(p + "linear_attn.out_proj.weight");
        } else {
            lw.sub_idx = qsa_cnt++;
            lw.qsa.qkv_idx_proj = impl_->loader.get_tensor(p + "self_attn.qkv_idx_proj.weight");
            lw.qsa.q_norm = impl_->loader.get_tensor(p + "self_attn.q_norm.weight");
            lw.qsa.k_norm = impl_->loader.get_tensor(p + "self_attn.k_norm.weight");
            lw.qsa.q_idx_norm = impl_->loader.get_tensor(p + "self_attn.indexer.q_layernorm.weight");
            lw.qsa.k_idx_norm = impl_->loader.get_tensor(p + "self_attn.indexer.k_layernorm.weight");
            lw.qsa.o_proj = impl_->loader.get_tensor(p + "self_attn.o_proj.weight");
        }

        lw.shared_gate_up = impl_->loader.get_tensor(p + "mlp.shared_expert.gate_up_proj.weight");
        lw.shared_down = impl_->loader.get_tensor(p + "mlp.shared_expert.down_proj.weight");
        lw.moe_gate = impl_->loader.get_tensor(p + "mlp.gate.weight");
        lw.moe_shared_gate = impl_->loader.get_tensor(p + "mlp.shared_expert_gate.weight");
        lw.moe_experts_gu = impl_->loader.get_tensor(p + "mlp.experts.gate_up_proj");
        lw.moe_experts_dn = impl_->loader.get_tensor(p + "mlp.experts.down_proj");
    }
    impl_->num_gdn_layers = static_cast<uint32_t>(gdn_cnt);
    impl_->num_qsa_layers = static_cast<uint32_t>(qsa_cnt);

    // On-the-fly GPU quantization of all 81 HC weight pairs to AFFINE8_G64 (~16 MiB Private pool).
    // Full profile keeps exact BF16 HC unless cfg.quantize_hc_affine8 == true; Lite always uses A8 HC at M<=8!
    if (impl_->cfg.quantize_hc_affine8 || impl_->cfg.enable_lite_endpoint) {
        impl_->build_hc_affine8_pool();
    }

    // Allocate unified Trellis-KV pool + PrefixCache
    const uint32_t min_pages = std::max<uint32_t>(
        (impl_->cfg.max_seq_len + kTrellisPageSize - 1u) / kTrellisPageSize, 256u);
    const uint32_t pool_pages = std::max(impl_->cfg.kv_pool_pages, min_pages);
    impl_->cfg.kv_pool_pages = pool_pages;
    TrellisKvPoolConfig tcfg;
    tcfg.num_layers = impl_->num_qsa_layers; // 10 trunk QSA layers (Mtp3Drafter owns its own layer-0 KV)
    tcfg.max_pages = pool_pages;
    tcfg.num_kv_heads = static_cast<uint32_t>(mcfg.num_key_value_heads);
    tcfg.page_size = kTrellisPageSize;
    tcfg.max_batch_tokens = 32;
    tcfg.max_splits = 64;
    impl_->trellis_pool = std::make_unique<TrellisKvPool>(*impl_->ctx, tcfg);
    impl_->kv_storage = std::make_unique<BatchTrellisKvStorageAdapter>(impl_->trellis_pool.get());

    if (impl_->cfg.enable_prefix_cache) {
        PrefixCacheConfig pcfg;
        pcfg.max_l1_pages = pool_pages;
        pcfg.kv_page_bytes = impl_->kv_storage->page_bytes();
        pcfg.gdn_snapshot_budget = impl_->cfg.gdn_snapshot_budget;
        pcfg.anchor_interval = impl_->cfg.anchor_interval;
        pcfg.min_turn_anchor_seq_len = 512;
        pcfg.enable_l2 = true;
        pcfg.cache_dir = impl_->cfg.cache_dir;
        pcfg.max_l2_bytes = impl_->cfg.max_l2_bytes;
        pcfg.max_l2_anchor_ratio = 0.50;
        pcfg.namespace_fingerprint = compute_model_cache_fingerprint(
            impl_->loader.manifest(), impl_->cfg.fast_i8_prefill);
        impl_->prefix_cache = std::make_unique<PrefixCache>(pcfg, impl_->kv_storage.get());
    }

    // Allocate contiguous multi-slot GDN 4-ring state pools (0 GPU rollback copies!)
    // When mtp3_enabled == true: 4 buffers/slot (indexed by slot_id * 4 + gdn_ring_idx).
    // Disable MTP3 if checkpoint omits MTP weights or embed_tokens is CPU-only mmap (saves 3x GDN RAM!).
    if (impl_->cfg.mtp3_enabled &&
        (!Mtp3Drafter::has_mtp_weights(m) || impl_->embed_tokens.mtl_buffer_raw == nullptr)) {
        impl_->cfg.mtp3_enabled = false;
    }

    // When mtp3_enabled == false: 1 buffer/slot (saves 3x RAM!).
    id<MTLDevice> dev = (__bridge id<MTLDevice>)impl_->ctx->mtl_device_raw();
    const uint32_t S_max = impl_->cfg.max_slots;
    impl_->gdn_ring_stride = impl_->cfg.mtp3_enabled ? 4u : 1u;
    const size_t ring_entries = size_t(S_max) * size_t(impl_->gdn_ring_stride);
    impl_->gdn_pools.resize(impl_->num_gdn_layers);
    for (auto& gp : impl_->gdn_pools) {
        gp.conv_state_pool = alloc_shared(dev, ring_entries * 8192ull * 3 * 2);
        gp.s_state_pool = alloc_shared(dev, ring_entries * 32ull * 128 * 128 * 4);
    }

    // Allocate per-slot PLE & QSA states (idx_k_comp starts compact at <=32K tok = 20 MiB/slot
    // and grows dynamically up to full 1M context on demand, shrinking back on slot release!)
    const uint32_t max_blocks = std::max<uint32_t>((impl_->cfg.max_seq_len + 3u) / 4u, 64u);
    const uint32_t init_idx_blocks = std::min<uint32_t>(max_blocks, 8192u);
    const uint32_t max_slot_pages = std::max<uint32_t>(
        1u, (impl_->cfg.max_seq_len + kTrellisPageSize - 1u) / kTrellisPageSize);
    impl_->slots.resize(S_max);
    for (uint32_t sid = 0; sid < S_max; ++sid) {
        auto& sl = impl_->slots[sid];
        sl.max_slot_pages = max_slot_pages;
        sl.ple_conv_state = alloc_shared(dev, 8192ull * 9 * 2);
        sl.b_page_table = alloc_shared(dev, size_t(max_slot_pages) * sizeof(int32_t));
        sl.last_h4.resize(8192u);
        sl.pre_ple_conv.resize(8192u * 9u);
        sl.verify_ple_gnorm.resize(4u * 8192u);
        sl.verify_h4.resize(4u * 8192u);
        sl.qsa.resize(impl_->num_qsa_layers);
        sl.idx_blocks_cap = init_idx_blocks;
        for (auto& q : sl.qsa) {
            q.idx_k_comp = alloc_shared(dev, uint64_t(init_idx_blocks) * 128 * 2);
            q.idx_tail_k = alloc_shared(dev, 4 * 128 * 2);
            q.idx_tail_pos = alloc_shared(dev, 4 * 3 * 4);
            q.pre_tail_k.resize(4u * 128u);
            q.pre_tail_pos.resize(4u * 3u);
            q.verify_k_raw.resize(4u * 128u);
        }
        reset_slot(sid);
    }

    // Initialize native Qwen4 MTP3 Drafter (if enabled and weights exist).
    // Cap MTP3's private local KV window at 32K tokens (~74 MiB/slot instead of 2.33 GiB/slot at 1M!):
    // MTP3 is already conditioned on the trunk's exact 4-stream hidden state encoding the full 1M context,
    // and smoothly rolls over its local window if an uncached suffix exceeds 32K tokens.
    const bool lm_head_is_a8 =
        impl_->lm_head.entry != nullptr &&
        (impl_->lm_head.entry->dtype == DType::AFFINE8_G64 ||
         impl_->lm_head.entry->dtype == DType::AFFINE8_PROG_G64);
    const uint32_t vocab_u32 = static_cast<uint32_t>(m.config.vocab_size);
    const bool want_lite_shortlist =
        impl_->cfg.enable_lite_endpoint && lm_head_is_a8 &&
        impl_->cfg.lite_vocab_shortlist > 0u &&
        impl_->cfg.lite_vocab_shortlist < vocab_u32;
    const uint32_t lite_core_sz = want_lite_shortlist ? impl_->cfg.lite_vocab_shortlist : 0u;

    if (impl_->cfg.mtp3_enabled && Mtp3Drafter::has_mtp_weights(m)) {
        Mtp3Config m3;
        m3.max_seq_len = std::min<uint32_t>(impl_->cfg.max_seq_len, 32768u);
        m3.max_slots = S_max;
        m3.max_draft_k = 3;
        // Keep single-layer MTP3 prefill chunk at <= 512 (saves 317+ MiB scratch RAM at trunk chunk=2048!)
        m3.prefill_chunk = std::min<uint32_t>(impl_->cfg.prefill_chunk, 512u);
        m3.fast_i8_prefill = impl_->cfg.fast_i8_prefill;
        m3.use_affine4_draft_head = impl_->cfg.mtp3_affine4_draft_head;
        m3.quantize_hc_affine8 = impl_->cfg.mtp3_quantize_hc_affine8;
        m3.lite_moe_topk = std::clamp<uint32_t>(impl_->cfg.lite_moe_topk, 1u, 8u);
        if (impl_->cfg.mtp3_affine4_draft_head &&
            impl_->cfg.mtp3_draft_vocab_shortlist > 0u &&
            impl_->cfg.mtp3_draft_vocab_shortlist < vocab_u32) {
            const uint32_t core_sz = std::max(impl_->cfg.mtp3_draft_vocab_shortlist, lite_core_sz);
            m3.draft_vocab_core_ids = build_qwen4_vocab_shortlist(
                impl_->tokenizer, core_sz, lite_core_sz);
            m3.lite_core_vocab_size = lite_core_sz;
        }
        impl_->mtp_drafter = std::make_unique<Mtp3Drafter>();
        impl_->mtp_drafter->init(*impl_->ctx, impl_->loader, m3);
    }

    // Bind Lite trunk Core 48K 4-bit lm_head: shares MTP3's 4-bit buffer prefix (+0 B extra weight RAM!)
    // or falls back to standalone 56.6 MiB Core 48K 4-bit buffer if MTP3 is disabled / unshortlisted.
    if (want_lite_shortlist) {
        if (impl_->mtp_drafter &&
            impl_->mtp_drafter->lite_core_shortlist_size() > 0u &&
            impl_->mtp_drafter->shared_lm_head_a4().w_q4_buf != nullptr) {
            impl_->lite_head_a4 = impl_->mtp_drafter->shared_lm_head_a4();
            impl_->lite_head_a4.N = impl_->mtp_drafter->lite_core_shortlist_size();
            const auto& full_core = impl_->mtp_drafter->core_vocab_ids();
            impl_->lite_core_ids.assign(
                full_core.begin(),
                full_core.begin() + static_cast<ptrdiff_t>(impl_->lite_head_a4.N));
        } else {
            impl_->lite_core_ids = build_qwen4_vocab_shortlist(impl_->tokenizer, lite_core_sz);
            const uint32_t N_lite = static_cast<uint32_t>(impl_->lite_core_ids.size());
            const uint32_t K_lm = static_cast<uint32_t>(impl_->lm_head.entry->shape[1]);
            impl_->b_lite_head_q4_owned = alloc_private(dev, size_t(N_lite) * size_t(K_lm / 2u));
            impl_->b_lite_head_sb_owned = alloc_private(dev, size_t(N_lite) * size_t(K_lm / 64u) * sizeof(AffineScaleBias));
            impl_->lite_head_a4.w_q4_buf = (__bridge void*)impl_->b_lite_head_q4_owned;
            impl_->lite_head_a4.w_sb_buf = (__bridge void*)impl_->b_lite_head_sb_owned;
            impl_->lite_head_a4.w_q4_off = 0;
            impl_->lite_head_a4.w_sb_off = 0;
            impl_->lite_head_a4.N = N_lite;
            impl_->lite_head_a4.K = K_lm;

            id<MTLBuffer> tmp_ids = alloc_shared(dev, size_t(N_lite) * sizeof(int32_t));
            std::memcpy([tmp_ids contents], impl_->lite_core_ids.data(), size_t(N_lite) * sizeof(int32_t));
            @autoreleasepool {
                id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)impl_->ctx->mtl_queue_raw();
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                impl_->kd->encode_requant_affine8_to_affine4_indexed(
                    (__bridge void*)enc, impl_->lm_head, (__bridge void*)tmp_ids, 0, impl_->lite_head_a4);
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if ([cb status] != MTLCommandBufferStatusCompleted) {
                    throw std::runtime_error("HeavyMetalBatchEngine standalone Lite Core 48K lm_head requant failed");
                }
            }
        }

        impl_->lite_core_mask.assign(vocab_u32, 0u);
        for (int32_t tid : impl_->lite_core_ids) {
            if (tid >= 0 && static_cast<uint32_t>(tid) < vocab_u32) {
                impl_->lite_core_mask[static_cast<size_t>(tid)] = 1u;
            }
        }
        const size_t cap_ids = impl_->lite_core_ids.size() + size_t(Impl::kMaxLiteExtraVocab);
        impl_->b_lite_shortlist_ids = alloc_shared(dev, cap_ids * sizeof(int32_t));
        std::memcpy([impl_->b_lite_shortlist_ids contents],
                    impl_->lite_core_ids.data(),
                    impl_->lite_core_ids.size() * sizeof(int32_t));
        impl_->ensure_lite_logits_scratch(32u);
    }

    if (impl_->cfg.load_vision_on_start && m.config.vision_depth > 0) {
        impl_->ensure_vision();
    }

    if (impl_->cfg.warmup) {
        warmup();
    }
}

void HeavyMetalBatchEngine::warmup() {
    reset_slot(0);
    std::vector<int32_t> dummy_tok = {kEosTokenId};
    std::vector<uint32_t> dummy_pages = {0u};
    PrefillChunkRequest preq{};
    preq.slot_id = 0;
    preq.past_len = 0;
    preq.tokens = dummy_tok;
    preq.kv_page_ids = dummy_pages;
    preq.need_last_logits = true;
    preq.need_last_hidden = (impl_->mtp_drafter != nullptr);
    (void)prefill_slot(preq);
    if (impl_->mtp_drafter) {
        DraftMtp3Request dreq{};
        dreq.slot_id = 0;
        dreq.pos = 0;
        dreq.committed_token = kEosTokenId;
        dreq.k = 3;
        (void)draft_mtp3(dreq);
    }
    reset_slot(0);
}

HeavyMetalBatchEngine::SlotMultimodalInput HeavyMetalBatchEngine::prepare_multimodal(
    const std::vector<int32_t>& prompt_ids,
    const std::vector<ExtractedImage>& images
) {
    SlotMultimodalInput out;
    if (images.empty()) {
        out.expanded_token_ids = prompt_ids;
        out.mrope = compute_mrope_positions(prompt_ids, {});
        return out;
    }

    VisionEncoder& ve = impl_->ensure_vision();
    std::vector<GridTHW> grids;
    std::vector<Hash256> img_hashes;
    std::vector<VisionEncodingResult> results;
    grids.reserve(images.size());
    img_hashes.reserve(images.size());
    results.reserve(images.size());

    size_t total_vis_tokens = 0;
    for (const auto& img : images) {
        VisionEncodingResult res = ve.encode_image(img.bytes);
        out.vision_ms += res.encode_ms;
        grids.push_back(res.grid);
        img_hashes.push_back(compute_image_hash(img.bytes.data(), img.bytes.size(),
                                                static_cast<uint32_t>(res.grid.w),
                                                static_cast<uint32_t>(res.grid.h)));
        total_vis_tokens += static_cast<size_t>(res.num_tokens);
        results.push_back(std::move(res));
    }

    out.vision_embeds.resize(total_vis_tokens * 2048u);
    size_t dst_tok = 0;
    for (const auto& res : results) {
        std::memcpy(out.vision_embeds.data() + dst_tok * 2048u,
                    res.embeddings.data(),
                    res.embeddings.size() * sizeof(bf16_t));
        dst_tok += static_cast<size_t>(res.num_tokens);
    }

    out.expanded_token_ids = expand_image_pad_tokens(prompt_ids, grids, 2, kImageTokenId);
    out.mrope = compute_mrope_positions(out.expanded_token_ids, grids);

    size_t img_i = 0;
    for (size_t pos = 0; pos < out.expanded_token_ids.size(); ) {
        if (out.expanded_token_ids[pos] == kImageTokenId && img_i < results.size()) {
            const uint32_t cnt = static_cast<uint32_t>(results[img_i].num_tokens);
            out.vision_spans.push_back(VisionSpan{static_cast<uint32_t>(pos), cnt, img_hashes[img_i]});
            pos += cnt;
            ++img_i;
        } else {
            ++pos;
        }
    }
    return out;
}

void HeavyMetalBatchEngine::attach_slot_multimodal(uint64_t request_id, SlotMultimodalInput mm) {
    std::lock_guard<std::mutex> lk(impl_->mm_mu);
    impl_->pending_mm[request_id] = std::move(mm);
}

void HeavyMetalBatchEngine::erase_pending_multimodal(uint64_t request_id) {
    std::lock_guard<std::mutex> lk(impl_->mm_mu);
    impl_->pending_mm.erase(request_id);
}

void HeavyMetalBatchEngine::bind_request_to_slot(uint32_t slot_id, uint64_t request_id) {
    if (slot_id >= impl_->slots.size()) return;
    std::lock_guard<std::mutex> lk(impl_->mm_mu);
    auto it = impl_->pending_mm.find(request_id);
    if (it != impl_->pending_mm.end()) {
        impl_->slots[slot_id].mm = std::move(it->second);
        impl_->slots[slot_id].has_multimodal = true;
        impl_->slots[slot_id].bound_request_id = request_id;
        impl_->pending_mm.erase(it);
    }
}

size_t HeavyMetalBatchEngine::vocab_size() const noexcept {
    return static_cast<size_t>(impl_->loader.manifest().config.vocab_size);
}

void HeavyMetalBatchEngine::reset_slot(uint32_t slot_id) {
    if (slot_id >= impl_->slots.size()) throw std::out_of_range("reset_slot invalid slot_id");
    auto& sl = impl_->slots[slot_id];
    sl.seq_len = 0;
    sl.rope_delta = 0;
    sl.gdn_ring_idx = 0;
    sl.mtp_kv_origin = 0;
    sl.has_last_h4 = false;
    sl.saved_idx_pages = 0;
    sl.ple_prev_tokens[0] = kEosTokenId;
    sl.ple_prev_tokens[1] = kEosTokenId;
    sl.verify_past_len = 0;
    sl.verify_num_tokens = 0;
    sl.verify_tokens.clear();
    sl.page_ids.clear();
    sl.synced_pages.clear();
    sl.synced_disjoint_range = false;
    sl.has_multimodal = false;
    sl.bound_request_id = 0;
    sl.mm = SlotMultimodalInput{};
    sl.mtp_extra_vocab_ids.clear();
    sl.mtp_extra_vocab_set.clear();
    sl.mtp_extra_scanned_prompt = 0;

    std::memset([sl.ple_conv_state contents], 0, [sl.ple_conv_state length]);
    for (auto& q : sl.qsa) {
        std::memset([q.idx_tail_k contents], 0, [q.idx_tail_k length]);
        std::memset([q.idx_tail_pos contents], 0, [q.idx_tail_pos length]);
    }
    const size_t conv_slot_bytes = 8192ull * 3 * 2;
    const size_t s_slot_bytes = 32ull * 128 * 128 * 4;
    const size_t active_entry = size_t(slot_id) * size_t(impl_->gdn_ring_stride);
    for (auto& gp : impl_->gdn_pools) {
        std::memset(static_cast<uint8_t*>([gp.conv_state_pool contents]) + active_entry * conv_slot_bytes,
                    0, conv_slot_bytes);
        std::memset(static_cast<uint8_t*>([gp.s_state_pool contents]) + active_entry * s_slot_bytes,
                    0, s_slot_bytes);
    }
    if (impl_->mtp_drafter) {
        impl_->mtp_drafter->reset(slot_id);
    }
}

void HeavyMetalBatchEngine::release_slot(uint32_t slot_id) {
    if (slot_id >= impl_->slots.size()) return;
    auto& sl = impl_->slots[slot_id];
    if (sl.bound_request_id != 0) {
        std::lock_guard<std::mutex> lk(impl_->mm_mu);
        impl_->pending_mm.erase(sl.bound_request_id);
    }
    sl.has_multimodal = false;
    sl.bound_request_id = 0;
    sl.mm = SlotMultimodalInput{};
    sl.mtp_extra_vocab_ids.clear();
    sl.mtp_extra_vocab_set.clear();
    sl.mtp_extra_scanned_prompt = 0;
    impl_->shrink_slot_idx_if_oversized(sl);
}

PrefillChunkOutput HeavyMetalBatchEngine::prefill_slot(const PrefillChunkRequest& req) {
    PrefillChunkOutput out;
    if (req.tokens.empty()) return out;
    const uint32_t sid = req.slot_id;
    auto& sl = impl_->slots.at(sid);

    // Pick up any multimodal payload attached to req.request_id
    if (req.request_id != 0 && sl.bound_request_id != req.request_id) {
        bind_request_to_slot(sid, req.request_id);
    }

    const uint32_t total_toks = static_cast<uint32_t>(req.tokens.size());
    sl.verify_num_tokens = 0;

    // Track prompt-unique extra tokens outside Core shortlist (Core 96K for Full MTP3, Core 48K for Lite trunk+MTP3)
    {
        const int32_t vocab_i = static_cast<int32_t>(vocab_size());
        if (!req.prompt_tokens.empty()) {
            if (req.prompt_tokens.size() > sl.mtp_extra_scanned_prompt) {
                for (size_t p = sl.mtp_extra_scanned_prompt; p < req.prompt_tokens.size(); ++p) {
                    impl_->add_slot_extra_vocab(sl, req.prompt_tokens[p], req.profile, vocab_i);
                }
                sl.mtp_extra_scanned_prompt = req.prompt_tokens.size();
            }
        } else {
            for (int32_t tid : req.tokens) {
                impl_->add_slot_extra_vocab(sl, tid, req.profile, vocab_i);
            }
        }
    }

    // Bind active page table (or disjoint per-slot partition when PrefixCache is disabled)
    impl_->sync_or_build_slot_pages(sl, sid, uint64_t(req.past_len) + total_toks, req.kv_page_ids);

    impl_->ensure_slot_idx_capacity(sl, req.past_len + total_toks);
    const uint32_t sub_chunk = impl_->cfg.prefill_chunk;
    const size_t vocab = vocab_size();

    // Process in GPU sub-chunks <= prefill_chunk (e.g. 512)
    for (uint32_t off = 0; off < total_toks; off += sub_chunk) {
        const uint32_t c = std::min<uint32_t>(sub_chunk, total_toks - off);
        const uint32_t past = req.past_len + off;
        const bool is_last_sub = (off + c == total_toks);
        const bool want_logits = is_last_sub && req.need_last_logits;

        impl_->ensure_scratch(c, 1u);

        // Token IDs & KV positions
        std::memcpy([impl_->b_tok_ids contents], req.tokens.data() + off, size_t(c) * 4);
        auto* kvp = static_cast<int32_t*>([impl_->b_kv_pos contents]);
        for (uint32_t m = 0; m < c; ++m) kvp[m] = static_cast<int32_t>(past + m);

        // 3D MRoPE coordinates [3, c]
        auto* r3d = static_cast<int32_t*>([impl_->b_rope_3d contents]);
        if (sl.has_multimodal && past + c <= sl.mm.mrope.seq_len) {
            std::memcpy(r3d,          sl.mm.mrope.pos_t.data() + past, c * 4);
            std::memcpy(r3d + c,      sl.mm.mrope.pos_h.data() + past, c * 4);
            std::memcpy(r3d + 2u * c, sl.mm.mrope.pos_w.data() + past, c * 4);
        } else {
            for (uint32_t m = 0; m < c; ++m) {
                const int32_t p = static_cast<int32_t>(past + m) + sl.rope_delta;
                r3d[m] = p;
                r3d[c + m] = p;
                r3d[2u * c + m] = p;
            }
        }

        // Multimodal Vision or CPU-mmap embed.bin embedding scatter into 4-stream HC
        const bool embed_is_cpu_only = (impl_->embed_tokens.mtl_buffer_raw == nullptr);
        bool cpu_embed_filled = embed_is_cpu_only;
        if (!cpu_embed_filled && sl.has_multimodal && !sl.mm.vision_embeds.empty()) {
            for (uint32_t m = 0; m < c; ++m) {
                if (req.tokens[off + m] == kImageTokenId) {
                    cpu_embed_filled = true;
                    break;
                }
            }
        }
        if (cpu_embed_filled) {
            size_t vis_idx = 0;
            if (sl.has_multimodal && !sl.mm.vision_embeds.empty()) {
                for (uint32_t p = 0; p < past && p < sl.mm.expanded_token_ids.size(); ++p) {
                    if (sl.mm.expanded_token_ids[p] == kImageTokenId) ++vis_idx;
                }
            }
            const auto* emb_tbl = reinterpret_cast<const bf16_t*>(impl_->embed_tokens.data_cpu);
            auto* h_dst = static_cast<bf16_t*>([impl_->b_h_streams contents]);
            for (uint32_t m = 0; m < c; ++m) {
                const bf16_t* src = nullptr;
                if (sl.has_multimodal && !sl.mm.vision_embeds.empty() && req.tokens[off + m] == kImageTokenId) {
                    src = sl.mm.vision_embeds.data() + vis_idx * 2048u;
                    ++vis_idx;
                } else {
                    const uint32_t tid = (req.tokens[off + m] >= 0 && size_t(req.tokens[off + m]) < vocab)
                                             ? static_cast<uint32_t>(req.tokens[off + m])
                                             : 0u;
                    src = emb_tbl + size_t(tid) * 2048u;
                }
                bf16_t* row = h_dst + size_t(m) * 8192u;
                for (uint32_t s = 0; s < 4u; ++s) {
                    std::memcpy(row + size_t(s) * 2048u, src, 2048u * sizeof(bf16_t));
                }
            }
        }

        // Pure CPU mmap PLE gather
        impl_->gather_ple_cpu_for_slice(
            req.tokens.data() + off, c, sl.ple_prev_tokens,
            static_cast<bf16_t*>([impl_->b_ple_embed contents]));

        const uint32_t pf_gpu_topk = (want_logits && req.gpu_top_k > 0 && req.gpu_top_k <= 64)
                                         ? static_cast<uint32_t>(req.gpu_top_k)
                                         : 0u;
        const bool pf_scatter_lite = !req.allow_compact_shortlist;
        std::vector<Impl::SlotSliceDesc> slices = {
            Impl::SlotSliceDesc{sid, past, 0u, c, 0ull}
        };
        impl_->run_unified_forward(slices, c, cpu_embed_filled, /*save_spec_hist=*/false,
                                   /*compute_logits_all=*/false, /*compute_logits_last=*/want_logits,
                                   req.profile, pf_gpu_topk, /*use_per_row_topk=*/false, pf_scatter_lite);

        // Sync MTP3 QSA KV cache with trunk 4-stream hidden states across all prompt transitions,
        // skipping wasted prefill outside the final mtp_cap window and using zero-copy GPU buffers!
        const auto* h4_out = static_cast<const bf16_t*>([impl_->b_h_streams contents]);
        if (req.prepare_mtp && impl_->mtp_drafter) {
            const uint32_t mtp_cap = impl_->mtp_drafter->config().max_seq_len;
            const bool skip_mtp_for_window =
                !is_last_sub && (total_toks + 8u > mtp_cap) && (off + mtp_cap <= total_toks + 8u);
            if (skip_mtp_for_window) {
                if (impl_->mtp_drafter->seq_len(sid) > 0u) {
                    impl_->mtp_drafter->reset(sid);
                }
            } else {
                const uint32_t cur_mtp = impl_->mtp_drafter->seq_len(sid);
                const bool contiguous = sl.has_last_h4 &&
                                        (past > sl.mtp_kv_origin) &&
                                        ((past - 1u) - sl.mtp_kv_origin == cur_mtp);
                if (!contiguous) {
                    // Fresh window starting at `past`: zero-copy directly on GPU b_h_streams!
                    if (cur_mtp > 0u) impl_->mtp_drafter->reset(sid);
                    sl.mtp_kv_origin = past;
                    if (c > 1u && c - 1u + 8u <= mtp_cap) {
                        impl_->mtp_drafter->prefill_mtp_gpu(
                            (__bridge void*)impl_->b_h_streams, 0,
                            req.tokens.data() + off + 1u, c - 1u, 0u, sid, nullptr, req.profile);
                    }
                } else {
                    const uint32_t mtp_past = cur_mtp;
                    if (mtp_past + c + 8u > mtp_cap) {
                        // Roll over local 32K MTP3 KV window cleanly at current sub-chunk boundary
                        impl_->mtp_drafter->reset(sid);
                        sl.mtp_kv_origin = past;
                        if (c > 1u && c - 1u + 8u <= mtp_cap) {
                            impl_->mtp_drafter->prefill_mtp_gpu(
                                (__bridge void*)impl_->b_h_streams, 0,
                                req.tokens.data() + off + 1u, c - 1u, 0u, sid, nullptr, req.profile);
                        }
                    } else {
                        // Stitch previous chunk's last hidden with req.tokens[off], plus remaining c-1 transitions
                        // using a persistent reusable Shared GPU buffer (zero heap alloc + single GPU CB!)
                        impl_->ensure_mtp_stitch(c);
                        auto* stitch_dst = static_cast<bf16_t*>([impl_->b_mtp_stitch contents]);
                        std::memcpy(stitch_dst, sl.last_h4.data(), 8192u * sizeof(bf16_t));
                        if (c > 1u) {
                            std::memcpy(stitch_dst + 8192u, h4_out, size_t(c - 1u) * 8192u * sizeof(bf16_t));
                        }
                        impl_->mtp_drafter->prefill_mtp_gpu(
                            (__bridge void*)impl_->b_mtp_stitch, 0,
                            req.tokens.data() + off, c, mtp_past, sid, nullptr, req.profile);
                    }
                }
            }
        }

        sl.has_last_h4 = (req.prepare_mtp && impl_->mtp_drafter) || (is_last_sub && req.need_last_hidden);
        if (sl.has_last_h4) {
            std::memcpy(sl.last_h4.data(), h4_out + size_t(c - 1u) * 8192u, 8192u * sizeof(bf16_t));
        }
        sl.seq_len = past + c;

        if (want_logits) {
            if (impl_->last_used_lite_head && !pf_scatter_lite) {
                out.last_logits_view = static_cast<const float*>([impl_->b_lite_logits_f32 contents]);
                out.last_id_map = static_cast<const int32_t*>([impl_->b_lite_shortlist_ids contents]);
                out.last_logits_vocab = impl_->last_lite_active_v;
            } else {
                out.last_logits_view = static_cast<const float*>([impl_->b_logits_f32 contents]);
                out.last_id_map = nullptr;
                out.last_logits_vocab = vocab;
            }
            out.last_argmax = static_cast<const int32_t*>([impl_->b_argmax_ids contents])[0];
            if (pf_gpu_topk > 0u) {
                const uint32_t keep = std::min<uint32_t>(
                    static_cast<const uint32_t*>([impl_->b_topk_keep contents])[0],
                    Impl::kGpuTopKStride);
                if (keep > 0u) {
                    const auto* tids = static_cast<const int32_t*>([impl_->b_topk_ids contents]);
                    const auto* tvals = static_cast<const float*>([impl_->b_topk_vals contents]);
                    out.last_topk_ids.assign(tids, tids + keep);
                    out.last_topk_vals.assign(tvals, tvals + keep);
                }
            }
        }
    }

    if (sl.has_multimodal && req.need_last_logits) {
        sl.rope_delta = sl.mm.mrope.rope_delta;
    }

    // Persist newly completed 64-tok QSA indexer blocks into paged storage before scheduler commits pages!
    impl_->save_completed_idx_pages(sl, sl.seq_len);

    if (req.need_last_hidden) {
        out.last_hidden_4s = sl.last_h4;
    }
    return out;
}

std::vector<DecodeVerifySlotOutput> HeavyMetalBatchEngine::decode_verify_batch(
    std::span<const DecodeVerifySlotInput> inputs
) {
    std::vector<DecodeVerifySlotOutput> outputs;
    if (inputs.empty()) return outputs;

    const size_t vocab = vocab_size();
    const int32_t vocab_i = static_cast<int32_t>(vocab);
    ModelProfile batch_profile = inputs[0].profile;
    uint32_t total_M = 0;
    for (const auto& in : inputs) {
        total_M += 1u + static_cast<uint32_t>(in.draft_tokens.size());
        if (in.profile != batch_profile) {
            batch_profile = ModelProfile::Full; // Defensive fallback if caller ever mixes profiles
        }
    }
    impl_->ensure_scratch(total_M, total_M);

    auto* tok_dst = static_cast<int32_t*>([impl_->b_tok_ids contents]);
    auto* kvp_dst = static_cast<int32_t*>([impl_->b_kv_pos contents]);
    auto* r3d_base = static_cast<int32_t*>([impl_->b_rope_3d contents]);
    auto* ple_dst = static_cast<bf16_t*>([impl_->b_ple_embed contents]);

    std::vector<Impl::SlotSliceDesc> slices;
    slices.reserve(inputs.size());
    bool any_speculative = false;

    uint32_t cur_off = 0;
    uint32_t r3d_int_off = 0;
    for (const auto& in : inputs) {
        auto& sl = impl_->slots.at(in.slot_id);
        const uint32_t M_s = 1u + static_cast<uint32_t>(in.draft_tokens.size());
        impl_->ensure_slot_idx_capacity(sl, in.past_len + M_s);
        if (M_s > 1u) any_speculative = true;

        impl_->sync_or_build_slot_pages(sl, in.slot_id, uint64_t(in.past_len) + M_s, in.kv_page_ids);

        // Snapshot PLE & QSA tail BEFORE verify if M_s > 1 (154 KiB total = ~3 us!)
        sl.verify_past_len = in.past_len;
        sl.verify_num_tokens = M_s;
        sl.verify_tokens.resize(M_s);
        sl.verify_tokens[0] = in.committed_token;
        impl_->add_slot_extra_vocab(sl, in.committed_token, in.profile, vocab_i);
        for (uint32_t k = 0; k < in.draft_tokens.size(); ++k) {
            sl.verify_tokens[1u + k] = in.draft_tokens[k];
            impl_->add_slot_extra_vocab(sl, in.draft_tokens[k], in.profile, vocab_i);
        }
        if (M_s > 1u) {
            sl.pre_ple_prev[0] = sl.ple_prev_tokens[0];
            sl.pre_ple_prev[1] = sl.ple_prev_tokens[1];
            std::memcpy(sl.pre_ple_conv.data(), [sl.ple_conv_state contents], sl.pre_ple_conv.size() * sizeof(bf16_t));
            for (uint32_t q = 0; q < impl_->num_qsa_layers; ++q) {
                std::memcpy(sl.qsa[q].pre_tail_k.data(), [sl.qsa[q].idx_tail_k contents], 4u * 128u * sizeof(bf16_t));
                std::memcpy(sl.qsa[q].pre_tail_pos.data(), [sl.qsa[q].idx_tail_pos contents], 4u * 3u * sizeof(int32_t));
            }
        }

        // Pack token IDs, KV positions, and per-slot [3, M_s] MRoPE coords
        for (uint32_t m = 0; m < M_s; ++m) {
            tok_dst[cur_off + m] = sl.verify_tokens[m];
            kvp_dst[cur_off + m] = static_cast<int32_t>(in.past_len + m);
            const int32_t rp = static_cast<int32_t>(in.past_len + m) + sl.rope_delta;
            r3d_base[r3d_int_off + m] = rp;
            r3d_base[r3d_int_off + M_s + m] = rp;
            r3d_base[r3d_int_off + 2u * M_s + m] = rp;
        }

        // Pure CPU mmap PLE gather for this slot's slice
        impl_->gather_ple_cpu_for_slice(
            sl.verify_tokens.data(), M_s, sl.ple_prev_tokens,
            ple_dst + size_t(cur_off) * 2048u);

        slices.push_back(Impl::SlotSliceDesc{
            in.slot_id, in.past_len, cur_off, M_s, uint64_t(r3d_int_off) * sizeof(int32_t)
        });
        cur_off += M_s;
        r3d_int_off += 3u * M_s;
    }

    // Determine GPU Top-K extraction & compact Lite shortlist mode for this micro-batch
    bool any_gpu_topk = false;
    bool any_non_topk = false;
    bool uniform_topk = true;
    uint32_t first_topk = 0u;
    bool all_allow_compact = true;
    for (const auto& in : inputs) {
        const uint32_t tk = (in.gpu_top_k > 0 && in.gpu_top_k <= 64) ? static_cast<uint32_t>(in.gpu_top_k) : 0u;
        if (tk > 0u) {
            if (!any_gpu_topk) first_topk = tk;
            else if (tk != first_topk) uniform_topk = false;
            any_gpu_topk = true;
        } else {
            any_non_topk = true;
        }
        if (!in.allow_compact_shortlist) all_allow_compact = false;
    }
    if (any_gpu_topk && any_non_topk) uniform_topk = false;
    const bool use_per_row_topk = any_gpu_topk && !uniform_topk;
    if (use_per_row_topk) {
        auto* rp = static_cast<QsaPleDispatcher::RowSamplingParams*>([impl_->b_topk_row_params contents]);
        for (size_t i = 0; i < inputs.size(); ++i) {
            const uint32_t tk = (inputs[i].gpu_top_k > 0 && inputs[i].gpu_top_k <= 64)
                                    ? static_cast<uint32_t>(inputs[i].gpu_top_k)
                                    : 1u;
            for (uint32_t m = 0; m < slices[i].M_s; ++m) {
                rp[slices[i].tok_off + m] = QsaPleDispatcher::RowSamplingParams{1.0f, 1.0f, tk, 0u};
            }
        }
    }
    const uint32_t uniform_gpu_topk = (any_gpu_topk && uniform_topk) ? first_topk : 0u;
    const bool scatter_lite_full = !all_allow_compact;

    // Fill 4-stream HC embeddings on CPU when embed_tokens is backed by CPU-only mmap embed.bin
    const bool decode_cpu_embed = (impl_->embed_tokens.mtl_buffer_raw == nullptr);
    if (decode_cpu_embed) {
        const auto* emb_tbl = reinterpret_cast<const bf16_t*>(impl_->embed_tokens.data_cpu);
        auto* h_dst = static_cast<bf16_t*>([impl_->b_h_streams contents]);
        for (uint32_t m = 0; m < total_M; ++m) {
            const uint32_t tid = (tok_dst[m] >= 0 && size_t(tok_dst[m]) < vocab)
                                     ? static_cast<uint32_t>(tok_dst[m])
                                     : 0u;
            const bf16_t* src = emb_tbl + size_t(tid) * 2048u;
            bf16_t* row = h_dst + size_t(m) * 8192u;
            for (uint32_t s = 0; s < 4u; ++s) {
                std::memcpy(row + size_t(s) * 2048u, src, 2048u * sizeof(bf16_t));
            }
        }
    }

    // Run ONE unified 40-layer Metal 4.1 forward pass across ALL C slots simultaneously!
    impl_->run_unified_forward(slices, total_M, /*cpu_embed_filled=*/decode_cpu_embed,
                               /*save_spec_hist=*/any_speculative,
                               /*compute_logits_all=*/true, /*compute_logits_last=*/false,
                               batch_profile, uniform_gpu_topk, use_per_row_topk, scatter_lite_full);

    // Extract zero-copy per-slot logits views & GPU argmax/top-K + save verify hiddens/PLE/QSA for rollback
    const bool compact_lite_out = impl_->last_used_lite_head && !scatter_lite_full;
    const size_t out_row_vocab = compact_lite_out ? size_t(impl_->last_lite_active_v) : vocab;
    const auto* logits_base = static_cast<const float*>(
        compact_lite_out ? [impl_->b_lite_logits_f32 contents] : [impl_->b_logits_f32 contents]);
    const auto* lite_id_map_ptr = compact_lite_out
                                      ? static_cast<const int32_t*>([impl_->b_lite_shortlist_ids contents])
                                      : nullptr;
    const auto* argmax_base = static_cast<const int32_t*>([impl_->b_argmax_ids contents]);
    const auto* topk_ids_base = any_gpu_topk ? static_cast<const int32_t*>([impl_->b_topk_ids contents]) : nullptr;
    const auto* topk_vals_base = any_gpu_topk ? static_cast<const float*>([impl_->b_topk_vals contents]) : nullptr;
    const auto* topk_keep_base = any_gpu_topk ? static_cast<const uint32_t*>([impl_->b_topk_keep contents]) : nullptr;
    const auto* h4_base = static_cast<const bf16_t*>([impl_->b_h_streams contents]);
    const auto* ple_gnorm_base = static_cast<const bf16_t*>([impl_->b_ple_gnorm contents]);

    outputs.resize(inputs.size());
    for (size_t i = 0; i < inputs.size(); ++i) {
        const auto& slc = slices[i];
        auto& sl = impl_->slots[slc.slot_id];

        outputs[i].slot_id = slc.slot_id;
        const float* l_src = logits_base + size_t(slc.tok_off) * out_row_vocab;
        outputs[i].target_logits_view = l_src;
        outputs[i].target_logits_count = size_t(slc.M_s) * out_row_vocab;
        outputs[i].target_id_map = lite_id_map_ptr;
        outputs[i].target_row_vocab = out_row_vocab;
        outputs[i].target_argmax.assign(argmax_base + slc.tok_off, argmax_base + slc.tok_off + slc.M_s);
        if (any_gpu_topk && inputs[i].gpu_top_k > 0 && inputs[i].gpu_top_k <= 64) {
            constexpr uint32_t S = Impl::kGpuTopKStride;
            outputs[i].target_topk_stride = S;
            outputs[i].target_topk_ids.assign(
                topk_ids_base + size_t(slc.tok_off) * S,
                topk_ids_base + size_t(slc.tok_off + slc.M_s) * S);
            outputs[i].target_topk_vals.assign(
                topk_vals_base + size_t(slc.tok_off) * S,
                topk_vals_base + size_t(slc.tok_off + slc.M_s) * S);
            outputs[i].target_topk_counts.assign(
                topk_keep_base + slc.tok_off,
                topk_keep_base + slc.tok_off + slc.M_s);
        }

        if (sl.verify_h4.size() < size_t(slc.M_s) * 8192u) {
            sl.verify_h4.resize(size_t(slc.M_s) * 8192u);
        }
        std::memcpy(sl.verify_h4.data(), h4_base + size_t(slc.tok_off) * 8192u,
                    size_t(slc.M_s) * 8192u * sizeof(bf16_t));
        if (slc.M_s > 1u) {
            if (sl.verify_ple_gnorm.size() < size_t(slc.M_s) * 8192u) {
                sl.verify_ple_gnorm.resize(size_t(slc.M_s) * 8192u);
            }
            std::memcpy(sl.verify_ple_gnorm.data(), ple_gnorm_base + size_t(slc.tok_off) * 8192u,
                        size_t(slc.M_s) * 8192u * sizeof(bf16_t));
            for (uint32_t q = 0; q < impl_->num_qsa_layers; ++q) {
                if (sl.qsa[q].verify_k_raw.size() < size_t(slc.M_s) * 128u) {
                    sl.qsa[q].verify_k_raw.resize(size_t(slc.M_s) * 128u);
                }
                const auto* k_src = static_cast<const bf16_t*>([impl_->b_qsa_kidx_raw[q] contents]) +
                                    size_t(slc.tok_off) * 128u;
                std::memcpy(sl.qsa[q].verify_k_raw.data(), k_src, size_t(slc.M_s) * 128u * sizeof(bf16_t));
            }
        }
        sl.seq_len = slc.past_len + slc.M_s;
    }

    return outputs;
}

void HeavyMetalBatchEngine::commit_slot_verify(
    uint32_t slot_id,
    uint32_t new_seq_len,
    uint32_t num_drafted,
    uint32_t num_accepted
) {
    CommitVerifySlotInput single[1] = {
        CommitVerifySlotInput{slot_id, new_seq_len, num_drafted, num_accepted}
    };
    commit_slots_verify_batch(single);
}

void HeavyMetalBatchEngine::commit_slots_verify_batch(std::span<const CommitVerifySlotInput> commits) {
    if (commits.empty()) return;

    // Finalize per-slot states: O(1) zero-copy 4-ring GDN rollback (0 GPU dispatches, 0 bytes copied!),
    // last_h4, PLE conv, QSA indexer tail, MTP3 rollback, and completed idx pages.
    for (const auto& c : commits) {
        auto& sl = impl_->slots.at(c.slot_id);
        if (sl.verify_num_tokens > 0u) {
            const uint32_t accepted_idx = std::min<uint32_t>(c.num_accepted, sl.verify_num_tokens - 1u);
            std::memcpy(sl.last_h4.data(), sl.verify_h4.data() + size_t(accepted_idx) * 8192u,
                        8192u * sizeof(bf16_t));
            sl.has_last_h4 = true;
        }

        if (c.num_accepted < c.num_drafted && sl.verify_num_tokens > 1u) {
            // 1. Zero-copy O(1) 4-ring GDN state rollback: point directly to post-step `num_accepted` ring slice!
            if (c.num_accepted < 3u && (c.num_accepted + 1u) < sl.verify_num_tokens &&
                impl_->gdn_ring_stride == 4u) {
                sl.gdn_ring_idx = (sl.gdn_ring_idx + 1u + c.num_accepted) & 3u;
            }

            // 2a. Roll back PLE prev-2 token history & dilated conv state [8192, 9] (3 us!)
            const uint32_t steps = std::min<uint32_t>(c.num_accepted + 1u, std::min<uint32_t>(sl.verify_num_tokens, 9u));
            int32_t pt0 = sl.pre_ple_prev[0];
            int32_t pt1 = sl.pre_ple_prev[1];
            for (uint32_t s = 0; s < steps; ++s) {
                pt0 = pt1;
                pt1 = sl.verify_tokens[s];
            }
            sl.ple_prev_tokens[0] = pt0;
            sl.ple_prev_tokens[1] = pt1;

            auto* dst_conv = static_cast<bf16_t*>([sl.ple_conv_state contents]);
            const bf16_t* pre_conv = sl.pre_ple_conv.data();
            const bf16_t* gnorm = sl.verify_ple_gnorm.data();
            for (uint32_t ch = 0; ch < 8192u; ++ch) {
                bf16_t* row = dst_conv + size_t(ch) * 9u;
                const bf16_t* src = pre_conv + size_t(ch) * 9u;
                for (uint32_t k = 0; k < 9u - steps; ++k) row[k] = src[k + steps];
                for (uint32_t s = 0; s < steps; ++s) row[9u - steps + s] = gnorm[size_t(s) * 8192u + ch];
            }

            // 2b. Roll back 10L QSA indexer tails (idx_k_comp for all complete blocks < new_seq_len/4 is already exact!)
            const uint32_t old_len = sl.verify_past_len;
            for (uint32_t q = 0; q < impl_->num_qsa_layers; ++q) {
                auto& qst = sl.qsa[q];
                auto* tk = static_cast<bf16_t*>([qst.idx_tail_k contents]);
                auto* tp = static_cast<int32_t*>([qst.idx_tail_pos contents]);
                std::memcpy(tk, qst.pre_tail_k.data(), 4u * 128u * sizeof(bf16_t));
                std::memcpy(tp, qst.pre_tail_pos.data(), 4u * 3u * sizeof(int32_t));
                for (uint32_t s = 0; s < steps; ++s) {
                    const uint32_t pos = old_len + s;
                    const uint32_t rem = pos & 3u;
                    std::memcpy(tk + size_t(rem) * 128u, qst.verify_k_raw.data() + size_t(s) * 128u,
                                128u * sizeof(bf16_t));
                    const int32_t rp = static_cast<int32_t>(pos) + sl.rope_delta;
                    tp[rem * 3u + 0u] = rp;
                    tp[rem * 3u + 1u] = rp;
                    tp[rem * 3u + 2u] = rp;
                }
            }
        }

        sl.seq_len = c.new_seq_len;

        // 2c. Zero-overhead MTP3 QSA KV rollback: keep already-computed MTP KV up to (new_seq_len - 1)!
        if (impl_->mtp_drafter) {
            const uint32_t target_mtp_len = (c.new_seq_len > sl.mtp_kv_origin)
                                                ? (c.new_seq_len - 1u - sl.mtp_kv_origin)
                                                : 0u;
            if (impl_->mtp_drafter->seq_len(c.slot_id) > target_mtp_len) {
                impl_->mtp_drafter->rollback_to(target_mtp_len, c.slot_id);
            }
        }

        // 2d. Persist any newly completed 64-tok QSA indexer pages before PrefixCache commits them
        impl_->save_completed_idx_pages(sl, c.new_seq_len);
    }
}

MtpDraftResult HeavyMetalBatchEngine::draft_mtp3(const DraftMtp3Request& req) {
    DraftMtp3Request single[1] = {req};
    auto results = draft_mtp3_batch(single);
    return results.empty() ? MtpDraftResult{} : std::move(results[0]);
}

std::vector<MtpDraftResult> HeavyMetalBatchEngine::draft_mtp3_batch(std::span<const DraftMtp3Request> reqs) {
    std::vector<MtpDraftResult> results(reqs.size());
    if (!impl_->mtp_drafter || reqs.empty()) return results;

    const uint32_t mtp_cap = impl_->mtp_drafter->config().max_seq_len;
    std::vector<MtpBatchDraftItem> items;
    std::vector<size_t> item_to_req;
    items.reserve(reqs.size());
    item_to_req.reserve(reqs.size());

    for (size_t i = 0; i < reqs.size(); ++i) {
        const auto& req = reqs[i];
        if (req.k == 0u) continue;
        const uint32_t sid = req.slot_id;
        auto& sl = impl_->slots.at(sid);
        if (!sl.has_last_h4 || req.k > mtp_cap) continue;

        // Ensure exact MTP3 KV alignment (ZERO KV holes on all-accepted bonus-token steps or resets!)
        uint32_t mtp_pos = 0u;
        bool has_sync_step = false;
        const bf16_t* sync_h4 = nullptr;
        int32_t sync_token = 0;
        uint32_t sync_pos = 0u;
        if (req.pos < sl.mtp_kv_origin) {
            impl_->mtp_drafter->reset(sid);
            sl.mtp_kv_origin = req.pos;
            mtp_pos = 0u;
        } else {
            mtp_pos = req.pos - sl.mtp_kv_origin;
            const uint32_t cur_mtp = impl_->mtp_drafter->seq_len(sid);
            if (mtp_pos + req.k + 1u > mtp_cap) {
                impl_->mtp_drafter->reset(sid);
                sl.mtp_kv_origin = req.pos;
                mtp_pos = 0u;
            } else if (mtp_pos == cur_mtp + 1u &&
                       sl.verify_num_tokens >= 2u &&
                       sl.verify_tokens.size() == sl.verify_num_tokens &&
                       req.pos == sl.verify_past_len + sl.verify_num_tokens - 1u &&
                       size_t(sl.verify_num_tokens - 1u) * 8192u <= sl.verify_h4.size()) {
                // Exact 1-token sync after an all-accepted step (bonus token emitted):
                // Fuse MTP position `cur_mtp` (verify_h4[M_s - 2] + verify_tokens[M_s - 1])
                // directly into the same Metal CB inside draft_k_batch() right before k = 0!
                const uint32_t prev_idx = sl.verify_num_tokens - 2u;
                has_sync_step = true;
                sync_h4 = sl.verify_h4.data() + size_t(prev_idx) * 8192u;
                sync_token = sl.verify_tokens[sl.verify_num_tokens - 1u];
                sync_pos = cur_mtp;
            } else if (mtp_pos > cur_mtp) {
                // Never jump over uninitialized/zeroed MTP KV holes
                impl_->mtp_drafter->reset(sid);
                sl.mtp_kv_origin = req.pos;
                mtp_pos = 0u;
            } else if (cur_mtp > mtp_pos) {
                impl_->mtp_drafter->rollback_to(mtp_pos, sid);
            }
        }

        // Update per-slot prompt-augmented dynamic extra shortlist (covers PrefixCache hits + newly emitted rare tokens!)
        {
            const int32_t vocab_i = static_cast<int32_t>(vocab_size());
            if (req.prompt_tokens.size() > sl.mtp_extra_scanned_prompt) {
                for (size_t p = sl.mtp_extra_scanned_prompt; p < req.prompt_tokens.size(); ++p) {
                    impl_->add_slot_extra_vocab(sl, req.prompt_tokens[p], req.profile, vocab_i);
                }
                sl.mtp_extra_scanned_prompt = req.prompt_tokens.size();
            }
            impl_->add_slot_extra_vocab(sl, req.committed_token, req.profile, vocab_i);
        }

        MtpBatchDraftItem item{};
        item.slot_id = sid;
        item.profile = req.profile;
        item.h_last_4stream = sl.last_h4.data();
        item.h_last_buf = nullptr;
        item.h_last_off = 0;
        item.committed_token = req.committed_token;
        item.pos = mtp_pos;
        item.k = req.k;
        item.return_logits = req.need_logits;
        item.return_dists = req.return_dists;
        item.sampling = req.sampling;
        item.rng = req.rng;
        item.seen_counts = req.seen_counts;
        item.has_sync_step = has_sync_step;
        item.sync_h_4stream = sync_h4;
        item.sync_token = sync_token;
        item.sync_pos = sync_pos;
        item.need_logprobs = req.need_logits || req.return_dists ||
                             (req.sampling != nullptr && req.sampling->temperature > 0.0f);
        item.extra_vocab_ids = sl.mtp_extra_vocab_ids;

        items.push_back(item);
        item_to_req.push_back(i);
    }

    if (!items.empty()) {
        std::vector<MtpDraftResult> batch_res = impl_->mtp_drafter->draft_k_batch(items);
        for (size_t j = 0; j < items.size() && j < batch_res.size(); ++j) {
            results[item_to_req[j]] = std::move(batch_res[j]);
        }
    }
    return results;
}

bool HeavyMetalBatchEngine::restore_gdn_anchor(
    uint32_t slot_id,
    uint32_t seq_len,
    std::span<const uint32_t> kv_page_ids,
    const std::vector<uint8_t>& anchor_blob
) {
    // Everything that can fail happens before the first write to recurrent state. The scheduler
    // reuses the slot as-is after `false`, so a rejected anchor must leave it untouched.
    if (slot_id >= impl_->slots.size() || seq_len > impl_->cfg.max_seq_len ||
        anchor_blob.size() < sizeof(AnchorHeader)) {
        return false;
    }
    AnchorHeader hdr{};
    std::memcpy(&hdr, anchor_blob.data(), sizeof(hdr));
    if (hdr.magic != kAnchorMagic || hdr.version != kAnchorVersion ||
        hdr.seq_len != seq_len ||
        hdr.num_gdn != impl_->num_gdn_layers ||
        hdr.num_qsa != impl_->num_qsa_layers) {
        return false;
    }

    auto& sl = impl_->slots[slot_id];

    const size_t ple_bytes = [sl.ple_conv_state length];
    const size_t conv_slot_bytes = 8192ull * 3 * 2;
    const size_t s_slot_bytes = 32ull * 128 * 128 * 4;
    size_t required_bytes = sizeof(AnchorHeader) + ple_bytes +
                            size_t(impl_->num_gdn_layers) * (conv_slot_bytes + s_slot_bytes);
    for (uint32_t q = 0; q < impl_->num_qsa_layers; ++q) {
        required_bytes += [sl.qsa[q].idx_tail_k length] + [sl.qsa[q].idx_tail_pos length];
    }
    if (anchor_blob.size() != required_bytes) return false;

    if (kv_page_ids.empty()) {
        if (seq_len > impl_->cfg.uncached_context_limit()) return false;
    } else {
        const size_t min_pages = (size_t(seq_len) + kTrellisPageSize - 1u) / kTrellisPageSize;
        if (kv_page_ids.size() < min_pages || kv_page_ids.size() > sl.max_slot_pages) return false;
        const uint32_t pool_max_pages = impl_->trellis_pool
                                            ? impl_->trellis_pool->config().max_pages
                                            : impl_->cfg.kv_pool_pages;
        for (uint32_t pid : kv_page_ids) {
            if (pid >= pool_max_pages) return false;
        }
    }
    const uint64_t needed_tokens = std::max<uint64_t>(seq_len, uint64_t(kv_page_ids.size()) * kKvPageTokens);
    if ((needed_tokens + 3u) / 4u > impl_->max_idx_blocks()) return false;
    try {
        impl_->ensure_slot_idx_capacity(sl, static_cast<uint32_t>(needed_tokens));
        impl_->sync_or_build_slot_pages(sl, slot_id, seq_len, kv_page_ids);
    } catch (...) {
        return false;
    }

    const uint8_t* p = anchor_blob.data() + sizeof(hdr);
    auto read_bytes = [&](void* dst, size_t n) {
        std::memcpy(dst, p, n);
        p += n;
    };

    read_bytes([sl.ple_conv_state contents], ple_bytes);

    sl.gdn_ring_idx = 0u;
    const size_t active_entry = size_t(slot_id) * size_t(impl_->gdn_ring_stride);
    for (uint32_t g = 0; g < impl_->num_gdn_layers; ++g) {
        auto& gp = impl_->gdn_pools[g];
        read_bytes(static_cast<uint8_t*>([gp.conv_state_pool contents]) + active_entry * conv_slot_bytes,
                   conv_slot_bytes);
        read_bytes(static_cast<uint8_t*>([gp.s_state_pool contents]) + active_entry * s_slot_bytes,
                   s_slot_bytes);
    }
    for (uint32_t q = 0; q < impl_->num_qsa_layers; ++q) {
        read_bytes([sl.qsa[q].idx_tail_k contents], [sl.qsa[q].idx_tail_k length]);
        read_bytes([sl.qsa[q].idx_tail_pos contents], [sl.qsa[q].idx_tail_pos length]);
    }

    // Restore compressed QSA indexer keys for all matched 64-tok pages!
    if (impl_->kv_storage) {
        const size_t chunk_bytes = impl_->kv_storage->idx_bytes_per_layer();
        for (size_t lp = 0; lp < kv_page_ids.size(); ++lp) {
            const uint32_t pid = kv_page_ids[lp];
            for (uint32_t q = 0; q < impl_->num_qsa_layers; ++q) {
                auto* dst = static_cast<uint8_t*>([sl.qsa[q].idx_k_comp contents]) + lp * chunk_bytes;
                const auto* src = impl_->kv_storage->idx_page_layer_ptr(pid, q);
                std::memcpy(dst, src, chunk_bytes);
            }
        }
    }

    sl.seq_len = seq_len;
    sl.rope_delta = hdr.rope_delta;
    sl.ple_prev_tokens[0] = hdr.ple_prev_0;
    sl.ple_prev_tokens[1] = hdr.ple_prev_1;
    sl.saved_idx_pages = static_cast<uint32_t>(kv_page_ids.size());
    sl.mtp_kv_origin = seq_len;
    sl.has_last_h4 = false;
    sl.verify_num_tokens = 0;
    if (impl_->mtp_drafter) {
        impl_->mtp_drafter->reset(slot_id);
    }
    return true;
}

std::vector<uint8_t> HeavyMetalBatchEngine::capture_gdn_anchor(uint32_t slot_id, uint32_t seq_len) {
    if (slot_id >= impl_->slots.size()) return {};
    const auto& sl = impl_->slots[slot_id];

    const size_t ple_bytes = [sl.ple_conv_state length];
    const size_t conv_slot_bytes = 8192ull * 3 * 2;
    const size_t s_slot_bytes = 32ull * 128 * 128 * 4;
    size_t total = sizeof(AnchorHeader) + ple_bytes +
                   size_t(impl_->num_gdn_layers) * (conv_slot_bytes + s_slot_bytes);
    for (uint32_t q = 0; q < impl_->num_qsa_layers; ++q) {
        total += [sl.qsa[q].idx_tail_k length] + [sl.qsa[q].idx_tail_pos length];
    }

    std::vector<uint8_t> blob(total);
    auto* p = blob.data();
    AnchorHeader hdr{
        kAnchorMagic, kAnchorVersion, seq_len, sl.rope_delta,
        sl.ple_prev_tokens[0], sl.ple_prev_tokens[1],
        impl_->num_gdn_layers, impl_->num_qsa_layers
    };
    std::memcpy(p, &hdr, sizeof(hdr));
    p += sizeof(hdr);

    std::memcpy(p, [sl.ple_conv_state contents], ple_bytes);
    p += ple_bytes;

    const size_t active_entry = size_t(slot_id) * size_t(impl_->gdn_ring_stride) + size_t(sl.gdn_ring_idx);
    for (uint32_t g = 0; g < impl_->num_gdn_layers; ++g) {
        const auto& gp = impl_->gdn_pools[g];
        std::memcpy(p, static_cast<const uint8_t*>([gp.conv_state_pool contents]) + active_entry * conv_slot_bytes,
                    conv_slot_bytes);
        p += conv_slot_bytes;
        std::memcpy(p, static_cast<const uint8_t*>([gp.s_state_pool contents]) + active_entry * s_slot_bytes,
                    s_slot_bytes);
        p += s_slot_bytes;
    }
    for (uint32_t q = 0; q < impl_->num_qsa_layers; ++q) {
        const size_t kb = [sl.qsa[q].idx_tail_k length];
        const size_t pb = [sl.qsa[q].idx_tail_pos length];
        std::memcpy(p, [sl.qsa[q].idx_tail_k contents], kb);   p += kb;
        std::memcpy(p, [sl.qsa[q].idx_tail_pos contents], pb); p += pb;
    }
    return blob;
}

const ServerEngineConfig& HeavyMetalBatchEngine::config() const noexcept { return impl_->cfg; }
const Qwen4Tokenizer& HeavyMetalBatchEngine::tokenizer() const noexcept { return impl_->tokenizer; }
const HmqManifest& HeavyMetalBatchEngine::manifest() const noexcept { return impl_->loader.manifest(); }
const MetalContext& HeavyMetalBatchEngine::metal_context() const noexcept { return *impl_->ctx; }
const HmqModelLoader& HeavyMetalBatchEngine::loader() const noexcept { return impl_->loader; }
PrefixCache* HeavyMetalBatchEngine::prefix_cache() noexcept { return impl_->prefix_cache.get(); }
const PrefixCache* HeavyMetalBatchEngine::prefix_cache() const noexcept { return impl_->prefix_cache.get(); }
TrellisKvPool* HeavyMetalBatchEngine::trellis_pool() noexcept { return impl_->trellis_pool.get(); }
Mtp3Drafter* HeavyMetalBatchEngine::mtp_drafter() noexcept { return impl_->mtp_drafter.get(); }
VisionEncoder& HeavyMetalBatchEngine::vision_encoder() { return impl_->ensure_vision(); }

void HeavyMetalBatchEngine::flush_cache() {
    if (impl_->prefix_cache) {
        impl_->prefix_cache->flush();
    }
}

// ============================================================================
// HeavyMetalHttpBackend (OpenAI HttpServer <-> ContinuousBatchScheduler Bridge)
// ============================================================================

struct HeavyMetalHttpBackend::Impl {
    ServerEngineConfig cfg;
    HeavyMetalBatchEngine engine;
    std::unique_ptr<ContinuousBatchScheduler> scheduler;

    std::atomic<bool> stop_worker{false};
    std::mutex wake_mu;
    std::condition_variable wake_cv;
    std::thread worker_thread;

    std::chrono::steady_clock::time_point start_time;
    std::atomic<uint64_t> total_prefill_tokens{0};
    std::atomic<uint64_t> total_prefill_us{0};

    std::once_flag vocab_pieces_once;
    std::vector<std::string_view> vocab_pieces_cache;

    const std::vector<std::string_view>& vocab_pieces() {
        std::call_once(vocab_pieces_once, [&]() {
            const size_t vsz = engine.vocab_size();
            const int32_t tvsz = engine.tokenizer().vocab_size();
            vocab_pieces_cache.resize(vsz);
            for (size_t i = 0; i < vsz; ++i) {
                if (static_cast<int32_t>(i) < tvsz) {
                    vocab_pieces_cache[i] = engine.tokenizer().token_bytes(static_cast<int32_t>(i));
                }
            }
        });
        return vocab_pieces_cache;
    }

    detail::RepeatedErrorLog step_errors{"HeavyMetal"}; // worker_thread only

    void worker_loop() {
        while (!stop_worker.load(std::memory_order_acquire)) {
            if (!scheduler->has_work()) {
                std::unique_lock<std::mutex> lk(wake_mu);
                wake_cv.wait_for(lk, std::chrono::milliseconds(5), [&] {
                    return stop_worker.load(std::memory_order_acquire) || scheduler->has_work();
                });
                continue;
            }
            const auto t0 = std::chrono::steady_clock::now();
            StepSummary s{};
            try {
                s = scheduler->step();
            } catch (const std::exception& e) {
                step_errors.report(std::string("ERROR in scheduler step: ") + e.what());
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
                continue;
            } catch (...) {
                step_errors.report("ERROR: unknown exception in scheduler step");
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
                continue;
            }
            if (s.ran_prefill && s.prefill_tokens > 0) {
                const auto us = std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::steady_clock::now() - t0).count();
                total_prefill_tokens.fetch_add(s.prefill_tokens, std::memory_order_relaxed);
                total_prefill_us.fetch_add(static_cast<uint64_t>(std::max<int64_t>(us, 1)), std::memory_order_relaxed);
            } else if (!s.did_work) {
                // Prevent 100% CPU busy-spin when active work is temporarily blocked (e.g., KV page pressure)
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        }
    }
};

HeavyMetalHttpBackend::HeavyMetalHttpBackend(const ServerEngineConfig& cfg)
    : impl_(std::make_unique<Impl>()) {
    impl_->cfg = cfg;
    impl_->start_time = std::chrono::steady_clock::now();
    impl_->engine.init(cfg);

    SchedulerConfig scfg;
    scfg.max_slots = impl_->engine.config().max_slots;
    scfg.max_batch_tokens = 32;
    scfg.prefill_chunk = 2048;
    scfg.adaptive_tail_chunk = 1024;
    scfg.interactive_prefill_chunk = 512;
    scfg.decode_steps_per_prefill = 1;
    scfg.max_seq_len = impl_->engine.config().max_seq_len;
    scfg.commit_generated_pages = true;
    scfg.mtp_max_active_slots = scfg.max_slots;
    scfg.mtp_adaptive_k = true; // Adaptive MTP3 draft depth: C<=2 -> K=3, C<=4 -> K=1, C>=5 -> K=0 (keeps M<=8 in gemv_m8!)

    impl_->scheduler = std::make_unique<ContinuousBatchScheduler>(
        &impl_->engine, impl_->engine.prefix_cache(), scfg);

    impl_->worker_thread = std::thread([this] { impl_->worker_loop(); });
}

HeavyMetalHttpBackend::~HeavyMetalHttpBackend() {
    shutdown();
}

void HeavyMetalHttpBackend::shutdown() {
    if (!impl_->stop_worker.exchange(true, std::memory_order_acq_rel)) {
        impl_->wake_cv.notify_all();
        if (impl_->worker_thread.joinable()) {
            impl_->worker_thread.join();
        }
        impl_->engine.flush_cache();
    }
}

std::string HeavyMetalHttpBackend::model_id() {
    return impl_->cfg.model_id;
}

std::vector<std::string> HeavyMetalHttpBackend::model_ids() {
    std::vector<std::string> ids;
    ids.push_back(impl_->cfg.model_id);
    if (impl_->cfg.enable_lite_endpoint) {
        const std::string lite_id = impl_->cfg.lite_model_id.empty()
                                        ? (impl_->cfg.model_id + "-lite")
                                        : impl_->cfg.lite_model_id;
        if (lite_id != impl_->cfg.model_id) {
            ids.push_back(lite_id);
        }
    }
    return ids;
}

namespace {

ModelProfile resolve_request_profile(const ServerEngineConfig& cfg, const std::string& req_model) {
    if (!cfg.enable_lite_endpoint) return ModelProfile::Full;
    const std::string lite_id = cfg.lite_model_id.empty()
                                    ? (cfg.model_id + "-lite")
                                    : cfg.lite_model_id;
    if (req_model == lite_id || req_model == "lite" ||
        (req_model.size() >= 5 && req_model.compare(req_model.size() - 5, 5, "-lite") == 0)) {
        return ModelProfile::Lite;
    }
    return ModelProfile::Full;
}

} // namespace

MetricsSnapshot HeavyMetalHttpBackend::get_metrics() {
    MetricsSnapshot ms;
    const auto sm = impl_->scheduler->metrics();
    ms.active_slots = sm.active_slots;
    ms.queued = sm.queued_requests;
    ms.tok_s = sm.avg_decode_tok_s;
    const uint64_t pt = impl_->total_prefill_tokens.load(std::memory_order_relaxed);
    const uint64_t pu = impl_->total_prefill_us.load(std::memory_order_relaxed);
    ms.prefill_tok_s = (pu > 0) ? (1e6 * static_cast<double>(pt) / static_cast<double>(pu)) : 0.0;
    ms.prefix_cache_hit_rate = (sm.total_prompt_tokens > 0)
        ? (static_cast<double>(sm.prefix_cache_tokens_saved) / static_cast<double>(sm.total_prompt_tokens))
        : 0.0;
    if (auto* pc = impl_->engine.prefix_cache()) {
        const auto ps = pc->stats();
        ms.l1_pages_used = ps.l1_pages_cached + ps.l1_pages_in_use;
        ms.l2_bytes = ps.l2_bytes_used;
    }
    ms.mtp_accept_rate = sm.mtp_accept_rate;
    ms.uptime_sec = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - impl_->start_time).count();
    ms.total_requests = sm.total_requests_completed;
    ms.total_prompt_tokens = sm.total_prompt_tokens;
    ms.total_completion_tokens = sm.total_gen_tokens;
    return ms;
}

void HeavyMetalHttpBackend::run_chat_completion(
    const ChatCompletionRequest& req,
    const StreamCallback& on_chunk,
    std::atomic<bool>& client_disconnected
) {
    // 1. Render exact Qwen4 chat tokens + anti-injection + extract any multimodal images
    RenderedTokens rendered = Qwen4ChatRenderer::render_tokens(
        impl_->engine.tokenizer(), req.to_chat_template_request(true));

    std::vector<int32_t> prompt_ids = std::move(rendered.token_ids);
    std::vector<VisionSpan> vision_spans;
    std::optional<HeavyMetalBatchEngine::SlotMultimodalInput> mm_opt;

    if (!rendered.extracted_images.empty()) {
        auto mm = impl_->engine.prepare_multimodal(prompt_ids, rendered.extracted_images);
        prompt_ids = mm.expanded_token_ids;
        vision_spans = mm.vision_spans;
        mm_opt = std::move(mm);
    }

    const uint32_t prompt_token_count = static_cast<uint32_t>(prompt_ids.size());

    const auto req_t0 = std::chrono::steady_clock::now();
    auto first_tok_at = req_t0;
    bool has_first_tok = false;

    // 2. Build InferenceRequest + thread-safe synchronization for streaming back to HTTP thread
    struct ReqSync {
        std::mutex mu;
        std::condition_variable cv;
        std::vector<std::pair<int32_t, bool>> queue;
        std::atomic<uint32_t> cached_tokens{0};
        std::atomic<uint64_t> mtp_accepted{0};
        std::atomic<uint64_t> mtp_drafted{0};
        std::atomic<uint32_t> thinking_tokens_used{0};
        std::atomic<bool> thinking_capped{false};
        std::atomic<bool> stats_ready{false};
        bool done = false;
        FinishReason finish_reason = FinishReason::None;
    };
    auto sync = std::make_shared<ReqSync>();

    InferenceRequest ireq;
    static std::atomic<uint64_t> s_req_id_gen{1};
    ireq.request_id = s_req_id_gen.fetch_add(1, std::memory_order_relaxed);
    if (req.priority.has_value()) {
        if (*req.priority == "background") {
            ireq.priority = RequestPriority::Background;
        } else if (*req.priority == "normal") {
            ireq.priority = RequestPriority::Normal;
        } else {
            ireq.priority = RequestPriority::Interactive;
        }
    } else {
        ireq.priority = req.stream ? RequestPriority::Interactive : RequestPriority::Normal;
    }
    const ModelProfile req_profile = resolve_request_profile(impl_->cfg, req.model);
    ireq.profile = req_profile;
    ireq.prompt_ids = std::move(prompt_ids);
    ireq.vision_spans = std::move(vision_spans);
    ireq.sampling_params = req.sampling;
    if (req.max_tokens.has_value()) {
        ireq.sampling_params.max_tokens = *req.max_tokens;
    } else if (ireq.sampling_params.max_tokens == 0) {
        ireq.sampling_params.max_tokens = 2048;
    }
    if (ireq.sampling_params.stop_token_ids.empty()) {
        ireq.sampling_params.stop_token_ids = {kImEndTokenId, kEosTokenId};
    }
    const bool starts_in_thinking =
        (rendered.effective_reasoning_effort != "off") && !req.effective_force_empty_think();

    // Optional Structured Outputs (response_format: json_object / json_schema) & tool_choice constraints
    auto constraint = std::make_shared<StructuredConstraint>(
        StructuredConstraint::create(
            parse_response_format(req.response_format),
            parse_tool_choice(req.tool_choice, req.tools.empty() ? nullptr : &req.tools),
            ToolCallFormat::Qwen4, starts_in_thinking));
    std::string injected_prefix;
    if (constraint->is_active() && !starts_in_thinking) {
        const std::string fp = constraint->forced_prefix();
        if (!fp.empty()) {
            auto pfx_ids = impl_->engine.tokenizer().encode(fp, /*allow_special=*/true);
            ireq.prompt_ids.insert(ireq.prompt_ids.end(), pfx_ids.begin(), pfx_ids.end());
            constraint->mark_prefix_injected();
            injected_prefix = fp;
        }
    }
    if (constraint->is_active()) {
        const auto* vp = &impl_->vocab_pieces();
        const auto stop_ids = ireq.sampling_params.stop_token_ids;
        ireq.apply_logit_mask = [constraint, vp, stop_ids](float* logits, size_t row_vocab, const int32_t* id_map) {
            if (!id_map) {
                constraint->mask_logits(logits, row_vocab, *vp, stop_ids);
            } else {
                const bool allow_eos = constraint->is_complete();
                std::vector<uint8_t> keep(row_vocab, 0);
                size_t allowed = 0;
                for (size_t j = 0; j < row_vocab; ++j) {
                    const int32_t tid = id_map[j];
                    bool ok = false;
                    if (tid >= 0 && static_cast<size_t>(tid) < vp->size()) {
                        const bool is_stop =
                            std::find(stop_ids.begin(), stop_ids.end(), tid) != stop_ids.end();
                        ok = is_stop ? allow_eos : constraint->can_accept_bytes((*vp)[static_cast<size_t>(tid)]);
                    }
                    if (ok) {
                        keep[j] = 1;
                        ++allowed;
                    }
                }
                if (allowed > 0) {
                    for (size_t j = 0; j < row_vocab; ++j) {
                        if (!keep[j]) logits[j] = -std::numeric_limits<float>::infinity();
                    }
                }
            }
        };
        const Qwen4Tokenizer* tok_ptr = &impl_->engine.tokenizer();
        ireq.on_token_accepted = [constraint, tok_ptr](int32_t tok) {
            constraint->accept_bytes(tok_ptr->token_bytes(tok));
        };
    }

    if (starts_in_thinking && req.max_thinking_tokens.has_value() && *req.max_thinking_tokens > 0u) {
        const int32_t close_id = impl_->engine.tokenizer().find_special(kThinkClose);
        if (close_id >= 0) {
            ireq.max_thinking_tokens = *req.max_thinking_tokens;
            ireq.think_close_token_id = close_id;
        }
    }
    ireq.mtp_enabled = impl_->cfg.mtp3_enabled && (impl_->engine.mtp_drafter() != nullptr) && !constraint->is_active();
    ireq.mtp_draft_k = ireq.mtp_enabled ? 3u : 0u;
    ireq.is_turn_boundary = true;
    ireq.persist_l2 = req.persist_cache;
    ireq.pin_prefix_on_commit = req.pin_prefix && req.persist_cache;
    ireq.on_admitted = [sync](uint32_t matched_tokens, bool, bool) {
        sync->cached_tokens.store(matched_tokens, std::memory_order_release);
    };
    ireq.on_complete = [sync](const RequestCompletionStats& stats) {
        sync->mtp_accepted.store(stats.mtp_accepted, std::memory_order_release);
        sync->mtp_drafted.store(stats.mtp_drafted, std::memory_order_release);
        sync->thinking_tokens_used.store(stats.thinking_tokens_used, std::memory_order_release);
        sync->thinking_capped.store(stats.thinking_capped, std::memory_order_release);
        sync->stats_ready.store(true, std::memory_order_release);
    };
    ireq.on_delta = [sync](int32_t tok_id, bool finished, FinishReason reason) {
        {
            std::lock_guard<std::mutex> lk(sync->mu);
            if (tok_id >= 0 && !finished) {
                sync->queue.emplace_back(tok_id, false);
            } else if (tok_id >= 0 && finished && reason == FinishReason::Length) {
                sync->queue.emplace_back(tok_id, false);
            }
            if (finished) {
                sync->done = true;
                sync->finish_reason = reason;
            }
        }
        sync->cv.notify_one();
    };

    struct PendingMmGuard {
        HeavyMetalBatchEngine* engine = nullptr;
        uint64_t request_id = 0;
        PendingMmGuard() = default;
        PendingMmGuard(const PendingMmGuard&) = delete;
        PendingMmGuard& operator=(const PendingMmGuard&) = delete;
        ~PendingMmGuard() {
            if (engine && request_id != 0) {
                engine->erase_pending_multimodal(request_id);
            }
        }
    };
    PendingMmGuard mm_guard;
    if (mm_opt.has_value()) {
        impl_->engine.attach_slot_multimodal(ireq.request_id, std::move(*mm_opt));
        mm_guard.engine = &impl_->engine;
        mm_guard.request_id = ireq.request_id;
    }

    const uint64_t req_id = impl_->scheduler->submit(std::move(ireq));
    impl_->wake_cv.notify_one();

    if (!injected_prefix.empty()) {
        StreamChunk pfx_ch;
        pfx_ch.raw_text = injected_prefix;
        on_chunk(pfx_ch);
    }

    // 3. Stream token deltas to HTTP thread, honouring user `stop` strings & client disconnect
    uint32_t completion_tokens = 0;
    std::string stop_acc;
    size_t max_stop_len = 0;
    for (const auto& s : req.stop) max_stop_len = std::max(max_stop_len, s.size());
    bool hit_user_stop = false;

    auto log_request_summary = [&](const char* finish_label) {
        const auto now = std::chrono::steady_clock::now();
        const double total_s = std::chrono::duration<double>(now - req_t0).count();
        const double ttft_ms = has_first_tok
            ? std::chrono::duration<double, std::milli>(first_tok_at - req_t0).count()
            : total_s * 1000.0;
        const double gen_s = has_first_tok
            ? std::chrono::duration<double>(now - first_tok_at).count()
            : 0.0;
        const double tok_s = (completion_tokens > 1 && gen_s > 0.0)
            ? (static_cast<double>(completion_tokens - 1u) / gen_s)
            : 0.0;
        uint64_t accepted = 0;
        uint64_t drafted = 0;
        if (sync->stats_ready.load(std::memory_order_acquire)) {
            accepted = sync->mtp_accepted.load(std::memory_order_acquire);
            drafted = sync->mtp_drafted.load(std::memory_order_acquire);
        } else if (auto snap = impl_->scheduler->get_slot_snapshot(req_id)) {
            accepted = snap->mtp_accepted;
            drafted = snap->mtp_drafted;
        } else if (sync->stats_ready.load(std::memory_order_acquire)) {
            accepted = sync->mtp_accepted.load(std::memory_order_acquire);
            drafted = sync->mtp_drafted.load(std::memory_order_acquire);
        }
        char mtp_buf[64];
        if (drafted > 0) {
            const double pct = 100.0 * static_cast<double>(accepted) / static_cast<double>(drafted);
            std::snprintf(mtp_buf, sizeof(mtp_buf), "%llu/%llu(%.0f%%)",
                          static_cast<unsigned long long>(accepted),
                          static_cast<unsigned long long>(drafted),
                          pct);
        } else {
            std::snprintf(mtp_buf, sizeof(mtp_buf), "0/0");
        }
        const std::string profile_str(model_profile_name(req_profile));
        char extra_buf[64] = "";
        if (req.effective_force_empty_think()) {
            std::snprintf(extra_buf, sizeof(extra_buf), " skip_think=1");
        } else if (sync->thinking_capped.load(std::memory_order_acquire)) {
            std::snprintf(extra_buf, sizeof(extra_buf), " think_cap=%u",
                          sync->thinking_tokens_used.load(std::memory_order_acquire));
        }
        log_info("HeavyMetal", detail::format_log_message(
            "req=%s profile=%s prompt=%u cached=%u gen=%u ttft=%.0fms total=%.2fs tok_s=%.1f mtp_accept=%s finish=%s%s",
            req.request_id.c_str(),
            profile_str.c_str(),
            prompt_token_count,
            sync->cached_tokens.load(std::memory_order_acquire),
            completion_tokens,
            ttft_ms,
            total_s,
            tok_s,
            mtp_buf,
            finish_label,
            extra_buf));
    };

    auto check_disconnected = [&]() -> bool {
        if (client_disconnected.load(std::memory_order_acquire)) return true;
        if (req.poll_disconnected && req.poll_disconnected()) {
            client_disconnected.store(true, std::memory_order_release);
            return true;
        }
        return false;
    };

    while (true) {
        if (check_disconnected()) {
            impl_->scheduler->cancel_request(req_id);
            impl_->wake_cv.notify_one();
            log_request_summary("cancelled");
            return;
        }

        std::vector<std::pair<int32_t, bool>> batch;
        bool is_done = false;
        FinishReason reason = FinishReason::None;
        {
            std::unique_lock<std::mutex> lk(sync->mu);
            sync->cv.wait_for(lk, std::chrono::milliseconds(15), [&] {
                return !sync->queue.empty() || sync->done ||
                       client_disconnected.load(std::memory_order_acquire);
            });
            batch.swap(sync->queue);
            is_done = sync->done;
            reason = sync->finish_reason;
        }

        for (const auto& [tid, _] : batch) {
            if (check_disconnected()) {
                impl_->scheduler->cancel_request(req_id);
                impl_->wake_cv.notify_one();
                log_request_summary("cancelled");
                return;
            }
            if (!has_first_tok) {
                first_tok_at = std::chrono::steady_clock::now();
                has_first_tok = true;
            }
            std::string_view piece = impl_->engine.tokenizer().token_bytes(tid);
            ++completion_tokens;

            if (!req.stop.empty()) {
                stop_acc.append(piece.data(), piece.size());
                size_t earliest = std::string::npos;
                for (const auto& st : req.stop) {
                    if (st.empty()) continue;
                    size_t p = stop_acc.find(st);
                    if (p != std::string::npos && (earliest == std::string::npos || p < earliest)) {
                        earliest = p;
                    }
                }
                if (earliest != std::string::npos) {
                    if (earliest > 0) {
                        StreamChunk ch;
                        ch.raw_text = stop_acc.substr(0, earliest);
                        on_chunk(ch);
                    }
                    stop_acc.clear();
                    hit_user_stop = true;
                    impl_->scheduler->cancel_request(req_id);
                    break;
                }
                if (stop_acc.size() > max_stop_len) {
                    const size_t safe = stop_acc.size() - max_stop_len;
                    StreamChunk ch;
                    ch.raw_text = stop_acc.substr(0, safe);
                    stop_acc.erase(0, safe);
                    on_chunk(ch);
                }
            } else {
                StreamChunk ch;
                ch.raw_text.assign(piece.data(), piece.size());
                on_chunk(ch);
            }
        }

        if (hit_user_stop || is_done) {
            if (!stop_acc.empty() && !hit_user_stop) {
                StreamChunk ch;
                ch.raw_text = std::move(stop_acc);
                on_chunk(ch);
            }
            StreamChunk fin;
            fin.is_final = true;
            fin.usage.prompt_tokens = prompt_token_count;
            fin.usage.completion_tokens = completion_tokens;
            fin.usage.cached_tokens = sync->cached_tokens.load(std::memory_order_acquire);
            if (hit_user_stop || reason == FinishReason::Stop) {
                fin.finish_reason = "stop";
            } else if (reason == FinishReason::Length) {
                fin.finish_reason = "length";
            } else if (reason == FinishReason::Error) {
                fin.error_message = "Inference error in scheduler backend";
            } else {
                fin.finish_reason = "stop";
            }
            log_request_summary(fin.error_message.empty() ? fin.finish_reason.c_str() : "error");
            on_chunk(fin);
            return;
        }
    }
}

void HeavyMetalHttpBackend::run_completion(
    const CompletionRequest& req,
    const StreamCallback& on_chunk,
    std::atomic<bool>& client_disconnected
) {
    // Raw prompt tokenization (ZERO chat-template overhead for fast agentic / text-cleaning tasks!)
    std::vector<int32_t> prompt_ids = impl_->engine.tokenizer().encode(req.prompt, /*allow_special=*/true);
    if (prompt_ids.empty()) {
        prompt_ids.push_back(kEosTokenId);
    }
    const uint32_t prompt_token_count = static_cast<uint32_t>(prompt_ids.size());

    const auto req_t0 = std::chrono::steady_clock::now();
    auto first_tok_at = req_t0;
    bool has_first_tok = false;

    struct ReqSync {
        std::mutex mu;
        std::condition_variable cv;
        std::vector<std::pair<int32_t, bool>> queue;
        std::atomic<uint32_t> cached_tokens{0};
        std::atomic<uint64_t> mtp_accepted{0};
        std::atomic<uint64_t> mtp_drafted{0};
        std::atomic<bool> stats_ready{false};
        bool done = false;
        FinishReason finish_reason = FinishReason::None;
    };
    auto sync = std::make_shared<ReqSync>();

    InferenceRequest ireq;
    static std::atomic<uint64_t> s_cmpl_req_id_gen{100000000ULL};
    ireq.request_id = s_cmpl_req_id_gen.fetch_add(1, std::memory_order_relaxed);
    ireq.priority = req.stream ? RequestPriority::Interactive : RequestPriority::Normal;
    const ModelProfile req_profile = resolve_request_profile(impl_->cfg, req.model);
    ireq.profile = req_profile;
    ireq.prompt_ids = std::move(prompt_ids);
    ireq.sampling_params = req.sampling;
    if (req.max_tokens.has_value()) {
        ireq.sampling_params.max_tokens = *req.max_tokens;
    } else if (ireq.sampling_params.max_tokens == 0) {
        ireq.sampling_params.max_tokens = 512;
    }
    if (ireq.sampling_params.stop_token_ids.empty()) {
        ireq.sampling_params.stop_token_ids = {kImEndTokenId, kEosTokenId};
    }
    ireq.mtp_enabled = impl_->cfg.mtp3_enabled && (impl_->engine.mtp_drafter() != nullptr);
    ireq.mtp_draft_k = ireq.mtp_enabled ? 3u : 0u;
    ireq.is_turn_boundary = true;
    ireq.on_admitted = [sync](uint32_t matched_tokens, bool, bool) {
        sync->cached_tokens.store(matched_tokens, std::memory_order_release);
    };
    ireq.on_complete = [sync](const RequestCompletionStats& stats) {
        sync->mtp_accepted.store(stats.mtp_accepted, std::memory_order_release);
        sync->mtp_drafted.store(stats.mtp_drafted, std::memory_order_release);
        sync->stats_ready.store(true, std::memory_order_release);
    };
    ireq.on_delta = [sync](int32_t tok_id, bool finished, FinishReason reason) {
        {
            std::lock_guard<std::mutex> lk(sync->mu);
            if (tok_id >= 0 && !finished) {
                sync->queue.emplace_back(tok_id, false);
            } else if (tok_id >= 0 && finished && reason == FinishReason::Length) {
                sync->queue.emplace_back(tok_id, false);
            }
            if (finished) {
                sync->done = true;
                sync->finish_reason = reason;
            }
        }
        sync->cv.notify_one();
    };

    const uint64_t req_id = impl_->scheduler->submit(std::move(ireq));
    impl_->wake_cv.notify_one();

    uint32_t completion_tokens = 0;
    std::string stop_acc;
    size_t max_stop_len = 0;
    for (const auto& s : req.stop) max_stop_len = std::max(max_stop_len, s.size());
    bool hit_user_stop = false;

    auto log_request_summary = [&](const char* finish_label) {
        const auto now = std::chrono::steady_clock::now();
        const double total_s = std::chrono::duration<double>(now - req_t0).count();
        const double ttft_ms = has_first_tok
            ? std::chrono::duration<double, std::milli>(first_tok_at - req_t0).count()
            : total_s * 1000.0;
        const double gen_s = has_first_tok
            ? std::chrono::duration<double>(now - first_tok_at).count()
            : 0.0;
        const double tok_s = (completion_tokens > 1 && gen_s > 0.0)
            ? (static_cast<double>(completion_tokens - 1u) / gen_s)
            : 0.0;
        uint64_t accepted = 0;
        uint64_t drafted = 0;
        if (sync->stats_ready.load(std::memory_order_acquire)) {
            accepted = sync->mtp_accepted.load(std::memory_order_acquire);
            drafted = sync->mtp_drafted.load(std::memory_order_acquire);
        } else if (auto snap = impl_->scheduler->get_slot_snapshot(req_id)) {
            accepted = snap->mtp_accepted;
            drafted = snap->mtp_drafted;
        } else if (sync->stats_ready.load(std::memory_order_acquire)) {
            accepted = sync->mtp_accepted.load(std::memory_order_acquire);
            drafted = sync->mtp_drafted.load(std::memory_order_acquire);
        }
        char mtp_buf[64];
        if (drafted > 0) {
            const double pct = 100.0 * static_cast<double>(accepted) / static_cast<double>(drafted);
            std::snprintf(mtp_buf, sizeof(mtp_buf), "%llu/%llu(%.0f%%)",
                          static_cast<unsigned long long>(accepted),
                          static_cast<unsigned long long>(drafted),
                          pct);
        } else {
            std::snprintf(mtp_buf, sizeof(mtp_buf), "0/0");
        }
        const std::string profile_str(model_profile_name(req_profile));
        log_info("HeavyMetal", detail::format_log_message(
            "req=%s profile=%s prompt=%u cached=%u gen=%u ttft=%.0fms total=%.2fs tok_s=%.1f mtp_accept=%s finish=%s",
            req.request_id.c_str(),
            profile_str.c_str(),
            prompt_token_count,
            sync->cached_tokens.load(std::memory_order_acquire),
            completion_tokens,
            ttft_ms,
            total_s,
            tok_s,
            mtp_buf,
            finish_label));
    };

    auto check_disconnected = [&]() -> bool {
        if (client_disconnected.load(std::memory_order_acquire)) return true;
        if (req.poll_disconnected && req.poll_disconnected()) {
            client_disconnected.store(true, std::memory_order_release);
            return true;
        }
        return false;
    };

    while (true) {
        if (check_disconnected()) {
            impl_->scheduler->cancel_request(req_id);
            impl_->wake_cv.notify_one();
            log_request_summary("cancelled");
            return;
        }

        std::vector<std::pair<int32_t, bool>> batch;
        bool is_done = false;
        FinishReason reason = FinishReason::None;
        {
            std::unique_lock<std::mutex> lk(sync->mu);
            sync->cv.wait_for(lk, std::chrono::milliseconds(15), [&] {
                return !sync->queue.empty() || sync->done ||
                       client_disconnected.load(std::memory_order_acquire);
            });
            batch.swap(sync->queue);
            is_done = sync->done;
            reason = sync->finish_reason;
        }

        for (const auto& [tid, _] : batch) {
            if (check_disconnected()) {
                impl_->scheduler->cancel_request(req_id);
                impl_->wake_cv.notify_one();
                log_request_summary("cancelled");
                return;
            }
            if (!has_first_tok) {
                first_tok_at = std::chrono::steady_clock::now();
                has_first_tok = true;
            }
            std::string_view piece = impl_->engine.tokenizer().token_bytes(tid);
            ++completion_tokens;

            if (!req.stop.empty()) {
                stop_acc.append(piece.data(), piece.size());
                size_t earliest = std::string::npos;
                for (const auto& st : req.stop) {
                    if (st.empty()) continue;
                    size_t p = stop_acc.find(st);
                    if (p != std::string::npos && (earliest == std::string::npos || p < earliest)) {
                        earliest = p;
                    }
                }
                if (earliest != std::string::npos) {
                    if (earliest > 0) {
                        StreamChunk ch;
                        ch.raw_text = stop_acc.substr(0, earliest);
                        on_chunk(ch);
                    }
                    stop_acc.clear();
                    hit_user_stop = true;
                    impl_->scheduler->cancel_request(req_id);
                    break;
                }
                if (stop_acc.size() > max_stop_len) {
                    const size_t safe = stop_acc.size() - max_stop_len;
                    StreamChunk ch;
                    ch.raw_text = stop_acc.substr(0, safe);
                    stop_acc.erase(0, safe);
                    on_chunk(ch);
                }
            } else {
                StreamChunk ch;
                ch.raw_text.assign(piece.data(), piece.size());
                on_chunk(ch);
            }
        }

        if (hit_user_stop || is_done) {
            if (!stop_acc.empty() && !hit_user_stop) {
                StreamChunk ch;
                ch.raw_text = std::move(stop_acc);
                on_chunk(ch);
            }
            StreamChunk fin;
            fin.is_final = true;
            fin.usage.prompt_tokens = prompt_token_count;
            fin.usage.completion_tokens = completion_tokens;
            fin.usage.cached_tokens = sync->cached_tokens.load(std::memory_order_acquire);
            if (hit_user_stop || reason == FinishReason::Stop) {
                fin.finish_reason = "stop";
            } else if (reason == FinishReason::Length) {
                fin.finish_reason = "length";
            } else if (reason == FinishReason::Error) {
                fin.error_message = "Inference error in scheduler backend";
            } else {
                fin.finish_reason = "stop";
            }
            log_request_summary(fin.error_message.empty() ? fin.finish_reason.c_str() : "error");
            on_chunk(fin);
            return;
        }
    }
}

HeavyMetalBatchEngine& HeavyMetalHttpBackend::engine() noexcept { return impl_->engine; }
ContinuousBatchScheduler& HeavyMetalHttpBackend::scheduler() noexcept { return *impl_->scheduler; }

JevScoreOutput HeavyMetalHttpBackend::score_decision_candidates(
    const std::string& model,
    const std::string& prefix,
    const std::string& suffix,
    const std::vector<std::string>& images,
    const std::vector<std::string>& candidate_labels,
    bool allow_local_file_images,
    std::atomic<bool>& client_disconnected
) {
    return score_decision_candidates_ex(
        model, prefix, suffix, images, candidate_labels,
        allow_local_file_images, client_disconnected, JevScoreOptions{});
}

JevScoreOutput HeavyMetalHttpBackend::score_decision_candidates_ex(
    const std::string& model,
    const std::string& prefix,
    const std::string& suffix,
    const std::vector<std::string>& images,
    const std::vector<std::string>& candidate_labels,
    bool allow_local_file_images,
    std::atomic<bool>& client_disconnected,
    const JevScoreOptions& opts
) {
    if (candidate_labels.empty()) {
        throw std::invalid_argument("score_decision_candidates: candidate_labels must not be empty");
    }

    // Build single-turn non-thinking chat template with images + prefix BEFORE suffix so L1/L2
    // PrefixCache + Vision SHA-256 ImageCache + GDN anchors hit 100% across all decisions in a batch.
    JsonValue user_msg = JsonValue::object();
    user_msg.set("role", JsonValue("user"));
    if (images.empty()) {
        user_msg.set("content", JsonValue(prefix + suffix));
    } else {
        JsonValue parts = JsonValue::array();
        for (const auto& img_uri : images) {
            JsonValue iu = JsonValue::object();
            iu.set("url", JsonValue(img_uri));
            JsonValue p = JsonValue::object();
            p.set("type", JsonValue("image_url"));
            p.set("image_url", std::move(iu));
            parts.push_back(std::move(p));
        }
        JsonValue tp = JsonValue::object();
        tp.set("type", JsonValue("text"));
        tp.set("text", JsonValue(prefix + suffix));
        parts.push_back(std::move(tp));
        user_msg.set("content", std::move(parts));
    }

    ChatTemplateRequest ctr;
    ctr.messages.push_back(std::move(user_msg));
    ctr.add_generation_prompt = true;
    ctr.enable_thinking = false;
    ctr.force_empty_think = true;
    ctr.allow_local_file_images = allow_local_file_images;

    RenderedTokens rendered = Qwen4ChatRenderer::render_tokens(impl_->engine.tokenizer(), ctr);
    std::vector<int32_t> prompt_ids = std::move(rendered.token_ids);
    std::vector<VisionSpan> vision_spans;
    std::optional<HeavyMetalBatchEngine::SlotMultimodalInput> mm_opt;
    if (!rendered.extracted_images.empty()) {
        auto mm = impl_->engine.prepare_multimodal(prompt_ids, rendered.extracted_images);
        prompt_ids = mm.expanded_token_ids;
        vision_spans = mm.vision_spans;
        mm_opt = std::move(mm);
    }

    std::vector<uint32_t> anchor_hints;
    if (impl_->engine.prefix_cache() != nullptr) {
        anchor_hints = detail::decision_anchor_hints(prefix, prompt_ids.size(), [&](const std::string& text) -> size_t {
            if (vision_spans.empty()) {
                JsonValue msg = JsonValue::object();
                msg.set("role", JsonValue("user"));
                msg.set("content", JsonValue(text));
                ChatTemplateRequest hint_req = ctr;
                hint_req.messages.assign(1, std::move(msg));
                return detail::common_token_prefix(
                    prompt_ids, Qwen4ChatRenderer::render_tokens(impl_->engine.tokenizer(), hint_req).token_ids);
            }
            // Images come first and the renderer tokenizes the text as its own segment right after
            // the last <|vision_end|>, so neither decoding nor encoding the images again is needed.
            const VisionSpan& last = vision_spans.back();
            const size_t text_start = std::min<size_t>(
                size_t(last.token_start) + last.token_count + 1u, prompt_ids.size());
            return text_start + detail::common_token_prefix(
                std::span<const int32_t>(prompt_ids).subspan(text_start),
                impl_->engine.tokenizer().encode(text, /*allow_special=*/false));
        });
    }

    // Expand each candidate label into single-token lexical variants (exact, leading space,
    // and lowercase for multi-char semantic labels like "Yes"/"No") and reduce via log-sum-exp.
    std::vector<int32_t> cand_ids;
    std::vector<std::vector<size_t>> label_slots(candidate_labels.size());
    cand_ids.reserve(candidate_labels.size() * 3);
    auto add_variant = [&](size_t opt_idx, const std::string& text) {
        auto toks = impl_->engine.tokenizer().encode(text, /*allow_special=*/false);
        if (toks.size() != 1u) return false;
        const int32_t tid = toks[0];
        for (size_t existing : label_slots[opt_idx]) {
            if (cand_ids[existing] == tid) return true;
        }
        label_slots[opt_idx].push_back(cand_ids.size());
        cand_ids.push_back(tid);
        return true;
    };
    for (size_t i = 0; i < candidate_labels.size(); ++i) {
        const std::string& lbl = candidate_labels[i];
        if (!add_variant(i, lbl)) {
            auto toks = impl_->engine.tokenizer().encode(lbl, /*allow_special=*/false);
            if (toks.empty()) {
                throw std::invalid_argument("Invalid decision candidate label: '" + lbl + "'");
            }
            label_slots[i].push_back(cand_ids.size());
            cand_ids.push_back(toks[0]);
        }
        (void)add_variant(i, " " + lbl);
        if (lbl.size() > 1u) {
            std::string low = lbl;
            for (char& ch : low) {
                if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
            }
            if (low != lbl) {
                (void)add_variant(i, low);
                (void)add_variant(i, " " + low);
            }
        }
    }

    struct DecSync {
        std::mutex mu;
        std::condition_variable cv;
        bool done = false;
        bool has_logits = false;
        FinishReason reason = FinishReason::None;
        std::vector<float> logits;
        uint32_t cached_tokens = 0;
        float label_mass = -1.0f;
    };
    auto sync = std::make_shared<DecSync>();

    InferenceRequest ireq;
    static std::atomic<uint64_t> s_jev_req_id{0x10000000ULL};
    ireq.request_id = s_jev_req_id.fetch_add(1, std::memory_order_relaxed);
    if (opts.priority == "background") {
        ireq.priority = RequestPriority::Background;
    } else if (opts.priority == "normal") {
        ireq.priority = RequestPriority::Normal;
    } else {
        ireq.priority = RequestPriority::Interactive;
    }
    ireq.profile = resolve_request_profile(impl_->cfg, model);
    const uint32_t prompt_tok_count = static_cast<uint32_t>(prompt_ids.size());
    ireq.prompt_ids = std::move(prompt_ids);
    ireq.vision_spans = std::move(vision_spans);
    ireq.sampling_params.max_tokens = 1;
    ireq.mtp_enabled = false;
    ireq.mtp_draft_k = 0;
    ireq.is_turn_boundary = true;
    ireq.persist_l2 = opts.persist_cache;
    ireq.anchor_hints = std::move(anchor_hints);
    const size_t flat_count = cand_ids.size();
    ireq.decision_candidate_tokens = std::move(cand_ids);
    ireq.on_decision_logits = [sync](std::vector<float> logits, uint32_t cached, float mass) {
        {
            std::lock_guard<std::mutex> lk(sync->mu);
            sync->logits = std::move(logits);
            sync->cached_tokens = cached;
            sync->label_mass = mass;
            sync->has_logits = true;
        }
        sync->cv.notify_one();
    };
    ireq.on_delta = [sync](int32_t, bool finished, FinishReason reason) {
        if (finished) {
            {
                std::lock_guard<std::mutex> lk(sync->mu);
                sync->done = true;
                sync->reason = reason;
            }
            sync->cv.notify_one();
        }
    };

    struct PendingMmGuard {
        HeavyMetalBatchEngine* engine = nullptr;
        uint64_t request_id = 0;
        ~PendingMmGuard() {
            if (engine && request_id != 0) engine->erase_pending_multimodal(request_id);
        }
    } mm_guard;
    if (mm_opt.has_value()) {
        impl_->engine.attach_slot_multimodal(ireq.request_id, std::move(*mm_opt));
        mm_guard.engine = &impl_->engine;
        mm_guard.request_id = ireq.request_id;
    }

    const uint64_t rid = impl_->scheduler->submit(std::move(ireq));
    impl_->wake_cv.notify_one();

    {
        std::unique_lock<std::mutex> lk(sync->mu);
        while (!sync->done) {
            if (client_disconnected.load(std::memory_order_acquire) ||
                (opts.poll_disconnected && opts.poll_disconnected())) {
                client_disconnected.store(true, std::memory_order_release);
                lk.unlock();
                impl_->scheduler->cancel_request(rid);
                impl_->wake_cv.notify_one();
                // Give a cancelled slot a moment to finish so it is not still busy for the next call.
                lk.lock();
                sync->cv.wait_for(lk, std::chrono::milliseconds(50), [&] { return sync->done; });
                throw std::runtime_error("Client disconnected during /v1/decide");
            }
            sync->cv.wait_for(lk, std::chrono::milliseconds(10), [&] {
                return sync->done || client_disconnected.load(std::memory_order_acquire);
            });
        }
    }

    if (!sync->has_logits || sync->logits.size() != flat_count) {
        throw std::runtime_error("Failed to extract single-pass decision logits on Qwen4 backend");
    }
    std::vector<float> reduced(candidate_labels.size(), -1e9f);
    for (size_t i = 0; i < candidate_labels.size(); ++i) {
        double m = -std::numeric_limits<double>::infinity();
        for (size_t idx : label_slots[i]) m = std::max(m, static_cast<double>(sync->logits[idx]));
        double s = 0.0;
        for (size_t idx : label_slots[i]) s += std::exp(static_cast<double>(sync->logits[idx]) - m);
        reduced[i] = static_cast<float>(m + std::log(s));
    }
    return JevScoreOutput{std::move(reduced), sync->cached_tokens, sync->label_mass, prompt_tok_count};
}

// ============================================================================
// LazyHeavyMetalHttpBackend (Idle Auto-Unload to ~0 GPU RAM + Transparent Wake)
// ============================================================================

struct LazyHeavyMetalHttpBackend::Impl {
    ServerEngineConfig cfg;
    std::chrono::steady_clock::time_point server_start;

    mutable std::mutex lifecycle_mu;
    std::shared_ptr<HeavyMetalHttpBackend> active;
    std::atomic<bool> loaded_flag{false};
    std::atomic<bool> shutting_down{false};
    std::atomic<uint32_t> inflight{0};
    std::atomic<int64_t> last_activity_ms{0};
    std::atomic<uint32_t> idle_timeout_sec{0};
    std::atomic<uint64_t> policy_rev{0}; // bumped when idle_timeout_sec changes, to wake the watchdog

    // Preserved cumulative counters & non-blocking metrics cache across sleep/wake cycles
    mutable std::mutex metrics_mu;
    uint64_t cum_requests = 0;
    uint64_t cum_prompt_tokens = 0;
    uint64_t cum_completion_tokens = 0;
    uint64_t last_l2_bytes = 0;
    MetricsSnapshot cached_metrics{};

    std::mutex watchdog_mu;
    std::condition_variable watchdog_cv;
    bool stop_watchdog = false;
    std::thread watchdog_thread;

    int64_t now_ms() const noexcept {
        return std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - server_start).count();
    }

    void touch_activity() noexcept {
        last_activity_ms.store(now_ms(), std::memory_order_release);
    }

    void ensure_awake_locked(const char* trigger, bool& out_was_loaded, double& out_wake_ms) {
        if (shutting_down.load(std::memory_order_acquire)) {
            throw std::runtime_error("HeavyMetal backend is shutting down");
        }
        if (!active) {
            out_was_loaded = false;
            const auto t0 = std::chrono::steady_clock::now();
            log_info("HeavyMetal", detail::format_log_message("Waking engine on %s...", trigger));
            @autoreleasepool {
                ServerEngineConfig wake_cfg = cfg;
                wake_cfg.warmup = false; // Real request prefill IS the warmup — saves ~1.5s on wake!
                active = std::make_shared<HeavyMetalHttpBackend>(wake_cfg);
            }
            loaded_flag.store(true, std::memory_order_release);
            const double wake_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
            out_wake_ms = wake_ms;
            auto& eng = active->engine();
            log_info("HeavyMetal", detail::format_log_message(
                "Awake in %.0f ms! Slots=%u | MaxSeq=%u | TrellisKV=%u pages (%.2f GiB) | MTP3=%s | PrefixCache=%s",
                wake_ms,
                eng.config().max_slots,
                eng.config().max_seq_len,
                eng.trellis_pool() ? eng.trellis_pool()->config().max_pages : eng.config().kv_pool_pages,
                eng.prefix_cache()
                    ? (double(eng.prefix_cache()->config().max_l1_pages) *
                       double(eng.prefix_cache()->config().kv_page_bytes) / (1024.0 * 1024.0 * 1024.0))
                    : 0.0,
                eng.config().mtp3_enabled ? "ON (K=3)" : "OFF",
                eng.config().enable_prefix_cache ? "L1+L2 NVMe" : "OFF"));
        } else {
            out_was_loaded = true;
            out_wake_ms = 0.0;
        }
        touch_activity();
    }

    std::shared_ptr<HeavyMetalHttpBackend> acquire_or_wake(
        bool no_wake = false,
        bool no_touch_idle = false
    ) {
        std::lock_guard<std::mutex> lk(lifecycle_mu);
        if (no_wake && !active) {
            throw ModelSleepingError("Model is currently unloaded (no_wake=true)");
        }
        if (active && no_touch_idle) {
            inflight.fetch_add(1, std::memory_order_acq_rel);
            return active;
        }
        bool was_loaded = false;
        double wake_ms = 0.0;
        ensure_awake_locked("incoming request", was_loaded, wake_ms);
        inflight.fetch_add(1, std::memory_order_acq_rel);
        return active;
    }

    WakeResult wake_only() {
        std::lock_guard<std::mutex> lk(lifecycle_mu);
        bool was_loaded = false;
        double wake_ms = 0.0;
        ensure_awake_locked("/v1/wake", was_loaded, wake_ms);
        return WakeResult{true, was_loaded, wake_ms};
    }

    // The watchdog passes from_watchdog so the idle timeout is re-read under lifecycle_mu: a
    // battery timeout sampled just before a switch to AC power must not evict the engine.
    bool unload_if_idle_impl(const char* reason, int64_t required_idle_ms = 0, bool from_watchdog = false) {
        std::lock_guard<std::mutex> lk(lifecycle_mu);
        if (!active) {
            return true; // already idle
        }
        if (inflight.load(std::memory_order_acquire) > 0) {
            return false;
        }
        if (from_watchdog) {
            const uint32_t timeout_s = idle_timeout_sec.load(std::memory_order_acquire);
            if (timeout_s == 0) return false;
            required_idle_ms = std::max(required_idle_ms, int64_t(timeout_s) * 1000LL);
        }
        if (required_idle_ms > 0) {
            const int64_t cur_idle_ms = now_ms() - last_activity_ms.load(std::memory_order_acquire);
            if (cur_idle_ms < required_idle_ms) {
                return false; // /v1/wake or a request reset the idle timer before we acquired lifecycle_mu
            }
        }
        const MetricsSnapshot snap = active->get_metrics();
        if (snap.active_slots > 0 || snap.queued > 0) {
            return false;
        }
        {
            std::lock_guard<std::mutex> mlk(metrics_mu);
            cum_requests += snap.total_requests;
            cum_prompt_tokens += snap.total_prompt_tokens;
            cum_completion_tokens += snap.total_completion_tokens;
            last_l2_bytes = snap.l2_bytes;
            cached_metrics = snap;
            cached_metrics.active_slots = 0;
            cached_metrics.queued = 0;
            cached_metrics.l1_pages_used = 0;
            cached_metrics.l2_bytes = last_l2_bytes;
            cached_metrics.total_requests = cum_requests;
            cached_metrics.total_prompt_tokens = cum_prompt_tokens;
            cached_metrics.total_completion_tokens = cum_completion_tokens;
        }

        // Release 100% of GPU Metal buffers, mmap weight mappings, and L2 NVMe flush
        // BEFORE releasing lifecycle_mu so an incoming wake never overlaps teardown!
        @autoreleasepool {
            active->shutdown();
            active.reset();
        }
        loaded_flag.store(false, std::memory_order_release);
        ::malloc_zone_pressure_relief(nullptr, 0);

        log_info("HeavyMetal", detail::format_log_message(
            "Engine unloaded (%s) — GPU & model RAM released; L2 NVMe cache persisted (auto-wake active)",
            reason));
        return true;
    }

    void watchdog_loop() {
        std::unique_lock<std::mutex> lk(watchdog_mu);
        while (!stop_watchdog && !shutting_down.load(std::memory_order_acquire)) {
            // Read the revision before the timeout so a change in between ends the wait below.
            const uint64_t rev = policy_rev.load(std::memory_order_acquire);
            const uint32_t timeout_s = idle_timeout_sec.load(std::memory_order_acquire);
            int64_t wait_ms = 5000LL;
            if (timeout_s > 0 &&
                loaded_flag.load(std::memory_order_acquire) &&
                inflight.load(std::memory_order_acquire) == 0) {
                const int64_t timeout_ms = int64_t(timeout_s) * 1000LL;
                const int64_t idle_ms = now_ms() - last_activity_ms.load(std::memory_order_acquire);
                if (idle_ms >= timeout_ms) {
                    lk.unlock();
                    char reason[64];
                    std::snprintf(reason, sizeof(reason), "idle %.0fs", double(idle_ms) / 1000.0);
                    const bool unloaded = unload_if_idle_impl(reason, 0, /*from_watchdog=*/true);
                    lk.lock();
                    if (unloaded) continue;
                    wait_ms = 250LL; // e.g. a cancelled slot is still draining
                } else {
                    wait_ms = std::clamp<int64_t>(timeout_ms - idle_ms, 50LL, 5000LL);
                }
            }
            watchdog_cv.wait_for(lk, std::chrono::milliseconds(wait_ms), [&] {
                return stop_watchdog || shutting_down.load(std::memory_order_acquire) ||
                       policy_rev.load(std::memory_order_acquire) != rev;
            });
        }
    }

    // One in-flight request. Drops its backend reference before leaving `inflight`, so an unload
    // that sees inflight == 0 owns the last reference and finishes teardown (including the L2
    // cache lock) before a later wake can start.
    struct ActiveLease {
        Impl& impl;
        const bool touch_idle;
        std::shared_ptr<HeavyMetalHttpBackend> backend;

        ActiveLease(Impl& owner, bool no_wake, bool no_touch_idle)
            : impl(owner),
              touch_idle(!no_touch_idle),
              backend(owner.acquire_or_wake(no_wake, no_touch_idle)) {}
        ~ActiveLease() {
            @autoreleasepool {
                backend.reset();
            }
            if (touch_idle) impl.touch_activity();
            impl.inflight.fetch_sub(1, std::memory_order_acq_rel);
        }
        ActiveLease(const ActiveLease&) = delete;
        ActiveLease& operator=(const ActiveLease&) = delete;
    };
};

LazyHeavyMetalHttpBackend::LazyHeavyMetalHttpBackend(const ServerEngineConfig& cfg)
    : impl_(std::make_unique<Impl>()) {
    impl_->cfg = cfg;
    impl_->idle_timeout_sec.store(cfg.idle_timeout_sec, std::memory_order_release);
    impl_->server_start = std::chrono::steady_clock::now();
    impl_->touch_activity();

    if (!cfg.start_idle) {
        log_info("HeavyMetal", detail::format_log_message(
            "Initializing engine from %s ...", cfg.model_dir.c_str()));
        @autoreleasepool {
            impl_->active = std::make_shared<HeavyMetalHttpBackend>(cfg);
        }
        impl_->loaded_flag.store(true, std::memory_order_release);
        impl_->touch_activity();
        auto& eng = impl_->active->engine();
        const std::string lite_label = cfg.enable_lite_endpoint
            ? (cfg.lite_model_id.empty() ? (cfg.model_id + "-lite") : cfg.lite_model_id)
            : std::string("OFF");
        log_info("HeavyMetal", detail::format_log_message(
            "Ready! Model=%s (Lite=%s, %s) | GPU=%s | Load=%.2f ms | Slots=%u | MaxSeq=%u | "
            "TrellisKV=%u pages (%.2f GiB) | MTP3=%s | PrefixCache=%s | IdleUnload=%us",
            cfg.model_id.c_str(),
            lite_label.c_str(),
            quant_mode_name(eng.manifest().quant_mode).data(),
            eng.metal_context().device_info().name.c_str(),
            eng.loader().last_load_ms(),
            eng.config().max_slots,
            eng.config().max_seq_len,
            eng.trellis_pool() ? eng.trellis_pool()->config().max_pages : eng.config().kv_pool_pages,
            eng.prefix_cache()
                ? (double(eng.prefix_cache()->config().max_l1_pages) *
                   double(eng.prefix_cache()->config().kv_page_bytes) / (1024.0 * 1024.0 * 1024.0))
                : 0.0,
            eng.config().mtp3_enabled ? "ON (K=3)" : "OFF",
            eng.config().enable_prefix_cache ? "L1+L2 NVMe" : "OFF",
            cfg.idle_timeout_sec));
    } else {
        log_info("HeavyMetal", detail::format_log_message(
            "Started in idle mode (0 GB GPU RAM) | Model=%s | Slots=%u | MaxSeq=%u | "
            "IdleUnload=%us (auto-wake on first request)",
            cfg.model_id.c_str(),
            cfg.max_slots,
            cfg.max_seq_len,
            cfg.idle_timeout_sec));
    }

    if (cfg.idle_timeout_sec > 0) {
        impl_->watchdog_thread = std::thread([this] { impl_->watchdog_loop(); });
    }
}

LazyHeavyMetalHttpBackend::~LazyHeavyMetalHttpBackend() {
    shutdown();
}

std::string LazyHeavyMetalHttpBackend::model_id() {
    return impl_->cfg.model_id;
}

std::vector<std::string> LazyHeavyMetalHttpBackend::model_ids() {
    std::vector<std::string> ids;
    ids.push_back(impl_->cfg.model_id);
    if (impl_->cfg.enable_lite_endpoint) {
        const std::string lite_id = impl_->cfg.lite_model_id.empty()
                                        ? (impl_->cfg.model_id + "-lite")
                                        : impl_->cfg.lite_model_id;
        if (lite_id != impl_->cfg.model_id) {
            ids.push_back(lite_id);
        }
    }
    return ids;
}

MetricsSnapshot LazyHeavyMetalHttpBackend::get_metrics() {
    const double uptime = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - impl_->server_start).count();

    // Non-blocking try_lock on lifecycle_mu: if engine is currently waking/unloading (1-2s),
    // immediately return the cached cumulative metrics snapshot with active_slots=0 in <1 us!
    std::unique_lock<std::mutex> lk(impl_->lifecycle_mu, std::try_to_lock);
    if (!lk.owns_lock()) {
        std::lock_guard<std::mutex> mlk(impl_->metrics_mu);
        MetricsSnapshot ms = impl_->cached_metrics;
        ms.active_slots = 0;
        ms.queued = 0;
        ms.uptime_sec = uptime;
        return ms;
    }

    MetricsSnapshot ms{};
    if (impl_->active) {
        // Call active->get_metrics() while holding lifecycle_mu (takes ~2 us via scheduler's
        // non-blocking published snapshot) so shutdown/unload can NEVER race with it!
        ms = impl_->active->get_metrics();
        std::lock_guard<std::mutex> mlk(impl_->metrics_mu);
        ms.total_requests += impl_->cum_requests;
        ms.total_prompt_tokens += impl_->cum_prompt_tokens;
        ms.total_completion_tokens += impl_->cum_completion_tokens;
        ms.uptime_sec = uptime;
        impl_->cached_metrics = ms;
    } else {
        std::lock_guard<std::mutex> mlk(impl_->metrics_mu);
        ms = impl_->cached_metrics;
        ms.active_slots = 0;
        ms.queued = 0;
        ms.l1_pages_used = 0;
        ms.l2_bytes = impl_->last_l2_bytes;
        ms.total_requests = impl_->cum_requests;
        ms.total_prompt_tokens = impl_->cum_prompt_tokens;
        ms.total_completion_tokens = impl_->cum_completion_tokens;
        ms.uptime_sec = uptime;
    }
    ms.gpu_allocated_bytes = query_gpu_allocated_bytes();
    return ms;
}

void LazyHeavyMetalHttpBackend::run_chat_completion(
    const ChatCompletionRequest& req,
    const StreamCallback& on_chunk,
    std::atomic<bool>& client_disconnected
) {
    Impl::ActiveLease lease(*impl_, req.no_wake, req.no_touch_idle);
    lease.backend->run_chat_completion(req, on_chunk, client_disconnected);
}

void LazyHeavyMetalHttpBackend::run_completion(
    const CompletionRequest& req,
    const StreamCallback& on_chunk,
    std::atomic<bool>& client_disconnected
) {
    Impl::ActiveLease lease(*impl_, /*no_wake=*/false, /*no_touch_idle=*/false);
    lease.backend->run_completion(req, on_chunk, client_disconnected);
}

JevScoreOutput LazyHeavyMetalHttpBackend::score_decision_candidates(
    const std::string& model,
    const std::string& prefix,
    const std::string& suffix,
    const std::vector<std::string>& images,
    const std::vector<std::string>& candidate_labels,
    bool allow_local_file_images,
    std::atomic<bool>& client_disconnected
) {
    return score_decision_candidates_ex(
        model, prefix, suffix, images, candidate_labels,
        allow_local_file_images, client_disconnected, JevScoreOptions{});
}

JevScoreOutput LazyHeavyMetalHttpBackend::score_decision_candidates_ex(
    const std::string& model,
    const std::string& prefix,
    const std::string& suffix,
    const std::vector<std::string>& images,
    const std::vector<std::string>& candidate_labels,
    bool allow_local_file_images,
    std::atomic<bool>& client_disconnected,
    const JevScoreOptions& opts
) {
    if (client_disconnected.load(std::memory_order_acquire) ||
        (opts.poll_disconnected && opts.poll_disconnected())) {
        client_disconnected.store(true, std::memory_order_release);
        throw std::runtime_error("Client disconnected during /v1/decide");
    }
    Impl::ActiveLease lease(*impl_, opts.no_wake, opts.no_touch_idle);
    return lease.backend->score_decision_candidates_ex(
        model, prefix, suffix, images, candidate_labels, allow_local_file_images, client_disconnected, opts);
}

WakeResult LazyHeavyMetalHttpBackend::wake() {
    return impl_->wake_only();
}

IdleStatus LazyHeavyMetalHttpBackend::idle_status() const noexcept {
    IdleStatus st{};
    st.idle_timeout_sec = impl_->idle_timeout_sec.load(std::memory_order_acquire);
    if (!impl_->loaded_flag.load(std::memory_order_acquire) ||
        impl_->inflight.load(std::memory_order_acquire) > 0) {
        st.idle_seconds = 0.0;
        return st;
    }
    const int64_t last_ms = impl_->last_activity_ms.load(std::memory_order_acquire);
    const int64_t cur_ms = impl_->now_ms();
    const int64_t delta_ms = (cur_ms > last_ms) ? (cur_ms - last_ms) : 0;
    st.idle_seconds = static_cast<double>(delta_ms) / 1000.0;
    return st;
}

void LazyHeavyMetalHttpBackend::set_idle_timeout_sec(uint32_t timeout_sec) {
    impl_->idle_timeout_sec.store(timeout_sec, std::memory_order_release);
    std::lock_guard<std::mutex> lk(impl_->watchdog_mu);
    impl_->policy_rev.fetch_add(1, std::memory_order_acq_rel);
    if (timeout_sec > 0 && !impl_->stop_watchdog &&
        !impl_->shutting_down.load(std::memory_order_acquire) &&
        !impl_->watchdog_thread.joinable()) {
        impl_->watchdog_thread = std::thread([this] { impl_->watchdog_loop(); });
    }
    impl_->watchdog_cv.notify_all();
}

bool LazyHeavyMetalHttpBackend::unload_if_idle() {
    return unload_if_idle("manual /unload", 0);
}

bool LazyHeavyMetalHttpBackend::unload_if_idle(const char* reason, int64_t required_idle_ms) {
    return impl_->unload_if_idle_impl(reason ? reason : "unspecified", required_idle_ms);
}

bool LazyHeavyMetalHttpBackend::is_loaded() const noexcept {
    return impl_->loaded_flag.load(std::memory_order_acquire);
}

void LazyHeavyMetalHttpBackend::shutdown() {
    impl_->shutting_down.store(true, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lk(impl_->watchdog_mu);
        impl_->stop_watchdog = true;
    }
    impl_->watchdog_cv.notify_all();
    if (impl_->watchdog_thread.joinable()) {
        impl_->watchdog_thread.join();
    }

    std::shared_ptr<HeavyMetalHttpBackend> to_drop;
    {
        std::lock_guard<std::mutex> lk(impl_->lifecycle_mu);
        if (impl_->active) {
            const MetricsSnapshot snap = impl_->active->get_metrics();
            std::lock_guard<std::mutex> mlk(impl_->metrics_mu);
            impl_->cum_requests += snap.total_requests;
            impl_->cum_prompt_tokens += snap.total_prompt_tokens;
            impl_->cum_completion_tokens += snap.total_completion_tokens;
            impl_->last_l2_bytes = snap.l2_bytes;
            impl_->cached_metrics = snap;
            impl_->cached_metrics.active_slots = 0;
            impl_->cached_metrics.queued = 0;
            impl_->cached_metrics.l1_pages_used = 0;
            impl_->cached_metrics.l2_bytes = impl_->last_l2_bytes;
            impl_->cached_metrics.total_requests = impl_->cum_requests;
            impl_->cached_metrics.total_prompt_tokens = impl_->cum_prompt_tokens;
            impl_->cached_metrics.total_completion_tokens = impl_->cum_completion_tokens;
            to_drop = std::move(impl_->active);
            impl_->active.reset();
        }
        impl_->loaded_flag.store(false, std::memory_order_release);
    }
    if (to_drop) {
        @autoreleasepool {
            to_drop->shutdown();
            to_drop.reset();
        }
    }
}

} // namespace hm
