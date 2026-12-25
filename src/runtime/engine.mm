#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "hm/config.hpp"
#include "hm/engine.hpp"
#include "hm/quant_spec.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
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
constexpr uint32_t kAnchorMagic = 0x414D4851u; // "QHMA" (unified with server_backend.mm)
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

// Unified-memory KvPageStorageAdapter bridging TrellisKvPool + paged QSA indexer keys to PrefixCache.
// Each 64-token page persists (matching BatchTrellisKvStorageAdapter byte-for-byte for shared L2 NVMe cache):
//   - All `num_layers` (10 trunk QSA layers) Trellis-KV K+V blocks (33,792 B/layer = 337,920 B)
//   - All `num_layers` compressed QSA indexer keys (16 blocks x 128 dims x 2 B = 4,096 B/layer = 40,960 B)
class TrellisKvStorageAdapter final : public KvPageStorageAdapter {
public:
    TrellisKvStorageAdapter(TrellisKvPool* pool, uint32_t idx_blocks_per_page = 16, uint32_t idx_dim = 128)
        : pool_(pool),
          num_layers_(pool->config().num_layers),
          max_pages_(pool->config().max_pages),
          idx_bytes_per_layer_(size_t(idx_blocks_per_page) * size_t(idx_dim) * sizeof(bf16_t)),
          idx_bytes_all_layers_(size_t(num_layers_) * idx_bytes_per_layer_),
          kv_bytes_all_layers_(pool->page_bytes()),
          total_page_bytes_(kv_bytes_all_layers_ + idx_bytes_all_layers_),
          idx_pool_bytes_(std::max<size_t>(size_t(max_pages_) * idx_bytes_all_layers_, 4096u)) {
        void* p = ::mmap(nullptr, idx_pool_bytes_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        if (p == MAP_FAILED) {
            throw std::bad_alloc();
        }
        idx_k_pool_ = static_cast<uint8_t*>(p);
    }

    ~TrellisKvStorageAdapter() override {
        if (idx_k_pool_) {
            ::munmap(idx_k_pool_, idx_pool_bytes_);
            idx_k_pool_ = nullptr;
        }
    }

    TrellisKvStorageAdapter(const TrellisKvStorageAdapter&) = delete;
    TrellisKvStorageAdapter& operator=(const TrellisKvStorageAdapter&) = delete;

    size_t page_bytes() const noexcept { return total_page_bytes_; }
    size_t idx_bytes_per_layer() const noexcept { return idx_bytes_per_layer_; }

    uint8_t* idx_page_layer_ptr(uint32_t page_id, uint32_t layer) {
        check_idx_page(page_id, layer);
        return idx_k_pool_ + size_t(page_id) * idx_bytes_all_layers_ + size_t(layer) * idx_bytes_per_layer_;
    }

    const uint8_t* idx_page_layer_ptr(uint32_t page_id, uint32_t layer) const {
        check_idx_page(page_id, layer);
        return idx_k_pool_ + size_t(page_id) * idx_bytes_all_layers_ + size_t(layer) * idx_bytes_per_layer_;
    }

    void read_page_bytes(uint32_t page_id, void* dst, size_t byte_len) override {
        if (page_id >= max_pages_ || byte_len != total_page_bytes_) {
            throw std::out_of_range("TrellisKvStorageAdapter::read_page_bytes invalid page_id or size");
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
            throw std::out_of_range("TrellisKvStorageAdapter::write_page_bytes invalid page_id or size");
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
    void check_idx_page(uint32_t page_id, uint32_t layer) const {
        if (page_id >= max_pages_ || layer >= num_layers_) {
            throw std::out_of_range("TrellisKvStorageAdapter: page " + std::to_string(page_id) + " / layer " +
                                    std::to_string(layer) + " outside pool (" + std::to_string(max_pages_) +
                                    " pages, " + std::to_string(num_layers_) + " layers)");
        }
    }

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

struct GdnLayerWeights {
    LoadedTensor in_proj_qkvz;
    LoadedTensor in_proj_ab;
    LoadedTensor conv_w;
    LoadedTensor a_log;
    LoadedTensor dt_bias;
    LoadedTensor norm_w;
    LoadedTensor out_proj;
};

struct QsaLayerWeights {
    LoadedTensor qkv_idx_proj;
    LoadedTensor q_norm;
    LoadedTensor k_norm;
    LoadedTensor q_idx_norm;
    LoadedTensor k_idx_norm;
    LoadedTensor o_proj;
};

struct HcWeights {
    LoadedTensor hc_norm;
    LoadedTensor mix_down_inject; // [260, 8192] or [256, 8192] for final mixer
    LoadedTensor mix_up;          // [8192, 256]
    QuantizedAffine8Matrix mix_down_inject_a8{};
    QuantizedAffine8Matrix mix_up_a8{};
};

struct LayerWeights {
    bool is_full_attn = false;
    int sub_idx = 0; // index into gdn_states (0..29) or qsa_states (0..9)
    HcWeights attn_hc;
    HcWeights mlp_hc;
    GdnLayerWeights gdn;
    QsaLayerWeights qsa;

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

struct GdnLayerState {
    id<MTLBuffer> conv_state = nil; // [8192, 3] bf16
    id<MTLBuffer> s_state = nil;    // [32, 128, 128] float (2 MiB)
};

struct QsaLayerState {
    id<MTLBuffer> k_cache = nil;      // BF16 mode: [max_seq_len, 2, 256] bf16 (nil in Trellis-KV mode)
    id<MTLBuffer> v_cache = nil;      // BF16 mode: [max_seq_len, 2, 256] bf16 (nil in Trellis-KV mode)
    id<MTLBuffer> idx_k_comp = nil;   // [max_blocks, 128] bf16
    id<MTLBuffer> idx_tail_k = nil;   // [4, 128] bf16
    id<MTLBuffer> idx_tail_pos = nil; // [4, 3] int32

    QsaLayerCache view(id<MTLBuffer> override_k = nil, id<MTLBuffer> override_v = nil) const {
        id<MTLBuffer> kb = override_k ? override_k : k_cache;
        id<MTLBuffer> vb = override_v ? override_v : v_cache;
        return QsaLayerCache{
            (__bridge void*)kb, 0,
            (__bridge void*)vb, 0,
            (__bridge void*)idx_k_comp, 0,
            (__bridge void*)idx_tail_k, 0,
            (__bridge void*)idx_tail_pos, 0,
        };
    }
};

} // namespace

struct Qwen4Engine::Impl {
    EngineOptions opts;
    std::unique_ptr<MetalContext> ctx;
    HmqModelLoader loader;
    Qwen4Tokenizer tokenizer;
    std::unique_ptr<KernelDispatcher> kd;
    std::unique_ptr<QsaPleDispatcher> qd;
    std::unique_ptr<TrellisKvPool> trellis_pool;
    std::unique_ptr<TrellisKvStorageAdapter> kv_storage;
    std::unique_ptr<PrefixCache> prefix_cache;
    std::unique_ptr<VisionEncoder> vision_encoder;

    LoadedTensor embed_tokens;
    LoadedTensor lm_head;
    id<MTLBuffer> b_hc_a8_pool = nil; // Single contiguous Private pool for all 81 HC AFFINE8_G64 W_q + W_sb
    HcWeights final_mixer;
    PleWeights ple;
    std::vector<LayerWeights> layers;

    // Persistent sequence state
    uint32_t cur_seq_len = 0;
    int32_t cur_rope_delta = 0;
    int32_t ple_prev_tokens[2] = {kEosTokenId, kEosTokenId};
    id<MTLBuffer> ple_conv_state = nil; // [8192, 9] bf16
    std::vector<GdnLayerState> gdn_states;
    std::vector<QsaLayerState> qsa_states;
    uint32_t idx_blocks_cap = 0;

    // Paged Trellis-KV active page table (logical_page -> physical TrellisKvPool page_id)
    std::vector<int32_t> host_page_table;
    id<MTLBuffer> b_page_table = nil;
    uint32_t page_table_cap = 0;

    // Reusable activation & scratch buffers sized for max_m = prefill_chunk
    // Pure GPU-only intermediates use MTLResourceStorageModePrivate; CPU-accessed buffers stay Shared.
    uint32_t scratch_max_m = 0;
    id<MTLBuffer> b_tok_ids = nil;           // Shared
    id<MTLBuffer> b_kv_pos = nil;            // Shared
    id<MTLBuffer> b_tmp_kv_pos = nil;        // Shared: [0, 1, ..., M-1] for Trellis-KV temp K/V prep
    id<MTLBuffer> b_rope_3d = nil;           // Shared: [3, M] axis-major int32
    id<MTLBuffer> b_ple_hist = nil;          // Shared: [M + 2] int32
    id<MTLBuffer> b_h_streams = nil;         // Shared: [M, 8192] bf16 (vision scatter & out_hidden_4stream)
    id<MTLBuffer> b_h_norm = nil;            // Private: [M, 8192] bf16
    id<MTLBuffer> b_hc_down_act = nil;       // Private: [M, 256] bf16
    id<MTLBuffer> b_hc_inj_w = nil;          // Private: [M, 4] float
    id<MTLBuffer> b_x_mid = nil;             // Private: [M, 2048] bf16
    id<MTLBuffer> b_hidden_last_stage = nil; // Shared: [2048] bf16 (blitted only when out_hidden_last != nullptr)
    id<MTLBuffer> b_blk_out = nil;           // Private: [M, 2048] bf16
    id<MTLBuffer> b_attn_out = nil;          // Private: [M, 4096] bf16
    id<MTLBuffer> b_proj_big = nil;          // Private: [M, 12288] bf16
    id<MTLBuffer> b_gdn_ab = nil;            // Private: [M, 64] bf16
    id<MTLBuffer> b_gdn_qkv_conv = nil;      // Private: [M, 8192] bf16
    id<MTLBuffer> b_gdn_core = nil;          // Private: [M, 4096] bf16
    id<MTLBuffer> b_ple_embed = nil;         // Shared: [M, 2048] bf16 (CPU PLE gather output)
    id<MTLBuffer> b_ple_gval = nil;          // Private: [M, 8192] bf16
    id<MTLBuffer> b_ple_gnorm = nil;         // Private: [M, 8192] bf16
    id<MTLBuffer> b_sh_gu = nil;             // Private: [M, 1024] bf16
    id<MTLBuffer> b_sh_mid = nil;            // Private: [M, 512] bf16
    id<MTLBuffer> b_sh_out = nil;            // Private: [M, 2048] bf16
    id<MTLBuffer> b_logits_f32 = nil;        // Shared: [logits_cap, vocab_size] float
    id<MTLBuffer> b_argmax_ids = nil;        // Shared: [1] int32 (GPU argmax fast path)
    uint32_t logits_cap = 0;

    // QSA scratch (all Private)
    id<MTLBuffer> b_qsa_q = nil;
    id<MTLBuffer> b_qsa_gate = nil;
    id<MTLBuffer> b_qsa_k_tmp = nil;         // [M, 2, 256] bf16 (Trellis-KV temp K before Viterbi store)
    id<MTLBuffer> b_qsa_v_tmp = nil;         // [M, 2, 256] bf16 (Trellis-KV temp V before Viterbi store)
    id<MTLBuffer> b_qsa_qidx = nil;
    id<MTLBuffer> b_qsa_kidx_raw = nil;
    id<MTLBuffer> b_qsa_topk = nil;          // [M, 513] int32 (512 top-k + 1 unfinished tail slot)
    id<MTLBuffer> b_qsa_idx_scores = nil;    // [8, max_blocks] float for 2-pass long-ctx indexer
    id<MTLBuffer> b_qsa_splitk_o = nil;
    id<MTLBuffer> b_qsa_splitk_ml = nil;

    // MoE scratch (all Private)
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

    // Prefill NAX scratch (all Private)
    id<MTLBuffer> b_pf_w_bf16 = nil;
    id<MTLBuffer> b_pf_x_i8 = nil;
    id<MTLBuffer> b_pf_w_i8 = nil;
    id<MTLBuffer> b_pf_s_a = nil;
    id<MTLBuffer> b_pf_sum_a = nil;
    id<MTLBuffer> b_pf_s_w = nil;

    void sync_page_table_to_gpu() {
        if (!opts.use_trellis_kv) return;
        id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx->mtl_device_raw();
        if (host_page_table.size() > page_table_cap) {
            page_table_cap = std::max<uint32_t>(static_cast<uint32_t>(host_page_table.size()), 256u);
            b_page_table = alloc_shared(dev, size_t(page_table_cap) * sizeof(int32_t));
        }
        if (!host_page_table.empty()) {
            std::memcpy([b_page_table contents], host_page_table.data(),
                        host_page_table.size() * sizeof(int32_t));
        }
    }

    void ensure_idx_capacity(uint32_t needed_tokens, bool preserve_existing = true) {
        const uint32_t need_blocks = std::max<uint32_t>((needed_tokens + 3u) / 4u, 64u);
        if (need_blocks <= idx_blocks_cap) return;
        const uint32_t max_blocks = std::max<uint32_t>((opts.max_seq_len + 3u) / 4u, 64u);
        if (need_blocks > max_blocks) {
            throw std::out_of_range("QSA index needs " + std::to_string(need_blocks) + " blocks, but max_seq_len (" +
                                    std::to_string(opts.max_seq_len) + ") allows " + std::to_string(max_blocks));
        }
        uint32_t new_cap = std::min<uint32_t>(std::max<uint32_t>(idx_blocks_cap, 8192u), max_blocks);
        while (new_cap < need_blocks) {
            new_cap = (new_cap > max_blocks / 2u) ? max_blocks : new_cap * 2u;
        }
        id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx->mtl_device_raw();
        const uint32_t copy_blocks = preserve_existing
            ? std::min<uint32_t>((cur_seq_len + 3u) / 4u, idx_blocks_cap)
            : 0u;
        const size_t copy_bytes = size_t(copy_blocks) * 128ull * sizeof(bf16_t);
        for (auto& st : qsa_states) {
            id<MTLBuffer> grown = alloc_shared(dev, uint64_t(new_cap) * 128ull * sizeof(bf16_t));
            if (copy_bytes > 0 && st.idx_k_comp != nil) {
                std::memcpy([grown contents], [st.idx_k_comp contents], copy_bytes);
            }
            st.idx_k_comp = grown;
        }
        idx_blocks_cap = new_cap;
    }

    void shrink_idx_if_oversized() {
        const uint32_t base_cap = std::min<uint32_t>(
            std::max<uint32_t>((opts.max_seq_len + 3u) / 4u, 64u), 8192u);
        if (idx_blocks_cap <= base_cap) return;
        id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx->mtl_device_raw();
        for (auto& st : qsa_states) {
            st.idx_k_comp = alloc_shared(dev, uint64_t(base_cap) * 128ull * sizeof(bf16_t));
        }
        idx_blocks_cap = base_cap;
    }

    VisionEncoder& ensure_vision() {
        if (!vision_encoder) {
            if (loader.manifest().config.vision_depth == 0) {
                throw std::runtime_error(
                    "Vision encoder weights are not present in this checkpoint (converted with --no-vision)");
            }
            VisionEncoderConfig vcfg;
            if (!opts.vision_cache_dir.empty()) {
                vcfg.cache.disk_cache_dir = opts.vision_cache_dir;
            }
            vision_encoder = std::make_unique<VisionEncoder>(*ctx, loader, vcfg);
        }
        return *vision_encoder;
    }

    void ensure_scratch(uint32_t M, uint32_t need_logits_rows) {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx->mtl_device_raw();
        const auto& cfg = loader.manifest().config;
        if (!b_argmax_ids) {
            b_argmax_ids = alloc_shared(dev, 64);
        }
        if (!b_hidden_last_stage) {
            b_hidden_last_stage = alloc_shared(dev, 2048u * sizeof(bf16_t));
        }
        if (M > scratch_max_m) {
            const uint32_t cap = std::max(M, opts.prefill_chunk);
            scratch_max_m = cap;
            b_tok_ids = alloc_shared(dev, size_t(cap) * 4);
            b_kv_pos = alloc_shared(dev, size_t(cap) * 4);
            b_tmp_kv_pos = alloc_shared(dev, size_t(cap) * 4);
            {
                auto* tmp_p = static_cast<int32_t*>([b_tmp_kv_pos contents]);
                for (uint32_t i = 0; i < cap; ++i) tmp_p[i] = static_cast<int32_t>(i);
            }
            b_rope_3d = alloc_shared(dev, size_t(cap) * 3 * 4);
            b_ple_hist = alloc_shared(dev, size_t(cap + 2) * 4);
            b_h_streams = alloc_shared(dev, size_t(cap) * 8192 * 2);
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
            b_ple_embed = alloc_shared(dev, size_t(cap) * 2048 * 2);
            b_ple_gval = alloc_private(dev, size_t(cap) * 8192 * 2);
            b_ple_gnorm = alloc_private(dev, size_t(cap) * 8192 * 2);
            b_sh_gu = alloc_private(dev, size_t(cap) * 1024 * 2);
            b_sh_mid = alloc_private(dev, size_t(cap) * 512 * 2);
            b_sh_out = alloc_private(dev, size_t(cap) * 2048 * 2);

            b_qsa_q = alloc_private(dev, size_t(cap) * 4096 * 2);
            b_qsa_gate = alloc_private(dev, size_t(cap) * 4096 * 2);
            b_qsa_k_tmp = alloc_private(dev, size_t(cap) * 2 * 256 * 2);
            b_qsa_v_tmp = alloc_private(dev, size_t(cap) * 2 * 256 * 2);
            b_qsa_qidx = alloc_private(dev, size_t(cap) * 512 * 2);
            b_qsa_kidx_raw = alloc_private(dev, size_t(cap) * 128 * 2);
            b_qsa_topk = alloc_private(dev, size_t(cap) * 513 * 4);
            const uint32_t max_blocks = (opts.max_seq_len + 3u) / 4u;
            b_qsa_idx_scores = alloc_private(dev, 8ull * std::max<uint32_t>(max_blocks, 64u) * 4);
            b_qsa_splitk_o = alloc_private(dev, 16ull * std::min<uint32_t>(cap, 8) * 16 * 256 * 4);
            b_qsa_splitk_ml = alloc_private(dev, 16ull * std::min<uint32_t>(cap, 8) * 16 * 2 * 4);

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
            if (opts.fast_i8_prefill) {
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
            logits_cap = need_logits_rows;
            b_logits_f32 = alloc_shared(dev, size_t(logits_cap) * size_t(cfg.vocab_size) * 4);
        }
    }

    void gather_ple_cpu(const int32_t* ph, uint32_t M, bf16_t* out_ple) const {
        const auto* mult = reinterpret_cast<const int64_t*>(ple.multipliers.data_cpu);
        const auto* vsizes = reinterpret_cast<const int64_t*>(ple.vocab_sizes.data_cpu);
        const auto* offs = reinterpret_cast<const int64_t*>(ple.offsets.data_cpu);
        const bool ple_is_q4 = (ple.table.entry && ple.table.entry->dtype == DType::AFFINE4_G128);
        const auto* ple_tbl = reinterpret_cast<const bf16_t*>(ple.table.data_cpu);
        const auto* ple_q4_tbl = reinterpret_cast<const uint8_t*>(ple.table.data_cpu);
        const uint64_t m0 = static_cast<uint64_t>(mult[0]);
        const uint64_t m1 = static_cast<uint64_t>(mult[1]);
        const uint64_t m2 = static_cast<uint64_t>(mult[2]);

        auto run_range = [&](uint32_t m_begin, uint32_t m_end) {
            for (uint32_t m = m_begin; m < m_end; ++m) {
                const uint32_t p = 2u + m;
                bf16_t* dst_row = out_ple + size_t(m) * 2048u;

                // Multiply and XOR in uint64_t to avoid signed int64_t overflow UB before signed remainder.
                const uint64_t base_u = static_cast<uint64_t>(static_cast<int64_t>(ph[p])) * m0;
                const int32_t prev1 = ph[p - 1u];
                const bool hit_eos1 = (prev1 == kEosTokenId);
                const uint64_t s1_u = static_cast<uint64_t>(static_cast<int64_t>(prev1));
                const uint64_t mixed2_u = base_u ^ (s1_u * m1);

                const int32_t prev2 = ph[p - 2u];
                const int32_t s2 = (hit_eos1 || prev2 == kEosTokenId) ? kEosTokenId : prev2;
                const uint64_t s2_u = static_cast<uint64_t>(static_cast<int64_t>(s2));
                const uint64_t mixed3_u = mixed2_u ^ (s2_u * m2);

                const int64_t mixed2 = std::bit_cast<int64_t>(mixed2_u);
                const int64_t mixed3 = std::bit_cast<int64_t>(mixed3_u);

                uint64_t row_idx[16];
                for (uint32_t h = 0; h < 16u; ++h) {
                    const int64_t mixed = (h < 8u) ? mixed2 : mixed3;
                    const int64_t vs = vsizes[h];
                    int64_t rem = mixed % vs;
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
                    for (uint32_t h = 0; h < 16u; ++h) {
                        dequantize_affine4_row128(
                            ple_q4_tbl + row_idx[h] * uint64_t(kPleQ4RowBytes),
                            dst_row + size_t(h) * 128u);
                    }
                } else {
                    for (uint32_t h = 0; h < 16u; ++h) {
                        std::memcpy(dst_row + size_t(h) * 128u,
                                    ple_tbl + row_idx[h] * 128ull,
                                    128u * sizeof(bf16_t));
                    }
                }
            }
        };

        if (M < 64u) {
            run_range(0u, M);
            return;
        }
        const uint32_t hw = std::max<uint32_t>(1u, std::thread::hardware_concurrency());
        const uint32_t n_threads = std::min<uint32_t>({8u, hw, M / 16u});
        if (n_threads <= 1u) {
            run_range(0u, M);
            return;
        }

        std::vector<std::thread> workers;
        workers.reserve(n_threads - 1u);
        const uint32_t chunk = (M + n_threads - 1u) / n_threads;
        for (uint32_t t = 1u; t < n_threads; ++t) {
            const uint32_t b = t * chunk;
            if (b >= M) break;
            const uint32_t e = std::min<uint32_t>(b + chunk, M);
            workers.emplace_back([&, b, e]() { run_range(b, e); });
        }
        run_range(0u, std::min<uint32_t>(chunk, M));
        for (auto& th : workers) th.join();
    }

    static inline void enc_barrier(id<MTLComputeCommandEncoder> enc) {
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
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
                throw std::runtime_error("Qwen4Engine HC Affine8 quantization failed: " + msg);
            }
        }
    }

    void encode_hc_pre(
        id<MTLComputeCommandEncoder> enc,
        const HcWeights& hc,
        bool has_inject,
        uint32_t M,
        float eps,
        bool skip_rmsnorm = false
    ) {
        void* e = (__bridge void*)enc;
        if (!skip_rmsnorm) {
            kd->encode_rmsnorm(e, (__bridge void*)b_h_streams, 0, hc.hc_norm,
                               (__bridge void*)b_h_norm, 0, M, 8192, 2048, eps, true);
            enc_barrier(enc);
        }
        if (M <= 8u && hc.mix_down_inject_a8.w_q_buf != nullptr) {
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
        enc_barrier(enc);
        if (M <= 8u && hc.mix_up_a8.w_q_buf != nullptr) {
            kd->encode_hc_up_mix_fused_a8(e, (__bridge void*)b_hc_down_act, 0, hc.mix_up_a8,
                                          (__bridge void*)b_h_norm, 0,
                                          (__bridge void*)b_x_mid, 0, M);
        } else {
            kd->encode_hc_up_mix_fused(e, (__bridge void*)b_hc_down_act, 0, hc.mix_up,
                                       (__bridge void*)b_h_norm, 0,
                                       (__bridge void*)b_x_mid, 0, M);
        }
    }

    void forward_chunk(
        const int32_t* token_ids,
        uint32_t M,
        float* out_logits_last,
        float* out_logits_all,
        bf16_t* out_hidden_last,
        const int32_t* chunk_rope_3d, // [3, M] axis-major or nullptr
        const bf16_t* chunk_vision_embeds,
        size_t chunk_vision_elems,
        bf16_t* out_hidden_4stream,
        int32_t* out_argmax_last
    ) {
        const auto& cfg = loader.manifest().config;
        const uint32_t past_len = cur_seq_len;
        if (past_len + M > opts.max_seq_len) {
            throw std::runtime_error("Sequence length exceeds max_seq_len (" + std::to_string(opts.max_seq_len) + ")");
        }
        if (opts.use_trellis_kv) {
            const uint32_t need_pages = (past_len + M + kTrellisPageSize - 1u) / kTrellisPageSize;
            if (need_pages > host_page_table.size()) {
                throw std::runtime_error("Trellis-KV page table too small for sequence length " +
                                         std::to_string(past_len + M));
            }
        }

        ensure_idx_capacity(past_len + M);
        const uint32_t need_logits = out_logits_all ? M : ((out_logits_last || out_argmax_last) ? 1u : 0u);
        ensure_scratch(M, std::max(need_logits, 1u));

        // Copy token IDs and physical KV positions
        std::memcpy([b_tok_ids contents], token_ids, size_t(M) * 4);
        int32_t* kvp = static_cast<int32_t*>([b_kv_pos contents]);
        for (uint32_t m = 0; m < M; ++m) kvp[m] = static_cast<int32_t>(past_len + m);

        // Populate [3, M] axis-major 3D MRoPE positions whenever needed (3D input, rope_delta != 0, or Trellis-KV)
        const bool use_rope_3d = (chunk_rope_3d != nullptr) || (cur_rope_delta != 0) || opts.use_trellis_kv;
        if (use_rope_3d) {
            int32_t* r3d = static_cast<int32_t*>([b_rope_3d contents]);
            if (chunk_rope_3d) {
                std::memcpy(r3d, chunk_rope_3d, size_t(M) * 3 * sizeof(int32_t));
            } else {
                for (uint32_t m = 0; m < M; ++m) {
                    const int32_t p = static_cast<int32_t>(past_len + m) + cur_rope_delta;
                    r3d[m] = p;
                    r3d[M + m] = p;
                    r3d[2u * M + m] = p;
                }
            }
        }

        // Check whether this chunk contains <|image_pad|> tokens or uses CPU-only mmap embed.bin
        bool cpu_embed_with_vision = (embed_tokens.mtl_buffer_raw == nullptr);
        if (!cpu_embed_with_vision && chunk_vision_embeds && chunk_vision_elems >= 2048u) {
            for (uint32_t m = 0; m < M; ++m) {
                if (token_ids[m] == kImageTokenId) {
                    cpu_embed_with_vision = true;
                    break;
                }
            }
        }
        if (cpu_embed_with_vision) {
            const auto* emb_tbl = reinterpret_cast<const bf16_t*>(embed_tokens.data_cpu);
            auto* h_dst = static_cast<bf16_t*>([b_h_streams contents]);
            const uint32_t vocab = static_cast<uint32_t>(cfg.vocab_size);
            size_t vis_idx = 0;
            for (uint32_t m = 0; m < M; ++m) {
                const bf16_t* src = nullptr;
                const size_t vis_off = vis_idx * 2048u;
                if (chunk_vision_embeds && token_ids[m] == kImageTokenId &&
                    vis_off < chunk_vision_elems &&
                    (chunk_vision_elems - vis_off) >= 2048u) {
                    src = chunk_vision_embeds + vis_off;
                    ++vis_idx;
                } else {
                    const uint32_t tid = (token_ids[m] >= 0 && static_cast<uint32_t>(token_ids[m]) < vocab)
                                             ? static_cast<uint32_t>(token_ids[m])
                                             : 0u;
                    src = emb_tbl + size_t(tid) * 2048u;
                }
                bf16_t* row = h_dst + size_t(m) * 8192u;
                for (uint32_t s = 0; s < 4u; ++s) {
                    std::memcpy(row + size_t(s) * 2048u, src, 2048u * sizeof(bf16_t));
                }
            }
        }

        int32_t* ph = static_cast<int32_t*>([b_ple_hist contents]);
        ph[0] = ple_prev_tokens[0];
        ph[1] = ple_prev_tokens[1];
        std::memcpy(ph + 2, token_ids, size_t(M) * 4);
        if (M == 1) {
            ple_prev_tokens[0] = ple_prev_tokens[1];
            ple_prev_tokens[1] = token_ids[0];
        } else {
            ple_prev_tokens[0] = token_ids[M - 2];
            ple_prev_tokens[1] = token_ids[M - 1];
        }

        // Fast zero-copy CPU mmap PLE gather directly into shared b_ple_embed [M, 2048].
        const bool ple_cpu_path = ple.present && !loader.ple_gpu_mapped();
        if (ple_cpu_path) {
            gather_ple_cpu(ph, M, static_cast<bf16_t*>([b_ple_embed contents]));
        }

        PrefillScratchBuffers pf_sc{
            (__bridge void*)b_pf_w_bf16,
            (__bridge void*)b_pf_x_i8,
            (__bridge void*)b_pf_w_i8,
            (__bridge void*)b_pf_s_a,
            (__bridge void*)b_pf_s_w,
            (__bridge void*)b_pf_sum_a,
        };
        PleScratchBuffers ple_sc{
            (__bridge void*)b_ple_gval, 0,
            (__bridge void*)b_ple_gnorm, 0,
        };
        QsaScratchBuffers qsa_sc{};
        qsa_sc.q_buf = (__bridge void*)b_qsa_q;
        qsa_sc.gate_buf = (__bridge void*)b_qsa_gate;
        qsa_sc.q_idx_buf = (__bridge void*)b_qsa_qidx;
        qsa_sc.k_idx_raw_buf = (__bridge void*)b_qsa_kidx_raw;
        qsa_sc.topk_blocks = (__bridge void*)b_qsa_topk;
        qsa_sc.idx_scores = (M <= 8u) ? (__bridge void*)b_qsa_idx_scores : nullptr;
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

        QsaRopeConfig rope_cfg{};
        rope_cfg.rotary_dim = static_cast<uint32_t>(cfg.head_dim * cfg.partial_rotary_factor);
        rope_cfg.rope_theta = cfg.rope_theta;

        const uint32_t total_kv_len = past_len + M;
        const bool qsa_sparse = (total_kv_len / static_cast<uint32_t>(cfg.indexer_compress_ratio)) >
                                static_cast<uint32_t>(cfg.indexer_budget / cfg.indexer_compress_ratio);
        qsa_sc.compress_only = !qsa_sparse;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));

        @autoreleasepool {
            id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)ctx->mtl_queue_raw();
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc =
                [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            void* e_raw = (__bridge void*)enc;

            // 1. Embed tokens -> 4-stream hyper-connection [M, 8192] (unless already filled w/ vision)
            if (!cpu_embed_with_vision) {
                qd->encode_embed_tokens_to_hc4(e_raw, (__bridge void*)b_tok_ids, 0,
                                               embed_tokens, (__bridge void*)b_h_streams, 0, M);
                enc_barrier(enc);
            }

            // 2. 40 Transformer Layers
            const bool run_final_mixer =
                (out_logits_last || out_logits_all || out_hidden_last || out_argmax_last);
            bool h_norm_ready = false;
            for (int l = 0; l < cfg.num_hidden_layers; ++l) {
                const auto& lw = layers[static_cast<size_t>(l)];

                // Lossless BF16 PLE at layer 1
                if (ple.present && l == ple.layer_id) {
                    if (!ple_cpu_path) {
                        qd->encode_ple_ngram_gather(e_raw, (__bridge void*)b_ple_hist, 0,
                                                    ple.multipliers, ple.vocab_sizes, ple.offsets, ple.table,
                                                    (__bridge void*)b_ple_embed, 0, M);
                        enc_barrier(enc);
                    }
                    kd->encode_affine8_linear(e_raw, (__bridge void*)b_ple_embed, 0, ple.kv_proj,
                                              (__bridge void*)b_proj_big, 0, nullptr, 0,
                                              M, false, &pf_sc, opts.fast_i8_prefill);
                    enc_barrier(enc);
                    qd->encode_ple_gate_and_dilated_conv(
                        e_raw, (__bridge void*)b_proj_big, 0, (__bridge void*)b_h_streams, 0,
                        ple.norm_key, ple.norm_query, ple.norm_conv, ple.conv_w,
                        (__bridge void*)ple_conv_state, 0, ple_sc, M, 2048, 4, cfg.rms_norm_eps);
                    enc_barrier(enc);
                    h_norm_ready = false;
                }

                // Attn Hyper-Connection pre-block
                encode_hc_pre(enc, lw.attn_hc, true, M, cfg.rms_norm_eps, h_norm_ready);
                h_norm_ready = false;
                enc_barrier(enc);

                if (!lw.is_full_attn) {
                    // GDN Linear Attention: overlap in_proj_qkvz || in_proj_ab (disjoint outputs & scratch!)
                    const auto& st = gdn_states[static_cast<size_t>(lw.sub_idx)];
                    kd->encode_affine8_linear(e_raw, (__bridge void*)b_x_mid, 0, lw.gdn.in_proj_qkvz,
                                              (__bridge void*)b_proj_big, 0, nullptr, 0,
                                              M, false, &pf_sc, opts.fast_i8_prefill);
                    kd->encode_bf16_linear(e_raw, (__bridge void*)b_x_mid, 0, lw.gdn.in_proj_ab,
                                           (__bridge void*)b_gdn_ab, 0, nullptr, 0, M, false);
                    enc_barrier(enc);
                    kd->encode_gdn_core(e_raw, (__bridge void*)b_proj_big, 0, (__bridge void*)b_gdn_ab, 0,
                                        lw.gdn.conv_w, lw.gdn.a_log, lw.gdn.dt_bias, lw.gdn.norm_w,
                                        (__bridge void*)st.conv_state, 0, (__bridge void*)st.s_state, 0,
                                        (__bridge void*)b_gdn_qkv_conv, 0, (__bridge void*)b_gdn_core, 0,
                                        (__bridge void*)b_attn_out, 0, M, cfg.rms_norm_eps);
                    enc_barrier(enc);
                    kd->encode_affine8_linear(e_raw, (__bridge void*)b_attn_out, 0, lw.gdn.out_proj,
                                              (__bridge void*)b_blk_out, 0, nullptr, 0,
                                              M, false, &pf_sc, opts.fast_i8_prefill);
                } else {
                    // QSA Full / Sparse-Indexed Attention (Trellis-KV 4-bit L=12 or BF16 fallback)
                    const auto& qst = qsa_states[static_cast<size_t>(lw.sub_idx)];
                    void* r3d = use_rope_3d ? (__bridge void*)b_rope_3d : nullptr;

                    kd->encode_affine8_linear(e_raw, (__bridge void*)b_x_mid, 0, lw.qsa.qkv_idx_proj,
                                              (__bridge void*)b_proj_big, 0, nullptr, 0,
                                              M, false, &pf_sc, opts.fast_i8_prefill);
                    enc_barrier(enc);

                    if (opts.use_trellis_kv) {
                        const auto tmp_view = qst.view(b_qsa_k_tmp, b_qsa_v_tmp);
                        qd->encode_qsa_prep_qkv_rope(e_raw, (__bridge void*)b_proj_big, 0,
                                                     lw.qsa.q_norm, lw.qsa.k_norm, lw.qsa.q_idx_norm,
                                                     (__bridge void*)b_tmp_kv_pos, 0, r3d, 0,
                                                     tmp_view, qsa_sc, M, rope_cfg, cfg.rms_norm_eps);
                        enc_barrier(enc);
                        // Overlap Trellis-KV Viterbi store with QSA indexer compress (disjoint buffers!)
                        trellis_pool->encode_store(e_raw, static_cast<uint32_t>(lw.sub_idx),
                                                   (__bridge void*)b_qsa_k_tmp, 0,
                                                   (__bridge void*)b_qsa_v_tmp, 0,
                                                   (__bridge void*)b_page_table, 0,
                                                   (__bridge void*)b_kv_pos, 0, M);
                        qd->encode_qsa_indexer_compress_and_score(
                            e_raw, lw.qsa.k_idx_norm, r3d, 0, tmp_view, qsa_sc, M, past_len,
                            rope_cfg, cfg.rms_norm_eps,
                            static_cast<uint32_t>(cfg.indexer_n_heads),
                            static_cast<uint32_t>(cfg.indexer_head_dim),
                            static_cast<uint32_t>(cfg.indexer_compress_ratio),
                            static_cast<uint32_t>(cfg.indexer_budget),
                            /*force_two_pass_indexer=*/false,
                            /*append_tail_block=*/true);
                        enc_barrier(enc);

                        TrellisAttnParams tp{};
                        tp.layer = static_cast<uint32_t>(lw.sub_idx);
                        tp.M = M;
                        tp.kv_len = total_kv_len;
                        tp.num_q_heads = static_cast<uint32_t>(cfg.num_attention_heads);
                        tp.num_topk_blocks = qsa_sparse ? 513u : 0u;
                        tp.topk_stride = 513u;
                        tp.scale = attn_scale;
                        trellis_pool->encode_attention(
                            e_raw,
                            (__bridge void*)b_qsa_q, 0,
                            (__bridge void*)b_qsa_gate, 0,
                            (__bridge void*)b_page_table, 0,
                            (__bridge void*)b_kv_pos, 0,
                            qsa_sparse ? (__bridge void*)b_qsa_topk : nullptr, 0,
                            (__bridge void*)b_attn_out, 0,
                            tp);
                        enc_barrier(enc);
                    } else {
                        const auto qsa_view = qst.view();
                        qd->encode_qsa_prep_qkv_rope(e_raw, (__bridge void*)b_proj_big, 0,
                                                     lw.qsa.q_norm, lw.qsa.k_norm, lw.qsa.q_idx_norm,
                                                     (__bridge void*)b_kv_pos, 0, r3d, 0,
                                                     qsa_view, qsa_sc, M, rope_cfg, cfg.rms_norm_eps);
                        enc_barrier(enc);
                        qd->encode_qsa_indexer_compress_and_score(
                            e_raw, lw.qsa.k_idx_norm, r3d, 0, qsa_view, qsa_sc, M, past_len,
                            rope_cfg, cfg.rms_norm_eps);
                        enc_barrier(enc);
                        qd->encode_qsa_attn_bf16_gated(e_raw, (__bridge void*)b_kv_pos, 0,
                                                       qsa_view, qsa_sc, (__bridge void*)b_attn_out, 0,
                                                       M, total_kv_len, true);
                        enc_barrier(enc);
                    }

                    kd->encode_affine8_linear(e_raw, (__bridge void*)b_attn_out, 0, lw.qsa.o_proj,
                                              (__bridge void*)b_blk_out, 0, nullptr, 0,
                                              M, false, &pf_sc, opts.fast_i8_prefill);
                }

                // Attn HC residual inject fused with MLP HC RMSNorm
                enc_barrier(enc);
                kd->encode_hc_inject_and_rmsnorm(
                    e_raw,
                    (__bridge void*)b_h_streams, 0,
                    (__bridge void*)b_blk_out, 0,
                    (__bridge void*)b_hc_inj_w, 0,
                    lw.mlp_hc.hc_norm,
                    (__bridge void*)b_h_norm, 0,
                    M, cfg.rms_norm_eps);
                enc_barrier(enc);

                // MLP Hyper-Connection pre-block (b_h_norm already populated by fused inject+rmsnorm!)
                encode_hc_pre(enc, lw.mlp_hc, true, M, cfg.rms_norm_eps, /*skip_rmsnorm=*/true);
                enc_barrier(enc);

                // Concurrent Shared Expert || Routed MoE + shared_gate * shared_out -> b_blk_out
                kd->encode_moe_with_shared_concurrent(
                    e_raw, (__bridge void*)b_x_mid, 0,
                    lw.shared_gate_up, lw.shared_down,
                    (__bridge void*)b_sh_gu, 0,
                    (__bridge void*)b_sh_mid, 0,
                    (__bridge void*)b_sh_out, 0,
                    lw.moe_gate, lw.moe_shared_gate,
                    lw.moe_experts_gu, lw.moe_experts_dn,
                    (__bridge void*)b_blk_out, 0,
                    moe_sc, &pf_sc, opts.fast_i8_prefill,
                    M, 2048, 512, 256, 8);
                enc_barrier(enc);

                // MLP HC residual inject (fused with next Attn HC RMSNorm or final_mixer HC RMSNorm)
                if (l + 1 < cfg.num_hidden_layers) {
                    if (ple.present && (l + 1) == ple.layer_id) {
                        // CRITICAL: Layer 1 PLE modifies b_h_streams BEFORE Layer 1 Attn RMSNorm -> never fuse here!
                        kd->encode_hc_inject_residual(e_raw, (__bridge void*)b_h_streams, 0,
                                                      (__bridge void*)b_blk_out, 0,
                                                      (__bridge void*)b_hc_inj_w, 0, M);
                        enc_barrier(enc);
                        h_norm_ready = false;
                    } else {
                        kd->encode_hc_inject_and_rmsnorm(
                            e_raw,
                            (__bridge void*)b_h_streams, 0,
                            (__bridge void*)b_blk_out, 0,
                            (__bridge void*)b_hc_inj_w, 0,
                            layers[static_cast<size_t>(l + 1)].attn_hc.hc_norm,
                            (__bridge void*)b_h_norm, 0,
                            M, cfg.rms_norm_eps);
                        enc_barrier(enc);
                        h_norm_ready = true;
                    }
                } else if (run_final_mixer) {
                    kd->encode_hc_inject_and_rmsnorm(
                        e_raw,
                        (__bridge void*)b_h_streams, 0,
                        (__bridge void*)b_blk_out, 0,
                        (__bridge void*)b_hc_inj_w, 0,
                        final_mixer.hc_norm,
                        (__bridge void*)b_h_norm, 0,
                        M, cfg.rms_norm_eps);
                    enc_barrier(enc);
                    h_norm_ready = true;
                } else {
                    kd->encode_hc_inject_residual(e_raw, (__bridge void*)b_h_streams, 0,
                                                  (__bridge void*)b_blk_out, 0,
                                                  (__bridge void*)b_hc_inj_w, 0, M);
                    h_norm_ready = false;
                }
            }

            // 3. Final Hyper-Connection Mixer (4 streams -> [M, 2048] in b_x_mid)
            if (run_final_mixer) {
                encode_hc_pre(enc, final_mixer, false, M, cfg.rms_norm_eps, h_norm_ready);
                if (out_logits_all || out_logits_last || out_argmax_last) {
                    enc_barrier(enc);
                }
            }

            // 4. lm_head (only for requested token rows; m0 chunks are disjoint and run concurrently!)
            if (out_logits_all) {
                for (uint32_t m0 = 0; m0 < M; m0 += 32u) {
                    const uint32_t mc = std::min<uint32_t>(32u, M - m0);
                    const uint64_t x_off = uint64_t(m0) * 2048ull * 2ull;
                    const uint64_t y_off = uint64_t(m0) * uint64_t(cfg.vocab_size) * 4ull;
                    if (lm_head.entry->dtype == DType::BF16) {
                        kd->encode_bf16_linear(e_raw, (__bridge void*)b_x_mid, x_off, lm_head,
                                               nullptr, 0, (__bridge void*)b_logits_f32, y_off, mc, true);
                    } else {
                        kd->encode_affine8_linear(e_raw, (__bridge void*)b_x_mid, x_off, lm_head,
                                                  nullptr, 0, (__bridge void*)b_logits_f32, y_off,
                                                  mc, true, nullptr, false);
                    }
                }
            } else if (out_logits_last || out_argmax_last) {
                const uint64_t x_off = uint64_t(M - 1u) * 2048ull * 2ull;
                if (lm_head.entry->dtype == DType::BF16) {
                    kd->encode_bf16_linear(e_raw, (__bridge void*)b_x_mid, x_off, lm_head,
                                           nullptr, 0, (__bridge void*)b_logits_f32, 0, 1u, true);
                } else {
                    kd->encode_affine8_linear(e_raw, (__bridge void*)b_x_mid, x_off, lm_head,
                                              nullptr, 0, (__bridge void*)b_logits_f32, 0,
                                              1u, true, nullptr, false);
                }
            }

            // 5. Optional GPU argmax fast path (reads 4 bytes on CPU instead of scanning 248,320 floats)
            if (out_argmax_last) {
                enc_barrier(enc);
                const uint64_t last_logits_off = out_logits_all
                    ? (uint64_t(M - 1u) * uint64_t(cfg.vocab_size) * 4ull)
                    : 0ull;
                qd->encode_argmax_f32(e_raw,
                                      (__bridge void*)b_logits_f32, last_logits_off,
                                      (__bridge void*)b_argmax_ids, 0,
                                      nullptr, 0,
                                      1u, static_cast<uint32_t>(cfg.vocab_size));
            }

            [enc endEncoding];
            if (out_hidden_last) {
                id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                [blit copyFromBuffer:b_x_mid
                        sourceOffset:uint64_t(M - 1u) * 2048ull * sizeof(bf16_t)
                            toBuffer:b_hidden_last_stage
                   destinationOffset:0
                                size:2048ull * sizeof(bf16_t)];
                [blit endEncoding];
            }
            [cb commit];
            [cb waitUntilCompleted];
            if ([cb status] != MTLCommandBufferStatusCompleted) {
                NSError* err = [cb error];
                std::string msg = err ? [[err localizedDescription] UTF8String] : "command buffer failed";
                throw std::runtime_error("Qwen4Engine forward failed: " + msg);
            }
        }

        cur_seq_len = past_len + M;

        if (out_logits_all) {
            std::memcpy(out_logits_all, [b_logits_f32 contents], size_t(M) * size_t(cfg.vocab_size) * 4);
        }
        if (out_logits_last) {
            const float* src = static_cast<const float*>([b_logits_f32 contents]);
            const size_t off = out_logits_all ? (size_t(M - 1u) * size_t(cfg.vocab_size)) : 0;
            std::memcpy(out_logits_last, src + off, size_t(cfg.vocab_size) * 4);
        }
        if (out_argmax_last) {
            *out_argmax_last = *static_cast<const int32_t*>([b_argmax_ids contents]);
        }
        if (out_hidden_last) {
            std::memcpy(out_hidden_last, [b_hidden_last_stage contents], 2048u * sizeof(bf16_t));
        }
        if (out_hidden_4stream) {
            std::memcpy(out_hidden_4stream, [b_h_streams contents], size_t(M) * 8192u * sizeof(bf16_t));
        }
    }

    void forward_internal(
        const int32_t* token_ids,
        uint32_t M,
        float* out_logits_last,
        float* out_logits_all,
        bf16_t* out_hidden_last,
        const int32_t* rope_pos_3d,
        const bf16_t* vision_embeds,
        size_t vision_embeds_elems,
        bf16_t* out_hidden_4stream,
        int32_t* out_argmax_last
    ) {
        if (M == 0) return;
        const uint32_t chunk = std::max<uint32_t>(1u, opts.prefill_chunk);
        const size_t vocab = static_cast<size_t>(loader.manifest().config.vocab_size);
        std::vector<int32_t> chunk_r3d_buf;

        size_t vis_offset = 0;
        for (uint32_t pos = 0; pos < M; pos += chunk) {
            const uint32_t c = std::min<uint32_t>(chunk, M - pos);
            const bool is_last = (pos + c == M);
            float* chunk_last = is_last ? out_logits_last : nullptr;
            float* chunk_all = out_logits_all ? (out_logits_all + size_t(pos) * vocab) : nullptr;
            bf16_t* chunk_h = is_last ? out_hidden_last : nullptr;
            bf16_t* chunk_h4 = out_hidden_4stream ? (out_hidden_4stream + size_t(pos) * 8192u) : nullptr;
            int32_t* chunk_argmax = is_last ? out_argmax_last : nullptr;

            const int32_t* chunk_r3d = nullptr;
            if (rope_pos_3d) {
                if (pos == 0 && c == M) {
                    chunk_r3d = rope_pos_3d;
                } else {
                    chunk_r3d_buf.resize(size_t(c) * 3u);
                    std::memcpy(chunk_r3d_buf.data(),          rope_pos_3d + pos,          c * sizeof(int32_t));
                    std::memcpy(chunk_r3d_buf.data() + c,      rope_pos_3d + M + pos,      c * sizeof(int32_t));
                    std::memcpy(chunk_r3d_buf.data() + 2u * c, rope_pos_3d + 2u * M + pos, c * sizeof(int32_t));
                    chunk_r3d = chunk_r3d_buf.data();
                }
            }

            const size_t off_elems = vis_offset * 2048u;
            const bf16_t* chunk_vis = (vision_embeds && off_elems < vision_embeds_elems)
                                          ? (vision_embeds + off_elems)
                                          : nullptr;
            const size_t chunk_vis_elems = chunk_vis ? (vision_embeds_elems - off_elems) : 0u;
            forward_chunk(token_ids + pos, c, chunk_last, chunk_all, chunk_h,
                          chunk_r3d, chunk_vis, chunk_vis_elems, chunk_h4, chunk_argmax);

            if (vision_embeds) {
                for (uint32_t k = 0; k < c; ++k) {
                    if (token_ids[pos + k] == kImageTokenId) ++vis_offset;
                }
            }
        }
    }
};

Qwen4Engine::Qwen4Engine() : impl_(std::make_unique<Impl>()) {}
Qwen4Engine::~Qwen4Engine() = default;

void Qwen4Engine::init(const EngineOptions& opts) {
    impl_->opts = opts;
    impl_->ctx = std::make_unique<MetalContext>(opts.metallib_path);
    impl_->loader.load(*impl_->ctx, opts.model_dir, opts.load_ple, /*ple_gpu_nocopy=*/false);
    impl_->tokenizer.load(opts.model_dir);
    impl_->kd = std::make_unique<KernelDispatcher>(*impl_->ctx);
    impl_->qd = std::make_unique<QsaPleDispatcher>(*impl_->ctx);

    const auto& m = impl_->loader.manifest();
    const auto& cfg = m.config;

    impl_->embed_tokens = impl_->loader.get_tensor("model.language_model.embed_tokens.weight");
    impl_->lm_head = impl_->loader.get_tensor("lm_head.weight");
    impl_->final_mixer.hc_norm = impl_->loader.get_tensor("model.language_model.hyper_connection_mixer.hc_norm.weight");
    impl_->final_mixer.mix_down_inject = impl_->loader.get_tensor("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight");
    impl_->final_mixer.mix_up = impl_->loader.get_tensor("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight");

    // Bind PLE weights if loaded (CPU mmap or GPU NoCopy)
    if (opts.load_ple && impl_->loader.ple_cpu_mapped()) {
        const std::string pp = "model.language_model.layers." + std::to_string(cfg.ple_layer_id) + ".ple.";
        impl_->ple.present = true;
        impl_->ple.layer_id = cfg.ple_layer_id;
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

    // Bind all 40 layers
    impl_->layers.resize(static_cast<size_t>(cfg.num_hidden_layers));
    int gdn_cnt = 0, qsa_cnt = 0;
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        auto& lw = impl_->layers[static_cast<size_t>(l)];
        const std::string p = "model.language_model.layers." + std::to_string(l) + ".";
        lw.is_full_attn = (l < static_cast<int>(cfg.layer_types.size()) && cfg.layer_types[static_cast<size_t>(l)] == "full_attention");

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

    // Optional on-the-fly GPU quantization of all 81 HC weight pairs to AFFINE8_G64 for M<=8 decode.
    // Disabled by default to preserve 0 KL quality (HC matrices have heavy outliers); opt in via HM_ENABLE_HC_A8=1.
    const char* enable_hc_a8 = std::getenv("HM_ENABLE_HC_A8");
    if (enable_hc_a8 && enable_hc_a8[0] == '1') {
        impl_->build_hc_affine8_pool();
    }

    // Allocate persistent GDN, PLE conv, and QSA states
    id<MTLDevice> dev = (__bridge id<MTLDevice>)impl_->ctx->mtl_device_raw();
    impl_->ple_conv_state = alloc_shared(dev, 8192ull * 9 * 2);

    impl_->gdn_states.resize(static_cast<size_t>(gdn_cnt));
    for (auto& st : impl_->gdn_states) {
        st.conv_state = alloc_shared(dev, 8192ull * 3 * 2);
        st.s_state = alloc_shared(dev, 32ull * 128 * 128 * 4);
    }

    const uint32_t max_blocks = std::max<uint32_t>((opts.max_seq_len + 3u) / 4u, 64u);
    const uint32_t init_idx_blocks = std::min<uint32_t>(max_blocks, 8192u);
    impl_->idx_blocks_cap = init_idx_blocks;
    impl_->qsa_states.resize(static_cast<size_t>(qsa_cnt));
    for (auto& st : impl_->qsa_states) {
        if (!opts.use_trellis_kv) {
            st.k_cache = alloc_private(dev, uint64_t(opts.max_seq_len) * 2 * 256 * 2);
            st.v_cache = alloc_private(dev, uint64_t(opts.max_seq_len) * 2 * 256 * 2);
        }
        st.idx_k_comp = alloc_shared(dev, uint64_t(init_idx_blocks) * 128 * 2);
        st.idx_tail_k = alloc_shared(dev, 4 * 128 * 2);
        st.idx_tail_pos = alloc_shared(dev, 4 * 3 * 4);
    }

    // M3: Trellis-KV unified paged pool (10 trunk QSA layers, unified with HeavyMetalBatchEngine & L2 cache)
    if (opts.use_trellis_kv) {
        const uint32_t min_pages = (opts.max_seq_len + kTrellisPageSize - 1u) / kTrellisPageSize;
        const uint32_t pool_pages = (opts.kv_pool_pages > 0u)
                                        ? std::max(opts.kv_pool_pages, min_pages)
                                        : std::max(min_pages, 256u);
        TrellisKvPoolConfig tcfg;
        tcfg.num_layers = static_cast<uint32_t>(qsa_cnt);
        tcfg.max_pages = pool_pages;
        tcfg.num_kv_heads = static_cast<uint32_t>(cfg.num_key_value_heads);
        tcfg.page_size = kTrellisPageSize;
        tcfg.max_batch_tokens = 32;
        tcfg.max_splits = 64;
        impl_->trellis_pool = std::make_unique<TrellisKvPool>(*impl_->ctx, tcfg);
        impl_->kv_storage = std::make_unique<TrellisKvStorageAdapter>(impl_->trellis_pool.get());

        // M5: Optional 2-Tier Prefix Cache bound directly to TrellisKvStorageAdapter
        if (opts.enable_prefix_cache) {
            PrefixCacheConfig pcfg = opts.prefix_cache_cfg;
            pcfg.max_l1_pages = pool_pages;
            pcfg.kv_page_bytes = impl_->kv_storage->page_bytes();
            if (pcfg.namespace_fingerprint.empty()) {
                pcfg.namespace_fingerprint = compute_model_cache_fingerprint(
                    impl_->loader.manifest(), opts.fast_i8_prefill);
            }
            impl_->prefix_cache = std::make_unique<PrefixCache>(pcfg, impl_->kv_storage.get());
        }
    }

    if (opts.load_vision) {
        impl_->ensure_vision();
    }

    reset_state();
}

void Qwen4Engine::warmup() {
    reset_state();
    int32_t dummy = kEosTokenId;
    std::vector<float> logits(static_cast<size_t>(impl_->loader.manifest().config.vocab_size));
    forward(&dummy, 1u, logits.data());
    reset_state();
}

void Qwen4Engine::reset_state() {
    impl_->cur_seq_len = 0;
    impl_->cur_rope_delta = 0;
    impl_->ple_prev_tokens[0] = kEosTokenId;
    impl_->ple_prev_tokens[1] = kEosTokenId;
    std::memset([impl_->ple_conv_state contents], 0, [impl_->ple_conv_state length]);
    for (auto& st : impl_->gdn_states) {
        std::memset([st.conv_state contents], 0, [st.conv_state length]);
        std::memset([st.s_state contents], 0, [st.s_state length]);
    }
    for (auto& st : impl_->qsa_states) {
        std::memset([st.idx_tail_k contents], 0, [st.idx_tail_k length]);
        std::memset([st.idx_tail_pos contents], 0, [st.idx_tail_pos length]);
    }
    impl_->shrink_idx_if_oversized();
    if (impl_->opts.use_trellis_kv && impl_->trellis_pool) {
        const uint32_t n_pages = (impl_->opts.max_seq_len + kTrellisPageSize - 1u) / kTrellisPageSize;
        impl_->host_page_table.resize(n_pages);
        std::iota(impl_->host_page_table.begin(), impl_->host_page_table.end(), 0);
        impl_->sync_page_table_to_gpu();
    }
}

uint32_t Qwen4Engine::seq_len() const noexcept { return impl_->cur_seq_len; }
int32_t Qwen4Engine::rope_delta() const noexcept { return impl_->cur_rope_delta; }
void Qwen4Engine::set_rope_delta(int32_t delta) noexcept { impl_->cur_rope_delta = delta; }

void Qwen4Engine::rollback_seq_len(uint32_t new_seq_len) {
    if (new_seq_len > impl_->cur_seq_len) {
        throw std::invalid_argument("rollback_seq_len cannot increase seq_len");
    }
    impl_->cur_seq_len = new_seq_len;
}

void Qwen4Engine::set_page_table(const std::vector<int32_t>& pages) {
    impl_->host_page_table = pages;
    impl_->sync_page_table_to_gpu();
}

void Qwen4Engine::set_logical_page(uint32_t logical_page, int32_t phys_page_id) {
    if (logical_page >= impl_->host_page_table.size()) {
        impl_->host_page_table.resize(logical_page + 1u, -1);
    }
    impl_->host_page_table[logical_page] = phys_page_id;
    impl_->sync_page_table_to_gpu();
}

const std::vector<int32_t>& Qwen4Engine::page_table() const noexcept {
    return impl_->host_page_table;
}

void Qwen4Engine::sync_idx_k_from_pages(std::span<const uint32_t> phys_page_ids) {
    if (!impl_->kv_storage || phys_page_ids.empty()) return;
    impl_->ensure_idx_capacity(static_cast<uint32_t>(phys_page_ids.size()) * kKvPageTokens,
                               /*preserve_existing=*/false);
    const size_t chunk_bytes = impl_->kv_storage->idx_bytes_per_layer(); // 16 * 128 * 2 = 4096 B
    for (size_t lp = 0; lp < phys_page_ids.size(); ++lp) {
        const uint32_t pid = phys_page_ids[lp];
        for (size_t l = 0; l < impl_->qsa_states.size(); ++l) {
            auto* dst = static_cast<uint8_t*>([impl_->qsa_states[l].idx_k_comp contents]) + lp * chunk_bytes;
            const auto* src = impl_->kv_storage->idx_page_layer_ptr(pid, static_cast<uint32_t>(l));
            std::memcpy(dst, src, chunk_bytes);
        }
    }
}

void Qwen4Engine::save_idx_k_to_pages(uint32_t start_logical_page, std::span<const uint32_t> phys_page_ids) {
    if (!impl_->kv_storage || phys_page_ids.empty()) return;
    const size_t need_blocks = (size_t(start_logical_page) + phys_page_ids.size()) * 16u;
    if (need_blocks > impl_->idx_blocks_cap) {
        throw std::out_of_range("save_idx_k_to_pages logical page range exceeds idx_k_comp capacity");
    }
    const size_t chunk_bytes = impl_->kv_storage->idx_bytes_per_layer();
    for (size_t i = 0; i < phys_page_ids.size(); ++i) {
        const uint32_t lp = start_logical_page + static_cast<uint32_t>(i);
        const uint32_t pid = phys_page_ids[i];
        for (size_t l = 0; l < impl_->qsa_states.size(); ++l) {
            const auto* src = static_cast<const uint8_t*>([impl_->qsa_states[l].idx_k_comp contents]) + size_t(lp) * chunk_bytes;
            auto* dst = impl_->kv_storage->idx_page_layer_ptr(pid, static_cast<uint32_t>(l));
            std::memcpy(dst, src, chunk_bytes);
        }
    }
}

RecurrentStateSnapshot Qwen4Engine::capture_recurrent_state() const {
    const size_t ple_bytes = [impl_->ple_conv_state length];
    size_t total = sizeof(AnchorHeader) + ple_bytes;
    for (const auto& st : impl_->gdn_states) {
        total += [st.conv_state length] + [st.s_state length];
    }
    for (const auto& st : impl_->qsa_states) {
        total += [st.idx_tail_k length] + [st.idx_tail_pos length];
    }

    RecurrentStateSnapshot snap;
    snap.seq_len = impl_->cur_seq_len;
    snap.rope_delta = impl_->cur_rope_delta;
    snap.blob.resize(total);

    auto* p = snap.blob.data();
    AnchorHeader hdr{
        kAnchorMagic,
        kAnchorVersion,
        impl_->cur_seq_len,
        impl_->cur_rope_delta,
        impl_->ple_prev_tokens[0],
        impl_->ple_prev_tokens[1],
        static_cast<uint32_t>(impl_->gdn_states.size()),
        static_cast<uint32_t>(impl_->qsa_states.size()),
    };
    std::memcpy(p, &hdr, sizeof(hdr));
    p += sizeof(hdr);

    std::memcpy(p, [impl_->ple_conv_state contents], ple_bytes);
    p += ple_bytes;

    for (const auto& st : impl_->gdn_states) {
        const size_t cb = [st.conv_state length];
        const size_t sb = [st.s_state length];
        std::memcpy(p, [st.conv_state contents], cb); p += cb;
        std::memcpy(p, [st.s_state contents], sb);    p += sb;
    }
    for (const auto& st : impl_->qsa_states) {
        const size_t kb = [st.idx_tail_k length];
        const size_t pb = [st.idx_tail_pos length];
        std::memcpy(p, [st.idx_tail_k contents], kb);   p += kb;
        std::memcpy(p, [st.idx_tail_pos contents], pb); p += pb;
    }
    return snap;
}

void Qwen4Engine::restore_recurrent_state(const RecurrentStateSnapshot& snap) {
    restore_recurrent_state(std::span<const uint8_t>(snap.blob.data(), snap.blob.size()));
}

void Qwen4Engine::restore_recurrent_state(std::span<const uint8_t> blob) {
    if (blob.size() < sizeof(AnchorHeader)) {
        throw std::runtime_error("RecurrentStateSnapshot blob truncated");
    }
    AnchorHeader hdr{};
    std::memcpy(&hdr, blob.data(), sizeof(hdr));
    if (hdr.magic != kAnchorMagic || hdr.version != kAnchorVersion ||
        hdr.num_gdn != impl_->gdn_states.size() || hdr.num_qsa != impl_->qsa_states.size()) {
        throw std::runtime_error("RecurrentStateSnapshot header mismatch");
    }
    if (hdr.seq_len > impl_->opts.max_seq_len) {
        throw std::runtime_error("RecurrentStateSnapshot seq_len exceeds max_seq_len");
    }
    // Check the whole payload before the first copy so a bad snapshot changes nothing.
    size_t required = sizeof(AnchorHeader) + [impl_->ple_conv_state length];
    for (const auto& st : impl_->gdn_states) {
        required += [st.conv_state length] + [st.s_state length];
    }
    for (const auto& st : impl_->qsa_states) {
        required += [st.idx_tail_k length] + [st.idx_tail_pos length];
    }
    if (blob.size() < required) {
        throw std::runtime_error("RecurrentStateSnapshot payload truncated");
    }

    const uint8_t* p = blob.data() + sizeof(hdr);
    auto read_into = [&](void* dst, size_t n) {
        std::memcpy(dst, p, n);
        p += n;
    };

    read_into([impl_->ple_conv_state contents], [impl_->ple_conv_state length]);
    for (auto& st : impl_->gdn_states) {
        read_into([st.conv_state contents], [st.conv_state length]);
        read_into([st.s_state contents], [st.s_state length]);
    }
    for (auto& st : impl_->qsa_states) {
        read_into([st.idx_tail_k contents], [st.idx_tail_k length]);
        read_into([st.idx_tail_pos contents], [st.idx_tail_pos length]);
    }

    impl_->cur_seq_len = hdr.seq_len;
    impl_->cur_rope_delta = hdr.rope_delta;
    impl_->ple_prev_tokens[0] = hdr.ple_prev_0;
    impl_->ple_prev_tokens[1] = hdr.ple_prev_1;
}

PreparedMultimodalPrompt Qwen4Engine::prepare_multimodal(
    const std::vector<int32_t>& prompt_ids,
    const std::vector<std::vector<uint8_t>>& image_bytes_list
) {
    PreparedMultimodalPrompt out;
    if (image_bytes_list.empty()) {
        out.token_ids = prompt_ids;
        out.mrope = compute_mrope_positions(prompt_ids, {});
        return out;
    }

    VisionEncoder& ve = impl_->ensure_vision();
    std::vector<GridTHW> grids;
    std::vector<Hash256> img_hashes;
    grids.reserve(image_bytes_list.size());
    img_hashes.reserve(image_bytes_list.size());

    size_t total_vis_tokens = 0;
    std::vector<VisionEncodingResult> results;
    results.reserve(image_bytes_list.size());

    for (const auto& raw : image_bytes_list) {
        VisionEncodingResult res = ve.encode_image(raw);
        out.vision_encode_ms += res.encode_ms;
        if (res.cache_hit) ++out.vision_cache_hits;
        grids.push_back(res.grid);
        img_hashes.push_back(compute_image_hash(raw.data(), raw.size(),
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

    out.token_ids = expand_image_pad_tokens(prompt_ids, grids, 2, kImageTokenId);
    out.mrope = compute_mrope_positions(out.token_ids, grids);

    // Build VisionSpan descriptors for BLAKE3 image-aware PrefixCache keys
    size_t img_i = 0;
    for (size_t pos = 0; pos < out.token_ids.size(); ) {
        if (out.token_ids[pos] == kImageTokenId && img_i < results.size()) {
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

void Qwen4Engine::forward(
    const int32_t* token_ids,
    uint32_t M,
    float* out_logits_last,
    float* out_logits_all,
    bf16_t* out_hidden_last,
    const int32_t* rope_pos_3d,
    const bf16_t* vision_embeds,
    bf16_t* out_hidden_4stream
) {
    impl_->forward_internal(
        token_ids, M, out_logits_last, out_logits_all, out_hidden_last,
        rope_pos_3d, vision_embeds,
        vision_embeds ? std::numeric_limits<size_t>::max() : 0u,
        out_hidden_4stream, nullptr);
}

GenerateStats Qwen4Engine::generate(
    const std::vector<int32_t>& prompt_ids,
    const SamplingParams& params,
    std::vector<int32_t>& out_generated_ids,
    const std::function<void(int32_t, std::string_view)>& on_token
) {
    return generate_multimodal(prompt_ids, {}, params, out_generated_ids, on_token);
}

GenerateStats Qwen4Engine::generate_multimodal(
    const std::vector<int32_t>& prompt_ids,
    const std::vector<std::vector<uint8_t>>& image_bytes_list,
    const SamplingParams& params,
    std::vector<int32_t>& out_generated_ids,
    const std::function<void(int32_t, std::string_view)>& on_token
) {
    GenerateStats st;
    out_generated_ids.clear();
    if (prompt_ids.empty()) return st;

    PreparedMultimodalPrompt prep;
    const std::vector<int32_t>* ids_ptr = &prompt_ids;
    const bf16_t* vis_ptr = nullptr;
    std::vector<int32_t> rope_3d_flat;
    const int32_t* r3d_ptr = nullptr;
    std::span<const VisionSpan> vis_spans{};

    if (!image_bytes_list.empty()) {
        prep = prepare_multimodal(prompt_ids, image_bytes_list);
        st.vision_ms = prep.vision_encode_ms;
        ids_ptr = &prep.token_ids;
        vis_ptr = prep.vision_embeds.empty() ? nullptr : prep.vision_embeds.data();
        vis_spans = prep.vision_spans;
        const size_t S = prep.token_ids.size();
        rope_3d_flat.resize(S * 3u);
        std::memcpy(rope_3d_flat.data(),          prep.mrope.pos_t.data(), S * sizeof(int32_t));
        std::memcpy(rope_3d_flat.data() + S,      prep.mrope.pos_h.data(), S * sizeof(int32_t));
        std::memcpy(rope_3d_flat.data() + 2u * S, prep.mrope.pos_w.data(), S * sizeof(int32_t));
        r3d_ptr = rope_3d_flat.data();
    }

    const auto& ids = *ids_ptr;
    const uint32_t total_prompt = static_cast<uint32_t>(ids.size());
    st.prompt_tokens = total_prompt;
    if (total_prompt > impl_->opts.max_seq_len) {
        throw std::runtime_error("Prompt length exceeds max_seq_len (" +
                                 std::to_string(impl_->opts.max_seq_len) + ")");
    }

    const size_t vocab = static_cast<size_t>(impl_->loader.manifest().config.vocab_size);
    const bool use_gpu_argmax = (params.temperature <= 0.0f &&
                                 params.presence_penalty == 0.0f &&
                                 params.repetition_penalty == 1.0f);
    std::vector<float> logits;
    if (!use_gpu_argmax) {
        logits.resize(vocab);
    }
    Sampler sampler(params.seed);
    std::unordered_map<int32_t, int32_t> seen;

    auto is_stop = [&](int32_t tid) {
        return std::find(params.stop_token_ids.begin(), params.stop_token_ids.end(), tid) !=
               params.stop_token_ids.end();
    };

    // Optional M5 Prefix Cache lookup + RAII page release guard
    std::vector<uint32_t> held_cached_pages;
    std::vector<uint32_t> allocated_fresh_pages;
    struct PageGuard {
        PrefixCache* pc = nullptr;
        std::vector<uint32_t>* held = nullptr;
        std::vector<uint32_t>* fresh = nullptr;
        ~PageGuard() {
            if (!pc) return;
            if (held && !held->empty()) pc->release_pages(*held);
            if (fresh && !fresh->empty()) pc->free_uncommitted_pages(*fresh);
        }
    } guard{impl_->prefix_cache.get(), &held_cached_pages, &allocated_fresh_pages};

    uint32_t matched_tokens = 0;
    Hash256 parent_hash{};
    if (impl_->prefix_cache && impl_->opts.use_trellis_kv) {
        if (total_prompt > kKvPageTokens) {
            // Match prefix up to total_prompt - 1 so at least 1 token runs forward to produce logits
            const size_t searchable = total_prompt - 1u;
            auto match = impl_->prefix_cache->match_prefix(
                std::span<const int32_t>(ids.data(), searchable), vis_spans);
            st.prefix_restore_ms = match.restore_ms;

            if (match.matched_tokens > 0 && match.anchor_state) {
                bool restored = false;
                AnchorHeader hdr{};
                if (match.anchor_state->size() >= sizeof(hdr)) {
                    std::memcpy(&hdr, match.anchor_state->data(), sizeof(hdr));
                }
                // host_page_table still describes the previous request here and is rebuilt below,
                // so the restored pages are checked against the capacity of a full context.
                const size_t max_pages = (size_t(impl_->opts.max_seq_len) + kKvPageTokens - 1u) / kKvPageTokens;
                if (hdr.seq_len == match.matched_tokens &&
                    match.matched_tokens <= impl_->opts.max_seq_len &&
                    match.kv_page_ids.size() <= max_pages &&
                    size_t(match.matched_tokens) == match.kv_page_ids.size() * kKvPageTokens) {
                    try {
                        // Load the compressed QSA indexer keys of the matched pages, then the
                        // recurrent state. reset_state() below discards both if either fails.
                        sync_idx_k_from_pages(match.kv_page_ids);
                        restore_recurrent_state(*match.anchor_state);
                        restored = true;
                    } catch (const std::exception&) {
                        restored = false;
                    }
                }
                if (restored) {
                    matched_tokens = match.matched_tokens;
                    st.cached_prefix_tokens = matched_tokens;
                    held_cached_pages = std::move(match.kv_page_ids);
                    parent_hash = match.matched_page_hash;
                } else {
                    if (!match.kv_page_ids.empty()) {
                        impl_->prefix_cache->release_pages(match.kv_page_ids);
                    }
                    reset_state();
                }
            } else {
                if (!match.kv_page_ids.empty()) {
                    impl_->prefix_cache->release_pages(match.kv_page_ids);
                }
                reset_state();
            }
        } else {
            // Prompt <= 64 tokens: reset recurrent state cleanly and still allocate pages from PrefixCache
            // so we never overwrite cached L1 physical pages!
            reset_state();
        }

        // Allocate fresh physical pages for the uncached suffix + max_tokens generation (capped to max_seq_len)
        const uint32_t max_total_tokens = static_cast<uint32_t>(
            std::min<uint64_t>(uint64_t(total_prompt) + uint64_t(params.max_tokens),
                               uint64_t(impl_->opts.max_seq_len)));
        const uint32_t total_pages_needed = (max_total_tokens + kKvPageTokens - 1u) / kKvPageTokens;
        const uint32_t matched_pages = matched_tokens / kKvPageTokens;
        const uint32_t need_fresh = (total_pages_needed > matched_pages) ? (total_pages_needed - matched_pages) : 0u;
        allocated_fresh_pages = impl_->prefix_cache->allocate_pages(need_fresh);
        if (allocated_fresh_pages.size() < need_fresh) {
            throw std::runtime_error("PrefixCache out of L1 KV pages");
        }

        std::vector<int32_t> pt;
        pt.reserve(total_pages_needed);
        for (uint32_t p : held_cached_pages) pt.push_back(static_cast<int32_t>(p));
        for (uint32_t p : allocated_fresh_pages) pt.push_back(static_cast<int32_t>(p));
        set_page_table(pt);
    } else {
        // Non-prefix-cache path: always reset sequence/GDN/PLE/QSA state cleanly before generation
        reset_state();
    }

    auto run_prompt_slice = [&](uint32_t start, uint32_t len, float* logits_out, int32_t* argmax_out) {
        if (len == 0) return;
        const int32_t* slice_r3d = nullptr;
        std::vector<int32_t> slice_r3d_buf;
        if (r3d_ptr) {
            if (start == 0 && len == total_prompt) {
                slice_r3d = r3d_ptr;
            } else {
                slice_r3d_buf.resize(size_t(len) * 3u);
                std::memcpy(slice_r3d_buf.data(),            r3d_ptr + start,                     size_t(len) * sizeof(int32_t));
                std::memcpy(slice_r3d_buf.data() + len,      r3d_ptr + total_prompt + start,      size_t(len) * sizeof(int32_t));
                std::memcpy(slice_r3d_buf.data() + 2u * len, r3d_ptr + 2u * total_prompt + start, size_t(len) * sizeof(int32_t));
                slice_r3d = slice_r3d_buf.data();
            }
        }
        const bf16_t* slice_vis = nullptr;
        size_t slice_vis_elems = 0;
        if (vis_ptr) {
            size_t skipped_vis = 0;
            for (uint32_t i = 0; i < start; ++i) {
                if (ids[i] == kImageTokenId) ++skipped_vis;
            }
            const size_t skipped_elems = skipped_vis * 2048u;
            if (skipped_elems < prep.vision_embeds.size()) {
                slice_vis = vis_ptr + skipped_elems;
                slice_vis_elems = prep.vision_embeds.size() - skipped_elems;
            }
        }
        impl_->forward_internal(ids.data() + start, len,
                                logits_out, nullptr, nullptr,
                                slice_r3d, slice_vis, slice_vis_elems,
                                nullptr, argmax_out);
    };

    // Prefill uncached suffix [matched_tokens .. total_prompt - 1].
    // When PrefixCache is active and there are new full 64-token pages, split prefill at the exact last
    // 64-token boundary (full_prompt_pages * 64) so the GDN recurrent anchor is ALWAYS captured & saved!
    const uint32_t full_prompt_pages = total_prompt / kKvPageTokens;
    const uint32_t matched_pages = matched_tokens / kKvPageTokens;
    const uint32_t anchor_boundary = full_prompt_pages * kKvPageTokens;
    const bool split_for_anchor = (impl_->prefix_cache && impl_->opts.use_trellis_kv &&
                                   total_prompt >= kKvPageTokens &&
                                   matched_tokens < anchor_boundary);

    int32_t next_tok = 0;
    const bool need_first_tok = (params.max_tokens > 0);
    float* final_logits_ptr = (need_first_tok && !use_gpu_argmax) ? logits.data() : nullptr;
    int32_t* final_argmax_ptr = (need_first_tok && use_gpu_argmax) ? &next_tok : nullptr;
    double prefill_ms = 0.0;

    if (split_for_anchor) {
        const bool has_tail = (anchor_boundary < total_prompt);
        const auto ta0 = std::chrono::steady_clock::now();
        run_prompt_slice(matched_tokens,
                         anchor_boundary - matched_tokens,
                         has_tail ? nullptr : final_logits_ptr,
                         has_tail ? nullptr : final_argmax_ptr);
        const auto ta1 = std::chrono::steady_clock::now();
        prefill_ms += std::chrono::duration<double, std::milli>(ta1 - ta0).count();

        if (!has_tail && !image_bytes_list.empty()) {
            set_rope_delta(prep.mrope.rope_delta);
        }

        // Commit newly populated full 64-token prompt pages + GDN anchor to PrefixCache (L1 + async L2 NVMe)
        const uint32_t n_new = full_prompt_pages - matched_pages;
        std::vector<uint32_t> new_pids(allocated_fresh_pages.begin(),
                                       allocated_fresh_pages.begin() + static_cast<ptrdiff_t>(n_new));
        save_idx_k_to_pages(matched_pages, new_pids);

        auto cres = impl_->prefix_cache->commit_pages(
            parent_hash,
            matched_tokens,
            std::span<const int32_t>(ids.data() + matched_tokens, size_t(n_new) * kKvPageTokens),
            new_pids,
            vis_spans,
            /*keep_ref=*/true,
            /*pin=*/false,
            /*verify_duplicates=*/true);

        // On conflict keep the private allocations through decode and let
        // the normal cleanup release them. No mixed KV/GDN state is saved.
        if (!cres.payload_conflict) {
            for (uint32_t i = 0; i < n_new; ++i) {
                held_cached_pages.push_back(cres.page_ids[i]);
                impl_->host_page_table[matched_pages + i] = static_cast<int32_t>(cres.page_ids[i]);
            }
            impl_->sync_page_table_to_gpu();
            allocated_fresh_pages.erase(allocated_fresh_pages.begin(),
                                        allocated_fresh_pages.begin() + static_cast<ptrdiff_t>(n_new));
            auto snap = capture_recurrent_state();
            impl_->prefix_cache->save_anchor(cres.last_page_hash, anchor_boundary, std::move(snap.blob));
        }

        if (has_tail) {
            const auto tb0 = std::chrono::steady_clock::now();
            run_prompt_slice(anchor_boundary,
                             total_prompt - anchor_boundary,
                             final_logits_ptr,
                             final_argmax_ptr);
            const auto tb1 = std::chrono::steady_clock::now();
            prefill_ms += std::chrono::duration<double, std::milli>(tb1 - tb0).count();
            if (!image_bytes_list.empty()) {
                set_rope_delta(prep.mrope.rope_delta);
            }
        }
    } else {
        const auto t0 = std::chrono::steady_clock::now();
        run_prompt_slice(matched_tokens,
                         total_prompt - matched_tokens,
                         final_logits_ptr,
                         final_argmax_ptr);
        const auto t1 = std::chrono::steady_clock::now();
        prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        if (!image_bytes_list.empty()) {
            set_rope_delta(prep.mrope.rope_delta);
        }
    }
    st.prefill_ms = prefill_ms;

    if (params.max_tokens > 0) {
        if (!use_gpu_argmax) {
            next_tok = sampler.sample(logits.data(), vocab, params, &seen);
        }
        const auto td0 = std::chrono::steady_clock::now();
        for (uint32_t step = 0; step < params.max_tokens; ++step) {
            if (is_stop(next_tok)) break;
            out_generated_ids.push_back(next_tok);
            if (!use_gpu_argmax) seen[next_tok]++;
            if (on_token) on_token(next_tok, impl_->tokenizer.token_bytes(next_tok));
            if (step + 1 >= params.max_tokens || impl_->cur_seq_len >= impl_->opts.max_seq_len) break;
            const int32_t tok_in = next_tok;
            if (use_gpu_argmax) {
                impl_->forward_chunk(&tok_in, 1u, nullptr, nullptr, nullptr,
                                     nullptr, nullptr, 0u, nullptr, &next_tok);
            } else {
                forward(&tok_in, 1u, logits.data());
                next_tok = sampler.sample(logits.data(), vocab, params, &seen);
            }
        }
        const auto td1 = std::chrono::steady_clock::now();
        st.generated_tokens = static_cast<uint32_t>(out_generated_ids.size());
        st.decode_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
    }
    return st;
}

const EngineOptions& Qwen4Engine::options() const noexcept { return impl_->opts; }
const Qwen4Tokenizer& Qwen4Engine::tokenizer() const noexcept { return impl_->tokenizer; }
const HmqManifest& Qwen4Engine::manifest() const noexcept { return impl_->loader.manifest(); }
const MetalContext& Qwen4Engine::metal_context() const noexcept { return *impl_->ctx; }
const HmqModelLoader& Qwen4Engine::loader() const noexcept { return impl_->loader; }
KernelDispatcher& Qwen4Engine::kernel_dispatcher() noexcept { return *impl_->kd; }
QsaPleDispatcher& Qwen4Engine::qsa_ple_dispatcher() noexcept { return *impl_->qd; }
TrellisKvPool* Qwen4Engine::trellis_pool() noexcept { return impl_->trellis_pool.get(); }
const TrellisKvPool* Qwen4Engine::trellis_pool() const noexcept { return impl_->trellis_pool.get(); }
KvPageStorageAdapter* Qwen4Engine::kv_storage_adapter() noexcept { return impl_->kv_storage.get(); }
PrefixCache* Qwen4Engine::prefix_cache() noexcept { return impl_->prefix_cache.get(); }
VisionEncoder& Qwen4Engine::vision_encoder() { return impl_->ensure_vision(); }

} // namespace hm
