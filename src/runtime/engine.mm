#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "hm/engine.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace hm {
namespace {

constexpr int32_t kImageTokenId = 248056;
constexpr int32_t kEosTokenId = 248044;
constexpr uint32_t kRecurrentSnapMagic = 0x53524D48u; // "HMRS"
constexpr uint32_t kRecurrentSnapVersion = 1u;

struct RecurrentSnapHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t seq_len;
    int32_t rope_delta;
    int32_t ple_prev_0;
    int32_t ple_prev_1;
    uint32_t num_gdn;
    uint32_t num_qsa;
};
static_assert(sizeof(RecurrentSnapHeader) == 32);

id<MTLBuffer> alloc_shared(id<MTLDevice> dev, size_t nbytes) {
    id<MTLBuffer> b = [dev newBufferWithLength:std::max<size_t>(nbytes, 64)
                                       options:MTLResourceStorageModeShared];
    if (!b) throw std::runtime_error("Metal buffer allocation failed (" + std::to_string(nbytes) + " bytes)");
    return b;
}

// Unified-memory KvPageStorageAdapter bridging TrellisKvPool + paged QSA indexer keys to PrefixCache.
// Each 64-token page persists:
//   - All `num_layers` (11: 10 trunk + 1 MTP) Trellis-KV K+V blocks (33,792 B/layer = 371,712 B)
//   - All `num_layers` compressed QSA indexer keys (16 blocks x 128 dims x 2 B = 4,096 B/layer = 45,056 B)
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
          idx_k_pool_(size_t(max_pages_) * idx_bytes_all_layers_, 0u) {}

    size_t page_bytes() const noexcept { return total_page_bytes_; }
    size_t idx_bytes_per_layer() const noexcept { return idx_bytes_per_layer_; }

    uint8_t* idx_page_layer_ptr(uint32_t page_id, uint32_t layer) noexcept {
        return idx_k_pool_.data() + size_t(page_id) * idx_bytes_all_layers_ + size_t(layer) * idx_bytes_per_layer_;
    }

    const uint8_t* idx_page_layer_ptr(uint32_t page_id, uint32_t layer) const noexcept {
        return idx_k_pool_.data() + size_t(page_id) * idx_bytes_all_layers_ + size_t(layer) * idx_bytes_per_layer_;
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
                    idx_k_pool_.data() + size_t(page_id) * idx_bytes_all_layers_,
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
        std::memcpy(idx_k_pool_.data() + size_t(page_id) * idx_bytes_all_layers_,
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
    std::vector<uint8_t> idx_k_pool_;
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

    // Paged Trellis-KV active page table (logical_page -> physical TrellisKvPool page_id)
    std::vector<int32_t> host_page_table;
    id<MTLBuffer> b_page_table = nil;
    uint32_t page_table_cap = 0;

    // Reusable activation & scratch buffers sized for max_m = prefill_chunk
    uint32_t scratch_max_m = 0;
    id<MTLBuffer> b_tok_ids = nil;
    id<MTLBuffer> b_kv_pos = nil;
    id<MTLBuffer> b_tmp_kv_pos = nil;    // [0, 1, ..., M-1] for Trellis-KV temp K/V prep
    id<MTLBuffer> b_rope_3d = nil;       // [3, M] axis-major int32
    id<MTLBuffer> b_ple_hist = nil;
    id<MTLBuffer> b_h_streams = nil;     // [M, 8192] bf16
    id<MTLBuffer> b_h_norm = nil;        // [M, 8192] bf16
    id<MTLBuffer> b_hc_di = nil;         // [M, 260] bf16
    id<MTLBuffer> b_hc_down_act = nil;   // [M, 256] bf16
    id<MTLBuffer> b_hc_inj_w = nil;      // [M, 4] float
    id<MTLBuffer> b_hc_up = nil;         // [M, 8192] bf16
    id<MTLBuffer> b_x_mid = nil;         // [M, 2048] bf16
    id<MTLBuffer> b_blk_out = nil;       // [M, 2048] bf16
    id<MTLBuffer> b_attn_out = nil;      // [M, 4096] bf16
    id<MTLBuffer> b_proj_big = nil;      // [M, 12288] bf16
    id<MTLBuffer> b_gdn_ab = nil;        // [M, 64] bf16
    id<MTLBuffer> b_gdn_qkv_conv = nil;  // [M, 8192] bf16
    id<MTLBuffer> b_gdn_core = nil;      // [M, 4096] bf16
    id<MTLBuffer> b_ple_embed = nil;     // [M, 2048] bf16
    id<MTLBuffer> b_ple_gval = nil;      // [M, 8192] bf16
    id<MTLBuffer> b_ple_gnorm = nil;     // [M, 8192] bf16
    id<MTLBuffer> b_sh_gu = nil;         // [M, 1024] bf16
    id<MTLBuffer> b_sh_mid = nil;        // [M, 512] bf16
    id<MTLBuffer> b_sh_out = nil;        // [M, 2048] bf16
    id<MTLBuffer> b_logits_f32 = nil;    // [logits_cap, vocab_size] float
    uint32_t logits_cap = 0;

    // QSA scratch
    id<MTLBuffer> b_qsa_q = nil;
    id<MTLBuffer> b_qsa_gate = nil;
    id<MTLBuffer> b_qsa_k_tmp = nil;     // [M, 2, 256] bf16 (Trellis-KV temp K before Viterbi store)
    id<MTLBuffer> b_qsa_v_tmp = nil;     // [M, 2, 256] bf16 (Trellis-KV temp V before Viterbi store)
    id<MTLBuffer> b_qsa_qidx = nil;
    id<MTLBuffer> b_qsa_kidx_raw = nil;
    id<MTLBuffer> b_qsa_topk = nil;      // [M, 513] int32 (512 top-k + 1 unfinished tail slot)
    id<MTLBuffer> b_qsa_idx_scores = nil;// [8, max_blocks] float for 2-pass long-ctx indexer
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

    VisionEncoder& ensure_vision() {
        if (!vision_encoder) {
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
            b_h_norm = alloc_shared(dev, size_t(cap) * 8192 * 2);
            b_hc_di = alloc_shared(dev, size_t(cap) * 260 * 2);
            b_hc_down_act = alloc_shared(dev, size_t(cap) * 256 * 2);
            b_hc_inj_w = alloc_shared(dev, size_t(cap) * 4 * 4);
            b_hc_up = alloc_shared(dev, size_t(cap) * 8192 * 2);
            b_x_mid = alloc_shared(dev, size_t(cap) * 2048 * 2);
            b_blk_out = alloc_shared(dev, size_t(cap) * 2048 * 2);
            b_attn_out = alloc_shared(dev, size_t(cap) * 4096 * 2);
            b_proj_big = alloc_shared(dev, size_t(cap) * 12288 * 2);
            b_gdn_ab = alloc_shared(dev, size_t(cap) * 64 * 2);
            b_gdn_qkv_conv = alloc_shared(dev, size_t(cap) * 8192 * 2);
            b_gdn_core = alloc_shared(dev, size_t(cap) * 4096 * 2);
            b_ple_embed = alloc_shared(dev, size_t(cap) * 2048 * 2);
            b_ple_gval = alloc_shared(dev, size_t(cap) * 8192 * 2);
            b_ple_gnorm = alloc_shared(dev, size_t(cap) * 8192 * 2);
            b_sh_gu = alloc_shared(dev, size_t(cap) * 1024 * 2);
            b_sh_mid = alloc_shared(dev, size_t(cap) * 512 * 2);
            b_sh_out = alloc_shared(dev, size_t(cap) * 2048 * 2);

            b_qsa_q = alloc_shared(dev, size_t(cap) * 4096 * 2);
            b_qsa_gate = alloc_shared(dev, size_t(cap) * 4096 * 2);
            b_qsa_k_tmp = alloc_shared(dev, size_t(cap) * 2 * 256 * 2);
            b_qsa_v_tmp = alloc_shared(dev, size_t(cap) * 2 * 256 * 2);
            b_qsa_qidx = alloc_shared(dev, size_t(cap) * 512 * 2);
            b_qsa_kidx_raw = alloc_shared(dev, size_t(cap) * 128 * 2);
            b_qsa_topk = alloc_shared(dev, size_t(cap) * 513 * 4);
            const uint32_t max_blocks = (opts.max_seq_len + 3u) / 4u;
            b_qsa_idx_scores = alloc_shared(dev, 8ull * std::max<uint32_t>(max_blocks, 64u) * 4);
            b_qsa_splitk_o = alloc_shared(dev, 16ull * std::min<uint32_t>(cap, 8) * 16 * 256 * 4);
            b_qsa_splitk_ml = alloc_shared(dev, 16ull * std::min<uint32_t>(cap, 8) * 16 * 2 * 4);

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

            b_pf_w_bf16 = alloc_shared(dev, 12288ull * 2048 * 2);
            b_pf_x_i8 = alloc_shared(dev, size_t(cap) * 4096);
            b_pf_w_i8 = alloc_shared(dev, 12288ull * 2048);
            b_pf_s_a = alloc_shared(dev, size_t(cap) * 4);
            b_pf_s_w = alloc_shared(dev, 12288ull * 4);
        }
        if (need_logits_rows > logits_cap) {
            logits_cap = need_logits_rows;
            b_logits_f32 = alloc_shared(dev, size_t(logits_cap) * size_t(cfg.vocab_size) * 4);
        }
    }

    void encode_hc_pre(
        id<MTLComputeCommandEncoder> enc,
        const HcWeights& hc,
        bool has_inject,
        uint32_t M,
        float eps
    ) {
        void* e = (__bridge void*)enc;
        kd->encode_rmsnorm(e, (__bridge void*)b_h_streams, 0, hc.hc_norm,
                           (__bridge void*)b_h_norm, 0, M, 8192, 2048, eps, true);
        kd->encode_bf16_linear(e, (__bridge void*)b_h_norm, 0, hc.mix_down_inject,
                               (__bridge void*)b_hc_di, 0, nullptr, 0, M, false);
        kd->encode_hc_post_down_inject(e, (__bridge void*)b_hc_di, 0,
                                       (__bridge void*)b_hc_down_act, 0,
                                       has_inject ? (__bridge void*)b_hc_inj_w : nullptr, 0,
                                       M, has_inject);
        kd->encode_bf16_linear(e, (__bridge void*)b_hc_down_act, 0, hc.mix_up,
                               (__bridge void*)b_hc_up, 0, nullptr, 0, M, false);
        kd->encode_hc_mix_streams(e, (__bridge void*)b_hc_up, 0,
                                  (__bridge void*)b_h_norm, 0,
                                  (__bridge void*)b_x_mid, 0, M);
    }

    void forward_chunk(
        const int32_t* token_ids,
        uint32_t M,
        float* out_logits_last,
        float* out_logits_all,
        bf16_t* out_hidden_last,
        const int32_t* chunk_rope_3d, // [3, M] axis-major or nullptr
        const bf16_t* chunk_vision_embeds,
        bf16_t* out_hidden_4stream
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

        const uint32_t need_logits = out_logits_all ? M : (out_logits_last ? 1u : 0u);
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

        // Check whether this chunk contains <|image_pad|> tokens with vision embeddings to inject
        bool cpu_embed_with_vision = false;
        if (chunk_vision_embeds) {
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
                if (token_ids[m] == kImageTokenId) {
                    src = chunk_vision_embeds + vis_idx * 2048u;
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
            const auto* mult = reinterpret_cast<const int64_t*>(ple.multipliers.data_cpu);
            const auto* vsizes = reinterpret_cast<const int64_t*>(ple.vocab_sizes.data_cpu);
            const auto* offs = reinterpret_cast<const int64_t*>(ple.offsets.data_cpu);
            const auto* ple_tbl = reinterpret_cast<const bf16_t*>(ple.table.data_cpu);
            auto* out_ple = static_cast<bf16_t*>([b_ple_embed contents]);
            for (uint32_t m = 0; m < M; ++m) {
                const uint32_t p = 2u + m;
                bf16_t* dst_row = out_ple + size_t(m) * 2048u;
                for (uint32_t h = 0; h < 16u; ++h) {
                    const uint32_t ngram = 2u + (h >> 3u);
                    int64_t mixed = int64_t(ph[p]) * mult[0];
                    bool hit_eos = false;
                    for (uint32_t pos = 1u; pos < ngram; ++pos) {
                        const int32_t prev_tok = ph[p - pos];
                        if (prev_tok == kEosTokenId) hit_eos = true;
                        const int64_t shifted = int64_t(hit_eos ? kEosTokenId : prev_tok);
                        mixed ^= (shifted * mult[pos]);
                    }
                    const int64_t vs = vsizes[h];
                    int64_t rem = mixed % vs;
                    if (rem < 0) rem += vs;
                    const uint64_t row_idx = static_cast<uint64_t>(rem + offs[h]);
                    std::memcpy(dst_row + size_t(h) * 128u,
                                ple_tbl + row_idx * 128ull,
                                128u * sizeof(bf16_t));
                }
            }
        }

        PrefillScratchBuffers pf_sc{
            (__bridge void*)b_pf_w_bf16,
            (__bridge void*)b_pf_x_i8,
            (__bridge void*)b_pf_w_i8,
            (__bridge void*)b_pf_s_a,
            (__bridge void*)b_pf_s_w,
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
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));

        @autoreleasepool {
            id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)ctx->mtl_queue_raw();
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            void* e_raw = (__bridge void*)enc;

            // 1. Embed tokens -> 4-stream hyper-connection [M, 8192] (unless already filled w/ vision)
            if (!cpu_embed_with_vision) {
                qd->encode_embed_tokens_to_hc4(e_raw, (__bridge void*)b_tok_ids, 0,
                                               embed_tokens, (__bridge void*)b_h_streams, 0, M);
            }

            // 2. 40 Transformer Layers
            for (int l = 0; l < cfg.num_hidden_layers; ++l) {
                const auto& lw = layers[static_cast<size_t>(l)];

                // Lossless BF16 PLE at layer 1
                if (ple.present && l == ple.layer_id) {
                    if (!ple_cpu_path) {
                        qd->encode_ple_ngram_gather(e_raw, (__bridge void*)b_ple_hist, 0,
                                                    ple.multipliers, ple.vocab_sizes, ple.offsets, ple.table,
                                                    (__bridge void*)b_ple_embed, 0, M);
                    }
                    kd->encode_affine8_linear(e_raw, (__bridge void*)b_ple_embed, 0, ple.kv_proj,
                                              (__bridge void*)b_proj_big, 0, nullptr, 0,
                                              M, false, &pf_sc, opts.fast_i8_prefill);
                    qd->encode_ple_gate_and_dilated_conv(
                        e_raw, (__bridge void*)b_proj_big, 0, (__bridge void*)b_h_streams, 0,
                        ple.norm_key, ple.norm_query, ple.norm_conv, ple.conv_w,
                        (__bridge void*)ple_conv_state, 0, ple_sc, M, 2048, 4, cfg.rms_norm_eps);
                }

                // Attn Hyper-Connection pre-block
                encode_hc_pre(enc, lw.attn_hc, true, M, cfg.rms_norm_eps);

                if (!lw.is_full_attn) {
                    // GDN Linear Attention
                    const auto& st = gdn_states[static_cast<size_t>(lw.sub_idx)];
                    kd->encode_affine8_linear(e_raw, (__bridge void*)b_x_mid, 0, lw.gdn.in_proj_qkvz,
                                              (__bridge void*)b_proj_big, 0, nullptr, 0,
                                              M, false, &pf_sc, opts.fast_i8_prefill);
                    kd->encode_bf16_linear(e_raw, (__bridge void*)b_x_mid, 0, lw.gdn.in_proj_ab,
                                           (__bridge void*)b_gdn_ab, 0, nullptr, 0, M, false);
                    kd->encode_gdn_core(e_raw, (__bridge void*)b_proj_big, 0, (__bridge void*)b_gdn_ab, 0,
                                        lw.gdn.conv_w, lw.gdn.a_log, lw.gdn.dt_bias, lw.gdn.norm_w,
                                        (__bridge void*)st.conv_state, 0, (__bridge void*)st.s_state, 0,
                                        (__bridge void*)b_gdn_qkv_conv, 0, (__bridge void*)b_gdn_core, 0,
                                        (__bridge void*)b_attn_out, 0, M, cfg.rms_norm_eps);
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

                    if (opts.use_trellis_kv) {
                        const auto tmp_view = qst.view(b_qsa_k_tmp, b_qsa_v_tmp);
                        qd->encode_qsa_prep_qkv_rope(e_raw, (__bridge void*)b_proj_big, 0,
                                                     lw.qsa.q_norm, lw.qsa.k_norm, lw.qsa.q_idx_norm,
                                                     (__bridge void*)b_tmp_kv_pos, 0, r3d, 0,
                                                     tmp_view, qsa_sc, M, rope_cfg, cfg.rms_norm_eps);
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
                    } else {
                        const auto qsa_view = qst.view();
                        qd->encode_qsa_prep_qkv_rope(e_raw, (__bridge void*)b_proj_big, 0,
                                                     lw.qsa.q_norm, lw.qsa.k_norm, lw.qsa.q_idx_norm,
                                                     (__bridge void*)b_kv_pos, 0, r3d, 0,
                                                     qsa_view, qsa_sc, M, rope_cfg, cfg.rms_norm_eps);
                        qd->encode_qsa_indexer_compress_and_score(
                            e_raw, lw.qsa.k_idx_norm, r3d, 0, qsa_view, qsa_sc, M, past_len,
                            rope_cfg, cfg.rms_norm_eps);
                        qd->encode_qsa_attn_bf16_gated(e_raw, (__bridge void*)b_kv_pos, 0,
                                                       qsa_view, qsa_sc, (__bridge void*)b_attn_out, 0,
                                                       M, total_kv_len, true);
                    }

                    kd->encode_affine8_linear(e_raw, (__bridge void*)b_attn_out, 0, lw.qsa.o_proj,
                                              (__bridge void*)b_blk_out, 0, nullptr, 0,
                                              M, false, &pf_sc, opts.fast_i8_prefill);
                }

                // Attn HC residual inject
                kd->encode_hc_inject_residual(e_raw, (__bridge void*)b_h_streams, 0,
                                              (__bridge void*)b_blk_out, 0,
                                              (__bridge void*)b_hc_inj_w, 0, M);

                // MLP Hyper-Connection pre-block
                encode_hc_pre(enc, lw.mlp_hc, true, M, cfg.rms_norm_eps);

                // Shared Expert: gate_up [1024, 2048] -> SwiGLU -> down [2048, 512]
                kd->encode_affine8_linear(e_raw, (__bridge void*)b_x_mid, 0, lw.shared_gate_up,
                                          (__bridge void*)b_sh_gu, 0, nullptr, 0,
                                          M, false, &pf_sc, opts.fast_i8_prefill);
                kd->encode_swiglu_split(e_raw, (__bridge void*)b_sh_gu, 0,
                                        (__bridge void*)b_sh_mid, 0, M, 512);
                kd->encode_affine8_linear(e_raw, (__bridge void*)b_sh_mid, 0, lw.shared_down,
                                          (__bridge void*)b_sh_out, 0, nullptr, 0,
                                          M, false, &pf_sc, opts.fast_i8_prefill);

                // Routed MoE + shared_gate * shared_out -> b_blk_out
                kd->encode_moe_block(e_raw, (__bridge void*)b_x_mid, 0,
                                     lw.moe_gate, lw.moe_shared_gate,
                                     lw.moe_experts_gu, lw.moe_experts_dn,
                                     (__bridge void*)b_sh_out, 0,
                                     (__bridge void*)b_blk_out, 0,
                                     moe_sc, M, 2048, 512, 256, 8);

                // MLP HC residual inject
                kd->encode_hc_inject_residual(e_raw, (__bridge void*)b_h_streams, 0,
                                              (__bridge void*)b_blk_out, 0,
                                              (__bridge void*)b_hc_inj_w, 0, M);
            }

            // 3. Final Hyper-Connection Mixer (4 streams -> [M, 2048] in b_x_mid)
            if (out_logits_last || out_logits_all || out_hidden_last) {
                encode_hc_pre(enc, final_mixer, false, M, cfg.rms_norm_eps);
            }

            // 4. lm_head (only for requested token rows)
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
            } else if (out_logits_last) {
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

            [enc endEncoding];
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
        if (out_hidden_last) {
            const bf16_t* h_ptr = static_cast<const bf16_t*>([b_x_mid contents]);
            std::memcpy(out_hidden_last, h_ptr + size_t(M - 1u) * 2048u, 2048u * sizeof(bf16_t));
        }
        if (out_hidden_4stream) {
            std::memcpy(out_hidden_4stream, [b_h_streams contents], size_t(M) * 8192u * sizeof(bf16_t));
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

    // Allocate persistent GDN, PLE conv, and QSA states
    id<MTLDevice> dev = (__bridge id<MTLDevice>)impl_->ctx->mtl_device_raw();
    impl_->ple_conv_state = alloc_shared(dev, 8192ull * 9 * 2);

    impl_->gdn_states.resize(static_cast<size_t>(gdn_cnt));
    for (auto& st : impl_->gdn_states) {
        st.conv_state = alloc_shared(dev, 8192ull * 3 * 2);
        st.s_state = alloc_shared(dev, 32ull * 128 * 128 * 4);
    }

    const uint32_t max_blocks = (opts.max_seq_len + 3u) / 4u;
    impl_->qsa_states.resize(static_cast<size_t>(qsa_cnt));
    for (auto& st : impl_->qsa_states) {
        if (!opts.use_trellis_kv) {
            st.k_cache = alloc_shared(dev, uint64_t(opts.max_seq_len) * 2 * 256 * 2);
            st.v_cache = alloc_shared(dev, uint64_t(opts.max_seq_len) * 2 * 256 * 2);
        }
        st.idx_k_comp = alloc_shared(dev, uint64_t(max_blocks) * 128 * 2);
        st.idx_tail_k = alloc_shared(dev, 4 * 128 * 2);
        st.idx_tail_pos = alloc_shared(dev, 4 * 3 * 4);
    }

    // M3: Trellis-KV unified paged pool (10 trunk + 1 MTP QSA layers)
    if (opts.use_trellis_kv) {
        const uint32_t min_pages = (opts.max_seq_len + kTrellisPageSize - 1u) / kTrellisPageSize;
        const uint32_t pool_pages = (opts.kv_pool_pages > 0u)
                                        ? std::max(opts.kv_pool_pages, min_pages)
                                        : std::max(min_pages, 256u);
        TrellisKvPoolConfig tcfg;
        tcfg.num_layers = static_cast<uint32_t>(qsa_cnt + std::max(cfg.mtp_num_hidden_layers, 1));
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
    if (!impl_->kv_storage) return;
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
    if (!impl_->kv_storage) return;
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
    size_t total = sizeof(RecurrentSnapHeader) + ple_bytes;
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
    RecurrentSnapHeader hdr{
        kRecurrentSnapMagic,
        kRecurrentSnapVersion,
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
    if (blob.size() < sizeof(RecurrentSnapHeader)) {
        throw std::runtime_error("RecurrentStateSnapshot blob truncated");
    }
    RecurrentSnapHeader hdr{};
    std::memcpy(&hdr, blob.data(), sizeof(hdr));
    if (hdr.magic != kRecurrentSnapMagic || hdr.version != kRecurrentSnapVersion ||
        hdr.num_gdn != impl_->gdn_states.size() || hdr.num_qsa != impl_->qsa_states.size()) {
        throw std::runtime_error("RecurrentStateSnapshot header mismatch");
    }

    const uint8_t* p = blob.data() + sizeof(hdr);
    const uint8_t* end = blob.data() + blob.size();

    auto read_into = [&](void* dst, size_t n) {
        if (static_cast<size_t>(end - p) < n) {
            throw std::runtime_error("RecurrentStateSnapshot payload truncated");
        }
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
    if (M == 0) return;
    const uint32_t chunk = std::max<uint32_t>(1u, impl_->opts.prefill_chunk);
    const size_t vocab = static_cast<size_t>(impl_->loader.manifest().config.vocab_size);
    std::vector<int32_t> chunk_r3d_buf;

    size_t vis_offset = 0;
    for (uint32_t pos = 0; pos < M; pos += chunk) {
        const uint32_t c = std::min<uint32_t>(chunk, M - pos);
        const bool is_last = (pos + c == M);
        float* chunk_last = is_last ? out_logits_last : nullptr;
        float* chunk_all = out_logits_all ? (out_logits_all + size_t(pos) * vocab) : nullptr;
        bf16_t* chunk_h = is_last ? out_hidden_last : nullptr;
        bf16_t* chunk_h4 = out_hidden_4stream ? (out_hidden_4stream + size_t(pos) * 8192u) : nullptr;

        const int32_t* chunk_r3d = nullptr;
        if (rope_pos_3d) {
            if (pos == 0 && c == M) {
                chunk_r3d = rope_pos_3d;
            } else {
                chunk_r3d_buf.resize(size_t(c) * 3u);
                std::memcpy(chunk_r3d_buf.data(),             rope_pos_3d + pos,              c * sizeof(int32_t));
                std::memcpy(chunk_r3d_buf.data() + c,         rope_pos_3d + M + pos,          c * sizeof(int32_t));
                std::memcpy(chunk_r3d_buf.data() + 2u * c,    rope_pos_3d + 2u * M + pos,     c * sizeof(int32_t));
                chunk_r3d = chunk_r3d_buf.data();
            }
        }

        const bf16_t* chunk_vis = vision_embeds ? (vision_embeds + vis_offset * 2048u) : nullptr;
        impl_->forward_chunk(token_ids + pos, c, chunk_last, chunk_all, chunk_h,
                             chunk_r3d, chunk_vis, chunk_h4);

        if (vision_embeds) {
            for (uint32_t k = 0; k < c; ++k) {
                if (token_ids[pos + k] == kImageTokenId) ++vis_offset;
            }
        }
    }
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

    const size_t vocab = static_cast<size_t>(impl_->loader.manifest().config.vocab_size);
    std::vector<float> logits(vocab);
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
    if (impl_->prefix_cache && impl_->opts.use_trellis_kv && total_prompt >= kKvPageTokens) {
        // Match prefix up to total_prompt - 1 so at least 1 token runs forward to produce logits
        const size_t searchable = (total_prompt > 1u) ? (total_prompt - 1u) : 0u;
        auto match = impl_->prefix_cache->match_prefix(
            std::span<const int32_t>(ids.data(), searchable), vis_spans);
        st.prefix_restore_ms = match.restore_ms;

        if (match.matched_tokens > 0 && match.anchor_state) {
            matched_tokens = match.matched_tokens;
            st.cached_prefix_tokens = matched_tokens;
            held_cached_pages = match.kv_page_ids;
            parent_hash = match.matched_page_hash;

            // Restore GDN/PLE/QSA recurrent state and bind L1 Trellis-KV pages zero-copy!
            restore_recurrent_state(*match.anchor_state);
            sync_idx_k_from_pages(held_cached_pages);
        } else {
            reset_state();
        }

        // Allocate fresh physical pages for the uncached suffix + max_tokens generation
        const uint32_t max_total_tokens = total_prompt + params.max_tokens;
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
    }

    // Prefill uncached suffix [matched_tokens .. total_prompt - 1]
    const auto t0 = std::chrono::steady_clock::now();
    const uint32_t suffix_len = total_prompt - matched_tokens;
    const int32_t* suffix_r3d = nullptr;
    std::vector<int32_t> suffix_r3d_buf;
    if (r3d_ptr) {
        if (matched_tokens == 0) {
            suffix_r3d = r3d_ptr;
        } else {
            suffix_r3d_buf.resize(size_t(suffix_len) * 3u);
            std::memcpy(suffix_r3d_buf.data(),                 r3d_ptr + matched_tokens,                     suffix_len * 4);
            std::memcpy(suffix_r3d_buf.data() + suffix_len,    r3d_ptr + total_prompt + matched_tokens,      suffix_len * 4);
            std::memcpy(suffix_r3d_buf.data() + 2 * suffix_len, r3d_ptr + 2 * total_prompt + matched_tokens, suffix_len * 4);
            suffix_r3d = suffix_r3d_buf.data();
        }
    }
    const bf16_t* suffix_vis = nullptr;
    if (vis_ptr) {
        size_t skipped_vis = 0;
        for (uint32_t i = 0; i < matched_tokens; ++i) {
            if (ids[i] == kImageTokenId) ++skipped_vis;
        }
        suffix_vis = vis_ptr + skipped_vis * 2048u;
    }

    forward(ids.data() + matched_tokens, suffix_len, logits.data(), nullptr, nullptr, suffix_r3d, suffix_vis);
    if (!image_bytes_list.empty()) {
        set_rope_delta(prep.mrope.rope_delta);
    }
    const auto t1 = std::chrono::steady_clock::now();
    st.prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    // Commit newly populated full 64-token prompt pages + GDN anchor to PrefixCache (L1 + async L2 NVMe)
    if (impl_->prefix_cache && impl_->opts.use_trellis_kv) {
        const uint32_t full_prompt_pages = total_prompt / kKvPageTokens;
        const uint32_t matched_pages = matched_tokens / kKvPageTokens;
        if (full_prompt_pages > matched_pages) {
            const uint32_t n_new = full_prompt_pages - matched_pages;
            std::vector<uint32_t> new_pids(allocated_fresh_pages.begin(), allocated_fresh_pages.begin() + n_new);
            save_idx_k_to_pages(matched_pages, new_pids);

            auto cres = impl_->prefix_cache->commit_pages(
                parent_hash,
                matched_tokens,
                std::span<const int32_t>(ids.data() + matched_tokens, size_t(n_new) * kKvPageTokens),
                new_pids,
                vis_spans,
                /*keep_ref=*/true,
                /*pin=*/false);

            // Replace allocated_fresh_pages prefix with canonical committed pages (and keep refs for decode!)
            for (uint32_t i = 0; i < n_new; ++i) {
                held_cached_pages.push_back(cres.page_ids[i]);
                set_logical_page(matched_pages + i, static_cast<int32_t>(cres.page_ids[i]));
            }
            allocated_fresh_pages.erase(allocated_fresh_pages.begin(), allocated_fresh_pages.begin() + n_new);

            // If prompt ended cleanly on a 64-token boundary, also anchor GDN state immediately!
            if (total_prompt == full_prompt_pages * kKvPageTokens) {
                auto snap = capture_recurrent_state();
                impl_->prefix_cache->save_anchor(cres.last_page_hash, total_prompt, std::move(snap.blob));
            }
        }
    }

    int32_t next_tok = sampler.sample(logits.data(), vocab, params, &seen);
    const auto td0 = std::chrono::steady_clock::now();
    for (uint32_t step = 0; step < params.max_tokens; ++step) {
        if (is_stop(next_tok)) break;
        out_generated_ids.push_back(next_tok);
        seen[next_tok]++;
        if (on_token) on_token(next_tok, impl_->tokenizer.token_bytes(next_tok));
        if (step + 1 >= params.max_tokens) break;
        forward(&next_tok, 1u, logits.data());
        next_tok = sampler.sample(logits.data(), vocab, params, &seen);
    }
    const auto td1 = std::chrono::steady_clock::now();
    st.generated_tokens = static_cast<uint32_t>(out_generated_ids.size());
    st.decode_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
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
