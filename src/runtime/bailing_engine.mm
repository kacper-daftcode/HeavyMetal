#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "hm/bailing_engine.hpp"
#include "hm/config.hpp"
#include "hm/ngram_drafter.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace hm {
namespace {

inline constexpr uint32_t kBailingKvPageTokens = 64u;
inline constexpr uint32_t kBailingNumMlaLayers = 6u;
inline constexpr uint32_t kBailingNumKdaLayers = 18u;
// Wave 5 Q8_0 Paged MLA KV slab per (page, layer): 32768 B c_kv_q + 1024 B c_kv_s + 8192 B k_pe = 41,984 B (41 KiB)
// 6 MLA layers * 41,984 B = 251,904 B (246 KiB/page = 1.756x smaller than BF16!)
inline constexpr size_t kBailingKvLayerBytes = 41984u;
inline constexpr size_t kBailingKvPageBytes =
    size_t(kBailingNumMlaLayers) * kBailingKvLayerBytes;

inline constexpr size_t kKdaConvLayerElems = 6144u * 3u;
inline constexpr size_t kKdaConvLayerBytes = kKdaConvLayerElems * sizeof(uint16_t);
inline constexpr size_t kKdaStateLayerElems = 16u * 128u * 128u;
inline constexpr size_t kKdaStateLayerBytes = kKdaStateLayerElems * sizeof(float);

// Exact KDA snapshot geometry for lossless speculative decoding (M <= 1 + 4 = 5 -> 4 snapshots)
inline constexpr uint32_t kMaxSpecDrafts = 4u;
inline constexpr size_t kKdaConvAllLayersElems = size_t(kBailingNumKdaLayers) * kKdaConvLayerElems;
inline constexpr size_t kKdaConvAllLayersBytes = kKdaConvAllLayersElems * sizeof(uint16_t);
inline constexpr size_t kKdaStateAllLayersElems = size_t(kBailingNumKdaLayers) * kKdaStateLayerElems;
inline constexpr size_t kKdaStateAllLayersBytes = kKdaStateAllLayersElems * sizeof(float);

struct KdaAnchorHeader {
    uint32_t magic;      // 'KDA1' = 0x3141444Bu
    uint32_t version;    // 1
    uint32_t num_layers; // 18
    uint32_t seq_len;
};
inline constexpr uint32_t kKdaAnchorMagic = 0x3141444Bu;

id<MTLBuffer> alloc_shared(id<MTLDevice> dev, size_t bytes) {
    id<MTLBuffer> buf = [dev newBufferWithLength:std::max<size_t>(bytes, 64)
                                         options:MTLResourceStorageModeShared];
    if (!buf) {
        throw std::runtime_error("BailingEngine: failed to allocate Metal buffer (" +
                                 std::to_string(bytes) + " bytes)");
    }
    return buf;
}

id<MTLBuffer> alloc_private(id<MTLDevice> dev, size_t bytes) {
    id<MTLBuffer> buf = [dev newBufferWithLength:std::max<size_t>(bytes, 64)
                                         options:MTLResourceStorageModePrivate];
    if (!buf) {
        throw std::runtime_error("BailingEngine: failed to allocate Metal private buffer (" +
                                 std::to_string(bytes) + " bytes)");
    }
    return buf;
}

std::filesystem::path default_bailing_cache_dir() {
    const char* home = std::getenv("HOME");
    std::filesystem::path base = home ? std::filesystem::path(home) : std::filesystem::path("/tmp");
    return base / ".cache" / "heavymetal" / "kv_l2_edge0_8b_q8";
}

// Zero-copy Unified RAM storage adapter bridging PrefixCache <-> Edge0 paged MLA KV pool
class BailingKvStorageAdapter final : public KvPageStorageAdapter {
public:
    BailingKvStorageAdapter(void* base_ptr, uint32_t num_pages, size_t page_bytes)
        : base_(static_cast<uint8_t*>(base_ptr)), num_pages_(num_pages), page_bytes_(page_bytes) {}

    void read_page_bytes(uint32_t page_id, void* dst, size_t byte_len) override {
        if (page_id >= num_pages_ || byte_len > page_bytes_) {
            throw std::out_of_range("BailingKvStorageAdapter::read_page_bytes out of range");
        }
        std::memcpy(dst, base_ + size_t(page_id) * page_bytes_, byte_len);
    }

    void write_page_bytes(uint32_t page_id, const void* src, size_t byte_len) override {
        if (page_id >= num_pages_ || byte_len > page_bytes_) {
            throw std::out_of_range("BailingKvStorageAdapter::write_page_bytes out of range");
        }
        std::memcpy(base_ + size_t(page_id) * page_bytes_, src, byte_len);
    }

    uint8_t* direct_page_ptr(uint32_t page_id) noexcept override {
        return (page_id < num_pages_) ? (base_ + size_t(page_id) * page_bytes_) : nullptr;
    }

    const uint8_t* direct_page_ptr(uint32_t page_id) const noexcept override {
        return (page_id < num_pages_) ? (base_ + size_t(page_id) * page_bytes_) : nullptr;
    }

private:
    uint8_t* base_ = nullptr;
    uint32_t num_pages_ = 0;
    size_t page_bytes_ = 0;
};

struct LayerWeights {
    bool is_mla = false;
    bool is_moe = false;
    uint32_t kda_idx = 0;
    uint32_t mla_idx = 0;

    LoadedTensor input_norm;
    LoadedTensor post_attn_norm;

    // KDA
    LoadedTensor qkvfgb_w, qkvfgb_la, qkvfgb_lb;
    BailingLoraAdapter qkvfgb_lora;
    LoadedTensor qkv_conv_w, a_log, dt_bias, o_norm;
    LoadedTensor o_proj_w, o_proj_la, o_proj_lb;
    BailingLoraAdapter o_proj_lora;

    // MLA
    LoadedTensor qkv_a_w, qa_norm, kva_norm;
    LoadedTensor q_b_w, q_b_la, q_b_lb;
    BailingLoraAdapter q_b_lora;
    LoadedTensor kv_b_uk_t, kv_b_uv, g_proj;
    LoadedTensor dense_w, dense_la, dense_lb;
    BailingLoraAdapter dense_lora;

    // Dense MLP (Layer 0)
    LoadedTensor mlp_gu_w, mlp_gu_la, mlp_gu_lb;
    BailingLoraAdapter mlp_gu_lora;
    LoadedTensor mlp_dn_w, mlp_dn_la, mlp_dn_lb;
    BailingLoraAdapter mlp_dn_lora;

    // MoE MLP (Layers 1..23)
    LoadedTensor sh_gu_w, sh_dn_w;
    LoadedTensor gate_w, expert_bias;
    LoadedTensor experts_gu_w, experts_dn_w;
};

} // namespace

struct BailingEngine::Impl {
    EngineOptions opts;
    BailingConfig cfg;
    std::unique_ptr<MetalContext> ctx;
    HmqModelLoader loader;
    BailingTokenizer tokenizer;
    std::unique_ptr<BailingKernelDispatcher> kd;

    // Cached weight views
    LoadedTensor embed_w;
    LoadedTensor final_norm_w;
    LoadedTensor lm_head_w;
    std::vector<LayerWeights> layers;

    // State
    uint32_t seq_len = 0;
    uint32_t max_seq_len = 32768;
    uint32_t max_pages = 512;
    uint32_t kv_pool_pages = 512;
    uint32_t max_m = 512;
    float mla_attn_scale = 1.0f / std::sqrt(192.0f);

    std::vector<int32_t> host_page_table;
    std::vector<uint32_t> held_cached_pages;      // ref-counted PrefixCache pages -> release_pages()
    std::vector<uint32_t> allocated_fresh_pages;  // uncommitted PrefixCache pages -> free_uncommitted_pages()

    // Persistent GPU state buffers
    id<MTLBuffer> kv_pool_buf = nil;       // [kv_pool_pages, 6, 64, 576] BF16
    id<MTLBuffer> page_table_buf = nil;    // [max_pages] int32
    id<MTLBuffer> kda_conv_buf[2] = {nil, nil}; // Double-buffered ping-pong [18, 6144, 3] BF16 for fused KDA conv+delta!
    uint8_t kda_conv_bank = 0;
    id<MTLBuffer> kda_state_buf = nil;     // [18, 16, 128, 128] FP32
    // Lazy-allocated Private GPU snapshot buffers for 100% lossless speculative decode (M <= 5 -> 4 snapshots)
    id<MTLBuffer> kda_spec_conv_buf = nil;  // [4, 18, 6144, 3] BF16 (2.65 MB)
    id<MTLBuffer> kda_spec_state_buf = nil; // [4, 18, 16, 128, 128] FP32 (75.50 MB)

    // Scratch activation buffers (sized for max_m = opts.prefill_chunk)
    id<MTLBuffer> tok_ids_buf = nil;       // [max_m] int32
    id<MTLBuffer> pos_buf = nil;           // [max_m] int32
    id<MTLBuffer> slot_ids_buf = nil;      // [max_m] int32 (all 0)
    id<MTLBuffer> seqlen_buf = nil;        // [1] int32
    id<MTLBuffer> h_buf = nil;             // [max_m, 1536] BF16
    id<MTLBuffer> norm_buf = nil;          // [max_m, 1536] BF16
    id<MTLBuffer> blk_buf = nil;           // [max_m, 1536] BF16
    id<MTLBuffer> qkvfgb_buf = nil;        // [max_m, 10256] BF16 (also reused for dense_gu [max_m, 9216]!)
    id<MTLBuffer> qkv_conv_buf = nil;      // [max_m, 6144] BF16 (also reused for dense_mid [max_m, 4608]!)
    id<MTLBuffer> kda_core_buf = nil;      // [max_m, 2048] BF16
    id<MTLBuffer> attn_out_in_buf = nil;   // [max_m, 2048] BF16
    id<MTLBuffer> mla_qkv_a_buf = nil;     // [max_m, 832] BF16
    id<MTLBuffer> mla_qa_norm_buf = nil;   // [max_m, 256] BF16
    id<MTLBuffer> mla_qb_buf = nil;        // [max_m, 3072] BF16
    id<MTLBuffer> mla_q_lat_buf = nil;     // [max_m, 9216] BF16
    id<MTLBuffer> mla_o_lat_buf = nil;     // [max_m, 8192] BF16
    id<MTLBuffer> mla_g_gate_buf = nil;    // [max_m, 16] BF16
    id<MTLBuffer> mla_part_o_buf = nil;    // [16, 32, 512] FP32
    id<MTLBuffer> mla_part_ml_buf = nil;   // [16, 32] float2
    id<MTLBuffer> logits_buf = nil;        // [max_m_logits, vocab] FP32 (default 1 row, grows if out_logits_all)
    size_t logits_buf_rows = 1;
    id<MTLBuffer> argmax_id_buf = nil;     // [1] int32
    id<MTLBuffer> argmax_val_buf = nil;    // [1] float
    id<MTLBuffer> greedy_out_tokens_buf = nil; // [64] int32 (multi-step single-CB greedy output)

    // MoE + LoRA + NAX scratch arena
    id<MTLBuffer> sc_lora_h = nil;
    id<MTLBuffer> sc_w_bf16 = nil;
    id<MTLBuffer> sc_x_i8 = nil;
    id<MTLBuffer> sc_s_a = nil;
    id<MTLBuffer> sc_sum_a = nil;
    id<MTLBuffer> sc_router_logits = nil;
    id<MTLBuffer> sc_topk_ids = nil;
    id<MTLBuffer> sc_topk_weights = nil;
    id<MTLBuffer> sc_expert_offsets = nil;
    id<MTLBuffer> sc_sorted_tok_slot = nil;
    id<MTLBuffer> sc_sorted_weights = nil;
    id<MTLBuffer> sc_active_gemv_ids = nil;
    id<MTLBuffer> sc_active_nax_ids = nil;
    id<MTLBuffer> sc_indirect_args = nil;
    id<MTLBuffer> sc_moe_mid = nil;
    id<MTLBuffer> sc_moe_slot_out = nil;
    size_t sc_moe_slot_out_bytes = 0;
    id<MTLBuffer> sc_sh_gu = nil;
    id<MTLBuffer> sc_sh_mid = nil;
    id<MTLBuffer> sc_sh_out = nil;
    BailingScratchBuffers sc{};

    // Optional 2-tier L1/L2 PrefixCache
    std::unique_ptr<BailingKvStorageAdapter> kv_adapter;
    std::unique_ptr<PrefixCache> prefix_cache;

    void release_owned_cache_pages() {
        if (prefix_cache) {
            if (!held_cached_pages.empty()) {
                prefix_cache->release_pages(held_cached_pages);
                held_cached_pages.clear();
            }
            if (!allocated_fresh_pages.empty()) {
                prefix_cache->free_uncommitted_pages(allocated_fresh_pages);
                allocated_fresh_pages.clear();
            }
        }
    }

    void bind_layer_weights() {
        embed_w = loader.get_tensor("model.word_embeddings.weight");
        final_norm_w = loader.get_tensor("model.norm.weight");
        lm_head_w = loader.get_tensor("lm_head.weight");

        const uint32_t n_layers = static_cast<uint32_t>(cfg.num_hidden_layers);
        layers.resize(n_layers);
        uint32_t kda_i = 0, mla_i = 0;

        for (uint32_t l = 0; l < n_layers; ++l) {
            auto& lw = layers[l];
            const std::string p = "model.layers." + std::to_string(l) + ".";
            lw.is_mla = cfg.is_mla_layer(static_cast<int>(l));
            lw.is_moe = (static_cast<int>(l) >= cfg.first_k_dense_replace);
            lw.input_norm = loader.get_tensor(p + "input_layernorm.weight");
            lw.post_attn_norm = loader.get_tensor(p + "post_attention_layernorm.weight");

            if (lw.is_mla) {
                lw.mla_idx = mla_i++;
                lw.qkv_a_w = loader.get_tensor(p + "attention.qkv_a_proj.weight");
                lw.qa_norm = loader.get_tensor(p + "attention.q_a_layernorm.weight");
                lw.kva_norm = loader.get_tensor(p + "attention.kv_a_layernorm.weight");
                lw.q_b_w = loader.get_tensor(p + "attention.q_b_proj.weight");
                lw.q_b_la = loader.get_tensor(p + "attention.q_b_proj.lora_A");
                lw.q_b_lb = loader.get_tensor(p + "attention.q_b_proj.lora_B");
                lw.q_b_lora = BailingLoraAdapter{&lw.q_b_la, &lw.q_b_lb, 1u, 0u, 2.0f};
                lw.kv_b_uk_t = loader.get_tensor(p + "attention.kv_b_uk_t.weight");
                lw.kv_b_uv = loader.get_tensor(p + "attention.kv_b_uv.weight");
                lw.g_proj = loader.get_tensor(p + "attention.g_proj.weight");
                lw.dense_w = loader.get_tensor(p + "attention.dense.weight");
                lw.dense_la = loader.get_tensor(p + "attention.dense.lora_A");
                lw.dense_lb = loader.get_tensor(p + "attention.dense.lora_B");
                lw.dense_lora = BailingLoraAdapter{&lw.dense_la, &lw.dense_lb, 1u, 0u, 2.0f};
            } else {
                lw.kda_idx = kda_i++;
                lw.qkvfgb_w = loader.get_tensor(p + "attention.qkvfgb_proj.weight");
                lw.qkvfgb_la = loader.get_tensor(p + "attention.qkvfgb_proj.lora_A");
                lw.qkvfgb_lb = loader.get_tensor(p + "attention.qkvfgb_proj.lora_B");
                lw.qkvfgb_lora = BailingLoraAdapter{&lw.qkvfgb_la, &lw.qkvfgb_lb, 6u, 2048u, 2.0f};
                lw.qkv_conv_w = loader.get_tensor(p + "attention.qkv_conv1d.weight");
                lw.a_log = loader.get_tensor(p + "attention.A_log");
                lw.dt_bias = loader.get_tensor(p + "attention.dt_bias");
                lw.o_norm = loader.get_tensor(p + "attention.o_norm.weight");
                lw.o_proj_w = loader.get_tensor(p + "attention.o_proj.weight");
                lw.o_proj_la = loader.get_tensor(p + "attention.o_proj.lora_A");
                lw.o_proj_lb = loader.get_tensor(p + "attention.o_proj.lora_B");
                lw.o_proj_lora = BailingLoraAdapter{&lw.o_proj_la, &lw.o_proj_lb, 1u, 0u, 2.0f};
            }

            if (lw.is_moe) {
                lw.sh_gu_w = loader.get_tensor(p + "mlp.shared_experts.gate_up_proj.weight");
                lw.sh_dn_w = loader.get_tensor(p + "mlp.shared_experts.down_proj.weight");
                lw.gate_w = loader.get_tensor(p + "mlp.gate.weight");
                lw.expert_bias = loader.get_tensor(p + "mlp.gate.expert_bias");
                lw.experts_gu_w = loader.get_tensor(p + "mlp.experts.gate_up_proj");
                lw.experts_dn_w = loader.get_tensor(p + "mlp.experts.down_proj");
            } else {
                lw.mlp_gu_w = loader.get_tensor(p + "mlp.gate_up_proj.weight");
                lw.mlp_gu_la = loader.get_tensor(p + "mlp.gate_up_proj.lora_A");
                lw.mlp_gu_lb = loader.get_tensor(p + "mlp.gate_up_proj.lora_B");
                lw.mlp_gu_lora = BailingLoraAdapter{&lw.mlp_gu_la, &lw.mlp_gu_lb, 2u, static_cast<uint32_t>(cfg.intermediate_size), 2.0f};
                lw.mlp_dn_w = loader.get_tensor(p + "mlp.down_proj.weight");
                lw.mlp_dn_la = loader.get_tensor(p + "mlp.down_proj.lora_A");
                lw.mlp_dn_lb = loader.get_tensor(p + "mlp.down_proj.lora_B");
                lw.mlp_dn_lora = BailingLoraAdapter{&lw.mlp_dn_la, &lw.mlp_dn_lb, 1u, 0u, 2.0f};
            }
        }
    }

    void allocate_buffers() {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx->mtl_device_raw();
        const uint32_t H = cfg.hidden_size; // 1536
        const uint32_t I = cfg.moe_intermediate_size; // 512
        const uint32_t V = cfg.vocab_size; // 157184

        kv_pool_buf      = alloc_shared(dev, size_t(kv_pool_pages) * kBailingKvPageBytes);
        page_table_buf   = alloc_shared(dev, size_t(max_pages) * sizeof(int32_t));
        kda_conv_buf[0]  = alloc_shared(dev, size_t(kBailingNumKdaLayers) * kKdaConvLayerBytes);
        kda_conv_buf[1]  = alloc_shared(dev, size_t(kBailingNumKdaLayers) * kKdaConvLayerBytes);
        kda_conv_bank    = 0;
        kda_state_buf    = alloc_shared(dev, size_t(kBailingNumKdaLayers) * kKdaStateLayerBytes);

        tok_ids_buf     = alloc_shared(dev, size_t(max_m) * sizeof(int32_t));
        pos_buf         = alloc_shared(dev, size_t(max_m) * sizeof(int32_t));
        slot_ids_buf    = alloc_shared(dev, size_t(max_m) * sizeof(int32_t));
        std::memset(slot_ids_buf.contents, 0, size_t(max_m) * sizeof(int32_t));
        seqlen_buf      = alloc_shared(dev, sizeof(int32_t));

        h_buf           = alloc_private(dev, size_t(max_m) * H * 2);
        norm_buf        = alloc_private(dev, size_t(max_m) * H * 2);
        blk_buf         = alloc_private(dev, size_t(max_m) * H * 2);
        qkvfgb_buf      = alloc_private(dev, size_t(max_m) * 10256 * 2);
        qkv_conv_buf    = alloc_private(dev, size_t(max_m) * 6144 * 2);
        kda_core_buf    = alloc_private(dev, size_t(max_m) * 2048 * 2);
        attn_out_in_buf = alloc_private(dev, size_t(max_m) * 2048 * 2);
        mla_qkv_a_buf   = alloc_private(dev, size_t(max_m) * 832 * 2);
        mla_qa_norm_buf = alloc_private(dev, size_t(max_m) * 256 * 2);
        mla_qb_buf      = alloc_private(dev, size_t(max_m) * 3072 * 2);
        mla_q_lat_buf   = alloc_private(dev, size_t(max_m) * 9216 * 2);
        mla_o_lat_buf   = alloc_private(dev, size_t(max_m) * 8192 * 2);
        mla_g_gate_buf  = alloc_private(dev, size_t(max_m) * 16 * 2);
        mla_part_o_buf  = alloc_private(dev, 160u * 16u * 512u * sizeof(float));
        mla_part_ml_buf = alloc_private(dev, 160u * 16u * 2u * sizeof(float));

        logits_buf_rows = 1;
        logits_buf      = alloc_shared(dev, size_t(V) * sizeof(float));
        argmax_id_buf         = alloc_shared(dev, 8u * sizeof(int32_t));
        argmax_val_buf        = alloc_private(dev, 8u * sizeof(float));
        greedy_out_tokens_buf = alloc_shared(dev, 64u * sizeof(int32_t));

        sc_lora_h          = alloc_private(dev, size_t(max_m) * 96u * sizeof(float));
        sc_w_bf16          = alloc_private(dev, size_t(10256u) * H * 2u); // 31.5 MB max dense weight
        sc_x_i8            = alloc_private(dev, size_t(max_m) * H);
        sc_s_a             = alloc_private(dev, size_t(max_m) * (H / 64u) * sizeof(float));
        sc_sum_a           = alloc_private(dev, size_t(max_m) * (H / 64u) * sizeof(float));
        sc_router_logits   = alloc_private(dev, size_t(max_m) * 128u * sizeof(float));
        sc_topk_ids        = alloc_private(dev, size_t(max_m) * 8u * sizeof(uint16_t));
        sc_topk_weights    = alloc_private(dev, size_t(max_m) * 8u * sizeof(float));
        sc_expert_offsets  = alloc_private(dev, 129u * sizeof(uint32_t));
        sc_sorted_tok_slot = alloc_private(dev, size_t(max_m) * 8u * sizeof(uint32_t));
        sc_sorted_weights  = alloc_private(dev, size_t(max_m) * 8u * sizeof(float));
        sc_active_gemv_ids = alloc_private(dev, 128u * sizeof(uint32_t));
        sc_active_nax_ids  = alloc_private(dev, (128u + size_t(max_m)) * sizeof(uint32_t));
        sc_indirect_args   = alloc_private(dev, 12u * sizeof(uint32_t));
        sc_moe_mid         = alloc_private(dev, size_t(max_m) * 8u * I * 2u);
        sc_moe_slot_out_bytes = std::max<size_t>(size_t(max_m) * 8u * H * 2u, 64ull * 1024ull * 1024ull);
        sc_moe_slot_out    = alloc_private(dev, sc_moe_slot_out_bytes);
        sc_sh_gu           = alloc_private(dev, size_t(max_m) * 2u * I * 2u);
        sc_sh_mid          = alloc_private(dev, size_t(max_m) * I * 2u);
        sc_sh_out          = alloc_private(dev, size_t(max_m) * H * 2u);

        sc.lora_h          = (__bridge void*)sc_lora_h;
        sc.w_bf16          = (__bridge void*)sc_w_bf16;
        sc.x_i8            = (__bridge void*)sc_x_i8;
        sc.s_a             = (__bridge void*)sc_s_a;
        sc.sum_a           = (__bridge void*)sc_sum_a;
        sc.router_logits   = (__bridge void*)sc_router_logits;
        sc.topk_ids        = (__bridge void*)sc_topk_ids;
        sc.topk_weights    = (__bridge void*)sc_topk_weights;
        sc.expert_offsets  = (__bridge void*)sc_expert_offsets;
        sc.sorted_tok_slot = (__bridge void*)sc_sorted_tok_slot;
        sc.sorted_weights  = (__bridge void*)sc_sorted_weights;
        sc.active_gemv_ids = (__bridge void*)sc_active_gemv_ids;
        sc.active_nax_ids  = (__bridge void*)sc_active_nax_ids;
        sc.indirect_args   = (__bridge void*)sc_indirect_args;
        sc.moe_mid         = (__bridge void*)sc_moe_mid;
        sc.moe_slot_out    = (__bridge void*)sc_moe_slot_out;
        sc.sh_gu           = (__bridge void*)sc_sh_gu;
        sc.sh_mid          = (__bridge void*)sc_sh_mid;
        sc.sh_out          = (__bridge void*)sc_sh_out;
    }

    void sync_page_table_to_gpu() {
        auto* dst = static_cast<int32_t*>(page_table_buf.contents);
        const size_t n = std::min(host_page_table.size(), size_t(max_pages));
        if (n > 0) std::memcpy(dst, host_page_table.data(), n * sizeof(int32_t));
    }

    void require_capacity(uint32_t additional) const {
        const uint64_t end = uint64_t(seq_len) + additional;
        if (end > max_seq_len) {
            throw std::runtime_error("BailingEngine: sequence length exceeds max_seq_len (" +
                                     std::to_string(max_seq_len) + ")");
        }
        if (end > host_page_table.size() * kBailingKvPageTokens) {
            throw std::runtime_error("BailingEngine: insufficient mapped KV pages");
        }
    }

    void reset_state_internal() {
        release_owned_cache_pages();
        seq_len = 0;
        kda_conv_bank = 0;
        std::memset(kda_conv_buf[0].contents, 0, size_t(kBailingNumKdaLayers) * kKdaConvLayerBytes);
        std::memset(kda_conv_buf[1].contents, 0, size_t(kBailingNumKdaLayers) * kKdaConvLayerBytes);
        std::memset(kda_state_buf.contents, 0, size_t(kBailingNumKdaLayers) * kKdaStateLayerBytes);
        host_page_table.resize(std::min(max_pages, kv_pool_pages));
        for (uint32_t p = 0; p < host_page_table.size(); ++p) {
            host_page_table[p] = static_cast<int32_t>(p);
        }
        sync_page_table_to_gpu();
    }

    void encode_forward_body(
        id<MTLComputeCommandEncoder> enc,
        uint32_t M,
        uint32_t past_len,
        uint32_t cur_conv_bank,
        bool need_last_logits,
        bool need_all_logits,
        bool need_last_argmax,
        bool need_all_argmax = false,
        bool save_kda_spec_snaps = false
    ) {
        void* enc_raw = (__bridge void*)enc;
        const uint32_t H = cfg.hidden_size;
        const uint32_t V = cfg.vocab_size;

        // 1. Embedding + Layer 0 input RMSNorm
        kd->encode_embed_affine4(enc_raw, (__bridge void*)tok_ids_buf, 0, embed_w,
                                 (__bridge void*)h_buf, 0, M);
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        kd->encode_residual_add_rmsnorm(enc_raw, (__bridge void*)h_buf, 0, nullptr, 0,
                                        layers[0].input_norm, (__bridge void*)norm_buf, 0,
                                        M, H, false, cfg.rms_norm_eps);
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // 2. All 24 Transformer layers (18 KDA + 6 MLA; Layer 0 Dense MLP + Layers 1..23 MoE)
        const uint32_t n_layers = static_cast<uint32_t>(cfg.num_hidden_layers);
        for (uint32_t l = 0; l < n_layers; ++l) {
            const auto& lw = layers[l];

            if (!lw.is_mla) {
                // --- KDA Attention ---
                const uint64_t conv_off = uint64_t(lw.kda_idx) * kKdaConvLayerBytes;
                const uint64_t s_off = uint64_t(lw.kda_idx) * kKdaStateLayerBytes;
                if (M == 1u) {
                    // Overlap qkvfgb.lora_A CONCURRENTLY with qkvfgb W@x (eliminates 18 barriers + 18 waves!)
                    // Inline LoRA-B slots 0,1,2,3,5 folded in conv_delta_fused; slot 4 folded in rmsnorm_sigmoid_gate!
                    kd->encode_lora_a(enc_raw, (__bridge void*)norm_buf, 0, lw.qkvfgb_lora, sc.lora_h, 0, 1u);
                    kd->encode_affine4_lora_linear(
                        enc_raw, (__bridge void*)norm_buf, 0, lw.qkvfgb_w, nullptr,
                        nullptr, 0, sc.w_bf16, 0,
                        (__bridge void*)qkvfgb_buf, 0, nullptr, 0, 1u, false);
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                    // Wave 5: Fused 1-kernel 4-tap Conv1D + SiLU + Vector-Decay DeltaNet + RMSNorm + Sigmoid Gate + ALL 6 LoRA-B slots!
                    kd->encode_kda_conv_delta_norm_gate_fused(
                        enc_raw, (__bridge void*)qkvfgb_buf, 0, lw.qkv_conv_w,
                        (__bridge void*)kda_conv_buf[cur_conv_bank], conv_off,
                        (__bridge void*)kda_conv_buf[cur_conv_bank ^ 1u], conv_off,
                        lw.a_log, lw.dt_bias, lw.o_norm, (__bridge void*)kda_state_buf, s_off,
                        (__bridge void*)attn_out_in_buf, 0,
                        cfg.kda_lower_bound, cfg.rms_norm_eps,
                        &lw.qkvfgb_lora, sc.lora_h, 0);
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                } else {
                    kd->encode_affine4_lora_linear(
                        enc_raw, (__bridge void*)norm_buf, 0, lw.qkvfgb_w, &lw.qkvfgb_lora,
                        sc.lora_h, 0, sc.w_bf16, 0,
                        (__bridge void*)qkvfgb_buf, 0, nullptr, 0, M, false);
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                    if (save_kda_spec_snaps) {
                        kd->encode_kda_conv1d_silu_spec(
                            enc_raw, (__bridge void*)qkvfgb_buf, 0, lw.qkv_conv_w,
                            (__bridge void*)kda_conv_buf[cur_conv_bank], conv_off,
                            (__bridge void*)kda_conv_buf[cur_conv_bank ^ 1u], conv_off,
                            (__bridge void*)kda_spec_conv_buf, conv_off,
                            (__bridge void*)qkv_conv_buf, 0,
                            M, static_cast<uint32_t>(kKdaConvAllLayersElems), 6144u, 10256u);
                        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                        kd->encode_kda_delta_spec(
                            enc_raw, (__bridge void*)qkv_conv_buf, 0, (__bridge void*)qkvfgb_buf, 0,
                            lw.a_log, lw.dt_bias,
                            (__bridge void*)kda_state_buf, s_off,
                            (__bridge void*)kda_spec_state_buf, s_off,
                            (__bridge void*)kda_core_buf, 0,
                            M, static_cast<uint32_t>(kKdaStateAllLayersElems),
                            cfg.kda_lower_bound, cfg.rms_norm_eps);
                        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    } else {
                        kd->encode_kda_conv1d_silu(
                            enc_raw, (__bridge void*)qkvfgb_buf, 0, lw.qkv_conv_w,
                            (__bridge void*)kda_conv_buf[cur_conv_bank], conv_off,
                            (__bridge void*)qkv_conv_buf, 0, M, 6144u, 10256u,
                            (__bridge void*)kda_conv_buf[cur_conv_bank ^ 1u], conv_off);
                        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                        kd->encode_kda_delta(
                            enc_raw, (__bridge void*)qkv_conv_buf, 0, (__bridge void*)qkvfgb_buf, 0,
                            lw.a_log, lw.dt_bias, (__bridge void*)kda_state_buf, s_off,
                            (__bridge void*)kda_core_buf, 0, M, true, cfg.kda_lower_bound, cfg.rms_norm_eps,
                            sc.moe_slot_out, 0);
                        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    }

                    kd->encode_kda_rmsnorm_sigmoid_gate(
                        enc_raw, (__bridge void*)kda_core_buf, 0, (__bridge void*)qkvfgb_buf, 0,
                        lw.o_norm, (__bridge void*)attn_out_in_buf, 0, M, cfg.rms_norm_eps);
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }

                // Overlap o_proj.lora_A CONCURRENTLY with o_proj W@x; fuse LoRA-B into post-attn ResidualAdd+RMSNorm!
                kd->encode_lora_a(enc_raw, (__bridge void*)attn_out_in_buf, 0, lw.o_proj_lora, sc.lora_h, 0, M);
                kd->encode_affine4_lora_linear(
                    enc_raw, (__bridge void*)attn_out_in_buf, 0, lw.o_proj_w, nullptr,
                    nullptr, 0, sc.w_bf16, 0,
                    (__bridge void*)blk_buf, 0, nullptr, 0, M, false);
            } else {
                // --- Compressed-Latent Absorbed MLA ---
                // Overlap qkv_a_proj || g_proj concurrently!
                kd->encode_bf16_linear(
                    enc_raw, (__bridge void*)norm_buf, 0, lw.g_proj,
                    (__bridge void*)mla_g_gate_buf, 0, nullptr, 0, M, false);
                kd->encode_affine4_lora_linear(
                    enc_raw, (__bridge void*)norm_buf, 0, lw.qkv_a_w, nullptr,
                    nullptr, 0, sc.w_bf16, 0,
                    (__bridge void*)mla_qkv_a_buf, 0, nullptr, 0, M, false);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                kd->encode_mla_prep_kv_q_q8(
                    enc_raw, (__bridge void*)mla_qkv_a_buf, 0, lw.qa_norm, lw.kva_norm,
                    (__bridge void*)pos_buf, 0, (__bridge void*)slot_ids_buf, 0,
                    (__bridge void*)page_table_buf, 0, (__bridge void*)mla_qa_norm_buf, 0,
                    (__bridge void*)kv_pool_buf, 0,
                    M, lw.mla_idx, kBailingNumMlaLayers, max_pages,
                    static_cast<float>(cfg.rope_theta), cfg.rms_norm_eps,
                    &lw.q_b_la, sc.lora_h, 0);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                kd->encode_affine4_lora_linear(
                    enc_raw, (__bridge void*)mla_qa_norm_buf, 0, lw.q_b_w, &lw.q_b_lora,
                    sc.lora_h, 0, sc.w_bf16, 0,
                    (__bridge void*)mla_qb_buf, 0, nullptr, 0, M, false,
                    /*lora_a_precomputed=*/true);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                if (M >= 256u || (M >= 64u && past_len == 0u)) {
                    // Wave 5: Windowed Standard Non-Absorbed BF16 NAX FlashMLA (Q8_0 KV, past_len >= 0, 2.45x-2.65x faster!)
                    kd->encode_mla_flash_prefill_std_win_q8(
                        enc_raw, (__bridge void*)kv_pool_buf, 0, (__bridge void*)page_table_buf, 0,
                        lw.kv_b_uk_t, lw.kv_b_uv, (__bridge void*)mla_qb_buf, 0,
                        (__bridge void*)pos_buf, 0, (__bridge void*)mla_g_gate_buf, 0,
                        (__bridge void*)mla_q_lat_buf, 0,
                        sc.w_bf16, 0,
                        sc.moe_slot_out, 0,
                        (__bridge void*)attn_out_in_buf, 0,
                        M, past_len, 0u, lw.mla_idx, kBailingNumMlaLayers, max_pages,
                        mla_attn_scale, static_cast<float>(cfg.rope_theta));
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                } else {
                    kd->encode_mla_q_rope_absorb(
                        enc_raw, (__bridge void*)mla_qb_buf, 0, lw.kv_b_uk_t,
                        (__bridge void*)pos_buf, 0, (__bridge void*)mla_q_lat_buf, 0,
                        M, static_cast<float>(cfg.rope_theta));
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                    if (M == 1u && past_len + 1u <= 256u) {
                        // Wave 5 Q8_0 Fused Short-Context MLA Decode + W_uv Out-Proj + Sigmoid Gate!
                        kd->encode_mla_latent_decode_short_out_gate_q8(
                            enc_raw, (__bridge void*)mla_q_lat_buf, 0,
                            (__bridge void*)kv_pool_buf, 0, (__bridge void*)seqlen_buf, 0,
                            (__bridge void*)slot_ids_buf, 0, (__bridge void*)page_table_buf, 0,
                            lw.kv_b_uv, (__bridge void*)mla_g_gate_buf, 0,
                            (__bridge void*)attn_out_in_buf, 0,
                            1u, lw.mla_idx, kBailingNumMlaLayers, max_pages, mla_attn_scale);
                        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    } else if (M == 1u) {
                        // Wave 5 Q8_0 Mixed-Precision NAX Split-K (sp=160 resonance!) + Fused W_uv Out-Proj + Gate!
                        kd->encode_mla_latent_decode_nax_out_gate_q8(
                            enc_raw, (__bridge void*)mla_q_lat_buf, 0,
                            (__bridge void*)kv_pool_buf, 0, (__bridge void*)seqlen_buf, 0,
                            (__bridge void*)slot_ids_buf, 0, (__bridge void*)page_table_buf, 0,
                            (__bridge void*)mla_part_o_buf, 0, (__bridge void*)mla_part_ml_buf, 0,
                            lw.kv_b_uv, (__bridge void*)mla_g_gate_buf, 0,
                            (__bridge void*)attn_out_in_buf, 0,
                            1u, past_len + 1u, lw.mla_idx, kBailingNumMlaLayers,
                            max_pages, mla_attn_scale, 160u);
                        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    } else if (M <= 15u) {
                        // Wave 5 Q8_0 Spec Verify (M=2..15) + Fused W_uv Out-Proj + Sigmoid Gate!
                        kd->encode_mla_spec_verify_out_gate_q8(
                            enc_raw, (__bridge void*)mla_q_lat_buf, 0,
                            (__bridge void*)kv_pool_buf, 0, (__bridge void*)page_table_buf, 0,
                            (__bridge void*)mla_o_lat_buf, 0,
                            sc.moe_slot_out, 0, sc_moe_slot_out_bytes,
                            sc.w_bf16, 20ull * 1024ull * 1024ull,
                            lw.kv_b_uv, (__bridge void*)mla_g_gate_buf, 0,
                            (__bridge void*)attn_out_in_buf, 0,
                            M, past_len, 0u, lw.mla_idx, kBailingNumMlaLayers, max_pages, mla_attn_scale);
                        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    } else {
                        // Wave 5 Q8_0 Absorbed NAX FlashMLA Prefill (16 <= M < 256)
                        kd->encode_mla_latent_prefill_nax_q8(
                            enc_raw, (__bridge void*)mla_q_lat_buf, 0,
                            (__bridge void*)kv_pool_buf, 0, (__bridge void*)page_table_buf, 0,
                            (__bridge void*)mla_o_lat_buf, 0,
                            sc.w_bf16, 0,
                            sc.moe_slot_out, 0, sc_moe_slot_out_bytes,
                            sc.w_bf16, 20ull * 1024ull * 1024ull,
                            M, past_len, 0u, lw.mla_idx, kBailingNumMlaLayers, max_pages, mla_attn_scale);
                        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                        kd->encode_mla_out_proj_gate(
                            enc_raw, (__bridge void*)mla_o_lat_buf, 0, lw.kv_b_uv,
                            (__bridge void*)mla_g_gate_buf, 0, (__bridge void*)attn_out_in_buf, 0, M);
                        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    }
                }

                // Overlap dense.lora_A CONCURRENTLY with dense W@x; fuse LoRA-B into post-attn ResidualAdd+RMSNorm!
                kd->encode_lora_a(enc_raw, (__bridge void*)attn_out_in_buf, 0, lw.dense_lora, sc.lora_h, 0, M);
                kd->encode_affine4_lora_linear(
                    enc_raw, (__bridge void*)attn_out_in_buf, 0, lw.dense_w, nullptr,
                    nullptr, 0, sc.w_bf16, 0,
                    (__bridge void*)blk_buf, 0, nullptr, 0, M, false);
            }

            // Fused Residual-Add + Attention Output LoRA-B + Post-Attention RMSNorm (eliminates 24 barriers!)
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            const BailingLoraAdapter& attn_out_lora = lw.is_mla ? lw.dense_lora : lw.o_proj_lora;
            kd->encode_residual_add_lora_rmsnorm(
                enc_raw, (__bridge void*)h_buf, 0, (__bridge void*)blk_buf, 0,
                attn_out_lora, sc.lora_h, 0,
                lw.post_attn_norm, (__bridge void*)norm_buf, 0, M, H, cfg.rms_norm_eps);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            // MLP sub-layer + Fused Residual-Add + Next Layer Input Norm (or Final Norm at layer 23!)
            const LoadedTensor& next_norm = (l + 1u < n_layers)
                                                ? layers[l + 1u].input_norm
                                                : final_norm_w;
            if (!lw.is_moe) {
                // Layer 0: Dense SwiGLU [9216, 1536] -> [4608] -> [1536, 4608]
                // Reuse qkvfgb_buf ([max_m, 10256] >= [max_m, 9216]) & qkv_conv_buf ([max_m, 6144] >= [max_m, 4608])!
                kd->encode_affine4_lora_linear(
                    enc_raw, (__bridge void*)norm_buf, 0, lw.mlp_gu_w, &lw.mlp_gu_lora,
                    sc.lora_h, 0, sc.w_bf16, 0,
                    (__bridge void*)qkvfgb_buf, 0, nullptr, 0, M, false);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                kd->encode_swiglu_split(
                    enc_raw, (__bridge void*)qkvfgb_buf, 0, (__bridge void*)qkv_conv_buf, 0,
                    M, cfg.intermediate_size);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                kd->encode_lora_a(enc_raw, (__bridge void*)qkv_conv_buf, 0, lw.mlp_dn_lora, sc.lora_h, 0, M);
                kd->encode_affine4_lora_linear(
                    enc_raw, (__bridge void*)qkv_conv_buf, 0, lw.mlp_dn_w, nullptr,
                    nullptr, 0, sc.w_bf16, 0,
                    (__bridge void*)blk_buf, 0, nullptr, 0, M, false);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                kd->encode_residual_add_lora_rmsnorm(
                    enc_raw, (__bridge void*)h_buf, 0, (__bridge void*)blk_buf, 0,
                    lw.mlp_dn_lora, sc.lora_h, 0,
                    next_norm, (__bridge void*)norm_buf, 0, M, H, cfg.rms_norm_eps);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            } else {
                // MoE Layers 1..23: Wave 5 fuses Gather + AddShared + In-Place ResidualAdd + Next RMSNorm!
                kd->encode_moe_with_shared_concurrent(
                    enc_raw, (__bridge void*)norm_buf, 0,
                    lw.sh_gu_w, lw.sh_dn_w, lw.gate_w, lw.expert_bias,
                    lw.experts_gu_w, lw.experts_dn_w,
                    (__bridge void*)blk_buf, 0, sc,
                    M, H, cfg.moe_intermediate_size, cfg.num_experts, cfg.num_experts_per_tok,
                    cfg.n_group, cfg.topk_group, cfg.routed_scaling_factor, 8u,
                    (__bridge void*)h_buf, 0, &next_norm, (__bridge void*)norm_buf, 0, cfg.rms_norm_eps);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
        }

        // 3. LM Head (+ optional GPU argmax)
        if (need_all_logits) {
            kd->encode_affine4_lora_linear(
                enc_raw, (__bridge void*)norm_buf, 0, lm_head_w, nullptr,
                nullptr, 0, sc.w_bf16, 0,
                nullptr, 0, (__bridge void*)logits_buf, 0, M, true);
            if (need_last_argmax) {
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                const uint64_t last_off = uint64_t(M - 1u) * uint64_t(V) * sizeof(float);
                kd->encode_argmax_f32(enc_raw, (__bridge void*)logits_buf, last_off,
                                      (__bridge void*)argmax_id_buf, 0,
                                      (__bridge void*)argmax_val_buf, 0, 1u, V);
            }
        } else if (need_last_logits) {
            const uint64_t last_h_off = uint64_t(M - 1u) * uint64_t(H) * sizeof(uint16_t);
            kd->encode_affine4_lora_linear(
                enc_raw, (__bridge void*)norm_buf, last_h_off, lm_head_w, nullptr,
                nullptr, 0, sc.w_bf16, 0,
                nullptr, 0, (__bridge void*)logits_buf, 0, 1u, true);
            if (need_last_argmax) {
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                kd->encode_argmax_f32(enc_raw, (__bridge void*)logits_buf, 0,
                                      (__bridge void*)argmax_id_buf, 0,
                                      (__bridge void*)argmax_val_buf, 0, 1u, V);
            }
        } else if (need_all_argmax) {
            kd->encode_affine4_lora_linear(
                enc_raw, (__bridge void*)norm_buf, 0, lm_head_w, nullptr,
                nullptr, 0, sc.w_bf16, 0,
                nullptr, 0, (__bridge void*)logits_buf, 0, M, true);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            kd->encode_argmax_f32(enc_raw, (__bridge void*)logits_buf, 0,
                                  (__bridge void*)argmax_id_buf, 0,
                                  (__bridge void*)argmax_val_buf, 0, M, V);
        } else if (need_last_argmax) {
            // Wave 3 Track C: Fused Greedy Top-1 LM Head (560+ GB/s, 8x less write traffic, 100% bit-exact!)
            const uint64_t last_h_off = uint64_t(M - 1u) * uint64_t(H) * sizeof(uint16_t);
            kd->encode_lm_head_argmax_m1(
                enc_raw, (__bridge void*)norm_buf, last_h_off, lm_head_w,
                (__bridge void*)logits_buf, 0,
                (__bridge void*)argmax_id_buf, 0,
                (__bridge void*)argmax_val_buf, 0);
        }
    }

    void run_forward_chunk(
        const int32_t* token_ids,
        uint32_t M,
        bool need_last_logits,
        bool need_all_logits,
        bool need_last_argmax,
        float* out_logits_last,
        float* out_logits_all,
        int32_t* out_argmax_last
    ) {
        if (M == 0u) return;
        if (M > max_m) {
            throw std::runtime_error("BailingEngine::run_forward_chunk: M exceeds prefill_chunk");
        }
        require_capacity(M);

        const uint32_t V = cfg.vocab_size;

        if (need_all_logits && logits_buf_rows < M) {
            id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx->mtl_device_raw();
            logits_buf = alloc_shared(dev, size_t(M) * size_t(V) * sizeof(float));
            logits_buf_rows = M;
        }

        std::memcpy(tok_ids_buf.contents, token_ids, size_t(M) * sizeof(int32_t));
        auto* pos_ptr = static_cast<int32_t*>(pos_buf.contents);
        for (uint32_t i = 0; i < M; ++i) pos_ptr[i] = static_cast<int32_t>(seq_len + i);
        static_cast<int32_t*>(seqlen_buf.contents)[0] = static_cast<int32_t>(seq_len + M);

        const uint32_t past_len = seq_len;
        id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)ctx->mtl_queue_raw();

        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc =
                [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

            encode_forward_body(enc, M, past_len, kda_conv_bank,
                                need_last_logits, need_all_logits, need_last_argmax);

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                std::string msg = cb.error ? cb.error.localizedDescription.UTF8String : "unknown";
                throw std::runtime_error("BailingEngine Metal CB failed: " + msg);
            }
        }

        kda_conv_bank ^= 1u;
        seq_len += M;

        if (out_logits_all) {
            std::memcpy(out_logits_all, logits_buf.contents, size_t(M) * size_t(V) * sizeof(float));
        }
        if (out_logits_last) {
            const float* src = static_cast<const float*>(logits_buf.contents) +
                               (need_all_logits ? size_t(M - 1u) * size_t(V) : 0u);
            std::memcpy(out_logits_last, src, size_t(V) * sizeof(float));
        }
        if (out_argmax_last) {
            *out_argmax_last = static_cast<const int32_t*>(argmax_id_buf.contents)[0];
        }
    }

    id<MTLCommandBuffer> commit_greedy_sub_cb(
        id<MTLCommandQueue> queue,
        uint32_t start_past_len,
        uint32_t start_bank,
        uint32_t n_steps,
        uint32_t out_base_idx
    ) {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc =
            [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        void* enc_raw = (__bridge void*)enc;

        for (uint32_t s = 0; s < n_steps; ++s) {
            encode_forward_body(
                enc, 1u, start_past_len + s, start_bank ^ (s & 1u),
                false, false, true);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            kd->encode_advance_greedy_step(
                enc_raw,
                (__bridge void*)argmax_id_buf, 0,
                (__bridge void*)tok_ids_buf, 0,
                (__bridge void*)pos_buf, 0,
                (__bridge void*)seqlen_buf, 0,
                (__bridge void*)greedy_out_tokens_buf, 0,
                out_base_idx + s);
            if (s + 1u < n_steps) {
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
        }

        [enc endEncoding];
        [cb commit];
        return cb;
    }

    void run_greedy_steps(int32_t first_token, uint32_t K, int32_t* out_tokens) {
        if (K == 0u) return;
        require_capacity(K);
        id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)ctx->mtl_queue_raw();
        uint32_t done = 0u;
        int32_t cur_tok = first_token;
        while (done < K) {
            const uint32_t batch_k = std::min<uint32_t>(64u, K - done);
            static_cast<int32_t*>(tok_ids_buf.contents)[0] = cur_tok;
            static_cast<int32_t*>(pos_buf.contents)[0] = static_cast<int32_t>(seq_len);
            static_cast<int32_t*>(seqlen_buf.contents)[0] = static_cast<int32_t>(seq_len + 1u);

            @autoreleasepool {
                // Pipeline sub-CBs of up to 4 steps each on the serial queue:
                // committing sub-CB 0 immediately lets the GPU start executing while the CPU
                // encodes sub-CB 1..N concurrently, hiding CPU encoding latency completely!
                constexpr uint32_t kSubCbSteps = 4u;
                id<MTLCommandBuffer> last_cb = nil;
                std::vector<id<MTLCommandBuffer>> cbs;
                cbs.reserve((batch_k + kSubCbSteps - 1u) / kSubCbSteps);

                for (uint32_t s0 = 0; s0 < batch_k; s0 += kSubCbSteps) {
                    const uint32_t n_sub = std::min(kSubCbSteps, batch_k - s0);
                    id<MTLCommandBuffer> cb = commit_greedy_sub_cb(
                        queue,
                        seq_len + s0,
                        static_cast<uint32_t>(kda_conv_bank) ^ (s0 & 1u),
                        n_sub,
                        s0);
                    cbs.push_back(cb);
                    last_cb = cb;
                }

                if (last_cb != nil) {
                    [last_cb waitUntilCompleted];
                }
                for (id<MTLCommandBuffer> cb : cbs) {
                    if (cb.status != MTLCommandBufferStatusCompleted) {
                        std::string msg = cb.error ? cb.error.localizedDescription.UTF8String : "unknown";
                        throw std::runtime_error("BailingEngine Metal multi-step greedy CB failed: " + msg);
                    }
                }
            }

            kda_conv_bank = static_cast<uint8_t>((kda_conv_bank ^ (batch_k & 1u)) & 1u);
            seq_len += batch_k;

            const auto* src = static_cast<const int32_t*>(greedy_out_tokens_buf.contents);
            std::memcpy(out_tokens + done, src, size_t(batch_k) * sizeof(int32_t));
            cur_tok = src[batch_k - 1u];
            done += batch_k;
        }
    }

    uint32_t run_verify_speculative(
        int32_t committed_token,
        std::span<const int32_t> draft_tokens,
        int32_t* out_accepted_tokens
    ) {
        const uint32_t K = static_cast<uint32_t>(std::min<size_t>(draft_tokens.size(), kMaxSpecDrafts));
        if (K == 0u) {
            run_forward_chunk(&committed_token, 1u, false, false, true,
                              nullptr, nullptr, out_accepted_tokens);
            return 1u;
        }
        const uint32_t M = 1u + K;
        require_capacity(M);

        const uint32_t V = cfg.vocab_size;
        id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx->mtl_device_raw();
        if (kda_spec_conv_buf == nil) {
            kda_spec_conv_buf = alloc_private(dev, size_t(kMaxSpecDrafts) * kKdaConvAllLayersBytes);
            kda_spec_state_buf = alloc_private(dev, size_t(kMaxSpecDrafts) * kKdaStateAllLayersBytes);
        }
        if (logits_buf_rows < M) {
            logits_buf = alloc_shared(dev, size_t(M) * size_t(V) * sizeof(float));
            logits_buf_rows = M;
        }

        auto* tok_ptr = static_cast<int32_t*>(tok_ids_buf.contents);
        auto* pos_ptr = static_cast<int32_t*>(pos_buf.contents);
        tok_ptr[0] = committed_token;
        pos_ptr[0] = static_cast<int32_t>(seq_len);
        for (uint32_t i = 0; i < K; ++i) {
            tok_ptr[1u + i] = draft_tokens[i];
            pos_ptr[1u + i] = static_cast<int32_t>(seq_len + 1u + i);
        }
        static_cast<int32_t*>(seqlen_buf.contents)[0] = static_cast<int32_t>(seq_len + M);

        const uint32_t past_len = seq_len;
        id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)ctx->mtl_queue_raw();

        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc =
                [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

            encode_forward_body(enc, M, past_len, kda_conv_bank,
                                /*need_last_logits=*/false,
                                /*need_all_logits=*/false,
                                /*need_last_argmax=*/false,
                                /*need_all_argmax=*/true,
                                /*save_kda_spec_snaps=*/true);

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                std::string msg = cb.error ? cb.error.localizedDescription.UTF8String : "unknown";
                throw std::runtime_error("BailingEngine Metal speculative verify CB failed: " + msg);
            }
        }

        const auto* preds = static_cast<const int32_t*>(argmax_id_buf.contents);
        uint32_t n_acc = 0u;
        while (n_acc < K && preds[n_acc] == draft_tokens[n_acc]) {
            out_accepted_tokens[n_acc] = draft_tokens[n_acc];
            ++n_acc;
        }
        out_accepted_tokens[n_acc] = preds[n_acc];
        const uint32_t total_emitted = n_acc + 1u;

        // Exact KDA state rollback when < K drafts were accepted (0 copy on full accept!)
        if (n_acc < K) {
            @autoreleasepool {
                id<MTLCommandBuffer> bcb = [queue commandBuffer];
                id<MTLBlitCommandEncoder> blit = [bcb blitCommandEncoder];
                [blit copyFromBuffer:kda_spec_state_buf
                        sourceOffset:size_t(n_acc) * kKdaStateAllLayersBytes
                            toBuffer:kda_state_buf
                   destinationOffset:0
                                size:kKdaStateAllLayersBytes];
                [blit copyFromBuffer:kda_spec_conv_buf
                        sourceOffset:size_t(n_acc) * kKdaConvAllLayersBytes
                            toBuffer:kda_conv_buf[kda_conv_bank ^ 1u]
                   destinationOffset:0
                                size:kKdaConvAllLayersBytes];
                [blit endEncoding];
                [bcb commit];
                [bcb waitUntilCompleted];
                if (bcb.status != MTLCommandBufferStatusCompleted) {
                    std::string msg = bcb.error ? bcb.error.localizedDescription.UTF8String : "unknown";
                    throw std::runtime_error("BailingEngine Metal KDA rollback blit failed: " + msg);
                }
            }
        }

        kda_conv_bank ^= 1u;
        seq_len += total_emitted;
        return total_emitted;
    }
};

BailingEngine::BailingEngine() : impl_(std::make_unique<Impl>()) {}
BailingEngine::~BailingEngine() {
    if (impl_) {
        impl_->release_owned_cache_pages();
        if (impl_->prefix_cache) impl_->prefix_cache->flush();
    }
}

void BailingEngine::init(const EngineOptions& opts) {
    impl_->opts = opts;
    impl_->ctx = std::make_unique<MetalContext>(opts.metallib_path);
    impl_->loader.load(*impl_->ctx, opts.model_dir, false, false);
    if (!impl_->loader.manifest().is_bailing()) {
        throw std::runtime_error("BailingEngine::init: model is not bailing_moe_v3");
    }
    impl_->cfg = impl_->loader.manifest().bailing_config;
    impl_->mla_attn_scale = 1.0f / std::sqrt(static_cast<float>(
        impl_->cfg.qk_nope_head_dim + impl_->cfg.qk_rope_head_dim));

    impl_->tokenizer.load(opts.model_dir);
    impl_->kd = std::make_unique<BailingKernelDispatcher>(*impl_->ctx);

    impl_->max_seq_len = std::max<uint32_t>(opts.max_seq_len, 256u);
    impl_->max_m = std::max<uint32_t>(opts.prefill_chunk, 64u);
    impl_->max_pages = 1u + (impl_->max_seq_len - 1u) / kBailingKvPageTokens;
    impl_->kv_pool_pages = (opts.kv_pool_pages > 0u)
                               ? opts.kv_pool_pages
                               : std::max<uint32_t>(impl_->max_pages, 512u);

    impl_->bind_layer_weights();
    impl_->allocate_buffers();
    impl_->reset_state_internal();

    if (opts.enable_prefix_cache) {
        PrefixCacheConfig pcfg = opts.prefix_cache_cfg;
        pcfg.max_l1_pages = impl_->kv_pool_pages;
        pcfg.kv_page_bytes = kBailingKvPageBytes;
        if (pcfg.cache_dir.empty()) {
            pcfg.cache_dir = default_bailing_cache_dir();
        }
        if (pcfg.namespace_fingerprint.empty()) {
            pcfg.namespace_fingerprint = compute_model_cache_fingerprint(
                impl_->loader.manifest(), opts.fast_i8_prefill);
        }
        impl_->kv_adapter = std::make_unique<BailingKvStorageAdapter>(
            impl_->kv_pool_buf.contents, impl_->kv_pool_pages, kBailingKvPageBytes);
        impl_->prefix_cache = std::make_unique<PrefixCache>(pcfg, impl_->kv_adapter.get());
    }
}

void BailingEngine::warmup() {
    const int32_t dummy = 1;
    int32_t argmax = 0;
    reset_state();
    impl_->run_forward_chunk(&dummy, 1u, false, false, true, nullptr, nullptr, &argmax);
    reset_state();
}

void BailingEngine::reset_state() {
    impl_->reset_state_internal();
}

uint32_t BailingEngine::seq_len() const noexcept {
    return impl_->seq_len;
}

void BailingEngine::set_page_table(const std::vector<int32_t>& pages) {
    if (pages.size() > impl_->max_pages || pages.size() * kBailingKvPageTokens < impl_->seq_len) {
        throw std::invalid_argument("BailingEngine: invalid KV page table length");
    }
    std::unordered_set<int32_t> used;
    for (int32_t page : pages) {
        if (page < 0 || uint32_t(page) >= impl_->kv_pool_pages || !used.insert(page).second) {
            throw std::invalid_argument("BailingEngine: invalid or duplicate KV page");
        }
    }
    impl_->host_page_table = pages;
    impl_->sync_page_table_to_gpu();
}

const std::vector<int32_t>& BailingEngine::page_table() const noexcept {
    return impl_->host_page_table;
}

std::vector<uint8_t> BailingEngine::capture_kda_state() const {
    const size_t conv_bytes = size_t(kBailingNumKdaLayers) * kKdaConvLayerBytes;
    const size_t s_bytes = size_t(kBailingNumKdaLayers) * kKdaStateLayerBytes;
    std::vector<uint8_t> blob(sizeof(KdaAnchorHeader) + conv_bytes + s_bytes);
    KdaAnchorHeader hdr{kKdaAnchorMagic, 1u, kBailingNumKdaLayers, impl_->seq_len};
    std::memcpy(blob.data(), &hdr, sizeof(hdr));
    std::memcpy(blob.data() + sizeof(hdr), impl_->kda_conv_buf[impl_->kda_conv_bank].contents, conv_bytes);
    std::memcpy(blob.data() + sizeof(hdr) + conv_bytes, impl_->kda_state_buf.contents, s_bytes);
    return blob;
}

void BailingEngine::restore_kda_state(std::span<const uint8_t> blob) {
    const size_t conv_bytes = size_t(kBailingNumKdaLayers) * kKdaConvLayerBytes;
    const size_t s_bytes = size_t(kBailingNumKdaLayers) * kKdaStateLayerBytes;
    if (blob.size() < sizeof(KdaAnchorHeader) + conv_bytes + s_bytes) {
        throw std::runtime_error("BailingEngine::restore_kda_state: truncated anchor blob");
    }
    KdaAnchorHeader hdr{};
    std::memcpy(&hdr, blob.data(), sizeof(hdr));
    if (hdr.magic != kKdaAnchorMagic || hdr.version != 1u || hdr.num_layers != kBailingNumKdaLayers ||
        hdr.seq_len > impl_->max_seq_len || hdr.seq_len > impl_->host_page_table.size() * kBailingKvPageTokens) {
        throw std::runtime_error("BailingEngine::restore_kda_state: invalid anchor header");
    }
    impl_->kda_conv_bank = 0;
    std::memcpy(impl_->kda_conv_buf[0].contents, blob.data() + sizeof(hdr), conv_bytes);
    std::memcpy(impl_->kda_state_buf.contents, blob.data() + sizeof(hdr) + conv_bytes, s_bytes);
    impl_->seq_len = hdr.seq_len;
}

void BailingEngine::forward(
    const int32_t* token_ids,
    uint32_t M,
    float* out_logits_last,
    float* out_logits_all,
    int32_t* out_argmax_last
) {
    if (M == 0u) return;
    impl_->require_capacity(M); // Reject the whole request before submitting the first chunk.
    const uint32_t chunk_cap = impl_->max_m;
    uint32_t off = 0;
    while (off < M) {
        const uint32_t chunk = std::min(chunk_cap, M - off);
        const bool is_last_chunk = (off + chunk == M);
        float* chunk_all = out_logits_all
                               ? (out_logits_all + size_t(off) * size_t(impl_->cfg.vocab_size))
                               : nullptr;
        impl_->run_forward_chunk(
            token_ids + off,
            chunk,
            is_last_chunk && (out_logits_last != nullptr),
            out_logits_all != nullptr,
            is_last_chunk && (out_argmax_last != nullptr),
            is_last_chunk ? out_logits_last : nullptr,
            chunk_all,
            is_last_chunk ? out_argmax_last : nullptr);
        off += chunk;
    }
}

void BailingEngine::forward_greedy_steps(
    int32_t first_token,
    uint32_t K,
    int32_t* out_tokens
) {
    impl_->run_greedy_steps(first_token, K, out_tokens);
}

uint32_t BailingEngine::forward_verify_speculative(
    int32_t committed_token,
    std::span<const int32_t> draft_tokens,
    int32_t* out_accepted_tokens
) {
    return impl_->run_verify_speculative(committed_token, draft_tokens, out_accepted_tokens);
}

GenerateStats BailingEngine::generate(
    const std::vector<int32_t>& prompt_ids,
    const SamplingParams& params,
    std::vector<int32_t>& out_generated_ids,
    const std::function<void(int32_t, std::string_view)>& on_token
) {
    GenerateStats stats{};
    out_generated_ids.clear();
    if (prompt_ids.empty()) return stats;
    if (prompt_ids.size() > impl_->max_seq_len) {
        throw std::runtime_error("BailingEngine::generate: prompt exceeds max_seq_len");
    }
    stats.prompt_tokens = static_cast<uint32_t>(prompt_ids.size());
    // Clip before adding so even UINT32_MAX requested tokens cannot overflow
    // the page count or reserve more logical pages than the table holds.
    const uint32_t max_tokens = std::min(params.max_tokens, impl_->max_seq_len - stats.prompt_tokens);
    const uint32_t total_budget = stats.prompt_tokens + max_tokens;

    reset_state();

    const bool greedy_fast = (params.temperature <= 0.0f &&
                              params.presence_penalty == 0.0f &&
                              params.repetition_penalty == 1.0f);
    Sampler sampler(params.seed);
    std::unordered_map<int32_t, int32_t> seen_counts;

    auto is_stop = [&](int32_t tok) -> bool {
        if (tok == impl_->tokenizer.eos_id() || tok == impl_->tokenizer.pad_id()) return true;
        for (int32_t s : params.stop_token_ids) {
            if (tok == s) return true;
        }
        return false;
    };

    uint32_t matched_tokens = 0;
    uint32_t matched_pages = 0;
    Hash256 parent_hash = Hash256::zero();

    // Return cached and fresh pages to the PrefixCache on every exit, including exceptions.
    struct PageGuard {
        Impl& impl;
        ~PageGuard() {
            try {
                impl.release_owned_cache_pages();
            } catch (...) {
            }
        }
    } page_guard{*impl_};

    // 1. Optional 2-tier PrefixCache lookup
    if (impl_->prefix_cache) {
        // Reserve at least 1 token so we always get logits for next token
        const size_t searchable = (prompt_ids.size() > 1) ? (prompt_ids.size() - 1) : 0;
        if (searchable >= kBailingKvPageTokens) {
            auto match = impl_->prefix_cache->match_prefix(
                std::span<const int32_t>(prompt_ids.data(), searchable));
            // page_guard owns the matched pages from here on.
            impl_->held_cached_pages = std::move(match.kv_page_ids);
            stats.prefix_restore_ms = match.restore_ms;

            bool restored = false;
            if (match.matched_tokens > 0 && match.anchor_state) {
                const size_t n_pages = impl_->held_cached_pages.size();
                KdaAnchorHeader hdr{};
                if (match.anchor_state->size() >= sizeof(hdr)) {
                    std::memcpy(&hdr, match.anchor_state->data(), sizeof(hdr));
                }
                auto pages_valid = [&](const std::vector<uint32_t>& ids, const std::vector<uint32_t>* existing) {
                    std::unordered_set<uint32_t> seen;
                    if (existing) seen.insert(existing->begin(), existing->end());
                    for (uint32_t pid : ids) {
                        if (pid >= impl_->kv_pool_pages) return false;
                        if (!seen.insert(pid).second) return false;
                    }
                    return true;
                };
                if (hdr.seq_len == match.matched_tokens &&
                    match.matched_tokens <= impl_->max_seq_len &&
                    n_pages <= impl_->host_page_table.size() &&
                    size_t(match.matched_tokens) == n_pages * kBailingKvPageTokens &&
                    pages_valid(impl_->held_cached_pages, nullptr)) {
                    try {
                        restore_kda_state(*match.anchor_state); // Validates before it writes
                        restored = true;
                    } catch (const std::exception&) {
                        restored = false;
                    }
                }
            }
            if (restored) {
                stats.cached_prefix_tokens = match.matched_tokens;
                matched_tokens = match.matched_tokens;
                matched_pages = static_cast<uint32_t>(impl_->held_cached_pages.size());
                for (uint32_t i = 0; i < matched_pages; ++i) {
                    impl_->host_page_table[i] = static_cast<int32_t>(impl_->held_cached_pages[i]);
                }
                parent_hash = match.matched_page_hash;
            } else {
                // Prefill from scratch; the state is still clean from reset_state() above.
                impl_->release_owned_cache_pages();
            }
        }
        // Allocate fresh physical pages for remaining prompt + generation budget
        const uint32_t total_pages_needed = 1u + (total_budget - 1u) / kBailingKvPageTokens;
        if (total_pages_needed > matched_pages) {
            const uint32_t fresh_pages = total_pages_needed - matched_pages;
            impl_->allocated_fresh_pages = impl_->prefix_cache->allocate_pages(fresh_pages);
            if (impl_->allocated_fresh_pages.size() != fresh_pages) {
                throw std::runtime_error("BailingEngine::generate: insufficient free KV pages");
            }
            {
                std::unordered_set<uint32_t> used_pages(
                    impl_->held_cached_pages.begin(), impl_->held_cached_pages.end());
                for (uint32_t pid : impl_->allocated_fresh_pages) {
                    if (pid >= impl_->kv_pool_pages || !used_pages.insert(pid).second) {
                        throw std::runtime_error("BailingEngine::generate: invalid or duplicate KV page id");
                    }
                }
            }
            for (size_t i = 0; i < impl_->allocated_fresh_pages.size(); ++i) {
                impl_->host_page_table[matched_pages + i] =
                    static_cast<int32_t>(impl_->allocated_fresh_pages[i]);
            }
        }
        // Only pages acquired above may be used, including subsequent raw forward calls.
        impl_->host_page_table.resize(total_pages_needed);
        impl_->sync_page_table_to_gpu();
    } else {
        impl_->require_capacity(total_budget);
    }

    // 2. Chunked Prefill (split cleanly at full 64-token page boundary for exact KDA anchor!)
    const uint32_t total_prompt = static_cast<uint32_t>(prompt_ids.size());
    const uint32_t full_prompt_pages = total_prompt / kBailingKvPageTokens;
    const uint32_t anchor_boundary = full_prompt_pages * kBailingKvPageTokens;
    const bool split_for_anchor = (impl_->prefix_cache != nullptr && full_prompt_pages > matched_pages);

    std::vector<float> logits(greedy_fast ? 0 : impl_->cfg.vocab_size);
    int32_t next_tok = 0;

    auto run_prompt_slice = [&](uint32_t start, uint32_t len, bool emit_last) {
        uint32_t off = 0;
        while (off < len) {
            const uint32_t chunk = std::min(impl_->max_m, len - off);
            const bool is_last = emit_last && (off + chunk == len);
            impl_->run_forward_chunk(
                prompt_ids.data() + start + off,
                chunk,
                is_last && !greedy_fast,
                false,
                is_last && greedy_fast,
                (is_last && !greedy_fast) ? logits.data() : nullptr,
                nullptr,
                (is_last && greedy_fast) ? &next_tok : nullptr);
            off += chunk;
        }
    };

    const auto t_pre0 = std::chrono::steady_clock::now();
    if (split_for_anchor) {
        const bool has_tail = (anchor_boundary < total_prompt);
        run_prompt_slice(matched_tokens, anchor_boundary - matched_tokens, !has_tail);

        const uint32_t n_new = full_prompt_pages - matched_pages;
        std::vector<uint32_t> new_pids(
            impl_->allocated_fresh_pages.begin(),
            impl_->allocated_fresh_pages.begin() + static_cast<ptrdiff_t>(n_new));

        auto cres = impl_->prefix_cache->commit_pages(
            parent_hash,
            matched_tokens,
            std::span<const int32_t>(prompt_ids.data() + matched_tokens, size_t(n_new) * kBailingKvPageTokens),
            new_pids,
            {},
            /*keep_ref=*/true,
            /*pin=*/false,
            /*verify_duplicates=*/true);

        if (!cres.payload_conflict) {
            for (uint32_t i = 0; i < n_new; ++i) {
                impl_->held_cached_pages.push_back(cres.page_ids[i]);
                impl_->host_page_table[matched_pages + i] = static_cast<int32_t>(cres.page_ids[i]);
            }
            impl_->sync_page_table_to_gpu();
            impl_->allocated_fresh_pages.erase(
                impl_->allocated_fresh_pages.begin(),
                impl_->allocated_fresh_pages.begin() + static_cast<ptrdiff_t>(n_new));

            auto blob = capture_kda_state();
            impl_->prefix_cache->save_anchor(cres.last_page_hash, anchor_boundary, std::move(blob));
        }

        if (has_tail) {
            run_prompt_slice(anchor_boundary, total_prompt - anchor_boundary, true);
        }
    } else {
        run_prompt_slice(matched_tokens, total_prompt - matched_tokens, true);
    }
    const auto t_pre1 = std::chrono::steady_clock::now();
    stats.prefill_ms = std::chrono::duration<double, std::milli>(t_pre1 - t_pre0).count();

    // Sample first generated token from prefill logits
    if (!greedy_fast) {
        next_tok = sampler.sample(logits.data(), impl_->cfg.vocab_size, params, &seen_counts);
    }

    // 3. Autoregressive Decode Loop (M = 1)
    const auto t_dec0 = std::chrono::steady_clock::now();
    if (greedy_fast) {
        // Hybrid Double-Buffered Pipelined 4-Step Greedy + Zero-Cost Lossless N-gram Speculative Overdrive:
        // - On prose (no N-gram match): keeps 2x 4-step sub-CBs pipelined with ZERO GPU idle gaps (~480+ tok/s).
        // - On code/RAG/structured edits (>= 3-token suffix match in prompt/history): switches seamlessly to
        //   5-token single-CB NAX speculative verification with exact KDA snapshots (0-copy on full accept!).
        if (max_tokens > 0u && !is_stop(next_tok)) {
            out_generated_ids.push_back(next_tok);
            stats.generated_tokens = 1u;
            if (on_token) {
                on_token(next_tok, impl_->tokenizer.token_bytes(next_tok));
            }

            std::vector<int32_t> history;
            history.reserve(total_budget);
            history.assign(prompt_ids.begin(), prompt_ids.end());
            history.push_back(next_tok);

            uint32_t spec_miss_streak = 0u;
            while (out_generated_ids.size() < max_tokens) {
                const uint32_t budget = max_tokens - static_cast<uint32_t>(out_generated_ids.size());

                // 1. Try Prompt-Lookup N-gram Speculative Overdrive (when not cooling down after misses)
                const uint32_t max_k = (budget > 1u && spec_miss_streak < 2u)
                                           ? std::min<uint32_t>(kMaxSpecDrafts, budget - 1u)
                                           : 0u;
                const auto prop = (max_k >= 2u)
                                      ? NgramSpecDrafter::propose(history, max_k, 3u, 6u)
                                      : NgramSpecDrafter::Proposal{};
                if (prop.count >= 2u) {
                    int32_t acc_buf[kMaxSpecDrafts + 1u];
                    const uint32_t n_emitted = impl_->run_verify_speculative(
                        next_tok,
                        std::span<const int32_t>(prop.tokens, prop.count),
                        acc_buf);
                    if (n_emitted == 1u) {
                        ++spec_miss_streak;
                    } else {
                        spec_miss_streak = 0u;
                    }
                    bool hit_stop = false;
                    for (uint32_t i = 0; i < n_emitted; ++i) {
                        const int32_t tok = acc_buf[i];
                        if (is_stop(tok)) {
                            hit_stop = true;
                            break;
                        }
                        out_generated_ids.push_back(tok);
                        history.push_back(tok);
                        stats.generated_tokens = static_cast<uint32_t>(out_generated_ids.size());
                        if (on_token) {
                            on_token(tok, impl_->tokenizer.token_bytes(tok));
                        }
                    }
                    if (hit_stop) break;
                    next_tok = acc_buf[n_emitted - 1u];
                    continue;
                }

                // 2. Double-buffered pipelined 4-step GPU greedy decode (ZERO GPU idle gaps!)
                constexpr uint32_t kSub = 4u;
                id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)impl_->ctx->mtl_queue_raw();
                static_cast<int32_t*>(impl_->tok_ids_buf.contents)[0] = next_tok;
                static_cast<int32_t*>(impl_->pos_buf.contents)[0] = static_cast<int32_t>(impl_->seq_len);
                static_cast<int32_t*>(impl_->seqlen_buf.contents)[0] = static_cast<int32_t>(impl_->seq_len + 1u);

                struct InFlightChunk {
                    id<MTLCommandBuffer> cb = nil;
                    uint32_t n_steps = 0u;
                    uint32_t out_base = 0u;
                };

                uint32_t scheduled = 0u;
                uint32_t cur_past = impl_->seq_len;
                uint32_t cur_bank = impl_->kda_conv_bank;
                uint32_t next_slot = 0u;

                auto launch_next = [&]() -> InFlightChunk {
                    InFlightChunk ch{};
                    if (scheduled >= budget) return ch;
                    const uint32_t n = std::min(kSub, budget - scheduled);
                    ch.n_steps = n;
                    ch.out_base = next_slot * kSub;
                    ch.cb = impl_->commit_greedy_sub_cb(queue, cur_past, cur_bank, n, ch.out_base);
                    scheduled += n;
                    cur_past += n;
                    cur_bank ^= (n & 1u);
                    next_slot ^= 1u;
                    return ch;
                };

                bool hit_stop = false;
                bool want_spec_switch = false;
                @autoreleasepool {
                    InFlightChunk cur = launch_next();
                    InFlightChunk nxt = launch_next();
                    const auto* out_ptr = static_cast<const int32_t*>(impl_->greedy_out_tokens_buf.contents);

                    while (cur.cb != nil) {
                        [cur.cb waitUntilCompleted];
                        if (cur.cb.status != MTLCommandBufferStatusCompleted) {
                            if (nxt.cb != nil) [nxt.cb waitUntilCompleted];
                            std::string msg = cur.cb.error ? cur.cb.error.localizedDescription.UTF8String : "unknown";
                            throw std::runtime_error("BailingEngine Metal streaming greedy CB failed: " + msg);
                        }

                        for (uint32_t i = 0; i < cur.n_steps; ++i) {
                            const int32_t tok = out_ptr[cur.out_base + i];
                            if (is_stop(tok)) {
                                hit_stop = true;
                                break;
                            }
                            out_generated_ids.push_back(tok);
                            history.push_back(tok);
                            stats.generated_tokens = static_cast<uint32_t>(out_generated_ids.size());
                            if (on_token) {
                                on_token(tok, impl_->tokenizer.token_bytes(tok));
                            }
                        }

                        if (hit_stop) {
                            if (nxt.cb != nil) [nxt.cb waitUntilCompleted];
                            break;
                        }

                        // Reset cooldown after a pipelined chunk completes, and check if an N-gram match emerged.
                        spec_miss_streak = 0u;
                        if (!want_spec_switch && scheduled < budget) {
                            const uint32_t rem_after = budget - scheduled;
                            if (rem_after >= 3u) {
                                const auto probe = NgramSpecDrafter::propose(history, kMaxSpecDrafts, 3u, 6u);
                                if (probe.count >= 2u) {
                                    want_spec_switch = true;
                                }
                            }
                        }

                        cur = nxt;
                        nxt = want_spec_switch ? InFlightChunk{} : launch_next();
                    }
                }

                impl_->seq_len = cur_past;
                impl_->kda_conv_bank = static_cast<uint8_t>(cur_bank & 1u);
                if (hit_stop) break;
                next_tok = out_generated_ids.back();
            }
        }
    } else {
        for (uint32_t step = 0; step < max_tokens; ++step) {
            if (is_stop(next_tok)) break;

            out_generated_ids.push_back(next_tok);
            stats.generated_tokens = static_cast<uint32_t>(out_generated_ids.size());
            ++seen_counts[next_tok];

            if (on_token) {
                on_token(next_tok, impl_->tokenizer.token_bytes(next_tok));
            }

            if (step + 1u >= max_tokens) break;

            int32_t cur_tok = next_tok;
            impl_->run_forward_chunk(
                &cur_tok, 1u,
                true, false, false,
                logits.data(),
                nullptr,
                nullptr);

            next_tok = sampler.sample(logits.data(), impl_->cfg.vocab_size, params, &seen_counts);
        }
    }
    const auto t_dec1 = std::chrono::steady_clock::now();
    stats.decode_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
    return stats;
}

const BailingTokenizer& BailingEngine::tokenizer() const noexcept { return impl_->tokenizer; }
const HmqManifest& BailingEngine::manifest() const noexcept { return impl_->loader.manifest(); }
const MetalContext& BailingEngine::metal_context() const noexcept { return *impl_->ctx; }
const HmqModelLoader& BailingEngine::loader() const noexcept { return impl_->loader; }
PrefixCache* BailingEngine::prefix_cache() noexcept { return impl_->prefix_cache.get(); }
const PrefixCache* BailingEngine::prefix_cache() const noexcept { return impl_->prefix_cache.get(); }
void BailingEngine::flush_cache() {
    if (impl_->prefix_cache) impl_->prefix_cache->flush();
}

} // namespace hm
