#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <malloc/malloc.h>

#include "hm/bailing_kernels.hpp"
#include "hm/bailing_server_backend.hpp"
#include "hm/chat_template.hpp"
#include "hm/config.hpp"
#include "hm/logging.hpp"
#include "hm/ngram_drafter.hpp"
#include "hm/structured_output.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>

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
inline constexpr size_t kKdaConvSlotElems  = size_t(kBailingNumKdaLayers) * kKdaConvLayerElems;
inline constexpr size_t kKdaConvSlotBytes  = kKdaConvSlotElems * sizeof(uint16_t);

inline constexpr size_t kKdaStateLayerElems = 16u * 128u * 128u;
inline constexpr size_t kKdaStateLayerBytes = kKdaStateLayerElems * sizeof(float);
inline constexpr size_t kKdaStateSlotElems  = size_t(kBailingNumKdaLayers) * kKdaStateLayerElems;
inline constexpr size_t kKdaStateSlotBytes  = kKdaStateSlotElems * sizeof(float);

inline constexpr uint32_t kMaxSpecBatchSlots = 4u;
inline constexpr uint32_t kMaxSpecDrafts     = 10u; // Adaptive K = 4..10!
inline constexpr uint32_t kMaxSpecSnapshots  = 32u; // Dynamic pooled KDA snapshots across C<=4
inline constexpr uint32_t kGpuTopKStride     = 64u;

struct KdaSpecSlotDescHost {
    uint32_t tok_off;
    uint32_t m_len;
    uint32_t slot_id;
    uint32_t bank_in;
    uint32_t snap_base;
    uint32_t pad0;
};

struct PendingKdaRollback {
    uint32_t slot_id;
    uint32_t snap_slot;
    uint8_t target_bank;
};

struct KdaAnchorHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t num_layers;
    uint32_t seq_len;
};
inline constexpr uint32_t kKdaAnchorMagic = 0x3141444Bu;

id<MTLBuffer> alloc_shared(id<MTLDevice> dev, size_t bytes) {
    id<MTLBuffer> buf = [dev newBufferWithLength:std::max<size_t>(bytes, 64)
                                         options:MTLResourceStorageModeShared];
    if (!buf) {
        throw std::runtime_error("BailingBatchEngine: failed to allocate Metal buffer (" +
                                 std::to_string(bytes) + " bytes)");
    }
    return buf;
}

id<MTLBuffer> alloc_private(id<MTLDevice> dev, size_t bytes) {
    id<MTLBuffer> buf = [dev newBufferWithLength:std::max<size_t>(bytes, 64)
                                         options:MTLResourceStorageModePrivate];
    if (!buf) {
        throw std::runtime_error("BailingBatchEngine: failed to allocate Metal private buffer (" +
                                 std::to_string(bytes) + " bytes)");
    }
    return buf;
}

std::filesystem::path default_bailing_cache_dir() {
    const char* home = std::getenv("HOME");
    std::filesystem::path base = home ? std::filesystem::path(home) : std::filesystem::path("/tmp");
    return base / ".cache" / "heavymetal" / "kv_l2_edge0_8b_q8";
}

class BailingBatchKvAdapter final : public KvPageStorageAdapter {
public:
    BailingBatchKvAdapter(void* base_ptr, uint32_t num_pages, size_t page_bytes)
        : base_(static_cast<uint8_t*>(base_ptr)), num_pages_(num_pages), page_bytes_(page_bytes) {}

    void read_page_bytes(uint32_t page_id, void* dst, size_t byte_len) override {
        if (page_id >= num_pages_ || byte_len > page_bytes_) {
            throw std::out_of_range("BailingBatchKvAdapter::read_page_bytes out of range");
        }
        std::memcpy(dst, base_ + size_t(page_id) * page_bytes_, byte_len);
    }

    void write_page_bytes(uint32_t page_id, const void* src, size_t byte_len) override {
        if (page_id >= num_pages_ || byte_len > page_bytes_) {
            throw std::out_of_range("BailingBatchKvAdapter::write_page_bytes out of range");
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

struct BatchLayerWeights {
    bool is_mla = false;
    bool is_moe = false;
    uint32_t kda_idx = 0;
    uint32_t mla_idx = 0;

    LoadedTensor input_norm;
    LoadedTensor post_attn_norm;

    LoadedTensor qkvfgb_w, qkvfgb_la, qkvfgb_lb;
    BailingLoraAdapter qkvfgb_lora;
    LoadedTensor qkv_conv_w, a_log, dt_bias, o_norm;
    LoadedTensor o_proj_w, o_proj_la, o_proj_lb;
    BailingLoraAdapter o_proj_lora;

    LoadedTensor qkv_a_w, qa_norm, kva_norm;
    LoadedTensor q_b_w, q_b_la, q_b_lb;
    BailingLoraAdapter q_b_lora;
    LoadedTensor kv_b_uk_t, kv_b_uv, g_proj;
    LoadedTensor dense_w, dense_la, dense_lb;
    BailingLoraAdapter dense_lora;

    LoadedTensor mlp_gu_w, mlp_gu_la, mlp_gu_lb;
    BailingLoraAdapter mlp_gu_lora;
    LoadedTensor mlp_dn_w, mlp_dn_la, mlp_dn_lb;
    BailingLoraAdapter mlp_dn_lora;

    LoadedTensor sh_gu_w, sh_dn_w;
    LoadedTensor gate_w, expert_bias;
    LoadedTensor experts_gu_w, experts_dn_w;
};

} // namespace

// ============================================================================
// 1. BailingBatchEngine (Continuous Batching C=1..32 on Metal 4.1)
// ============================================================================

struct BailingBatchEngine::Impl {
    ServerEngineConfig cfg;
    BailingConfig mcfg;
    std::unique_ptr<MetalContext> ctx;
    HmqModelLoader loader;
    BailingTokenizer tokenizer;
    std::unique_ptr<BailingKernelDispatcher> kd;

    LoadedTensor embed_w;
    LoadedTensor final_norm_w;
    LoadedTensor lm_head_w;
    std::vector<BatchLayerWeights> layers;

    uint32_t max_slots = 8;
    uint32_t max_seq_len = 32768;
    uint32_t max_pages = 512;
    uint32_t kv_pool_pages = 2048;
    uint32_t max_m = 2048;
    float mla_attn_scale = 1.0f / std::sqrt(192.0f);

    // Persistent multi-slot GPU pools
    id<MTLBuffer> kv_pool_buf = nil;       // [kv_pool_pages, 6, 64, 576] BF16
    id<MTLBuffer> page_tables_buf = nil;   // [max_slots, max_pages] int32
    std::vector<uint32_t> disjoint_pages_written;
    id<MTLBuffer> kda_conv_pool[2] = {nil, nil}; // Double-buffered ping-pong [max_slots, 18, 6144, 3] BF16
    std::vector<uint8_t> slot_conv_bank;
    id<MTLBuffer> kda_state_pool = nil;    // [max_slots, 18, 16, 128, 128] FP32
    // Lazy-allocated exact KDA snapshot pools for zero-cost N-gram speculative decode (32 pooled snapshots)
    id<MTLBuffer> kda_spec_conv_pool = nil;  // [32, 18, 6144, 3] BF16 (21.2 MB Private)
    id<MTLBuffer> kda_spec_state_pool = nil; // [32, 18, 16, 128, 128] FP32 (604 MB Private)
    id<MTLBuffer> kda_spec_descs_buf = nil;  // [32] KdaSpecSlotDescHost Shared
    std::vector<int32_t> slot_spec_snap_base;
    std::vector<uint32_t> slot_spec_k_cap;
    std::vector<uint32_t> slot_spec_cooldown;
    std::vector<uint32_t> slot_spec_miss_streak;
    std::vector<RollingNgramIndex> slot_ngram_index;
    std::vector<PendingKdaRollback> pending_rollbacks;
    size_t sc_moe_slot_out_bytes = 0;

    // Dynamic batch inputs & activation arena (sized for max_m)
    uint32_t max_verify_rows = 32;
    id<MTLBuffer> tok_ids_buf = nil;       // [max_m] int32
    id<MTLBuffer> pos_buf = nil;           // [max_m] int32
    id<MTLBuffer> slot_ids_buf = nil;      // [max_m] int32
    id<MTLBuffer> packed_kda_slot_ids_buf = nil; // [max_slots] int32: (slot_id | (bank_in << 16))
    id<MTLBuffer> seq_lens_buf = nil;      // [max_slots] int32
    id<MTLBuffer> h_buf = nil;
    id<MTLBuffer> norm_buf = nil;
    id<MTLBuffer> blk_buf = nil;
    id<MTLBuffer> qkvfgb_buf = nil;
    id<MTLBuffer> qkv_conv_buf = nil;
    id<MTLBuffer> kda_core_buf = nil;
    id<MTLBuffer> attn_out_in_buf = nil;
    id<MTLBuffer> mla_qkv_a_buf = nil;
    id<MTLBuffer> mla_qa_norm_buf = nil;
    id<MTLBuffer> mla_qb_buf = nil;
    id<MTLBuffer> mla_q_lat_buf = nil;
    id<MTLBuffer> mla_o_lat_buf = nil;
    id<MTLBuffer> mla_g_gate_buf = nil;
    id<MTLBuffer> mla_part_o_buf = nil;    // [max_slots, 16, 32, 512] FP32
    id<MTLBuffer> mla_part_ml_buf = nil;   // [max_slots, 16, 32] float2
    id<MTLBuffer> logits_buf = nil;        // [max_verify_rows, vocab_size] FP32
    id<MTLBuffer> argmax_ids_buf = nil;    // [max_verify_rows] int32
    id<MTLBuffer> argmax_vals_buf = nil;   // [max_verify_rows] float
    id<MTLBuffer> row_inv_temps_buf = nil; // [max_verify_rows] float
    id<MTLBuffer> topk_ids_buf = nil;      // [max_verify_rows, 64] int32
    id<MTLBuffer> topk_vals_buf = nil;     // [max_verify_rows, 64] float
    id<MTLBuffer> topk_counts_buf = nil;   // [max_verify_rows] uint32
    id<MTLBuffer> topk_exp_sums_buf = nil; // [max_verify_rows] float
    id<MTLBuffer> burst_out_tokens_buf = nil; // [32] int32 Shared
    id<MTLBuffer> burst_flags_buf = nil;      // [8] uint32 Shared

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
    id<MTLBuffer> sc_sh_gu = nil;
    id<MTLBuffer> sc_sh_mid = nil;
    id<MTLBuffer> sc_sh_out = nil;
    BailingScratchBuffers sc{};

    std::unique_ptr<BailingBatchKvAdapter> kv_adapter;
    std::unique_ptr<PrefixCache> prefix_cache;

    void bind_weights() {
        embed_w = loader.get_tensor("model.word_embeddings.weight");
        final_norm_w = loader.get_tensor("model.norm.weight");
        lm_head_w = loader.get_tensor("lm_head.weight");

        const uint32_t n_layers = static_cast<uint32_t>(mcfg.num_hidden_layers);
        layers.resize(n_layers);
        uint32_t kda_i = 0, mla_i = 0;
        for (uint32_t l = 0; l < n_layers; ++l) {
            auto& lw = layers[l];
            const std::string p = "model.layers." + std::to_string(l) + ".";
            lw.is_mla = mcfg.is_mla_layer(static_cast<int>(l));
            lw.is_moe = (static_cast<int>(l) >= mcfg.first_k_dense_replace);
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
                lw.mlp_gu_lora = BailingLoraAdapter{&lw.mlp_gu_la, &lw.mlp_gu_lb, 2u, static_cast<uint32_t>(mcfg.intermediate_size), 2.0f};
                lw.mlp_dn_w = loader.get_tensor(p + "mlp.down_proj.weight");
                lw.mlp_dn_la = loader.get_tensor(p + "mlp.down_proj.lora_A");
                lw.mlp_dn_lb = loader.get_tensor(p + "mlp.down_proj.lora_B");
                lw.mlp_dn_lora = BailingLoraAdapter{&lw.mlp_dn_la, &lw.mlp_dn_lb, 1u, 0u, 2.0f};
            }
        }
    }

    void allocate_pools() {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx->mtl_device_raw();
        const uint32_t H = mcfg.hidden_size;
        const uint32_t I = mcfg.moe_intermediate_size;
        const uint32_t V = mcfg.vocab_size;

        kv_pool_buf       = alloc_shared(dev, size_t(kv_pool_pages) * kBailingKvPageBytes);
        page_tables_buf   = alloc_shared(dev, size_t(max_slots) * size_t(max_pages) * sizeof(int32_t));
        disjoint_pages_written.assign(max_slots, 0u);
        kda_conv_pool[0]  = alloc_shared(dev, size_t(max_slots) * kKdaConvSlotBytes);
        kda_conv_pool[1]  = alloc_shared(dev, size_t(max_slots) * kKdaConvSlotBytes);
        slot_conv_bank.assign(max_slots, 0u);
        slot_spec_snap_base.assign(max_slots, -1);
        slot_spec_k_cap.assign(max_slots, 4u);
        slot_spec_cooldown.assign(max_slots, 0u);
        slot_spec_miss_streak.assign(max_slots, 0u);
        slot_ngram_index.clear();
        slot_ngram_index.resize(max_slots);
        pending_rollbacks.clear();
        kda_state_pool    = alloc_shared(dev, size_t(max_slots) * kKdaStateSlotBytes);
        kda_spec_descs_buf = alloc_shared(dev, size_t(std::max<uint32_t>(max_slots, 36u)) * sizeof(KdaSpecSlotDescHost));
        max_verify_rows   = std::max<uint32_t>(max_slots, 36u);

        std::memset(page_tables_buf.contents, 0, size_t(max_slots) * size_t(max_pages) * sizeof(int32_t));
        std::memset(kda_conv_pool[0].contents, 0, size_t(max_slots) * kKdaConvSlotBytes);
        std::memset(kda_conv_pool[1].contents, 0, size_t(max_slots) * kKdaConvSlotBytes);
        std::memset(kda_state_pool.contents, 0, size_t(max_slots) * kKdaStateSlotBytes);

        tok_ids_buf             = alloc_shared(dev, size_t(max_m) * sizeof(int32_t));
        pos_buf                 = alloc_shared(dev, size_t(max_m) * sizeof(int32_t));
        slot_ids_buf            = alloc_shared(dev, size_t(max_m) * sizeof(int32_t));
        packed_kda_slot_ids_buf = alloc_shared(dev, size_t(max_slots) * sizeof(int32_t));
        seq_lens_buf            = alloc_shared(dev, size_t(max_slots) * sizeof(int32_t));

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
        const size_t mla_split_slots = std::max<size_t>(size_t(max_slots) * 32u, 160u);
        mla_part_o_buf    = alloc_private(dev, mla_split_slots * 16u * 512u * sizeof(float));
        mla_part_ml_buf   = alloc_private(dev, mla_split_slots * 16u * 2u * sizeof(float));
        logits_buf        = alloc_shared(dev, size_t(max_verify_rows) * size_t(V) * sizeof(float));
        argmax_ids_buf    = alloc_shared(dev, size_t(max_verify_rows) * sizeof(int32_t));
        argmax_vals_buf   = alloc_private(dev, size_t(max_verify_rows) * sizeof(float));
        row_inv_temps_buf = alloc_shared(dev, size_t(max_verify_rows) * sizeof(float));
        topk_ids_buf      = alloc_shared(dev, size_t(max_verify_rows) * kGpuTopKStride * sizeof(int32_t));
        topk_vals_buf     = alloc_shared(dev, size_t(max_verify_rows) * kGpuTopKStride * sizeof(float));
        topk_counts_buf   = alloc_shared(dev, size_t(max_verify_rows) * sizeof(uint32_t));
        topk_exp_sums_buf = alloc_shared(dev, size_t(max_verify_rows) * sizeof(float));
        burst_out_tokens_buf = alloc_shared(dev, 32u * sizeof(int32_t));
        burst_flags_buf      = alloc_shared(dev, 8u * sizeof(uint32_t));

        sc_lora_h          = alloc_private(dev, size_t(max_m) * 96u * sizeof(float));
        sc_w_bf16          = alloc_private(dev, size_t(10256u) * H * 2u);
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

    // Throws before changing anything when the request does not fit.
    void write_slot_page_table(uint32_t slot_id, uint64_t needed_tokens, std::span<const uint32_t> pages) {
        if (slot_id >= max_slots || needed_tokens > max_seq_len) {
            throw std::out_of_range("Edge0 KV request exceeds slot capacity");
        }
        auto* dst = static_cast<int32_t*>(page_tables_buf.contents) + size_t(slot_id) * size_t(max_pages);
        auto& written = disjoint_pages_written[slot_id];
        if (pages.empty()) {
            const uint32_t base = cfg.uncached_page_base(slot_id, needed_tokens);
            const uint32_t count = static_cast<uint32_t>((needed_tokens + kBailingKvPageTokens - 1u) / kBailingKvPageTokens);
            // The mapping survives slot reuse until an explicit page list replaces it.
            while (written < count) {
                dst[written] = static_cast<int32_t>(base + written);
                ++written;
            }
            return;
        }
        if (needed_tokens > uint64_t(pages.size()) * kBailingKvPageTokens) {
            throw std::out_of_range("Incomplete Edge0 KV page table");
        }
        const size_t n = std::min(pages.size(), size_t(max_pages));
        for (size_t i = 0; i < n; ++i) {
            if (pages[i] >= kv_pool_pages) throw std::out_of_range("Edge0 KV page outside pool");
        }
        written = 0;
        for (size_t i = 0; i < n; ++i) dst[i] = static_cast<int32_t>(pages[i]);
    }

    void cancel_pending_rollback(uint32_t slot_id) {
        pending_rollbacks.erase(
            std::remove_if(pending_rollbacks.begin(), pending_rollbacks.end(),
                           [slot_id](const PendingKdaRollback& rb) { return rb.slot_id == slot_id; }),
            pending_rollbacks.end());
    }

    // Encode deferred KDA rollback blits into the START of an existing CommandBuffer (0 extra sync CB!)
    void encode_pending_rollbacks(id<MTLCommandBuffer> cb) {
        if (pending_rollbacks.empty() || kda_spec_state_pool == nil || kda_spec_conv_pool == nil) {
            pending_rollbacks.clear();
            return;
        }
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        for (const auto& rb : pending_rollbacks) {
            [blit copyFromBuffer:kda_spec_state_pool
                    sourceOffset:size_t(rb.snap_slot) * kKdaStateSlotBytes
                        toBuffer:kda_state_pool
               destinationOffset:size_t(rb.slot_id) * kKdaStateSlotBytes
                            size:kKdaStateSlotBytes];
            [blit copyFromBuffer:kda_spec_conv_pool
                    sourceOffset:size_t(rb.snap_slot) * kKdaConvSlotBytes
                        toBuffer:kda_conv_pool[rb.target_bank]
               destinationOffset:size_t(rb.slot_id) * kKdaConvSlotBytes
                            size:kKdaConvSlotBytes];
        }
        [blit endEncoding];
        pending_rollbacks.clear();
    }

    void flush_pending_rollbacks_sync() {
        if (pending_rollbacks.empty()) return;
        id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)ctx->mtl_queue_raw();
        @autoreleasepool {
            id<MTLCommandBuffer> bcb = [queue commandBuffer];
            encode_pending_rollbacks(bcb);
            [bcb commit];
            [bcb waitUntilCompleted];
            if (bcb.status != MTLCommandBufferStatusCompleted) {
                std::string msg = bcb.error ? bcb.error.localizedDescription.UTF8String : "unknown";
                throw std::runtime_error("BailingBatchEngine Metal KDA rollback blit failed: " + msg);
            }
        }
    }
};

BailingBatchEngine::BailingBatchEngine() : impl_(std::make_unique<Impl>()) {}
BailingBatchEngine::~BailingBatchEngine() {
    if (impl_ && impl_->prefix_cache) impl_->prefix_cache->flush();
}

void BailingBatchEngine::init(const ServerEngineConfig& cfg) {
    impl_->cfg = cfg;
    impl_->cfg.mtp3_enabled = false;
    impl_->cfg.enable_lite_endpoint = false;
    impl_->max_slots = std::clamp<uint32_t>(cfg.max_slots, 1u, 32u);
    impl_->cfg.max_slots = impl_->max_slots;
    impl_->max_seq_len = std::max<uint32_t>(cfg.max_seq_len, 256u);
    impl_->cfg.max_seq_len = impl_->max_seq_len;
    impl_->max_m = std::max<uint32_t>(cfg.prefill_chunk, 512u);
    impl_->max_pages = (impl_->max_seq_len + kBailingKvPageTokens - 1u) / kBailingKvPageTokens;
    impl_->kv_pool_pages = std::max<uint32_t>(cfg.kv_pool_pages, impl_->max_pages);
    if (!cfg.enable_prefix_cache) {
        impl_->kv_pool_pages = std::max(impl_->kv_pool_pages, impl_->max_slots);
    }
    impl_->cfg.kv_pool_pages = impl_->kv_pool_pages;

    impl_->ctx = std::make_unique<MetalContext>(cfg.metallib_path);
    impl_->loader.load(*impl_->ctx, cfg.model_dir, false, false);
    if (!impl_->loader.manifest().is_bailing()) {
        throw std::runtime_error("BailingBatchEngine::init: model is not bailing_moe_v3");
    }
    impl_->mcfg = impl_->loader.manifest().bailing_config;
    impl_->mla_attn_scale = 1.0f / std::sqrt(static_cast<float>(
        impl_->mcfg.qk_nope_head_dim + impl_->mcfg.qk_rope_head_dim));

    impl_->tokenizer.load(cfg.model_dir);
    impl_->kd = std::make_unique<BailingKernelDispatcher>(*impl_->ctx);

    impl_->bind_weights();
    impl_->allocate_pools();

    if (cfg.enable_prefix_cache) {
        PrefixCacheConfig pcfg;
        pcfg.max_l1_pages = impl_->kv_pool_pages;
        pcfg.kv_page_bytes = kBailingKvPageBytes;
        pcfg.gdn_snapshot_budget = cfg.gdn_snapshot_budget;
        pcfg.anchor_interval = cfg.anchor_interval;
        pcfg.min_turn_anchor_seq_len = 512;
        pcfg.enable_l2 = true;
        pcfg.cache_dir = cfg.cache_dir.empty() ? default_bailing_cache_dir() : cfg.cache_dir;
        pcfg.max_l2_bytes = cfg.max_l2_bytes;
        pcfg.max_l2_anchor_ratio = 0.50;
        pcfg.namespace_fingerprint = compute_model_cache_fingerprint(
            impl_->loader.manifest(), cfg.fast_i8_prefill);

        impl_->kv_adapter = std::make_unique<BailingBatchKvAdapter>(
            impl_->kv_pool_buf.contents, impl_->kv_pool_pages, kBailingKvPageBytes);
        impl_->prefix_cache = std::make_unique<PrefixCache>(pcfg, impl_->kv_adapter.get());
    }

    if (cfg.warmup) {
        warmup();
    }
}

void BailingBatchEngine::warmup() {
    reset_slot(0);
    int32_t dummy = 1;
    uint32_t page0 = 0;
    PrefillChunkRequest req;
    req.slot_id = 0;
    req.past_len = 0;
    req.tokens = std::span<const int32_t>(&dummy, 1);
    req.kv_page_ids = std::span<const uint32_t>(&page0, 1);
    req.need_last_logits = true;
    (void)prefill_slot(req);
    reset_slot(0);
}

size_t BailingBatchEngine::vocab_size() const noexcept {
    return impl_->mcfg.vocab_size;
}

void BailingBatchEngine::reset_slot(uint32_t slot_id) {
    if (slot_id >= impl_->max_slots) return;
    impl_->cancel_pending_rollback(slot_id);
    impl_->slot_conv_bank[slot_id] = 0u;
    impl_->slot_spec_snap_base[slot_id] = -1;
    impl_->slot_spec_k_cap[slot_id] = 4u;
    impl_->slot_spec_cooldown[slot_id] = 0u;
    impl_->slot_spec_miss_streak[slot_id] = 0u;
    impl_->slot_ngram_index[slot_id].reset();
    std::memset(static_cast<uint8_t*>(impl_->kda_conv_pool[0].contents) + size_t(slot_id) * kKdaConvSlotBytes,
                0, kKdaConvSlotBytes);
    std::memset(static_cast<uint8_t*>(impl_->kda_conv_pool[1].contents) + size_t(slot_id) * kKdaConvSlotBytes,
                0, kKdaConvSlotBytes);
    std::memset(static_cast<uint8_t*>(impl_->kda_state_pool.contents) + size_t(slot_id) * kKdaStateSlotBytes,
                0, kKdaStateSlotBytes);
}

void BailingBatchEngine::release_slot(uint32_t slot_id) {
    if (slot_id >= impl_->max_slots) return;
    impl_->cancel_pending_rollback(slot_id);
    impl_->slot_spec_snap_base[slot_id] = -1;
    impl_->slot_spec_k_cap[slot_id] = 4u;
    impl_->slot_ngram_index[slot_id].reset();
}

PrefillChunkOutput BailingBatchEngine::prefill_slot(const PrefillChunkRequest& req) {
    PrefillChunkOutput out{};
    const uint32_t M = static_cast<uint32_t>(req.tokens.size());
    if (M == 0u) return out;
    if (req.slot_id >= impl_->max_slots) {
        throw std::out_of_range("BailingBatchEngine::prefill_slot: invalid slot_id");
    }
    if (M > impl_->max_m) {
        throw std::runtime_error("BailingBatchEngine::prefill_slot: chunk exceeds max_m");
    }

    impl_->write_slot_page_table(req.slot_id, uint64_t(req.past_len) + M, req.kv_page_ids);

    std::memcpy(impl_->tok_ids_buf.contents, req.tokens.data(), size_t(M) * sizeof(int32_t));
    auto* pos_ptr = static_cast<int32_t*>(impl_->pos_buf.contents);
    auto* slot_ptr = static_cast<int32_t*>(impl_->slot_ids_buf.contents);
    for (uint32_t i = 0; i < M; ++i) {
        pos_ptr[i] = static_cast<int32_t>(req.past_len + i);
        slot_ptr[i] = static_cast<int32_t>(req.slot_id);
    }
    static_cast<int32_t*>(impl_->seq_lens_buf.contents)[0] = static_cast<int32_t>(req.past_len + M);

    const uint32_t H = impl_->mcfg.hidden_size;
    const uint32_t V = impl_->mcfg.vocab_size;
    const uint64_t slot_conv_base = uint64_t(req.slot_id) * kKdaConvSlotBytes;
    const uint64_t slot_s_base = uint64_t(req.slot_id) * kKdaStateSlotBytes;

    id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)impl_->ctx->mtl_queue_raw();
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        impl_->encode_pending_rollbacks(cb);
        id<MTLComputeCommandEncoder> enc =
            [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        void* enc_raw = (__bridge void*)enc;

        impl_->kd->encode_embed_affine4(enc_raw, (__bridge void*)impl_->tok_ids_buf, 0, impl_->embed_w,
                                        (__bridge void*)impl_->h_buf, 0, M);
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        impl_->kd->encode_residual_add_rmsnorm(
            enc_raw, (__bridge void*)impl_->h_buf, 0, nullptr, 0,
            impl_->layers[0].input_norm, (__bridge void*)impl_->norm_buf, 0,
            M, H, false, impl_->mcfg.rms_norm_eps);
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        const uint32_t n_layers = static_cast<uint32_t>(impl_->mcfg.num_hidden_layers);
        for (uint32_t l = 0; l < n_layers; ++l) {
            const auto& lw = impl_->layers[l];

            if (!lw.is_mla) {
                const uint64_t c_off = slot_conv_base + uint64_t(lw.kda_idx) * kKdaConvLayerBytes;
                const uint64_t s_off = slot_s_base + uint64_t(lw.kda_idx) * kKdaStateLayerBytes;
                const uint8_t cur_bank = impl_->slot_conv_bank[req.slot_id];
                if (M == 1u) {
                    impl_->kd->encode_lora_a(enc_raw, (__bridge void*)impl_->norm_buf, 0, lw.qkvfgb_lora, impl_->sc.lora_h, 0, 1u);
                    impl_->kd->encode_affine4_lora_linear(
                        enc_raw, (__bridge void*)impl_->norm_buf, 0, lw.qkvfgb_w, nullptr,
                        nullptr, 0, impl_->sc.w_bf16, 0,
                        (__bridge void*)impl_->qkvfgb_buf, 0, nullptr, 0, 1u, false);
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                    impl_->kd->encode_kda_conv_delta_norm_gate_fused(
                        enc_raw, (__bridge void*)impl_->qkvfgb_buf, 0, lw.qkv_conv_w,
                        (__bridge void*)impl_->kda_conv_pool[cur_bank], c_off,
                        (__bridge void*)impl_->kda_conv_pool[cur_bank ^ 1u], c_off,
                        lw.a_log, lw.dt_bias, lw.o_norm, (__bridge void*)impl_->kda_state_pool, s_off,
                        (__bridge void*)impl_->attn_out_in_buf, 0,
                        impl_->mcfg.kda_lower_bound, impl_->mcfg.rms_norm_eps,
                        &lw.qkvfgb_lora, impl_->sc.lora_h, 0);
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                } else {
                    impl_->kd->encode_affine4_lora_linear(
                        enc_raw, (__bridge void*)impl_->norm_buf, 0, lw.qkvfgb_w, &lw.qkvfgb_lora,
                        impl_->sc.lora_h, 0, impl_->sc.w_bf16, 0,
                        (__bridge void*)impl_->qkvfgb_buf, 0, nullptr, 0, M, false);
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                    impl_->kd->encode_kda_conv1d_silu(
                        enc_raw, (__bridge void*)impl_->qkvfgb_buf, 0, lw.qkv_conv_w,
                        (__bridge void*)impl_->kda_conv_pool[cur_bank], c_off,
                        (__bridge void*)impl_->qkv_conv_buf, 0, M, 6144u, 10256u,
                        (__bridge void*)impl_->kda_conv_pool[cur_bank ^ 1u], c_off);
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                    impl_->kd->encode_kda_delta(
                        enc_raw, (__bridge void*)impl_->qkv_conv_buf, 0, (__bridge void*)impl_->qkvfgb_buf, 0,
                        lw.a_log, lw.dt_bias, (__bridge void*)impl_->kda_state_pool, s_off,
                        (__bridge void*)impl_->kda_core_buf, 0, M, true,
                        impl_->mcfg.kda_lower_bound, impl_->mcfg.rms_norm_eps,
                        impl_->sc.moe_slot_out, 0);
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                    impl_->kd->encode_kda_rmsnorm_sigmoid_gate(
                        enc_raw, (__bridge void*)impl_->kda_core_buf, 0, (__bridge void*)impl_->qkvfgb_buf, 0,
                        lw.o_norm, (__bridge void*)impl_->attn_out_in_buf, 0, M, impl_->mcfg.rms_norm_eps);
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }

                impl_->kd->encode_lora_a(enc_raw, (__bridge void*)impl_->attn_out_in_buf, 0, lw.o_proj_lora, impl_->sc.lora_h, 0, M);
                impl_->kd->encode_affine4_lora_linear(
                    enc_raw, (__bridge void*)impl_->attn_out_in_buf, 0, lw.o_proj_w, nullptr,
                    nullptr, 0, impl_->sc.w_bf16, 0,
                    (__bridge void*)impl_->blk_buf, 0, nullptr, 0, M, false);
            } else {
                impl_->kd->encode_bf16_linear(
                    enc_raw, (__bridge void*)impl_->norm_buf, 0, lw.g_proj,
                    (__bridge void*)impl_->mla_g_gate_buf, 0, nullptr, 0, M, false);
                impl_->kd->encode_affine4_lora_linear(
                    enc_raw, (__bridge void*)impl_->norm_buf, 0, lw.qkv_a_w, nullptr,
                    nullptr, 0, impl_->sc.w_bf16, 0,
                    (__bridge void*)impl_->mla_qkv_a_buf, 0, nullptr, 0, M, false);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                impl_->kd->encode_mla_prep_kv_q_q8(
                    enc_raw, (__bridge void*)impl_->mla_qkv_a_buf, 0, lw.qa_norm, lw.kva_norm,
                    (__bridge void*)impl_->pos_buf, 0, (__bridge void*)impl_->slot_ids_buf, 0,
                    (__bridge void*)impl_->page_tables_buf, 0, (__bridge void*)impl_->mla_qa_norm_buf, 0,
                    (__bridge void*)impl_->kv_pool_buf, 0,
                    M, lw.mla_idx, kBailingNumMlaLayers, impl_->max_pages,
                    static_cast<float>(impl_->mcfg.rope_theta), impl_->mcfg.rms_norm_eps,
                    &lw.q_b_la, impl_->sc.lora_h, 0);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                impl_->kd->encode_affine4_lora_linear(
                    enc_raw, (__bridge void*)impl_->mla_qa_norm_buf, 0, lw.q_b_w, &lw.q_b_lora,
                    impl_->sc.lora_h, 0, impl_->sc.w_bf16, 0,
                    (__bridge void*)impl_->mla_qb_buf, 0, nullptr, 0, M, false,
                    /*lora_a_precomputed=*/true);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                if (M >= 256u || (M >= 64u && req.past_len == 0u)) {
                    // Wave 5: Windowed Standard Non-Absorbed BF16 NAX FlashMLA (Q8_0 KV, past_len >= 0, 2.45x-2.65x faster!)
                    impl_->kd->encode_mla_flash_prefill_std_win_q8(
                        enc_raw, (__bridge void*)impl_->kv_pool_buf, 0, (__bridge void*)impl_->page_tables_buf, 0,
                        lw.kv_b_uk_t, lw.kv_b_uv, (__bridge void*)impl_->mla_qb_buf, 0,
                        (__bridge void*)impl_->pos_buf, 0, (__bridge void*)impl_->mla_g_gate_buf, 0,
                        (__bridge void*)impl_->mla_q_lat_buf, 0,
                        impl_->sc.w_bf16, 0,
                        impl_->sc.moe_slot_out, 0,
                        (__bridge void*)impl_->attn_out_in_buf, 0,
                        M, req.past_len, req.slot_id, lw.mla_idx, kBailingNumMlaLayers,
                        impl_->max_pages, impl_->mla_attn_scale,
                        static_cast<float>(impl_->mcfg.rope_theta));
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                } else {
                    impl_->kd->encode_mla_q_rope_absorb(
                        enc_raw, (__bridge void*)impl_->mla_qb_buf, 0, lw.kv_b_uk_t,
                        (__bridge void*)impl_->pos_buf, 0, (__bridge void*)impl_->mla_q_lat_buf, 0,
                        M, static_cast<float>(impl_->mcfg.rope_theta));
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                    if (M == 1u && req.past_len + 1u <= 256u) {
                        impl_->kd->encode_mla_latent_decode_short_out_gate_q8(
                            enc_raw, (__bridge void*)impl_->mla_q_lat_buf, 0,
                            (__bridge void*)impl_->kv_pool_buf, 0, (__bridge void*)impl_->seq_lens_buf, 0,
                            (__bridge void*)impl_->slot_ids_buf, 0, (__bridge void*)impl_->page_tables_buf, 0,
                            lw.kv_b_uv, (__bridge void*)impl_->mla_g_gate_buf, 0,
                            (__bridge void*)impl_->attn_out_in_buf, 0,
                            1u, lw.mla_idx, kBailingNumMlaLayers, impl_->max_pages, impl_->mla_attn_scale);
                        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    } else if (M == 1u) {
                        impl_->kd->encode_mla_latent_decode_nax_out_gate_q8(
                            enc_raw, (__bridge void*)impl_->mla_q_lat_buf, 0,
                            (__bridge void*)impl_->kv_pool_buf, 0, (__bridge void*)impl_->seq_lens_buf, 0,
                            (__bridge void*)impl_->slot_ids_buf, 0, (__bridge void*)impl_->page_tables_buf, 0,
                            (__bridge void*)impl_->mla_part_o_buf, 0, (__bridge void*)impl_->mla_part_ml_buf, 0,
                            lw.kv_b_uv, (__bridge void*)impl_->mla_g_gate_buf, 0,
                            (__bridge void*)impl_->attn_out_in_buf, 0,
                            1u, req.past_len + 1u, lw.mla_idx, kBailingNumMlaLayers,
                            impl_->max_pages, impl_->mla_attn_scale, 160u);
                        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    } else if (M <= 15u) {
                        impl_->kd->encode_mla_spec_verify_out_gate_q8(
                            enc_raw, (__bridge void*)impl_->mla_q_lat_buf, 0,
                            (__bridge void*)impl_->kv_pool_buf, 0, (__bridge void*)impl_->page_tables_buf, 0,
                            (__bridge void*)impl_->mla_o_lat_buf, 0,
                            impl_->sc.moe_slot_out, 0, impl_->sc_moe_slot_out_bytes,
                            impl_->sc.w_bf16, 20ull * 1024ull * 1024ull,
                            lw.kv_b_uv, (__bridge void*)impl_->mla_g_gate_buf, 0,
                            (__bridge void*)impl_->attn_out_in_buf, 0,
                            M, req.past_len, req.slot_id, lw.mla_idx, kBailingNumMlaLayers,
                            impl_->max_pages, impl_->mla_attn_scale);
                        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    } else {
                        impl_->kd->encode_mla_latent_prefill_nax_q8(
                            enc_raw, (__bridge void*)impl_->mla_q_lat_buf, 0,
                            (__bridge void*)impl_->kv_pool_buf, 0, (__bridge void*)impl_->page_tables_buf, 0,
                            (__bridge void*)impl_->mla_o_lat_buf, 0,
                            impl_->sc.w_bf16, 0,
                            impl_->sc.moe_slot_out, 0, impl_->sc_moe_slot_out_bytes,
                            impl_->sc.w_bf16, 20ull * 1024ull * 1024ull,
                            M, req.past_len, req.slot_id, lw.mla_idx, kBailingNumMlaLayers,
                            impl_->max_pages, impl_->mla_attn_scale);
                        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                        impl_->kd->encode_mla_out_proj_gate(
                            enc_raw, (__bridge void*)impl_->mla_o_lat_buf, 0, lw.kv_b_uv,
                            (__bridge void*)impl_->mla_g_gate_buf, 0, (__bridge void*)impl_->attn_out_in_buf, 0, M);
                        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    }
                }

                impl_->kd->encode_lora_a(enc_raw, (__bridge void*)impl_->attn_out_in_buf, 0, lw.dense_lora, impl_->sc.lora_h, 0, M);
                impl_->kd->encode_affine4_lora_linear(
                    enc_raw, (__bridge void*)impl_->attn_out_in_buf, 0, lw.dense_w, nullptr,
                    nullptr, 0, impl_->sc.w_bf16, 0,
                    (__bridge void*)impl_->blk_buf, 0, nullptr, 0, M, false);
            }

            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            const BailingLoraAdapter& attn_out_lora = lw.is_mla ? lw.dense_lora : lw.o_proj_lora;
            impl_->kd->encode_residual_add_lora_rmsnorm(
                enc_raw, (__bridge void*)impl_->h_buf, 0, (__bridge void*)impl_->blk_buf, 0,
                attn_out_lora, impl_->sc.lora_h, 0,
                lw.post_attn_norm, (__bridge void*)impl_->norm_buf, 0,
                M, H, impl_->mcfg.rms_norm_eps);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            const LoadedTensor& next_norm = (l + 1u < n_layers)
                                                ? impl_->layers[l + 1u].input_norm
                                                : impl_->final_norm_w;
            if (!lw.is_moe) {
                impl_->kd->encode_affine4_lora_linear(
                    enc_raw, (__bridge void*)impl_->norm_buf, 0, lw.mlp_gu_w, &lw.mlp_gu_lora,
                    impl_->sc.lora_h, 0, impl_->sc.w_bf16, 0,
                    (__bridge void*)impl_->qkvfgb_buf, 0, nullptr, 0, M, false);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                impl_->kd->encode_swiglu_split(
                    enc_raw, (__bridge void*)impl_->qkvfgb_buf, 0, (__bridge void*)impl_->qkv_conv_buf, 0,
                    M, impl_->mcfg.intermediate_size);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                impl_->kd->encode_lora_a(enc_raw, (__bridge void*)impl_->qkv_conv_buf, 0, lw.mlp_dn_lora, impl_->sc.lora_h, 0, M);
                impl_->kd->encode_affine4_lora_linear(
                    enc_raw, (__bridge void*)impl_->qkv_conv_buf, 0, lw.mlp_dn_w, nullptr,
                    nullptr, 0, impl_->sc.w_bf16, 0,
                    (__bridge void*)impl_->blk_buf, 0, nullptr, 0, M, false);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                impl_->kd->encode_residual_add_lora_rmsnorm(
                    enc_raw, (__bridge void*)impl_->h_buf, 0, (__bridge void*)impl_->blk_buf, 0,
                    lw.mlp_dn_lora, impl_->sc.lora_h, 0,
                    next_norm, (__bridge void*)impl_->norm_buf, 0,
                    M, H, impl_->mcfg.rms_norm_eps);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            } else {
                impl_->kd->encode_moe_with_shared_concurrent(
                    enc_raw, (__bridge void*)impl_->norm_buf, 0,
                    lw.sh_gu_w, lw.sh_dn_w, lw.gate_w, lw.expert_bias,
                    lw.experts_gu_w, lw.experts_dn_w,
                    (__bridge void*)impl_->blk_buf, 0, impl_->sc,
                    M, H, impl_->mcfg.moe_intermediate_size, impl_->mcfg.num_experts,
                    impl_->mcfg.num_experts_per_tok, impl_->mcfg.n_group, impl_->mcfg.topk_group,
                    impl_->mcfg.routed_scaling_factor, 8u,
                    (__bridge void*)impl_->h_buf, 0, &next_norm,
                    (__bridge void*)impl_->norm_buf, 0, impl_->mcfg.rms_norm_eps);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
        }

        if (req.need_last_logits) {
            const uint64_t last_h_off = uint64_t(M - 1u) * uint64_t(H) * sizeof(uint16_t);
            static_cast<float*>(impl_->row_inv_temps_buf.contents)[0] = req.gpu_inv_temp;
            impl_->kd->encode_affine4_lora_linear(
                enc_raw, (__bridge void*)impl_->norm_buf, last_h_off, impl_->lm_head_w, nullptr,
                nullptr, 0, impl_->sc.w_bf16, 0,
                nullptr, 0, (__bridge void*)impl_->logits_buf, 0, 1u, true);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            if (req.gpu_inv_temp > 0.0f) {
                const uint32_t cap = (req.gpu_top_k > 0 && req.gpu_top_k <= int32_t(kGpuTopKStride))
                                         ? static_cast<uint32_t>(req.gpu_top_k)
                                         : kGpuTopKStride;
                impl_->kd->encode_topk64_softmax_f32(
                    enc_raw, (__bridge void*)impl_->logits_buf, 0,
                    (__bridge void*)impl_->row_inv_temps_buf, 0,
                    (__bridge void*)impl_->topk_ids_buf, 0,
                    (__bridge void*)impl_->topk_vals_buf, 0,
                    (__bridge void*)impl_->topk_counts_buf, 0,
                    (__bridge void*)impl_->topk_exp_sums_buf, 0,
                    (__bridge void*)impl_->argmax_ids_buf, 0,
                    1u, V, kGpuTopKStride, cap);
            } else {
                impl_->kd->encode_argmax_f32(
                    enc_raw, (__bridge void*)impl_->logits_buf, 0,
                    (__bridge void*)impl_->argmax_ids_buf, 0,
                    (__bridge void*)impl_->argmax_vals_buf, 0, 1u, V);
            }
        }

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            std::string msg = cb.error ? cb.error.localizedDescription.UTF8String : "unknown";
            throw std::runtime_error("BailingBatchEngine::prefill_slot Metal CB failed: " + msg);
        }
    }

    impl_->slot_conv_bank[req.slot_id] ^= 1u;

    if (req.need_last_logits) {
        out.last_logits_view = static_cast<const float*>(impl_->logits_buf.contents);
        out.last_logits_vocab = V;
        out.last_argmax = static_cast<const int32_t*>(impl_->argmax_ids_buf.contents)[0];
        if (req.gpu_inv_temp > 0.0f) {
            const uint32_t cnt = static_cast<const uint32_t*>(impl_->topk_counts_buf.contents)[0];
            if (cnt > 0u && cnt <= kGpuTopKStride) {
                const int32_t* ids_p = static_cast<const int32_t*>(impl_->topk_ids_buf.contents);
                const float* vals_p = static_cast<const float*>(impl_->topk_vals_buf.contents);
                out.last_topk_ids.assign(ids_p, ids_p + cnt);
                out.last_topk_vals.assign(vals_p, vals_p + cnt);
                out.last_exp_sum = static_cast<const float*>(impl_->topk_exp_sums_buf.contents)[0];
            }
        }
    }
    return out;
}

std::vector<DecodeVerifySlotOutput> BailingBatchEngine::decode_verify_batch(
    std::span<const DecodeVerifySlotInput> slots
) {
    const uint32_t C = static_cast<uint32_t>(slots.size());
    std::vector<DecodeVerifySlotOutput> outs(C);
    if (C == 0u) return outs;
    if (C > impl_->max_slots) {
        throw std::runtime_error("BailingBatchEngine::decode_verify_batch: C exceeds max_slots");
    }

    uint32_t total_M = 0u;
    uint32_t total_snaps = 0u;
    bool has_any_draft = false;
    bool any_stochastic = false;
    std::vector<uint32_t> slice_off(C, 0u);
    std::vector<uint32_t> slice_len(C, 1u);
    std::vector<uint32_t> slice_snap_base(C, 0u);
    for (uint32_t i = 0; i < C; ++i) {
        const uint32_t k = static_cast<uint32_t>(std::min<size_t>(slots[i].draft_tokens.size(), kMaxSpecDrafts));
        slice_off[i] = total_M;
        slice_len[i] = 1u + k;
        slice_snap_base[i] = total_snaps;
        total_M += slice_len[i];
        total_snaps += k;
        if (k > 0u) has_any_draft = true;
        if (slots[i].gpu_inv_temp > 0.0f) any_stochastic = true;
    }
    if (total_M > impl_->max_verify_rows || (has_any_draft && (C > kMaxSpecBatchSlots || total_snaps > kMaxSpecSnapshots))) {
        throw std::runtime_error("BailingBatchEngine::decode_verify_batch: speculative batch exceeds capacity");
    }

    if (has_any_draft && impl_->kda_spec_conv_pool == nil) {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)impl_->ctx->mtl_device_raw();
        impl_->kda_spec_conv_pool =
            alloc_private(dev, size_t(kMaxSpecSnapshots) * kKdaConvSlotBytes);
        impl_->kda_spec_state_pool =
            alloc_private(dev, size_t(kMaxSpecSnapshots) * kKdaStateSlotBytes);
    }

    auto* tok_ptr  = static_cast<int32_t*>(impl_->tok_ids_buf.contents);
    auto* pos_ptr  = static_cast<int32_t*>(impl_->pos_buf.contents);
    auto* sid_ptr  = static_cast<int32_t*>(impl_->slot_ids_buf.contents);
    auto* pk_ptr   = static_cast<int32_t*>(impl_->packed_kda_slot_ids_buf.contents);
    auto* len_ptr  = static_cast<int32_t*>(impl_->seq_lens_buf.contents);
    auto* invt_ptr = static_cast<float*>(impl_->row_inv_temps_buf.contents);
    auto* desc_ptr = static_cast<KdaSpecSlotDescHost*>(impl_->kda_spec_descs_buf.contents);

    uint32_t max_seq_in_batch = 1u;
    for (uint32_t i = 0; i < C; ++i) {
        const auto& sl = slots[i];
        const uint32_t m_i = slice_len[i];
        impl_->write_slot_page_table(sl.slot_id, uint64_t(sl.past_len) + m_i, sl.kv_page_ids);
        const uint32_t off = slice_off[i];
        tok_ptr[off] = sl.committed_token;
        pos_ptr[off] = static_cast<int32_t>(sl.past_len);
        sid_ptr[off] = static_cast<int32_t>(sl.slot_id);
        invt_ptr[off] = sl.gpu_inv_temp;
        for (uint32_t j = 1u; j < m_i; ++j) {
            tok_ptr[off + j] = sl.draft_tokens[j - 1u];
            pos_ptr[off + j] = static_cast<int32_t>(sl.past_len + j);
            sid_ptr[off + j] = static_cast<int32_t>(sl.slot_id);
            invt_ptr[off + j] = sl.gpu_inv_temp;
        }
        const uint32_t bank_in = uint32_t(impl_->slot_conv_bank[sl.slot_id]);
        pk_ptr[i] = static_cast<int32_t>(sl.slot_id | (bank_in << 16u));
        desc_ptr[i] = KdaSpecSlotDescHost{off, m_i, sl.slot_id, bank_in, slice_snap_base[i], 0u};
        impl_->slot_spec_snap_base[sl.slot_id] = (m_i > 1u) ? static_cast<int32_t>(slice_snap_base[i]) : -1;
        const uint32_t slen = sl.past_len + m_i;
        len_ptr[i] = static_cast<int32_t>(slen);
        max_seq_in_batch = std::max(max_seq_in_batch, slen);
    }

    const uint32_t H = impl_->mcfg.hidden_size;
    const uint32_t V = impl_->mcfg.vocab_size;

    id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)impl_->ctx->mtl_queue_raw();
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        impl_->encode_pending_rollbacks(cb);
        id<MTLComputeCommandEncoder> enc =
            [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        void* enc_raw = (__bridge void*)enc;

        impl_->kd->encode_embed_affine4(enc_raw, (__bridge void*)impl_->tok_ids_buf, 0, impl_->embed_w,
                                        (__bridge void*)impl_->h_buf, 0, total_M);
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        impl_->kd->encode_residual_add_rmsnorm(
            enc_raw, (__bridge void*)impl_->h_buf, 0, nullptr, 0,
            impl_->layers[0].input_norm, (__bridge void*)impl_->norm_buf, 0,
            total_M, H, false, impl_->mcfg.rms_norm_eps);
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        const uint32_t n_layers = static_cast<uint32_t>(impl_->mcfg.num_hidden_layers);
        for (uint32_t l = 0; l < n_layers; ++l) {
            const auto& lw = impl_->layers[l];

            if (!lw.is_mla) {
                const uint64_t conv_layer_off = uint64_t(lw.kda_idx) * kKdaConvLayerBytes;
                const uint64_t s_layer_off = uint64_t(lw.kda_idx) * kKdaStateLayerBytes;
                if (!has_any_draft && C == 1u) {
                    // C=1, K=0: Overlap qkvfgb.lora_A || qkvfgb W@x + 1-kernel fused KDA Conv+Delta+Norm+Gate+ALL 6 LoRA-B!
                    const uint32_t sid0 = slots[0].slot_id;
                    const uint8_t cur_bank0 = impl_->slot_conv_bank[sid0];
                    const uint64_t c_off0 = uint64_t(sid0) * kKdaConvSlotBytes + conv_layer_off;
                    const uint64_t s_off0 = uint64_t(sid0) * kKdaStateSlotBytes + s_layer_off;
                    impl_->kd->encode_lora_a(enc_raw, (__bridge void*)impl_->norm_buf, 0, lw.qkvfgb_lora, impl_->sc.lora_h, 0, 1u);
                    impl_->kd->encode_affine4_lora_linear(
                        enc_raw, (__bridge void*)impl_->norm_buf, 0, lw.qkvfgb_w, nullptr,
                        nullptr, 0, impl_->sc.w_bf16, 0,
                        (__bridge void*)impl_->qkvfgb_buf, 0, nullptr, 0, 1u, false);
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                    impl_->kd->encode_kda_conv_delta_norm_gate_fused(
                        enc_raw, (__bridge void*)impl_->qkvfgb_buf, 0, lw.qkv_conv_w,
                        (__bridge void*)impl_->kda_conv_pool[cur_bank0], c_off0,
                        (__bridge void*)impl_->kda_conv_pool[cur_bank0 ^ 1u], c_off0,
                        lw.a_log, lw.dt_bias, lw.o_norm,
                        (__bridge void*)impl_->kda_state_pool, s_off0,
                        (__bridge void*)impl_->attn_out_in_buf, 0,
                        impl_->mcfg.kda_lower_bound, impl_->mcfg.rms_norm_eps,
                        &lw.qkvfgb_lora, impl_->sc.lora_h, 0);
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                } else if (!has_any_draft) {
                    // C=2..32, K=0: Fused NAX_m16_lora + 1-kernel fused batched KDA Conv+Delta+Norm+Gate!
                    impl_->kd->encode_affine4_lora_linear(
                        enc_raw, (__bridge void*)impl_->norm_buf, 0, lw.qkvfgb_w, &lw.qkvfgb_lora,
                        impl_->sc.lora_h, 0, impl_->sc.w_bf16, 0,
                        (__bridge void*)impl_->qkvfgb_buf, 0, nullptr, 0, C, false);
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                    impl_->kd->encode_kda_conv_delta_norm_gate_fused_batched(
                        enc_raw, (__bridge void*)impl_->qkvfgb_buf, 0, lw.qkv_conv_w,
                        (__bridge void*)impl_->kda_conv_pool[0], conv_layer_off,
                        (__bridge void*)impl_->kda_conv_pool[1], conv_layer_off,
                        lw.a_log, lw.dt_bias, lw.o_norm,
                        (__bridge void*)impl_->kda_state_pool, s_layer_off,
                        (__bridge void*)impl_->packed_kda_slot_ids_buf, 0,
                        (__bridge void*)impl_->attn_out_in_buf, 0,
                        C, static_cast<uint32_t>(kKdaConvSlotElems),
                        static_cast<uint32_t>(kKdaStateSlotElems),
                        impl_->mcfg.kda_lower_bound, impl_->mcfg.rms_norm_eps);
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                } else {
                    // Wave 4 Track 4D: Speculative multi-token KDA with exact per-step snapshots!
                    impl_->kd->encode_affine4_lora_linear(
                        enc_raw, (__bridge void*)impl_->norm_buf, 0, lw.qkvfgb_w, &lw.qkvfgb_lora,
                        impl_->sc.lora_h, 0, impl_->sc.w_bf16, 0,
                        (__bridge void*)impl_->qkvfgb_buf, 0, nullptr, 0, total_M, false);
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                    impl_->kd->encode_kda_conv1d_silu_spec_batched(
                        enc_raw, (__bridge void*)impl_->qkvfgb_buf, 0, lw.qkv_conv_w,
                        (__bridge void*)impl_->kda_conv_pool[0], conv_layer_off,
                        (__bridge void*)impl_->kda_conv_pool[1], conv_layer_off,
                        (__bridge void*)impl_->kda_spec_conv_pool, conv_layer_off,
                        (__bridge void*)impl_->kda_spec_descs_buf, 0,
                        (__bridge void*)impl_->qkv_conv_buf, 0,
                        C, static_cast<uint32_t>(kKdaConvSlotElems), 6144u, 10256u);
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                    impl_->kd->encode_kda_delta_spec_batched(
                        enc_raw, (__bridge void*)impl_->qkv_conv_buf, 0, (__bridge void*)impl_->qkvfgb_buf, 0,
                        lw.a_log, lw.dt_bias,
                        (__bridge void*)impl_->kda_state_pool, s_layer_off,
                        (__bridge void*)impl_->kda_spec_state_pool, s_layer_off,
                        (__bridge void*)impl_->kda_spec_descs_buf, 0,
                        (__bridge void*)impl_->kda_core_buf, 0,
                        C, static_cast<uint32_t>(kKdaStateSlotElems),
                        impl_->mcfg.kda_lower_bound, impl_->mcfg.rms_norm_eps);
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                    impl_->kd->encode_kda_rmsnorm_sigmoid_gate(
                        enc_raw, (__bridge void*)impl_->kda_core_buf, 0, (__bridge void*)impl_->qkvfgb_buf, 0,
                        lw.o_norm, (__bridge void*)impl_->attn_out_in_buf, 0, total_M, impl_->mcfg.rms_norm_eps);
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }

                impl_->kd->encode_lora_a(enc_raw, (__bridge void*)impl_->attn_out_in_buf, 0, lw.o_proj_lora, impl_->sc.lora_h, 0, total_M);
                impl_->kd->encode_affine4_lora_linear(
                    enc_raw, (__bridge void*)impl_->attn_out_in_buf, 0, lw.o_proj_w, nullptr,
                    nullptr, 0, impl_->sc.w_bf16, 0,
                    (__bridge void*)impl_->blk_buf, 0, nullptr, 0, total_M, false);
            } else {
                impl_->kd->encode_bf16_linear(
                    enc_raw, (__bridge void*)impl_->norm_buf, 0, lw.g_proj,
                    (__bridge void*)impl_->mla_g_gate_buf, 0, nullptr, 0, total_M, false);
                impl_->kd->encode_affine4_lora_linear(
                    enc_raw, (__bridge void*)impl_->norm_buf, 0, lw.qkv_a_w, nullptr,
                    nullptr, 0, impl_->sc.w_bf16, 0,
                    (__bridge void*)impl_->mla_qkv_a_buf, 0, nullptr, 0, total_M, false);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                impl_->kd->encode_mla_prep_kv_q_q8(
                    enc_raw, (__bridge void*)impl_->mla_qkv_a_buf, 0, lw.qa_norm, lw.kva_norm,
                    (__bridge void*)impl_->pos_buf, 0, (__bridge void*)impl_->slot_ids_buf, 0,
                    (__bridge void*)impl_->page_tables_buf, 0, (__bridge void*)impl_->mla_qa_norm_buf, 0,
                    (__bridge void*)impl_->kv_pool_buf, 0,
                    total_M, lw.mla_idx, kBailingNumMlaLayers, impl_->max_pages,
                    static_cast<float>(impl_->mcfg.rope_theta), impl_->mcfg.rms_norm_eps,
                    &lw.q_b_la, impl_->sc.lora_h, 0);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                impl_->kd->encode_affine4_lora_linear(
                    enc_raw, (__bridge void*)impl_->mla_qa_norm_buf, 0, lw.q_b_w, &lw.q_b_lora,
                    impl_->sc.lora_h, 0, impl_->sc.w_bf16, 0,
                    (__bridge void*)impl_->mla_qb_buf, 0, nullptr, 0, total_M, false,
                    /*lora_a_precomputed=*/true);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                impl_->kd->encode_mla_q_rope_absorb(
                    enc_raw, (__bridge void*)impl_->mla_qb_buf, 0, lw.kv_b_uk_t,
                    (__bridge void*)impl_->pos_buf, 0, (__bridge void*)impl_->mla_q_lat_buf, 0,
                    total_M, static_cast<float>(impl_->mcfg.rope_theta));
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                if (!has_any_draft && max_seq_in_batch <= 256u) {
                    impl_->kd->encode_mla_latent_decode_short_out_gate_q8(
                        enc_raw, (__bridge void*)impl_->mla_q_lat_buf, 0,
                        (__bridge void*)impl_->kv_pool_buf, 0, (__bridge void*)impl_->seq_lens_buf, 0,
                        (__bridge void*)impl_->slot_ids_buf, 0, (__bridge void*)impl_->page_tables_buf, 0,
                        lw.kv_b_uv, (__bridge void*)impl_->mla_g_gate_buf, 0,
                        (__bridge void*)impl_->attn_out_in_buf, 0,
                        C, lw.mla_idx, kBailingNumMlaLayers, impl_->max_pages, impl_->mla_attn_scale);
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                } else if (!has_any_draft) {
                    // Wave 5 Q8_0 Mixed-Precision NAX Split-K (sp=160/C resonance!) + Fused W_uv Out-Proj + Gate!
                    impl_->kd->encode_mla_latent_decode_nax_out_gate_q8(
                        enc_raw, (__bridge void*)impl_->mla_q_lat_buf, 0,
                        (__bridge void*)impl_->kv_pool_buf, 0, (__bridge void*)impl_->seq_lens_buf, 0,
                        (__bridge void*)impl_->slot_ids_buf, 0, (__bridge void*)impl_->page_tables_buf, 0,
                        (__bridge void*)impl_->mla_part_o_buf, 0, (__bridge void*)impl_->mla_part_ml_buf, 0,
                        lw.kv_b_uv, (__bridge void*)impl_->mla_g_gate_buf, 0,
                        (__bridge void*)impl_->attn_out_in_buf, 0,
                        C, max_seq_in_batch, lw.mla_idx, kBailingNumMlaLayers,
                        impl_->max_pages, impl_->mla_attn_scale, 160u);
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                } else {
                    // Wave 5 Q8_0 Concurrent per-slot MLA verify (M_i = 1..11) + Fused W_uv Out-Proj + Sigmoid Gate!
                    for (uint32_t i = 0; i < C; ++i) {
                        const uint32_t m_i = slice_len[i];
                        const uint64_t q_off  = uint64_t(slice_off[i]) * 9216ull * sizeof(uint16_t);
                        const uint64_t o_off  = uint64_t(slice_off[i]) * 8192ull * sizeof(uint16_t);
                        const uint64_t g_off  = uint64_t(slice_off[i]) * 16ull * sizeof(uint16_t);
                        const uint64_t og_off = uint64_t(slice_off[i]) * 2048ull * sizeof(uint16_t);
                        if (m_i == 1u) {
                            if (slots[i].past_len + 1u <= 256u) {
                                impl_->kd->encode_mla_latent_decode_short_out_gate_q8(
                                    enc_raw, (__bridge void*)impl_->mla_q_lat_buf, q_off,
                                    (__bridge void*)impl_->kv_pool_buf, 0,
                                    (__bridge void*)impl_->seq_lens_buf, uint64_t(i) * sizeof(int32_t),
                                    (__bridge void*)impl_->slot_ids_buf, uint64_t(slice_off[i]) * sizeof(int32_t),
                                    (__bridge void*)impl_->page_tables_buf, 0,
                                    lw.kv_b_uv, (__bridge void*)impl_->mla_g_gate_buf, g_off,
                                    (__bridge void*)impl_->attn_out_in_buf, og_off,
                                    1u, lw.mla_idx, kBailingNumMlaLayers, impl_->max_pages, impl_->mla_attn_scale);
                            } else {
                                const uint64_t po_off = uint64_t(i) * 16ull * 32ull * 512ull * sizeof(float);
                                const uint64_t pml_off = uint64_t(i) * 16ull * 32ull * 2ull * sizeof(float);
                                impl_->kd->encode_mla_latent_decode_nax_out_gate_q8(
                                    enc_raw, (__bridge void*)impl_->mla_q_lat_buf, q_off,
                                    (__bridge void*)impl_->kv_pool_buf, 0,
                                    (__bridge void*)impl_->seq_lens_buf, uint64_t(i) * sizeof(int32_t),
                                    (__bridge void*)impl_->slot_ids_buf, uint64_t(slice_off[i]) * sizeof(int32_t),
                                    (__bridge void*)impl_->page_tables_buf, 0,
                                    (__bridge void*)impl_->mla_part_o_buf, po_off,
                                    (__bridge void*)impl_->mla_part_ml_buf, pml_off,
                                    lw.kv_b_uv, (__bridge void*)impl_->mla_g_gate_buf, g_off,
                                    (__bridge void*)impl_->attn_out_in_buf, og_off,
                                    1u, slots[i].past_len + 1u, lw.mla_idx, kBailingNumMlaLayers,
                                    impl_->max_pages, impl_->mla_attn_scale, 32u);
                            }
                        } else {
                            // Q8_0 Zero-Pack Split-K Paged BM=16 NAX + Fused W_uv Out-Proj + Gate (16 MiB disjoint slice!)
                            const uint64_t po_off = uint64_t(i) * 16ull * 1024ull * 1024ull;
                            const uint64_t pml_off = uint64_t(i) * 64ull * 1024ull;
                            impl_->kd->encode_mla_spec_verify_out_gate_q8(
                                enc_raw, (__bridge void*)impl_->mla_q_lat_buf, q_off,
                                (__bridge void*)impl_->kv_pool_buf, 0,
                                (__bridge void*)impl_->page_tables_buf, 0,
                                (__bridge void*)impl_->mla_o_lat_buf, o_off,
                                impl_->sc.moe_slot_out, po_off, 16ull * 1024ull * 1024ull,
                                impl_->sc.w_bf16, pml_off,
                                lw.kv_b_uv, (__bridge void*)impl_->mla_g_gate_buf, g_off,
                                (__bridge void*)impl_->attn_out_in_buf, og_off,
                                m_i, slots[i].past_len, slots[i].slot_id,
                                lw.mla_idx, kBailingNumMlaLayers, impl_->max_pages, impl_->mla_attn_scale);
                        }
                    }
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }

                impl_->kd->encode_lora_a(enc_raw, (__bridge void*)impl_->attn_out_in_buf, 0, lw.dense_lora, impl_->sc.lora_h, 0, total_M);
                impl_->kd->encode_affine4_lora_linear(
                    enc_raw, (__bridge void*)impl_->attn_out_in_buf, 0, lw.dense_w, nullptr,
                    nullptr, 0, impl_->sc.w_bf16, 0,
                    (__bridge void*)impl_->blk_buf, 0, nullptr, 0, total_M, false);
            }

            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            const BailingLoraAdapter& attn_out_lora = lw.is_mla ? lw.dense_lora : lw.o_proj_lora;
            impl_->kd->encode_residual_add_lora_rmsnorm(
                enc_raw, (__bridge void*)impl_->h_buf, 0, (__bridge void*)impl_->blk_buf, 0,
                attn_out_lora, impl_->sc.lora_h, 0,
                lw.post_attn_norm, (__bridge void*)impl_->norm_buf, 0,
                total_M, H, impl_->mcfg.rms_norm_eps);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            const LoadedTensor& next_norm = (l + 1u < n_layers)
                                                ? impl_->layers[l + 1u].input_norm
                                                : impl_->final_norm_w;
            if (!lw.is_moe) {
                impl_->kd->encode_affine4_lora_linear(
                    enc_raw, (__bridge void*)impl_->norm_buf, 0, lw.mlp_gu_w, &lw.mlp_gu_lora,
                    impl_->sc.lora_h, 0, impl_->sc.w_bf16, 0,
                    (__bridge void*)impl_->qkvfgb_buf, 0, nullptr, 0, total_M, false);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                impl_->kd->encode_swiglu_split(
                    enc_raw, (__bridge void*)impl_->qkvfgb_buf, 0, (__bridge void*)impl_->qkv_conv_buf, 0,
                    total_M, impl_->mcfg.intermediate_size);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                impl_->kd->encode_lora_a(enc_raw, (__bridge void*)impl_->qkv_conv_buf, 0, lw.mlp_dn_lora, impl_->sc.lora_h, 0, total_M);
                impl_->kd->encode_affine4_lora_linear(
                    enc_raw, (__bridge void*)impl_->qkv_conv_buf, 0, lw.mlp_dn_w, nullptr,
                    nullptr, 0, impl_->sc.w_bf16, 0,
                    (__bridge void*)impl_->blk_buf, 0, nullptr, 0, total_M, false);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                impl_->kd->encode_residual_add_lora_rmsnorm(
                    enc_raw, (__bridge void*)impl_->h_buf, 0, (__bridge void*)impl_->blk_buf, 0,
                    lw.mlp_dn_lora, impl_->sc.lora_h, 0,
                    next_norm, (__bridge void*)impl_->norm_buf, 0,
                    total_M, H, impl_->mcfg.rms_norm_eps);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            } else {
                impl_->kd->encode_moe_with_shared_concurrent(
                    enc_raw, (__bridge void*)impl_->norm_buf, 0,
                    lw.sh_gu_w, lw.sh_dn_w, lw.gate_w, lw.expert_bias,
                    lw.experts_gu_w, lw.experts_dn_w,
                    (__bridge void*)impl_->blk_buf, 0, impl_->sc,
                    total_M, H, impl_->mcfg.moe_intermediate_size, impl_->mcfg.num_experts,
                    impl_->mcfg.num_experts_per_tok, impl_->mcfg.n_group, impl_->mcfg.topk_group,
                    impl_->mcfg.routed_scaling_factor, 8u,
                    (__bridge void*)impl_->h_buf, 0, &next_norm,
                    (__bridge void*)impl_->norm_buf, 0, impl_->mcfg.rms_norm_eps);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
        }

        // Batched LM head + Exact GPU Top-64/Softmax/Argmax for all total_M rows!
        impl_->kd->encode_affine4_lora_linear(
            enc_raw, (__bridge void*)impl_->norm_buf, 0, impl_->lm_head_w, nullptr,
            nullptr, 0, impl_->sc.w_bf16, 0,
            nullptr, 0, (__bridge void*)impl_->logits_buf, 0, total_M, true);
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        if (any_stochastic) {
            impl_->kd->encode_topk64_softmax_f32(
                enc_raw, (__bridge void*)impl_->logits_buf, 0,
                (__bridge void*)impl_->row_inv_temps_buf, 0,
                (__bridge void*)impl_->topk_ids_buf, 0,
                (__bridge void*)impl_->topk_vals_buf, 0,
                (__bridge void*)impl_->topk_counts_buf, 0,
                (__bridge void*)impl_->topk_exp_sums_buf, 0,
                (__bridge void*)impl_->argmax_ids_buf, 0,
                total_M, V, kGpuTopKStride, kGpuTopKStride);
        } else {
            impl_->kd->encode_argmax_f32(
                enc_raw, (__bridge void*)impl_->logits_buf, 0,
                (__bridge void*)impl_->argmax_ids_buf, 0,
                (__bridge void*)impl_->argmax_vals_buf, 0, total_M, V);
        }

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            std::string msg = cb.error ? cb.error.localizedDescription.UTF8String : "unknown";
            throw std::runtime_error("BailingBatchEngine::decode_verify_batch Metal CB failed: " + msg);
        }
    }

    for (uint32_t i = 0; i < C; ++i) {
        impl_->slot_conv_bank[slots[i].slot_id] ^= 1u;
    }

    const float* logits_base   = static_cast<const float*>(impl_->logits_buf.contents);
    const int32_t* argmax_base = static_cast<const int32_t*>(impl_->argmax_ids_buf.contents);
    const int32_t* tk_ids_base = static_cast<const int32_t*>(impl_->topk_ids_buf.contents);
    const float* tk_vals_base  = static_cast<const float*>(impl_->topk_vals_buf.contents);
    const uint32_t* tk_cnt_base = static_cast<const uint32_t*>(impl_->topk_counts_buf.contents);
    const float* tk_es_base    = static_cast<const float*>(impl_->topk_exp_sums_buf.contents);

    for (uint32_t i = 0; i < C; ++i) {
        const uint32_t off = slice_off[i];
        const uint32_t m_i = slice_len[i];
        outs[i].slot_id = slots[i].slot_id;
        outs[i].target_logits_view = logits_base + size_t(off) * size_t(V);
        outs[i].target_logits_count = size_t(m_i) * size_t(V);
        outs[i].target_row_vocab = V;
        outs[i].target_argmax.assign(argmax_base + off, argmax_base + off + m_i);

        if (slots[i].gpu_inv_temp > 0.0f) {
            const uint32_t k_cap = (slots[i].gpu_top_k > 0 && slots[i].gpu_top_k <= int32_t(kGpuTopKStride))
                                       ? static_cast<uint32_t>(slots[i].gpu_top_k)
                                       : kGpuTopKStride;
            outs[i].target_topk_stride = kGpuTopKStride;
            outs[i].target_topk_ids.assign(
                tk_ids_base + size_t(off) * kGpuTopKStride,
                tk_ids_base + size_t(off + m_i) * kGpuTopKStride);
            outs[i].target_topk_vals.assign(
                tk_vals_base + size_t(off) * kGpuTopKStride,
                tk_vals_base + size_t(off + m_i) * kGpuTopKStride);
            outs[i].target_topk_counts.resize(m_i);
            outs[i].target_exp_sums.assign(tk_es_base + off, tk_es_base + off + m_i);
            for (uint32_t r = 0; r < m_i; ++r) {
                const uint32_t raw_cnt = tk_cnt_base[off + r];
                outs[i].target_topk_counts[r] = (raw_cnt > 0u) ? std::min(raw_cnt, k_cap) : 0u;
            }
        }
    }
    return outs;
}

uint32_t BailingBatchEngine::max_single_slot_burst_k() const noexcept {
    return 4u; // Wave 5 Track 5D: 4-token single-CB GPU burst (greedy + exact stochastic!)
}

DecodeBurstResult BailingBatchEngine::decode_burst_single(const DecodeBurstInput& req) {
    DecodeBurstResult res{};
    const uint32_t K = std::min<uint32_t>(req.burst_k, 16u);
    if (K == 0u || req.slot_id >= impl_->max_slots) return res;

    impl_->write_slot_page_table(req.slot_id, uint64_t(req.past_len) + K, req.kv_page_ids);
    static_cast<int32_t*>(impl_->tok_ids_buf.contents)[0] = req.committed_token;
    static_cast<int32_t*>(impl_->pos_buf.contents)[0] = static_cast<int32_t>(req.past_len);
    static_cast<int32_t*>(impl_->slot_ids_buf.contents)[0] = static_cast<int32_t>(req.slot_id);
    static_cast<int32_t*>(impl_->seq_lens_buf.contents)[0] = static_cast<int32_t>(req.past_len + 1u);
    std::memset(impl_->burst_flags_buf.contents, 0, 8u * sizeof(uint32_t));

    const uint32_t H = impl_->mcfg.hidden_size;
    const uint32_t n_layers = static_cast<uint32_t>(impl_->mcfg.num_hidden_layers);
    const uint64_t slot_conv_base = uint64_t(req.slot_id) * kKdaConvSlotBytes;
    const uint64_t slot_s_base = uint64_t(req.slot_id) * kKdaStateSlotBytes;
    const uint8_t start_bank = impl_->slot_conv_bank[req.slot_id];

    const float inv_temp = (req.sampling_params.temperature > 0.0f)
                               ? (1.0f / req.sampling_params.temperature)
                               : 0.0f;
    const uint32_t top_k = (req.sampling_params.top_k > 0)
                               ? static_cast<uint32_t>(req.sampling_params.top_k)
                               : 0u;
    const float top_p = req.sampling_params.top_p;

    id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)impl_->ctx->mtl_queue_raw();
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        impl_->encode_pending_rollbacks(cb);
        id<MTLComputeCommandEncoder> enc =
            [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        void* enc_raw = (__bridge void*)enc;

        for (uint32_t s = 0; s < K; ++s) {
            const uint8_t cur_bank = start_bank ^ uint8_t(s & 1u);
            const uint32_t cur_seq_len = req.past_len + 1u + s;

            impl_->kd->encode_embed_affine4(enc_raw, (__bridge void*)impl_->tok_ids_buf, 0, impl_->embed_w,
                                            (__bridge void*)impl_->h_buf, 0, 1u);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            impl_->kd->encode_residual_add_rmsnorm(
                enc_raw, (__bridge void*)impl_->h_buf, 0, nullptr, 0,
                impl_->layers[0].input_norm, (__bridge void*)impl_->norm_buf, 0,
                1u, H, false, impl_->mcfg.rms_norm_eps);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            for (uint32_t l = 0; l < n_layers; ++l) {
                const auto& lw = impl_->layers[l];
                if (!lw.is_mla) {
                    const uint64_t c_off = slot_conv_base + uint64_t(lw.kda_idx) * kKdaConvLayerBytes;
                    const uint64_t s_off = slot_s_base + uint64_t(lw.kda_idx) * kKdaStateLayerBytes;
                    impl_->kd->encode_lora_a(enc_raw, (__bridge void*)impl_->norm_buf, 0, lw.qkvfgb_lora, impl_->sc.lora_h, 0, 1u);
                    impl_->kd->encode_affine4_lora_linear(
                        enc_raw, (__bridge void*)impl_->norm_buf, 0, lw.qkvfgb_w, nullptr,
                        nullptr, 0, impl_->sc.w_bf16, 0,
                        (__bridge void*)impl_->qkvfgb_buf, 0, nullptr, 0, 1u, false);
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                    impl_->kd->encode_kda_conv_delta_norm_gate_fused(
                        enc_raw, (__bridge void*)impl_->qkvfgb_buf, 0, lw.qkv_conv_w,
                        (__bridge void*)impl_->kda_conv_pool[cur_bank], c_off,
                        (__bridge void*)impl_->kda_conv_pool[cur_bank ^ 1u], c_off,
                        lw.a_log, lw.dt_bias, lw.o_norm,
                        (__bridge void*)impl_->kda_state_pool, s_off,
                        (__bridge void*)impl_->attn_out_in_buf, 0,
                        impl_->mcfg.kda_lower_bound, impl_->mcfg.rms_norm_eps,
                        &lw.qkvfgb_lora, impl_->sc.lora_h, 0);
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                    impl_->kd->encode_lora_a(enc_raw, (__bridge void*)impl_->attn_out_in_buf, 0, lw.o_proj_lora, impl_->sc.lora_h, 0, 1u);
                    impl_->kd->encode_affine4_lora_linear(
                        enc_raw, (__bridge void*)impl_->attn_out_in_buf, 0, lw.o_proj_w, nullptr,
                        nullptr, 0, impl_->sc.w_bf16, 0,
                        (__bridge void*)impl_->blk_buf, 0, nullptr, 0, 1u, false);
                } else {
                    impl_->kd->encode_bf16_linear(
                        enc_raw, (__bridge void*)impl_->norm_buf, 0, lw.g_proj,
                        (__bridge void*)impl_->mla_g_gate_buf, 0, nullptr, 0, 1u, false);
                    impl_->kd->encode_affine4_lora_linear(
                        enc_raw, (__bridge void*)impl_->norm_buf, 0, lw.qkv_a_w, nullptr,
                        nullptr, 0, impl_->sc.w_bf16, 0,
                        (__bridge void*)impl_->mla_qkv_a_buf, 0, nullptr, 0, 1u, false);
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                    impl_->kd->encode_mla_prep_kv_q_q8(
                        enc_raw, (__bridge void*)impl_->mla_qkv_a_buf, 0, lw.qa_norm, lw.kva_norm,
                        (__bridge void*)impl_->pos_buf, 0, (__bridge void*)impl_->slot_ids_buf, 0,
                        (__bridge void*)impl_->page_tables_buf, 0, (__bridge void*)impl_->mla_qa_norm_buf, 0,
                        (__bridge void*)impl_->kv_pool_buf, 0,
                        1u, lw.mla_idx, kBailingNumMlaLayers, impl_->max_pages,
                        static_cast<float>(impl_->mcfg.rope_theta), impl_->mcfg.rms_norm_eps,
                        &lw.q_b_la, impl_->sc.lora_h, 0);
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                    impl_->kd->encode_affine4_lora_linear(
                        enc_raw, (__bridge void*)impl_->mla_qa_norm_buf, 0, lw.q_b_w, &lw.q_b_lora,
                        impl_->sc.lora_h, 0, impl_->sc.w_bf16, 0,
                        (__bridge void*)impl_->mla_qb_buf, 0, nullptr, 0, 1u, false,
                        /*lora_a_precomputed=*/true);
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                    impl_->kd->encode_mla_q_rope_absorb(
                        enc_raw, (__bridge void*)impl_->mla_qb_buf, 0, lw.kv_b_uk_t,
                        (__bridge void*)impl_->pos_buf, 0, (__bridge void*)impl_->mla_q_lat_buf, 0,
                        1u, static_cast<float>(impl_->mcfg.rope_theta));
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                    if (cur_seq_len <= 256u) {
                        impl_->kd->encode_mla_latent_decode_short_out_gate_q8(
                            enc_raw, (__bridge void*)impl_->mla_q_lat_buf, 0,
                            (__bridge void*)impl_->kv_pool_buf, 0, (__bridge void*)impl_->seq_lens_buf, 0,
                            (__bridge void*)impl_->slot_ids_buf, 0, (__bridge void*)impl_->page_tables_buf, 0,
                            lw.kv_b_uv, (__bridge void*)impl_->mla_g_gate_buf, 0,
                            (__bridge void*)impl_->attn_out_in_buf, 0,
                            1u, lw.mla_idx, kBailingNumMlaLayers, impl_->max_pages, impl_->mla_attn_scale);
                    } else {
                        impl_->kd->encode_mla_latent_decode_nax_out_gate_q8(
                            enc_raw, (__bridge void*)impl_->mla_q_lat_buf, 0,
                            (__bridge void*)impl_->kv_pool_buf, 0, (__bridge void*)impl_->seq_lens_buf, 0,
                            (__bridge void*)impl_->slot_ids_buf, 0, (__bridge void*)impl_->page_tables_buf, 0,
                            (__bridge void*)impl_->mla_part_o_buf, 0, (__bridge void*)impl_->mla_part_ml_buf, 0,
                            lw.kv_b_uv, (__bridge void*)impl_->mla_g_gate_buf, 0,
                            (__bridge void*)impl_->attn_out_in_buf, 0,
                            1u, cur_seq_len, lw.mla_idx, kBailingNumMlaLayers,
                            impl_->max_pages, impl_->mla_attn_scale, 160u);
                    }
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                    impl_->kd->encode_lora_a(enc_raw, (__bridge void*)impl_->attn_out_in_buf, 0, lw.dense_lora, impl_->sc.lora_h, 0, 1u);
                    impl_->kd->encode_affine4_lora_linear(
                        enc_raw, (__bridge void*)impl_->attn_out_in_buf, 0, lw.dense_w, nullptr,
                        nullptr, 0, impl_->sc.w_bf16, 0,
                        (__bridge void*)impl_->blk_buf, 0, nullptr, 0, 1u, false);
                }

                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                const BailingLoraAdapter& attn_out_lora = lw.is_mla ? lw.dense_lora : lw.o_proj_lora;
                impl_->kd->encode_residual_add_lora_rmsnorm(
                    enc_raw, (__bridge void*)impl_->h_buf, 0, (__bridge void*)impl_->blk_buf, 0,
                    attn_out_lora, impl_->sc.lora_h, 0,
                    lw.post_attn_norm, (__bridge void*)impl_->norm_buf, 0,
                    1u, H, impl_->mcfg.rms_norm_eps);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                const LoadedTensor& next_norm = (l + 1u < n_layers)
                                                    ? impl_->layers[l + 1u].input_norm
                                                    : impl_->final_norm_w;
                if (!lw.is_moe) {
                    impl_->kd->encode_affine4_lora_linear(
                        enc_raw, (__bridge void*)impl_->norm_buf, 0, lw.mlp_gu_w, &lw.mlp_gu_lora,
                        impl_->sc.lora_h, 0, impl_->sc.w_bf16, 0,
                        (__bridge void*)impl_->qkvfgb_buf, 0, nullptr, 0, 1u, false);
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    impl_->kd->encode_swiglu_split(
                        enc_raw, (__bridge void*)impl_->qkvfgb_buf, 0, (__bridge void*)impl_->qkv_conv_buf, 0,
                        1u, impl_->mcfg.intermediate_size);
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    impl_->kd->encode_lora_a(enc_raw, (__bridge void*)impl_->qkv_conv_buf, 0, lw.mlp_dn_lora, impl_->sc.lora_h, 0, 1u);
                    impl_->kd->encode_affine4_lora_linear(
                        enc_raw, (__bridge void*)impl_->qkv_conv_buf, 0, lw.mlp_dn_w, nullptr,
                        nullptr, 0, impl_->sc.w_bf16, 0,
                        (__bridge void*)impl_->blk_buf, 0, nullptr, 0, 1u, false);
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    impl_->kd->encode_residual_add_lora_rmsnorm(
                        enc_raw, (__bridge void*)impl_->h_buf, 0, (__bridge void*)impl_->blk_buf, 0,
                        lw.mlp_dn_lora, impl_->sc.lora_h, 0,
                        next_norm, (__bridge void*)impl_->norm_buf, 0,
                        1u, H, impl_->mcfg.rms_norm_eps);
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                } else {
                    impl_->kd->encode_moe_with_shared_concurrent(
                        enc_raw, (__bridge void*)impl_->norm_buf, 0,
                        lw.sh_gu_w, lw.sh_dn_w, lw.gate_w, lw.expert_bias,
                        lw.experts_gu_w, lw.experts_dn_w,
                        (__bridge void*)impl_->blk_buf, 0, impl_->sc,
                        1u, H, impl_->mcfg.moe_intermediate_size, impl_->mcfg.num_experts,
                        impl_->mcfg.num_experts_per_tok, impl_->mcfg.n_group, impl_->mcfg.topk_group,
                        impl_->mcfg.routed_scaling_factor, 8u,
                        (__bridge void*)impl_->h_buf, 0, &next_norm,
                        (__bridge void*)impl_->norm_buf, 0, impl_->mcfg.rms_norm_eps);
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }
            }

            // Fused M=1 LM-Head + Exact GPU Stochastic/Greedy Burst Sample & State Advance!
            impl_->kd->encode_lm_head_burst_sample_m1(
                enc_raw, (__bridge void*)impl_->norm_buf, 0, impl_->lm_head_w,
                (__bridge void*)impl_->logits_buf, 0,
                impl_->sc.w_bf16, 0,
                (__bridge void*)impl_->tok_ids_buf, 0,
                (__bridge void*)impl_->pos_buf, 0,
                (__bridge void*)impl_->seq_lens_buf, 0,
                (__bridge void*)impl_->burst_out_tokens_buf, 0,
                (__bridge void*)impl_->burst_flags_buf, 0,
                s, req.past_len, req.past_len + 1u,
                inv_temp, top_k, top_p, req.rng_seed);

            if (s + 1u < K) {
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
        }

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            std::string msg = cb.error ? cb.error.localizedDescription.UTF8String : "unknown";
            throw std::runtime_error("BailingBatchEngine::decode_burst_single Metal CB failed: " + msg);
        }
    }

    impl_->slot_conv_bank[req.slot_id] = start_bank ^ uint8_t(K & 1u);
    const auto* out_ptr = static_cast<const int32_t*>(impl_->burst_out_tokens_buf.contents);
    res.emitted_tokens.assign(out_ptr, out_ptr + K);
    return res;
}

void BailingBatchEngine::commit_slot_verify(
    uint32_t slot_id, uint32_t new_seq_len, uint32_t num_drafted, uint32_t num_accepted
) {
    CommitVerifySlotInput single[1] = {
        CommitVerifySlotInput{slot_id, new_seq_len, num_drafted, num_accepted}
    };
    commit_slots_verify_batch(single);
}

void BailingBatchEngine::commit_slots_verify_batch(std::span<const CommitVerifySlotInput> commits) {
    if (commits.empty()) return;

    for (const auto& c : commits) {
        if (c.slot_id >= impl_->max_slots) continue;
        if (c.num_drafted > 0u) {
            if (c.num_accepted == 0u) {
                impl_->slot_spec_k_cap[c.slot_id] = 4u;
                ++impl_->slot_spec_miss_streak[c.slot_id];
                if (impl_->slot_spec_miss_streak[c.slot_id] >= 2u) {
                    impl_->slot_spec_cooldown[c.slot_id] = 4u;
                    impl_->slot_spec_miss_streak[c.slot_id] = 0u;
                }
            } else {
                impl_->slot_spec_miss_streak[c.slot_id] = 0u;
                impl_->slot_spec_cooldown[c.slot_id] = 0u;
                // Wave 5 Track 5C: Adaptive K = 4 -> 6 -> 8 -> 10 on consecutive full accepts!
                if (c.num_accepted == c.num_drafted && c.num_drafted >= impl_->slot_spec_k_cap[c.slot_id]) {
                    impl_->slot_spec_k_cap[c.slot_id] = std::min<uint32_t>(impl_->slot_spec_k_cap[c.slot_id] + 2u, kMaxSpecDrafts);
                } else if (c.num_accepted + 2u < c.num_drafted) {
                    impl_->slot_spec_k_cap[c.slot_id] = std::max<uint32_t>(4u, impl_->slot_spec_k_cap[c.slot_id] - 2u);
                }
            }
            if (c.num_accepted < c.num_drafted) {
                const int32_t sbase = impl_->slot_spec_snap_base[c.slot_id];
                if (sbase >= 0 && uint32_t(sbase) + c.num_accepted < kMaxSpecSnapshots) {
                    // Wave 5 Track 5C: Deferred KDA rollback blit (0 extra sync CB / waitUntilCompleted!)
                    impl_->cancel_pending_rollback(c.slot_id);
                    impl_->pending_rollbacks.push_back(PendingKdaRollback{
                        c.slot_id,
                        uint32_t(sbase) + c.num_accepted,
                        impl_->slot_conv_bank[c.slot_id]
                    });
                }
            }
        }
        impl_->slot_spec_snap_base[c.slot_id] = -1;
    }
}

MtpDraftResult BailingBatchEngine::draft_mtp3(const DraftMtp3Request& req) {
    MtpDraftResult res{};
    if (req.slot_id >= impl_->max_slots || req.k < 2u) return res;
    if (impl_->slot_spec_cooldown[req.slot_id] > 0u) {
        --impl_->slot_spec_cooldown[req.slot_id];
        return res;
    }
    // Wave 5 Track 5C: Full-context (128K+) O(1) incremental rolling 3-gram index + Adaptive K=4..10!
    const uint32_t max_k = std::min<uint32_t>({req.k, impl_->slot_spec_k_cap[req.slot_id], kMaxSpecDrafts});
    const auto prop = impl_->slot_ngram_index[req.slot_id].propose(
        req.prompt_tokens, req.generated_tokens, max_k, 3u, 8u);
    if (prop.count < 2u) return res;

    res.draft_tokens.assign(prop.tokens, prop.tokens + prop.count);
    if (req.return_dists) {
        res.draft_dists.resize(prop.count);
        for (uint32_t i = 0; i < prop.count; ++i) {
            res.draft_dists[i].dense = false;
            res.draft_dists[i].ids = {prop.tokens[i]};
            res.draft_dists[i].probs = {1.0};
        }
    }
    return res;
}

std::vector<uint8_t> BailingBatchEngine::capture_gdn_anchor(uint32_t slot_id, uint32_t seq_len) {
    if (slot_id >= impl_->max_slots) return {};
    // Ensure any deferred KDA rollback is materialized before CPU memcpy!
    impl_->flush_pending_rollbacks_sync();
    std::vector<uint8_t> blob(sizeof(KdaAnchorHeader) + kKdaConvSlotBytes + kKdaStateSlotBytes);
    KdaAnchorHeader hdr{kKdaAnchorMagic, 1u, kBailingNumKdaLayers, seq_len};
    std::memcpy(blob.data(), &hdr, sizeof(hdr));
    const uint8_t cur_bank = impl_->slot_conv_bank[slot_id];
    std::memcpy(blob.data() + sizeof(hdr),
                static_cast<const uint8_t*>(impl_->kda_conv_pool[cur_bank].contents) + size_t(slot_id) * kKdaConvSlotBytes,
                kKdaConvSlotBytes);
    std::memcpy(blob.data() + sizeof(hdr) + kKdaConvSlotBytes,
                static_cast<const uint8_t*>(impl_->kda_state_pool.contents) + size_t(slot_id) * kKdaStateSlotBytes,
                kKdaStateSlotBytes);
    return blob;
}

bool BailingBatchEngine::restore_gdn_anchor(
    uint32_t slot_id,
    uint32_t seq_len,
    std::span<const uint32_t> kv_page_ids,
    const std::vector<uint8_t>& anchor_blob
) {
    if (slot_id >= impl_->max_slots || seq_len > impl_->max_seq_len) return false;
    if (anchor_blob.size() < sizeof(KdaAnchorHeader) + kKdaConvSlotBytes + kKdaStateSlotBytes) {
        return false;
    }
    KdaAnchorHeader hdr{};
    std::memcpy(&hdr, anchor_blob.data(), sizeof(hdr));
    if (hdr.magic != kKdaAnchorMagic || hdr.version != 1u ||
        hdr.num_layers != kBailingNumKdaLayers || hdr.seq_len != seq_len) {
        return false;
    }
    if (kv_page_ids.empty()) {
        if (seq_len > impl_->cfg.uncached_context_limit()) return false;
    } else {
        if (kv_page_ids.size() > impl_->max_pages ||
            uint64_t(seq_len) > uint64_t(kv_page_ids.size()) * kBailingKvPageTokens) {
            return false;
        }
        for (uint32_t pid : kv_page_ids) {
            if (pid >= impl_->kv_pool_pages) return false;
        }
    }

    // The page table is the last step that can fail; only plain copies follow, so a rejected
    // anchor never leaves partial KDA state behind.
    try {
        impl_->write_slot_page_table(slot_id, seq_len, kv_page_ids);
    } catch (...) {
        return false;
    }

    impl_->cancel_pending_rollback(slot_id);
    impl_->slot_conv_bank[slot_id] = 0u;
    std::memcpy(static_cast<uint8_t*>(impl_->kda_conv_pool[0].contents) + size_t(slot_id) * kKdaConvSlotBytes,
                anchor_blob.data() + sizeof(hdr),
                kKdaConvSlotBytes);
    std::memcpy(static_cast<uint8_t*>(impl_->kda_state_pool.contents) + size_t(slot_id) * kKdaStateSlotBytes,
                anchor_blob.data() + sizeof(hdr) + kKdaConvSlotBytes,
                kKdaStateSlotBytes);
    return true;
}

const ServerEngineConfig& BailingBatchEngine::config() const noexcept { return impl_->cfg; }
const BailingTokenizer& BailingBatchEngine::tokenizer() const noexcept { return impl_->tokenizer; }
const HmqManifest& BailingBatchEngine::manifest() const noexcept { return impl_->loader.manifest(); }
const MetalContext& BailingBatchEngine::metal_context() const noexcept { return *impl_->ctx; }
const HmqModelLoader& BailingBatchEngine::loader() const noexcept { return impl_->loader; }
PrefixCache* BailingBatchEngine::prefix_cache() noexcept { return impl_->prefix_cache.get(); }
const PrefixCache* BailingBatchEngine::prefix_cache() const noexcept { return impl_->prefix_cache.get(); }
void BailingBatchEngine::flush_cache() {
    if (impl_->prefix_cache) impl_->prefix_cache->flush();
}

// ============================================================================
// 2. BailingHttpBackend (OpenAI HTTP/SSE <-> ContinuousBatchScheduler)
// ============================================================================

struct BailingHttpBackend::Impl {
    ServerEngineConfig cfg;
    BailingBatchEngine engine;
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

    detail::RepeatedErrorLog step_errors{"HeavyMetal/Edge0"}; // worker_thread only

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
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        }
    }
};

BailingHttpBackend::BailingHttpBackend(const ServerEngineConfig& cfg)
    : impl_(std::make_unique<Impl>()) {
    impl_->cfg = cfg;
    impl_->cfg.mtp3_enabled = false;
    impl_->cfg.enable_lite_endpoint = false;
    impl_->start_time = std::chrono::steady_clock::now();
    impl_->engine.init(impl_->cfg);

    SchedulerConfig scfg;
    scfg.max_slots = impl_->engine.config().max_slots;
    scfg.max_batch_tokens = std::max<uint32_t>(impl_->engine.config().max_slots, 32u);
    scfg.prefill_chunk = std::min<uint32_t>(impl_->engine.config().prefill_chunk, 2048u);
    scfg.adaptive_tail_chunk = 1024;
    scfg.interactive_prefill_chunk = 512;
    scfg.decode_steps_per_prefill = 1;
    scfg.max_seq_len = impl_->engine.config().max_seq_len;
    scfg.commit_generated_pages = true;
    scfg.mtp_max_active_slots = kMaxSpecBatchSlots;
    scfg.mtp_adaptive_k = false;

    impl_->scheduler = std::make_unique<ContinuousBatchScheduler>(
        &impl_->engine, impl_->engine.prefix_cache(), scfg);
    impl_->worker_thread = std::thread([this] { impl_->worker_loop(); });
}

BailingHttpBackend::~BailingHttpBackend() { shutdown(); }

void BailingHttpBackend::shutdown() {
    if (!impl_->stop_worker.exchange(true, std::memory_order_acq_rel)) {
        impl_->wake_cv.notify_all();
        if (impl_->worker_thread.joinable()) impl_->worker_thread.join();
        impl_->engine.flush_cache();
    }
}

std::string BailingHttpBackend::model_id() { return impl_->cfg.model_id; }
std::vector<std::string> BailingHttpBackend::model_ids() { return {impl_->cfg.model_id}; }

MetricsSnapshot BailingHttpBackend::get_metrics() {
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

void BailingHttpBackend::run_chat_completion(
    const ChatCompletionRequest& req,
    const StreamCallback& on_chunk,
    std::atomic<bool>& client_disconnected
) {
    RenderedTokens rendered = BailingChatRenderer::render_tokens(
        impl_->engine.tokenizer(), req.to_chat_template_request(true));
    std::vector<int32_t> prompt_ids = std::move(rendered.token_ids);
    const uint32_t prompt_token_count = static_cast<uint32_t>(prompt_ids.size());

    const auto req_t0 = std::chrono::steady_clock::now();
    auto first_tok_at = req_t0;
    bool has_first_tok = false;

    struct ReqSync {
        std::mutex mu;
        std::condition_variable cv;
        std::vector<std::pair<int32_t, bool>> queue;
        std::atomic<uint32_t> cached_tokens{0};
        std::atomic<uint32_t> thinking_tokens_used{0};
        std::atomic<bool> thinking_capped{false};
        std::atomic<uint64_t> spec_drafted{0};
        std::atomic<uint64_t> spec_accepted{0};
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
    ireq.profile = ModelProfile::Full;
    ireq.prompt_ids = std::move(prompt_ids);
    ireq.sampling_params = req.sampling;
    if (req.max_tokens.has_value()) {
        ireq.sampling_params.max_tokens = *req.max_tokens;
    } else if (ireq.sampling_params.max_tokens == 0) {
        ireq.sampling_params.max_tokens = 2048;
    }
    ireq.sampling_params.stop_token_ids = {
        impl_->engine.tokenizer().eos_id(),
        impl_->engine.tokenizer().pad_id()
    };

    const bool starts_in_thinking =
        (rendered.effective_reasoning_effort != "off") && !req.effective_force_empty_think();

    auto constraint = std::make_shared<StructuredConstraint>(
        StructuredConstraint::create(
            parse_response_format(req.response_format),
            parse_tool_choice(req.tool_choice, req.tools.empty() ? nullptr : &req.tools),
            ToolCallFormat::Bailing, starts_in_thinking));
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
        ireq.apply_logit_mask = [constraint, vp, stop_ids](float* logits, size_t row_vocab, const int32_t* /*id_map*/) {
            constraint->mask_logits(logits, row_vocab, *vp, stop_ids);
        };
        const BailingTokenizer* tok_ptr = &impl_->engine.tokenizer();
        ireq.on_token_accepted = [constraint, tok_ptr](int32_t tok) {
            constraint->accept_bytes(tok_ptr->token_bytes(tok));
        };
    }

    if (starts_in_thinking && req.max_thinking_tokens.has_value() && *req.max_thinking_tokens > 0u) {
        const int32_t close_id = impl_->engine.tokenizer().think_close_id();
        if (close_id >= 0) {
            ireq.max_thinking_tokens = *req.max_thinking_tokens;
            ireq.think_close_token_id = close_id;
        }
    }
    ireq.mtp_enabled = !constraint->is_active();
    ireq.mtp_draft_k = ireq.mtp_enabled ? kMaxSpecDrafts : 0u;
    ireq.is_turn_boundary = true;
    ireq.persist_l2 = req.persist_cache;
    ireq.pin_prefix_on_commit = req.pin_prefix && req.persist_cache;

    ireq.on_admitted = [sync](uint32_t matched_tokens, bool, bool) {
        sync->cached_tokens.store(matched_tokens, std::memory_order_release);
    };
    ireq.on_complete = [sync](const RequestCompletionStats& stats) {
        sync->thinking_tokens_used.store(stats.thinking_tokens_used, std::memory_order_release);
        sync->thinking_capped.store(stats.thinking_capped, std::memory_order_release);
        sync->spec_drafted.store(stats.mtp_drafted, std::memory_order_release);
        sync->spec_accepted.store(stats.mtp_accepted, std::memory_order_release);
    };
    ireq.on_delta = [sync](int32_t tok_id, bool finished, FinishReason reason) {
        {
            std::lock_guard<std::mutex> lk(sync->mu);
            if (tok_id >= 0 && (!finished || reason == FinishReason::Length)) {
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

    if (!injected_prefix.empty()) {
        StreamChunk pfx_ch;
        pfx_ch.raw_text = injected_prefix;
        on_chunk(pfx_ch);
    }

    uint32_t completion_tokens = 0;
    std::string stop_acc;
    size_t max_stop_len = 0;
    for (const auto& s : req.stop) max_stop_len = std::max(max_stop_len, s.size());
    bool hit_user_stop = false;

    auto log_summary = [&](const char* finish_label) {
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
        const uint64_t s_dr = sync->spec_drafted.load(std::memory_order_acquire);
        const uint64_t s_ac = sync->spec_accepted.load(std::memory_order_acquire);
        char spec_buf[64] = "";
        if (s_dr > 0) {
            std::snprintf(spec_buf, sizeof(spec_buf), " spec=%llu/%llu(%.0f%%)",
                          static_cast<unsigned long long>(s_ac),
                          static_cast<unsigned long long>(s_dr),
                          100.0 * double(s_ac) / double(s_dr));
        }
        log_info("HeavyMetal/Edge0", detail::format_log_message(
            "req=%s prompt=%u cached=%u gen=%u ttft=%.0fms total=%.2fs tok_s=%.1f%s finish=%s",
            req.request_id.c_str(),
            prompt_token_count,
            sync->cached_tokens.load(std::memory_order_acquire),
            completion_tokens,
            ttft_ms,
            total_s,
            tok_s,
            spec_buf,
            finish_label));
    };

    auto check_disc = [&]() -> bool {
        if (client_disconnected.load(std::memory_order_acquire)) return true;
        if (req.poll_disconnected && req.poll_disconnected()) {
            client_disconnected.store(true, std::memory_order_release);
            return true;
        }
        return false;
    };

    while (true) {
        if (check_disc()) {
            impl_->scheduler->cancel_request(req_id);
            impl_->wake_cv.notify_one();
            log_summary("cancelled");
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
            if (check_disc()) {
                impl_->scheduler->cancel_request(req_id);
                impl_->wake_cv.notify_one();
                log_summary("cancelled");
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
            if (hit_user_stop || reason == FinishReason::Stop) fin.finish_reason = "stop";
            else if (reason == FinishReason::Length) fin.finish_reason = "length";
            else if (reason == FinishReason::Error) fin.error_message = "Inference error in Edge0 backend";
            else fin.finish_reason = "stop";
            log_summary(fin.error_message.empty() ? fin.finish_reason.c_str() : "error");
            on_chunk(fin);
            return;
        }
    }
}

void BailingHttpBackend::run_completion(
    const CompletionRequest& req,
    const StreamCallback& on_chunk,
    std::atomic<bool>& client_disconnected
) {
    std::vector<int32_t> prompt_ids = impl_->engine.tokenizer().encode(req.prompt, true);
    if (prompt_ids.empty()) prompt_ids.push_back(impl_->engine.tokenizer().eos_id());
    const uint32_t prompt_token_count = static_cast<uint32_t>(prompt_ids.size());

    const auto req_t0 = std::chrono::steady_clock::now();
    auto first_tok_at = req_t0;
    bool has_first_tok = false;

    struct ReqSync {
        std::mutex mu;
        std::condition_variable cv;
        std::vector<std::pair<int32_t, bool>> queue;
        std::atomic<uint32_t> cached_tokens{0};
        bool done = false;
        FinishReason finish_reason = FinishReason::None;
    };
    auto sync = std::make_shared<ReqSync>();

    InferenceRequest ireq;
    static std::atomic<uint64_t> s_cmpl_id{100000000ULL};
    ireq.request_id = s_cmpl_id.fetch_add(1, std::memory_order_relaxed);
    ireq.priority = req.stream ? RequestPriority::Interactive : RequestPriority::Normal;
    ireq.profile = ModelProfile::Full;
    ireq.prompt_ids = std::move(prompt_ids);
    ireq.sampling_params = req.sampling;
    if (req.max_tokens.has_value()) ireq.sampling_params.max_tokens = *req.max_tokens;
    else if (ireq.sampling_params.max_tokens == 0) ireq.sampling_params.max_tokens = 512;
    ireq.sampling_params.stop_token_ids = {
        impl_->engine.tokenizer().eos_id(),
        impl_->engine.tokenizer().pad_id()
    };
    ireq.mtp_enabled = false;
    ireq.mtp_draft_k = 0;
    ireq.is_turn_boundary = true;
    ireq.on_admitted = [sync](uint32_t matched, bool, bool) {
        sync->cached_tokens.store(matched, std::memory_order_release);
    };
    ireq.on_delta = [sync](int32_t tok_id, bool finished, FinishReason reason) {
        {
            std::lock_guard<std::mutex> lk(sync->mu);
            if (tok_id >= 0 && (!finished || reason == FinishReason::Length)) {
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

    auto log_summary = [&](const char* finish_label) {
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
        log_info("HeavyMetal/Edge0", detail::format_log_message(
            "req=%s prompt=%u cached=%u gen=%u ttft=%.0fms total=%.2fs tok_s=%.1f finish=%s",
            req.request_id.c_str(),
            prompt_token_count,
            sync->cached_tokens.load(std::memory_order_acquire),
            completion_tokens,
            ttft_ms,
            total_s,
            tok_s,
            finish_label));
    };

    while (true) {
        if (client_disconnected.load(std::memory_order_acquire) ||
            (req.poll_disconnected && req.poll_disconnected())) {
            client_disconnected.store(true, std::memory_order_release);
            impl_->scheduler->cancel_request(req_id);
            impl_->wake_cv.notify_one();
            log_summary("cancelled");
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
                    if (p != std::string::npos && (earliest == std::string::npos || p < earliest)) earliest = p;
                }
                if (earliest != std::string::npos) {
                    if (earliest > 0) {
                        StreamChunk ch;
                        ch.content_delta = stop_acc.substr(0, earliest);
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
                    ch.content_delta = stop_acc.substr(0, safe);
                    stop_acc.erase(0, safe);
                    on_chunk(ch);
                }
            } else {
                StreamChunk ch;
                ch.content_delta.assign(piece.data(), piece.size());
                on_chunk(ch);
            }
        }
        if (hit_user_stop || is_done) {
            if (!stop_acc.empty() && !hit_user_stop) {
                StreamChunk ch;
                ch.content_delta = std::move(stop_acc);
                on_chunk(ch);
            }
            StreamChunk fin;
            fin.is_final = true;
            fin.usage.prompt_tokens = prompt_token_count;
            fin.usage.completion_tokens = completion_tokens;
            fin.usage.cached_tokens = sync->cached_tokens.load(std::memory_order_acquire);
            if (hit_user_stop || reason == FinishReason::Stop) fin.finish_reason = "stop";
            else if (reason == FinishReason::Length) fin.finish_reason = "length";
            else if (reason == FinishReason::Error) fin.error_message = "Inference error in Edge0 backend";
            else fin.finish_reason = "stop";
            log_summary(fin.error_message.empty() ? fin.finish_reason.c_str() : "error");
            on_chunk(fin);
            return;
        }
    }
}

BailingBatchEngine& BailingHttpBackend::engine() noexcept { return impl_->engine; }
ContinuousBatchScheduler& BailingHttpBackend::scheduler() noexcept { return *impl_->scheduler; }

JevScoreOutput BailingHttpBackend::score_decision_candidates(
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

JevScoreOutput BailingHttpBackend::score_decision_candidates_ex(
    const std::string& model,
    const std::string& prefix,
    const std::string& suffix,
    const std::vector<std::string>& images,
    const std::vector<std::string>& candidate_labels,
    bool /*allow_local_file_images*/,
    std::atomic<bool>& client_disconnected,
    const JevScoreOptions& opts
) {
    if (!images.empty()) {
        throw std::invalid_argument(
            "Model '" + model + "' does not support image inputs in /v1/decide; use 'auto' or a Qwen4 vision model");
    }
    if (candidate_labels.empty()) {
        throw std::invalid_argument("score_decision_candidates: candidate_labels must not be empty");
    }

    JsonValue user_msg = JsonValue::object();
    user_msg.set("role", JsonValue("user"));
    user_msg.set("content", JsonValue(prefix + suffix));

    ChatTemplateRequest ctr;
    ctr.messages.push_back(std::move(user_msg));
    ctr.add_generation_prompt = true;
    ctr.enable_thinking = false;
    ctr.force_empty_think = true;

    RenderedTokens rendered = BailingChatRenderer::render_tokens(impl_->engine.tokenizer(), ctr);

    std::vector<uint32_t> anchor_hints;
    if (impl_->engine.prefix_cache() != nullptr) {
        anchor_hints = detail::decision_anchor_hints(
            prefix, rendered.token_ids.size(), [&](const std::string& text) -> size_t {
                JsonValue msg = JsonValue::object();
                msg.set("role", JsonValue("user"));
                msg.set("content", JsonValue(text));
                ChatTemplateRequest hint_req = ctr;
                hint_req.messages.assign(1, std::move(msg));
                return detail::common_token_prefix(
                    rendered.token_ids,
                    BailingChatRenderer::render_tokens(impl_->engine.tokenizer(), hint_req).token_ids);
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
    static std::atomic<uint64_t> s_jev_req_id{0x20000000ULL};
    ireq.request_id = s_jev_req_id.fetch_add(1, std::memory_order_relaxed);
    if (opts.priority == "background") {
        ireq.priority = RequestPriority::Background;
    } else if (opts.priority == "normal") {
        ireq.priority = RequestPriority::Normal;
    } else {
        ireq.priority = RequestPriority::Interactive;
    }
    ireq.profile = ModelProfile::Full;
    const uint32_t prompt_tok_count = static_cast<uint32_t>(rendered.token_ids.size());
    ireq.prompt_ids = std::move(rendered.token_ids);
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
        throw std::runtime_error("Failed to extract single-pass decision logits on Edge0 backend");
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
// 3. LazyBailingHttpBackend (Auto-Unload on Idle + Instant Auto-Wake)
// ============================================================================

struct LazyBailingHttpBackend::Impl {
    ServerEngineConfig cfg;
    std::chrono::steady_clock::time_point server_start;

    mutable std::mutex lifecycle_mu;
    std::shared_ptr<BailingHttpBackend> active;
    std::atomic<bool> loaded_flag{false};
    std::atomic<bool> shutting_down{false};
    std::atomic<uint32_t> inflight{0};
    std::atomic<int64_t> last_activity_ms{0};
    std::atomic<uint32_t> idle_timeout_sec{0};
    std::atomic<uint64_t> policy_rev{0}; // bumped when idle_timeout_sec changes, to wake the watchdog

    mutable std::mutex metrics_mu;
    MetricsSnapshot cached_metrics{};
    uint64_t cum_requests = 0;
    uint64_t cum_prompt_tokens = 0;
    uint64_t cum_completion_tokens = 0;
    uint64_t last_l2_bytes = 0;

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
            throw std::runtime_error("HeavyMetal Edge0 backend is shutting down");
        }
        if (!active) {
            out_was_loaded = false;
            const auto t0 = std::chrono::steady_clock::now();
            log_info("HeavyMetal/Edge0", detail::format_log_message("Waking engine on %s...", trigger));
            @autoreleasepool {
                ServerEngineConfig wake_cfg = cfg;
                wake_cfg.warmup = false;
                active = std::make_shared<BailingHttpBackend>(wake_cfg);
            }
            loaded_flag.store(true, std::memory_order_release);
            out_wake_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
            log_info("HeavyMetal/Edge0", detail::format_log_message(
                "Awake in %.0f ms! Slots=%u | MaxSeq=%u | MLA-KV=%u pages (%.2f GiB) | PrefixCache=%s",
                out_wake_ms,
                active->engine().config().max_slots,
                active->engine().config().max_seq_len,
                active->engine().config().kv_pool_pages,
                double(active->engine().config().kv_pool_pages) * double(kBailingKvPageBytes) / (1024.0 * 1024.0 * 1024.0),
                active->engine().config().enable_prefix_cache ? "L1+L2 NVMe" : "OFF"));
        } else {
            out_was_loaded = true;
            out_wake_ms = 0.0;
        }
        touch_activity();
    }

    std::shared_ptr<BailingHttpBackend> acquire_or_wake(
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
        bool was = false;
        double wms = 0.0;
        ensure_awake_locked("incoming request", was, wms);
        inflight.fetch_add(1, std::memory_order_acq_rel);
        return active;
    }

    // The watchdog passes from_watchdog so the idle timeout is re-read under lifecycle_mu: a
    // battery timeout sampled just before a switch to AC power must not evict the engine.
    bool unload_if_idle_impl(const char* reason, int64_t required_idle_ms = 0, bool from_watchdog = false) {
        std::lock_guard<std::mutex> lk(lifecycle_mu);
        if (!active) return true;
        if (inflight.load(std::memory_order_acquire) > 0) return false;
        if (from_watchdog) {
            const uint32_t timeout_s = idle_timeout_sec.load(std::memory_order_acquire);
            if (timeout_s == 0) return false;
            required_idle_ms = std::max(required_idle_ms, int64_t(timeout_s) * 1000LL);
        }
        if (required_idle_ms > 0) {
            const int64_t elapsed = now_ms() - last_activity_ms.load(std::memory_order_acquire);
            if (elapsed < required_idle_ms) return false;
        }
        const MetricsSnapshot m = active->get_metrics();
        if (m.active_slots > 0 || m.queued > 0) return false;
        {
            std::lock_guard<std::mutex> mlk(metrics_mu);
            cum_requests += m.total_requests;
            cum_prompt_tokens += m.total_prompt_tokens;
            cum_completion_tokens += m.total_completion_tokens;
            last_l2_bytes = m.l2_bytes;
            cached_metrics = m;
            cached_metrics.active_slots = 0;
            cached_metrics.queued = 0;
            cached_metrics.l1_pages_used = 0;
            cached_metrics.l2_bytes = last_l2_bytes;
            cached_metrics.total_requests = cum_requests;
            cached_metrics.total_prompt_tokens = cum_prompt_tokens;
            cached_metrics.total_completion_tokens = cum_completion_tokens;
        }
        @autoreleasepool {
            active->shutdown();
            active.reset();
        }
        loaded_flag.store(false, std::memory_order_release);
        ::malloc_zone_pressure_relief(nullptr, 0);
        log_info("HeavyMetal/Edge0", detail::format_log_message(
            "Engine unloaded (%s) — GPU/KV RAM released; L2 NVMe cache persisted (auto-wake active)", reason));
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
        std::shared_ptr<BailingHttpBackend> backend;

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

LazyBailingHttpBackend::LazyBailingHttpBackend(const ServerEngineConfig& cfg)
    : impl_(std::make_unique<Impl>()) {
    impl_->cfg = cfg;
    impl_->cfg.mtp3_enabled = false;
    impl_->cfg.enable_lite_endpoint = false;
    impl_->idle_timeout_sec.store(cfg.idle_timeout_sec, std::memory_order_release);
    impl_->server_start = std::chrono::steady_clock::now();
    impl_->touch_activity();

    if (!cfg.start_idle) {
        @autoreleasepool {
            impl_->active = std::make_shared<BailingHttpBackend>(impl_->cfg);
        }
        impl_->loaded_flag.store(true, std::memory_order_release);
        impl_->touch_activity();
    }

    if (cfg.idle_timeout_sec > 0) {
        impl_->watchdog_thread = std::thread([this] { impl_->watchdog_loop(); });
    }
}

LazyBailingHttpBackend::~LazyBailingHttpBackend() { shutdown(); }

std::string LazyBailingHttpBackend::model_id() { return impl_->cfg.model_id; }
std::vector<std::string> LazyBailingHttpBackend::model_ids() { return {impl_->cfg.model_id}; }

MetricsSnapshot LazyBailingHttpBackend::get_metrics() {
    const double uptime = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - impl_->server_start).count();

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

void LazyBailingHttpBackend::run_chat_completion(
    const ChatCompletionRequest& req,
    const StreamCallback& on_chunk,
    std::atomic<bool>& client_disconnected
) {
    Impl::ActiveLease lease(*impl_, req.no_wake, req.no_touch_idle);
    lease.backend->run_chat_completion(req, on_chunk, client_disconnected);
}

void LazyBailingHttpBackend::run_completion(
    const CompletionRequest& req,
    const StreamCallback& on_chunk,
    std::atomic<bool>& client_disconnected
) {
    Impl::ActiveLease lease(*impl_, /*no_wake=*/false, /*no_touch_idle=*/false);
    lease.backend->run_completion(req, on_chunk, client_disconnected);
}

JevScoreOutput LazyBailingHttpBackend::score_decision_candidates(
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

JevScoreOutput LazyBailingHttpBackend::score_decision_candidates_ex(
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

WakeResult LazyBailingHttpBackend::wake() {
    std::lock_guard<std::mutex> lk(impl_->lifecycle_mu);
    bool was = false;
    double wms = 0.0;
    impl_->ensure_awake_locked("/v1/wake", was, wms);
    return WakeResult{true, was, wms};
}

IdleStatus LazyBailingHttpBackend::idle_status() const noexcept {
    IdleStatus st;
    st.idle_timeout_sec = impl_->idle_timeout_sec.load(std::memory_order_acquire);
    if (impl_->loaded_flag.load(std::memory_order_acquire) &&
        impl_->inflight.load(std::memory_order_acquire) == 0) {
        const int64_t elapsed_ms = impl_->now_ms() - impl_->last_activity_ms.load(std::memory_order_acquire);
        st.idle_seconds = std::max(0.0, double(elapsed_ms) / 1000.0);
    }
    return st;
}

void LazyBailingHttpBackend::set_idle_timeout_sec(uint32_t timeout_sec) {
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

bool LazyBailingHttpBackend::unload_if_idle() {
    return unload_if_idle("manual /unload", 0);
}

bool LazyBailingHttpBackend::unload_if_idle(const char* reason, int64_t required_idle_ms) {
    return impl_->unload_if_idle_impl(reason ? reason : "unspecified", required_idle_ms);
}

bool LazyBailingHttpBackend::is_loaded() const noexcept {
    return impl_->loaded_flag.load(std::memory_order_acquire);
}

void LazyBailingHttpBackend::shutdown() {
    impl_->shutting_down.store(true, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lk(impl_->watchdog_mu);
        impl_->stop_watchdog = true;
    }
    impl_->watchdog_cv.notify_all();
    if (impl_->watchdog_thread.joinable()) impl_->watchdog_thread.join();
    std::lock_guard<std::mutex> lk(impl_->lifecycle_mu);
    if (impl_->active) {
        impl_->active->shutdown();
        impl_->active.reset();
    }
    impl_->loaded_flag.store(false, std::memory_order_release);
}

} // namespace hm
