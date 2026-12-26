#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "hm/nemochonk_engine.hpp"
#include "hm/chat_template.hpp"
#include "hm/json.hpp"
#include "hm/quant_spec.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace hm {
namespace {

inline constexpr uint32_t kNcNumTrunkBlocks     = 40u;
inline constexpr uint32_t kNcNumGdpBlocks       = 32u;
inline constexpr uint32_t kNcNumDsaBlocks       = 8u;
inline constexpr uint32_t kNcGdpRingSize        = 5u;   // base + up to 4 verified tokens (draft_k <= 3)
inline constexpr uint32_t kNcMaxDraftK          = 3u;
inline constexpr uint32_t kNcMaxSlotsHardCap    = 16u;
inline constexpr uint32_t kNcMaxSeqHardCap      = 1048576u;
inline constexpr uint32_t kNcSplitKvCapMS       = 64u;  // M * num_splits <= 64 (1 MiB partial_o)
inline constexpr uint32_t kNcSparseA6NumSplits  = 8u;

std::atomic<uint64_t> g_next_nc_engine_instance_id{1u};

void parse_blake3_hex32(std::string_view hex, uint8_t out[32]) {
    std::memset(out, 0, 32);
    if (hex.size() != 64u) {
        throw std::runtime_error(
            "NemoChonkEngine: missing or invalid content_blake3 length (" +
            std::to_string(hex.size()) + ", expected 64 lowercase hex characters)");
    }
    auto nib = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
        return -1;
    };
    for (size_t i = 0; i < 32u; ++i) {
        const int hi = nib(hex[2u * i]);
        const int lo = nib(hex[2u * i + 1u]);
        if (hi < 0 || lo < 0) {
            throw std::runtime_error("NemoChonkEngine: invalid hex character in content_blake3");
        }
        out[i] = static_cast<uint8_t>((hi << 4) | lo);
    }
}

id<MTLBuffer> alloc_shared(id<MTLDevice> dev, uint64_t bytes) {
    const uint64_t len_u64 = std::max<uint64_t>(bytes, 256ULL);
    const uint64_t max_len = static_cast<uint64_t>([dev maxBufferLength]);
    if (len_u64 > max_len) {
        throw std::runtime_error(
            "NemoChonkEngine: shared Metal buffer request (" + std::to_string(len_u64) +
            " B) exceeds device maxBufferLength (" + std::to_string(max_len) + " B)");
    }
    id<MTLBuffer> buf = [dev newBufferWithLength:static_cast<NSUInteger>(len_u64)
                                         options:MTLResourceStorageModeShared];
    if (!buf) {
        throw std::runtime_error(
            "NemoChonkEngine: failed to allocate shared Metal buffer (" + std::to_string(len_u64) + " B)");
    }
    return buf;
}

void commit_and_wait(id<MTLCommandBuffer> cb, const char* label) {
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
        NSString* desc = cb.error ? cb.error.localizedDescription : @"unknown Metal error";
        throw std::runtime_error(std::string("NemoChonkEngine ") + label + " failed: " + [desc UTF8String]);
    }
}

bool is_stop_token(int32_t tok, const std::vector<int32_t>& defaults, std::span<const int32_t> extra) noexcept {
    for (int32_t s : defaults) {
        if (tok == s) return true;
    }
    for (int32_t s : extra) {
        if (tok == s) return true;
    }
    return false;
}

// Exact distribution helper matching hm::Sampler for distribution-preserving MTP rejection sampling
void compute_filtered_probs(
    const float* logits,
    size_t vocab_size,
    const SamplingParams& p,
    const std::unordered_map<int32_t, int32_t>* seen_counts,
    std::vector<double>& out_probs
) {
    out_probs.assign(vocab_size, 0.0);
    if (!logits || vocab_size == 0) return;

    const bool has_penalties = (seen_counts != nullptr && !seen_counts->empty() &&
                                (p.presence_penalty != 0.0f || p.repetition_penalty != 1.0f));
    const float neg_inf = -std::numeric_limits<float>::infinity();
    auto get_logit = [&](size_t i) noexcept -> float {
        float v = logits[i];
        if (has_penalties) {
            auto it = seen_counts->find(static_cast<int32_t>(i));
            if (it != seen_counts->end() && it->second > 0) {
                v -= p.presence_penalty;
                if (p.repetition_penalty != 1.0f) {
                    v = (v > 0.0f) ? (v / p.repetition_penalty) : (v * p.repetition_penalty);
                }
            }
        }
        return std::isnan(v) ? neg_inf : v;
    };

    if (p.temperature <= 0.0f) {
        size_t best = 0;
        float best_v = neg_inf;
        for (size_t i = 0; i < vocab_size; ++i) {
            const float v = get_logit(i);
            if (v > best_v) { best_v = v; best = i; }
        }
        out_probs[best] = 1.0;
        return;
    }

    const double inv_temp = 1.0 / static_cast<double>(std::max(p.temperature, 1e-6f));
    const bool use_topk = (p.top_k > 0 && static_cast<size_t>(p.top_k) < vocab_size);
    const bool use_topp = (p.top_p > 0.0f && p.top_p < 1.0f);
    const bool use_minp = (p.min_p > 0.0f);

    if (!use_topk && !use_topp) {
        float max_l = neg_inf;
        size_t max_id = 0;
        for (size_t i = 0; i < vocab_size; ++i) {
            const float v = get_logit(i);
            if (v > max_l) { max_l = v; max_id = i; }
        }
        if (!std::isfinite(max_l)) { out_probs[max_id] = 1.0; return; }
        if (use_minp && p.min_p >= 1.0f) { out_probs[max_id] = 1.0; return; }
        const double minp_thresh = use_minp ? static_cast<double>(p.min_p) : 0.0;
        double sum = 0.0;
        for (size_t i = 0; i < vocab_size; ++i) {
            const float v = get_logit(i);
            double pr = std::isfinite(v)
                ? std::exp((static_cast<double>(v) - static_cast<double>(max_l)) * inv_temp) : 0.0;
            if (use_minp && i != max_id && pr < minp_thresh) pr = 0.0;
            out_probs[i] = pr;
            sum += pr;
        }
        if (!(sum > 0.0) || !std::isfinite(sum)) { out_probs[max_id] = 1.0; return; }
        const double inv = 1.0 / sum;
        for (double& pr : out_probs) pr *= inv;
        return;
    }

    std::vector<std::pair<float, int32_t>> cands;
    if (use_topk) {
        const size_t k = static_cast<size_t>(p.top_k);
        struct WorseFirst {
            bool operator()(const std::pair<float, int32_t>& a,
                            const std::pair<float, int32_t>& b) const noexcept {
                if (a.first != b.first) return a.first > b.first;
                return a.second < b.second;
            }
        };
        WorseFirst cmp;
        cands.reserve(k);
        for (size_t i = 0; i < vocab_size; ++i) {
            const float v = get_logit(i);
            if (cands.size() < k) {
                cands.emplace_back(v, static_cast<int32_t>(i));
                if (cands.size() == k) std::make_heap(cands.begin(), cands.end(), cmp);
            } else if (v > cands.front().first) {
                std::pop_heap(cands.begin(), cands.end(), cmp);
                cands.back() = {v, static_cast<int32_t>(i)};
                std::push_heap(cands.begin(), cands.end(), cmp);
            }
        }
    } else {
        cands.resize(vocab_size);
        for (size_t i = 0; i < vocab_size; ++i) cands[i] = {get_logit(i), static_cast<int32_t>(i)};
    }

    std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    });
    const double max_l = static_cast<double>(cands[0].first);
    if (!std::isfinite(max_l)) { out_probs[static_cast<size_t>(cands[0].second)] = 1.0; return; }

    double sum = 0.0;
    std::vector<double> cp(cands.size());
    for (size_t i = 0; i < cands.size(); ++i) {
        const double val = static_cast<double>(cands[i].first);
        cp[i] = std::isfinite(val) ? std::exp((val - max_l) * inv_temp) : 0.0;
        sum += cp[i];
    }
    if (!(sum > 0.0) || !std::isfinite(sum)) { out_probs[static_cast<size_t>(cands[0].second)] = 1.0; return; }
    const double inv_sum = 1.0 / sum;
    for (double& pr : cp) pr *= inv_sum;

    size_t keep = cp.size();
    if (use_minp) {
        if (p.min_p >= 1.0f) {
            keep = 1;
        } else {
            const double min_thresh = static_cast<double>(p.min_p) * cp[0];
            size_t k_minp = 1;
            while (k_minp < keep && cp[k_minp] >= min_thresh) ++k_minp;
            keep = k_minp;
        }
        if (use_topp && keep > 1) {
            double minp_sum = 0.0;
            for (size_t i = 0; i < keep; ++i) minp_sum += cp[i];
            if (minp_sum > 0.0 && std::isfinite(minp_sum)) {
                const double inv_minp = 1.0 / minp_sum;
                for (size_t i = 0; i < keep; ++i) cp[i] *= inv_minp;
            }
        }
    }
    if (use_topp) {
        double cum = 0.0;
        for (size_t i = 0; i < keep; ++i) {
            cum += cp[i];
            if (cum >= static_cast<double>(p.top_p)) { keep = i + 1; break; }
        }
    }
    double kept_sum = 0.0;
    for (size_t i = 0; i < keep; ++i) kept_sum += cp[i];
    if (!(kept_sum > 0.0) || !std::isfinite(kept_sum)) { out_probs[static_cast<size_t>(cands[0].second)] = 1.0; return; }
    const double inv_kept = 1.0 / kept_sum;
    for (size_t i = 0; i < keep; ++i) {
        out_probs[static_cast<size_t>(cands[i].second)] = cp[i] * inv_kept;
    }
}

int32_t sample_from_probs(const std::vector<double>& probs, std::mt19937_64& rng) {
    double sum = 0.0;
    for (double pr : probs) sum += pr;
    if (!(sum > 0.0) || !std::isfinite(sum)) return 0;
    std::uniform_real_distribution<double> u01(0.0, sum);
    const double r = u01(rng);
    double acc = 0.0;
    int32_t last_nz = 0;
    for (size_t i = 0; i < probs.size(); ++i) {
        if (probs[i] > 0.0) last_nz = static_cast<int32_t>(i);
        acc += probs[i];
        if (r < acc) return static_cast<int32_t>(i);
    }
    return last_nz;
}

// ============================================================================
// Bound Weight Structures
// ============================================================================

struct NcDsaWeights {
    LoadedTensor qkv;
    LoadedTensor wo;
    LoadedTensor idx_q_norm_w;
    LoadedTensor idx_q_norm_b;
    LoadedTensor idx_wq_b;
    LoadedTensor idx_wk_weights;
    LoadedTensor idx_k_norm_w;
    LoadedTensor idx_k_norm_b;
    uint32_t rht_qkv = 0;
    uint32_t rht_wo = 0;
    uint32_t rht_idx_q = 0;
};

struct NcMoeWeights {
    LoadedTensor gate;
    LoadedTensor router_biases;
    LoadedTensor latent_down;
    LoadedTensor latent_norm;
    LoadedTensor latent_up;
    LoadedTensor shared_w1;
    LoadedTensor shared_w2;
    LoadedTensor experts_w1;
    LoadedTensor experts_w2;
    uint32_t rht_shortcut = 0;
    uint32_t rht_latent_up = 0;
    uint32_t rht_shared_w1 = 0;
    bool shared_w2_is_a6_inline = false;
};

struct NcBlockWeights {
    NemoChonkMixerType mixer = NemoChonkMixerType::GDP;
    NemoChonkFfnType ffn = NemoChonkFfnType::NONE;
    uint32_t gdp_idx = 0; // 0..31 when mixer == GDP
    uint32_t dsa_idx = 0; // 0..7  when mixer == DSA

    LoadedTensor attention_norm;
    LoadedTensor attn_conn; // [9] FP32: read[0..2], write[3..5], retention[6..8]

    // GDP
    LoadedTensor gdp_wqkv_gate;
    LoadedTensor gdp_w_decay_beta;
    LoadedTensor gdp_conv1d;
    LoadedTensor gdp_a_log;
    LoadedTensor gdp_dt_bias;
    LoadedTensor gdp_o_norm;
    LoadedTensor gdp_wo;
    uint32_t rht_mixer_in = 0;
    uint32_t rht_mixer_out = 0;

    // DSA
    NcDsaWeights dsa;

    // FFN common
    LoadedTensor ffn_norm;
    LoadedTensor ffn_conn; // [9] FP32

    // DenseFFN
    LoadedTensor dense_w1;
    LoadedTensor dense_w2;
    uint32_t rht_dense_w1 = 0;
    bool dense_w2_is_a6_inline = false;

    // Shortcut Latent MoE
    LoadedTensor shortcut_read_logit;
    LoadedTensor shortcut_norm;
    NcMoeWeights moe;
};

struct NcMtpWeights {
    bool valid = false;
    LoadedTensor norm_e;
    LoadedTensor norm_h;
    LoadedTensor norm;
    LoadedTensor linear;
    uint32_t rht_linear = 0;

    LoadedTensor attention_norm;
    LoadedTensor ffn_norm;
    LoadedTensor shortcut_norm;
    NcDsaWeights dsa;
    NcMoeWeights moe;
};

struct NcVisionLayerWeights {
    LoadedTensor attention_norm;
    LoadedTensor ffn_norm;
    LoadedTensor qkv;
    LoadedTensor wo;
    LoadedTensor w13;
    LoadedTensor w2;
};

struct NcVisionWeights {
    std::atomic<bool> bound{false};
    LoadedTensor patch_conv;
    LoadedTensor ln_pre;
    std::vector<NcVisionLayerWeights> layers;
    LoadedTensor pre_mm_norm;
    LoadedTensor patch_merger;
    LoadedTensor adapter_w_in;
    LoadedTensor adapter_w_out;

    void reset() noexcept {
        bound.store(false, std::memory_order_release);
        patch_conv = {};
        ln_pre = {};
        layers.clear();
        pre_mm_norm = {};
        patch_merger = {};
        adapter_w_in = {};
        adapter_w_out = {};
    }
};

struct NcSlotState {
    uint32_t seq_len = 0;
    uint32_t mtp_seq_len = 0;
    uint32_t gdp_ring_idx = 0;
    uint64_t slot_epoch = 0;
    bool page_table_explicit = false;
    bool mtp_page_table_explicit = false;
    std::vector<uint32_t> page_table;
    std::vector<uint32_t> mtp_page_table;

    // Pending MTP KV catch-up (true target hidden states for accepted draft tokens)
    std::vector<int32_t> pending_mtp_tokens;
    std::vector<bf16_t> pending_mtp_hidden;

    // Verify ring state (for verify_batch_tokens + commit_verify_ring)
    bool verify_ring_pending = false;
    uint32_t verify_ring_base_seq = 0;
    uint32_t verify_ring_base_idx = 0;
    uint32_t verify_ring_count = 0;
    uint64_t verify_ring_epoch = 0;
};

struct ParityCaptureBuf {
    std::string tag;
    uint32_t rows = 0;
    uint32_t cols = 0;
    id<MTLBuffer> buf = nil;
};

} // namespace

// ============================================================================
// NemoChonkEngine::Impl
// ============================================================================

struct NemoChonkEngine::Impl {
    NemoChonkEngineConfig cfg;
    std::unique_ptr<MetalContext> ctx;
    HmqModelLoader loader;
    std::unique_ptr<NemoChonkKernelDispatcher> kd;
    TekkenTokenizer tokenizer;
    bool has_tok = false;
    bool loaded = false;

    NemoChonkConfig nc_cfg;
    NcKvFormat eff_mtp_kv_quant = NcKvFormat::Q8_0_G64;
    uint64_t instance_id = 0;
    uint64_t pool_gen = 0;
    std::atomic<uint64_t> write_seq_counter{0};

    // Bound weights
    std::vector<NcBlockWeights> blocks;
    LoadedTensor wide_readout_logit;
    LoadedTensor final_norm;
    LoadedTensor lm_head;
    LoadedTensor tok_embeddings;
    NcMtpWeights mtp;
    NcVisionWeights vis;

    // Geometry & pool sizing
    uint32_t kv_pages_per_slot = 0;
    uint32_t kv_pool_pages = 0;
    uint64_t trunk_kv_page_bytes = 0;
    uint64_t trunk_idx_page_bytes = 0;
    uint64_t mtp_kv_page_bytes = 0;
    uint64_t mtp_idx_page_bytes = 0;
    uint64_t total_state_bytes = 0;
    uint64_t total_scratch_bytes = 0;

    // Persistent GPU state pools
    id<MTLBuffer> gdp_ssm_pool = nil;        // [max_slots, 5, 32, 24*64*128] FP32
    id<MTLBuffer> gdp_conv_pool = nil;       // [max_slots, 5, 32, 16896*3] BF16
    id<MTLBuffer> kv_pool = nil;             // [kv_pool_pages, 8, plane_bytes]
    id<MTLBuffer> idx_k_pool = nil;          // [kv_pool_pages, 8, 8448]
    id<MTLBuffer> mtp_kv_pool = nil;         // [kv_pool_pages, 1, mtp_plane_bytes] (if has_mtp)
    id<MTLBuffer> mtp_idx_k_pool = nil;      // [kv_pool_pages, 1, 8448] (if has_mtp)
    id<MTLBuffer> page_table_buf = nil;      // [max_slots, kv_pages_per_slot] int32 (trunk)
    id<MTLBuffer> mtp_page_table_buf = nil;  // [max_slots, kv_pages_per_slot] int32 (private MTP)
    id<MTLBuffer> trellis_lut_buf = nil;     // [2048] fp16 (when TrellisKv4b enabled)

    std::vector<NcSlotState> slots;
    std::unique_ptr<std::atomic<uint64_t>[]> page_epochs;
    size_t page_epochs_count = 0;

    // Activation & kernel scratch buffers (sized for max_M = max(prefill_chunk, max_slots, 4))
    uint32_t scratch_max_M = 0;
    id<MTLBuffer> embed_buf = nil;          // [max_M, 3072] BF16
    id<MTLBuffer> streams_buf = nil;        // [max_M, 3, 3072] BF16
    id<MTLBuffer> mixer_in_buf = nil;       // [max_M, 3072] BF16
    id<MTLBuffer> mixer_in_rht_buf = nil;   // [max_M, 3072] BF16
    id<MTLBuffer> shortcut_in_buf = nil;    // [max_M, 3072] BF16
    id<MTLBuffer> shortcut_in_rht_buf = nil;// [max_M, 3072] BF16
    id<MTLBuffer> ffn_in_buf = nil;         // [max_M, 3072] BF16
    id<MTLBuffer> ffn_in_rht_buf = nil;     // [max_M, 3072] BF16
    id<MTLBuffer> mixer_out_buf = nil;      // [max_M, 3072] BF16
    id<MTLBuffer> ffn_out_buf = nil;        // [max_M, 3072] BF16 (dense_out or routed_out)
    id<MTLBuffer> shared_out_buf = nil;     // [max_M, 3072] BF16
    id<MTLBuffer> final_hidden_buf = nil;   // [max_M, 3072] BF16

    // GDP scratch
    id<MTLBuffer> gdp_wqkv_buf = nil;       // [max_M, 18432] BF16
    id<MTLBuffer> gdp_db_buf = nil;         // [max_M, 96] BF16
    id<MTLBuffer> gdp_conv_act_buf = nil;   // [max_M, 16896] BF16
    id<MTLBuffer> gdp_o_buf = nil;          // [max_M, 1536] BF16
    id<MTLBuffer> gdp_norm_buf = nil;       // [max_M, 1536] BF16
    id<MTLBuffer> gdp_wy_scratch_buf = nil; // nc_gdp_wy_scratch_bytes(max_M)

    // DSA scratch
    id<MTLBuffer> dsa_qkv_buf = nil;        // [max_M, 4608] BF16
    id<MTLBuffer> dsa_attn_out_buf = nil;   // [max_M, 4096] BF16
    id<MTLBuffer> dsa_attn_rht_buf = nil;   // [max_M, 4096] BF16
    id<MTLBuffer> dsa_idx_wk_buf = nil;     // [max_M, 132] BF16
    id<MTLBuffer> dsa_idx_qn_buf = nil;     // [max_M, 3072] BF16
    id<MTLBuffer> dsa_idx_q_buf = nil;      // [max_M, 512] BF16
    id<MTLBuffer> dsa_partial_o_buf = nil;  // [kNcSplitKvCapMS, 16, 256] FP32
    id<MTLBuffer> dsa_partial_ml_buf = nil; // [kNcSplitKvCapMS, 16, 2] FP32

    // Lazy sparse indexer scratch (allocated on demand when kv_len > topk)
    id<MTLBuffer> idx_scores_buf = nil;
    uint64_t idx_scores_cap_bytes = 0;
    id<MTLBuffer> idx_topk_buf = nil;
    uint64_t idx_topk_cap_bytes = 0;
    id<MTLBuffer> idx_state_buf = nil;
    uint64_t idx_state_cap_bytes = 0;
    id<MTLBuffer> idx_hist_buf = nil;
    uint64_t idx_hist_cap_bytes = 0;

    // DenseFFN & Shared sparse A6_T_INLINE scratch
    id<MTLBuffer> dense_h_buf = nil;        // [max_M, 12288] BF16 (shared with shared_w1 [max_M, 4096])
    id<MTLBuffer> sp_active_idx_buf = nil;  // [12288] uint32
    id<MTLBuffer> sp_active_val_buf = nil;  // [12288] float4
    id<MTLBuffer> sp_nnz_buf = nil;         // [1] uint32
    id<MTLBuffer> sp_partials_buf = nil;    // [8, 4, 3072] FP32

    // MoE scratch
    id<MTLBuffer> moe_logits_buf = nil;     // [max_M, 512] FP32
    id<MTLBuffer> moe_topk_ids_buf = nil;   // [max_M, 10] int32
    id<MTLBuffer> moe_topk_w_buf = nil;     // [max_M, 10] FP32
    id<MTLBuffer> moe_latent_in_buf = nil;  // [max_M, 768] BF16
    id<MTLBuffer> moe_latent_out_buf = nil; // [max_M, 768] BF16
    id<MTLBuffer> moe_latent_n_buf = nil;   // [max_M, 768] BF16
    // Decode sparse MoE (M <= 4)
    id<MTLBuffer> moe_nz_idx_buf = nil;     // [4 * 10 * 4096] uint32
    id<MTLBuffer> moe_nz_val_buf = nil;     // [4 * 10 * 4096] float
    id<MTLBuffer> moe_nnz_buf = nil;        // [max_M * 10] uint32
    id<MTLBuffer> moe_dec_part_buf = nil;   // [4 * 10 * 768] FP32
    // Prefill grouped NAX MoE (M >= 5)
    id<MTLBuffer> moe_sorted_tok_buf = nil; // [max_M * 10] uint32
    id<MTLBuffer> moe_sorted_w_buf = nil;   // [max_M * 10] float
    id<MTLBuffer> moe_inv_map_buf = nil;    // [max_M * 10] uint32
    id<MTLBuffer> moe_tile_meta_buf = nil;  // [nc_moe_max_tiles(max_M)] uint4
    id<MTLBuffer> moe_total_tiles_buf = nil;// [1] uint32
    id<MTLBuffer> moe_h_sorted_buf = nil;   // [max_M * 10 * 4096] BF16
    id<MTLBuffer> moe_y_sorted_buf = nil;   // [max_M * 10 * 768] FP32

    // MTP scratch
    id<MTLBuffer> mtp_e_buf = nil;          // [max_M, 3072] BF16
    id<MTLBuffer> mtp_h_in_buf = nil;       // [max_M, 3072] BF16
    id<MTLBuffer> mtp_cat_buf = nil;        // [max_M, 6144] BF16
    id<MTLBuffer> mtp_res_buf = nil;        // [max_M, 3072] BF16
    id<MTLBuffer> mtp_res2_buf = nil;       // [max_M, 3072] BF16
    id<MTLBuffer> mtp_h_out_buf = nil;      // [max_M, 3072] BF16

    // Control tables & output buffers
    id<MTLBuffer> pos_table_buf = nil;      // [max_M] int32
    id<MTLBuffer> slot_table_buf = nil;     // [max_M] int32
    id<MTLBuffer> gdp_slot_ids_buf = nil;   // [max_slots] int32
    id<MTLBuffer> gdp_cur_rings_buf = nil;  // [max_slots] uint32
    id<MTLBuffer> logits_buf = nil;         // lazily grown for [M, vocab_size] FP32
    uint64_t logits_cap_rows = 0;
    id<MTLBuffer> argmax_partials_buf = nil;// >= max(max_M * 1024, 4096 * 8) B
    id<MTLBuffer> argmax_ids_buf = nil;     // [max_M] int32
    id<MTLBuffer> argmax_vals_buf = nil;    // [max_M] float

    // Lazy Pixtral Vision scratch (allocated/grown on demand)
    uint32_t vis_cap_S = 0;
    id<MTLBuffer> vis_img_buf = nil;        // [3 * max_H * max_W] BF16
    id<MTLBuffer> vis_patches_buf = nil;    // [S, 588] BF16
    id<MTLBuffer> vis_x_buf = nil;          // [S, 2048] BF16
    id<MTLBuffer> vis_h_buf = nil;          // [S, 2048] BF16
    id<MTLBuffer> vis_norm_buf = nil;       // [S, 2048] BF16
    id<MTLBuffer> vis_qkv_buf = nil;        // [S, 6144] BF16
    id<MTLBuffer> vis_q_rot_buf = nil;      // [16, S, 128] BF16
    id<MTLBuffer> vis_k_rot_buf = nil;      // [16, S, 128] BF16
    id<MTLBuffer> vis_v_rot_buf = nil;      // [16, S, 128] BF16
    id<MTLBuffer> vis_attn_out_buf = nil;   // [S, 2048] BF16
    id<MTLBuffer> vis_w13_buf = nil;        // [S, 12288] BF16
    id<MTLBuffer> vis_ff_h_buf = nil;       // [S, 6144] BF16
    id<MTLBuffer> vis_cu_buf = nil;         // [2] uint32
    id<MTLBuffer> vis_merged_in_buf = nil;  // [S/4, 8192] BF16
    id<MTLBuffer> vis_merged_buf = nil;     // [S/4, 2048] BF16
    id<MTLBuffer> vis_ad_h_buf = nil;       // [S/4, 3072] BF16
    id<MTLBuffer> vis_out_buf = nil;        // [S/4, 3072] BF16

    // Helpers
    id<MTLDevice> device() const noexcept {
        return (__bridge id<MTLDevice>)ctx->mtl_device_raw();
    }
    id<MTLCommandQueue> queue() const noexcept {
        return (__bridge id<MTLCommandQueue>)ctx->mtl_queue_raw();
    }

    void require_loaded() const {
        if (!loaded) throw std::runtime_error("NemoChonkEngine: model not loaded");
    }

    void require_slot(uint32_t slot_id) const {
        require_loaded();
        if (slot_id >= cfg.max_slots) {
            throw std::out_of_range(
                "NemoChonkEngine: slot_id " + std::to_string(slot_id) +
                " out of range [0, " + std::to_string(cfg.max_slots) + ")");
        }
    }

    uint32_t effective_dsa_topk(bool is_mtp = false) const noexcept {
        if (cfg.dsa_topk_override > 0u) return cfg.dsa_topk_override;
        return static_cast<uint32_t>(is_mtp ? nc_cfg.mtp_dsa_topk : nc_cfg.dsa_topk);
    }

    uint64_t gdp_ssm_slot_ring_offset(uint32_t slot_id, uint32_t ring_idx, uint32_t gdp_idx = 0u) const noexcept {
        const uint64_t plane = static_cast<uint64_t>(slot_id) * kNcGdpRingSize + ring_idx;
        return (plane * kNcNumGdpBlocks + gdp_idx) * kNcGdpStateBytes;
    }

    uint64_t gdp_conv_slot_ring_offset(uint32_t slot_id, uint32_t ring_idx, uint32_t gdp_idx = 0u) const noexcept {
        const uint64_t plane = static_cast<uint64_t>(slot_id) * kNcGdpRingSize + ring_idx;
        return (plane * kNcNumGdpBlocks + gdp_idx) * kNcGdpConvStateBytes;
    }

    void sync_slot_page_table_gpu(uint32_t slot_id) {
        auto* dst = static_cast<int32_t*>(page_table_buf.contents) +
                    static_cast<size_t>(slot_id) * kv_pages_per_slot;
        const auto& pt = slots[slot_id].page_table;
        for (uint32_t p = 0; p < kv_pages_per_slot; ++p) {
            dst[p] = (p < pt.size()) ? static_cast<int32_t>(pt[p]) : -1;
        }
    }

    void sync_slot_mtp_page_table_gpu(uint32_t slot_id) {
        if (mtp_page_table_buf == nil) return;
        auto* dst = static_cast<int32_t*>(mtp_page_table_buf.contents) +
                    static_cast<size_t>(slot_id) * kv_pages_per_slot;
        const auto& pt = slots[slot_id].mtp_page_table;
        for (uint32_t p = 0; p < kv_pages_per_slot; ++p) {
            dst[p] = (p < pt.size()) ? static_cast<int32_t>(pt[p]) : -1;
        }
    }

    void ensure_logits_capacity(uint32_t rows) {
        if (rows <= logits_cap_rows && logits_buf != nil) return;
        const uint64_t bytes = static_cast<uint64_t>(rows) * static_cast<uint64_t>(nc_cfg.vocab_size) * sizeof(float);
        logits_buf = alloc_shared(device(), bytes);
        logits_cap_rows = rows;
    }

    void ensure_indexer_scratch(uint32_t M, uint32_t max_kv_len, uint32_t topk) {
        const uint64_t sc_b = static_cast<uint64_t>(M) * static_cast<uint64_t>(max_kv_len) * sizeof(float);
        if (sc_b > idx_scores_cap_bytes || idx_scores_buf == nil) {
            idx_scores_buf = alloc_shared(device(), sc_b);
            idx_scores_cap_bytes = sc_b;
        }
        const uint64_t tk_b = static_cast<uint64_t>(M) * static_cast<uint64_t>(topk) * sizeof(int32_t);
        if (tk_b > idx_topk_cap_bytes || idx_topk_buf == nil) {
            idx_topk_buf = alloc_shared(device(), tk_b);
            idx_topk_cap_bytes = tk_b;
        }
        const uint64_t st_b = static_cast<uint64_t>(M) * 32ULL;
        if (st_b > idx_state_cap_bytes || idx_state_buf == nil) {
            idx_state_buf = alloc_shared(device(), st_b);
            idx_state_cap_bytes = st_b;
        }
        const uint64_t hi_b = static_cast<uint64_t>(M) * 2048ULL * sizeof(uint32_t);
        if (hi_b > idx_hist_cap_bytes || idx_hist_buf == nil) {
            idx_hist_buf = alloc_shared(device(), hi_b);
            idx_hist_cap_bytes = hi_b;
        }
    }

    void ensure_vision_scratch(uint32_t H, uint32_t W) {
        const uint32_t gh = H / kNcVisPatchSize;
        const uint32_t gw = W / kNcVisPatchSize;
        const uint32_t S = gh * gw;
        const uint32_t N_m = (gh / kNcVisMergeSize) * (gw / kNcVisMergeSize);
        const uint64_t img_bytes = 3ULL * H * W * sizeof(bf16_t);
        if (vis_img_buf == nil || vis_img_buf.length < img_bytes) {
            vis_img_buf = alloc_shared(device(), img_bytes);
        }
        if (S <= vis_cap_S && vis_x_buf != nil) return;
        const uint32_t cap = std::max(S, 256u);
        const uint32_t cap_m = std::max(N_m, cap / 4u);
        id<MTLDevice> dev = device();
        vis_patches_buf   = alloc_shared(dev, uint64_t(cap) * kNcVisPatchDim * 2ULL);
        vis_x_buf         = alloc_shared(dev, uint64_t(cap) * kNcVisHiddenSize * 2ULL);
        vis_h_buf         = alloc_shared(dev, uint64_t(cap) * kNcVisHiddenSize * 2ULL);
        vis_norm_buf      = alloc_shared(dev, uint64_t(cap) * kNcVisHiddenSize * 2ULL);
        vis_qkv_buf       = alloc_shared(dev, uint64_t(cap) * 3ULL * kNcVisHiddenSize * 2ULL);
        vis_q_rot_buf     = alloc_shared(dev, uint64_t(cap) * kNcVisHiddenSize * 2ULL);
        vis_k_rot_buf     = alloc_shared(dev, uint64_t(cap) * kNcVisHiddenSize * 2ULL);
        vis_v_rot_buf     = alloc_shared(dev, uint64_t(cap) * kNcVisHiddenSize * 2ULL);
        vis_attn_out_buf  = alloc_shared(dev, uint64_t(cap) * kNcVisHiddenSize * 2ULL);
        vis_w13_buf       = alloc_shared(dev, uint64_t(cap) * 2ULL * kNcVisIntermSize * 2ULL);
        vis_ff_h_buf      = alloc_shared(dev, uint64_t(cap) * kNcVisIntermSize * 2ULL);
        vis_cu_buf        = alloc_shared(dev, 64ULL);
        vis_merged_in_buf = alloc_shared(dev, uint64_t(cap_m) * 4ULL * kNcVisHiddenSize * 2ULL);
        vis_merged_buf    = alloc_shared(dev, uint64_t(cap_m) * kNcVisHiddenSize * 2ULL);
        vis_ad_h_buf      = alloc_shared(dev, uint64_t(cap_m) * kNcHiddenSize * 2ULL);
        vis_out_buf       = alloc_shared(dev, uint64_t(cap_m) * kNcHiddenSize * 2ULL);
        vis_cap_S = cap;
    }

    // Must be called with NemoChonkEngine::vision_mu_ held!
    void bind_vision_weights_locked() {
        if (vis.bound.load(std::memory_order_acquire)) return;
        if (!loader.vision_gpu_mapped()) {
            if (loader.manifest().vision_file_bytes == 0) {
                throw std::runtime_error("NemoChonkEngine: checkpoint does not contain vision.hmq");
            }
            loader.load_vision_weights(*ctx);
        }
        vis.patch_conv  = loader.get_tensor("vision.patch_conv.weight");
        vis.ln_pre      = loader.get_tensor("vision.ln_pre.weight");
        vis.layers.resize(static_cast<size_t>(nc_cfg.vision_num_hidden_layers));
        for (int l = 0; l < nc_cfg.vision_num_hidden_layers; ++l) {
            const std::string p = "vision.layers." + std::to_string(l) + ".";
            auto& lw = vis.layers[static_cast<size_t>(l)];
            lw.attention_norm = loader.get_tensor(p + "attention_norm.weight");
            lw.ffn_norm       = loader.get_tensor(p + "ffn_norm.weight");
            lw.qkv            = loader.get_tensor(p + "qkv");
            lw.wo             = loader.get_tensor(p + "wo");
            lw.w13            = loader.get_tensor(p + "w13");
            lw.w2             = loader.get_tensor(p + "w2");
        }
        vis.pre_mm_norm   = loader.get_tensor("vision.pre_mm_projector_norm.weight");
        vis.patch_merger  = loader.get_tensor("vision.patch_merger.weight");
        vis.adapter_w_in  = loader.get_tensor("vision.adapter.w_in");
        vis.adapter_w_out = loader.get_tensor("vision.adapter.w_out");
        vis.bound.store(true, std::memory_order_release);
    }

    // Gather BF16 token embeddings directly from CPU-mmap embed.bin (or weights.hmq) into shared buffer
    void gather_embeddings_cpu(
        const int32_t* token_ids,
        uint32_t M,
        id<MTLBuffer> dst_buf,
        const bf16_t* spliced_img_embeds = nullptr,
        size_t total_img_tokens = 0,
        size_t* img_cursor_inout = nullptr
    ) const {
        const uint32_t D = static_cast<uint32_t>(nc_cfg.dim);
        const uint32_t V = static_cast<uint32_t>(nc_cfg.vocab_size);
        const size_t row_bytes = static_cast<size_t>(D) * sizeof(bf16_t);
        const auto* emb_base = reinterpret_cast<const uint8_t*>(tok_embeddings.data_cpu);
        auto* dst = static_cast<uint8_t*>(dst_buf.contents);
        const int32_t img_tok = nc_cfg.vision_image_token_id;
        size_t cur = img_cursor_inout ? *img_cursor_inout : 0u;

        for (uint32_t m = 0; m < M; ++m) {
            const int32_t tid = token_ids[m];
            if (spliced_img_embeds != nullptr && tid == img_tok) {
                if (cur >= total_img_tokens) {
                    throw std::invalid_argument(
                        "NemoChonkEngine: prompt has more [IMG] tokens than encoded vision embeddings");
                }
                std::memcpy(dst + static_cast<size_t>(m) * row_bytes,
                            spliced_img_embeds + cur * D,
                            row_bytes);
                ++cur;
            } else {
                const uint32_t clamped = (tid >= 0 && static_cast<uint32_t>(tid) < V)
                                             ? static_cast<uint32_t>(tid)
                                             : 0u;
                std::memcpy(dst + static_cast<size_t>(m) * row_bytes,
                            emb_base + static_cast<size_t>(clamped) * row_bytes,
                            row_bytes);
            }
        }
        if (img_cursor_inout) *img_cursor_inout = cur;
    }

    // Validate slot page table covers positions [start_pos .. start_pos + count - 1]
    void validate_slot_pages_for_range(uint32_t slot_id, uint32_t start_pos, uint32_t count) const {
        if (count == 0u) return;
        const uint32_t end_pos = start_pos + count;
        if (end_pos > cfg.max_seq) {
            throw std::runtime_error(
                "NemoChonkEngine: sequence length " + std::to_string(end_pos) +
                " exceeds max_seq " + std::to_string(cfg.max_seq));
        }
        const uint32_t needed_pages = (end_pos + kNcKvPageTokens - 1u) / kNcKvPageTokens;
        const auto& pt = slots[slot_id].page_table;
        if (pt.size() < needed_pages) {
            throw std::runtime_error(
                "NemoChonkEngine: slot " + std::to_string(slot_id) + " page_table has " +
                std::to_string(pt.size()) + " pages, need " + std::to_string(needed_pages));
        }
        for (uint32_t p = 0; p < needed_pages; ++p) {
            if (pt[p] >= kv_pool_pages) {
                throw std::runtime_error(
                    "NemoChonkEngine: invalid physical page " + std::to_string(pt[p]) +
                    " in slot " + std::to_string(slot_id));
            }
        }
    }

    void validate_slot_mtp_pages_for_range(uint32_t slot_id, uint32_t start_pos, uint32_t count) const {
        if (count == 0u || !mtp.valid) return;
        const uint32_t end_pos = start_pos + count;
        if (end_pos > cfg.max_seq) {
            throw std::runtime_error(
                "NemoChonkEngine: MTP sequence length " + std::to_string(end_pos) +
                " exceeds max_seq " + std::to_string(cfg.max_seq));
        }
        const uint32_t needed_pages = (end_pos + kNcKvPageTokens - 1u) / kNcKvPageTokens;
        const auto& pt = slots[slot_id].mtp_page_table;
        if (pt.size() < needed_pages) {
            throw std::runtime_error(
                "NemoChonkEngine: slot " + std::to_string(slot_id) + " mtp_page_table has " +
                std::to_string(pt.size()) + " pages, need " + std::to_string(needed_pages));
        }
        for (uint32_t p = 0; p < needed_pages; ++p) {
            if (pt[p] >= kv_pool_pages) {
                throw std::runtime_error(
                    "NemoChonkEngine: invalid MTP physical page " + std::to_string(pt[p]) +
                    " in slot " + std::to_string(slot_id));
            }
        }
    }

    // Helper: compute optimal Split-KV split count bounded by kNcSplitKvCapMS.
    // For M <= 4 (M=1 decode & MTP verify), keep split count M-invariant for 0-ULP greedy equivalence!
    uint32_t pick_dsa_num_splits(uint32_t M, uint32_t work_items) const noexcept {
        if (M >= 32u || work_items <= 128u) return 1u;
        if (M <= 4u) {
            return std::max(1u, std::min(16u, work_items / 64u));
        }
        const uint32_t max_by_cap = std::max(1u, kNcSplitKvCapMS / M);
        const uint32_t target = std::min(32u, (32u + M - 1u) / M);
        const uint32_t by_work = std::max(1u, work_items / 32u);
        return std::max(1u, std::min({max_by_cap, target, by_work}));
    }

    // Helper: encode DenseFFN or Shared Expert w1 + ClampedReLU2 + w2
    void encode_mlp_w1_w2(
        id<MTLComputeCommandEncoder> enc,
        NcBufferSlice x_in,
        const LoadedTensor& w1,
        const LoadedTensor& w2,
        bool w2_is_a6_inline,
        NcBufferSlice out_y,
        uint32_t M,
        NcLinearEpilogue w2_epilogue = NcLinearEpilogue::None,
        NcBufferSlice w2_aux = {}
    ) {
        const bool use_sk_sparse = (w2_is_a6_inline && cfg.enable_sparse_w2 && M <= 4u);

        NcLinearDesc d1{};
        d1.x = x_in;
        d1.weight = &w1;
        d1.y = NcBufferSlice::from(dense_h_buf);
        d1.M = M;
        d1.epilogue = NcLinearEpilogue::ClampedRelu2Mlp;
        kd->encode_linear(enc, d1);
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        NcLinearDesc d2{};
        d2.x = NcBufferSlice::from(dense_h_buf);
        d2.weight = &w2;
        d2.y = out_y;
        d2.aux_in = w2_aux;
        d2.M = M;
        d2.epilogue = w2_epilogue;
        if (use_sk_sparse) {
            kd->encode_linear_a6_inline_sk(enc, d2, NcBufferSlice::from(sp_partials_buf), kNcSparseA6NumSplits);
        } else {
            kd->encode_linear(enc, d2);
        }
    }

    // Helper: encode DSA Mixer (Trunk or MTP)
    void encode_dsa_mixer(
        id<MTLComputeCommandEncoder> enc,
        const NcDsaWeights& dw,
        NcBufferSlice x_plain,
        NcBufferSlice x_for_qkv,
        NcBufferSlice out_y,
        id<MTLBuffer> kv_pool_b,
        id<MTLBuffer> idx_pool_b,
        id<MTLBuffer> pt_buf,
        NcKvFormat kv_fmt,
        NcIdxFormat idx_fmt,
        uint32_t kv_plane_idx,
        uint32_t num_kv_planes,
        uint32_t M,
        uint32_t fixed_slot_id,
        bool use_slot_table,
        uint32_t past_len,
        uint32_t max_kv_len,
        uint32_t eff_topk,
        NcLinearEpilogue wo_epilogue = NcLinearEpilogue::None,
        NcBufferSlice wo_aux = {}
    ) {
        const bool need_sparse = (max_kv_len > eff_topk);
        const NcBufferSlice pos_s = NcBufferSlice::from(pos_table_buf);
        const NcBufferSlice slot_s = use_slot_table ? NcBufferSlice::from(slot_table_buf) : NcBufferSlice{};

        // Wave 1 (concurrent): QKV + Indexer WK/Weights (+ optional Indexer Q LayerNorm)
        {
            NcLinearDesc dqkv{};
            dqkv.x = x_for_qkv;
            dqkv.weight = &dw.qkv;
            dqkv.y = NcBufferSlice::from(dsa_qkv_buf);
            dqkv.M = M;
            kd->encode_linear(enc, dqkv);

            NcLinearDesc dwk{};
            dwk.x = x_plain;
            dwk.weight = &dw.idx_wk_weights;
            dwk.y = NcBufferSlice::from(dsa_idx_wk_buf);
            dwk.M = M;
            kd->encode_linear(enc, dwk);

            if (need_sparse) {
                const bool use_rht = (dw.rht_idx_q != 0u);
                kd->encode_layernorm(
                    enc, x_plain,
                    NcBufferSlice::from_tensor(dw.idx_q_norm_w),
                    NcBufferSlice::from_tensor(dw.idx_q_norm_b),
                    use_rht ? NcBufferSlice{} : NcBufferSlice::from(dsa_idx_qn_buf),
                    use_rht ? NcBufferSlice::from(dsa_idx_qn_buf) : NcBufferSlice{},
                    M, kNcHiddenSize, nc_cfg.dsa_norm_eps, dw.rht_idx_q, /*write_plain=*/!use_rht);
            }
        }
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // Wave 2 (concurrent): Write KV + Write Indexer K (+ optional Indexer Q projection)
        NcDsaKvPoolDesc kv_desc{};
        kv_desc.kv_pool = NcBufferSlice::from(kv_pool_b);
        kv_desc.page_table = NcBufferSlice::from(pt_buf);
        kv_desc.trellis_lut = (kv_fmt == NcKvFormat::TrellisKv4b)
                                  ? NcBufferSlice::from(trellis_lut_buf)
                                  : NcBufferSlice{};
        kv_desc.kv_plane_idx = kv_plane_idx;
        kv_desc.num_kv_planes = num_kv_planes;
        kv_desc.max_pages = kv_pages_per_slot;
        kv_desc.kv_format = kv_fmt;

        NcIndexerDesc idx_desc{};
        idx_desc.idx_k_pool = NcBufferSlice::from(idx_pool_b);
        idx_desc.page_table = NcBufferSlice::from(pt_buf);
        idx_desc.pos_table = pos_s;
        idx_desc.slot_table = slot_s;
        idx_desc.kv_plane_idx = kv_plane_idx;
        idx_desc.num_kv_planes = num_kv_planes;
        idx_desc.max_pages = kv_pages_per_slot;
        idx_desc.fixed_slot_id = fixed_slot_id;
        idx_desc.idx_format = idx_fmt;

        {
            const uint32_t qkv_stride = kNcDsaOutDim + 2u * kNcDsaHeadDim; // 4608
            kd->encode_dsa_kv_write(
                enc, kv_desc,
                NcBufferSlice::from(dsa_qkv_buf, uint64_t(kNcDsaOutDim) * 2ULL),
                NcBufferSlice::from(dsa_qkv_buf, uint64_t(kNcDsaOutDim + kNcDsaHeadDim) * 2ULL),
                pos_s, slot_s, M, qkv_stride, qkv_stride, fixed_slot_id);

            kd->encode_indexer_k_write(
                enc, idx_desc,
                NcBufferSlice::from(dsa_idx_wk_buf),
                NcBufferSlice::from_tensor(dw.idx_k_norm_w),
                NcBufferSlice::from_tensor(dw.idx_k_norm_b),
                M, /*in_stride=*/kNcIdxHeadDim + kNcIdxNumHeads, nc_cfg.dsa_norm_eps);

            if (need_sparse) {
                NcLinearDesc dqi{};
                dqi.x = NcBufferSlice::from(dsa_idx_qn_buf);
                dqi.weight = &dw.idx_wq_b;
                dqi.y = NcBufferSlice::from(dsa_idx_q_buf);
                dqi.M = M;
                kd->encode_linear(enc, dqi);
            }
        }
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // Wave 3 (optional sparse): Lightning Indexer Score + Exact Radix Top-K
        if (need_sparse) {
            kd->encode_indexer_score_topk(
                enc, idx_desc,
                NcBufferSlice::from(dsa_idx_q_buf),
                NcBufferSlice::from(dsa_idx_wk_buf, uint64_t(kNcIdxHeadDim) * 2ULL),
                NcBufferSlice::from(idx_scores_buf),
                NcBufferSlice::from(idx_topk_buf),
                NcBufferSlice::from(idx_state_buf),
                NcBufferSlice::from(idx_hist_buf),
                M, max_kv_len, eff_topk,
                /*q_stride=*/kNcIdxNumHeads * kNcIdxHeadDim,
                /*w_stride=*/kNcIdxHeadDim + kNcIdxNumHeads,
                kNcIdxWeightsScale);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }

        // Wave 4: Sparse-MQA Attention (NAX Flash Prefill when dense M>=16 BF16/Q8 single-slot!)
        const bool want_flash_prefill = (!need_sparse && M >= 16u && !use_slot_table &&
                                         kv_fmt != NcKvFormat::TrellisKv4b);
        NcDsaAttnDesc ad{};
        ad.kv = kv_desc;
        ad.q_in = NcBufferSlice::from(dsa_qkv_buf);
        ad.attn_out = NcBufferSlice::from(dsa_attn_out_buf);
        ad.pos_table = pos_s;
        ad.slot_table = slot_s;
        ad.topk_indices = need_sparse ? NcBufferSlice::from(idx_topk_buf) : NcBufferSlice{};
        ad.partial_o = NcBufferSlice::from(dsa_partial_o_buf);
        ad.partial_ml = NcBufferSlice::from(dsa_partial_ml_buf);
        ad.M = M;
        ad.q_stride = kNcDsaOutDim + 2u * kNcDsaHeadDim;
        ad.fixed_slot_id = fixed_slot_id;
        ad.past_len = past_len;
        ad.kv_len = max_kv_len;
        ad.topk = eff_topk;
        ad.topk_stride = eff_topk;
        ad.num_splits = want_flash_prefill ? 0u : pick_dsa_num_splits(M, need_sparse ? eff_topk : max_kv_len);
        ad.attn_scale = kNcDsaAttnScale;
        ad.out_rht_seed = want_flash_prefill ? 0u : dw.rht_wo;
        ad.use_sparse = need_sparse;
        kd->encode_dsa_attn(enc, ad);
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        NcBufferSlice wo_in = NcBufferSlice::from(dsa_attn_out_buf);
        if (want_flash_prefill && dw.rht_wo != 0u) {
            kd->encode_rht128(enc, wo_in, NcBufferSlice::from(dsa_attn_rht_buf), M, kNcDsaOutDim, dw.rht_wo);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            wo_in = NcBufferSlice::from(dsa_attn_rht_buf);
        }

        // Wave 5: DSA Output Projection
        NcLinearDesc dwo{};
        dwo.x = wo_in;
        dwo.weight = &dw.wo;
        dwo.y = out_y;
        dwo.aux_in = wo_aux;
        dwo.M = M;
        dwo.epilogue = wo_epilogue;
        kd->encode_linear(enc, dwo);
    }

    // Helper: encode 40-block trunk forward pass inside a single command buffer.
    // Supports:
    //   - Single-slot prefill (`num_slots == 1`, arbitrary `M <= scratch_max_M`)
    //   - Single-slot verify ring (`num_slots == 1, M <= 4, use_verify_ring == true`)
    //   - Multi-slot continuous decode (`num_slots == C, M_per_slot == 1`)
    void run_trunk_chunk(
        const uint32_t* slot_ids_arr,
        uint32_t num_slots,
        uint32_t M_per_slot,
        const uint32_t* base_positions, // [num_slots] starting pos for each slot
        const uint32_t* cur_rings_arr,  // [num_slots] active GDP ring index for each slot
        bool use_gdp_ring_decode,       // true -> ring_size=5 decode/verify; false -> prefill cur->next
        uint32_t prefill_next_ring,     // used when !use_gdp_ring_decode
        bool compute_logits,
        bool logits_all_rows,           // false -> only last row (or all C rows when M_per_slot==1)
        bool compute_argmax,
        const NemoChonkParityHooks* parity_hooks,
        std::vector<ParityCaptureBuf>* out_captures,
        double* out_gpu_ms = nullptr
    ) {
        const uint32_t M = num_slots * M_per_slot;
        if (M == 0u) return;

        const bool use_slot_table = (num_slots > 1u);
        const uint32_t fixed_slot = slot_ids_arr[0];

        // Fill pos_table, slot_table, gdp_slot_ids, gdp_cur_rings
        auto* pos_ptr = static_cast<int32_t*>(pos_table_buf.contents);
        auto* slt_ptr = static_cast<int32_t*>(slot_table_buf.contents);
        auto* g_slt = static_cast<int32_t*>(gdp_slot_ids_buf.contents);
        auto* g_rng = static_cast<uint32_t*>(gdp_cur_rings_buf.contents);
        uint32_t max_kv_len = 0u;
        for (uint32_t s = 0; s < num_slots; ++s) {
            g_slt[s] = static_cast<int32_t>(slot_ids_arr[s]);
            g_rng[s] = cur_rings_arr[s];
            for (uint32_t m = 0; m < M_per_slot; ++m) {
                const uint32_t pos = base_positions[s] + m;
                pos_ptr[s * M_per_slot + m] = static_cast<int32_t>(pos);
                slt_ptr[s * M_per_slot + m] = static_cast<int32_t>(slot_ids_arr[s]);
                if (pos + 1u > max_kv_len) max_kv_len = pos + 1u;
            }
        }

        const uint32_t eff_topk = effective_dsa_topk(/*is_mtp=*/false);
        if (max_kv_len > eff_topk) {
            ensure_indexer_scratch(M, max_kv_len, eff_topk);
        }

        const uint32_t logits_rows = logits_all_rows ? M : (use_slot_table ? num_slots : 1u);
        if (compute_logits) {
            ensure_logits_capacity(logits_rows);
        }

        const bool want_hooks = (parity_hooks != nullptr && parity_hooks->enabled && out_captures != nullptr);
        std::unordered_set<uint32_t> ckpt_set;
        if (want_hooks) {
            for (uint32_t b : parity_hooks->block_checkpoints) ckpt_set.insert(b);
        }

        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue() commandBuffer];
            id<MTLComputeCommandEncoder> enc =
                [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

            auto snapshot_buf = [&](const std::string& tag, id<MTLBuffer> src, uint32_t rows, uint32_t cols) {
                [enc endEncoding];
                const uint64_t bytes = uint64_t(rows) * uint64_t(cols) * sizeof(bf16_t);
                id<MTLBuffer> dst = alloc_shared(device(), bytes);
                id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                [blit copyFromBuffer:src sourceOffset:0 toBuffer:dst destinationOffset:0 size:bytes];
                [blit endEncoding];
                out_captures->push_back(ParityCaptureBuf{tag, rows, cols, dst});
                enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            };

            if (want_hooks && parity_hooks->capture_embed) {
                snapshot_buf("embed", embed_buf, M, kNcHiddenSize);
            }

            // 0. Initialize 3 wide-residual streams + read block 0 pre-mixer (+ shortcut if MoE)
            kd->encode_wide_init(enc, NcBufferSlice::from(embed_buf), NcBufferSlice::from(streams_buf), M);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            {
                const auto& b0 = blocks[0];
                NcWideFusedDesc wd{};
                wd.streams = NcBufferSlice::from(streams_buf);
                wd.has_write = false;
                wd.read_logit1 = NcBufferSlice::from_tensor(b0.attn_conn, 0ULL);
                wd.norm_w1 = NcBufferSlice::from_tensor(b0.attention_norm);
                wd.out1 = NcBufferSlice::from(mixer_in_buf);
                wd.rht_seed1 = b0.rht_mixer_in;
                wd.out1_rht = (b0.rht_mixer_in != 0u) ? NcBufferSlice::from(mixer_in_rht_buf) : NcBufferSlice{};
                if (b0.ffn == NemoChonkFfnType::MOE) {
                    wd.has_read2 = true;
                    wd.read_logit2 = NcBufferSlice::from_tensor(b0.shortcut_read_logit);
                    wd.norm_w2 = NcBufferSlice::from_tensor(b0.shortcut_norm);
                    wd.out2 = NcBufferSlice::from(shortcut_in_buf);
                    wd.rht_seed2 = b0.moe.rht_shortcut;
                    wd.out2_rht = (b0.moe.rht_shortcut != 0u) ? NcBufferSlice::from(shortcut_in_rht_buf) : NcBufferSlice{};
                }
                wd.M = M;
                wd.max_forget = nc_cfg.wide_max_forget;
                wd.eps = nc_cfg.norm_eps;
                kd->encode_wide_write_read_rmsnorm(enc, wd);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }

            const NcIdxFormat idx_fmt = nc_cfg.dsa_fp8_indexer ? NcIdxFormat::FP8_UE8M0 : NcIdxFormat::Q8_0;
            const bool bias_in_logit = (nc_cfg.moe_router_bias_space == "logit");

            // 1. Execute all 40 fused trunk blocks with cross-block wide-residual fusion!
            for (uint32_t b = 0; b < static_cast<uint32_t>(blocks.size()); ++b) {
                const auto& blk = blocks[b];
                const NcBufferSlice mix_plain = NcBufferSlice::from(mixer_in_buf);
                const NcBufferSlice mix_proj  = (blk.rht_mixer_in != 0u)
                                                    ? NcBufferSlice::from(mixer_in_rht_buf)
                                                    : mix_plain;

                // ---- Step A: Mixer (GDP or DSA) -> mixer_out_buf ----
                if (blk.mixer == NemoChonkMixerType::GDP) {
                    // Concurrent wqkv_gate + w_decay_beta
                    NcLinearDesc dq{};
                    dq.x = mix_proj;
                    dq.weight = &blk.gdp_wqkv_gate;
                    dq.y = NcBufferSlice::from(gdp_wqkv_buf);
                    dq.M = M;
                    kd->encode_linear(enc, dq);

                    NcLinearDesc ddb{};
                    ddb.x = mix_plain;
                    ddb.weight = &blk.gdp_w_decay_beta;
                    ddb.y = NcBufferSlice::from(gdp_db_buf);
                    ddb.M = M;
                    kd->encode_linear(enc, ddb);
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                    NcGdpDesc gd{};
                    gd.wqkv_gate  = NcBufferSlice::from(gdp_wqkv_buf);
                    gd.decay_beta = NcBufferSlice::from(gdp_db_buf);
                    gd.conv_w     = NcBufferSlice::from_tensor(blk.gdp_conv1d);
                    gd.a_log      = NcBufferSlice::from_tensor(blk.gdp_a_log);
                    gd.dt_bias    = NcBufferSlice::from_tensor(blk.gdp_dt_bias);
                    gd.o_norm_w   = NcBufferSlice::from_tensor(blk.gdp_o_norm);
                    gd.conv_act_scratch = NcBufferSlice::from(gdp_conv_act_buf);
                    gd.o_scratch        = NcBufferSlice::from(gdp_o_buf);
                    gd.wy_scratch       = NcBufferSlice::from(gdp_wy_scratch_buf);
                    const bool wo_rht = (blk.rht_mixer_out != 0u);
                    gd.out_y            = wo_rht ? NcBufferSlice{} : NcBufferSlice::from(gdp_norm_buf);
                    gd.out_rht          = wo_rht ? NcBufferSlice::from(gdp_norm_buf) : NcBufferSlice{};
                    gd.out_rht_seed     = blk.rht_mixer_out;
                    gd.write_plain_out  = !wo_rht;
                    gd.rms_eps          = nc_cfg.norm_eps;
                    gd.l2_eps           = kNcGdpL2Eps;
                    gd.use_wy_prefill   = cfg.use_wy_prefill;

                    if (use_gdp_ring_decode) {
                        // Layout B: [max_slots, 5, 32, elems]; base offset = gdp_idx * state_bytes
                        const uint64_t s_off = uint64_t(blk.gdp_idx) * kNcGdpStateBytes;
                        const uint64_t c_off = uint64_t(blk.gdp_idx) * kNcGdpConvStateBytes;
                        gd.s_in    = NcBufferSlice::from(gdp_ssm_pool, s_off);
                        gd.s_out   = NcBufferSlice::from(gdp_ssm_pool, s_off);
                        gd.conv_in  = NcBufferSlice::from(gdp_conv_pool, c_off);
                        gd.conv_out = NcBufferSlice::from(gdp_conv_pool, c_off);
                        gd.slot_ids  = NcBufferSlice::from(gdp_slot_ids_buf);
                        gd.cur_rings = NcBufferSlice::from(gdp_cur_rings_buf);
                        gd.num_slots = num_slots;
                        gd.M_per_slot = M_per_slot;
                        gd.ring_size = kNcGdpRingSize;
                        gd.slot_s_stride_elems = uint64_t(kNcNumGdpBlocks) * kNcGdpStateElems;
                        gd.slot_c_stride_elems = uint64_t(kNcNumGdpBlocks) * kNcGdpConvStateElems;
                        gd.force_prefill_path = false;
                    } else {
                        // Single-slot prefill: cur_ring -> prefill_next_ring (zero aliasing!)
                        const uint32_t cr = cur_rings_arr[0];
                        gd.s_in     = NcBufferSlice::from(gdp_ssm_pool, gdp_ssm_slot_ring_offset(fixed_slot, cr, blk.gdp_idx));
                        gd.s_out    = NcBufferSlice::from(gdp_ssm_pool, gdp_ssm_slot_ring_offset(fixed_slot, prefill_next_ring, blk.gdp_idx));
                        gd.conv_in  = NcBufferSlice::from(gdp_conv_pool, gdp_conv_slot_ring_offset(fixed_slot, cr, blk.gdp_idx));
                        gd.conv_out = NcBufferSlice::from(gdp_conv_pool, gdp_conv_slot_ring_offset(fixed_slot, prefill_next_ring, blk.gdp_idx));
                        gd.num_slots = 1u;
                        gd.M_per_slot = M;
                        gd.ring_size = 0u;
                        gd.force_prefill_path = true;
                    }
                    kd->encode_gdp(enc, gd);
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                    NcLinearDesc dwo{};
                    dwo.x = NcBufferSlice::from(gdp_norm_buf);
                    dwo.weight = &blk.gdp_wo;
                    dwo.y = NcBufferSlice::from(mixer_out_buf);
                    dwo.M = M;
                    kd->encode_linear(enc, dwo);
                } else {
                    encode_dsa_mixer(
                        enc, blk.dsa, mix_plain, mix_proj, NcBufferSlice::from(mixer_out_buf),
                        kv_pool, idx_k_pool, page_table_buf, cfg.kv_quant, idx_fmt,
                        blk.dsa_idx, kNcNumDsaBlocks, M, fixed_slot, use_slot_table,
                        base_positions[0], max_kv_len, eff_topk);
                }
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                // ---- Step B: Mixer Write + Optional FFN + Fused Next-Block (or Final) Read ----
                // Helper to populate read1 (+ read2) for block b+1 or final readout
                auto fill_next_reads = [&](NcWideFusedDesc& wd) {
                    if (b + 1u < static_cast<uint32_t>(blocks.size())) {
                        const auto& nb = blocks[b + 1u];
                        wd.read_logit1 = NcBufferSlice::from_tensor(nb.attn_conn, 0ULL);
                        wd.norm_w1 = NcBufferSlice::from_tensor(nb.attention_norm);
                        wd.out1 = NcBufferSlice::from(mixer_in_buf);
                        wd.rht_seed1 = nb.rht_mixer_in;
                        wd.out1_rht = (nb.rht_mixer_in != 0u) ? NcBufferSlice::from(mixer_in_rht_buf) : NcBufferSlice{};
                        if (nb.ffn == NemoChonkFfnType::MOE) {
                            wd.has_read2 = true;
                            wd.read_logit2 = NcBufferSlice::from_tensor(nb.shortcut_read_logit);
                            wd.norm_w2 = NcBufferSlice::from_tensor(nb.shortcut_norm);
                            wd.out2 = NcBufferSlice::from(shortcut_in_buf);
                            wd.rht_seed2 = nb.moe.rht_shortcut;
                            wd.out2_rht = (nb.moe.rht_shortcut != 0u) ? NcBufferSlice::from(shortcut_in_rht_buf) : NcBufferSlice{};
                        }
                    } else {
                        // Block 39 -> fused final wide_residual_readout + norm.weight!
                        wd.read_logit1 = NcBufferSlice::from_tensor(wide_readout_logit);
                        wd.norm_w1 = NcBufferSlice::from_tensor(final_norm);
                        wd.out1 = NcBufferSlice::from(final_hidden_buf);
                        wd.rht_seed1 = 0u;
                        wd.out1_rht = {};
                        wd.has_read2 = false;
                    }
                };

                if (blk.ffn == NemoChonkFfnType::NONE) {
                    // Mixer-only block: fuse attn_conn write directly with next block's read(s)!
                    NcWideFusedDesc wd{};
                    wd.streams = NcBufferSlice::from(streams_buf);
                    wd.has_write = true;
                    wd.update_in = NcBufferSlice::from(mixer_out_buf);
                    wd.write_logit = NcBufferSlice::from_tensor(blk.attn_conn, 12ULL);
                    wd.retention_logit = NcBufferSlice::from_tensor(blk.attn_conn, 24ULL);
                    fill_next_reads(wd);
                    wd.M = M;
                    wd.max_forget = nc_cfg.wide_max_forget;
                    wd.eps = nc_cfg.norm_eps;
                    kd->encode_wide_write_read_rmsnorm(enc, wd);
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                } else if (blk.ffn == NemoChonkFfnType::DENSE) {
                    // 1. Write mixer_out via attn_conn + read ffn_in via ffn_conn
                    {
                        const bool use_rht = (blk.rht_dense_w1 != 0u);
                        NcWideFusedDesc wd{};
                        wd.streams = NcBufferSlice::from(streams_buf);
                        wd.has_write = true;
                        wd.update_in = NcBufferSlice::from(mixer_out_buf);
                        wd.write_logit = NcBufferSlice::from_tensor(blk.attn_conn, 12ULL);
                        wd.retention_logit = NcBufferSlice::from_tensor(blk.attn_conn, 24ULL);
                        wd.read_logit1 = NcBufferSlice::from_tensor(blk.ffn_conn, 0ULL);
                        wd.norm_w1 = NcBufferSlice::from_tensor(blk.ffn_norm);
                        wd.out1 = use_rht ? NcBufferSlice{} : NcBufferSlice::from(ffn_in_buf);
                        wd.rht_seed1 = blk.rht_dense_w1;
                        wd.out1_rht = use_rht ? NcBufferSlice::from(ffn_in_rht_buf) : NcBufferSlice{};
                        wd.M = M;
                        wd.max_forget = nc_cfg.wide_max_forget;
                        wd.eps = nc_cfg.norm_eps;
                        kd->encode_wide_write_read_rmsnorm(enc, wd);
                        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    }
                    // 2. DenseFFN w1 + ClampedReLU2 + w2 -> ffn_out_buf
                    const NcBufferSlice ffn_x = (blk.rht_dense_w1 != 0u)
                                                    ? NcBufferSlice::from(ffn_in_rht_buf)
                                                    : NcBufferSlice::from(ffn_in_buf);
                    encode_mlp_w1_w2(enc, ffn_x, blk.dense_w1, blk.dense_w2,
                                     blk.dense_w2_is_a6_inline, NcBufferSlice::from(ffn_out_buf), M);
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                    // 3. Fuse ffn_conn write with next block's read(s) (or final readout for block 39!)
                    NcWideFusedDesc wd{};
                    wd.streams = NcBufferSlice::from(streams_buf);
                    wd.has_write = true;
                    wd.update_in = NcBufferSlice::from(ffn_out_buf);
                    wd.write_logit = NcBufferSlice::from_tensor(blk.ffn_conn, 12ULL);
                    wd.retention_logit = NcBufferSlice::from_tensor(blk.ffn_conn, 24ULL);
                    fill_next_reads(wd);
                    wd.M = M;
                    wd.max_forget = nc_cfg.wide_max_forget;
                    wd.eps = nc_cfg.norm_eps;
                    kd->encode_wide_write_read_rmsnorm(enc, wd);
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                } else {
                    // Shortcut Latent MXFP4 MoE:
                    // Wave 1 (CONCURRENT!): attn_conn write + ffn_in read, router gate, latent_down!
                    {
                        const bool sh_rht = (blk.moe.rht_shared_w1 != 0u);
                        NcWideFusedDesc wd{};
                        wd.streams = NcBufferSlice::from(streams_buf);
                        wd.has_write = true;
                        wd.update_in = NcBufferSlice::from(mixer_out_buf);
                        wd.write_logit = NcBufferSlice::from_tensor(blk.attn_conn, 12ULL);
                        wd.retention_logit = NcBufferSlice::from_tensor(blk.attn_conn, 24ULL);
                        wd.read_logit1 = NcBufferSlice::from_tensor(blk.ffn_conn, 0ULL);
                        wd.norm_w1 = NcBufferSlice::from_tensor(blk.ffn_norm);
                        wd.out1 = sh_rht ? NcBufferSlice{} : NcBufferSlice::from(ffn_in_buf);
                        wd.rht_seed1 = blk.moe.rht_shared_w1;
                        wd.out1_rht = sh_rht ? NcBufferSlice::from(ffn_in_rht_buf) : NcBufferSlice{};
                        wd.M = M;
                        wd.max_forget = nc_cfg.wide_max_forget;
                        wd.eps = nc_cfg.norm_eps;
                        kd->encode_wide_write_read_rmsnorm(enc, wd);

                        NcLinearDesc dg{};
                        dg.x = NcBufferSlice::from(shortcut_in_buf);
                        dg.weight = &blk.moe.gate;
                        dg.y = NcBufferSlice::from(moe_logits_buf);
                        dg.M = M;
                        dg.out_is_f32 = true;
                        kd->encode_linear(enc, dg);

                        NcLinearDesc dld{};
                        dld.x = (blk.moe.rht_shortcut != 0u)
                                    ? NcBufferSlice::from(shortcut_in_rht_buf)
                                    : NcBufferSlice::from(shortcut_in_buf);
                        dld.weight = &blk.moe.latent_down;
                        dld.y = NcBufferSlice::from(moe_latent_in_buf);
                        dld.M = M;
                        kd->encode_linear(enc, dld);
                    }
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                    // Wave 2 (CONCURRENT!): router top-k AND shared_w1 (with fused ClampedRelu2Mlp!)
                    const bool use_sp_sh = (blk.moe.shared_w2_is_a6_inline && cfg.enable_sparse_w2 && M <= 4u);
                    {
                        kd->encode_moe_router_topk_from_logits(
                            enc,
                            NcBufferSlice::from(moe_logits_buf),
                            NcBufferSlice::from_tensor(blk.moe.router_biases),
                            NcBufferSlice::from(moe_topk_ids_buf),
                            NcBufferSlice::from(moe_topk_w_buf),
                            NcBufferSlice{},
                            M,
                            static_cast<uint32_t>(nc_cfg.moe_num_experts),
                            static_cast<uint32_t>(nc_cfg.moe_num_experts_per_tok),
                            nc_cfg.moe_routed_scale,
                            bias_in_logit);

                        NcLinearDesc dsw1{};
                        dsw1.x = (blk.moe.rht_shared_w1 != 0u)
                                     ? NcBufferSlice::from(ffn_in_rht_buf)
                                     : NcBufferSlice::from(ffn_in_buf);
                        dsw1.weight = &blk.moe.shared_w1;
                        dsw1.y = NcBufferSlice::from(dense_h_buf);
                        dsw1.M = M;
                        dsw1.epilogue = NcLinearEpilogue::ClampedRelu2Mlp;
                        kd->encode_linear(enc, dsw1);
                    }
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                    // Wave 3..4: Routed MXFP4 MoE + Overlapped Shared w2 + Fused Reduce-RMSNorm!
                    {
                        NcMxfp4MoeDesc md{};
                        md.latent_in    = NcBufferSlice::from(moe_latent_in_buf);
                        md.w1_q         = NcBufferSlice{blk.moe.experts_w1.mtl_buffer_raw, blk.moe.experts_w1.data_offset};
                        md.w1_s         = NcBufferSlice{blk.moe.experts_w1.mtl_buffer_raw, blk.moe.experts_w1.sb_offset};
                        md.w2_q         = NcBufferSlice{blk.moe.experts_w2.mtl_buffer_raw, blk.moe.experts_w2.data_offset};
                        md.w2_s         = NcBufferSlice{blk.moe.experts_w2.mtl_buffer_raw, blk.moe.experts_w2.sb_offset};
                        md.topk_ids     = NcBufferSlice::from(moe_topk_ids_buf);
                        md.topk_weights = NcBufferSlice::from(moe_topk_w_buf);
                        md.latent_out   = NcBufferSlice::from(moe_latent_out_buf);
                        md.nz_idx       = NcBufferSlice::from(moe_nz_idx_buf);
                        md.nz_val       = NcBufferSlice::from(moe_nz_val_buf);
                        md.nnz_buf      = NcBufferSlice::from(moe_nnz_buf);
                        md.decode_partials = NcBufferSlice::from(moe_dec_part_buf);
                        md.sorted_tok_ids = NcBufferSlice::from(moe_sorted_tok_buf);
                        md.sorted_weights = NcBufferSlice::from(moe_sorted_w_buf);
                        md.inv_slot_map   = NcBufferSlice::from(moe_inv_map_buf);
                        md.tile_meta      = NcBufferSlice::from(moe_tile_meta_buf);
                        md.total_tiles    = NcBufferSlice::from(moe_total_tiles_buf);
                        md.h_sorted       = NcBufferSlice::from(moe_h_sorted_buf);
                        md.y_sorted       = NcBufferSlice::from(moe_y_sorted_buf);
                        md.M              = M;
                        md.num_experts    = static_cast<uint32_t>(nc_cfg.moe_num_experts);
                        md.top_k          = static_cast<uint32_t>(nc_cfg.moe_num_experts_per_tok);
                        md.latent_dim     = static_cast<uint32_t>(nc_cfg.moe_expert_latent_dim);
                        md.expert_hidden  = static_cast<uint32_t>(nc_cfg.moe_expert_hidden_dim);
                        md.clamp_scale    = nc_cfg.squared_relu_tanh_clamp_scale;
                        md.w2_num_splits  = 4u;

                        NcLinearDesc dsw2{};
                        dsw2.x = NcBufferSlice::from(dense_h_buf);
                        dsw2.weight = &blk.moe.shared_w2;
                        dsw2.y = NcBufferSlice::from(shared_out_buf);
                        dsw2.M = M;

                        if (M <= 4u) {
                            // Wave 3A (CONCURRENT): MXFP4 w1 + shared_w2_part (or dense shared_w2)
                            kd->encode_mxfp4_moe_decode_w1(enc, md);
                            if (use_sp_sh) {
                                kd->encode_linear_a6_inline_sk_part(enc, dsw2, NcBufferSlice::from(sp_partials_buf), kNcSparseA6NumSplits);
                            } else {
                                kd->encode_linear(enc, dsw2);
                            }
                            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                            // Wave 3B (CONCURRENT): MXFP4 w2_part (4-way in-group unrolled!) + shared_w2_reduce
                            kd->encode_mxfp4_moe_decode_w2_part(enc, md);
                            if (use_sp_sh) {
                                kd->encode_linear_a6_inline_sk_reduce(enc, dsw2, NcBufferSlice::from(sp_partials_buf), kNcSparseA6NumSplits);
                            }
                            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                            // Wave 3C (FUSED): MXFP4 w2_reduce + latent_norm (+ RHT-128!) -> moe_latent_n_buf!
                            kd->encode_mxfp4_moe_decode_reduce_norm(
                                enc, md,
                                NcBufferSlice::from_tensor(blk.moe.latent_norm),
                                NcBufferSlice::from(moe_latent_n_buf),
                                nc_cfg.norm_eps, blk.moe.rht_latent_up);
                        } else {
                            // Prefill grouped NAX path
                            kd->encode_mxfp4_moe(enc, md);
                            kd->encode_linear(enc, dsw2);
                            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                            const bool up_rht = (blk.moe.rht_latent_up != 0u);
                            kd->encode_rmsnorm(
                                enc,
                                NcBufferSlice::from(moe_latent_out_buf),
                                NcBufferSlice::from_tensor(blk.moe.latent_norm),
                                up_rht ? NcBufferSlice{} : NcBufferSlice::from(moe_latent_n_buf),
                                up_rht ? NcBufferSlice::from(moe_latent_n_buf) : NcBufferSlice{},
                                M, kNcMoeLatentDim, nc_cfg.norm_eps, blk.moe.rht_latent_up,
                                /*write_plain=*/!up_rht);
                        }
                    }
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                    // Wave 5: routed latent_up -> ffn_out_buf
                    {
                        NcLinearDesc dup{};
                        dup.x = NcBufferSlice::from(moe_latent_n_buf);
                        dup.weight = &blk.moe.latent_up;
                        dup.y = NcBufferSlice::from(ffn_out_buf);
                        dup.M = M;
                        kd->encode_linear(enc, dup);
                    }
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                    // Wave 6: FUSED Wide Write (routed_out + shared_out via extra_update!) + Next Block Read(s)!
                    NcWideFusedDesc wd{};
                    wd.streams = NcBufferSlice::from(streams_buf);
                    wd.has_write = true;
                    wd.update_in = NcBufferSlice::from(ffn_out_buf);
                    wd.extra_update = NcBufferSlice::from(shared_out_buf);
                    wd.write_logit = NcBufferSlice::from_tensor(blk.ffn_conn, 12ULL);
                    wd.retention_logit = NcBufferSlice::from_tensor(blk.ffn_conn, 24ULL);
                    fill_next_reads(wd);
                    wd.M = M;
                    wd.max_forget = nc_cfg.wide_max_forget;
                    wd.eps = nc_cfg.norm_eps;
                    kd->encode_wide_write_read_rmsnorm(enc, wd);
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }

                // Optional parity checkpoint of post-block-b streams [M, 3, 3072]
                if (want_hooks && ckpt_set.count(b) > 0u) {
                    snapshot_buf("block_" + std::to_string(b) + "_streams",
                                 streams_buf, M, kNcNumStreams * kNcHiddenSize);
                }
            }

            if (want_hooks && parity_hooks->capture_final_hidden) {
                snapshot_buf("final_hidden", final_hidden_buf, M, kNcHiddenSize);
            }

            // 2. Optional lm_head + GPU argmax in the SAME command buffer!
            if (compute_logits || compute_argmax) {
                const uint32_t lm_rows = logits_all_rows ? M : (use_slot_table ? num_slots : 1u);
                const uint64_t h_off = (!logits_all_rows && !use_slot_table && M > 1u)
                                           ? (uint64_t(M - 1u) * kNcHiddenSize * sizeof(bf16_t))
                                           : 0ULL;
                const NcBufferSlice h_slice = NcBufferSlice::from(final_hidden_buf, h_off);

                if (!compute_logits && compute_argmax && lm_rows <= 4u &&
                    lm_head.entry->dtype == DType::AFFINE6_G64) {
                    // Ultra-fast fused AFFINE6_G64 lm_head + argmax for M=1..4 (zero 1..4 MiB logits DRAM write!)
                    kd->encode_lm_head_a6_argmax_m4(
                        enc, h_slice, lm_head,
                        NcBufferSlice::from(argmax_partials_buf),
                        NcBufferSlice::from(argmax_ids_buf),
                        NcBufferSlice::from(argmax_vals_buf),
                        lm_rows);
                } else {
                    ensure_logits_capacity(lm_rows);
                    NcLinearDesc dlm{};
                    dlm.x = h_slice;
                    dlm.weight = &lm_head;
                    dlm.y = NcBufferSlice::from(logits_buf);
                    dlm.M = lm_rows;
                    dlm.out_is_f32 = true;
                    kd->encode_linear(enc, dlm);
                    if (compute_argmax) {
                        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        kd->encode_argmax_f32(
                            enc,
                            NcBufferSlice::from(logits_buf),
                            NcBufferSlice::from(argmax_ids_buf),
                            NcBufferSlice::from(argmax_vals_buf),
                            NcBufferSlice::from(argmax_partials_buf),
                            lm_rows, static_cast<uint32_t>(nc_cfg.vocab_size));
                    }
                }
            }

            [enc endEncoding];
            commit_and_wait(cb, "run_trunk_chunk");
            if (out_gpu_ms != nullptr) {
                if (cb.GPUEndTime > cb.GPUStartTime) {
                    *out_gpu_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
                }
            }
        }
    }

    // Helper: encode MTP (`mtp_layers.0`) forward pass in ONE command buffer!
    // Assumes `mtp_e_buf [M, 3072]` and `mtp_h_in_buf [M, 3072]` are already populated!
    void run_mtp_chunk(
        uint32_t slot_id,
        uint32_t M,
        uint32_t mtp_past_len,
        bool compute_last_logits,
        bool compute_last_argmax,
        double* out_gpu_ms = nullptr
    ) {
        if (M == 0u || !mtp.valid) return;

        auto* pos_ptr = static_cast<int32_t*>(pos_table_buf.contents);
        for (uint32_t m = 0; m < M; ++m) {
            pos_ptr[m] = static_cast<int32_t>(mtp_past_len + m);
        }
        const uint32_t max_kv_len = mtp_past_len + M;
        const uint32_t eff_topk = effective_dsa_topk(/*is_mtp=*/true);
        if (max_kv_len > eff_topk) {
            ensure_indexer_scratch(M, max_kv_len, eff_topk);
        }
        if (compute_last_logits) {
            ensure_logits_capacity(1u);
        }

        const NcIdxFormat idx_fmt = nc_cfg.mtp_dsa_fp8_indexer ? NcIdxFormat::FP8_UE8M0 : NcIdxFormat::Q8_0;
        const bool bias_in_logit = (nc_cfg.moe_router_bias_space == "logit");

        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue() commandBuffer];
            id<MTLComputeCommandEncoder> enc =
                [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

            // 1. Concat-RMSNorm: [mtp_norm_e(e) | mtp_norm_h(h)] (+ fused RHT-128 for mtp.linear!)
            {
                const bool use_rht = (mtp.rht_linear != 0u);
                kd->encode_mtp_concat_norm(
                    enc,
                    NcBufferSlice::from(mtp_e_buf),
                    NcBufferSlice::from(mtp_h_in_buf),
                    NcBufferSlice::from_tensor(mtp.norm_e),
                    NcBufferSlice::from_tensor(mtp.norm_h),
                    use_rht ? NcBufferSlice{} : NcBufferSlice::from(mtp_cat_buf),
                    use_rht ? NcBufferSlice::from(mtp_cat_buf) : NcBufferSlice{},
                    M, kNcHiddenSize, nc_cfg.norm_eps, mtp.rht_linear, /*write_plain=*/!use_rht);
            }
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            // 2. mtp.linear [3072, 6144] -> mtp_res_buf
            {
                NcLinearDesc dlin{};
                dlin.x = NcBufferSlice::from(mtp_cat_buf);
                dlin.weight = &mtp.linear;
                dlin.y = NcBufferSlice::from(mtp_res_buf);
                dlin.M = M;
                kd->encode_linear(enc, dlin);
            }
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            // 3. Pre-DSA norms (CONCURRENT!): attention_norm AND shortcut_norm on PRE-DSA mtp_res_buf!
            {
                kd->encode_rmsnorm(
                    enc, NcBufferSlice::from(mtp_res_buf),
                    NcBufferSlice::from_tensor(mtp.attention_norm),
                    NcBufferSlice::from(mixer_in_buf),
                    (mtp.dsa.rht_qkv != 0u) ? NcBufferSlice::from(mixer_in_rht_buf) : NcBufferSlice{},
                    M, kNcHiddenSize, nc_cfg.norm_eps, mtp.dsa.rht_qkv, /*write_plain=*/true);

                kd->encode_rmsnorm(
                    enc, NcBufferSlice::from(mtp_res_buf),
                    NcBufferSlice::from_tensor(mtp.shortcut_norm),
                    NcBufferSlice::from(shortcut_in_buf),
                    (mtp.moe.rht_shortcut != 0u) ? NcBufferSlice::from(shortcut_in_rht_buf) : NcBufferSlice{},
                    M, kNcHiddenSize, nc_cfg.norm_eps, mtp.moe.rht_shortcut, /*write_plain=*/true);
            }
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            // 4. MTP DSA (with fused ResAdd -> mtp_res2_buf = mtp_res_buf + attn_out!)
            //    Note: run router gate + latent_down after DSA or concurrently; encode_dsa_mixer
            //    writes to mtp_res2_buf directly.
            const NcBufferSlice mix_plain = NcBufferSlice::from(mixer_in_buf);
            const NcBufferSlice mix_proj = (mtp.dsa.rht_qkv != 0u)
                                               ? NcBufferSlice::from(mixer_in_rht_buf)
                                               : mix_plain;
            encode_dsa_mixer(
                enc, mtp.dsa, mix_plain, mix_proj, NcBufferSlice::from(mtp_res2_buf),
                mtp_kv_pool, mtp_idx_k_pool, mtp_page_table_buf, eff_mtp_kv_quant, idx_fmt,
                /*kv_plane_idx=*/0u, /*num_kv_planes=*/1u, M, slot_id, /*use_slot_table=*/false,
                mtp_past_len, max_kv_len, eff_topk,
                NcLinearEpilogue::ResAdd, NcBufferSlice::from(mtp_res_buf));
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            // 5. MTP Shortcut Latent MoE (CONCURRENT wave: ffn_norm + gate + latent_down)
            {
                const bool sh_rht = (mtp.moe.rht_shared_w1 != 0u);
                kd->encode_rmsnorm(
                    enc, NcBufferSlice::from(mtp_res2_buf),
                    NcBufferSlice::from_tensor(mtp.ffn_norm),
                    sh_rht ? NcBufferSlice{} : NcBufferSlice::from(ffn_in_buf),
                    sh_rht ? NcBufferSlice::from(ffn_in_rht_buf) : NcBufferSlice{},
                    M, kNcHiddenSize, nc_cfg.norm_eps, mtp.moe.rht_shared_w1, /*write_plain=*/!sh_rht);

                NcLinearDesc dg{};
                dg.x = NcBufferSlice::from(shortcut_in_buf);
                dg.weight = &mtp.moe.gate;
                dg.y = NcBufferSlice::from(moe_logits_buf);
                dg.M = M;
                dg.out_is_f32 = true;
                kd->encode_linear(enc, dg);

                NcLinearDesc dld{};
                dld.x = (mtp.moe.rht_shortcut != 0u)
                            ? NcBufferSlice::from(shortcut_in_rht_buf)
                            : NcBufferSlice::from(shortcut_in_buf);
                dld.weight = &mtp.moe.latent_down;
                dld.y = NcBufferSlice::from(moe_latent_in_buf);
                dld.M = M;
                kd->encode_linear(enc, dld);
            }
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            // Wave 6: router top-k + shared_w1 (with fused ClampedRelu2Mlp!)
            const bool use_sp_sh = (mtp.moe.shared_w2_is_a6_inline && cfg.enable_sparse_w2 && M <= 4u);
            {
                kd->encode_moe_router_topk_from_logits(
                    enc,
                    NcBufferSlice::from(moe_logits_buf),
                    NcBufferSlice::from_tensor(mtp.moe.router_biases),
                    NcBufferSlice::from(moe_topk_ids_buf),
                    NcBufferSlice::from(moe_topk_w_buf),
                    NcBufferSlice{},
                    M,
                    static_cast<uint32_t>(nc_cfg.moe_num_experts),
                    static_cast<uint32_t>(nc_cfg.moe_num_experts_per_tok),
                    nc_cfg.moe_routed_scale,
                    bias_in_logit);

                NcLinearDesc dsw1{};
                dsw1.x = (mtp.moe.rht_shared_w1 != 0u)
                             ? NcBufferSlice::from(ffn_in_rht_buf)
                             : NcBufferSlice::from(ffn_in_buf);
                dsw1.weight = &mtp.moe.shared_w1;
                dsw1.y = NcBufferSlice::from(dense_h_buf);
                dsw1.M = M;
                dsw1.epilogue = NcLinearEpilogue::ClampedRelu2Mlp;
                kd->encode_linear(enc, dsw1);
            }
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            // Wave 7..8: MTP MXFP4 routed experts + overlapped shared_w2 + fused reduce-norm!
            {
                NcMxfp4MoeDesc md{};
                md.latent_in    = NcBufferSlice::from(moe_latent_in_buf);
                md.w1_q         = NcBufferSlice{mtp.moe.experts_w1.mtl_buffer_raw, mtp.moe.experts_w1.data_offset};
                md.w1_s         = NcBufferSlice{mtp.moe.experts_w1.mtl_buffer_raw, mtp.moe.experts_w1.sb_offset};
                md.w2_q         = NcBufferSlice{mtp.moe.experts_w2.mtl_buffer_raw, mtp.moe.experts_w2.data_offset};
                md.w2_s         = NcBufferSlice{mtp.moe.experts_w2.mtl_buffer_raw, mtp.moe.experts_w2.sb_offset};
                md.topk_ids     = NcBufferSlice::from(moe_topk_ids_buf);
                md.topk_weights = NcBufferSlice::from(moe_topk_w_buf);
                md.latent_out   = NcBufferSlice::from(moe_latent_out_buf);
                md.nz_idx       = NcBufferSlice::from(moe_nz_idx_buf);
                md.nz_val       = NcBufferSlice::from(moe_nz_val_buf);
                md.nnz_buf      = NcBufferSlice::from(moe_nnz_buf);
                md.decode_partials = NcBufferSlice::from(moe_dec_part_buf);
                md.sorted_tok_ids = NcBufferSlice::from(moe_sorted_tok_buf);
                md.sorted_weights = NcBufferSlice::from(moe_sorted_w_buf);
                md.inv_slot_map   = NcBufferSlice::from(moe_inv_map_buf);
                md.tile_meta      = NcBufferSlice::from(moe_tile_meta_buf);
                md.total_tiles    = NcBufferSlice::from(moe_total_tiles_buf);
                md.h_sorted       = NcBufferSlice::from(moe_h_sorted_buf);
                md.y_sorted       = NcBufferSlice::from(moe_y_sorted_buf);
                md.M              = M;
                md.num_experts    = static_cast<uint32_t>(nc_cfg.moe_num_experts);
                md.top_k          = static_cast<uint32_t>(nc_cfg.moe_num_experts_per_tok);
                md.latent_dim     = static_cast<uint32_t>(nc_cfg.moe_expert_latent_dim);
                md.expert_hidden  = static_cast<uint32_t>(nc_cfg.moe_expert_hidden_dim);
                md.clamp_scale    = nc_cfg.squared_relu_tanh_clamp_scale;
                md.w2_num_splits  = 4u;

                NcLinearDesc dsw2{};
                dsw2.x = NcBufferSlice::from(dense_h_buf);
                dsw2.weight = &mtp.moe.shared_w2;
                dsw2.y = NcBufferSlice::from(shared_out_buf);
                dsw2.M = M;

                if (M <= 4u) {
                    kd->encode_mxfp4_moe_decode_w1(enc, md);
                    if (use_sp_sh) {
                        kd->encode_linear_a6_inline_sk_part(enc, dsw2, NcBufferSlice::from(sp_partials_buf), kNcSparseA6NumSplits);
                    } else {
                        kd->encode_linear(enc, dsw2);
                    }
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                    kd->encode_mxfp4_moe_decode_w2_part(enc, md);
                    if (use_sp_sh) {
                        kd->encode_linear_a6_inline_sk_reduce(enc, dsw2, NcBufferSlice::from(sp_partials_buf), kNcSparseA6NumSplits);
                    }
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                    kd->encode_mxfp4_moe_decode_reduce_norm(
                        enc, md,
                        NcBufferSlice::from_tensor(mtp.moe.latent_norm),
                        NcBufferSlice::from(moe_latent_n_buf),
                        nc_cfg.norm_eps, mtp.moe.rht_latent_up);
                } else {
                    kd->encode_mxfp4_moe(enc, md);
                    kd->encode_linear(enc, dsw2);
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                    const bool up_rht = (mtp.moe.rht_latent_up != 0u);
                    kd->encode_rmsnorm(
                        enc,
                        NcBufferSlice::from(moe_latent_out_buf),
                        NcBufferSlice::from_tensor(mtp.moe.latent_norm),
                        up_rht ? NcBufferSlice{} : NcBufferSlice::from(moe_latent_n_buf),
                        up_rht ? NcBufferSlice::from(moe_latent_n_buf) : NcBufferSlice{},
                        M, kNcMoeLatentDim, nc_cfg.norm_eps, mtp.moe.rht_latent_up,
                        /*write_plain=*/!up_rht);
                }
            }
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            // Wave 9: latent_up with fused ResAdd(shared_out) -> ffn_out_buf
            {
                NcLinearDesc dup{};
                dup.x = NcBufferSlice::from(moe_latent_n_buf);
                dup.weight = &mtp.moe.latent_up;
                dup.y = NcBufferSlice::from(ffn_out_buf);
                dup.aux_in = NcBufferSlice::from(shared_out_buf);
                dup.epilogue = NcLinearEpilogue::ResAdd;
                dup.M = M;
                kd->encode_linear(enc, dup);
            }
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            // Wave 10: mtp_res_buf = mtp_res2_buf + ffn_out_buf
            kd->encode_add_bf16(enc, NcBufferSlice::from(mtp_res2_buf),
                                NcBufferSlice::from(ffn_out_buf),
                                NcBufferSlice::from(mtp_res_buf), M, kNcHiddenSize);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            // Wave 11: mtp_norm -> mtp_h_out_buf
            kd->encode_rmsnorm(enc, NcBufferSlice::from(mtp_res_buf),
                               NcBufferSlice::from_tensor(mtp.norm),
                               NcBufferSlice::from(mtp_h_out_buf), {},
                               M, kNcHiddenSize, nc_cfg.norm_eps, 0u, /*write_plain=*/true);

            // Wave 12 (optional): shared lm_head on last row (M - 1) + argmax!
            if (compute_last_logits || compute_last_argmax) {
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                const uint64_t last_off = uint64_t(M - 1u) * kNcHiddenSize * sizeof(bf16_t);
                const NcBufferSlice h_last = NcBufferSlice::from(mtp_h_out_buf, last_off);
                if (!compute_last_logits && compute_last_argmax &&
                    lm_head.entry->dtype == DType::AFFINE6_G64) {
                    kd->encode_lm_head_a6_argmax_m1(
                        enc, h_last, lm_head,
                        NcBufferSlice::from(argmax_partials_buf),
                        NcBufferSlice::from(argmax_ids_buf),
                        NcBufferSlice::from(argmax_vals_buf));
                } else {
                    ensure_logits_capacity(1u);
                    NcLinearDesc dlm{};
                    dlm.x = h_last;
                    dlm.weight = &lm_head;
                    dlm.y = NcBufferSlice::from(logits_buf);
                    dlm.M = 1u;
                    dlm.out_is_f32 = true;
                    kd->encode_linear(enc, dlm);
                    if (compute_last_argmax) {
                        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        kd->encode_argmax_f32(
                            enc,
                            NcBufferSlice::from(logits_buf),
                            NcBufferSlice::from(argmax_ids_buf),
                            NcBufferSlice::from(argmax_vals_buf),
                            NcBufferSlice::from(argmax_partials_buf),
                            1u, static_cast<uint32_t>(nc_cfg.vocab_size));
                    }
                }
            }

            [enc endEncoding];
            commit_and_wait(cb, "run_mtp_chunk");
            if (out_gpu_ms != nullptr) {
                if (cb.GPUEndTime > cb.GPUStartTime) {
                    *out_gpu_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
                }
            }
        }
    }

    // Bound MTP chunk size by scratch_max_M and the <= 64 MiB long-context indexer score cap!
    uint32_t mtp_chunk_cap(uint32_t mtp_seq_len, uint32_t desired) const noexcept {
        uint32_t chunk = std::min(desired, scratch_max_M);
        const uint32_t mtp_topk = effective_dsa_topk(/*is_mtp=*/true);
        if (mtp_seq_len + chunk > mtp_topk && mtp_seq_len + chunk > 32768u) {
            const uint32_t cap_m =
                std::max(1u, static_cast<uint32_t>(16777216ULL / std::max(mtp_seq_len + 1u, 1u)));
            chunk = std::min(chunk, cap_m);
        }
        return std::max(1u, chunk);
    }

    // Flush any pending MTP KV catch-up tokens on `slot_id` in safe chunks <= scratch_max_M.
    void flush_pending_mtp_catchup(uint32_t slot_id) {
        auto& sl = slots[slot_id];
        if (!mtp.valid || sl.pending_mtp_tokens.empty()) return;
        const uint32_t n = static_cast<uint32_t>(sl.pending_mtp_tokens.size());
        validate_slot_mtp_pages_for_range(slot_id, sl.mtp_seq_len, n);
        uint32_t drained = 0u;
        try {
            while (drained < n) {
                const uint32_t chunk = mtp_chunk_cap(sl.mtp_seq_len, n - drained);
                gather_embeddings_cpu(sl.pending_mtp_tokens.data() + drained, chunk, mtp_e_buf);
                std::memcpy(mtp_h_in_buf.contents,
                            sl.pending_mtp_hidden.data() + static_cast<size_t>(drained) * kNcHiddenSize,
                            static_cast<size_t>(chunk) * kNcHiddenSize * sizeof(bf16_t));
                run_mtp_chunk(slot_id, chunk, sl.mtp_seq_len, /*logits=*/false, /*argmax=*/false);
                sl.mtp_seq_len += chunk;
                drained += chunk;
            }
        } catch (...) {
            if (drained > 0u) {
                sl.pending_mtp_tokens.erase(sl.pending_mtp_tokens.begin(),
                                            sl.pending_mtp_tokens.begin() + drained);
                sl.pending_mtp_hidden.erase(sl.pending_mtp_hidden.begin(),
                                            sl.pending_mtp_hidden.begin() +
                                                static_cast<size_t>(drained) * kNcHiddenSize);
            }
            throw;
        }
        sl.pending_mtp_tokens.clear();
        sl.pending_mtp_hidden.clear();
    }

    // Drain any pending MTP catch-up tokens in chunks <= scratch_max_M (respecting the
    // <= 64 MiB long-context indexer score cap) and run the final step with `root_token` +
    // `last_target_hidden_bf16`. Fuses catch-up + root_token into ONE chunk whenever they fit!
    // Advances `sl.mtp_seq_len` through `root_token`, clears pending catch-up, and returns `m0`
    // (row count of the final chunk, so `root_token`'s MTP output hidden is at row `m0 - 1`).
    uint32_t run_mtp_step0_with_catchup(
        uint32_t slot_id,
        const bf16_t* last_target_hidden_bf16,
        int32_t root_token,
        bool compute_last_logits,
        bool compute_last_argmax
    ) {
        auto& sl = slots[slot_id];
        const uint32_t n_catchup = static_cast<uint32_t>(sl.pending_mtp_tokens.size());
        uint32_t drained = 0u;
        try {
            while (drained < n_catchup) {
                const uint32_t rem = n_catchup - drained;
                const uint32_t max_fused = mtp_chunk_cap(sl.mtp_seq_len, rem + 1u);
                if (rem + 1u <= max_fused) {
                    break; // Remaining catch-up + root_token fit in one fused final step!
                }
                const uint32_t drain_chunk = std::min(rem, mtp_chunk_cap(sl.mtp_seq_len, rem));
                gather_embeddings_cpu(sl.pending_mtp_tokens.data() + drained, drain_chunk, mtp_e_buf);
                std::memcpy(mtp_h_in_buf.contents,
                            sl.pending_mtp_hidden.data() + static_cast<size_t>(drained) * kNcHiddenSize,
                            static_cast<size_t>(drain_chunk) * kNcHiddenSize * sizeof(bf16_t));
                run_mtp_chunk(slot_id, drain_chunk, sl.mtp_seq_len, /*logits=*/false, /*argmax=*/false);
                sl.mtp_seq_len += drain_chunk;
                drained += drain_chunk;
            }

            const uint32_t rem_catchup = n_catchup - drained;
            const uint32_t m0 = rem_catchup + 1u;
            std::vector<int32_t> step0_toks(m0);
            for (uint32_t i = 0; i < rem_catchup; ++i) {
                step0_toks[i] = sl.pending_mtp_tokens[drained + i];
            }
            step0_toks[rem_catchup] = root_token;

            gather_embeddings_cpu(step0_toks.data(), m0, mtp_e_buf);
            if (rem_catchup > 0u) {
                std::memcpy(mtp_h_in_buf.contents,
                            sl.pending_mtp_hidden.data() + static_cast<size_t>(drained) * kNcHiddenSize,
                            static_cast<size_t>(rem_catchup) * kNcHiddenSize * sizeof(bf16_t));
            }
            std::memcpy(static_cast<bf16_t*>(mtp_h_in_buf.contents) +
                            static_cast<size_t>(rem_catchup) * kNcHiddenSize,
                        last_target_hidden_bf16,
                        kNcHiddenSize * sizeof(bf16_t));

            run_mtp_chunk(slot_id, m0, sl.mtp_seq_len, compute_last_logits, compute_last_argmax);
            sl.mtp_seq_len += m0;
            sl.pending_mtp_tokens.clear();
            sl.pending_mtp_hidden.clear();
            return m0;
        } catch (...) {
            if (drained > 0u) {
                sl.pending_mtp_tokens.erase(sl.pending_mtp_tokens.begin(),
                                            sl.pending_mtp_tokens.begin() + drained);
                sl.pending_mtp_hidden.erase(sl.pending_mtp_hidden.begin(),
                                            sl.pending_mtp_hidden.begin() +
                                                static_cast<size_t>(drained) * kNcHiddenSize);
            }
            throw;
        }
    }

    // Encode one Pixtral image into [N_merged * 3072] BF16 in ONE command buffer.
    // Must be called with NemoChonkEngine::vision_mu_ held!
    std::vector<bf16_t> encode_single_image_locked(const NemoChonkImageInput& img, double* out_ms) {
        if (img.height == 0u || img.width == 0u ||
            (img.height % (kNcVisPatchSize * kNcVisMergeSize)) != 0u ||
            (img.width  % (kNcVisPatchSize * kNcVisMergeSize)) != 0u) {
            throw std::invalid_argument(
                "NemoChonkEngine::encode_images: image height/width must be positive multiples of 28");
        }
        const size_t expected_elems = 3ULL * img.height * img.width;
        if (img.pixel_values_chw.size() != expected_elems) {
            throw std::invalid_argument(
                "NemoChonkEngine::encode_images: pixel_values_chw size mismatch");
        }

        bind_vision_weights_locked();
        ensure_vision_scratch(img.height, img.width);

        const uint32_t gh = img.height / kNcVisPatchSize;
        const uint32_t gw = img.width / kNcVisPatchSize;
        const uint32_t S = gh * gw;
        const uint32_t N_m = (gh / kNcVisMergeSize) * (gw / kNcVisMergeSize);

        // Convert normalized float32 CHW -> BF16 CHW (exact match to PyTorch img.to(bfloat16))
        auto* dst_img = static_cast<bf16_t*>(vis_img_buf.contents);
        for (size_t i = 0; i < expected_elems; ++i) {
            dst_img[i] = float_to_bf16_rne(img.pixel_values_chw[i]);
        }
        auto* cu = static_cast<uint32_t*>(vis_cu_buf.contents);
        cu[0] = 0u;
        cu[1] = S;

        const auto t0 = std::chrono::steady_clock::now();
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue() commandBuffer];
            id<MTLComputeCommandEncoder> enc =
                [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

            // 1. 14x14 patch im2col -> [S, 588] BF16
            kd->encode_pixtral_patch_im2col(
                enc, NcBufferSlice::from(vis_img_buf), NcBufferSlice::from(vis_patches_buf),
                img.height, img.width, kNcVisPatchSize);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            // 2. Patch conv GEMM [S, 588] @ [2048, 588]^T -> vis_h_buf [S, 2048]
            {
                NcLinearDesc dpc{};
                dpc.x = NcBufferSlice::from(vis_patches_buf);
                dpc.weight = &vis.patch_conv;
                dpc.y = NcBufferSlice::from(vis_h_buf);
                dpc.M = S;
                kd->encode_linear(enc, dpc);
            }
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            // 3. ln_pre RMSNorm -> vis_x_buf [S, 2048]
            kd->encode_rmsnorm(enc, NcBufferSlice::from(vis_h_buf),
                               NcBufferSlice::from_tensor(vis.ln_pre),
                               NcBufferSlice::from(vis_x_buf), {},
                               S, kNcVisHiddenSize, 1e-5f, 0u, /*write_plain=*/true);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            // 4. 30 Pixtral ViT layers (2D RoPE + NAX bidirectional MHA + SwiGLU)
            for (const auto& lw : vis.layers) {
                kd->encode_rmsnorm(enc, NcBufferSlice::from(vis_x_buf),
                                   NcBufferSlice::from_tensor(lw.attention_norm),
                                   NcBufferSlice::from(vis_norm_buf), {},
                                   S, kNcVisHiddenSize, 1e-5f, 0u, true);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                {
                    NcLinearDesc dqkv{};
                    dqkv.x = NcBufferSlice::from(vis_norm_buf);
                    dqkv.weight = &lw.qkv;
                    dqkv.y = NcBufferSlice::from(vis_qkv_buf);
                    dqkv.M = S;
                    kd->encode_linear(enc, dqkv);
                }
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                kd->encode_pixtral_rope2d(
                    enc,
                    NcBufferSlice::from(vis_qkv_buf, 0ULL),
                    NcBufferSlice::from(vis_qkv_buf, uint64_t(kNcVisHiddenSize) * 2ULL),
                    NcBufferSlice::from(vis_qkv_buf, uint64_t(2u * kNcVisHiddenSize) * 2ULL),
                    {}, {},
                    NcBufferSlice::from(vis_q_rot_buf),
                    NcBufferSlice::from(vis_k_rot_buf),
                    NcBufferSlice::from(vis_v_rot_buf),
                    S, gh, gw, kNcVisNumHeads, kNcVisHeadDim, nc_cfg.vision_rope_theta,
                    /*in_stride=*/3u * kNcVisHiddenSize);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                kd->encode_pixtral_attn(
                    enc,
                    NcBufferSlice::from(vis_q_rot_buf),
                    NcBufferSlice::from(vis_k_rot_buf),
                    NcBufferSlice::from(vis_v_rot_buf),
                    NcBufferSlice::from(vis_cu_buf),
                    NcBufferSlice::from(vis_attn_out_buf),
                    S, S, /*num_segments=*/1u, kNcVisNumHeads, kNcVisHeadDim, kNcVisAttnScale);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                {
                    NcLinearDesc dwo{};
                    dwo.x = NcBufferSlice::from(vis_attn_out_buf);
                    dwo.weight = &lw.wo;
                    dwo.y = NcBufferSlice::from(vis_h_buf);
                    dwo.aux_in = NcBufferSlice::from(vis_x_buf);
                    dwo.epilogue = NcLinearEpilogue::ResAdd;
                    dwo.M = S;
                    kd->encode_linear(enc, dwo);
                }
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                kd->encode_rmsnorm(enc, NcBufferSlice::from(vis_h_buf),
                                   NcBufferSlice::from_tensor(lw.ffn_norm),
                                   NcBufferSlice::from(vis_norm_buf), {},
                                   S, kNcVisHiddenSize, 1e-5f, 0u, true);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                {
                    NcLinearDesc dw13{};
                    dw13.x = NcBufferSlice::from(vis_norm_buf);
                    dw13.weight = &lw.w13;
                    dw13.y = NcBufferSlice::from(vis_w13_buf);
                    dw13.M = S;
                    kd->encode_linear(enc, dw13);
                }
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                kd->encode_pixtral_swiglu(
                    enc,
                    NcBufferSlice::from(vis_w13_buf, 0ULL),
                    NcBufferSlice::from(vis_w13_buf, uint64_t(kNcVisIntermSize) * 2ULL),
                    NcBufferSlice::from(vis_ff_h_buf),
                    S, kNcVisIntermSize, /*in_stride=*/2u * kNcVisIntermSize);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                {
                    NcLinearDesc dw2{};
                    dw2.x = NcBufferSlice::from(vis_ff_h_buf);
                    dw2.weight = &lw.w2;
                    dw2.y = NcBufferSlice::from(vis_x_buf);
                    dw2.aux_in = NcBufferSlice::from(vis_h_buf);
                    dw2.epilogue = NcLinearEpilogue::ResAdd;
                    dw2.M = S;
                    kd->encode_linear(enc, dw2);
                }
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }

            // 5. pre_mm_projector_norm -> vis_norm_buf [S, 2048]
            kd->encode_rmsnorm(enc, NcBufferSlice::from(vis_x_buf),
                               NcBufferSlice::from_tensor(vis.pre_mm_norm),
                               NcBufferSlice::from(vis_norm_buf), {},
                               S, kNcVisHiddenSize, nc_cfg.norm_eps, 0u, true);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            // 6. Channel-major 2x2 PatchMerger gather + linear -> vis_merged_buf [N_m, 2048]
            kd->encode_pixtral_patch_merger_gather(
                enc, NcBufferSlice::from(vis_norm_buf), NcBufferSlice::from(vis_merged_in_buf),
                gh, gw, kNcVisHiddenSize, kNcVisMergeSize);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            {
                NcLinearDesc dpm{};
                dpm.x = NcBufferSlice::from(vis_merged_in_buf);
                dpm.weight = &vis.patch_merger;
                dpm.y = NcBufferSlice::from(vis_merged_buf);
                dpm.M = N_m;
                kd->encode_linear(enc, dpm);
            }
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            // 7. VisionLanguageAdapter: w_in + GELU(tanh) -> w_out [N_m, 3072]
            {
                NcLinearDesc dwin{};
                dwin.x = NcBufferSlice::from(vis_merged_buf);
                dwin.weight = &vis.adapter_w_in;
                dwin.y = NcBufferSlice::from(vis_ad_h_buf);
                dwin.epilogue = NcLinearEpilogue::GeluTanh;
                dwin.M = N_m;
                kd->encode_linear(enc, dwin);
            }
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            {
                NcLinearDesc dwout{};
                dwout.x = NcBufferSlice::from(vis_ad_h_buf);
                dwout.weight = &vis.adapter_w_out;
                dwout.y = NcBufferSlice::from(vis_out_buf);
                dwout.M = N_m;
                kd->encode_linear(enc, dwout);
            }

            [enc endEncoding];
            commit_and_wait(cb, "encode_single_image");
        }
        const double ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        if (out_ms) *out_ms = ms;

        std::vector<bf16_t> out(static_cast<size_t>(N_m) * kNcHiddenSize);
        std::memcpy(out.data(), vis_out_buf.contents, out.size() * sizeof(bf16_t));
        return out;
    }

    // Validate candidate anchor header & page table BEFORE mutating any state (transactional!)
    NemoChonkAnchorHeader validate_anchor_blob(std::span<const uint8_t> blob) const {
        if (blob.size() < sizeof(NemoChonkAnchorHeader)) {
            throw std::invalid_argument("NemoChonkEngine::restore_anchor: blob smaller than 64-byte header");
        }
        NemoChonkAnchorHeader hdr{};
        std::memcpy(&hdr, blob.data(), sizeof(hdr));
        if (hdr.magic != kNemoChonkAnchorMagic || hdr.version != kNemoChonkAnchorVersion) {
            throw std::invalid_argument("NemoChonkEngine::restore_anchor: invalid anchor magic/version");
        }
        if (hdr.page_size != kNcKvPageTokens || hdr.num_gdp_layers != kNcNumGdpBlocks) {
            throw std::invalid_argument("NemoChonkEngine::restore_anchor: geometry mismatch");
        }
        if (hdr.kv_quant != static_cast<uint8_t>(cfg.kv_quant)) {
            throw std::invalid_argument("NemoChonkEngine::restore_anchor: kv_quant mismatch");
        }
        if (hdr.reserved0 != 0u) {
            throw std::invalid_argument("NemoChonkEngine::restore_anchor: non-zero reserved flags");
        }
        uint8_t expected_b3[32];
        parse_blake3_hex32(loader.manifest().content_blake3, expected_b3);
        if (std::memcmp(hdr.content_blake3, expected_b3, 32) != 0) {
            throw std::invalid_argument("NemoChonkEngine::restore_anchor: model content_blake3 mismatch");
        }
        if (hdr.seq_len > cfg.max_seq || hdr.mtp_seq_len > cfg.max_seq) {
            throw std::invalid_argument("NemoChonkEngine::restore_anchor: seq_len exceeds max_seq");
        }
        const uint64_t expected_payload = (hdr.seq_len == 0u)
            ? 0ULL
            : (uint64_t(kNcNumGdpBlocks) * (kNcGdpStateBytes + kNcGdpConvStateBytes));
        if (hdr.payload_bytes != expected_payload ||
            blob.size() != sizeof(NemoChonkAnchorHeader) + expected_payload) {
            throw std::invalid_argument("NemoChonkEngine::restore_anchor: payload byte size mismatch");
        }
        return hdr;
    }

    void validate_candidate_page_table(
        uint32_t slot_id,
        const std::vector<uint32_t>& pages,
        uint32_t seq_len
    ) const {
        const uint32_t needed = (seq_len + kNcKvPageTokens - 1u) / kNcKvPageTokens;
        if (pages.size() > kv_pages_per_slot) {
            throw std::invalid_argument("NemoChonkEngine: page_table exceeds kv_pages_per_slot");
        }
        if (pages.size() < needed) {
            throw std::invalid_argument("NemoChonkEngine: page_table too short for seq_len");
        }
        std::unordered_set<uint32_t> seen;
        seen.reserve(pages.size());
        for (uint32_t pid : pages) {
            if (pid >= kv_pool_pages) {
                throw std::invalid_argument("NemoChonkEngine: physical page_id out of pool bounds");
            }
            if (!seen.insert(pid).second) {
                throw std::invalid_argument("NemoChonkEngine: duplicate physical page_id in page_table");
            }
        }
        // Full symmetric cross-slot writable/read-only non-aliasing check:
        // Logical page `lp` is immutable/shared-safe ONLY when (lp + 1) * 64 <= seq_len.
        // Any writable page (partial tail or pre-allocated suffix) must NEVER alias any page
        // of another active slot, and no page of this slot may alias a writable page of another slot!
        const uint32_t ro_pages = seq_len / kNcKvPageTokens;
        for (uint32_t other = 0; other < cfg.max_slots; ++other) {
            if (other == slot_id) continue;
            const auto& os = slots[other];
            if (os.seq_len == 0u && !os.page_table_explicit) continue;
            const uint32_t o_ro_pages = os.seq_len / kNcKvPageTokens;
            for (size_t op = 0; op < os.page_table.size(); ++op) {
                const uint32_t opid = os.page_table[op];
                if (seen.find(opid) == seen.end()) continue;
                const bool other_writable = (op >= o_ro_pages);
                for (size_t lp = 0; lp < pages.size(); ++lp) {
                    if (pages[lp] != opid) continue;
                    const bool self_writable = (lp >= ro_pages);
                    if (self_writable || other_writable) {
                        throw std::invalid_argument(
                            "NemoChonkEngine: writable physical page " + std::to_string(opid) +
                            " aliases active slot " + std::to_string(other));
                    }
                    break;
                }
            }
        }
    }

    void validate_candidate_mtp_page_table(
        uint32_t slot_id,
        const std::vector<uint32_t>& pages
    ) const {
        if (pages.size() > kv_pages_per_slot) {
            throw std::invalid_argument("NemoChonkEngine: mtp_page_table exceeds kv_pages_per_slot");
        }
        std::unordered_set<uint32_t> seen;
        seen.reserve(pages.size());
        for (uint32_t pid : pages) {
            if (pid >= kv_pool_pages) {
                throw std::invalid_argument("NemoChonkEngine: MTP physical page_id out of pool bounds");
            }
            if (!seen.insert(pid).second) {
                throw std::invalid_argument("NemoChonkEngine: duplicate MTP physical page_id");
            }
        }
        // MTP pages are strictly private per slot (never shared across active slots).
        for (uint32_t other = 0; other < cfg.max_slots; ++other) {
            if (other == slot_id) continue;
            const auto& os = slots[other];
            if (os.mtp_seq_len == 0u && !os.mtp_page_table_explicit) continue;
            for (uint32_t opid : os.mtp_page_table) {
                if (seen.find(opid) != seen.end()) {
                    throw std::invalid_argument(
                        "NemoChonkEngine: MTP page " + std::to_string(opid) +
                        " aliases active slot " + std::to_string(other));
                }
            }
        }
    }
};

// ============================================================================
// NemoChonkEngine Public Implementation
// ============================================================================

NemoChonkEngine::NemoChonkEngine() : impl_(std::make_unique<Impl>()) {}
NemoChonkEngine::~NemoChonkEngine() = default;

void NemoChonkEngine::load(const NemoChonkEngineConfig& cfg) {
    if (cfg.model_dir.empty()) {
        throw std::invalid_argument("NemoChonkEngine::load: model_dir is empty");
    }
    if (cfg.max_slots == 0u || cfg.max_slots > kNcMaxSlotsHardCap) {
        throw std::invalid_argument("NemoChonkEngine::load: max_slots must be in [1, 16]");
    }
    if (cfg.max_seq == 0u || cfg.max_seq > kNcMaxSeqHardCap) {
        throw std::invalid_argument("NemoChonkEngine::load: max_seq must be in [1, 1048576]");
    }

    auto& st = *impl_;
    st.loaded = false;
    st.cfg = cfg;
    st.cfg.prefill_chunk = std::clamp(cfg.prefill_chunk, 64u, 2048u);
    st.cfg.mtp_draft_k = std::min(cfg.mtp_draft_k, kNcMaxDraftK);
    st.instance_id = g_next_nc_engine_instance_id.fetch_add(1u, std::memory_order_relaxed);
    ++st.pool_gen;

    st.ctx = std::make_unique<MetalContext>(cfg.metallib_path);
    st.loader.load(*st.ctx, cfg.model_dir,
                   /*load_ple=*/false, /*ple_gpu_nocopy=*/false,
                   /*load_vision=*/cfg.preload_vision);

    const auto& man = st.loader.manifest();
    if (!man.is_nemochonk()) {
        throw std::runtime_error(
            "NemoChonkEngine::load: checkpoint architecture is '" + man.model_type +
            "' (expected 'nemochonk')");
    }
    st.nc_cfg = man.nemochonk_config;
    if (st.nc_cfg.block_mixer.size() != kNcNumTrunkBlocks) {
        st.nc_cfg.rebuild_blocks_from_pattern();
    }

    st.kd = std::make_unique<NemoChonkKernelDispatcher>(*st.ctx);

    // Optional Tekken v15 tokenizer
    st.has_tok = false;
    if (cfg.load_tokenizer && std::filesystem::exists(cfg.model_dir / "tekken.json")) {
        st.tokenizer.load(cfg.model_dir / "tekken.json");
        st.has_tok = true;
    }

    // Bind all 40 trunk blocks
    st.blocks.clear();
    st.blocks.resize(static_cast<size_t>(st.nc_cfg.n_blocks));
    uint32_t gdp_cnt = 0u, dsa_cnt = 0u;
    auto bind_dsa = [&](const std::string& pref, NcDsaWeights& dw) {
        dw.qkv            = st.loader.get_tensor(pref + "qkv");
        dw.wo             = st.loader.get_tensor(pref + "wo");
        dw.idx_q_norm_w   = st.loader.get_tensor(pref + "idx.q_input_norm.weight");
        dw.idx_q_norm_b   = st.loader.get_tensor(pref + "idx.q_input_norm.bias");
        dw.idx_wq_b       = st.loader.get_tensor(pref + "idx.wq_b");
        dw.idx_wk_weights = st.loader.get_tensor(pref + "idx.wk_weights");
        dw.idx_k_norm_w   = st.loader.get_tensor(pref + "idx.k_norm.weight");
        dw.idx_k_norm_b   = st.loader.get_tensor(pref + "idx.k_norm.bias");
        dw.rht_qkv        = dw.qkv.entry->rht_seed;
        dw.rht_wo         = dw.wo.entry->rht_seed;
        dw.rht_idx_q      = dw.idx_wq_b.entry->rht_seed;
    };
    auto bind_moe = [&](const std::string& pref, NcMoeWeights& mw) {
        mw.gate          = st.loader.get_tensor(pref + "gate");
        mw.router_biases = st.loader.get_tensor(pref + "router_biases");
        mw.latent_down   = st.loader.get_tensor(pref + "latent_down");
        mw.latent_norm   = st.loader.get_tensor(pref + "latent_norm.weight");
        mw.latent_up     = st.loader.get_tensor(pref + "latent_up");
        mw.shared_w1     = st.loader.get_tensor(pref + "shared_w1");
        mw.shared_w2     = st.loader.get_tensor(pref + "shared_w2");
        mw.experts_w1    = st.loader.get_tensor(pref + "experts_w1");
        mw.experts_w2    = st.loader.get_tensor(pref + "experts_w2");
        mw.rht_shortcut  = mw.latent_down.entry->rht_seed;
        mw.rht_latent_up = mw.latent_up.entry->rht_seed;
        mw.rht_shared_w1 = mw.shared_w1.entry->rht_seed;
        mw.shared_w2_is_a6_inline = (mw.shared_w2.entry->dtype == DType::AFFINE6_G64_T_INLINE);
    };

    for (int b = 0; b < st.nc_cfg.n_blocks; ++b) {
        const std::string dp = "layers." + std::to_string(b) + ".";
        auto& blk = st.blocks[static_cast<size_t>(b)];
        blk.mixer = st.nc_cfg.block_mixer[static_cast<size_t>(b)];
        blk.ffn   = st.nc_cfg.block_ffn[static_cast<size_t>(b)];
        blk.attention_norm = st.loader.get_tensor(dp + "attention_norm.weight");
        blk.attn_conn      = st.loader.get_tensor(dp + "attn_conn.logits");

        if (blk.mixer == NemoChonkMixerType::GDP) {
            blk.gdp_idx          = gdp_cnt++;
            blk.gdp_wqkv_gate    = st.loader.get_tensor(dp + "gdp.wqkv_gate");
            blk.gdp_w_decay_beta = st.loader.get_tensor(dp + "gdp.w_decay_beta");
            blk.gdp_conv1d       = st.loader.get_tensor(dp + "gdp.conv1d");
            blk.gdp_a_log        = st.loader.get_tensor(dp + "gdp.A_log");
            blk.gdp_dt_bias      = st.loader.get_tensor(dp + "gdp.dt_bias");
            blk.gdp_o_norm       = st.loader.get_tensor(dp + "gdp.o_norm.weight");
            blk.gdp_wo           = st.loader.get_tensor(dp + "gdp.wo");
            blk.rht_mixer_in     = blk.gdp_wqkv_gate.entry->rht_seed;
            blk.rht_mixer_out    = blk.gdp_wo.entry->rht_seed;
        } else {
            blk.dsa_idx = dsa_cnt++;
            bind_dsa(dp + "dsa.", blk.dsa);
            blk.rht_mixer_in  = blk.dsa.rht_qkv;
            blk.rht_mixer_out = blk.dsa.rht_wo;
        }

        if (blk.ffn == NemoChonkFfnType::DENSE) {
            blk.ffn_norm  = st.loader.get_tensor(dp + "ffn_norm.weight");
            blk.ffn_conn  = st.loader.get_tensor(dp + "ffn_conn.logits");
            blk.dense_w1  = st.loader.get_tensor(dp + "dense.w1");
            blk.dense_w2  = st.loader.get_tensor(dp + "dense.w2");
            blk.rht_dense_w1 = blk.dense_w1.entry->rht_seed;
            blk.dense_w2_is_a6_inline = (blk.dense_w2.entry->dtype == DType::AFFINE6_G64_T_INLINE);
        } else if (blk.ffn == NemoChonkFfnType::MOE) {
            blk.ffn_norm            = st.loader.get_tensor(dp + "ffn_norm.weight");
            blk.ffn_conn            = st.loader.get_tensor(dp + "ffn_conn.logits");
            blk.shortcut_read_logit = st.loader.get_tensor(dp + "moe.shortcut_read_logit");
            blk.shortcut_norm       = st.loader.get_tensor(dp + "moe.shortcut_norm.weight");
            bind_moe(dp + "moe.", blk.moe);
        }
    }
    if (gdp_cnt != kNcNumGdpBlocks || dsa_cnt != kNcNumDsaBlocks) {
        throw std::runtime_error("NemoChonkEngine::load: unexpected GDP/DSA block count");
    }

    // Bind global head & embeddings
    st.wide_readout_logit = st.loader.get_tensor("wide_residual_readout.read_logit");
    st.final_norm         = st.loader.get_tensor("norm.weight");
    st.lm_head            = st.loader.get_tensor("lm_head");
    st.tok_embeddings     = st.loader.get_tensor("tok_embeddings.weight");

    // Bind optional MTP layer
    st.mtp = NcMtpWeights{};
    if (cfg.enable_mtp && st.nc_cfg.mtp_n_layers > 0 && man.find("mtp.linear") != nullptr) {
        st.mtp.norm_e         = st.loader.get_tensor("mtp.norm_e.weight");
        st.mtp.norm_h         = st.loader.get_tensor("mtp.norm_h.weight");
        st.mtp.norm           = st.loader.get_tensor("mtp.norm.weight");
        st.mtp.linear         = st.loader.get_tensor("mtp.linear");
        st.mtp.rht_linear     = st.mtp.linear.entry->rht_seed;
        st.mtp.attention_norm = st.loader.get_tensor("mtp.attention_norm.weight");
        st.mtp.ffn_norm       = st.loader.get_tensor("mtp.ffn_norm.weight");
        st.mtp.shortcut_norm  = st.loader.get_tensor("mtp.shortcut_norm.weight");
        bind_dsa("mtp.dsa.", st.mtp.dsa);
        bind_moe("mtp.moe.", st.mtp.moe);
        st.mtp.valid = true;
    }

    // Effective MTP KV format
    if (cfg.auto_mtp_kv_quant) {
        if (cfg.kv_quant == NcKvFormat::BF16) {
            st.eff_mtp_kv_quant = NcKvFormat::BF16;
        } else if (cfg.kv_quant == NcKvFormat::TrellisKv4b && cfg.max_seq > 131072u) {
            st.eff_mtp_kv_quant = NcKvFormat::TrellisKv4b;
        } else {
            st.eff_mtp_kv_quant = NcKvFormat::Q8_0_G64;
        }
    } else {
        st.eff_mtp_kv_quant = cfg.mtp_kv_quant;
    }

    // Bind Vision immediately only if preload_vision was requested
    {
        std::lock_guard<std::mutex> lock(vision_mu_);
        st.vis.reset();
        if (cfg.preload_vision && man.vision_file_bytes > 0) {
            st.bind_vision_weights_locked();
        }
    }

    // Allocate persistent GPU state pools
    id<MTLDevice> dev = st.device();
    st.kv_pages_per_slot = (st.cfg.max_seq + kNcKvPageTokens - 1u) / kNcKvPageTokens;
    st.kv_pool_pages = (st.cfg.kv_pool_pages > 0u)
                           ? st.cfg.kv_pool_pages
                           : (st.cfg.max_slots * st.kv_pages_per_slot);

    st.trunk_kv_page_bytes  = nc_kv_page_bytes(kNcNumDsaBlocks, st.cfg.kv_quant);
    st.trunk_idx_page_bytes = nc_idx_page_bytes(kNcNumDsaBlocks);
    st.mtp_kv_page_bytes    = st.mtp.valid ? nc_kv_page_bytes(1u, st.eff_mtp_kv_quant) : 0ULL;
    st.mtp_idx_page_bytes   = st.mtp.valid ? nc_idx_page_bytes(1u) : 0ULL;

    const uint64_t gdp_ssm_bytes  = uint64_t(st.cfg.max_slots) * kNcGdpRingSize * kNcNumGdpBlocks * kNcGdpStateBytes;
    const uint64_t gdp_conv_bytes = uint64_t(st.cfg.max_slots) * kNcGdpRingSize * kNcNumGdpBlocks * kNcGdpConvStateBytes;
    const uint64_t kv_bytes       = uint64_t(st.kv_pool_pages) * st.trunk_kv_page_bytes;
    const uint64_t idx_bytes      = uint64_t(st.kv_pool_pages) * st.trunk_idx_page_bytes;
    const uint64_t mtp_kv_bytes   = uint64_t(st.kv_pool_pages) * st.mtp_kv_page_bytes;
    const uint64_t mtp_idx_bytes  = uint64_t(st.kv_pool_pages) * st.mtp_idx_page_bytes;
    const uint64_t pt_bytes       = uint64_t(st.cfg.max_slots) * st.kv_pages_per_slot * sizeof(int32_t);

    st.gdp_ssm_pool       = alloc_shared(dev, gdp_ssm_bytes);
    st.gdp_conv_pool      = alloc_shared(dev, gdp_conv_bytes);
    st.kv_pool            = alloc_shared(dev, kv_bytes);
    st.idx_k_pool         = alloc_shared(dev, idx_bytes);
    st.mtp_kv_pool        = st.mtp.valid ? alloc_shared(dev, mtp_kv_bytes) : nil;
    st.mtp_idx_k_pool     = st.mtp.valid ? alloc_shared(dev, mtp_idx_bytes) : nil;
    st.page_table_buf     = alloc_shared(dev, pt_bytes);
    st.mtp_page_table_buf = st.mtp.valid ? alloc_shared(dev, pt_bytes) : nil;

    st.total_state_bytes = gdp_ssm_bytes + gdp_conv_bytes + kv_bytes + idx_bytes +
                           mtp_kv_bytes + mtp_idx_bytes + pt_bytes + (st.mtp.valid ? pt_bytes : 0ULL);

    if (st.cfg.kv_quant == NcKvFormat::TrellisKv4b ||
        (st.mtp.valid && st.eff_mtp_kv_quant == NcKvFormat::TrellisKv4b)) {
        const auto lut = nc_build_trellis_lut_fp16();
        st.trellis_lut_buf = alloc_shared(dev, lut.size() * sizeof(uint16_t));
        std::memcpy(st.trellis_lut_buf.contents, lut.data(), lut.size() * sizeof(uint16_t));
        st.total_state_bytes += lut.size() * sizeof(uint16_t);
    } else {
        st.trellis_lut_buf = nil;
    }

    // Allocate reusable activation & kernel scratch buffers
    const uint32_t max_M = std::max({st.cfg.prefill_chunk, st.cfg.max_slots, 4u});
    st.scratch_max_M = max_M;
    uint64_t sc_bytes = 0ULL;
    auto alloc_sc = [&](uint64_t b) -> id<MTLBuffer> {
        id<MTLBuffer> buf = alloc_shared(dev, b);
        sc_bytes += buf.length;
        return buf;
    };

    st.embed_buf           = alloc_sc(uint64_t(max_M) * kNcHiddenSize * 2ULL);
    st.streams_buf         = alloc_sc(uint64_t(max_M) * kNcNumStreams * kNcHiddenSize * 2ULL);
    st.mixer_in_buf        = alloc_sc(uint64_t(max_M) * kNcHiddenSize * 2ULL);
    st.mixer_in_rht_buf    = alloc_sc(uint64_t(max_M) * kNcHiddenSize * 2ULL);
    st.shortcut_in_buf     = alloc_sc(uint64_t(max_M) * kNcHiddenSize * 2ULL);
    st.shortcut_in_rht_buf = alloc_sc(uint64_t(max_M) * kNcHiddenSize * 2ULL);
    st.ffn_in_buf          = alloc_sc(uint64_t(max_M) * kNcHiddenSize * 2ULL);
    st.ffn_in_rht_buf      = alloc_sc(uint64_t(max_M) * kNcHiddenSize * 2ULL);
    st.mixer_out_buf       = alloc_sc(uint64_t(max_M) * kNcHiddenSize * 2ULL);
    st.ffn_out_buf         = alloc_sc(uint64_t(max_M) * kNcHiddenSize * 2ULL);
    st.shared_out_buf      = alloc_sc(uint64_t(max_M) * kNcHiddenSize * 2ULL);
    st.final_hidden_buf    = alloc_sc(uint64_t(max_M) * kNcHiddenSize * 2ULL);

    st.gdp_wqkv_buf        = alloc_sc(uint64_t(max_M) * kNcGdpWqkvGateDim * 2ULL);
    st.gdp_db_buf          = alloc_sc(uint64_t(max_M) * kNcGdpDecayBetaDim * 2ULL);
    st.gdp_conv_act_buf    = alloc_sc(uint64_t(max_M) * kNcGdpConvDim * 2ULL);
    st.gdp_o_buf           = alloc_sc(uint64_t(max_M) * kNcGdpOutDim * 2ULL);
    st.gdp_norm_buf        = alloc_sc(uint64_t(max_M) * kNcGdpOutDim * 2ULL);
    st.gdp_wy_scratch_buf  = alloc_sc(nc_gdp_wy_scratch_bytes(max_M));

    st.dsa_qkv_buf         = alloc_sc(uint64_t(max_M) * (kNcDsaOutDim + 2u * kNcDsaHeadDim) * 2ULL);
    st.dsa_attn_out_buf    = alloc_sc(uint64_t(max_M) * kNcDsaOutDim * 2ULL);
    st.dsa_attn_rht_buf    = alloc_sc(uint64_t(max_M) * kNcDsaOutDim * 2ULL);
    st.dsa_idx_wk_buf      = alloc_sc(uint64_t(max_M) * (kNcIdxHeadDim + kNcIdxNumHeads) * 2ULL);
    st.dsa_idx_qn_buf      = alloc_sc(uint64_t(max_M) * kNcHiddenSize * 2ULL);
    st.dsa_idx_q_buf       = alloc_sc(uint64_t(max_M) * kNcIdxNumHeads * kNcIdxHeadDim * 2ULL);
    st.dsa_partial_o_buf   = alloc_sc(nc_dsa_splitkv_partial_o_bytes(kNcSplitKvCapMS, 1u));
    st.dsa_partial_ml_buf  = alloc_sc(nc_dsa_splitkv_partial_ml_bytes(kNcSplitKvCapMS, 1u));

    st.dense_h_buf         = alloc_sc(uint64_t(max_M) * kNcDenseHiddenDim * 2ULL);
    st.sp_active_idx_buf   = alloc_sc(uint64_t(kNcDenseHiddenDim) * sizeof(uint32_t));
    st.sp_active_val_buf   = alloc_sc(uint64_t(kNcDenseHiddenDim) * 16ULL);
    st.sp_nnz_buf          = alloc_sc(256ULL);
    st.sp_partials_buf     = alloc_sc(uint64_t(kNcSparseA6NumSplits) * 4ULL * kNcHiddenSize * sizeof(float));

    st.moe_logits_buf      = alloc_sc(uint64_t(max_M) * kNcMoeNumExperts * sizeof(float));
    st.moe_topk_ids_buf    = alloc_sc(uint64_t(max_M) * kNcMoeTopK * sizeof(int32_t));
    st.moe_topk_w_buf      = alloc_sc(uint64_t(max_M) * kNcMoeTopK * sizeof(float));
    st.moe_latent_in_buf   = alloc_sc(uint64_t(max_M) * kNcMoeLatentDim * 2ULL);
    st.moe_latent_out_buf  = alloc_sc(uint64_t(max_M) * kNcMoeLatentDim * 2ULL);
    st.moe_latent_n_buf    = alloc_sc(uint64_t(max_M) * kNcMoeLatentDim * 2ULL);
    st.moe_nz_idx_buf      = alloc_sc(4ULL * kNcMoeTopK * kNcMoeExpertHidden * sizeof(uint32_t));
    st.moe_nz_val_buf      = alloc_sc(4ULL * kNcMoeTopK * kNcMoeExpertHidden * sizeof(float));
    st.moe_nnz_buf         = alloc_sc(uint64_t(max_M) * kNcMoeTopK * sizeof(uint32_t));
    st.moe_dec_part_buf    = alloc_sc(4ULL * kNcMoeTopK * 8ULL * kNcMoeLatentDim * sizeof(float));
    st.moe_sorted_tok_buf  = alloc_sc(uint64_t(max_M) * kNcMoeTopK * sizeof(uint32_t));
    st.moe_sorted_w_buf    = alloc_sc(uint64_t(max_M) * kNcMoeTopK * sizeof(float));
    st.moe_inv_map_buf     = alloc_sc(uint64_t(max_M) * kNcMoeTopK * sizeof(uint32_t));
    st.moe_tile_meta_buf   = alloc_sc(uint64_t(nc_moe_max_tiles(max_M)) * 16ULL);
    st.moe_total_tiles_buf = alloc_sc(256ULL);
    st.moe_h_sorted_buf    = alloc_sc(uint64_t(max_M) * kNcMoeTopK * kNcMoeExpertHidden * 2ULL);
    st.moe_y_sorted_buf    = alloc_sc(uint64_t(max_M) * kNcMoeTopK * kNcMoeLatentDim * sizeof(float));

    if (st.mtp.valid) {
        st.mtp_e_buf     = alloc_sc(uint64_t(max_M) * kNcHiddenSize * 2ULL);
        st.mtp_h_in_buf  = alloc_sc(uint64_t(max_M) * kNcHiddenSize * 2ULL);
        st.mtp_cat_buf   = alloc_sc(uint64_t(max_M) * 2ULL * kNcHiddenSize * 2ULL);
        st.mtp_res_buf   = alloc_sc(uint64_t(max_M) * kNcHiddenSize * 2ULL);
        st.mtp_res2_buf  = alloc_sc(uint64_t(max_M) * kNcHiddenSize * 2ULL);
        st.mtp_h_out_buf = alloc_sc(uint64_t(max_M) * kNcHiddenSize * 2ULL);
    }

    st.pos_table_buf     = alloc_sc(uint64_t(max_M) * sizeof(int32_t));
    st.slot_table_buf    = alloc_sc(uint64_t(max_M) * sizeof(int32_t));
    st.gdp_slot_ids_buf  = alloc_sc(uint64_t(st.cfg.max_slots) * sizeof(int32_t));
    st.gdp_cur_rings_buf = alloc_sc(uint64_t(st.cfg.max_slots) * sizeof(uint32_t));

    const uint64_t a6_lm_part_b = 4ULL * uint64_t((st.nc_cfg.vocab_size + 63) / 64) * 8ULL;
    const uint64_t argmax_part_b = std::max(nc_argmax_partials_bytes(max_M, 128u), a6_lm_part_b);
    st.argmax_partials_buf = alloc_sc(argmax_part_b);
    st.argmax_ids_buf      = alloc_sc(uint64_t(max_M) * sizeof(int32_t));
    st.argmax_vals_buf     = alloc_sc(uint64_t(max_M) * sizeof(float));

    const uint32_t init_logits_rows = std::max(4u, st.cfg.max_slots);
    st.logits_buf = alloc_sc(uint64_t(init_logits_rows) * uint64_t(st.nc_cfg.vocab_size) * sizeof(float));
    st.logits_cap_rows = init_logits_rows;
    st.total_scratch_bytes = sc_bytes;

    // Initialize slots and atomic page epochs (safe for lock-free ParallelIoPool L2 restore)
    st.slots.assign(st.cfg.max_slots, NcSlotState{});
    st.page_epochs_count = st.kv_pool_pages;
    st.page_epochs = std::make_unique<std::atomic<uint64_t>[]>(st.page_epochs_count);
    for (size_t i = 0; i < st.page_epochs_count; ++i) {
        st.page_epochs[i].store(1ULL, std::memory_order_relaxed);
    }
    st.loaded = true;
    reset_all_slots();
}

double NemoChonkEngine::warmup() {
    impl_->require_loaded();
    const auto t0 = std::chrono::steady_clock::now();
    reset_slot(0u);
    const std::array<int32_t, 2> tok = {1, 2};
    std::vector<bf16_t> h(kNcHiddenSize);
    int32_t arg = 0;
    prefill_slot(0u, tok, {}, nullptr, h.data(), &arg);
    const uint32_t s0 = 0u;
    decode_batch(std::span<const uint32_t>(&s0, 1), std::span<const int32_t>(&arg, 1),
                 nullptr, h.data(), &arg);
    reset_slot(0u);
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

void NemoChonkEngine::ensure_vision_loaded() {
    impl_->require_loaded();
    std::lock_guard<std::mutex> lock(vision_mu_);
    impl_->bind_vision_weights_locked();
}

void NemoChonkEngine::unload_vision() {
    if (!impl_->loaded) return;
    std::lock_guard<std::mutex> lock(vision_mu_);
    impl_->vis.bound.store(false, std::memory_order_release);
    impl_->loader.unload_vision_weights();
    impl_->vis.reset();
}

bool NemoChonkEngine::vision_loaded() const noexcept {
    return impl_->loaded && impl_->loader.vision_gpu_mapped() &&
           impl_->vis.bound.load(std::memory_order_acquire);
}

bool NemoChonkEngine::has_vision_file() const noexcept {
    return impl_->loaded && impl_->loader.manifest().vision_file_bytes > 0;
}

const NemoChonkEngineConfig& NemoChonkEngine::config() const noexcept { return impl_->cfg; }
bool NemoChonkEngine::has_mtp() const noexcept { return impl_->mtp.valid; }
NemoChonkKvQuant NemoChonkEngine::effective_mtp_kv_quant() const noexcept { return impl_->eff_mtp_kv_quant; }
uint32_t NemoChonkEngine::kv_pages_per_slot() const noexcept { return impl_->kv_pages_per_slot; }
uint32_t NemoChonkEngine::kv_pool_pages() const noexcept { return impl_->kv_pool_pages; }
uint32_t NemoChonkEngine::mtp_pool_pages() const noexcept { return impl_->mtp.valid ? impl_->kv_pool_pages : 0u; }
size_t NemoChonkEngine::kv_page_byte_size() const noexcept {
    // Pure immutable trunk DSA KV + Indexer page bytes (MTP uses isolated private pages!)
    return static_cast<size_t>(impl_->trunk_kv_page_bytes + impl_->trunk_idx_page_bytes);
}
uint64_t NemoChonkEngine::pool_generation() const noexcept { return impl_->pool_gen; }
uint64_t NemoChonkEngine::engine_instance_id() const noexcept { return impl_->instance_id; }

uint64_t NemoChonkEngine::gpu_weight_bytes() const noexcept {
    return impl_->loaded ? impl_->loader.manifest().weights_file_bytes : 0ULL;
}
uint64_t NemoChonkEngine::gpu_vision_bytes() const noexcept {
    return vision_loaded() ? impl_->loader.manifest().vision_file_bytes : 0ULL;
}
uint64_t NemoChonkEngine::gpu_state_bytes() const noexcept {
    return impl_->total_state_bytes;
}
uint64_t NemoChonkEngine::gpu_scratch_bytes() const noexcept {
    uint64_t extra = impl_->idx_scores_cap_bytes + impl_->idx_topk_cap_bytes +
                     impl_->idx_state_cap_bytes + impl_->idx_hist_cap_bytes;
    return impl_->total_scratch_bytes + extra;
}
uint64_t NemoChonkEngine::gpu_total_bytes() const noexcept {
    return gpu_weight_bytes() + gpu_vision_bytes() + gpu_state_bytes() + gpu_scratch_bytes();
}

void NemoChonkEngine::set_use_wy_prefill(bool enable) noexcept { impl_->cfg.use_wy_prefill = enable; }
void NemoChonkEngine::set_sparse_w2(bool enable) noexcept { impl_->cfg.enable_sparse_w2 = enable; }
void NemoChonkEngine::set_dsa_topk_override(uint32_t topk) noexcept { impl_->cfg.dsa_topk_override = topk; }

void NemoChonkEngine::reset_slot(uint32_t slot_id) {
    impl_->require_slot(slot_id);
    auto& st = *impl_;
    auto& sl = st.slots[slot_id];
    sl.seq_len = 0u;
    sl.mtp_seq_len = 0u;
    sl.gdp_ring_idx = 0u;
    sl.page_table_explicit = false;
    sl.mtp_page_table_explicit = false;
    sl.pending_mtp_tokens.clear();
    sl.pending_mtp_hidden.clear();
    sl.verify_ring_pending = false;
    ++sl.slot_epoch;

    // Zero active GDP SSM & conv ring slot 0
    std::memset(static_cast<uint8_t*>(st.gdp_ssm_pool.contents) + st.gdp_ssm_slot_ring_offset(slot_id, 0u, 0u),
                0, static_cast<size_t>(kNcNumGdpBlocks * kNcGdpStateBytes));
    std::memset(static_cast<uint8_t*>(st.gdp_conv_pool.contents) + st.gdp_conv_slot_ring_offset(slot_id, 0u, 0u),
                0, static_cast<size_t>(kNcNumGdpBlocks * kNcGdpConvStateBytes));

    // Assign default identity page tables if pool is large enough (standalone mode)
    if (uint64_t(slot_id + 1u) * st.kv_pages_per_slot <= st.kv_pool_pages) {
        sl.page_table.resize(st.kv_pages_per_slot);
        const uint32_t base = slot_id * st.kv_pages_per_slot;
        for (uint32_t p = 0; p < st.kv_pages_per_slot; ++p) {
            sl.page_table[p] = base + p;
        }
        if (st.mtp.valid) {
            sl.mtp_page_table = sl.page_table;
        } else {
            sl.mtp_page_table.clear();
        }
    } else {
        sl.page_table.clear();
        sl.mtp_page_table.clear();
    }
    st.sync_slot_page_table_gpu(slot_id);
    st.sync_slot_mtp_page_table_gpu(slot_id);
}

void NemoChonkEngine::reset_all_slots() {
    impl_->require_loaded();
    for (uint32_t s = 0; s < impl_->cfg.max_slots; ++s) {
        reset_slot(s);
    }
}

uint32_t NemoChonkEngine::slot_seq_len(uint32_t slot_id) const {
    impl_->require_slot(slot_id);
    return impl_->slots[slot_id].seq_len;
}

uint32_t NemoChonkEngine::slot_mtp_seq_len(uint32_t slot_id) const {
    impl_->require_slot(slot_id);
    return impl_->slots[slot_id].mtp_seq_len;
}

void NemoChonkEngine::set_slot_page_table(uint32_t slot_id, const std::vector<uint32_t>& pages) {
    impl_->require_slot(slot_id);
    auto& st = *impl_;
    st.validate_candidate_page_table(slot_id, pages, st.slots[slot_id].seq_len);
    st.slots[slot_id].page_table = pages;
    st.slots[slot_id].page_table_explicit = !pages.empty();
    st.sync_slot_page_table_gpu(slot_id);
}

void NemoChonkEngine::clear_slot_page_table(uint32_t slot_id) {
    impl_->require_slot(slot_id);
    impl_->slots[slot_id].page_table.clear();
    impl_->slots[slot_id].page_table_explicit = false;
    impl_->sync_slot_page_table_gpu(slot_id);
}

void NemoChonkEngine::replace_slot_page(uint32_t slot_id, size_t logical_page_idx, uint32_t new_page_id) {
    impl_->require_slot(slot_id);
    auto& st = *impl_;
    if (logical_page_idx >= st.kv_pages_per_slot || new_page_id >= st.kv_pool_pages) {
        throw std::out_of_range("NemoChonkEngine::replace_slot_page: index out of range");
    }
    auto& pt = st.slots[slot_id].page_table;
    if (logical_page_idx >= pt.size()) {
        throw std::out_of_range("NemoChonkEngine::replace_slot_page: logical_page_idx >= page_table.size()");
    }
    std::vector<uint32_t> cand = pt;
    cand[logical_page_idx] = new_page_id;
    st.validate_candidate_page_table(slot_id, cand, st.slots[slot_id].seq_len);
    pt = std::move(cand);
    st.sync_slot_page_table_gpu(slot_id);
}

const std::vector<uint32_t>& NemoChonkEngine::slot_page_table(uint32_t slot_id) const {
    impl_->require_slot(slot_id);
    return impl_->slots[slot_id].page_table;
}

void NemoChonkEngine::set_slot_mtp_page_table(uint32_t slot_id, const std::vector<uint32_t>& pages) {
    impl_->require_slot(slot_id);
    auto& st = *impl_;
    if (!st.mtp.valid) return;
    st.validate_candidate_mtp_page_table(slot_id, pages);
    st.slots[slot_id].mtp_page_table = pages;
    st.slots[slot_id].mtp_page_table_explicit = !pages.empty();
    st.sync_slot_mtp_page_table_gpu(slot_id);
}

void NemoChonkEngine::clear_slot_mtp_page_table(uint32_t slot_id) {
    impl_->require_slot(slot_id);
    auto& st = *impl_;
    st.slots[slot_id].mtp_page_table.clear();
    st.slots[slot_id].mtp_page_table_explicit = false;
    st.slots[slot_id].mtp_seq_len = 0u;
    st.slots[slot_id].pending_mtp_tokens.clear();
    st.slots[slot_id].pending_mtp_hidden.clear();
    st.sync_slot_mtp_page_table_gpu(slot_id);
}

const std::vector<uint32_t>& NemoChonkEngine::slot_mtp_page_table(uint32_t slot_id) const {
    impl_->require_slot(slot_id);
    return impl_->slots[slot_id].mtp_page_table;
}

bool NemoChonkEngine::slot_mtp_synced(uint32_t slot_id) const {
    impl_->require_slot(slot_id);
    const auto& st = *impl_;
    if (!st.mtp.valid || !st.cfg.enable_mtp) return false;
    const auto& sl = st.slots[slot_id];
    if (sl.seq_len == 0u) return false;
    return (sl.mtp_seq_len + static_cast<uint32_t>(sl.pending_mtp_tokens.size()) + 1u == sl.seq_len);
}

void NemoChonkEngine::queue_pending_mtp_catchup(
    uint32_t slot_id,
    std::span<const int32_t> accepted_tokens,
    const bf16_t* accepted_target_hidden_bf16
) {
    impl_->require_slot(slot_id);
    auto& sl = impl_->slots[slot_id];
    if (!impl_->mtp.valid || accepted_tokens.empty()) return;
    if (!accepted_target_hidden_bf16) {
        throw std::invalid_argument("NemoChonkEngine::queue_pending_mtp_catchup: null hidden pointer");
    }
    const size_t n = accepted_tokens.size();
    const size_t old_n = sl.pending_mtp_tokens.size();
    sl.pending_mtp_tokens.reserve(old_n + n);
    sl.pending_mtp_hidden.resize((old_n + n) * kNcHiddenSize);
    std::memcpy(sl.pending_mtp_hidden.data() + old_n * kNcHiddenSize,
                accepted_target_hidden_bf16,
                n * kNcHiddenSize * sizeof(bf16_t));
    sl.pending_mtp_tokens.insert(sl.pending_mtp_tokens.end(),
                                 accepted_tokens.begin(), accepted_tokens.end());
}

void NemoChonkEngine::clear_pending_mtp_catchup(uint32_t slot_id) {
    impl_->require_slot(slot_id);
    auto& sl = impl_->slots[slot_id];
    sl.pending_mtp_tokens.clear();
    sl.pending_mtp_hidden.clear();
}

bool NemoChonkEngine::read_kv_page_bytes(uint32_t page_id, void* dst, size_t dst_bytes) const {
    if (!impl_->loaded || page_id >= impl_->kv_pool_pages || !dst) return false;
    const size_t need = kv_page_byte_size();
    if (dst_bytes < need) return false;
    auto* out = static_cast<uint8_t*>(dst);
    const auto& st = *impl_;
    std::memcpy(out, static_cast<const uint8_t*>(st.kv_pool.contents) + page_id * st.trunk_kv_page_bytes,
                st.trunk_kv_page_bytes);
    out += st.trunk_kv_page_bytes;
    std::memcpy(out, static_cast<const uint8_t*>(st.idx_k_pool.contents) + page_id * st.trunk_idx_page_bytes,
                st.trunk_idx_page_bytes);
    return true;
}

bool NemoChonkEngine::write_kv_page_bytes(uint32_t page_id, const void* src, size_t src_bytes) {
    if (!impl_->loaded || page_id >= impl_->kv_pool_pages || !src) return false;
    const size_t need = kv_page_byte_size();
    if (src_bytes != need) return false;
    const auto* in = static_cast<const uint8_t*>(src);
    auto& st = *impl_;
    std::memcpy(static_cast<uint8_t*>(st.kv_pool.contents) + page_id * st.trunk_kv_page_bytes,
                in, st.trunk_kv_page_bytes);
    in += st.trunk_kv_page_bytes;
    std::memcpy(static_cast<uint8_t*>(st.idx_k_pool.contents) + page_id * st.trunk_idx_page_bytes,
                in, st.trunk_idx_page_bytes);
    st.page_epochs[page_id].fetch_add(1ULL, std::memory_order_release);
    st.write_seq_counter.fetch_add(1ULL, std::memory_order_release);
    return true;
}

std::vector<uint8_t> NemoChonkEngine::capture_anchor(uint32_t slot_id) {
    impl_->require_slot(slot_id);
    auto& st = *impl_;
    const auto& sl = st.slots[slot_id];

    NemoChonkAnchorHeader hdr{};
    hdr.magic = kNemoChonkAnchorMagic;
    hdr.version = kNemoChonkAnchorVersion;
    hdr.kv_quant = static_cast<uint8_t>(st.cfg.kv_quant);
    hdr.mtp_kv_quant = static_cast<uint8_t>(st.eff_mtp_kv_quant);
    hdr.has_mtp = st.mtp.valid ? 1u : 0u;
    hdr.reserved0 = 0u;
    hdr.page_size = kNcKvPageTokens;
    hdr.num_gdp_layers = kNcNumGdpBlocks;
    hdr.seq_len = sl.seq_len;
    // Trunk-only anchor: MTP KV lives in private per-slot pages and is never restored from L1/L2!
    hdr.mtp_seq_len = 0u;
    const uint64_t ssm_b = uint64_t(kNcNumGdpBlocks) * kNcGdpStateBytes;
    const uint64_t conv_b = uint64_t(kNcNumGdpBlocks) * kNcGdpConvStateBytes;
    hdr.payload_bytes = (sl.seq_len == 0u) ? 0ULL : (ssm_b + conv_b);
    parse_blake3_hex32(st.loader.manifest().content_blake3, hdr.content_blake3);

    std::vector<uint8_t> blob(sizeof(hdr) + static_cast<size_t>(hdr.payload_bytes));
    std::memcpy(blob.data(), &hdr, sizeof(hdr));
    if (hdr.payload_bytes > 0ULL) {
        uint8_t* dst = blob.data() + sizeof(hdr);
        std::memcpy(dst,
                    static_cast<const uint8_t*>(st.gdp_ssm_pool.contents) +
                        st.gdp_ssm_slot_ring_offset(slot_id, sl.gdp_ring_idx, 0u),
                    static_cast<size_t>(ssm_b));
        std::memcpy(dst + ssm_b,
                    static_cast<const uint8_t*>(st.gdp_conv_pool.contents) +
                        st.gdp_conv_slot_ring_offset(slot_id, sl.gdp_ring_idx, 0u),
                    static_cast<size_t>(conv_b));
    }
    return blob;
}

void NemoChonkEngine::restore_anchor(uint32_t slot_id, std::span<const uint8_t> blob) {
    impl_->require_slot(slot_id);
    restore_anchor_with_page_table(slot_id, blob, impl_->slots[slot_id].page_table);
}

void NemoChonkEngine::restore_anchor_with_page_table(
    uint32_t slot_id,
    std::span<const uint8_t> blob,
    const std::vector<uint32_t>& pages
) {
    impl_->require_slot(slot_id);
    auto& st = *impl_;

    // Phase 1: Validate ALL invariants BEFORE mutating any state!
    const NemoChonkAnchorHeader hdr = st.validate_anchor_blob(blob);
    st.validate_candidate_page_table(slot_id, pages, hdr.seq_len);

    // Phase 2: Atomic state commit
    auto& sl = st.slots[slot_id];
    sl.page_table = pages;
    sl.page_table_explicit = !pages.empty();
    st.sync_slot_page_table_gpu(slot_id);
    sl.seq_len = hdr.seq_len;
    sl.mtp_seq_len = 0u;
    sl.gdp_ring_idx = 0u;
    sl.pending_mtp_tokens.clear();
    sl.pending_mtp_hidden.clear();
    sl.verify_ring_pending = false;
    ++sl.slot_epoch;

    const uint64_t ssm_b = uint64_t(kNcNumGdpBlocks) * kNcGdpStateBytes;
    const uint64_t conv_b = uint64_t(kNcNumGdpBlocks) * kNcGdpConvStateBytes;
    uint8_t* dst_ssm = static_cast<uint8_t*>(st.gdp_ssm_pool.contents) + st.gdp_ssm_slot_ring_offset(slot_id, 0u, 0u);
    uint8_t* dst_conv = static_cast<uint8_t*>(st.gdp_conv_pool.contents) + st.gdp_conv_slot_ring_offset(slot_id, 0u, 0u);
    if (hdr.payload_bytes == 0ULL) {
        std::memset(dst_ssm, 0, static_cast<size_t>(ssm_b));
        std::memset(dst_conv, 0, static_cast<size_t>(conv_b));
    } else {
        const uint8_t* src = blob.data() + sizeof(NemoChonkAnchorHeader);
        std::memcpy(dst_ssm, src, static_cast<size_t>(ssm_b));
        std::memcpy(dst_conv, src + ssm_b, static_cast<size_t>(conv_b));
    }
}

NemoChonkSlotSnapshot NemoChonkEngine::snapshot_slot_state(uint32_t slot_id) {
    impl_->require_slot(slot_id);
    auto& st = *impl_;
    const auto& sl = st.slots[slot_id];
    NemoChonkSlotSnapshot snap;
    snap.slot_id = slot_id;
    snap.seq_len = sl.seq_len;
    snap.mtp_seq_len = sl.mtp_seq_len;
    snap.gdp_ring_idx = sl.gdp_ring_idx;
    snap.kv_quant = st.cfg.kv_quant;
    snap.mtp_kv_quant = st.eff_mtp_kv_quant;
    snap.has_mtp = st.mtp.valid;
    snap.engine_instance_id = st.instance_id;
    snap.pool_generation = st.pool_gen;
    snap.slot_epoch = sl.slot_epoch;
    snap.snapshot_write_seq = st.write_seq_counter.load(std::memory_order_acquire);
    snap.page_table = sl.page_table;
    snap.mtp_page_table = sl.mtp_page_table;
    snap.page_epochs.reserve(sl.page_table.size());
    for (uint32_t pid : sl.page_table) {
        snap.page_epochs.push_back((pid < st.page_epochs_count)
            ? st.page_epochs[pid].load(std::memory_order_acquire)
            : 0ULL);
    }
    snap.pending_mtp_tokens = sl.pending_mtp_tokens;
    snap.pending_mtp_hidden = sl.pending_mtp_hidden;

    // Capture raw GDP SSM + conv state without flushing pending MTP catchup
    NemoChonkAnchorHeader hdr{};
    hdr.magic = kNemoChonkAnchorMagic;
    hdr.version = kNemoChonkAnchorVersion;
    hdr.kv_quant = static_cast<uint8_t>(st.cfg.kv_quant);
    hdr.mtp_kv_quant = static_cast<uint8_t>(st.eff_mtp_kv_quant);
    hdr.has_mtp = st.mtp.valid ? 1u : 0u;
    hdr.page_size = kNcKvPageTokens;
    hdr.num_gdp_layers = kNcNumGdpBlocks;
    hdr.seq_len = sl.seq_len;
    hdr.mtp_seq_len = sl.mtp_seq_len;
    const uint64_t ssm_b = uint64_t(kNcNumGdpBlocks) * kNcGdpStateBytes;
    const uint64_t conv_b = uint64_t(kNcNumGdpBlocks) * kNcGdpConvStateBytes;
    hdr.payload_bytes = (sl.seq_len == 0u) ? 0ULL : (ssm_b + conv_b);
    parse_blake3_hex32(st.loader.manifest().content_blake3, hdr.content_blake3);
    snap.anchor_blob.resize(sizeof(hdr) + static_cast<size_t>(hdr.payload_bytes));
    std::memcpy(snap.anchor_blob.data(), &hdr, sizeof(hdr));
    if (hdr.payload_bytes > 0ULL) {
        uint8_t* dst = snap.anchor_blob.data() + sizeof(hdr);
        std::memcpy(dst,
                    static_cast<const uint8_t*>(st.gdp_ssm_pool.contents) +
                        st.gdp_ssm_slot_ring_offset(slot_id, sl.gdp_ring_idx, 0u),
                    static_cast<size_t>(ssm_b));
        std::memcpy(dst + ssm_b,
                    static_cast<const uint8_t*>(st.gdp_conv_pool.contents) +
                        st.gdp_conv_slot_ring_offset(slot_id, sl.gdp_ring_idx, 0u),
                    static_cast<size_t>(conv_b));
    }
    return snap;
}

void NemoChonkEngine::rollback_slot_state(uint32_t slot_id, const NemoChonkSlotSnapshot& snap) {
    impl_->require_slot(slot_id);
    auto& st = *impl_;
    if (snap.engine_instance_id != st.instance_id || snap.pool_generation != st.pool_gen) {
        throw std::invalid_argument("NemoChonkEngine::rollback_slot_state: snapshot from different engine/pool");
    }
    if (snap.page_table.size() != snap.page_epochs.size()) {
        throw std::invalid_argument("NemoChonkEngine::rollback_slot_state: corrupted snapshot page epochs");
    }
    if (snap.pending_mtp_hidden.size() != snap.pending_mtp_tokens.size() * kNcHiddenSize) {
        throw std::invalid_argument("NemoChonkEngine::rollback_slot_state: corrupted snapshot pending MTP state");
    }
    for (size_t i = 0; i < snap.page_table.size(); ++i) {
        const uint32_t pid = snap.page_table[i];
        if (pid >= st.kv_pool_pages || pid >= st.page_epochs_count ||
            st.page_epochs[pid].load(std::memory_order_acquire) != snap.page_epochs[i]) {
            throw std::invalid_argument("NemoChonkEngine::rollback_slot_state: physical page was overwritten");
        }
    }
    restore_anchor_with_page_table(slot_id, snap.anchor_blob, snap.page_table);
    auto& sl = st.slots[slot_id];
    if (st.mtp.valid) {
        sl.mtp_page_table = snap.mtp_page_table;
        sl.mtp_seq_len = snap.mtp_seq_len;
        st.sync_slot_mtp_page_table_gpu(slot_id);
    }
    sl.pending_mtp_tokens = snap.pending_mtp_tokens;
    sl.pending_mtp_hidden = snap.pending_mtp_hidden;
}

std::vector<std::vector<bf16_t>> NemoChonkEngine::encode_images(
    std::span<const NemoChonkImageInput> images,
    double* out_vision_ms
) {
    impl_->require_loaded();
    std::lock_guard<std::mutex> lock(vision_mu_);
    std::vector<std::vector<bf16_t>> results;
    results.reserve(images.size());
    double total_ms = 0.0;
    for (const auto& img : images) {
        double one_ms = 0.0;
        results.push_back(impl_->encode_single_image_locked(img, &one_ms));
        total_ms += one_ms;
    }
    if (out_vision_ms) *out_vision_ms = total_ms;
    return results;
}

void NemoChonkEngine::prefill_slot(
    uint32_t slot_id,
    std::span<const int32_t> token_ids,
    std::span<const NemoChonkImageInput> images,
    float* out_logits_last_f32,
    bf16_t* out_last_hidden_bf16,
    int32_t* out_argmax_last,
    float* out_logits_all_f32,
    bf16_t* out_all_hidden_bf16,
    const NemoChonkParityHooks* parity_hooks,
    double* out_vision_ms
) {
    impl_->require_slot(slot_id);
    if (token_ids.empty()) return;

    auto& st = *impl_;
    auto& sl = st.slots[slot_id];
    const uint32_t T = static_cast<uint32_t>(token_ids.size());
    st.validate_slot_pages_for_range(slot_id, sl.seq_len, T);

    // Optional Pixtral 30L Vision encoding (lazy-loads vision.hmq on first image!)
    std::vector<bf16_t> all_img_embeds;
    size_t total_img_tokens = 0;
    if (!images.empty()) {
        double vms = 0.0;
        const auto per_img = encode_images(images, &vms);
        if (out_vision_ms) *out_vision_ms = vms;
        size_t total_elems = 0;
        for (const auto& v : per_img) total_elems += v.size();
        all_img_embeds.reserve(total_elems);
        for (const auto& v : per_img) {
            all_img_embeds.insert(all_img_embeds.end(), v.begin(), v.end());
        }
        total_img_tokens = total_elems / kNcHiddenSize;
        size_t prompt_img_toks = 0;
        for (int32_t tid : token_ids) {
            if (tid == st.nc_cfg.vision_image_token_id) ++prompt_img_toks;
        }
        if (prompt_img_toks != total_img_tokens) {
            throw std::invalid_argument(
                "NemoChonkEngine::prefill_slot: prompt [IMG] count (" + std::to_string(prompt_img_toks) +
                ") != vision merged token count (" + std::to_string(total_img_tokens) + ")");
        }
    } else if (out_vision_ms) {
        *out_vision_ms = 0.0;
    }

    // If MTP is enabled and T >= 2 (or continuing a sequence), keep target hidden states to prefill MTP!
    const bool need_all_h_for_mtp = (st.mtp.valid && st.cfg.enable_mtp && (sl.seq_len + T >= 2u));
    std::vector<bf16_t> mtp_h_buf_host;
    if (need_all_h_for_mtp && out_all_hidden_bf16 == nullptr) {
        mtp_h_buf_host.resize(static_cast<size_t>(T) * kNcHiddenSize);
    }
    bf16_t* all_h_dst = out_all_hidden_bf16 ? out_all_hidden_bf16
                                            : (need_all_h_for_mtp ? mtp_h_buf_host.data() : nullptr);

    const bool want_hooks = (parity_hooks != nullptr && parity_hooks->enabled && parity_hooks->on_tensor);
    std::unordered_map<std::string, std::vector<float>> hook_accum;
    std::unordered_map<std::string, uint32_t> hook_cols;

    const uint32_t start_seq = sl.seq_len;
    const uint32_t eff_topk = st.effective_dsa_topk(/*is_mtp=*/false);
    size_t img_cursor = 0;

    uint32_t offset = 0u;
    while (offset < T) {
        const uint32_t cur_pos = sl.seq_len;
        uint32_t chunk = std::min(T - offset, st.scratch_max_M);
        // Bound sparse indexer score buffer <= 64 MiB at ultra-long contexts (> 32K)
        if (cur_pos + chunk > eff_topk && cur_pos + chunk > 32768u) {
            const uint32_t cap_m = std::max(1u, static_cast<uint32_t>(16777216ULL / std::max(cur_pos + 1u, 1u)));
            chunk = std::min(chunk, cap_m);
        }
        const bool is_last_chunk = (offset + chunk == T);

        st.gather_embeddings_cpu(
            token_ids.data() + offset, chunk, st.embed_buf,
            all_img_embeds.empty() ? nullptr : all_img_embeds.data(),
            total_img_tokens, &img_cursor);

        const uint32_t cur_ring = sl.gdp_ring_idx;
        const bool use_ring_dec = (chunk <= 4u);
        const uint32_t next_ring = use_ring_dec
                                       ? ((cur_ring + chunk) % kNcGdpRingSize)
                                       : ((cur_ring + 1u) % kNcGdpRingSize);

        const bool want_logits = (out_logits_all_f32 != nullptr) ||
                                 (is_last_chunk && out_logits_last_f32 != nullptr);
        const bool want_argmax = (is_last_chunk && out_argmax_last != nullptr);
        const bool logits_all = (out_logits_all_f32 != nullptr);

        std::vector<ParityCaptureBuf> captures;
        st.run_trunk_chunk(
            &slot_id, /*num_slots=*/1u, /*M_per_slot=*/chunk,
            &cur_pos, &cur_ring,
            use_ring_dec, next_ring,
            want_logits, logits_all, want_argmax,
            want_hooks ? parity_hooks : nullptr,
            want_hooks ? &captures : nullptr);

        sl.seq_len += chunk;
        sl.gdp_ring_idx = next_ring;
        sl.verify_ring_pending = false;

        if (all_h_dst != nullptr) {
            std::memcpy(all_h_dst + static_cast<size_t>(offset) * kNcHiddenSize,
                        st.final_hidden_buf.contents,
                        static_cast<size_t>(chunk) * kNcHiddenSize * sizeof(bf16_t));
        }
        if (out_logits_all_f32 != nullptr) {
            std::memcpy(out_logits_all_f32 + static_cast<size_t>(offset) * st.nc_cfg.vocab_size,
                        st.logits_buf.contents,
                        static_cast<size_t>(chunk) * st.nc_cfg.vocab_size * sizeof(float));
        }
        if (is_last_chunk) {
            if (out_last_hidden_bf16 != nullptr) {
                std::memcpy(out_last_hidden_bf16,
                            static_cast<const bf16_t*>(st.final_hidden_buf.contents) +
                                static_cast<size_t>(chunk - 1u) * kNcHiddenSize,
                            kNcHiddenSize * sizeof(bf16_t));
            }
            if (out_logits_last_f32 != nullptr) {
                const size_t src_row = logits_all ? static_cast<size_t>(chunk - 1u) : 0u;
                std::memcpy(out_logits_last_f32,
                            static_cast<const float*>(st.logits_buf.contents) + src_row * st.nc_cfg.vocab_size,
                            static_cast<size_t>(st.nc_cfg.vocab_size) * sizeof(float));
            }
            if (out_argmax_last != nullptr) {
                const size_t src_idx = logits_all ? static_cast<size_t>(chunk - 1u) : 0u;
                *out_argmax_last = static_cast<const int32_t*>(st.argmax_ids_buf.contents)[src_idx];
            }
        }

        if (want_hooks) {
            for (const auto& cap : captures) {
                const auto* src = static_cast<const bf16_t*>(cap.buf.contents);
                const size_t n = static_cast<size_t>(cap.rows) * cap.cols;
                auto& vec = hook_accum[cap.tag];
                const size_t old_sz = vec.size();
                vec.resize(old_sz + n);
                for (size_t i = 0; i < n; ++i) vec[old_sz + i] = bf16_to_float(src[i]);
                hook_cols[cap.tag] = cap.cols;
            }
        }
        offset += chunk;
    }

    // Flush parity hook tensors in full [T, cols] shape
    if (want_hooks) {
        for (const auto& [tag, vec] : hook_accum) {
            parity_hooks->on_tensor(tag, vec.data(), T, hook_cols[tag]);
        }
    }

    // Prefill MTP KV/Indexer cache with (token_ids[1..T-1], target_hidden[0..T-2]) on fresh prompt!
    // For incremental prefill after an existing prefix (start_seq > 0), caller uses prefill_slot_with_embeds,
    // forward_mtp_slot, or decode_verify_slot_mtp with the previous hidden state.
    if (need_all_h_for_mtp && start_seq == 0u && T >= 2u && all_h_dst != nullptr) {
        const uint32_t mtp_T = T - 1u;
        st.validate_slot_mtp_pages_for_range(slot_id, sl.mtp_seq_len, mtp_T);
        uint32_t m_off = 0u;
        const uint32_t mtp_topk = st.effective_dsa_topk(/*is_mtp=*/true);
        size_t mtp_img_cursor = 0;
        // If token 0 was an image token, skip its embedding (impossible in Mistral v15 since BOS=1, but safe!)
        if (!all_img_embeds.empty() && token_ids[0] == st.nc_cfg.vision_image_token_id) {
            mtp_img_cursor = 1;
        }
        while (m_off < mtp_T) {
            uint32_t chunk = std::min(mtp_T - m_off, st.scratch_max_M);
            if (sl.mtp_seq_len + chunk > mtp_topk && sl.mtp_seq_len + chunk > 32768u) {
                const uint32_t cap_m = std::max(1u, static_cast<uint32_t>(16777216ULL / std::max(sl.mtp_seq_len + 1u, 1u)));
                chunk = std::min(chunk, cap_m);
            }
            st.gather_embeddings_cpu(
                token_ids.data() + 1u + m_off, chunk, st.mtp_e_buf,
                all_img_embeds.empty() ? nullptr : all_img_embeds.data(),
                total_img_tokens, &mtp_img_cursor);
            std::memcpy(st.mtp_h_in_buf.contents,
                        all_h_dst + static_cast<size_t>(m_off) * kNcHiddenSize,
                        static_cast<size_t>(chunk) * kNcHiddenSize * sizeof(bf16_t));
            st.run_mtp_chunk(slot_id, chunk, sl.mtp_seq_len, /*logits=*/false, /*argmax=*/false);
            sl.mtp_seq_len += chunk;
            m_off += chunk;
        }
    }
}

void NemoChonkEngine::prefill_slot_with_embeds(
    uint32_t slot_id,
    std::span<const int32_t> token_ids,
    const bf16_t* pre_encoded_img_embeds,
    size_t total_img_tokens,
    size_t* img_cursor_io,
    bool update_mtp,
    const bf16_t* prev_chunk_last_hidden_bf16,
    float* out_logits_last_f32,
    bf16_t* out_last_hidden_bf16,
    int32_t* out_argmax_last
) {
    impl_->require_slot(slot_id);
    if (token_ids.empty()) return;

    auto& st = *impl_;
    auto& sl = st.slots[slot_id];
    const uint32_t T = static_cast<uint32_t>(token_ids.size());
    const uint32_t start_seq = sl.seq_len;
    st.validate_slot_pages_for_range(slot_id, start_seq, T);

    const bool can_mtp_cold = (update_mtp && st.mtp.valid && st.cfg.enable_mtp &&
                               start_seq == 0u && T >= 2u);
    const bool can_mtp_cont = (update_mtp && st.mtp.valid && st.cfg.enable_mtp &&
                               start_seq > 0u && sl.mtp_seq_len + 1u == start_seq &&
                               sl.pending_mtp_tokens.empty() &&
                               prev_chunk_last_hidden_bf16 != nullptr);
    const bool do_mtp = (can_mtp_cold || can_mtp_cont);

    std::vector<bf16_t> all_h_host;
    if (do_mtp) {
        all_h_host.resize(static_cast<size_t>(T) * kNcHiddenSize);
    }

    const uint32_t eff_topk = st.effective_dsa_topk(/*is_mtp=*/false);
    size_t local_img_cursor = img_cursor_io ? *img_cursor_io : 0u;
    const size_t mtp_start_img_cursor = local_img_cursor;

    uint32_t offset = 0u;
    while (offset < T) {
        const uint32_t cur_pos = sl.seq_len;
        uint32_t chunk = std::min(T - offset, st.scratch_max_M);
        if (cur_pos + chunk > eff_topk && cur_pos + chunk > 32768u) {
            const uint32_t cap_m = std::max(1u, static_cast<uint32_t>(16777216ULL / std::max(cur_pos + 1u, 1u)));
            chunk = std::min(chunk, cap_m);
        }
        const bool is_last_chunk = (offset + chunk == T);

        st.gather_embeddings_cpu(
            token_ids.data() + offset, chunk, st.embed_buf,
            pre_encoded_img_embeds, total_img_tokens, &local_img_cursor);

        const uint32_t cur_ring = sl.gdp_ring_idx;
        const bool use_ring_dec = (chunk <= 4u);
        const uint32_t next_ring = use_ring_dec
                                       ? ((cur_ring + chunk) % kNcGdpRingSize)
                                       : ((cur_ring + 1u) % kNcGdpRingSize);

        const bool want_logits = (is_last_chunk && out_logits_last_f32 != nullptr);
        const bool want_argmax = (is_last_chunk && out_argmax_last != nullptr);

        st.run_trunk_chunk(
            &slot_id, /*num_slots=*/1u, /*M_per_slot=*/chunk,
            &cur_pos, &cur_ring,
            use_ring_dec, next_ring,
            want_logits, /*logits_all_rows=*/false, want_argmax,
            nullptr, nullptr);

        sl.seq_len += chunk;
        sl.gdp_ring_idx = next_ring;
        sl.verify_ring_pending = false;

        if (do_mtp) {
            std::memcpy(all_h_host.data() + static_cast<size_t>(offset) * kNcHiddenSize,
                        st.final_hidden_buf.contents,
                        static_cast<size_t>(chunk) * kNcHiddenSize * sizeof(bf16_t));
        }
        if (is_last_chunk) {
            if (out_last_hidden_bf16 != nullptr) {
                std::memcpy(out_last_hidden_bf16,
                            static_cast<const bf16_t*>(st.final_hidden_buf.contents) +
                                static_cast<size_t>(chunk - 1u) * kNcHiddenSize,
                            kNcHiddenSize * sizeof(bf16_t));
            }
            if (out_logits_last_f32 != nullptr) {
                std::memcpy(out_logits_last_f32,
                            static_cast<const float*>(st.logits_buf.contents),
                            static_cast<size_t>(st.nc_cfg.vocab_size) * sizeof(float));
            }
            if (out_argmax_last != nullptr) {
                *out_argmax_last = static_cast<const int32_t*>(st.argmax_ids_buf.contents)[0];
            }
        }
        offset += chunk;
    }

    if (img_cursor_io) {
        *img_cursor_io = local_img_cursor;
    }

    if (do_mtp) {
        const uint32_t mtp_topk = st.effective_dsa_topk(/*is_mtp=*/true);
        if (can_mtp_cold) {
            const uint32_t mtp_T = T - 1u;
            st.validate_slot_mtp_pages_for_range(slot_id, sl.mtp_seq_len, mtp_T);
            size_t mtp_img_cursor = mtp_start_img_cursor;
            if (pre_encoded_img_embeds != nullptr && token_ids[0] == st.nc_cfg.vision_image_token_id) {
                ++mtp_img_cursor;
            }
            uint32_t m_off = 0u;
            while (m_off < mtp_T) {
                uint32_t chunk = std::min(mtp_T - m_off, st.scratch_max_M);
                if (sl.mtp_seq_len + chunk > mtp_topk && sl.mtp_seq_len + chunk > 32768u) {
                    const uint32_t cap_m = std::max(1u, static_cast<uint32_t>(16777216ULL / std::max(sl.mtp_seq_len + 1u, 1u)));
                    chunk = std::min(chunk, cap_m);
                }
                st.gather_embeddings_cpu(
                    token_ids.data() + 1u + m_off, chunk, st.mtp_e_buf,
                    pre_encoded_img_embeds, total_img_tokens, &mtp_img_cursor);
                std::memcpy(st.mtp_h_in_buf.contents,
                            all_h_host.data() + static_cast<size_t>(m_off) * kNcHiddenSize,
                            static_cast<size_t>(chunk) * kNcHiddenSize * sizeof(bf16_t));
                st.run_mtp_chunk(slot_id, chunk, sl.mtp_seq_len, /*logits=*/false, /*argmax=*/false);
                sl.mtp_seq_len += chunk;
                m_off += chunk;
            }
        } else {
            // Incremental continuation: pair token_ids[0] with prev_chunk_last_hidden,
            // and token_ids[1..T-1] with all_h_host[0..T-2]!
            const uint32_t mtp_T = T;
            st.validate_slot_mtp_pages_for_range(slot_id, sl.mtp_seq_len, mtp_T);
            size_t mtp_img_cursor = mtp_start_img_cursor;
            uint32_t m_off = 0u;
            while (m_off < mtp_T) {
                uint32_t chunk = std::min(mtp_T - m_off, st.scratch_max_M);
                if (sl.mtp_seq_len + chunk > mtp_topk && sl.mtp_seq_len + chunk > 32768u) {
                    const uint32_t cap_m = std::max(1u, static_cast<uint32_t>(16777216ULL / std::max(sl.mtp_seq_len + 1u, 1u)));
                    chunk = std::min(chunk, cap_m);
                }
                st.gather_embeddings_cpu(
                    token_ids.data() + m_off, chunk, st.mtp_e_buf,
                    pre_encoded_img_embeds, total_img_tokens, &mtp_img_cursor);
                auto* dst_h = static_cast<bf16_t*>(st.mtp_h_in_buf.contents);
                for (uint32_t i = 0; i < chunk; ++i) {
                    const uint32_t gidx = m_off + i;
                    const bf16_t* src_h = (gidx == 0u)
                                              ? prev_chunk_last_hidden_bf16
                                              : (all_h_host.data() + static_cast<size_t>(gidx - 1u) * kNcHiddenSize);
                    std::memcpy(dst_h + static_cast<size_t>(i) * kNcHiddenSize,
                                src_h, kNcHiddenSize * sizeof(bf16_t));
                }
                st.run_mtp_chunk(slot_id, chunk, sl.mtp_seq_len, /*logits=*/false, /*argmax=*/false);
                sl.mtp_seq_len += chunk;
                m_off += chunk;
            }
        }
    }
}

void NemoChonkEngine::draft_mtp_tokens_slot(
    uint32_t slot_id,
    const bf16_t* last_target_hidden_bf16,
    int32_t root_token,
    uint32_t draft_k,
    bool greedy,
    const SamplingParams* params,
    std::mt19937_64* rng,
    const std::unordered_map<int32_t, int32_t>* seen_counts,
    std::vector<int32_t>& out_draft_tokens,
    std::vector<detail::FilteredDistribution>* out_draft_dists
) {
    impl_->require_slot(slot_id);
    out_draft_tokens.clear();
    if (out_draft_dists) out_draft_dists->clear();
    if (!greedy && (!params || !rng)) {
        throw std::invalid_argument(
            "draft_mtp_tokens_slot: params and rng required when greedy == false");
    }

    auto& st = *impl_;
    if (!st.mtp.valid || draft_k == 0u || last_target_hidden_bf16 == nullptr) return;
    draft_k = std::min(draft_k, kNcMaxDraftK);

    auto& sl = st.slots[slot_id];
    const uint32_t n_catchup = static_cast<uint32_t>(sl.pending_mtp_tokens.size());
    st.validate_slot_mtp_pages_for_range(slot_id, sl.mtp_seq_len, n_catchup + draft_k);

    const bool need_logits = !greedy;
    const uint32_t m0 = st.run_mtp_step0_with_catchup(
        slot_id, last_target_hidden_bf16, root_token,
        /*compute_last_logits=*/need_logits, /*compute_last_argmax=*/greedy);
    const uint32_t committed_mtp_seq = sl.mtp_seq_len;

    out_draft_tokens.resize(draft_k);
    if (out_draft_dists && !greedy) out_draft_dists->resize(draft_k);

    const size_t V = static_cast<size_t>(st.nc_cfg.vocab_size);
    std::unordered_map<int32_t, int32_t> local_seen;
    if (!greedy && seen_counts != nullptr) local_seen = *seen_counts;
    const auto* seen_ptr = (!greedy && seen_counts != nullptr) ? &local_seen : nullptr;

    if (greedy) {
        out_draft_tokens[0] = static_cast<const int32_t*>(st.argmax_ids_buf.contents)[0];
    } else {
        auto dist0 = detail::build_filtered_distribution(
            static_cast<const float*>(st.logits_buf.contents), V, *params, seen_ptr);
        out_draft_tokens[0] = dist0.sample(*rng);
        if (seen_ptr) ++local_seen[out_draft_tokens[0]];
        if (out_draft_dists) (*out_draft_dists)[0] = std::move(dist0);
    }

    uint32_t spec_mtp_pos = committed_mtp_seq;
    for (uint32_t d = 1u; d < draft_k; ++d) {
        const uint32_t prev_row = (d == 1u) ? (m0 - 1u) : 0u;
        std::memcpy(st.mtp_h_in_buf.contents,
                    static_cast<const bf16_t*>(st.mtp_h_out_buf.contents) +
                        static_cast<size_t>(prev_row) * kNcHiddenSize,
                    kNcHiddenSize * sizeof(bf16_t));
        st.gather_embeddings_cpu(&out_draft_tokens[d - 1u], 1u, st.mtp_e_buf);
        st.run_mtp_chunk(slot_id, 1u, spec_mtp_pos, /*logits=*/need_logits, /*argmax=*/greedy);
        if (greedy) {
            out_draft_tokens[d] = static_cast<const int32_t*>(st.argmax_ids_buf.contents)[0];
        } else {
            auto distd = detail::build_filtered_distribution(
                static_cast<const float*>(st.logits_buf.contents), V, *params, seen_ptr);
            out_draft_tokens[d] = distd.sample(*rng);
            if (seen_ptr) ++local_seen[out_draft_tokens[d]];
            if (out_draft_dists) (*out_draft_dists)[d] = std::move(distd);
        }
        ++spec_mtp_pos;
    }

    // Roll back speculative MTP KV positions (>= committed_mtp_seq) in O(1)!
    sl.mtp_seq_len = committed_mtp_seq;
}

void NemoChonkEngine::decode_batch(
    std::span<const uint32_t> slot_ids,
    std::span<const int32_t> token_ids,
    float* out_logits_f32,
    bf16_t* out_last_hidden_bf16,
    int32_t* out_argmax_ids
) {
    impl_->require_loaded();
    if (slot_ids.empty()) return;
    if (slot_ids.size() != token_ids.size()) {
        throw std::invalid_argument("NemoChonkEngine::decode_batch: slot_ids.size() != token_ids.size()");
    }
    auto& st = *impl_;
    const uint32_t C = static_cast<uint32_t>(slot_ids.size());
    if (C > st.cfg.max_slots) {
        throw std::invalid_argument("NemoChonkEngine::decode_batch: batch size exceeds max_slots");
    }

    std::array<uint32_t, kNcMaxSlotsHardCap> base_pos{};
    std::array<uint32_t, kNcMaxSlotsHardCap> cur_rings{};
    if (C == 1u) {
        const uint32_t sid = slot_ids[0];
        st.require_slot(sid);
        const auto& sl = st.slots[sid];
        st.validate_slot_pages_for_range(sid, sl.seq_len, 1u);
        base_pos[0] = sl.seq_len;
        cur_rings[0] = sl.gdp_ring_idx;
    } else {
        uint32_t seen_mask = 0u;
        for (uint32_t i = 0; i < C; ++i) {
            const uint32_t sid = slot_ids[i];
            st.require_slot(sid);
            if ((seen_mask & (1u << sid)) != 0u) {
                throw std::invalid_argument("NemoChonkEngine::decode_batch: duplicate slot_id in batch");
            }
            seen_mask |= (1u << sid);
            const auto& sl = st.slots[sid];
            st.validate_slot_pages_for_range(sid, sl.seq_len, 1u);
            base_pos[i] = sl.seq_len;
            cur_rings[i] = sl.gdp_ring_idx;
        }
    }

    st.gather_embeddings_cpu(token_ids.data(), C, st.embed_buf);

    const bool want_logits = (out_logits_f32 != nullptr);
    const bool want_argmax = (out_argmax_ids != nullptr);
    st.run_trunk_chunk(
        slot_ids.data(), C, /*M_per_slot=*/1u,
        base_pos.data(), cur_rings.data(),
        /*use_gdp_ring_decode=*/true, /*prefill_next_ring=*/0u,
        want_logits, /*logits_all_rows=*/(C > 1u), want_argmax,
        nullptr, nullptr);

    for (uint32_t i = 0; i < C; ++i) {
        auto& sl = st.slots[slot_ids[i]];
        sl.seq_len += 1u;
        sl.gdp_ring_idx = (sl.gdp_ring_idx + 1u) % kNcGdpRingSize;
        sl.verify_ring_pending = false;
    }

    if (out_last_hidden_bf16 != nullptr) {
        std::memcpy(out_last_hidden_bf16, st.final_hidden_buf.contents,
                    static_cast<size_t>(C) * kNcHiddenSize * sizeof(bf16_t));
    }
    if (out_logits_f32 != nullptr) {
        std::memcpy(out_logits_f32, st.logits_buf.contents,
                    static_cast<size_t>(C) * st.nc_cfg.vocab_size * sizeof(float));
    }
    if (out_argmax_ids != nullptr) {
        std::memcpy(out_argmax_ids, st.argmax_ids_buf.contents, static_cast<size_t>(C) * sizeof(int32_t));
    }
}

void NemoChonkEngine::decode_batch(
    std::span<const NemoChonkBatchSlotInput> inputs,
    float* out_logits_f32,
    bf16_t* out_last_hidden_bf16,
    int32_t* out_argmax_ids
) {
    std::vector<uint32_t> sids;
    std::vector<int32_t> tids;
    sids.reserve(inputs.size());
    tids.reserve(inputs.size());
    for (const auto& inp : inputs) {
        sids.push_back(inp.slot_id);
        tids.push_back(inp.token_id);
    }
    decode_batch(sids, tids, out_logits_f32, out_last_hidden_bf16, out_argmax_ids);
}

void NemoChonkEngine::forward_mtp_slot(
    uint32_t slot_id,
    std::span<const int32_t> token_ids,
    const bf16_t* target_hidden_bf16,
    bf16_t* out_mtp_hidden_bf16,
    float* out_logits_last_f32,
    int32_t* out_argmax_last
) {
    impl_->require_slot(slot_id);
    auto& st = *impl_;
    if (!st.mtp.valid) {
        throw std::runtime_error("NemoChonkEngine::forward_mtp_slot: MTP is not enabled/present in checkpoint");
    }
    if (token_ids.empty()) return;
    if (target_hidden_bf16 == nullptr) {
        throw std::invalid_argument("NemoChonkEngine::forward_mtp_slot: target_hidden_bf16 is null");
    }

    auto& sl = st.slots[slot_id];
    const uint32_t T = static_cast<uint32_t>(token_ids.size());
    st.validate_slot_mtp_pages_for_range(slot_id, sl.mtp_seq_len, T);

    uint32_t offset = 0u;
    while (offset < T) {
        const uint32_t chunk = st.mtp_chunk_cap(sl.mtp_seq_len, T - offset);
        const bool is_last = (offset + chunk == T);
        st.gather_embeddings_cpu(token_ids.data() + offset, chunk, st.mtp_e_buf);
        std::memcpy(st.mtp_h_in_buf.contents,
                    target_hidden_bf16 + static_cast<size_t>(offset) * kNcHiddenSize,
                    static_cast<size_t>(chunk) * kNcHiddenSize * sizeof(bf16_t));
        st.run_mtp_chunk(slot_id, chunk, sl.mtp_seq_len,
                         is_last && (out_logits_last_f32 != nullptr),
                         is_last && (out_argmax_last != nullptr));
        sl.mtp_seq_len += chunk;
        if (out_mtp_hidden_bf16 != nullptr) {
            std::memcpy(out_mtp_hidden_bf16 + static_cast<size_t>(offset) * kNcHiddenSize,
                        st.mtp_h_out_buf.contents,
                        static_cast<size_t>(chunk) * kNcHiddenSize * sizeof(bf16_t));
        }
        if (is_last) {
            if (out_logits_last_f32 != nullptr) {
                std::memcpy(out_logits_last_f32, st.logits_buf.contents,
                            static_cast<size_t>(st.nc_cfg.vocab_size) * sizeof(float));
            }
            if (out_argmax_last != nullptr) {
                *out_argmax_last = static_cast<const int32_t*>(st.argmax_ids_buf.contents)[0];
            }
        }
        offset += chunk;
    }
}

void NemoChonkEngine::verify_batch_tokens(
    uint32_t slot_id,
    std::span<const int32_t> tokens,
    float* out_logits_all_f32,
    bf16_t* out_hidden_all_bf16,
    int32_t* out_argmax_all,
    bool commit_state
) {
    impl_->require_slot(slot_id);
    auto& st = *impl_;
    const uint32_t M = static_cast<uint32_t>(tokens.size());
    if (M == 0u || M >= kNcGdpRingSize) {
        throw std::invalid_argument(
            "NemoChonkEngine::verify_batch_tokens: M must be in [1, 4]");
    }
    auto& sl = st.slots[slot_id];
    st.validate_slot_pages_for_range(slot_id, sl.seq_len, M);

    st.gather_embeddings_cpu(tokens.data(), M, st.embed_buf);

    const uint32_t base_pos = sl.seq_len;
    const uint32_t cur_ring = sl.gdp_ring_idx;
    const bool want_logits = (out_logits_all_f32 != nullptr);
    const bool want_argmax = (out_argmax_all != nullptr);
    st.run_trunk_chunk(
        &slot_id, /*num_slots=*/1u, /*M_per_slot=*/M,
        &base_pos, &cur_ring,
        /*use_gdp_ring_decode=*/true, /*prefill_next_ring=*/0u,
        want_logits, /*logits_all_rows=*/true, want_argmax,
        nullptr, nullptr);

    if (out_hidden_all_bf16 != nullptr) {
        std::memcpy(out_hidden_all_bf16, st.final_hidden_buf.contents,
                    static_cast<size_t>(M) * kNcHiddenSize * sizeof(bf16_t));
    }
    if (out_logits_all_f32 != nullptr) {
        std::memcpy(out_logits_all_f32, st.logits_buf.contents,
                    static_cast<size_t>(M) * st.nc_cfg.vocab_size * sizeof(float));
    }
    if (out_argmax_all != nullptr) {
        std::memcpy(out_argmax_all, st.argmax_ids_buf.contents, static_cast<size_t>(M) * sizeof(int32_t));
    }

    if (commit_state) {
        sl.seq_len += M;
        sl.gdp_ring_idx = (cur_ring + M) % kNcGdpRingSize;
        sl.verify_ring_pending = false;
    } else {
        sl.verify_ring_pending = true;
        sl.verify_ring_base_seq = base_pos;
        sl.verify_ring_base_idx = cur_ring;
        sl.verify_ring_count = M;
        sl.verify_ring_epoch = sl.slot_epoch;
    }
}

void NemoChonkEngine::commit_verify_ring(uint32_t slot_id, uint32_t num_committed_tokens) {
    impl_->require_slot(slot_id);
    auto& sl = impl_->slots[slot_id];
    if (!sl.verify_ring_pending || sl.verify_ring_epoch != sl.slot_epoch) {
        throw std::runtime_error("NemoChonkEngine::commit_verify_ring: no valid pending verify ring");
    }
    if (num_committed_tokens == 0u || num_committed_tokens > sl.verify_ring_count) {
        throw std::invalid_argument("NemoChonkEngine::commit_verify_ring: num_committed_tokens out of range");
    }
    sl.seq_len = sl.verify_ring_base_seq + num_committed_tokens;
    sl.gdp_ring_idx = (sl.verify_ring_base_idx + num_committed_tokens) % kNcGdpRingSize;
    sl.verify_ring_pending = false;
}

void NemoChonkEngine::decode_verify_slot_mtp(
    uint32_t slot_id,
    const bf16_t* last_target_hidden_bf16,
    int32_t root_token,
    uint32_t draft_k,
    std::vector<int32_t>& out_accepted_tokens,
    float* out_bonus_logits_f32,
    bf16_t* out_next_hidden_bf16,
    NemoChonkMtpStepResult* out_stats,
    bool stop_on_eos,
    std::span<const int32_t> extra_stop_ids
) {
    impl_->require_slot(slot_id);
    auto& st = *impl_;
    if (!st.mtp.valid) {
        throw std::runtime_error("NemoChonkEngine::decode_verify_slot_mtp: MTP not available");
    }
    if (draft_k == 0u || draft_k > kNcMaxDraftK) {
        throw std::invalid_argument("NemoChonkEngine::decode_verify_slot_mtp: draft_k must be in [1, 3]");
    }
    if (last_target_hidden_bf16 == nullptr) {
        throw std::invalid_argument("NemoChonkEngine::decode_verify_slot_mtp: last_target_hidden_bf16 is null");
    }

    auto& sl = st.slots[slot_id];
    const uint32_t M_verify = draft_k + 1u;
    const uint32_t max_mtp_write = static_cast<uint32_t>(sl.pending_mtp_tokens.size()) + draft_k;
    st.validate_slot_pages_for_range(slot_id, sl.seq_len, M_verify);
    st.validate_slot_mtp_pages_for_range(slot_id, sl.mtp_seq_len, max_mtp_write);

    const auto t_draft0 = std::chrono::steady_clock::now();

    // Phase 1: Autoregressive MTP drafting (draining excess catch-up <= scratch_max_M, fusing tail with root_token!)
    // Step 0 writes exact verified (catchup..., root_token) into MTP KV -> permanently valid!
    const uint32_t m0 = st.run_mtp_step0_with_catchup(
        slot_id, last_target_hidden_bf16, root_token,
        /*compute_last_logits=*/false, /*compute_last_argmax=*/true);
    const uint32_t committed_mtp_seq = sl.mtp_seq_len;

    std::array<int32_t, kNcMaxDraftK> drafts{};
    drafts[0] = static_cast<const int32_t*>(st.argmax_ids_buf.contents)[0];

    // Steps 1 .. draft_k - 1: autoregressive MTP steps (speculative KV positions >= committed_mtp_seq)
    uint32_t spec_mtp_pos = committed_mtp_seq;
    for (uint32_t d = 1u; d < draft_k; ++d) {
        // Previous MTP hidden state is at row (d == 1 ? m0 - 1 : 0) of mtp_h_out_buf!
        const uint32_t prev_row = (d == 1u) ? (m0 - 1u) : 0u;
        std::memcpy(st.mtp_h_in_buf.contents,
                    static_cast<const bf16_t*>(st.mtp_h_out_buf.contents) +
                        static_cast<size_t>(prev_row) * kNcHiddenSize,
                    kNcHiddenSize * sizeof(bf16_t));
        st.gather_embeddings_cpu(&drafts[d - 1u], 1u, st.mtp_e_buf);
        st.run_mtp_chunk(slot_id, 1u, spec_mtp_pos, /*logits=*/false, /*argmax=*/true);
        drafts[d] = static_cast<const int32_t*>(st.argmax_ids_buf.contents)[0];
        ++spec_mtp_pos;
    }

    // Roll back speculative MTP KV positions (>= committed_mtp_seq) in O(1)!
    sl.mtp_seq_len = committed_mtp_seq;

    const auto t_ver0 = std::chrono::steady_clock::now();

    // Phase 2: Batched Target Verify on M = draft_k + 1 tokens [root_token, d_0..d_{k-1}] in ONE CB!
    std::array<int32_t, kNcMaxDraftK + 1u> verify_toks{};
    verify_toks[0] = root_token;
    for (uint32_t d = 0u; d < draft_k; ++d) verify_toks[d + 1u] = drafts[d];

    st.gather_embeddings_cpu(verify_toks.data(), M_verify, st.embed_buf);
    const uint32_t base_pos = sl.seq_len;
    const uint32_t cur_ring = sl.gdp_ring_idx;
    const bool need_verify_logits = (out_bonus_logits_f32 != nullptr);
    st.run_trunk_chunk(
        &slot_id, /*num_slots=*/1u, /*M_per_slot=*/M_verify,
        &base_pos, &cur_ring,
        /*use_gdp_ring_decode=*/true, /*prefill_next_ring=*/0u,
        /*compute_logits=*/need_verify_logits, /*logits_all_rows=*/true, /*compute_argmax=*/true,
        nullptr, nullptr);

    const auto t_end = std::chrono::steady_clock::now();

    // Phase 3: Exact greedy verification & zero-copy ring commit!
    const auto* target_argmax = static_cast<const int32_t*>(st.argmax_ids_buf.contents);
    const auto* target_h_all  = static_cast<const bf16_t*>(st.final_hidden_buf.contents);

    out_accepted_tokens.clear();
    out_accepted_tokens.reserve(M_verify);

    uint32_t accepted = 0u;
    bool hit_eos = false;
    const std::vector<int32_t> default_eos = st.has_tok ? st.tokenizer.eos_ids() : std::vector<int32_t>{2};

    for (uint32_t d = 0u; d < draft_k; ++d) {
        const int32_t t_pred = target_argmax[d];
        if (t_pred == drafts[d]) {
            if (stop_on_eos && is_stop_token(t_pred, default_eos, extra_stop_ids)) {
                hit_eos = true;
                break;
            }
            out_accepted_tokens.push_back(t_pred);
            ++accepted;
        } else {
            // Rejection at draft d: target's exact correction token is t_pred!
            if (stop_on_eos && is_stop_token(t_pred, default_eos, extra_stop_ids)) {
                hit_eos = true;
            } else {
                out_accepted_tokens.push_back(t_pred);
            }
            goto finish_commit;
        }
    }
    // All draft_k drafts matched (unless EOS hit early): emit bonus token target_argmax[draft_k]!
    if (!hit_eos) {
        const int32_t bonus = target_argmax[draft_k];
        if (stop_on_eos && is_stop_token(bonus, default_eos, extra_stop_ids)) {
            hit_eos = true;
        } else {
            out_accepted_tokens.push_back(bonus);
        }
    }

finish_commit:
    // Zero-copy commit: `1 + accepted` tokens (root_token + accepted drafts) are now in Target KV & GDP ring!
    const uint32_t committed_target_toks = 1u + accepted;
    sl.seq_len = base_pos + committed_target_toks;
    sl.gdp_ring_idx = (cur_ring + committed_target_toks) % kNcGdpRingSize;
    sl.verify_ring_pending = false;

    // Queue true target hidden states [0 .. accepted-1] for accepted drafts so next cycle updates MTP KV!
    if (accepted > 0u) {
        sl.pending_mtp_tokens.resize(accepted);
        sl.pending_mtp_hidden.resize(static_cast<size_t>(accepted) * kNcHiddenSize);
        for (uint32_t d = 0u; d < accepted; ++d) {
            sl.pending_mtp_tokens[d] = drafts[d];
        }
        std::memcpy(sl.pending_mtp_hidden.data(), target_h_all,
                    static_cast<size_t>(accepted) * kNcHiddenSize * sizeof(bf16_t));
    }

    if (out_next_hidden_bf16 != nullptr) {
        std::memcpy(out_next_hidden_bf16,
                    target_h_all + static_cast<size_t>(accepted) * kNcHiddenSize,
                    kNcHiddenSize * sizeof(bf16_t));
    }
    if (out_bonus_logits_f32 != nullptr) {
        std::memcpy(out_bonus_logits_f32,
                    static_cast<const float*>(st.logits_buf.contents) +
                        static_cast<size_t>(accepted) * st.nc_cfg.vocab_size,
                    static_cast<size_t>(st.nc_cfg.vocab_size) * sizeof(float));
    }
    if (out_stats != nullptr) {
        out_stats->accepted_tokens = out_accepted_tokens;
        out_stats->num_drafted = draft_k;
        out_stats->num_accepted = accepted;
        out_stats->hit_eos = hit_eos;
        out_stats->draft_ms = std::chrono::duration<double, std::milli>(t_ver0 - t_draft0).count();
        out_stats->verify_ms = std::chrono::duration<double, std::milli>(t_end - t_ver0).count();
    }
}

void NemoChonkEngine::decode_verify_slot_mtp_sampled(
    uint32_t slot_id,
    const bf16_t* last_target_hidden_bf16,
    int32_t root_token,
    uint32_t draft_k,
    const SamplingParams& params,
    std::mt19937_64& rng,
    const std::unordered_map<int32_t, int32_t>* seen_counts,
    std::vector<int32_t>& out_accepted_tokens,
    bf16_t* out_next_hidden_bf16,
    NemoChonkMtpStepResult* out_stats,
    bool stop_on_eos
) {
    if (params.temperature <= 0.0f &&
        (seen_counts == nullptr || (params.presence_penalty == 0.0f && params.repetition_penalty == 1.0f))) {
        decode_verify_slot_mtp(slot_id, last_target_hidden_bf16, root_token, draft_k,
                               out_accepted_tokens, nullptr, out_next_hidden_bf16, out_stats,
                               stop_on_eos, params.stop_token_ids);
        return;
    }

    impl_->require_slot(slot_id);
    auto& st = *impl_;
    if (!st.mtp.valid || draft_k == 0u || draft_k > kNcMaxDraftK || last_target_hidden_bf16 == nullptr) {
        throw std::invalid_argument("NemoChonkEngine::decode_verify_slot_mtp_sampled: invalid args");
    }

    auto& sl = st.slots[slot_id];
    const uint32_t M_verify = draft_k + 1u;
    const size_t V = static_cast<size_t>(st.nc_cfg.vocab_size);
    const uint32_t n_catchup = static_cast<uint32_t>(sl.pending_mtp_tokens.size());
    st.validate_slot_pages_for_range(slot_id, sl.seq_len, M_verify);
    st.validate_slot_mtp_pages_for_range(slot_id, sl.mtp_seq_len, n_catchup + draft_k);

    const auto t_draft0 = std::chrono::steady_clock::now();

    std::unordered_map<int32_t, int32_t> local_seen;
    if (seen_counts != nullptr) local_seen = *seen_counts;
    const auto* seen_ptr = (seen_counts != nullptr) ? &local_seen : nullptr;

    // Step 0: chunk-safe MTP catch-up drain + fused root_token draft
    const uint32_t m0 = st.run_mtp_step0_with_catchup(
        slot_id, last_target_hidden_bf16, root_token,
        /*compute_last_logits=*/true, /*compute_last_argmax=*/false);
    const uint32_t committed_mtp_seq = sl.mtp_seq_len;

    std::array<int32_t, kNcMaxDraftK> drafts{};
    std::array<std::vector<double>, kNcMaxDraftK> draft_probs;

    compute_filtered_probs(static_cast<const float*>(st.logits_buf.contents), V, params, seen_ptr, draft_probs[0]);
    drafts[0] = sample_from_probs(draft_probs[0], rng);
    if (seen_counts != nullptr) ++local_seen[drafts[0]];

    uint32_t spec_mtp_pos = committed_mtp_seq;
    for (uint32_t d = 1u; d < draft_k; ++d) {
        const uint32_t prev_row = (d == 1u) ? (m0 - 1u) : 0u;
        std::memcpy(st.mtp_h_in_buf.contents,
                    static_cast<const bf16_t*>(st.mtp_h_out_buf.contents) +
                        static_cast<size_t>(prev_row) * kNcHiddenSize,
                    kNcHiddenSize * sizeof(bf16_t));
        st.gather_embeddings_cpu(&drafts[d - 1u], 1u, st.mtp_e_buf);
        st.run_mtp_chunk(slot_id, 1u, spec_mtp_pos, /*logits=*/true, /*argmax=*/false);
        compute_filtered_probs(static_cast<const float*>(st.logits_buf.contents), V, params, seen_ptr, draft_probs[d]);
        drafts[d] = sample_from_probs(draft_probs[d], rng);
        if (seen_counts != nullptr) ++local_seen[drafts[d]];
        ++spec_mtp_pos;
    }
    sl.mtp_seq_len = committed_mtp_seq;

    const auto t_ver0 = std::chrono::steady_clock::now();

    std::array<int32_t, kNcMaxDraftK + 1u> verify_toks{};
    verify_toks[0] = root_token;
    for (uint32_t d = 0u; d < draft_k; ++d) verify_toks[d + 1u] = drafts[d];
    st.gather_embeddings_cpu(verify_toks.data(), M_verify, st.embed_buf);

    const uint32_t base_pos = sl.seq_len;
    const uint32_t cur_ring = sl.gdp_ring_idx;
    st.run_trunk_chunk(
        &slot_id, 1u, M_verify, &base_pos, &cur_ring,
        /*use_gdp_ring_decode=*/true, 0u,
        /*compute_logits=*/true, /*logits_all_rows=*/true, /*compute_argmax=*/false,
        nullptr, nullptr);

    const auto t_end = std::chrono::steady_clock::now();

    // Rejection + residual sampling (exact target distribution!)
    std::unordered_map<int32_t, int32_t> ver_seen;
    if (seen_counts != nullptr) ver_seen = *seen_counts;
    const auto* ver_seen_ptr = (seen_counts != nullptr) ? &ver_seen : nullptr;

    const auto* logits_all = static_cast<const float*>(st.logits_buf.contents);
    const auto* target_h_all = static_cast<const bf16_t*>(st.final_hidden_buf.contents);
    const std::vector<int32_t> default_eos = st.has_tok ? st.tokenizer.eos_ids() : std::vector<int32_t>{2};
    std::uniform_real_distribution<double> u01(0.0, 1.0);

    out_accepted_tokens.clear();
    uint32_t accepted = 0u;
    bool hit_eos = false;
    bool rejected = false;
    std::vector<double> p_target;

    for (uint32_t d = 0u; d < draft_k; ++d) {
        compute_filtered_probs(logits_all + d * V, V, params, ver_seen_ptr, p_target);
        const int32_t cand = drafts[d];
        const double pt = p_target[static_cast<size_t>(cand)];
        const double qd = draft_probs[d][static_cast<size_t>(cand)];
        const double accept_prob = (qd > 0.0) ? std::min(1.0, pt / qd) : 0.0;
        if (u01(rng) < accept_prob) {
            if (stop_on_eos && is_stop_token(cand, default_eos, params.stop_token_ids)) {
                hit_eos = true;
                break;
            }
            out_accepted_tokens.push_back(cand);
            if (seen_counts != nullptr) ++ver_seen[cand];
            ++accepted;
        } else {
            // Residual distribution: norm(max(0, p_target - q_draft))
            std::vector<double> resid(V, 0.0);
            double rsum = 0.0;
            for (size_t i = 0; i < V; ++i) {
                const double diff = p_target[i] - draft_probs[d][i];
                if (diff > 0.0) { resid[i] = diff; rsum += diff; }
            }
            const int32_t corr = (rsum > 1e-12) ? sample_from_probs(resid, rng)
                                                : sample_from_probs(p_target, rng);
            if (stop_on_eos && is_stop_token(corr, default_eos, params.stop_token_ids)) {
                hit_eos = true;
            } else {
                out_accepted_tokens.push_back(corr);
            }
            rejected = true;
            break;
        }
    }

    if (!rejected && !hit_eos) {
        compute_filtered_probs(logits_all + draft_k * V, V, params, ver_seen_ptr, p_target);
        const int32_t bonus = sample_from_probs(p_target, rng);
        if (stop_on_eos && is_stop_token(bonus, default_eos, params.stop_token_ids)) {
            hit_eos = true;
        } else {
            out_accepted_tokens.push_back(bonus);
        }
    }

    const uint32_t committed_target_toks = 1u + accepted;
    sl.seq_len = base_pos + committed_target_toks;
    sl.gdp_ring_idx = (cur_ring + committed_target_toks) % kNcGdpRingSize;
    sl.verify_ring_pending = false;

    if (accepted > 0u) {
        sl.pending_mtp_tokens.resize(accepted);
        sl.pending_mtp_hidden.resize(static_cast<size_t>(accepted) * kNcHiddenSize);
        for (uint32_t d = 0u; d < accepted; ++d) sl.pending_mtp_tokens[d] = drafts[d];
        std::memcpy(sl.pending_mtp_hidden.data(), target_h_all,
                    static_cast<size_t>(accepted) * kNcHiddenSize * sizeof(bf16_t));
    }
    if (out_next_hidden_bf16 != nullptr) {
        std::memcpy(out_next_hidden_bf16,
                    target_h_all + static_cast<size_t>(accepted) * kNcHiddenSize,
                    kNcHiddenSize * sizeof(bf16_t));
    }
    if (out_stats != nullptr) {
        out_stats->accepted_tokens = out_accepted_tokens;
        out_stats->num_drafted = draft_k;
        out_stats->num_accepted = accepted;
        out_stats->hit_eos = hit_eos;
        out_stats->draft_ms = std::chrono::duration<double, std::milli>(t_ver0 - t_draft0).count();
        out_stats->verify_ms = std::chrono::duration<double, std::milli>(t_end - t_ver0).count();
    }
}

void NemoChonkEngine::score_suffix_logits(
    uint32_t slot_id,
    std::span<const int32_t> suffix_tokens,
    std::vector<float>& out_logits_f32
) {
    impl_->require_slot(slot_id);
    if (suffix_tokens.empty()) {
        out_logits_f32.clear();
        return;
    }
    const auto snap = snapshot_slot_state(slot_id);
    out_logits_f32.resize(suffix_tokens.size() * static_cast<size_t>(impl_->nc_cfg.vocab_size));
    try {
        prefill_slot(slot_id, suffix_tokens, {}, nullptr, nullptr, nullptr, out_logits_f32.data());
    } catch (...) {
        rollback_slot_state(slot_id, snap);
        throw;
    }
    rollback_slot_state(slot_id, snap);
}

NemoChonkGenerateResult NemoChonkEngine::generate(
    std::span<const int32_t> prompt_ids,
    const SamplingParams& params,
    std::vector<int32_t>& out_generated_ids,
    uint32_t mtp_draft_k,
    uint32_t slot_id,
    std::span<const NemoChonkImageInput> images,
    const std::function<void(int32_t, std::string_view)>& on_token
) {
    impl_->require_slot(slot_id);
    if (prompt_ids.empty()) {
        throw std::invalid_argument("NemoChonkEngine::generate: prompt_ids is empty");
    }

    auto& st = *impl_;
    out_generated_ids.clear();
    NemoChonkGenerateResult res{};
    res.stats.prompt_tokens = static_cast<uint32_t>(prompt_ids.size());

    const uint32_t eff_k = (st.mtp.valid && mtp_draft_k > 0u)
                               ? std::min(mtp_draft_k, kNcMaxDraftK)
                               : 0u;
    res.mtp_draft_k = eff_k;

    reset_slot(slot_id);

    const bool greedy = (params.temperature <= 0.0f &&
                         params.presence_penalty == 0.0f &&
                         params.repetition_penalty == 1.0f);
    Sampler sampler(params.seed);
    std::mt19937_64 spec_rng(params.seed);
    std::unordered_map<int32_t, int32_t> seen_counts;
    const std::vector<int32_t> default_eos = st.has_tok ? st.tokenizer.eos_ids() : std::vector<int32_t>{2};
    auto stream_dec = st.has_tok ? std::make_unique<TekkenStreamDecoder>(st.tokenizer.make_stream_decoder(true))
                                 : nullptr;

    auto emit_tok = [&](int32_t tok) {
        out_generated_ids.push_back(tok);
        if (!greedy) ++seen_counts[tok];
        if (on_token) {
            std::string piece;
            if (stream_dec) piece = stream_dec->push(tok);
            on_token(tok, piece);
        }
    };

    // 1. Prefill
    std::vector<float> logits_last(greedy ? 0u : static_cast<size_t>(st.nc_cfg.vocab_size));
    std::vector<bf16_t> last_hidden(kNcHiddenSize);
    int32_t first_tok = 0;
    double vis_ms = 0.0;

    const auto t_pre0 = std::chrono::steady_clock::now();
    prefill_slot(
        slot_id, prompt_ids, images,
        greedy ? nullptr : logits_last.data(),
        last_hidden.data(),
        greedy ? &first_tok : nullptr,
        nullptr, nullptr, nullptr, &vis_ms);
    const double total_pre_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_pre0).count();
    res.stats.vision_ms = vis_ms;
    res.stats.prefill_ms = std::max(0.0, total_pre_ms - vis_ms);

    if (!greedy) {
        first_tok = sampler.sample(logits_last.data(), logits_last.size(), params, &seen_counts);
    }

    if (params.max_tokens == 0u || is_stop_token(first_tok, default_eos, params.stop_token_ids)) {
        res.stats.generated_tokens = 0u;
        return res;
    }
    emit_tok(first_tok);
    int32_t cur_tok = first_tok;

    // 2. Decode loop (either M=1 baseline or MTP K=1..3!)
    const auto t_dec0 = std::chrono::steady_clock::now();
    std::vector<bf16_t> next_hidden(kNcHiddenSize);
    std::vector<int32_t> step_toks;

    while (out_generated_ids.size() < params.max_tokens) {
        if (eff_k > 0u && st.slots[slot_id].seq_len + eff_k + 1u <= st.cfg.max_seq &&
            (params.max_tokens - out_generated_ids.size()) > 1u) {
            const uint32_t rem = static_cast<uint32_t>(params.max_tokens - out_generated_ids.size());
            const uint32_t step_k = std::min(eff_k, rem - 1u);
            NemoChonkMtpStepResult mres{};
            if (greedy) {
                decode_verify_slot_mtp(
                    slot_id, last_hidden.data(), cur_tok, step_k,
                    step_toks, nullptr, next_hidden.data(), &mres,
                    /*stop_on_eos=*/true, params.stop_token_ids);
            } else {
                decode_verify_slot_mtp_sampled(
                    slot_id, last_hidden.data(), cur_tok, step_k,
                    params, spec_rng, &seen_counts,
                    step_toks, next_hidden.data(), &mres, /*stop_on_eos=*/true);
            }
            res.mtp_drafted += mres.num_drafted;
            res.mtp_accepted += mres.num_accepted;
            ++res.mtp_cycles;
            last_hidden.swap(next_hidden);

            for (int32_t t : step_toks) {
                if (out_generated_ids.size() >= params.max_tokens) break;
                emit_tok(t);
                cur_tok = t;
            }
            if (mres.hit_eos || step_toks.empty()) break;
        } else {
            if (st.slots[slot_id].seq_len >= st.cfg.max_seq) break;
            int32_t nxt = 0;
            decode_batch(
                std::span<const uint32_t>(&slot_id, 1),
                std::span<const int32_t>(&cur_tok, 1),
                greedy ? nullptr : logits_last.data(),
                (eff_k > 0u) ? last_hidden.data() : nullptr,
                greedy ? &nxt : nullptr);
            if (!greedy) {
                nxt = sampler.sample(logits_last.data(), logits_last.size(), params, &seen_counts);
            }
            if (is_stop_token(nxt, default_eos, params.stop_token_ids)) break;
            emit_tok(nxt);
            cur_tok = nxt;
        }
    }

    if (on_token && stream_dec) {
        const std::string tail = stream_dec->flush();
        if (!tail.empty()) on_token(-1, tail);
    }

    res.stats.decode_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_dec0).count();
    res.stats.generated_tokens = static_cast<uint32_t>(out_generated_ids.size());
    return res;
}

void NemoChonkEngine::dump_debug(
    std::span<const int32_t> tokens,
    const std::filesystem::path& dump_dir,
    uint32_t prefill_split,
    bool dump_mtp,
    std::span<const NemoChonkImageInput> images,
    uint32_t slot_id
) {
    impl_->require_slot(slot_id);
    if (tokens.empty()) {
        throw std::invalid_argument("NemoChonkEngine::dump_debug: tokens is empty");
    }

    std::filesystem::create_directories(dump_dir);
    auto& st = *impl_;
    const uint32_t T = static_cast<uint32_t>(tokens.size());
    const uint32_t V = static_cast<uint32_t>(st.nc_cfg.vocab_size);

    auto write_f32_bin = [&](const std::string& name, const float* data, size_t n) {
        std::ofstream ofs(dump_dir / (name + ".bin"), std::ios::binary);
        if (!ofs) throw std::runtime_error("Cannot open dump file: " + (dump_dir / (name + ".bin")).string());
        ofs.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(n * sizeof(float)));
    };
    auto write_i32_bin = [&](const std::string& name, const int32_t* data, size_t n) {
        std::ofstream ofs(dump_dir / (name + ".bin"), std::ios::binary);
        if (!ofs) throw std::runtime_error("Cannot open dump file: " + (dump_dir / (name + ".bin")).string());
        ofs.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(n * sizeof(int32_t)));
    };

    auto extract_top32 = [&](const float* logits_all, uint32_t rows,
                             std::vector<float>& out_vals, std::vector<int32_t>& out_ids) {
        out_vals.resize(static_cast<size_t>(rows) * 32u);
        out_ids.resize(static_cast<size_t>(rows) * 32u);
        std::vector<std::pair<float, int32_t>> top;
        top.reserve(32);
        for (uint32_t r = 0; r < rows; ++r) {
            const float* row = logits_all + static_cast<size_t>(r) * V;
            top.clear();
            auto cmp = [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
                return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
            };
            for (uint32_t i = 0; i < V; ++i) {
                const float v = row[i];
                if (top.size() < 32u) {
                    top.emplace_back(v, static_cast<int32_t>(i));
                    if (top.size() == 32u) std::make_heap(top.begin(), top.end(), cmp);
                } else if (v > top.front().first) {
                    std::pop_heap(top.begin(), top.end(), cmp);
                    top.back() = {v, static_cast<int32_t>(i)};
                    std::push_heap(top.begin(), top.end(), cmp);
                }
            }
            std::sort(top.begin(), top.end(), cmp);
            for (size_t k = 0; k < 32u; ++k) {
                out_vals[static_cast<size_t>(r) * 32u + k] = top[k].first;
                out_ids[static_cast<size_t>(r) * 32u + k]  = top[k].second;
            }
        }
    };

    JsonValue manifest = JsonValue::object();
    manifest.set("seq_len", JsonValue(static_cast<int64_t>(T)));
    manifest.set("vocab_size", JsonValue(static_cast<int64_t>(V)));
    manifest.set("prefill_split", JsonValue(static_cast<int64_t>(prefill_split)));
    manifest.set("kv_quant", JsonValue(std::string(nemochonk_kv_quant_name(st.cfg.kv_quant))));
    manifest.set("quant_mode", JsonValue(std::string(quant_mode_name(st.loader.manifest().quant_mode))));

    JsonValue tensors_meta = JsonValue::object();
    auto record_tensor = [&](const std::string& name, const std::string& dtype, std::vector<int64_t> shape) {
        JsonValue t = JsonValue::object();
        t.set("dtype", JsonValue(dtype));
        JsonValue sh = JsonValue::array();
        for (int64_t d : shape) sh.push_back(JsonValue(d));
        t.set("shape", std::move(sh));
        tensors_meta.set(name, std::move(t));
    };

    // 1. Full prefill pass (capturing checkpoints {0, 2, 3, 4, 19, 39}, embed, final_hidden, logits!)
    reset_slot(slot_id);
    std::vector<float> prefill_logits(static_cast<size_t>(T) * V);
    std::vector<bf16_t> prefill_hidden(static_cast<size_t>(T) * kNcHiddenSize);

    NemoChonkParityHooks hooks{};
    hooks.enabled = true;
    hooks.capture_embed = true;
    hooks.capture_final_hidden = true;
    hooks.block_checkpoints = {0u, 2u, 3u, 4u, 19u, 39u};
    hooks.on_tensor = [&](const std::string& tag, const float* data_f32, uint32_t rows, uint32_t cols) {
        write_f32_bin(tag, data_f32, static_cast<size_t>(rows) * cols);
        if (tag.ends_with("_streams")) {
            record_tensor(tag, "float32", {static_cast<int64_t>(rows), 3, static_cast<int64_t>(kNcHiddenSize)});
        } else {
            record_tensor(tag, "float32", {static_cast<int64_t>(rows), static_cast<int64_t>(cols)});
        }
    };

    prefill_slot(slot_id, tokens, images, nullptr, nullptr, nullptr,
                 prefill_logits.data(), prefill_hidden.data(), &hooks);

    std::vector<float> pre_t32_vals;
    std::vector<int32_t> pre_t32_ids;
    extract_top32(prefill_logits.data(), T, pre_t32_vals, pre_t32_ids);
    write_f32_bin("prefill_top32_vals", pre_t32_vals.data(), pre_t32_vals.size());
    record_tensor("prefill_top32_vals", "float32", {static_cast<int64_t>(T), 32});
    write_i32_bin("prefill_top32_ids", pre_t32_ids.data(), pre_t32_ids.size());
    record_tensor("prefill_top32_ids", "int32", {static_cast<int64_t>(T), 32});
    write_f32_bin("prefill_last_logits", prefill_logits.data() + static_cast<size_t>(T - 1u) * V, V);
    record_tensor("prefill_last_logits", "float32", {static_cast<int64_t>(V)});

    // 2. Optional MTP golden parity pass: forward_mtp(tokens[1:], prefill_hidden[:-1])!
    if (dump_mtp && st.mtp.valid && T >= 2u) {
        // Fresh MTP state matching nemochonk_pytorch_ref.py: mtp_h = forward_mtp(inp[1:], h[:-1])
        st.slots[slot_id].mtp_seq_len = 0u;
        st.slots[slot_id].pending_mtp_tokens.clear();
        st.slots[slot_id].pending_mtp_hidden.clear();
        std::vector<bf16_t> mtp_h_out(static_cast<size_t>(T - 1u) * kNcHiddenSize);
        std::vector<float> mtp_last_logits(V);
        forward_mtp_slot(slot_id, tokens.subspan(1), prefill_hidden.data(),
                         mtp_h_out.data(), mtp_last_logits.data(), nullptr);

        std::vector<float> mtp_last_h_f32(kNcHiddenSize);
        const bf16_t* last_h = mtp_h_out.data() + static_cast<size_t>(T - 2u) * kNcHiddenSize;
        for (uint32_t d = 0; d < kNcHiddenSize; ++d) mtp_last_h_f32[d] = bf16_to_float(last_h[d]);
        write_f32_bin("mtp_last_hidden", mtp_last_h_f32.data(), kNcHiddenSize);
        record_tensor("mtp_last_hidden", "float32", {static_cast<int64_t>(kNcHiddenSize)});

        std::vector<float> mtp_t32_v;
        std::vector<int32_t> mtp_t32_i;
        extract_top32(mtp_last_logits.data(), 1u, mtp_t32_v, mtp_t32_i);
        write_f32_bin("mtp_last_top32_vals", mtp_t32_v.data(), 32u);
        record_tensor("mtp_last_top32_vals", "float32", {32});
        write_i32_bin("mtp_last_top32_ids", mtp_t32_i.data(), 32u);
        record_tensor("mtp_last_top32_ids", "int32", {32});
        write_f32_bin("mtp_last_logits", mtp_last_logits.data(), V);
        record_tensor("mtp_last_logits", "float32", {static_cast<int64_t>(V)});
    }

    // 3. Optional mixed prefill(prefill_split) + sequential M=1 decode(T - prefill_split)!
    if (prefill_split > 0u && prefill_split < T) {
        reset_slot(slot_id);
        std::vector<float> inc_logits(static_cast<size_t>(T) * V);
        prefill_slot(slot_id, tokens.subspan(0, prefill_split), images,
                     nullptr, nullptr, nullptr, inc_logits.data());
        for (uint32_t pos = prefill_split; pos < T; ++pos) {
            decode_batch(std::span<const uint32_t>(&slot_id, 1),
                         std::span<const int32_t>(&tokens[pos], 1),
                         inc_logits.data() + static_cast<size_t>(pos) * V);
        }
        std::vector<float> inc_t32_v;
        std::vector<int32_t> inc_t32_i;
        extract_top32(inc_logits.data(), T, inc_t32_v, inc_t32_i);
        write_f32_bin("inc_top32_vals", inc_t32_v.data(), inc_t32_v.size());
        record_tensor("inc_top32_vals", "float32", {static_cast<int64_t>(T), 32});
        write_i32_bin("inc_top32_ids", inc_t32_i.data(), inc_t32_i.size());
        record_tensor("inc_top32_ids", "int32", {static_cast<int64_t>(T), 32});
        write_f32_bin("inc_last_logits", inc_logits.data() + static_cast<size_t>(T - 1u) * V, V);
        record_tensor("inc_last_logits", "float32", {static_cast<int64_t>(V)});
    }

    // 4. Optional standalone Vision embeddings dump
    if (!images.empty()) {
        const auto vis_embs = encode_images(images);
        std::vector<float> vis_f32;
        size_t total_toks = 0;
        for (const auto& v : vis_embs) {
            total_toks += v.size() / kNcHiddenSize;
            const size_t base = vis_f32.size();
            vis_f32.resize(base + v.size());
            for (size_t i = 0; i < v.size(); ++i) vis_f32[base + i] = bf16_to_float(v[i]);
        }
        write_f32_bin("vision_output_embeds", vis_f32.data(), vis_f32.size());
        record_tensor("vision_output_embeds", "float32",
                      {static_cast<int64_t>(total_toks), static_cast<int64_t>(kNcHiddenSize)});
    }

    manifest.set("tensors", std::move(tensors_meta));
    std::ofstream mfs(dump_dir / "manifest.json", std::ios::binary);
    mfs << dump_json_python(manifest) << "\n";
}

NemoChonkProfileBreakdown NemoChonkEngine::profile_decode_m1(uint32_t slot_id, uint32_t iters) {
    impl_->require_slot(slot_id);
    auto& st = *impl_;
    NemoChonkProfileBreakdown out{};
    const uint32_t reps = std::max(1u, iters);

    // Ensure slot has non-empty state
    if (st.slots[slot_id].seq_len == 0u) {
        const std::array<int32_t, 16> seed = {1, 36, 3745, 69242, 1322, 100, 200, 300,
                                              400, 500, 600, 700, 800, 900, 1000, 1100};
        prefill_slot(slot_id, seed);
    }

    auto time_cb = [&](auto&& fn) -> double {
        double sum_ms = 0.0;
        for (uint32_t r = 0; r < reps; ++r) {
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [st.queue() commandBuffer];
                id<MTLComputeCommandEncoder> enc =
                    [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                fn(enc);
                [enc endEncoding];
                commit_and_wait(cb, "profile_decode_m1");
                if (cb.GPUEndTime > cb.GPUStartTime) {
                    sum_ms += (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
                }
            }
        }
        return sum_ms / static_cast<double>(reps);
    };

    // Total single-CB M=1 decode GPU time
    {
        const auto snap = snapshot_slot_state(slot_id);
        double sum_ms = 0.0;
        const int32_t tok = 42;
        for (uint32_t r = 0; r < reps; ++r) {
            st.gather_embeddings_cpu(&tok, 1u, st.embed_buf);
            const uint32_t bp = st.slots[slot_id].seq_len;
            const uint32_t cr = st.slots[slot_id].gdp_ring_idx;
            double ms = 0.0;
            st.run_trunk_chunk(&slot_id, 1u, 1u, &bp, &cr, true, 0u, false, false, true, nullptr, nullptr, &ms);
            sum_ms += ms;
        }
        rollback_slot_state(slot_id, snap);
        out.total_ms = sum_ms / static_cast<double>(reps);
    }

    // Per-component cold-DRAM timing across all 40 blocks
    out.gdp_proj_ms = time_cb([&](id<MTLComputeCommandEncoder> enc) {
        for (const auto& blk : st.blocks) {
            if (blk.mixer != NemoChonkMixerType::GDP) continue;
            NcLinearDesc dq{}; dq.x = NcBufferSlice::from(st.mixer_in_rht_buf); dq.weight = &blk.gdp_wqkv_gate; dq.y = NcBufferSlice::from(st.gdp_wqkv_buf); dq.M = 1u;
            st.kd->encode_linear(enc, dq);
            NcLinearDesc db{}; db.x = NcBufferSlice::from(st.mixer_in_buf); db.weight = &blk.gdp_w_decay_beta; db.y = NcBufferSlice::from(st.gdp_db_buf); db.M = 1u;
            st.kd->encode_linear(enc, db);
            NcLinearDesc dwo{}; dwo.x = NcBufferSlice::from(st.gdp_norm_buf); dwo.weight = &blk.gdp_wo; dwo.y = NcBufferSlice::from(st.mixer_out_buf); dwo.M = 1u;
            st.kd->encode_linear(enc, dwo);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
    });

    out.gdp_recurrence_ms = time_cb([&](id<MTLComputeCommandEncoder> enc) {
        auto* g_slt = static_cast<int32_t*>(st.gdp_slot_ids_buf.contents);
        auto* g_rng = static_cast<uint32_t*>(st.gdp_cur_rings_buf.contents);
        g_slt[0] = static_cast<int32_t>(slot_id);
        g_rng[0] = st.slots[slot_id].gdp_ring_idx;
        for (const auto& blk : st.blocks) {
            if (blk.mixer != NemoChonkMixerType::GDP) continue;
            NcGdpDesc gd{};
            gd.wqkv_gate = NcBufferSlice::from(st.gdp_wqkv_buf);
            gd.decay_beta = NcBufferSlice::from(st.gdp_db_buf);
            gd.conv_w = NcBufferSlice::from_tensor(blk.gdp_conv1d);
            gd.a_log = NcBufferSlice::from_tensor(blk.gdp_a_log);
            gd.dt_bias = NcBufferSlice::from_tensor(blk.gdp_dt_bias);
            gd.o_norm_w = NcBufferSlice::from_tensor(blk.gdp_o_norm);
            const uint64_t s_off = uint64_t(blk.gdp_idx) * kNcGdpStateBytes;
            const uint64_t c_off = uint64_t(blk.gdp_idx) * kNcGdpConvStateBytes;
            gd.s_in = NcBufferSlice::from(st.gdp_ssm_pool, s_off);
            gd.s_out = NcBufferSlice::from(st.gdp_ssm_pool, s_off);
            gd.conv_in = NcBufferSlice::from(st.gdp_conv_pool, c_off);
            gd.conv_out = NcBufferSlice::from(st.gdp_conv_pool, c_off);
            gd.conv_act_scratch = NcBufferSlice::from(st.gdp_conv_act_buf);
            gd.o_scratch = NcBufferSlice::from(st.gdp_o_buf);
            gd.out_y = NcBufferSlice::from(st.gdp_norm_buf);
            gd.out_rht = NcBufferSlice::from(st.gdp_norm_buf);
            gd.out_rht_seed = blk.rht_mixer_out;
            gd.write_plain_out = (blk.rht_mixer_out == 0u);
            gd.slot_ids = NcBufferSlice::from(st.gdp_slot_ids_buf);
            gd.cur_rings = NcBufferSlice::from(st.gdp_cur_rings_buf);
            gd.num_slots = 1u; gd.M_per_slot = 1u; gd.ring_size = kNcGdpRingSize;
            gd.slot_s_stride_elems = uint64_t(kNcNumGdpBlocks) * kNcGdpStateElems;
            gd.slot_c_stride_elems = uint64_t(kNcNumGdpBlocks) * kNcGdpConvStateElems;
            st.kd->encode_gdp(enc, gd);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
    });

    out.dsa_proj_ms = time_cb([&](id<MTLComputeCommandEncoder> enc) {
        for (const auto& blk : st.blocks) {
            if (blk.mixer != NemoChonkMixerType::DSA) continue;
            NcLinearDesc dq{}; dq.x = NcBufferSlice::from(st.mixer_in_rht_buf); dq.weight = &blk.dsa.qkv; dq.y = NcBufferSlice::from(st.dsa_qkv_buf); dq.M = 1u;
            st.kd->encode_linear(enc, dq);
            NcLinearDesc dwk{}; dwk.x = NcBufferSlice::from(st.mixer_in_buf); dwk.weight = &blk.dsa.idx_wk_weights; dwk.y = NcBufferSlice::from(st.dsa_idx_wk_buf); dwk.M = 1u;
            st.kd->encode_linear(enc, dwk);
            NcLinearDesc dwo{}; dwo.x = NcBufferSlice::from(st.dsa_attn_out_buf); dwo.weight = &blk.dsa.wo; dwo.y = NcBufferSlice::from(st.mixer_out_buf); dwo.M = 1u;
            st.kd->encode_linear(enc, dwo);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
    });

    out.dense_ffn_ms = time_cb([&](id<MTLComputeCommandEncoder> enc) {
        for (const auto& blk : st.blocks) {
            if (blk.ffn != NemoChonkFfnType::DENSE) continue;
            st.encode_mlp_w1_w2(enc, NcBufferSlice::from(st.ffn_in_rht_buf),
                                blk.dense_w1, blk.dense_w2, blk.dense_w2_is_a6_inline,
                                NcBufferSlice::from(st.ffn_out_buf), 1u);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
    });

    out.moe_router_latent_ms = time_cb([&](id<MTLComputeCommandEncoder> enc) {
        for (const auto& blk : st.blocks) {
            if (blk.ffn != NemoChonkFfnType::MOE) continue;
            NcLinearDesc dg{}; dg.x = NcBufferSlice::from(st.shortcut_in_buf); dg.weight = &blk.moe.gate; dg.y = NcBufferSlice::from(st.moe_logits_buf); dg.M = 1u; dg.out_is_f32 = true;
            st.kd->encode_linear(enc, dg);
            NcLinearDesc dld{}; dld.x = NcBufferSlice::from(st.shortcut_in_rht_buf); dld.weight = &blk.moe.latent_down; dld.y = NcBufferSlice::from(st.moe_latent_in_buf); dld.M = 1u;
            st.kd->encode_linear(enc, dld);
            NcLinearDesc dup{}; dup.x = NcBufferSlice::from(st.moe_latent_n_buf); dup.weight = &blk.moe.latent_up; dup.y = NcBufferSlice::from(st.ffn_out_buf); dup.M = 1u;
            st.kd->encode_linear(enc, dup);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
    });

    out.moe_mxfp4_ms = time_cb([&](id<MTLComputeCommandEncoder> enc) {
        for (const auto& blk : st.blocks) {
            if (blk.ffn != NemoChonkFfnType::MOE) continue;
            st.kd->encode_moe_router_topk_from_logits(
                enc, NcBufferSlice::from(st.moe_logits_buf),
                NcBufferSlice::from_tensor(blk.moe.router_biases),
                NcBufferSlice::from(st.moe_topk_ids_buf),
                NcBufferSlice::from(st.moe_topk_w_buf),
                NcBufferSlice::from(st.moe_nnz_buf), 1u);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            NcMxfp4MoeDesc md{};
            md.latent_in = NcBufferSlice::from(st.moe_latent_in_buf);
            md.w1_q = NcBufferSlice{blk.moe.experts_w1.mtl_buffer_raw, blk.moe.experts_w1.data_offset};
            md.w1_s = NcBufferSlice{blk.moe.experts_w1.mtl_buffer_raw, blk.moe.experts_w1.sb_offset};
            md.w2_q = NcBufferSlice{blk.moe.experts_w2.mtl_buffer_raw, blk.moe.experts_w2.data_offset};
            md.w2_s = NcBufferSlice{blk.moe.experts_w2.mtl_buffer_raw, blk.moe.experts_w2.sb_offset};
            md.topk_ids = NcBufferSlice::from(st.moe_topk_ids_buf);
            md.topk_weights = NcBufferSlice::from(st.moe_topk_w_buf);
            md.latent_out = NcBufferSlice::from(st.moe_latent_out_buf);
            md.nz_idx = NcBufferSlice::from(st.moe_nz_idx_buf);
            md.nz_val = NcBufferSlice::from(st.moe_nz_val_buf);
            md.nnz_buf = NcBufferSlice::from(st.moe_nnz_buf);
            md.decode_partials = NcBufferSlice::from(st.moe_dec_part_buf);
            md.M = 1u;
            md.w2_num_splits = 4u;
            st.kd->encode_mxfp4_moe(enc, md);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
    });
    {
        const auto* mask_p = static_cast<const uint32_t*>(st.moe_nz_idx_buf.contents);
        const uint32_t n_kgrp = kNcMoeExpertHidden / 32u;
        double s_nnz = 0.0;
        for (uint32_t k = 0; k < kNcMoeTopK * n_kgrp; ++k) s_nnz += double(__builtin_popcount(mask_p[k]));
        out.moe_mxfp4_mean_nnz = s_nnz / double(kNcMoeTopK);
    }

    // Separate w1 vs w2_t timing inside MoE MXFP4 using actual nnz from last block
    out.moe_mxfp4_w1_ms = time_cb([&](id<MTLComputeCommandEncoder> enc) {
        id<MTLComputePipelineState> pso_w1 =
            (__bridge id<MTLComputePipelineState>)st.ctx->mtl_pipeline_raw("nc_mxfp4_w1_clamped_relu2_compact");
        struct { uint32_t M, E, top_k, lat, hid; float cs; uint32_t wd, f32; } args{
            1u, kNcMoeNumExperts, kNcMoeTopK, kNcMoeLatentDim, kNcMoeExpertHidden,
            st.nc_cfg.squared_relu_tanh_clamp_scale, 0u, 0u};
        for (const auto& blk : st.blocks) {
            if (blk.ffn != NemoChonkFfnType::MOE) continue;
            st.kd->encode_moe_router_topk_from_logits(
                enc, NcBufferSlice::from(st.moe_logits_buf),
                NcBufferSlice::from_tensor(blk.moe.router_biases),
                NcBufferSlice::from(st.moe_topk_ids_buf),
                NcBufferSlice::from(st.moe_topk_w_buf),
                NcBufferSlice::from(st.moe_nnz_buf), 1u);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [enc setComputePipelineState:pso_w1];
            [enc setBuffer:st.moe_latent_in_buf offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)blk.moe.experts_w1.mtl_buffer_raw offset:blk.moe.experts_w1.data_offset atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)blk.moe.experts_w1.mtl_buffer_raw offset:blk.moe.experts_w1.sb_offset atIndex:2];
            [enc setBuffer:st.moe_topk_ids_buf offset:0 atIndex:3];
            [enc setBuffer:st.moe_nz_idx_buf offset:0 atIndex:4];
            [enc setBuffer:st.moe_nz_val_buf offset:0 atIndex:5];
            [enc setBuffer:st.moe_nnz_buf offset:0 atIndex:6];
            [enc setBuffer:st.moe_latent_in_buf offset:0 atIndex:7];
            [enc setBytes:&args length:sizeof(args) atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake((kNcMoeExpertHidden + 63u) / 64u, kNcMoeTopK, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
    });
    out.moe_mxfp4_w2_ms = std::max(0.0, out.moe_mxfp4_ms - out.moe_mxfp4_w1_ms);

    out.moe_shared_ms = time_cb([&](id<MTLComputeCommandEncoder> enc) {
        for (const auto& blk : st.blocks) {
            if (blk.ffn != NemoChonkFfnType::MOE) continue;
            st.encode_mlp_w1_w2(enc, NcBufferSlice::from(st.ffn_in_rht_buf),
                                blk.moe.shared_w1, blk.moe.shared_w2, blk.moe.shared_w2_is_a6_inline,
                                NcBufferSlice::from(st.shared_out_buf), 1u);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
    });
    {
        const auto* hp = static_cast<const bf16_t*>(st.dense_h_buf.contents);
        uint32_t nz = 0u;
        for (uint32_t i = 0; i < kNcMoeSharedHidden; ++i) {
            if (bf16_to_float(hp[i]) != 0.0f) ++nz;
        }
        out.moe_shared_mean_nnz = double(nz);
    }
    out.moe_shared_w1_ms = time_cb([&](id<MTLComputeCommandEncoder> enc) {
        for (const auto& blk : st.blocks) {
            if (blk.ffn != NemoChonkFfnType::MOE) continue;
            NcLinearDesc d1{};
            d1.x = NcBufferSlice::from(st.ffn_in_rht_buf);
            d1.weight = &blk.moe.shared_w1;
            d1.y = NcBufferSlice::from(st.dense_h_buf);
            d1.M = 1u;
            d1.epilogue = NcLinearEpilogue::ClampedRelu2Mlp;
            st.kd->encode_linear(enc, d1);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
    });
    out.moe_shared_w2_ms = std::max(0.0, out.moe_shared_ms - out.moe_shared_w1_ms);

    out.lm_head_ms = time_cb([&](id<MTLComputeCommandEncoder> enc) {
        if (st.lm_head.entry->dtype == DType::AFFINE6_G64) {
            st.kd->encode_lm_head_a6_argmax_m1(
                enc, NcBufferSlice::from(st.final_hidden_buf), st.lm_head,
                NcBufferSlice::from(st.argmax_partials_buf),
                NcBufferSlice::from(st.argmax_ids_buf),
                NcBufferSlice::from(st.argmax_vals_buf));
        } else {
            NcLinearDesc dlm{};
            dlm.x = NcBufferSlice::from(st.final_hidden_buf);
            dlm.weight = &st.lm_head;
            dlm.y = NcBufferSlice::from(st.logits_buf);
            dlm.M = 1u;
            dlm.out_is_f32 = true;
            st.kd->encode_linear(enc, dlm);
        }
    });

    const double accounted = out.gdp_proj_ms + out.gdp_recurrence_ms + out.dsa_proj_ms +
                             out.dense_ffn_ms + out.moe_router_latent_ms + out.moe_mxfp4_ms +
                             out.moe_shared_ms + out.lm_head_ms;
    out.wide_norms_ms = std::max(0.0, out.total_ms - accounted);
    return out;
}

const TekkenTokenizer& NemoChonkEngine::tokenizer() const noexcept { return impl_->tokenizer; }
bool NemoChonkEngine::has_tokenizer() const noexcept { return impl_->has_tok; }
const HmqManifest& NemoChonkEngine::manifest() const noexcept { return impl_->loader.manifest(); }
const NemoChonkConfig& NemoChonkEngine::nemochonk_config() const noexcept { return impl_->nc_cfg; }
const MetalContext& NemoChonkEngine::metal_context() const noexcept { return *impl_->ctx; }
const HmqModelLoader& NemoChonkEngine::loader() const noexcept { return impl_->loader; }
const NemoChonkKernelDispatcher& NemoChonkEngine::kernel_dispatcher() const noexcept { return *impl_->kd; }

} // namespace hm
