#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "hm/dory_engine.hpp"
#include "hm/json.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace hm {
namespace {

inline constexpr uint32_t kDoryNumLayers           = 52u;
inline constexpr uint32_t kDoryInputLayers         = 14u;
inline constexpr uint32_t kDoryRecurrentLayers     = 24u;
inline constexpr uint32_t kDoryOutputLayers        = 14u;
inline constexpr uint32_t kDoryInputGdpCount       = 6u;
inline constexpr uint32_t kDoryRecGdpCount         = 11u;
inline constexpr uint32_t kDoryOutputGdpCount      = 6u;
inline constexpr uint32_t kDoryInputGqaCount       = 2u;
inline constexpr uint32_t kDoryRecGqaCount         = 3u;
inline constexpr uint32_t kDoryOutputGqaCount      = 1u;
inline constexpr uint32_t kDoryMaxLoopsHardCap     = 4u;
inline constexpr uint32_t kDoryMaxSlotsHardCap     = 16u;
inline constexpr uint32_t kDoryMaxSeqHardCap       = 262144u;
inline constexpr uint32_t kDoryMaxBurstPerCb       = 32u;
inline constexpr uint32_t kDoryEosBurstCap         = 8u;
inline constexpr uint32_t kDoryDraftGdpSlots       = 23u; // 6 in + 11 rec(K=1) + 6 out
inline constexpr uint32_t kDoryDraftKvPlanes       = 6u;  // 2 in + 3 rec(K=1) + 1 out
inline constexpr uint32_t kDoryMaxDraftK           = 4u;  // max speculative gamma
inline constexpr uint64_t kDoryBurstStrideBytes    = 256ULL;
inline constexpr uint32_t kDoryBurstStrideI32      = 64u;
inline constexpr uint32_t kDoryDefaultSplitKvCap   = 32u;

struct DoryGdpStateRouting {
    bool use_draft_pool = false;    // true: route GDP & GQA to independent K_draft=1 caches
    bool override_s_in = false;
    bool override_s_out = false;
    bool override_c_in = false;
    bool override_c_out = false;
    uint32_t verify_ring_size = 0;  // >0: write per-step ring snapshots [1..M_per_slot] into s_out/c_out
    id<MTLBuffer> s_in_buf = nil;
    uint64_t s_in_base_off = 0;
    id<MTLBuffer> s_out_buf = nil;
    uint64_t s_out_base_off = 0;
    id<MTLBuffer> c_in_buf = nil;
    uint64_t c_in_base_off = 0;
    id<MTLBuffer> c_out_buf = nil;
    uint64_t c_out_base_off = 0;
};

std::atomic<uint64_t> g_next_engine_instance_id{1u};

void parse_blake3_hex32(std::string_view hex, uint8_t out[32]) {
    std::memset(out, 0, 32);
    if (hex.size() != 64u) {
        throw std::runtime_error(
            "Dory2Engine: missing or invalid content_blake3 length (" +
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
            throw std::runtime_error(
                "Dory2Engine: invalid lowercase hex character in content_blake3");
        }
        out[i] = static_cast<uint8_t>((hi << 4) | lo);
    }
}

enum class DoryLayerKind : uint8_t {
    Gdp = 0,
    Gqa = 1,
    Mlp = 2,
};

struct DoryLayerWeights {
    DoryLayerKind kind = DoryLayerKind::Mlp;
    bool has_cond = false;
    bool is_output_block = false;
    uint32_t local_gdp_idx = 0; // 0..5 (input/output) or 0..10 (recurrent)
    uint32_t local_gqa_idx = 0; // 0..1 (input), 0..2 (recurrent), 0 (output)

    LoadedTensor norm_w;

    // Loop conditioning (layers 14..51)
    LoadedTensor cond_lut;       // [10|4, 3, 3072] BF16
    LoadedTensor agate_lut;      // [10|4, 256] BF16
    LoadedTensor adapter_down_w; // [256, 3072]
    LoadedTensor adapter_up_w;   // [3072, 256]

    // GDP (23 layers)
    bool gdp_split_v_kqz = false;
    LoadedTensor gdp_vkqz_w;     // [14336, 3072] (bf16 / 8b / 6b8b / 4b)
    LoadedTensor gdp_v_w;        // [9216, 3072]  (6b8b_v6)
    LoadedTensor gdp_kqz_w;      // [5120, 3072]  (6b8b_v6)
    LoadedTensor gdp_ab_w;       // [384, 3072] BF16
    LoadedTensor gdp_conv_w;     // [11264, 4] BF16
    LoadedTensor gdp_a_log;      // [96] BF16
    LoadedTensor gdp_dt_bias;    // [96] BF16
    LoadedTensor gdp_norm_w;     // [3072] BF16
    LoadedTensor gdp_out_w;      // [3072, 3072]

    // GQA (6 layers)
    LoadedTensor gqa_qkv_w;      // [5120, 3072]
    LoadedTensor gqa_o_w;        // [3072, 3072]

    // MLP (23 layers)
    LoadedTensor mlp_up_w;       // [12288, 3072]
    LoadedTensor mlp_down_w;     // [3072, 12288]
    bool has_down_t = false;
    bool mlp_down_is_inline_t = false;
    uint64_t down_t_bf16_offset = 0;
};

struct DorySlotState {
    uint32_t seq_len = 0;
    uint32_t draft_seq_len = 0;
    uint32_t active_num_loops = 0;
    uint8_t conv_cur = 0;
    uint8_t draft_conv_cur = 0;
    bool draft_catchup_pending = false;
    int32_t draft_catchup_tok = 0;
    uint64_t slot_epoch = 0;
    uint64_t draft_epoch = 0;
    std::vector<uint32_t> page_table;
    bool has_private_draft_page_table = false;
    std::vector<uint32_t> draft_page_table;

    // Provenance tracking for GPU ring commit safety (Review #2/#3 P1-A)
    bool draft_ring_valid = false;
    uint64_t draft_ring_slot_epoch = 0;
    uint64_t draft_ring_draft_epoch = 0;
    uint64_t draft_ring_write_seq = 0;
    uint32_t draft_ring_base_seq = 0;
    uint32_t draft_ring_start_pos = 0;
    uint32_t draft_ring_gamma = 0;
    int32_t draft_ring_committed_tok = 0;
    std::vector<int32_t> draft_ring_tokens;
    std::vector<uint32_t> draft_ring_pages;
    std::vector<uint64_t> draft_ring_page_epochs;
    std::vector<uint64_t> draft_ring_pos_write_seqs;

    bool verify_ring_valid = false;
    uint64_t verify_ring_slot_epoch = 0;
    uint64_t verify_ring_write_seq = 0;
    uint32_t verify_ring_base_seq = 0;
    uint32_t verify_ring_target_loops = 0;
    uint32_t verify_ring_gamma = 0;
    std::vector<int32_t> verify_ring_seq_tokens;
    std::vector<uint32_t> verify_ring_pages;
    std::vector<uint64_t> verify_ring_page_epochs;
    std::vector<uint64_t> verify_ring_pos_write_seqs;
};

// Exact distribution helper matching hm::Sampler for lossless rejection + residual sampling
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

    if (!use_topk && !use_topp) {
        float max_l = neg_inf;
        size_t max_id = 0;
        for (size_t i = 0; i < vocab_size; ++i) {
            const float v = get_logit(i);
            if (v > max_l) { max_l = v; max_id = i; }
        }
        if (!std::isfinite(max_l)) { out_probs[max_id] = 1.0; return; }
        double sum = 0.0;
        for (size_t i = 0; i < vocab_size; ++i) {
            const float v = get_logit(i);
            const double pr = std::isfinite(v)
                ? std::exp((static_cast<double>(v) - static_cast<double>(max_l)) * inv_temp) : 0.0;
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
    if (!std::isfinite(max_l)) { out_probs[size_t(cands[0].second)] = 1.0; return; }

    double sum = 0.0;
    std::vector<double> cp(cands.size());
    for (size_t i = 0; i < cands.size(); ++i) {
        const double val = static_cast<double>(cands[i].first);
        cp[i] = std::isfinite(val) ? std::exp((val - max_l) * inv_temp) : 0.0;
        sum += cp[i];
    }
    if (!(sum > 0.0) || !std::isfinite(sum)) { out_probs[size_t(cands[0].second)] = 1.0; return; }
    const double inv_sum = 1.0 / sum;
    for (double& pr : cp) pr *= inv_sum;

    size_t keep = cp.size();
    if (use_topp) {
        double cum = 0.0;
        for (size_t i = 0; i < cp.size(); ++i) {
            cum += cp[i];
            if (cum >= static_cast<double>(p.top_p)) { keep = i + 1; break; }
        }
    }
    double kept_sum = 0.0;
    for (size_t i = 0; i < keep; ++i) kept_sum += cp[i];
    if (!(kept_sum > 0.0) || !std::isfinite(kept_sum)) { out_probs[size_t(cands[0].second)] = 1.0; return; }
    const double inv_kept = 1.0 / kept_sum;
    for (size_t i = 0; i < keep; ++i) {
        out_probs[size_t(cands[i].second)] = cp[i] * inv_kept;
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

struct ParityCaptureEntry {
    std::string tag;
    uint32_t rows = 0;
    uint32_t cols = 0;
    bool is_f32 = false;
    id<MTLBuffer> buf = nil;
};

struct ParityCaptureState {
    const Dory2ParityHooks* hooks = nullptr;
    std::unordered_set<uint32_t> layer_filter_set;
    std::vector<ParityCaptureEntry> entries;

    bool want_layer(uint32_t l) const noexcept {
        return layer_filter_set.empty() || layer_filter_set.count(l) > 0u;
    }
};

id<MTLBuffer> alloc_shared(id<MTLDevice> dev, uint64_t bytes) {
    const uint64_t len_u64 = std::max<uint64_t>(bytes, 256ULL);
    const uint64_t max_len = static_cast<uint64_t>([dev maxBufferLength]);
    if (len_u64 > max_len) {
        throw std::runtime_error(
            "Dory2Engine: shared Metal buffer request (" + std::to_string(len_u64) +
            " bytes) exceeds device maxBufferLength (" + std::to_string(max_len) + " bytes)"
        );
    }
    const NSUInteger len = static_cast<NSUInteger>(len_u64);
    id<MTLBuffer> buf = [dev newBufferWithLength:len options:MTLResourceStorageModeShared];
    if (!buf) {
        throw std::runtime_error(
            "Dory2Engine: failed to allocate shared Metal buffer (" + std::to_string(len) + " bytes)"
        );
    }
    return buf;
}

id<MTLBuffer> alloc_private(id<MTLDevice> dev, uint64_t bytes) {
    const uint64_t len_u64 = std::max<uint64_t>(bytes, 256ULL);
    const uint64_t max_len = static_cast<uint64_t>([dev maxBufferLength]);
    if (len_u64 > max_len) {
        throw std::runtime_error(
            "Dory2Engine: private Metal buffer request (" + std::to_string(len_u64) +
            " bytes) exceeds device maxBufferLength (" + std::to_string(max_len) + " bytes)"
        );
    }
    const NSUInteger len = static_cast<NSUInteger>(len_u64);
    id<MTLBuffer> buf = [dev newBufferWithLength:len options:MTLResourceStorageModePrivate];
    if (!buf) {
        throw std::runtime_error(
            "Dory2Engine: failed to allocate private Metal buffer (" + std::to_string(len) + " bytes)"
        );
    }
    return buf;
}

inline float softplus_f32(float x) noexcept {
    return (x > 20.0f) ? x : std::log(1.0f + std::exp(x));
}

inline float sigmoid_f32(float x) noexcept {
    return 1.0f / (1.0f + std::exp(-x));
}

void write_binary_file(const std::filesystem::path& path, const void* data, size_t bytes) {
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        throw std::runtime_error("Dory2Engine: failed to open file for writing: " + path.string());
    }
    if (bytes > 0) {
        ofs.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(bytes));
    }
    if (!ofs) {
        throw std::runtime_error("Dory2Engine: failed to write binary file: " + path.string());
    }
}

} // namespace

struct Dory2Engine::Impl {
    bool loaded = false;
    uint64_t engine_instance_id = g_next_engine_instance_id.fetch_add(1u, std::memory_order_relaxed);
    uint64_t pool_generation = 0;
    uint64_t global_write_seq = 0;
    uint8_t model_blake3[32] = {};
    Dory2EngineConfig cfg;
    Dory2Config dory_cfg;
    std::unique_ptr<MetalContext> ctx;
    HmqModelLoader loader;
    Dory2Tokenizer tokenizer;
    bool has_tokenizer = false;
    std::unique_ptr<DoryKernelDispatcher> kd;

    // Geometry derived from config
    uint32_t num_gdp_slots = 0;     // 12 + 11 * max_loops
    uint32_t num_kv_planes = 0;     // PerLoop ? (3 + 3 * max_loops) : 6
    uint32_t kv_pages_per_slot = 0; // ceil(max_seq / 64)
    uint32_t kv_pool_pages = 0;
    uint32_t draft_kv_pool_pages = 0;
    bool require_private_draft_page_table = false;
    uint64_t kv_page_bytes = 0;
    uint32_t max_m = 2048;
    float rms_eps = kDoryRmsNormEps;

    // Bound global weights
    LoadedTensor embed_w;
    bool embed_is_cpu = false;
    LoadedTensor lm_head_w;
    LoadedTensor norm_f_w;
    LoadedTensor entry_norm_w;
    LoadedTensor seam_lut;
    LoadedTensor state_update_proj_w;
    LoadedTensor state_update_proj_b;
    LoadedTensor base_alpha_raw;
    std::vector<DoryLayerWeights> layers;

    // Per-slot host metadata & per-physical-page overwrite epochs (P0.3 / P0.4)
    std::vector<DorySlotState> slots;
    std::vector<uint64_t> page_overwrite_epoch;
    std::vector<std::array<uint64_t, kDoryKvPageTokens>> page_pos_write_seq;
    std::vector<uint64_t> draft_page_epochs;
    std::vector<std::array<uint64_t, kDoryKvPageTokens>> draft_page_pos_write_seq;

    // Persistent GPU state pools
    id<MTLBuffer> kv_pool_buf = nil;      // [kv_pool_pages, num_kv_planes, plane_bytes] Private
    mutable id<MTLBuffer> kv_page_staging_buf = nil; // Lazy-allocated 1-page Shared staging for read/write_kv_page_bytes
    mutable uint64_t kv_page_staging_bytes = 0;
    id<MTLBuffer> page_table_buf = nil;   // [max_slots, kv_pages_per_slot] int32 Shared
    id<MTLBuffer> gdp_s_buf = nil;        // [max_slots, num_gdp_slots, 96, 32, 64] FP32 Shared
    id<MTLBuffer> gdp_conv_buf[2] = {nil, nil}; // [max_slots, num_gdp_slots, 11264, 3] BF16 Shared (ping-pong)

    // Lazy-allocated EOS-clean burst ring scratch (kDoryEosBurstCap - 1 entries, zero runtime overhead!)
    id<MTLBuffer> burst_ring_s_buf = nil;
    id<MTLBuffer> burst_ring_conv_buf = nil;

    // Lazy-allocated debug m_out buffer (2 * max_m * 3072 FP32) for post_gdp_out capture
    id<MTLBuffer> debug_gdp_m_out_buf = nil;

    // Wave 4B Opt 2 & ABI v2 5b6b: Sparse MLP down_proj workspace
    bool has_rht_lm5_weights = false;
    bool has_inline_mlp_down = false;
    bool sparse_mlp_ready = false;
    id<MTLBuffer> down_t_bf16_buf = nil;     // [legacy_mlps, 12288, 3072] BF16 Private (NOT allocated for 5b6b!)
    id<MTLBuffer> sparse_idx_buf = nil;      // [12288] uint32 Private
    id<MTLBuffer> sparse_val_buf = nil;      // [12288] float4 Private
    id<MTLBuffer> sparse_nnz_buf = nil;      // [1] uint32 Private
    id<MTLBuffer> sparse_part_buf = nil;     // [8, 4, 3072] FP32 (384 KiB) Private for sp8 inline-A6 M=2..4
    id<MTLBuffer> rht_act_buf = nil;         // [max_m, 3072] BF16 Private for RHT-128 rotated activations

    // Wave 4B Opt 3: Lazy-allocated prefill scratch (Lossless BF16 dynamic NAX & Per-Group-64 INT8 NAX)
    id<MTLBuffer> act_i8_buf = nil;          // [max_m, 12288] int8 Private
    id<MTLBuffer> act_sa_buf = nil;          // [max_m, 192] FP32 Private
    id<MTLBuffer> act_suma_buf = nil;        // [max_m, 192] int32 Private
    id<MTLBuffer> prefill_w_scratch_buf = nil; // [14336, 3072] BF16 (84 MiB) Private
    id<MTLBuffer> inline_sk_part_buf = nil;    // [8, 128, 3072] FP32 (12 MiB) Private for M=5..127 Split-K NAX

    // Wave 4 Opt 4 + Multi-Slot Server Speculation:
    // Lazy-allocated independent K_draft=1 pools + per-slot verify rings (per_loop ONLY!)
    id<MTLBuffer> draft_kv_pool_buf = nil;          // [draft_kv_pool_pages, 6, plane_bytes] Private
    id<MTLBuffer> draft_page_table_buf = nil;       // [max_slots, kv_pages_per_slot] int32 Shared (-1 unmapped)
    id<MTLBuffer> draft_gdp_s_buf = nil;            // [max_slots, 23, 96, 32, 64] FP32 Shared
    id<MTLBuffer> draft_gdp_conv_buf[2] = {nil, nil}; // [max_slots, 23, 11264, 3] BF16 Shared
    id<MTLBuffer> draft_ring_s_buf = nil;           // [max_slots, kDoryMaxDraftK, 23, 96, 32, 64] FP32 Shared
    id<MTLBuffer> draft_ring_conv_buf = nil;        // [max_slots, kDoryMaxDraftK, 23, 11264, 3] BF16 Shared
    id<MTLBuffer> target_verify_ring_s_buf = nil;   // [max_slots, kDoryMaxDraftK + 2, num_gdp_slots, 96, 32, 64] FP32 Shared
    id<MTLBuffer> target_verify_ring_conv_buf = nil;// [max_slots, kDoryMaxDraftK + 2, num_gdp_slots, 11264, 3] BF16 Shared
    id<MTLBuffer> verify_cur_ring_zero_buf = nil;   // [1] uint32 == 0 Shared
    id<MTLBuffer> spec_tok_buf = nil;               // [kDoryMaxDraftK + 1] contiguous int32 Shared
    id<MTLBuffer> spec_pos_buf = nil;               // [kDoryMaxDraftK + 1] contiguous int32 Shared
    id<MTLBuffer> spec_d0_tok_buf = nil;            // [2] int32 Shared (deferred M=2 draft catchup + pending)
    id<MTLBuffer> spec_d0_pos_buf = nil;            // [2] int32 Shared

    // Activation & dispatch scratch buffers
    id<MTLBuffer> tok_ids_buf = nil;         // [max_m] int32 Shared
    id<MTLBuffer> pos_buf = nil;             // [max_m] int32 Shared
    id<MTLBuffer> slot_table_buf = nil;      // [max_slots] int32 Shared
    id<MTLBuffer> burst_tok_buf = nil;       // [(kDoryMaxBurstPerCb + 1) * 256 B] Shared
    id<MTLBuffer> burst_pos_buf = nil;       // [kDoryMaxBurstPerCb * 256 B] Shared

    id<MTLBuffer> h_buf = nil;               // [max_m, 3072] BF16 (Shared if embed_is_cpu else Private)
    id<MTLBuffer> state_buf[2] = {nil, nil}; // 2x [max_m, 3072] BF16 Private
    id<MTLBuffer> u_loop_buf = nil;          // [max_m, 3072] BF16 Private
    id<MTLBuffer> x_buf = nil;               // [max_m, 3072] BF16 Private
    id<MTLBuffer> y0_buf = nil;              // [max_m, 3072] BF16 Private
    id<MTLBuffer> y_buf = nil;               // [max_m, 3072] BF16 Private
    id<MTLBuffer> adapter_mid_buf = nil;     // [max_m, 256] BF16 Private
    id<MTLBuffer> proj_out_buf = nil;        // [max_m, 3072] BF16 Private

    id<MTLBuffer> mixer_big_buf = nil;       // [max_m, 14336] BF16 Private (GDP vkqz / GQA qkv / MLP up)
    id<MTLBuffer> ab_buf = nil;              // [max_m, 384] BF16 Private
    id<MTLBuffer> gdp_conv_act_buf = nil;    // [max_m, 11264] BF16 Private
    id<MTLBuffer> gdp_m_out_f32_buf = nil;   // [max_m, 3072] FP32 Private
    id<MTLBuffer> gdp_gnorm_buf = nil;       // [max_m, 3072] BF16 Private (also GQA attn_out & final_norm)
    id<MTLBuffer> gdp_wy_scratch_buf = nil;  // dory_gdp_wy_scratch_bytes(max_m) Private

    id<MTLBuffer> gqa_partial_o_buf = nil;   // Split-KV partial O Private
    id<MTLBuffer> gqa_partial_ml_buf = nil;  // Split-KV partial (m, l) Private

    id<MTLBuffer> logits_buf = nil;          // [logits_buf_rows, 131072] FP32 Shared
    uint32_t logits_buf_rows = 1;
    id<MTLBuffer> argmax_id_buf = nil;       // [max_m] int32 Shared
    id<MTLBuffer> argmax_val_buf = nil;      // [max_m] FP32 Shared
    id<MTLBuffer> argmax_partials_buf = nil; // dory_argmax_partials_bytes(8, 256) Private

    void require_loaded(const char* fn) const {
        if (!loaded) {
            throw std::runtime_error(std::string("Dory2Engine::") + fn + ": engine not loaded");
        }
    }

    void require_slot(uint32_t slot_id, const char* fn) const {
        require_loaded(fn);
        if (slot_id >= cfg.max_slots) {
            throw std::out_of_range(
                std::string("Dory2Engine::") + fn + ": slot_id=" + std::to_string(slot_id) +
                " >= max_slots=" + std::to_string(cfg.max_slots)
            );
        }
    }

    uint32_t resolve_and_validate_loops(uint32_t requested, uint32_t slot_id, const char* fn) const {
        uint32_t k = requested;
        if (k == 0u) {
            k = (slots[slot_id].active_num_loops != 0u)
                    ? slots[slot_id].active_num_loops
                    : cfg.default_num_loops;
        }
        if (k < 1u || k > cfg.max_loops) {
            throw std::invalid_argument(
                std::string("Dory2Engine::") + fn + ": num_loops=" + std::to_string(k) +
                " out of range [1, " + std::to_string(cfg.max_loops) + "]"
            );
        }
        return k;
    }

    void validate_config(const Dory2EngineConfig& in_cfg) {
        if (in_cfg.model_dir.empty()) {
            throw std::invalid_argument("Dory2Engine::load: model_dir is empty");
        }
        if (in_cfg.max_loops < 1u || in_cfg.max_loops > kDoryMaxLoopsHardCap) {
            throw std::invalid_argument("Dory2Engine::load: max_loops must be in [1, 4]");
        }
        if (in_cfg.default_num_loops < 1u || in_cfg.default_num_loops > in_cfg.max_loops) {
            throw std::invalid_argument("Dory2Engine::load: default_num_loops must be in [1, max_loops]");
        }
        if (in_cfg.max_seq == 0u || in_cfg.max_seq > kDoryMaxSeqHardCap) {
            throw std::invalid_argument("Dory2Engine::load: max_seq must be in [1, 262144]");
        }
        if (in_cfg.max_slots < 1u || in_cfg.max_slots > kDoryMaxSlotsHardCap) {
            throw std::invalid_argument("Dory2Engine::load: max_slots must be in [1, 16]");
        }
        if (in_cfg.kv_pool_pages > 0u && in_cfg.kv_pool_pages < in_cfg.max_slots) {
            throw std::invalid_argument(
                "Dory2Engine::load: kv_pool_pages (" + std::to_string(in_cfg.kv_pool_pages) +
                ") must be >= max_slots (" + std::to_string(in_cfg.max_slots) + ")");
        }
    }

    void bind_weights() {
        const auto& m = loader.manifest();
        if (!m.is_dory2()) {
            throw std::runtime_error("Dory2Engine::load: checkpoint is not model_type='dory2'");
        }
        dory_cfg = m.dory2_config;
        rms_eps = dory_cfg.rms_norm_eps;
        if (m.content_blake3 != dory_cfg.content_blake3) {
            throw std::runtime_error(
                "Dory2Engine::load: manifest root content_blake3 != dory2_config.content_blake3");
        }
        parse_blake3_hex32(m.content_blake3, model_blake3);

        if (static_cast<uint32_t>(dory_cfg.num_hidden_layers) != kDoryNumLayers ||
            static_cast<uint32_t>(dory_cfg.n_input_layers) != kDoryInputLayers ||
            static_cast<uint32_t>(dory_cfg.n_recurrent_layers) != kDoryRecurrentLayers ||
            static_cast<uint32_t>(dory_cfg.n_output_layers) != kDoryOutputLayers ||
            dory_cfg.layer_types.size() != kDoryNumLayers) {
            throw std::runtime_error("Dory2Engine::load: unexpected Dory2 layer topology");
        }

        embed_w             = loader.get_tensor("model.embed_tokens.weight");
        embed_is_cpu        = (embed_w.mtl_buffer_raw == nullptr);
        if (embed_is_cpu && embed_w.data_cpu == nullptr) {
            throw std::runtime_error("Dory2Engine::load: embed_tokens missing both GPU and CPU pointers");
        }
        lm_head_w           = loader.get_tensor("lm_head.weight");
        norm_f_w            = loader.get_tensor("model.norm_f.weight");
        entry_norm_w        = loader.get_tensor("model.loop_seam.entry_norm.weight");
        seam_lut            = loader.get_tensor("model.loop_seam.lut");
        state_update_proj_w = loader.get_tensor("model.state_update.proj.weight");
        state_update_proj_b = loader.get_tensor("model.state_update.proj.bias");
        base_alpha_raw      = loader.get_tensor("model.state_update.base_alpha_raw");

        if (lm_head_w.entry->dtype == DType::RHT128_LM5_G128 ||
            lm_head_w.entry->dtype == DType::AFFINE6_G64_T_INLINE ||
            state_update_proj_w.entry->dtype == DType::RHT128_LM5_G128 ||
            state_update_proj_w.entry->dtype == DType::AFFINE6_G64_T_INLINE) {
            throw std::runtime_error(
                "Dory2Engine::load: lm_head.weight and state_update.proj.weight cannot use RHT128_LM5_G128 or AFFINE6_G64_T_INLINE");
        }

        if (seam_lut.entry->shape != std::vector<int64_t>{10, 4, int64_t(kDoryHiddenSize)}) {
            throw std::runtime_error("Dory2Engine::load: model.loop_seam.lut shape mismatch");
        }

        layers.clear();
        layers.resize(kDoryNumLayers);

        uint32_t in_gdp = 0, in_gqa = 0;
        uint32_t rec_gdp = 0, rec_gqa = 0;
        uint32_t out_gdp = 0, out_gqa = 0;
        has_rht_lm5_weights = false;
        has_inline_mlp_down = false;

        auto check_dory_linear_weight = [&](const LoadedTensor& t) {
            if (t.entry == nullptr) return;
            if (t.entry->dtype == DType::RHT128_LM5_G128) {
                if (t.entry->rht_seed == 0u) {
                    throw std::runtime_error(
                        "Dory2Engine::load: RHT128_LM5_G128 tensor missing non-zero rht_seed: " + t.entry->name);
                }
                has_rht_lm5_weights = true;
            } else if (t.entry->dtype == DType::AFFINE6_G64_T_INLINE) {
                if (t.entry->sb_bytes != 0u) {
                    throw std::runtime_error(
                        "Dory2Engine::load: AFFINE6_G64_T_INLINE tensor must have sb_bytes == 0: " + t.entry->name);
                }
            }
        };

        for (uint32_t l = 0; l < kDoryNumLayers; ++l) {
            auto& lw = layers[l];
            const std::string p = "model.layers." + std::to_string(l) + ".";
            const std::string& lt = dory_cfg.layer_types[l];
            const bool is_in = (l < kDoryInputLayers);
            const bool is_rec = (l >= kDoryInputLayers && l < kDoryInputLayers + kDoryRecurrentLayers);
            const bool is_out = (l >= kDoryInputLayers + kDoryRecurrentLayers);

            lw.has_cond = (is_rec || is_out);
            lw.is_output_block = is_out;
            lw.norm_w = loader.get_tensor(p + "norm.weight");

            if (lt == "linear_attention") {
                lw.kind = DoryLayerKind::Gdp;
                if (is_in) lw.local_gdp_idx = in_gdp++;
                else if (is_rec) lw.local_gdp_idx = rec_gdp++;
                else lw.local_gdp_idx = out_gdp++;

                if (m.find(p + "mixer.vkqz_proj.weight") != nullptr) {
                    lw.gdp_split_v_kqz = false;
                    lw.gdp_vkqz_w = loader.get_tensor(p + "mixer.vkqz_proj.weight");
                    check_dory_linear_weight(lw.gdp_vkqz_w);
                } else {
                    lw.gdp_split_v_kqz = true;
                    lw.gdp_v_w = loader.get_tensor(p + "mixer.v_proj.weight");
                    lw.gdp_kqz_w = loader.get_tensor(p + "mixer.kqz_proj.weight");
                    check_dory_linear_weight(lw.gdp_v_w);
                    check_dory_linear_weight(lw.gdp_kqz_w);
                }
                lw.gdp_ab_w    = loader.get_tensor(p + "mixer.ab_proj.weight");
                if (lw.gdp_ab_w.entry->dtype == DType::RHT128_LM5_G128 ||
                    lw.gdp_ab_w.entry->dtype == DType::AFFINE6_G64_T_INLINE) {
                    throw std::runtime_error(
                        "Dory2Engine::load: unsupported dtype on mixer.ab_proj.weight: " + lw.gdp_ab_w.entry->name);
                }
                lw.gdp_conv_w  = loader.get_tensor(p + "mixer.conv1d.weight");
                lw.gdp_a_log   = loader.get_tensor(p + "mixer.A_log");
                lw.gdp_dt_bias = loader.get_tensor(p + "mixer.dt_bias");
                lw.gdp_norm_w  = loader.get_tensor(p + "mixer.norm.weight");
                lw.gdp_out_w   = loader.get_tensor(p + "mixer.out_proj.weight");
                check_dory_linear_weight(lw.gdp_out_w);
            } else if (lt == "full_attention") {
                lw.kind = DoryLayerKind::Gqa;
                if (is_in) lw.local_gqa_idx = in_gqa++;
                else if (is_rec) lw.local_gqa_idx = rec_gqa++;
                else lw.local_gqa_idx = out_gqa++;

                lw.gqa_qkv_w = loader.get_tensor(p + "mixer.qkv_proj.weight");
                lw.gqa_o_w   = loader.get_tensor(p + "mixer.o_proj.weight");
                check_dory_linear_weight(lw.gqa_qkv_w);
                check_dory_linear_weight(lw.gqa_o_w);
            } else if (lt == "mlp") {
                lw.kind = DoryLayerKind::Mlp;
                lw.mlp_up_w   = loader.get_tensor(p + "mixer.up_proj.weight");
                lw.mlp_down_w = loader.get_tensor(p + "mixer.down_proj.weight");
                check_dory_linear_weight(lw.mlp_up_w);
                check_dory_linear_weight(lw.mlp_down_w);
                if (lw.mlp_down_w.entry->dtype == DType::AFFINE6_G64_T_INLINE) {
                    lw.mlp_down_is_inline_t = true;
                    has_inline_mlp_down = true;
                }
            } else {
                throw std::runtime_error("Dory2Engine::load: unknown layer_type '" + lt + "' at layer " + std::to_string(l));
            }

            if (lw.has_cond) {
                lw.cond_lut       = loader.get_tensor(p + "loop_cond.lut");
                lw.agate_lut      = loader.get_tensor(p + "loop_cond.agate_lut");
                lw.adapter_down_w = loader.get_tensor(p + "loop_conditioning.down_proj.weight");
                lw.adapter_up_w   = loader.get_tensor(p + "loop_conditioning.up_proj.weight");
                check_dory_linear_weight(lw.adapter_down_w);
                check_dory_linear_weight(lw.adapter_up_w);

                const int64_t exp_slots = is_out ? 4 : 10;
                if (lw.cond_lut.entry->shape != std::vector<int64_t>{exp_slots, 3, int64_t(kDoryHiddenSize)} ||
                    lw.agate_lut.entry->shape != std::vector<int64_t>{exp_slots, int64_t(kDoryAdapterRank)}) {
                    throw std::runtime_error("Dory2Engine::load: loop LUT shape mismatch at layer " + std::to_string(l));
                }
            }
        }

        if (in_gdp != kDoryInputGdpCount || rec_gdp != kDoryRecGdpCount || out_gdp != kDoryOutputGdpCount ||
            in_gqa != kDoryInputGqaCount || rec_gqa != kDoryRecGqaCount || out_gqa != kDoryOutputGqaCount) {
            throw std::runtime_error("Dory2Engine::load: unexpected GDP/GQA layer count distribution");
        }
    }

    void allocate_kv_pool() {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx->mtl_device_raw();
        const uint32_t new_planes = (cfg.kv_mode == Dory2KvMode::PerLoop)
                            ? (kDoryInputGqaCount + kDoryRecGqaCount * cfg.max_loops + kDoryOutputGqaCount)
                            : (kDoryInputGqaCount + kDoryRecGqaCount + kDoryOutputGqaCount);
        const uint64_t new_page_bytes = dory_kv_page_bytes(new_planes, cfg.kv_quant);
        uint64_t total_bytes = 0;
        if (__builtin_mul_overflow(uint64_t(kv_pool_pages), new_page_bytes, &total_bytes)) {
            throw std::runtime_error("Dory2Engine::allocate_kv_pool: integer overflow sizing KV pool");
        }
        id<MTLBuffer> new_pool = alloc_private(dev, total_bytes);
        num_kv_planes = new_planes;
        kv_page_bytes = new_page_bytes;
        kv_pool_buf = new_pool;
    }

    void ensure_burst_ring_buffers() {
        if (burst_ring_s_buf != nil && burst_ring_conv_buf != nil) return;
        id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx->mtl_device_raw();
        const uint64_t ring_entries = uint64_t(kDoryEosBurstCap - 1u);
        const uint64_t s_bytes = ring_entries * uint64_t(num_gdp_slots) * kDoryGdpStateBytes;
        const uint64_t c_bytes = ring_entries * uint64_t(num_gdp_slots) * kDoryGdpConvStateBytes;
        id<MTLBuffer> ns = alloc_shared(dev, s_bytes);
        id<MTLBuffer> nc = alloc_shared(dev, c_bytes);
        burst_ring_s_buf = ns;
        burst_ring_conv_buf = nc;
    }

    void ensure_debug_gdp_m_out_buf() {
        if (debug_gdp_m_out_buf != nil) return;
        id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx->mtl_device_raw();
        debug_gdp_m_out_buf = alloc_private(
            dev, 2ULL * uint64_t(max_m) * uint64_t(kDoryHiddenSize) * sizeof(float));
    }

    void ensure_sparse_mlp_down_built() {
        if (sparse_mlp_ready) return;
        id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx->mtl_device_raw();
        id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)ctx->mtl_queue_raw();

        uint32_t legacy_mlp_count = 0;
        uint32_t inline_mlp_count = 0;
        for (const auto& lw : layers) {
            if (lw.kind == DoryLayerKind::Mlp && lw.mlp_down_w.entry != nullptr &&
                lw.mlp_down_w.entry->shape.size() == 2u &&
                lw.mlp_down_w.entry->shape[0] == int64_t(kDoryHiddenSize) &&
                lw.mlp_down_w.entry->shape[1] == int64_t(kDoryMlpIntermediate)) {
                if (lw.mlp_down_is_inline_t) ++inline_mlp_count;
                else ++legacy_mlp_count;
            }
        }
        if (legacy_mlp_count == 0u && inline_mlp_count == 0u) {
            sparse_mlp_ready = true;
            return;
        }

        // Decouple sparse workspace from down_t_bf16_buf:
        // AFFINE6_G64_T_INLINE (Dory5b6b) NEVER allocates the 1.617 GiB down_t_bf16_buf,
        // allocating ONLY the 384 KiB sp8 partial buffer + compaction scratch!
        id<MTLBuffer> next_idx = sparse_idx_buf ? sparse_idx_buf
            : alloc_private(dev, uint64_t(kDoryMlpIntermediate) * sizeof(uint32_t));
        id<MTLBuffer> next_val = sparse_val_buf ? sparse_val_buf
            : alloc_private(dev, uint64_t(kDoryMlpIntermediate) * 4ULL * sizeof(float));
        id<MTLBuffer> next_nnz = sparse_nnz_buf ? sparse_nnz_buf
            : alloc_private(dev, 256ULL);
        id<MTLBuffer> next_part = sparse_part_buf;
        if (inline_mlp_count > 0u && next_part == nil) {
            next_part = alloc_private(dev, dory_sparse_inline_partials_bytes(kDoryHiddenSize, 8u));
        }

        id<MTLBuffer> next_bf16 = down_t_bf16_buf;
        const uint64_t bf16_layer_bytes = uint64_t(kDoryMlpIntermediate) * uint64_t(kDoryHiddenSize) * sizeof(uint16_t);
        if (legacy_mlp_count > 0u && next_bf16 == nil) {
            next_bf16 = alloc_private(dev, uint64_t(legacy_mlp_count) * bf16_layer_bytes);
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                uint32_t m_idx = 0;
                for (auto& lw : layers) {
                    if (lw.kind != DoryLayerKind::Mlp || lw.mlp_down_is_inline_t) continue;
                    const uint64_t bf16_off = uint64_t(m_idx) * bf16_layer_bytes;
                    kd->encode_build_down_t_bf16(
                        enc, lw.mlp_down_w,
                        DoryBufferSlice::from(next_bf16, bf16_off)
                    );
                    ++m_idx;
                }
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) {
                    throw std::runtime_error("Dory2Engine: GPU lossless BF16 transpose build for sparse MLP down_proj failed");
                }
            }
        }

        // Commit atomically ONLY after GPU build (if any) succeeded
        uint32_t m_idx = 0;
        for (auto& lw : layers) {
            if (lw.kind != DoryLayerKind::Mlp || lw.mlp_down_is_inline_t) continue;
            lw.has_down_t = true;
            lw.down_t_bf16_offset = uint64_t(m_idx) * bf16_layer_bytes;
            ++m_idx;
        }
        down_t_bf16_buf = next_bf16;
        sparse_idx_buf = next_idx;
        sparse_val_buf = next_val;
        sparse_nnz_buf = next_nnz;
        sparse_part_buf = next_part;
        sparse_mlp_ready = true;
    }

    void ensure_int8_prefill_scratch() {
        if (act_i8_buf != nil && act_sa_buf != nil && act_suma_buf != nil) return;
        id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx->mtl_device_raw();
        const uint64_t k_max = uint64_t(kDoryMlpIntermediate);
        const uint64_t g_max = k_max >> 6u;
        if (act_i8_buf == nil)   act_i8_buf   = alloc_private(dev, uint64_t(max_m) * k_max);
        if (act_sa_buf == nil)   act_sa_buf   = alloc_private(dev, uint64_t(max_m) * g_max * sizeof(float));
        if (act_suma_buf == nil) act_suma_buf = alloc_private(dev, uint64_t(max_m) * g_max * sizeof(int32_t));
    }

    void ensure_prefill_bf16_w_scratch() {
        if (prefill_w_scratch_buf != nil) return;
        id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx->mtl_device_raw();
        prefill_w_scratch_buf = alloc_private(
            dev, uint64_t(kDoryGdpVkqzDim) * uint64_t(kDoryHiddenSize) * sizeof(uint16_t));
    }

    void ensure_inline_sk_part_scratch() {
        if (inline_sk_part_buf != nil) return;
        id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx->mtl_device_raw();
        inline_sk_part_buf = alloc_private(
            dev, 8ULL * 128ULL * uint64_t(kDoryHiddenSize) * sizeof(float));
    }

    uint64_t draft_ring_s_off(uint32_t slot_id, uint32_t s) const noexcept {
        const uint64_t ds_stride = uint64_t(kDoryDraftGdpSlots) * kDoryGdpStateBytes;
        return (uint64_t(slot_id) * uint64_t(kDoryMaxDraftK) + uint64_t(s)) * ds_stride;
    }

    uint64_t draft_ring_conv_off(uint32_t slot_id, uint32_t s) const noexcept {
        const uint64_t dc_stride = uint64_t(kDoryDraftGdpSlots) * kDoryGdpConvStateBytes;
        return (uint64_t(slot_id) * uint64_t(kDoryMaxDraftK) + uint64_t(s)) * dc_stride;
    }

    uint64_t target_ring_s_off(uint32_t slot_id, uint32_t r) const noexcept {
        const uint64_t ts_stride = uint64_t(num_gdp_slots) * kDoryGdpStateBytes;
        return (uint64_t(slot_id) * uint64_t(kDoryMaxDraftK + 2u) + uint64_t(r)) * ts_stride;
    }

    uint64_t target_ring_conv_off(uint32_t slot_id, uint32_t r) const noexcept {
        const uint64_t tc_stride = uint64_t(num_gdp_slots) * kDoryGdpConvStateBytes;
        return (uint64_t(slot_id) * uint64_t(kDoryMaxDraftK + 2u) + uint64_t(r)) * tc_stride;
    }

    void sync_slot_draft_page_table_to_gpu(uint32_t slot_id) {
        if (draft_page_table_buf == nil) return;
        auto* dst = static_cast<int32_t*>(draft_page_table_buf.contents) +
                    size_t(slot_id) * size_t(kv_pages_per_slot);
        const auto& pt = slots[slot_id].draft_page_table;
        const size_t n = std::min(pt.size(), size_t(kv_pages_per_slot));
        for (size_t i = 0; i < n; ++i) {
            dst[i] = static_cast<int32_t>(pt[i]);
        }
        for (size_t i = n; i < size_t(kv_pages_per_slot); ++i) {
            dst[i] = -1;
        }
    }

    void ensure_draft_buffers() {
        if (draft_kv_pool_buf != nil && draft_page_table_buf != nil &&
            draft_gdp_s_buf != nil && target_verify_ring_s_buf != nil) {
            return;
        }
        id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx->mtl_device_raw();
        const uint64_t d_page_bytes = dory_kv_page_bytes(kDoryDraftKvPlanes, cfg.kv_quant);
        const uint64_t d_slots_total = uint64_t(cfg.max_slots) * uint64_t(kDoryDraftGdpSlots);
        const uint64_t v_rings = uint64_t(kDoryMaxDraftK + 2u);

        uint64_t d_kv_bytes = 0;
        uint64_t dpt_elems = 0, dpt_bytes = 0;
        uint64_t dr_slots = 0, dr_s_bytes = 0, dr_c_bytes = 0;
        uint64_t tv_slots = 0, tv_s_bytes = 0, tv_c_bytes = 0;
        if (__builtin_mul_overflow(uint64_t(draft_kv_pool_pages), d_page_bytes, &d_kv_bytes) ||
            __builtin_mul_overflow(uint64_t(cfg.max_slots), uint64_t(kv_pages_per_slot), &dpt_elems) ||
            __builtin_mul_overflow(dpt_elems, uint64_t(sizeof(int32_t)), &dpt_bytes) ||
            __builtin_mul_overflow(uint64_t(cfg.max_slots) * uint64_t(kDoryMaxDraftK), uint64_t(kDoryDraftGdpSlots), &dr_slots) ||
            __builtin_mul_overflow(dr_slots, kDoryGdpStateBytes, &dr_s_bytes) ||
            __builtin_mul_overflow(dr_slots, kDoryGdpConvStateBytes, &dr_c_bytes) ||
            __builtin_mul_overflow(uint64_t(cfg.max_slots) * v_rings, uint64_t(num_gdp_slots), &tv_slots) ||
            __builtin_mul_overflow(tv_slots, kDoryGdpStateBytes, &tv_s_bytes) ||
            __builtin_mul_overflow(tv_slots, kDoryGdpConvStateBytes, &tv_c_bytes)) {
            throw std::runtime_error("Dory2Engine::ensure_draft_buffers: integer overflow sizing draft buffers");
        }

        // Atomic staging before mutating Impl members
        id<MTLBuffer> n_dkv   = alloc_private(dev, d_kv_bytes);
        id<MTLBuffer> n_dpt   = alloc_shared(dev, dpt_bytes);
        id<MTLBuffer> n_ds    = alloc_shared(dev, d_slots_total * kDoryGdpStateBytes);
        id<MTLBuffer> n_dc0   = alloc_shared(dev, d_slots_total * kDoryGdpConvStateBytes);
        id<MTLBuffer> n_dc1   = alloc_shared(dev, d_slots_total * kDoryGdpConvStateBytes);
        id<MTLBuffer> n_drs   = alloc_shared(dev, dr_s_bytes);
        id<MTLBuffer> n_drc   = alloc_shared(dev, dr_c_bytes);
        id<MTLBuffer> n_tvs   = alloc_shared(dev, tv_s_bytes);
        id<MTLBuffer> n_tvc   = alloc_shared(dev, tv_c_bytes);
        id<MTLBuffer> n_zero  = alloc_shared(dev, 256ULL);
        id<MTLBuffer> n_stok  = alloc_shared(dev, 256ULL);
        id<MTLBuffer> n_spos  = alloc_shared(dev, 256ULL);
        id<MTLBuffer> n_d0tok = alloc_shared(dev, 256ULL);
        id<MTLBuffer> n_d0pos = alloc_shared(dev, 256ULL);

        auto* dpt_ptr = static_cast<int32_t*>(n_dpt.contents);
        std::fill(dpt_ptr, dpt_ptr + static_cast<size_t>(dpt_elems), int32_t(-1));
        std::memset(n_ds.contents, 0, static_cast<size_t>(d_slots_total * kDoryGdpStateBytes));
        std::memset(n_dc0.contents, 0, static_cast<size_t>(d_slots_total * kDoryGdpConvStateBytes));
        std::memset(n_dc1.contents, 0, static_cast<size_t>(d_slots_total * kDoryGdpConvStateBytes));
        std::memset(n_zero.contents, 0, 256u);

        draft_kv_pool_buf = n_dkv;
        draft_page_table_buf = n_dpt;
        draft_gdp_s_buf = n_ds;
        draft_gdp_conv_buf[0] = n_dc0;
        draft_gdp_conv_buf[1] = n_dc1;
        draft_ring_s_buf = n_drs;
        draft_ring_conv_buf = n_drc;
        target_verify_ring_s_buf = n_tvs;
        target_verify_ring_conv_buf = n_tvc;
        verify_cur_ring_zero_buf = n_zero;
        spec_tok_buf = n_stok;
        spec_pos_buf = n_spos;
        spec_d0_tok_buf = n_d0tok;
        spec_d0_pos_buf = n_d0pos;

        if (draft_page_epochs.size() != draft_kv_pool_pages) {
            draft_page_epochs.assign(draft_kv_pool_pages, 1ULL);
        }
        if (draft_page_pos_write_seq.size() != draft_kv_pool_pages) {
            draft_page_pos_write_seq.assign(draft_kv_pool_pages, std::array<uint64_t, kDoryKvPageTokens>{});
        }
        for (uint32_t s = 0; s < cfg.max_slots; ++s) {
            if (slots[s].has_private_draft_page_table) {
                sync_slot_draft_page_table_to_gpu(s);
            }
        }
    }

    static bool weight_supports_int8_nax(const LoadedTensor& w) noexcept {
        if (w.entry == nullptr) return false;
        const DType dt = w.entry->dtype;
        // P1.5: RHT128_LM5_G128 and AFFINE6_G64_T_INLINE must NEVER enter INT8 NAX!
        return dt == DType::AFFINE8_G64 || dt == DType::AFFINE6_G64;
    }

    static bool weight_supports_bf16_dynamic_nax(const LoadedTensor& w) noexcept {
        if (w.entry == nullptr) return false;
        const DType dt = w.entry->dtype;
        return dt == DType::AFFINE8_G64 || dt == DType::AFFINE6_G64 ||
               dt == DType::RHT128_LM5_G128 || dt == DType::AFFINE6_G64_T_INLINE;
    }

    static bool weight_is_rht_lm5(const LoadedTensor& w) noexcept {
        return (w.entry != nullptr) && (w.entry->dtype == DType::RHT128_LM5_G128);
    }

    void allocate_buffers() {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx->mtl_device_raw();

        num_gdp_slots = kDoryInputGdpCount + kDoryRecGdpCount * cfg.max_loops + kDoryOutputGdpCount;
        kv_pages_per_slot = (cfg.max_seq + kDoryKvPageTokens - 1u) / kDoryKvPageTokens;
        kv_pool_pages = (cfg.kv_pool_pages > 0u)
                            ? cfg.kv_pool_pages
                            : (cfg.max_slots * kv_pages_per_slot);
        draft_kv_pool_pages = (cfg.draft_kv_pool_pages > 0u)
                                  ? cfg.draft_kv_pool_pages
                                  : kv_pool_pages;
        require_private_draft_page_table = (cfg.draft_kv_pool_pages > 0u);
        max_m = std::clamp(cfg.prefill_chunk, 16u, 4096u);

        allocate_kv_pool();

        page_table_buf = alloc_shared(
            dev, uint64_t(cfg.max_slots) * uint64_t(kv_pages_per_slot) * sizeof(int32_t));

        const uint64_t total_gdp_slots = uint64_t(cfg.max_slots) * uint64_t(num_gdp_slots);
        gdp_s_buf       = alloc_shared(dev, total_gdp_slots * kDoryGdpStateBytes);
        gdp_conv_buf[0] = alloc_shared(dev, total_gdp_slots * kDoryGdpConvStateBytes);
        gdp_conv_buf[1] = alloc_shared(dev, total_gdp_slots * kDoryGdpConvStateBytes);

        tok_ids_buf    = alloc_shared(dev, uint64_t(max_m) * sizeof(int32_t));
        pos_buf        = alloc_shared(dev, uint64_t(max_m) * sizeof(int32_t));
        slot_table_buf = alloc_shared(dev, uint64_t(cfg.max_slots) * sizeof(int32_t));
        burst_tok_buf  = alloc_shared(dev, uint64_t(kDoryMaxBurstPerCb + 1u) * kDoryBurstStrideBytes);
        burst_pos_buf  = alloc_shared(dev, uint64_t(kDoryMaxBurstPerCb) * kDoryBurstStrideBytes);

        const uint64_t h_bytes = uint64_t(max_m) * uint64_t(kDoryHiddenSize) * sizeof(uint16_t);
        h_buf           = embed_is_cpu ? alloc_shared(dev, h_bytes) : alloc_private(dev, h_bytes);
        state_buf[0]    = alloc_private(dev, h_bytes);
        state_buf[1]    = alloc_private(dev, h_bytes);
        u_loop_buf      = alloc_private(dev, h_bytes);
        x_buf           = alloc_private(dev, h_bytes);
        y0_buf          = alloc_private(dev, h_bytes);
        y_buf           = alloc_private(dev, h_bytes);
        rht_act_buf     = has_rht_lm5_weights ? alloc_private(dev, h_bytes) : nil;
        adapter_mid_buf = alloc_private(dev, uint64_t(max_m) * uint64_t(kDoryAdapterRank) * sizeof(uint16_t));
        proj_out_buf    = alloc_private(dev, h_bytes);

        mixer_big_buf      = alloc_private(dev, uint64_t(max_m) * uint64_t(kDoryGdpVkqzDim) * sizeof(uint16_t));
        ab_buf             = alloc_private(dev, uint64_t(max_m) * uint64_t(kDoryGdpAbDim) * sizeof(uint16_t));
        gdp_conv_act_buf   = alloc_private(dev, uint64_t(max_m) * uint64_t(kDoryGdpConvDim) * sizeof(uint16_t));
        gdp_m_out_f32_buf  = alloc_private(dev, uint64_t(max_m) * uint64_t(kDoryHiddenSize) * sizeof(float));
        gdp_gnorm_buf      = alloc_private(dev, h_bytes);
        gdp_wy_scratch_buf = alloc_private(dev, dory_gdp_wy_scratch_bytes(max_m));

        const uint32_t splitkv_toks = std::max<uint32_t>(16u, cfg.max_slots * 4u);
        gqa_partial_o_buf  = alloc_private(dev, dory_gqa_splitkv_partial_o_bytes(splitkv_toks, kDoryDefaultSplitKvCap));
        gqa_partial_ml_buf = alloc_private(dev, dory_gqa_splitkv_partial_ml_bytes(splitkv_toks, kDoryDefaultSplitKvCap));

        logits_buf_rows     = 1u;
        logits_buf          = alloc_shared(dev, uint64_t(kDoryVocabSize) * sizeof(float));
        argmax_id_buf       = alloc_shared(dev, uint64_t(max_m) * sizeof(int32_t));
        argmax_val_buf      = alloc_shared(dev, uint64_t(max_m) * sizeof(float));
        argmax_partials_buf = alloc_private(dev, dory_argmax_partials_bytes(8u, 128u));

        slots.resize(cfg.max_slots);
        page_overwrite_epoch.assign(kv_pool_pages, 0u);
        page_pos_write_seq.assign(kv_pool_pages, std::array<uint64_t, kDoryKvPageTokens>{});
        draft_page_epochs.assign(draft_kv_pool_pages, 1ULL);
        draft_page_pos_write_seq.assign(draft_kv_pool_pages, std::array<uint64_t, kDoryKvPageTokens>{});
        kv_page_staging_buf = nil;
        kv_page_staging_bytes = 0u;
    }

    void ensure_kv_page_staging(uint64_t bytes) const {
        if (kv_page_staging_buf != nil && kv_page_staging_bytes >= bytes) return;
        id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx->mtl_device_raw();
        id<MTLBuffer> next = alloc_shared(dev, bytes);
        kv_page_staging_buf = next;
        kv_page_staging_bytes = bytes;
    }

    bool page_used_by_other_live_slot(uint32_t phys_page, uint32_t exclude_slot) const noexcept {
        for (uint32_t o = 0; o < cfg.max_slots; ++o) {
            if (o == exclude_slot || slots[o].seq_len == 0u) continue;
            const auto& osl = slots[o];
            const uint32_t o_committed = (osl.seq_len + kDoryKvPageTokens - 1u) / kDoryKvPageTokens;
            for (uint32_t lp = 0; lp < o_committed && lp < osl.page_table.size(); ++lp) {
                if (osl.page_table[lp] == phys_page) return true;
            }
        }
        return false;
    }

    void mark_kv_positions_written(uint32_t slot_id, uint32_t start_pos, uint32_t count) {
        if (count == 0u) return;
        const auto& pt = slots[slot_id].page_table;
        const uint64_t seq = ++global_write_seq;
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t pos = start_pos + i;
            const uint32_t lp = pos / kDoryKvPageTokens;
            const uint32_t off = pos % kDoryKvPageTokens;
            if (lp < pt.size()) {
                const uint32_t phys = pt[lp];
                if (phys < kv_pool_pages) {
                    page_pos_write_seq[phys][off] = seq;
                }
            }
        }
    }

    void sync_slot_page_table_to_gpu(uint32_t slot_id) {
        auto* dst = static_cast<int32_t*>(page_table_buf.contents) +
                    size_t(slot_id) * size_t(kv_pages_per_slot);
        const auto& pt = slots[slot_id].page_table;
        const size_t n = std::min(pt.size(), size_t(kv_pages_per_slot));
        for (size_t i = 0; i < n; ++i) {
            dst[i] = static_cast<int32_t>(pt[i]);
        }
        for (size_t i = n; i < size_t(kv_pages_per_slot); ++i) {
            dst[i] = 0;
        }
    }

    void init_default_page_table(uint32_t slot_id) {
        auto& pt = slots[slot_id].page_table;
        // Strictly disjoint equal per-slot shares: slot s owns [s * share, (s + 1) * share)
        const uint32_t share = std::min(kv_pages_per_slot, kv_pool_pages / cfg.max_slots);
        const uint32_t base = slot_id * share;
        pt.resize(share);
        for (uint32_t p = 0; p < share; ++p) pt[p] = base + p;
        sync_slot_page_table_to_gpu(slot_id);
    }

    void validate_writable_pages_single(uint32_t slot_id, uint32_t write_pos, uint32_t M, const char* fn) const {
        if (M == 0u) return;
        const auto& sl = slots[slot_id];
        const uint32_t first_lp = write_pos / kDoryKvPageTokens;
        const uint32_t last_lp = (write_pos + M - 1u) / kDoryKvPageTokens;
        std::unordered_set<uint32_t> dest_pages;
        dest_pages.reserve(last_lp - first_lp + 1u);
        for (uint32_t lp = first_lp; lp <= last_lp; ++lp) {
            dest_pages.insert(sl.page_table[lp]);
        }
        for (uint32_t o = 0; o < cfg.max_slots; ++o) {
            if (o == slot_id || slots[o].seq_len == 0u) continue;
            const auto& osl = slots[o];
            const uint32_t o_last_committed = (osl.seq_len - 1u) / kDoryKvPageTokens;
            for (uint32_t lp = 0; lp <= o_last_committed && lp < osl.page_table.size(); ++lp) {
                if (dest_pages.count(osl.page_table[lp]) > 0u) {
                    throw std::invalid_argument(
                        std::string("Dory2Engine::") + fn + ": slot " + std::to_string(slot_id) +
                        " write to physical page " + std::to_string(osl.page_table[lp]) +
                        " collides with live slot " + std::to_string(o) + " KV cache");
                }
            }
        }
    }

    void validate_writable_pages_batch(std::span<const Dory2BatchSlotInput> inputs, const char* fn) const {
        std::unordered_set<uint32_t> batch_dest_pages;
        batch_dest_pages.reserve(inputs.size());
        for (const auto& inp : inputs) {
            const uint32_t sid = inp.slot_id;
            const auto& sl = slots[sid];
            const uint32_t dest_lp = sl.seq_len / kDoryKvPageTokens;
            const uint32_t dest_phys = sl.page_table[dest_lp];
            if (!batch_dest_pages.insert(dest_phys).second) {
                throw std::invalid_argument(
                    std::string("Dory2Engine::") + fn + ": multiple slots in batch concurrently writing physical page " +
                    std::to_string(dest_phys));
            }
            for (uint32_t o = 0; o < cfg.max_slots; ++o) {
                if (o == sid || slots[o].seq_len == 0u) continue;
                const auto& osl = slots[o];
                const uint32_t o_last_committed = (osl.seq_len - 1u) / kDoryKvPageTokens;
                for (uint32_t lp = 0; lp <= o_last_committed && lp < osl.page_table.size(); ++lp) {
                    if (osl.page_table[lp] == dest_phys) {
                        throw std::invalid_argument(
                            std::string("Dory2Engine::") + fn + ": slot " + std::to_string(sid) +
                            " write to physical page " + std::to_string(dest_phys) +
                            " collides with live slot " + std::to_string(o) + " KV cache");
                    }
                }
            }
        }
    }

    void validate_page_table_cross_slot(
        uint32_t slot_id,
        const std::vector<uint32_t>& pages,
        uint32_t slot_seq_len,
        const char* fn
    ) const {
        const uint32_t first_writable_lp = slot_seq_len / kDoryKvPageTokens;
        for (uint32_t o = 0; o < cfg.max_slots; ++o) {
            if (o == slot_id || slots[o].seq_len == 0u) continue;
            const auto& osl = slots[o];
            const uint32_t o_next_write_lp = osl.seq_len / kDoryKvPageTokens;
            const bool o_has_next_write = (o_next_write_lp < osl.page_table.size());
            const uint32_t o_next_write_phys = o_has_next_write ? osl.page_table[o_next_write_lp] : 0u;
            const uint32_t o_last_committed = (osl.seq_len - 1u) / kDoryKvPageTokens;

            for (size_t lp = first_writable_lp; lp < pages.size(); ++lp) {
                const uint32_t p = pages[lp];
                if (o_has_next_write && p == o_next_write_phys) {
                    throw std::invalid_argument(
                        std::string("Dory2Engine::") + fn + ": slot " + std::to_string(slot_id) +
                        " writable physical page " + std::to_string(p) +
                        " aliases live slot " + std::to_string(o) + " active write page");
                }
                if (slot_seq_len > 0u) {
                    for (uint32_t olp = 0; olp <= o_last_committed && olp < osl.page_table.size(); ++olp) {
                        if (osl.page_table[olp] == p) {
                            throw std::invalid_argument(
                                std::string("Dory2Engine::") + fn + ": slot " + std::to_string(slot_id) +
                                " writable physical page " + std::to_string(p) +
                                " aliases live slot " + std::to_string(o) + " committed KV page");
                        }
                    }
                }
            }
        }
    }

    void zero_slot_gdp(uint32_t slot_id) {
        const size_t s_slot_bytes = size_t(num_gdp_slots) * size_t(kDoryGdpStateBytes);
        const size_t c_slot_bytes = size_t(num_gdp_slots) * size_t(kDoryGdpConvStateBytes);
        std::memset(static_cast<uint8_t*>(gdp_s_buf.contents) + size_t(slot_id) * s_slot_bytes, 0, s_slot_bytes);
        std::memset(static_cast<uint8_t*>(gdp_conv_buf[0].contents) + size_t(slot_id) * c_slot_bytes, 0, c_slot_bytes);
        std::memset(static_cast<uint8_t*>(gdp_conv_buf[1].contents) + size_t(slot_id) * c_slot_bytes, 0, c_slot_bytes);
    }

    void zero_slot_draft_gdp(uint32_t slot_id) {
        if (draft_gdp_s_buf == nil) return;
        const size_t s_bytes = size_t(kDoryDraftGdpSlots) * size_t(kDoryGdpStateBytes);
        const size_t c_bytes = size_t(kDoryDraftGdpSlots) * size_t(kDoryGdpConvStateBytes);
        std::memset(static_cast<uint8_t*>(draft_gdp_s_buf.contents) + size_t(slot_id) * s_bytes, 0, s_bytes);
        std::memset(static_cast<uint8_t*>(draft_gdp_conv_buf[0].contents) + size_t(slot_id) * c_bytes, 0, c_bytes);
        std::memset(static_cast<uint8_t*>(draft_gdp_conv_buf[1].contents) + size_t(slot_id) * c_bytes, 0, c_bytes);
    }

    void mark_draft_kv_positions_written(uint32_t slot_id, uint32_t start_pos, uint32_t count) {
        if (count == 0u) return;
        const auto& sl = slots[slot_id];
        const auto& pt = sl.has_private_draft_page_table ? sl.draft_page_table : sl.page_table;
        const uint64_t seq = ++global_write_seq;
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t pos = start_pos + i;
            const uint32_t lp = pos / kDoryKvPageTokens;
            const uint32_t off = pos % kDoryKvPageTokens;
            if (lp < pt.size()) {
                const uint32_t phys = pt[lp];
                if (phys < draft_page_pos_write_seq.size()) {
                    draft_page_pos_write_seq[phys][off] = seq;
                }
            }
        }
    }

    void invalidate_draft_ring(uint32_t slot_id) noexcept {
        auto& sl = slots[slot_id];
        sl.draft_ring_valid = false;
        sl.draft_ring_slot_epoch = 0u;
        sl.draft_ring_draft_epoch = 0u;
        sl.draft_ring_write_seq = 0u;
        sl.draft_ring_base_seq = 0u;
        sl.draft_ring_start_pos = 0u;
        sl.draft_ring_gamma = 0u;
        sl.draft_ring_committed_tok = 0;
        sl.draft_ring_tokens.clear();
        sl.draft_ring_pages.clear();
        sl.draft_ring_page_epochs.clear();
        sl.draft_ring_pos_write_seqs.clear();
    }

    void invalidate_verify_ring(uint32_t slot_id) noexcept {
        auto& sl = slots[slot_id];
        sl.verify_ring_valid = false;
        sl.verify_ring_slot_epoch = 0u;
        sl.verify_ring_write_seq = 0u;
        sl.verify_ring_base_seq = 0u;
        sl.verify_ring_target_loops = 0u;
        sl.verify_ring_gamma = 0u;
        sl.verify_ring_seq_tokens.clear();
        sl.verify_ring_pages.clear();
        sl.verify_ring_page_epochs.clear();
        sl.verify_ring_pos_write_seqs.clear();
    }

    void record_draft_ring(
        uint32_t slot_id,
        uint32_t base_seq,
        uint32_t draft_start,
        uint32_t draft_count,
        uint32_t gamma,
        int32_t committed_tok,
        const int32_t* draft_toks
    ) {
        auto& sl = slots[slot_id];
        sl.draft_ring_valid = true;
        sl.draft_ring_slot_epoch = sl.slot_epoch;
        sl.draft_ring_draft_epoch = sl.draft_epoch;
        sl.draft_ring_write_seq = global_write_seq;
        sl.draft_ring_base_seq = base_seq;
        sl.draft_ring_start_pos = draft_start;
        sl.draft_ring_gamma = gamma;
        sl.draft_ring_committed_tok = committed_tok;
        sl.draft_ring_tokens.assign(draft_toks, draft_toks + gamma);

        const auto& active_pt = sl.has_private_draft_page_table ? sl.draft_page_table : sl.page_table;
        const uint32_t end_pos = base_seq + gamma;
        const uint32_t needed_pages = (end_pos + kDoryKvPageTokens - 1u) / kDoryKvPageTokens;
        sl.draft_ring_pages.resize(needed_pages);
        sl.draft_ring_page_epochs.resize(needed_pages);
        for (uint32_t lp = 0; lp < needed_pages; ++lp) {
            const uint32_t dphys = active_pt[lp];
            sl.draft_ring_pages[lp] = dphys;
            sl.draft_ring_page_epochs[lp] = sl.has_private_draft_page_table
                ? draft_page_epochs[dphys]
                : page_overwrite_epoch[dphys];
        }
        sl.draft_ring_pos_write_seqs.resize(draft_count);
        for (uint32_t k = 0; k < draft_count; ++k) {
            const uint32_t pos = draft_start + k;
            const uint32_t lp = pos / kDoryKvPageTokens;
            const uint32_t off = pos % kDoryKvPageTokens;
            const uint32_t dphys = active_pt[lp];
            sl.draft_ring_pos_write_seqs[k] = draft_page_pos_write_seq[dphys][off];
        }
    }

    void record_verify_ring(
        uint32_t slot_id,
        uint32_t base_seq,
        uint32_t target_loops,
        uint32_t gamma,
        const int32_t* seq_toks
    ) {
        auto& sl = slots[slot_id];
        sl.verify_ring_valid = true;
        sl.verify_ring_slot_epoch = sl.slot_epoch;
        sl.verify_ring_write_seq = global_write_seq;
        sl.verify_ring_base_seq = base_seq;
        sl.verify_ring_target_loops = target_loops;
        sl.verify_ring_gamma = gamma;
        sl.verify_ring_seq_tokens.assign(seq_toks, seq_toks + size_t(1u + gamma));

        const uint32_t end_pos = base_seq + 1u + gamma;
        const uint32_t needed_pages = (end_pos + kDoryKvPageTokens - 1u) / kDoryKvPageTokens;
        sl.verify_ring_pages.resize(needed_pages);
        sl.verify_ring_page_epochs.resize(needed_pages);
        for (uint32_t lp = 0; lp < needed_pages; ++lp) {
            const uint32_t phys = sl.page_table[lp];
            sl.verify_ring_pages[lp] = phys;
            sl.verify_ring_page_epochs[lp] = page_overwrite_epoch[phys];
        }
        sl.verify_ring_pos_write_seqs.resize(size_t(1u + gamma));
        for (uint32_t k = 0; k < 1u + gamma; ++k) {
            const uint32_t pos = base_seq + k;
            const uint32_t lp = pos / kDoryKvPageTokens;
            const uint32_t off = pos % kDoryKvPageTokens;
            const uint32_t phys = sl.page_table[lp];
            sl.verify_ring_pos_write_seqs[k] = page_pos_write_seq[phys][off];
        }
    }

    void clear_slot_draft_page_table_internal(uint32_t slot_id) {
        auto& sl = slots[slot_id];
        invalidate_draft_ring(slot_id);
        for (uint32_t pid : sl.draft_page_table) {
            if (pid < draft_page_epochs.size()) {
                ++draft_page_epochs[pid];
            }
        }
        sl.draft_page_table.clear();
        sl.has_private_draft_page_table = false;
        sync_slot_draft_page_table_to_gpu(slot_id);
    }

    void reset_slot_draft_internal(uint32_t slot_id) {
        auto& sl = slots[slot_id];
        invalidate_draft_ring(slot_id);
        zero_slot_draft_gdp(slot_id);
        sl.draft_seq_len = 0u;
        sl.draft_conv_cur = 0u;
        sl.draft_catchup_pending = false;
        sl.draft_catchup_tok = 0;
        ++sl.draft_epoch;
        clear_slot_draft_page_table_internal(slot_id);
    }

    void validate_draft_capacity(
        uint32_t slot_id,
        uint32_t start_pos,
        uint32_t count,
        const char* label
    ) const {
        const auto& sl = slots[slot_id];
        if (require_private_draft_page_table && !sl.has_private_draft_page_table) {
            throw std::invalid_argument(
                std::string("Dory2Engine::") + label + ": slot " + std::to_string(slot_id) +
                " requires private draft_page_table when draft_kv_pool_pages > 0 (target fallback forbidden)");
        }
        const uint64_t end_pos = uint64_t(start_pos) + uint64_t(count);
        if (end_pos > uint64_t(cfg.max_seq)) {
            throw std::invalid_argument(
                std::string("Dory2Engine::") + label + ": slot " + std::to_string(slot_id) +
                " draft range [" + std::to_string(start_pos) + ", " + std::to_string(end_pos) +
                ") exceeds max_seq=" + std::to_string(cfg.max_seq));
        }
        if (count == 0u) return;
        const std::vector<uint32_t>& active_draft_pages =
            sl.has_private_draft_page_table ? sl.draft_page_table : sl.page_table;
        const uint64_t mapped_cap = uint64_t(active_draft_pages.size()) * uint64_t(kDoryKvPageTokens);
        if (end_pos > mapped_cap) {
            throw std::invalid_argument(
                std::string("Dory2Engine::") + label + ": slot " + std::to_string(slot_id) +
                " draft range [" + std::to_string(start_pos) + ", " + std::to_string(end_pos) +
                ") exceeds mapped draft KV capacity " + std::to_string(mapped_cap));
        }
        const uint32_t first_lp = start_pos / kDoryKvPageTokens;
        const uint32_t last_lp = static_cast<uint32_t>((end_pos - 1ULL) / uint64_t(kDoryKvPageTokens));
        for (uint32_t lp = first_lp; lp <= last_lp; ++lp) {
            const uint32_t pid = active_draft_pages[lp];
            if (pid >= draft_kv_pool_pages) {
                throw std::invalid_argument(
                    std::string("Dory2Engine::") + label + ": slot " + std::to_string(slot_id) +
                    " draft logical page " + std::to_string(lp) + " maps to OOB page " +
                    std::to_string(pid) + " >= draft_kv_pool_pages=" + std::to_string(draft_kv_pool_pages));
            }
        }
    }

    void reset_slot_internal(uint32_t slot_id, bool reset_page_table = false) {
        auto& sl = slots[slot_id];
        const uint32_t prev_committed = (sl.seq_len + kDoryKvPageTokens - 1u) / kDoryKvPageTokens;
        for (uint32_t lp = 0; lp < prev_committed && lp < sl.page_table.size(); ++lp) {
            const uint32_t phys = sl.page_table[lp];
            if (phys < kv_pool_pages && !page_used_by_other_live_slot(phys, slot_id)) {
                ++page_overwrite_epoch[phys];
            }
        }
        sl.seq_len = 0u;
        sl.active_num_loops = 0u;
        sl.conv_cur = 0u;
        ++sl.slot_epoch;
        invalidate_verify_ring(slot_id);
        zero_slot_gdp(slot_id);
        reset_slot_draft_internal(slot_id);
        if (reset_page_table) {
            init_default_page_table(slot_id);
        }
    }

    void require_slot_capacity(uint32_t slot_id, uint32_t additional, const char* fn) const {
        const auto& sl = slots[slot_id];
        const uint64_t end = uint64_t(sl.seq_len) + uint64_t(additional);
        if (end > uint64_t(cfg.max_seq)) {
            throw std::runtime_error(
                std::string("Dory2Engine::") + fn + ": slot " + std::to_string(slot_id) +
                " seq_len=" + std::to_string(end) + " exceeds max_seq=" + std::to_string(cfg.max_seq)
            );
        }
        const uint64_t mapped_cap = uint64_t(sl.page_table.size()) * uint64_t(kDoryKvPageTokens);
        if (end > mapped_cap) {
            throw std::runtime_error(
                std::string("Dory2Engine::") + fn + ": slot " + std::to_string(slot_id) +
                " requires " + std::to_string(end) + " tokens, only " + std::to_string(mapped_cap) +
                " mapped in page_table"
            );
        }
    }

    void ensure_logits_capacity(uint32_t rows) {
        if (rows <= logits_buf_rows) return;
        id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx->mtl_device_raw();
        logits_buf = alloc_shared(dev, uint64_t(rows) * uint64_t(kDoryVocabSize) * sizeof(float));
        logits_buf_rows = rows;
    }

    void fill_cpu_embed_rows(const int32_t* token_ids, uint32_t M) {
        const size_t row_bytes = size_t(kDoryHiddenSize) * sizeof(uint16_t);
        auto* dst = static_cast<uint8_t*>(h_buf.contents);
        for (uint32_t m = 0; m < M; ++m) {
            const int32_t raw = token_ids[m];
            const uint32_t tok = (raw >= 0 && uint32_t(raw) < kDoryVocabSize) ? uint32_t(raw) : 0u;
            std::memcpy(dst + size_t(m) * row_bytes,
                        embed_w.data_cpu + size_t(tok) * row_bytes,
                        row_bytes);
        }
    }

    // Record an intermediate tensor via GPU blit inside the same command buffer (parity mode only!)
    void record_parity_tensor(
        __strong id<MTLComputeCommandEncoder>& enc,
        id<MTLCommandBuffer> cb,
        ParityCaptureState* cap,
        const std::string& tag,
        DoryBufferSlice src,
        uint32_t rows,
        uint32_t cols,
        bool is_f32 = false
    ) {
        if (cap == nullptr) return;
        id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx->mtl_device_raw();
        const uint64_t elem_sz = is_f32 ? sizeof(float) : sizeof(uint16_t);
        const uint64_t nbytes = uint64_t(rows) * uint64_t(cols) * elem_sz;
        id<MTLBuffer> dst = alloc_shared(dev, nbytes);

        [enc endEncoding];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit copyFromBuffer:(__bridge id<MTLBuffer>)src.buf
                sourceOffset:static_cast<NSUInteger>(src.offset)
                    toBuffer:dst
           destinationOffset:0
                        size:static_cast<NSUInteger>(nbytes)];
        [blit endEncoding];

        enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        cap->entries.push_back(ParityCaptureEntry{tag, rows, cols, is_f32, dst});
    }

    // Emit captured parity buffers to hooks callback after GPU command buffer completes.
    void flush_parity_captures(const ParityCaptureState& cap) const {
        if (cap.hooks == nullptr || !cap.hooks->on_tensor) return;

        // Precompute alpha = softplus(base_alpha_raw) in FP32 for exact post_state_update synthesis
        std::vector<float> alpha_f32(kDoryHiddenSize);
        const auto* base_alpha_bf16 = reinterpret_cast<const bf16_t*>(base_alpha_raw.data_cpu);
        for (uint32_t d = 0; d < kDoryHiddenSize; ++d) {
            alpha_f32[d] = softplus_f32(bf16_to_float(base_alpha_bf16[d]));
        }

        std::unordered_map<std::string, std::vector<float>> saved_bf16_f32;
        std::vector<float> scratch;

        for (const auto& e : cap.entries) {
            const size_t n = size_t(e.rows) * size_t(e.cols);
            const float* out_ptr = nullptr;
            if (e.is_f32) {
                out_ptr = static_cast<const float*>(e.buf.contents);
            } else {
                scratch.resize(n);
                const auto* src = static_cast<const bf16_t*>(e.buf.contents);
                for (size_t i = 0; i < n; ++i) scratch[i] = bf16_to_float(src[i]);
                out_ptr = scratch.data();
            }

            // Cache inputs needed to synthesize loop.{t}.post_state_update exactly
            if (e.tag == "h_in" ||
                e.tag.ends_with(".post_seam_exit") ||
                (e.tag.starts_with("layer.37.loop.") && e.tag.ends_with(".post_layer")) ||
                e.tag.ends_with(".post_su_proj")) {
                saved_bf16_f32[e.tag].assign(out_ptr, out_ptr + n);
            }

            // Emit post_state_update right before post_seam_exit
            if (e.tag.starts_with("loop.") && e.tag.ends_with(".post_seam_exit")) {
                const std::string t_str = e.tag.substr(5, e.tag.find('.', 5) - 5);
                const uint32_t t = static_cast<uint32_t>(std::stoul(t_str));
                const std::string s_in_tag = (t == 0u) ? "h_in" : ("loop." + std::to_string(t - 1u) + ".post_seam_exit");
                const std::string x_tag = "layer.37.loop." + t_str + ".post_layer";
                const std::string su_tag = "loop." + t_str + ".post_su_proj";
                auto it_s = saved_bf16_f32.find(s_in_tag);
                auto it_x = saved_bf16_f32.find(x_tag);
                auto it_p = saved_bf16_f32.find(su_tag);
                if (it_s != saved_bf16_f32.end() && it_x != saved_bf16_f32.end() && it_p != saved_bf16_f32.end()) {
                    std::vector<float> s_tilde(n);
                    const auto& s_in = it_s->second;
                    const auto& x_v = it_x->second;
                    const auto& p_v = it_p->second;
                    for (uint32_t r = 0; r < e.rows; ++r) {
                        for (uint32_t d = 0; d < e.cols; ++d) {
                            const size_t idx = size_t(r) * size_t(e.cols) + size_t(d);
                            const float beta = bf16_to_float(float_to_bf16_rne(sigmoid_f32(p_v[idx]) * alpha_f32[d]));
                            const float diff = bf16_to_float(float_to_bf16_rne(x_v[idx] - s_in[idx]));
                            const float prod = bf16_to_float(float_to_bf16_rne(beta * diff));
                            s_tilde[idx] = bf16_to_float(float_to_bf16_rne(s_in[idx] + prod));
                        }
                    }
                    cap.hooks->on_tensor("loop." + t_str + ".post_state_update", s_tilde.data(), e.rows, e.cols);
                }
            }

            // Skip internal-only helper tag post_su_proj unless user wanted internals
            if (e.tag.ends_with(".post_su_proj") && !cap.hooks->capture_layer_internals) {
                continue;
            }
            cap.hooks->on_tensor(e.tag, out_ptr, e.rows, e.cols);
        }
    }

    void encode_linear_fast(id<MTLComputeCommandEncoder> enc, const DoryLinearDesc& d) const {
        kd->encode_linear_impl((__bridge void*)enc, d, /*validate=*/false);
    }
    void encode_gdp_fast(id<MTLComputeCommandEncoder> enc, const DoryGdpDesc& d) const {
        kd->encode_gdp_impl((__bridge void*)enc, d, /*validate=*/false);
    }
    void encode_kv_write_fast(id<MTLComputeCommandEncoder> enc, const DoryKvPoolDesc& kv,
                              DoryBufferSlice k_in, DoryBufferSlice v_in, uint32_t in_stride,
                              DoryBufferSlice pos_table, DoryBufferSlice slot_table,
                              uint32_t M, uint32_t fixed_slot_id) const {
        kd->encode_kv_write_impl((__bridge void*)enc, kv, k_in, v_in, in_stride, pos_table,
                                 slot_table, M, fixed_slot_id, /*validate=*/false);
    }
    void encode_gqa_fast(id<MTLComputeCommandEncoder> enc, const DoryGqaDesc& d) const {
        kd->encode_gqa_impl((__bridge void*)enc, d, /*validate=*/false);
    }
    void encode_compact_relu2_fast(id<MTLComputeCommandEncoder> enc, DoryBufferSlice h_bf16,
                                   DoryBufferSlice active_idx, DoryBufferSlice active_val,
                                   DoryBufferSlice nnz_out, uint32_t M, uint32_t K) const {
        kd->encode_compact_relu2_nonzero_impl((__bridge void*)enc, h_bf16, active_idx, active_val,
                                              nnz_out, M, K, /*validate=*/false);
    }
    void encode_mlp_down_sparse_fast(id<MTLComputeCommandEncoder> enc, const DorySparseDownDesc& d) const {
        kd->encode_mlp_down_sparse_bf16_impl((__bridge void*)enc, d, /*validate=*/false);
    }
    void encode_mlp_down_sparse_a6_inline_fast(id<MTLComputeCommandEncoder> enc,
                                               const DorySparseDownInlineDesc& d) const {
        kd->encode_mlp_down_sparse_a6_inline_impl((__bridge void*)enc, d, /*validate=*/false);
    }
    void encode_linear_a6_inline_nax_sk_fast(id<MTLComputeCommandEncoder> enc,
                                             const DoryLinearDesc& d,
                                             DoryBufferSlice partials_f32,
                                             uint32_t num_splits) const {
        kd->encode_linear_a6_inline_nax_sk_impl((__bridge void*)enc, d, partials_f32, num_splits, /*validate=*/false);
    }
    void encode_rht128_fast(id<MTLComputeCommandEncoder> enc, DoryBufferSlice x,
                            DoryBufferSlice y, uint32_t M, uint32_t K, uint32_t seed) const {
        DoryRht128Desc rd{x, y, M, K, seed};
        kd->encode_rht128_impl((__bridge void*)enc, rd, /*validate=*/false);
    }
    void encode_adapter_up_resadd_rht128_lm5_m1_fast(
        id<MTLComputeCommandEncoder> enc,
        DoryBufferSlice ad_mid,
        const LoadedTensor& adapter_up_w,
        DoryBufferSlice y0_in,
        DoryBufferSlice y_unrot_out,
        DoryBufferSlice y_rot_out,
        uint32_t mixer_in_rht_seed
    ) const {
        kd->encode_adapter_up_resadd_rht128_lm5_m1_impl(
            (__bridge void*)enc, ad_mid, adapter_up_w, y0_in, y_unrot_out, y_rot_out,
            mixer_in_rht_seed, /*validate=*/false);
    }
    void encode_quantize_act_i8_fast(id<MTLComputeCommandEncoder> enc, DoryBufferSlice x_bf16,
                                     uint32_t M, uint32_t K) const {
        kd->encode_quantize_act_i8_g64_impl(
            (__bridge void*)enc, x_bf16,
            DoryBufferSlice::from(act_i8_buf, 0),
            DoryBufferSlice::from(act_sa_buf, 0),
            DoryBufferSlice::from(act_suma_buf, 0),
            M, K, /*validate=*/false);
    }
    void encode_linear_i8_fast(id<MTLComputeCommandEncoder> enc, const DoryLinearDesc& d) const {
        DoryLinearI8Desc di{};
        di.x_i8 = DoryBufferSlice::from(act_i8_buf, 0);
        di.s_a = DoryBufferSlice::from(act_sa_buf, 0);
        di.sum_a = DoryBufferSlice::from(act_suma_buf, 0);
        di.weight = d.weight;
        di.y = d.y;
        di.epi_vec = d.epi_vec;
        di.aux_in = d.aux_in;
        di.M = d.M;
        di.out_stride = d.out_stride;
        di.col_offset = d.col_offset;
        di.out_is_f32 = d.out_is_f32;
        di.epilogue = d.epilogue;
        kd->encode_linear_i8_impl((__bridge void*)enc, di, /*validate=*/false);
    }
    // Single-matrix prefill helper: TRUE Per-Group-64 INT8 NAX (when enabled & supported)
    // OR Lossless Full-K Dynamic BF16 NAX (M >= 128, or M >= 5 for AFFINE6_G64_T_INLINE!)
    void encode_linear_prefill_opt(id<MTLComputeCommandEncoder> enc, const DoryLinearDesc& d, bool use_i8) const {
        const uint32_t K = static_cast<uint32_t>(d.weight->entry->shape[1]);
        if (use_i8 && weight_supports_int8_nax(*d.weight)) {
            encode_quantize_act_i8_fast(enc, d.x, d.M, K);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            encode_linear_i8_fast(enc, d);
        } else {
            const DoryBufferSlice wbf = DoryBufferSlice::from(prefill_w_scratch_buf, 0);
            kd->encode_dequant_to_bf16(enc, *d.weight, wbf);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            kd->encode_linear_bf16_dynamic(enc, wbf, d);
        }
    }

    // Shared dispatch for a single linear projection across ALL M & ALL weight dtypes (normal & capture_internals!)
    void encode_linear_auto(
        id<MTLComputeCommandEncoder> enc,
        const DoryLinearDesc& d,
        bool use_i8_prefill,
        bool allow_dyn_bf16_prefill
    ) {
        if (use_i8_prefill && weight_supports_int8_nax(*d.weight)) {
            ensure_int8_prefill_scratch();
            encode_linear_prefill_opt(enc, d, /*use_i8=*/true);
        } else if (allow_dyn_bf16_prefill && weight_supports_bf16_dynamic_nax(*d.weight)) {
            ensure_prefill_bf16_w_scratch();
            encode_linear_prefill_opt(enc, d, /*use_i8=*/false);
        } else {
            encode_linear_fast(enc, d);
        }
    }

    // Shared dispatch for MLP down_proj across ALL M, sparse/dense, inline-A6/legacy, normal & capture_internals!
    void encode_mlp_down_dispatch(
        id<MTLComputeCommandEncoder> enc,
        const DoryLayerWeights& lw,
        DoryBufferSlice h_relu2,
        DoryBufferSlice y_out,
        uint32_t M_total,
        DoryLinearEpilogue epi,
        DoryBufferSlice epi_vec,
        DoryBufferSlice aux_in,
        bool use_i8_prefill,
        bool allow_dyn_bf16_prefill
    ) {
        if (lw.mlp_down_is_inline_t) {
            if (M_total <= 4u && cfg.enable_sparse_mlp_down) {
                const DoryBufferSlice s_idx = DoryBufferSlice::from(sparse_idx_buf, 0);
                const DoryBufferSlice s_val = DoryBufferSlice::from(sparse_val_buf, 0);
                const DoryBufferSlice s_nnz = DoryBufferSlice::from(sparse_nnz_buf, 0);
                encode_compact_relu2_fast(enc, h_relu2, s_idx, s_val, s_nnz, M_total, kDoryMlpIntermediate);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                DorySparseDownInlineDesc sd{};
                sd.active_idx = s_idx;
                sd.active_val = s_val;
                sd.nnz_buf = s_nnz;
                sd.weight = &lw.mlp_down_w;
                sd.partials_f32 = DoryBufferSlice::from(sparse_part_buf, 0);
                sd.y = y_out;
                sd.epi_vec = epi_vec;
                sd.aux_in = aux_in;
                sd.M = M_total;
                sd.out_stride = kDoryHiddenSize;
                sd.num_splits = 4u;
                sd.epilogue = epi;
                encode_mlp_down_sparse_a6_inline_fast(enc, sd);
            } else if (!allow_dyn_bf16_prefill) {
                // Dense fallback (`--sparse-mlp 0` for M=1..4) AND batched decode/short prefill (M=5..127):
                // M=5..127 uses Split-K=4 on-the-fly BF16 NAX (`dory_linear_a6_inline_nax_sk`, 0 weight scratch!)
                DoryLinearDesc ddn{};
                ddn.x = h_relu2;
                ddn.weight = &lw.mlp_down_w;
                ddn.y = y_out;
                ddn.M = M_total;
                ddn.out_stride = kDoryHiddenSize;
                ddn.epilogue = epi;
                ddn.epi_vec = epi_vec;
                ddn.aux_in = aux_in;
                if (M_total >= 5u) {
                    ensure_inline_sk_part_scratch();
                    encode_linear_a6_inline_nax_sk_fast(enc, ddn, DoryBufferSlice::from(inline_sk_part_buf, 0), 6u);
                } else {
                    encode_linear_fast(enc, ddn);
                }
            } else {
                // Large prefill (M >= 128):
                // Fused single-buffer inline-A6 dequant + 64x64 transpose -> Full-K dynamic BF16 NAX!
                ensure_prefill_bf16_w_scratch();
                const DoryBufferSlice wbf = DoryBufferSlice::from(prefill_w_scratch_buf, 0);
                kd->encode_dequant_to_bf16(enc, lw.mlp_down_w, wbf);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                DoryLinearDesc ddn{};
                ddn.x = h_relu2;
                ddn.weight = &lw.mlp_down_w;
                ddn.y = y_out;
                ddn.M = M_total;
                ddn.out_stride = kDoryHiddenSize;
                ddn.epilogue = epi;
                ddn.epi_vec = epi_vec;
                ddn.aux_in = aux_in;
                kd->encode_linear_bf16_dynamic(enc, wbf, ddn);
            }
            return;
        }

        // Legacy BF16 / AFFINE8_G64 / AFFINE6_G64 / AFFINE4_G64 MLP down_proj
        const bool use_sparse_legacy = cfg.enable_sparse_mlp_down && (M_total <= 4u) &&
                                       lw.has_down_t && (down_t_bf16_buf != nil);
        if (use_sparse_legacy) {
            const DoryBufferSlice s_idx = DoryBufferSlice::from(sparse_idx_buf, 0);
            const DoryBufferSlice s_val = DoryBufferSlice::from(sparse_val_buf, 0);
            const DoryBufferSlice s_nnz = DoryBufferSlice::from(sparse_nnz_buf, 0);
            encode_compact_relu2_fast(enc, h_relu2, s_idx, s_val, s_nnz, M_total, kDoryMlpIntermediate);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            DorySparseDownDesc sd{};
            sd.active_idx = s_idx;
            sd.active_val = s_val;
            sd.nnz_buf = s_nnz;
            sd.w_t_bf16 = DoryBufferSlice::from(down_t_bf16_buf, lw.down_t_bf16_offset);
            sd.y = y_out;
            sd.M = M_total;
            sd.N = kDoryHiddenSize;
            sd.K = kDoryMlpIntermediate;
            sd.out_stride = kDoryHiddenSize;
            sd.epilogue = epi;
            sd.epi_vec = epi_vec;
            sd.aux_in = aux_in;
            encode_mlp_down_sparse_fast(enc, sd);
        } else {
            DoryLinearDesc ddn{};
            ddn.x = h_relu2;
            ddn.weight = &lw.mlp_down_w;
            ddn.y = y_out;
            ddn.M = M_total;
            ddn.out_stride = kDoryHiddenSize;
            ddn.epilogue = epi;
            ddn.epi_vec = epi_vec;
            ddn.aux_in = aux_in;
            encode_linear_auto(enc, ddn, use_i8_prefill, allow_dyn_bf16_prefill);
        }
    }

    // Encode a single physical decoder layer (Input 0..13, Recurrent 14..37, or Output 38..51)
    void encode_decoder_layer(
        __strong id<MTLComputeCommandEncoder>& enc,
        id<MTLCommandBuffer> cb,
        uint32_t layer_idx,
        uint32_t loop_idx,
        uint32_t cond_slot,
        DoryBufferSlice x_slice,
        uint32_t M_per_slot,
        uint32_t num_slots,
        uint32_t fixed_slot_id,
        uint32_t past_len,
        uint32_t max_seq_len_batch,
        uint32_t conv_bank,
        DoryBufferSlice pos_slice,
        DoryBufferSlice slot_table_slice,
        ParityCaptureState* cap,
        bool overlap_state_update = false,
        const DoryGdpStateRouting* gdp_routing = nullptr
    ) {
        const auto& lw = layers[layer_idx];
        const uint32_t M_total = num_slots * M_per_slot;
        const bool is_cond = lw.has_cond;
        const bool capture_this = (cap != nullptr) && cap->want_layer(layer_idx);
        const bool capture_internals = capture_this && cap->hooks->capture_layer_internals;
        const uint32_t tag_loop = (layer_idx >= kDoryInputLayers && layer_idx < kDoryInputLayers + kDoryRecurrentLayers)
                                      ? loop_idx
                                      : 0u;
        const std::string lprefix = capture_this
                                        ? ("layer." + std::to_string(layer_idx) + ".loop." + std::to_string(tag_loop) + ".")
                                        : std::string{};

        const DoryBufferSlice y0_slice = DoryBufferSlice::from(y0_buf, 0);
        const DoryBufferSlice y_slice = DoryBufferSlice::from(y_buf, 0);
        const DoryBufferSlice rht_slice = has_rht_lm5_weights ? DoryBufferSlice::from(rht_act_buf, 0) : DoryBufferSlice{};
        const DoryBufferSlice ad_mid_slice = DoryBufferSlice::from(adapter_mid_buf, 0);
        const DoryBufferSlice big_slice = DoryBufferSlice::from(mixer_big_buf, 0);
        const DoryBufferSlice ab_slice = DoryBufferSlice::from(ab_buf, 0);
        const DoryBufferSlice gnorm_slice = DoryBufferSlice::from(gdp_gnorm_buf, 0);

        // Prefill path policy (P1.5):
        //   - enable_int8_prefill=true  (M >= 16):  Per-Group-64 INT8 NAX for A8/A6; safe fallback to BF16 Dynamic NAX
        //                                           for RHT128_LM5_G128 (M >= 128) & AFFINE6_G64_T_INLINE (M >= 5)!
        //   - enable_int8_prefill=false (M >= 128): Lossless Full-K Dynamic BF16 NAX for ALL quantized weights!
        const bool use_i8_prefill = cfg.enable_int8_prefill && (M_total >= 16u);
        const bool allow_dyn_bf16_prefill = (M_total >= 128u);
        if (use_i8_prefill) ensure_int8_prefill_scratch();
        if (allow_dyn_bf16_prefill) ensure_prefill_bf16_w_scratch();

        // 1. Pre-norm (+ FiLM & low-rank adapter for conditioned layers 14..51; NO SiLU in adapter!)
        //    Preserves exact unrotated y0 for y_mix = BF16(y0 + ad_out) AND unrotated y_mix for ab_proj / capture!
        bool mixer_in_rht_ready = false;
        if (!is_cond) {
            kd->encode_rmsnorm(enc, x_slice, lw.norm_w, y_slice, M_total, rms_eps);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        } else {
            const bool ad_down_lm5 = weight_is_rht_lm5(lw.adapter_down_w);
            const bool ad_down_dyn = allow_dyn_bf16_prefill &&
                                     !(use_i8_prefill && weight_supports_int8_nax(lw.adapter_down_w)) &&
                                     weight_supports_bf16_dynamic_nax(lw.adapter_down_w);

            if (ad_down_lm5) {
                // Fused 0-ULP RMSNorm+FiLM+RHT128: writes BOTH unrotated y0_slice AND rotated rht_slice!
                kd->encode_rmsnorm_film_rht128(
                    enc, x_slice, lw.norm_w, lw.cond_lut, cond_slot,
                    y0_slice, rht_slice, M_total, lw.adapter_down_w.entry->rht_seed, rms_eps);
            } else {
                kd->encode_rmsnorm_film(enc, x_slice, lw.norm_w, lw.cond_lut, cond_slot, y0_slice, M_total, rms_eps);
            }
            if (ad_down_dyn) {
                kd->encode_dequant_to_bf16(enc, lw.adapter_down_w, DoryBufferSlice::from(prefill_w_scratch_buf, 0));
            }
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            if (capture_internals) {
                record_parity_tensor(enc, cb, cap, lprefix + "post_film", y0_slice, M_total, kDoryHiddenSize);
            }

            DoryLinearDesc ad_down{};
            ad_down.x = ad_down_lm5 ? rht_slice : y0_slice;
            ad_down.weight = &lw.adapter_down_w;
            ad_down.y = ad_mid_slice;
            ad_down.M = M_total;
            ad_down.out_stride = kDoryAdapterRank;
            ad_down.epilogue = DoryLinearEpilogue::AdapterGateMul;
            ad_down.epi_vec = DoryBufferSlice::from_tensor(
                lw.agate_lut, uint64_t(cond_slot) * uint64_t(kDoryAdapterRank) * sizeof(uint16_t));
            if (ad_down_dyn) {
                kd->encode_linear_bf16_dynamic(enc, DoryBufferSlice::from(prefill_w_scratch_buf, 0), ad_down);
            } else if (ad_down_lm5 && M_total >= 33u && M_total <= 64u) {
                // Small-N Split-K=12 BM=64 LM5 NAX saturates all 40 cores on adapter.down [256, 3072] (-3.8 ms at M=37 K=4!)
                ensure_inline_sk_part_scratch();
                encode_linear_a6_inline_nax_sk_fast(enc, ad_down, DoryBufferSlice::from(inline_sk_part_buf, 0), 12u);
            } else {
                encode_linear_auto(enc, ad_down, use_i8_prefill, /*allow_dyn_bf16_prefill=*/false);
            }
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            const bool ad_up_lm5 = weight_is_rht_lm5(lw.adapter_up_w);
            const bool ad_up_dyn = allow_dyn_bf16_prefill &&
                                   !(use_i8_prefill && weight_supports_int8_nax(lw.adapter_up_w)) &&
                                   weight_supports_bf16_dynamic_nax(lw.adapter_up_w);

            // Fusion A (M == 1, !capture_internals):
            // Fuse rht128(ad_mid[256]) + adapter_up_lm5(ResAdd y0 -> y_slice) + rht128(y_slice -> rht_slice)
            // into ONE 0-ULP kernel! Eliminates 192 dispatches & 236 barriers at K=4!
            uint32_t fuse_mixer_in_seed = 0u;
            if (M_total == 1u && !capture_internals && ad_up_lm5) {
                if (lw.kind == DoryLayerKind::Gdp) {
                    if (!lw.gdp_split_v_kqz && weight_is_rht_lm5(lw.gdp_vkqz_w)) {
                        fuse_mixer_in_seed = lw.gdp_vkqz_w.entry->rht_seed;
                    } else if (lw.gdp_split_v_kqz && weight_is_rht_lm5(lw.gdp_v_w) &&
                               weight_is_rht_lm5(lw.gdp_kqz_w) &&
                               lw.gdp_v_w.entry->rht_seed == lw.gdp_kqz_w.entry->rht_seed) {
                        fuse_mixer_in_seed = lw.gdp_v_w.entry->rht_seed;
                    }
                } else if (lw.kind == DoryLayerKind::Gqa) {
                    if (weight_is_rht_lm5(lw.gqa_qkv_w)) {
                        fuse_mixer_in_seed = lw.gqa_qkv_w.entry->rht_seed;
                    }
                } else {
                    if (weight_is_rht_lm5(lw.mlp_up_w)) {
                        fuse_mixer_in_seed = lw.mlp_up_w.entry->rht_seed;
                    }
                }
            }

            if (fuse_mixer_in_seed != 0u) {
                encode_adapter_up_resadd_rht128_lm5_m1_fast(
                    enc, ad_mid_slice, lw.adapter_up_w, y0_slice, y_slice, rht_slice, fuse_mixer_in_seed);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                mixer_in_rht_ready = true;
            } else {
                if (ad_up_lm5 || ad_up_dyn) {
                    if (ad_up_lm5) {
                        encode_rht128_fast(enc, ad_mid_slice, rht_slice, M_total, kDoryAdapterRank,
                                           lw.adapter_up_w.entry->rht_seed);
                    }
                    if (ad_up_dyn) {
                        kd->encode_dequant_to_bf16(enc, lw.adapter_up_w, DoryBufferSlice::from(prefill_w_scratch_buf, 0));
                    }
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }

                DoryLinearDesc ad_up{};
                ad_up.x = ad_up_lm5 ? rht_slice : ad_mid_slice;
                ad_up.weight = &lw.adapter_up_w;
                ad_up.y = y_slice;
                ad_up.M = M_total;
                ad_up.out_stride = kDoryHiddenSize;
                ad_up.epilogue = DoryLinearEpilogue::ResAdd;
                ad_up.aux_in = y0_slice;
                if (ad_up_dyn) {
                    kd->encode_linear_bf16_dynamic(enc, DoryBufferSlice::from(prefill_w_scratch_buf, 0), ad_up);
                } else {
                    encode_linear_auto(enc, ad_up, use_i8_prefill, /*allow_dyn_bf16_prefill=*/false);
                }
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                if (capture_internals) {
                    record_parity_tensor(enc, cb, cap, lprefix + "post_adapter", y_slice, M_total, kDoryHiddenSize);
                }
            }
        }

        // Prepare fused residual / gated-residual epilogue for the mixer's output projection
        const DoryLinearEpilogue out_epi = is_cond ? DoryLinearEpilogue::GateResAdd : DoryLinearEpilogue::ResAdd;
        const DoryBufferSlice gate_slice = is_cond
            ? DoryBufferSlice::from_tensor(
                  lw.cond_lut,
                  (uint64_t(cond_slot) * 3ULL + 2ULL) * uint64_t(kDoryHiddenSize) * sizeof(uint16_t))
            : DoryBufferSlice{};

        // 2. Mixer + fused output residual update into x_slice
        if (lw.kind == DoryLayerKind::Gdp) {
            // ab_proj is ALWAYS BF16 and MUST read unrotated y_slice!
            DoryLinearDesc dab{};
            dab.x = y_slice;
            dab.weight = &lw.gdp_ab_w;
            dab.y = ab_slice;
            dab.M = M_total;
            dab.out_stride = kDoryGdpAbDim;
            auto encode_dab = [&]() {
                if (M_total >= 33u && M_total <= 64u) {
                    ensure_inline_sk_part_scratch();
                    encode_linear_a6_inline_nax_sk_fast(enc, dab, DoryBufferSlice::from(inline_sk_part_buf, 0), 8u);
                } else {
                    encode_linear_fast(enc, dab);
                }
            };

            const bool vkqz_lm5 = (!lw.gdp_split_v_kqz) && weight_is_rht_lm5(lw.gdp_vkqz_w);
            const bool split_v_lm5 = lw.gdp_split_v_kqz && weight_is_rht_lm5(lw.gdp_v_w);
            const bool split_kqz_lm5 = lw.gdp_split_v_kqz && weight_is_rht_lm5(lw.gdp_kqz_w);
            const bool gdp_in_i8 = use_i8_prefill && (lw.gdp_split_v_kqz
                ? (weight_supports_int8_nax(lw.gdp_v_w) && weight_supports_int8_nax(lw.gdp_kqz_w))
                : weight_supports_int8_nax(lw.gdp_vkqz_w));
            const bool gdp_in_dyn_bf16 = (!gdp_in_i8) && allow_dyn_bf16_prefill && (lw.gdp_split_v_kqz
                ? (weight_supports_bf16_dynamic_nax(lw.gdp_v_w) && weight_supports_bf16_dynamic_nax(lw.gdp_kqz_w))
                : weight_supports_bf16_dynamic_nax(lw.gdp_vkqz_w));

            if (vkqz_lm5) {
                if (mixer_in_rht_ready) {
                    // Fusion A already prepared BOTH y_slice (unrotated) AND rht_slice (rotated)!
                    // Dispatch ab_proj(y_slice) AND vkqz_proj(rht_slice) 100% CONCURRENTLY with 0 intermediate barrier!
                    DoryLinearDesc dvkqz{};
                    dvkqz.x = rht_slice;
                    dvkqz.weight = &lw.gdp_vkqz_w;
                    dvkqz.y = big_slice;
                    dvkqz.M = M_total;
                    dvkqz.out_stride = kDoryGdpVkqzDim;
                    encode_linear_fast(enc, dab);
                    encode_linear_fast(enc, dvkqz);
                } else {
                    // Stage 1: ab_proj(y_slice) [Split-K=8 for M=5..64] + RHT128(y_slice -> rht_slice) [|| dequant_lm5_to_bf16]!
                    encode_rht128_fast(enc, y_slice, rht_slice, M_total, kDoryHiddenSize,
                                       lw.gdp_vkqz_w.entry->rht_seed);
                    if (gdp_in_dyn_bf16) {
                        kd->encode_dequant_to_bf16(enc, lw.gdp_vkqz_w, DoryBufferSlice::from(prefill_w_scratch_buf, 0));
                    }
                    encode_dab();
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    DoryLinearDesc dvkqz{};
                    dvkqz.x = rht_slice;
                    dvkqz.weight = &lw.gdp_vkqz_w;
                    dvkqz.y = big_slice;
                    dvkqz.M = M_total;
                    dvkqz.out_stride = kDoryGdpVkqzDim;
                    if (gdp_in_dyn_bf16) {
                        kd->encode_linear_bf16_dynamic(enc, DoryBufferSlice::from(prefill_w_scratch_buf, 0), dvkqz);
                    } else {
                        encode_linear_fast(enc, dvkqz);
                    }
                }
            } else if (split_v_lm5 || split_kqz_lm5) {
                encode_linear_fast(enc, dab);
                const bool same_seed = split_v_lm5 && split_kqz_lm5 &&
                                       (lw.gdp_v_w.entry->rht_seed == lw.gdp_kqz_w.entry->rht_seed);
                if (same_seed) {
                    if (!mixer_in_rht_ready) {
                        encode_rht128_fast(enc, y_slice, rht_slice, M_total, kDoryHiddenSize,
                                           lw.gdp_v_w.entry->rht_seed);
                        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    }
                    DoryLinearDesc dv{}; dv.x = rht_slice; dv.weight = &lw.gdp_v_w; dv.y = big_slice;
                    dv.M = M_total; dv.out_stride = kDoryGdpVkqzDim; dv.col_offset = kDoryGdpVColOffset;
                    DoryLinearDesc dkqz{}; dkqz.x = rht_slice; dkqz.weight = &lw.gdp_kqz_w; dkqz.y = big_slice;
                    dkqz.M = M_total; dkqz.out_stride = kDoryGdpVkqzDim; dkqz.col_offset = kDoryGdpKqzColOffset;
                    encode_linear_auto(enc, dv, use_i8_prefill, allow_dyn_bf16_prefill);
                    if (allow_dyn_bf16_prefill) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    encode_linear_auto(enc, dkqz, use_i8_prefill, allow_dyn_bf16_prefill);
                } else {
                    if (split_v_lm5) {
                        encode_rht128_fast(enc, y_slice, rht_slice, M_total, kDoryHiddenSize,
                                           lw.gdp_v_w.entry->rht_seed);
                        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    }
                    DoryLinearDesc dv{}; dv.x = split_v_lm5 ? rht_slice : y_slice; dv.weight = &lw.gdp_v_w; dv.y = big_slice;
                    dv.M = M_total; dv.out_stride = kDoryGdpVkqzDim; dv.col_offset = kDoryGdpVColOffset;
                    encode_linear_auto(enc, dv, use_i8_prefill, allow_dyn_bf16_prefill);
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    if (split_kqz_lm5) {
                        encode_rht128_fast(enc, y_slice, rht_slice, M_total, kDoryHiddenSize,
                                           lw.gdp_kqz_w.entry->rht_seed);
                        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    }
                    DoryLinearDesc dkqz{}; dkqz.x = split_kqz_lm5 ? rht_slice : y_slice; dkqz.weight = &lw.gdp_kqz_w; dkqz.y = big_slice;
                    dkqz.M = M_total; dkqz.out_stride = kDoryGdpVkqzDim; dkqz.col_offset = kDoryGdpKqzColOffset;
                    encode_linear_auto(enc, dkqz, use_i8_prefill, allow_dyn_bf16_prefill);
                }
            } else if (gdp_in_i8) {
                encode_linear_fast(enc, dab);
                encode_quantize_act_i8_fast(enc, y_slice, M_total, kDoryHiddenSize);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                if (lw.gdp_split_v_kqz) {
                    DoryLinearDesc dv{}; dv.x = y_slice; dv.weight = &lw.gdp_v_w; dv.y = big_slice;
                    dv.M = M_total; dv.out_stride = kDoryGdpVkqzDim; dv.col_offset = kDoryGdpVColOffset;
                    DoryLinearDesc dkqz{}; dkqz.x = y_slice; dkqz.weight = &lw.gdp_kqz_w; dkqz.y = big_slice;
                    dkqz.M = M_total; dkqz.out_stride = kDoryGdpVkqzDim; dkqz.col_offset = kDoryGdpKqzColOffset;
                    encode_linear_i8_fast(enc, dv);
                    encode_linear_i8_fast(enc, dkqz);
                } else {
                    DoryLinearDesc dvkqz{}; dvkqz.x = y_slice; dvkqz.weight = &lw.gdp_vkqz_w; dvkqz.y = big_slice;
                    dvkqz.M = M_total; dvkqz.out_stride = kDoryGdpVkqzDim;
                    encode_linear_i8_fast(enc, dvkqz);
                }
            } else if (gdp_in_dyn_bf16) {
                encode_linear_fast(enc, dab);
                if (lw.gdp_split_v_kqz) {
                    const uint64_t kqz_w_off = uint64_t(kDoryGdpKqzColOffset) * uint64_t(kDoryHiddenSize) * sizeof(uint16_t);
                    const DoryBufferSlice wv = DoryBufferSlice::from(prefill_w_scratch_buf, 0);
                    const DoryBufferSlice wk = DoryBufferSlice::from(prefill_w_scratch_buf, kqz_w_off);
                    kd->encode_dequant_to_bf16(enc, lw.gdp_v_w, wv);
                    kd->encode_dequant_to_bf16(enc, lw.gdp_kqz_w, wk);
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    DoryLinearDesc dv{}; dv.x = y_slice; dv.weight = &lw.gdp_v_w; dv.y = big_slice;
                    dv.M = M_total; dv.out_stride = kDoryGdpVkqzDim; dv.col_offset = kDoryGdpVColOffset;
                    DoryLinearDesc dkqz{}; dkqz.x = y_slice; dkqz.weight = &lw.gdp_kqz_w; dkqz.y = big_slice;
                    dkqz.M = M_total; dkqz.out_stride = kDoryGdpVkqzDim; dkqz.col_offset = kDoryGdpKqzColOffset;
                    kd->encode_linear_bf16_dynamic(enc, wv, dv);
                    kd->encode_linear_bf16_dynamic(enc, wk, dkqz);
                } else {
                    const DoryBufferSlice wbf = DoryBufferSlice::from(prefill_w_scratch_buf, 0);
                    kd->encode_dequant_to_bf16(enc, lw.gdp_vkqz_w, wbf);
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    DoryLinearDesc dvkqz{}; dvkqz.x = y_slice; dvkqz.weight = &lw.gdp_vkqz_w; dvkqz.y = big_slice;
                    dvkqz.M = M_total; dvkqz.out_stride = kDoryGdpVkqzDim;
                    kd->encode_linear_bf16_dynamic(enc, wbf, dvkqz);
                }
            } else {
                encode_dab();
                if (lw.gdp_split_v_kqz) {
                    DoryLinearDesc dv{}; dv.x = y_slice; dv.weight = &lw.gdp_v_w; dv.y = big_slice;
                    dv.M = M_total; dv.out_stride = kDoryGdpVkqzDim; dv.col_offset = kDoryGdpVColOffset;
                    encode_linear_fast(enc, dv);
                    DoryLinearDesc dkqz{}; dkqz.x = y_slice; dkqz.weight = &lw.gdp_kqz_w; dkqz.y = big_slice;
                    dkqz.M = M_total; dkqz.out_stride = kDoryGdpVkqzDim; dkqz.col_offset = kDoryGdpKqzColOffset;
                    encode_linear_fast(enc, dkqz);
                } else {
                    DoryLinearDesc dvkqz{}; dvkqz.x = y_slice; dvkqz.weight = &lw.gdp_vkqz_w; dvkqz.y = big_slice;
                    dvkqz.M = M_total; dvkqz.out_stride = kDoryGdpVkqzDim;
                    encode_linear_fast(enc, dvkqz);
                }
            }

            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            if (capture_internals) {
                record_parity_tensor(enc, cb, cap, lprefix + "post_vkqz", big_slice, M_total, kDoryGdpVkqzDim);
                record_parity_tensor(enc, cb, cap, lprefix + "post_ab", ab_slice, M_total, kDoryGdpAbDim);
            }

            // Virtual GDP state slot index (independent 23-slot draft pool OR fixed-output target pool!)
            const bool is_draft = (gdp_routing != nullptr) && gdp_routing->use_draft_pool;
            const uint32_t pool_gdp_slots = is_draft ? kDoryDraftGdpSlots : num_gdp_slots;
            id<MTLBuffer> live_s_buf    = is_draft ? draft_gdp_s_buf : gdp_s_buf;
            id<MTLBuffer> live_cin_buf  = is_draft ? draft_gdp_conv_buf[conv_bank] : gdp_conv_buf[conv_bank];
            id<MTLBuffer> live_cout_buf = is_draft ? draft_gdp_conv_buf[conv_bank ^ 1u] : gdp_conv_buf[conv_bank ^ 1u];

            uint32_t vgdp = 0u;
            if (layer_idx < kDoryInputLayers) {
                vgdp = lw.local_gdp_idx;
            } else if (!lw.is_output_block) {
                vgdp = kDoryInputGdpCount + loop_idx * kDoryRecGdpCount + lw.local_gdp_idx;
            } else {
                const uint32_t rec_cap = is_draft ? 1u : cfg.max_loops;
                vgdp = kDoryInputGdpCount + rec_cap * kDoryRecGdpCount + lw.local_gdp_idx;
            }

            const bool gdp_out_lm5 = weight_is_rht_lm5(lw.gdp_out_w);
            DoryGdpDesc gdp{};
            gdp.vkqz = big_slice;
            gdp.ab = ab_slice;
            gdp.conv_w = &lw.gdp_conv_w;
            gdp.a_log = &lw.gdp_a_log;
            gdp.dt_bias = &lw.gdp_dt_bias;
            gdp.norm_w = &lw.gdp_norm_w;
            if (capture_internals) {
                ensure_debug_gdp_m_out_buf();
                gdp.m_out_f32 = DoryBufferSlice::from(debug_gdp_m_out_buf, 0);
                gdp.force_prefill_path = true;
                gdp.capture_ungated_o = true;
            } else {
                gdp.m_out_f32 = DoryBufferSlice::from(gdp_m_out_f32_buf, 0);
            }
            gdp.gnorm_out = gnorm_slice;
            gdp.conv_act_scratch = DoryBufferSlice::from(gdp_conv_act_buf, 0);
            gdp.wy_scratch = DoryBufferSlice::from(gdp_wy_scratch_buf, 0);
            gdp.M_per_slot = M_per_slot;
            gdp.num_slots = num_slots;
            gdp.ring_size = (gdp_routing != nullptr) ? gdp_routing->verify_ring_size : 0u;
            gdp.rms_eps = rms_eps;
            gdp.l2_eps = kDoryGdpL2Eps;
            gdp.use_wy_prefill = cfg.use_wy_prefill;
            // Fused 0-ULP grouped RMSNorm + RHT-128 when gdp_out_w is LM5 & not capturing unrotated gnorm!
            gdp.out_rht_seed = (gdp_out_lm5 && !capture_internals) ? lw.gdp_out_w.entry->rht_seed : 0u;

            if (num_slots == 1u) {
                const uint64_t flat_idx = uint64_t(fixed_slot_id) * uint64_t(pool_gdp_slots) + uint64_t(vgdp);
                const uint64_t s_off = flat_idx * kDoryGdpStateBytes;
                const uint64_t c_off = flat_idx * kDoryGdpConvStateBytes;
                const uint64_t v_s_off = uint64_t(vgdp) * kDoryGdpStateBytes;
                const uint64_t v_c_off = uint64_t(vgdp) * kDoryGdpConvStateBytes;

                gdp.conv_in  = (gdp_routing && gdp_routing->override_c_in)
                    ? DoryBufferSlice::from(gdp_routing->c_in_buf, gdp_routing->c_in_base_off + v_c_off)
                    : DoryBufferSlice::from(live_cin_buf, c_off);
                gdp.conv_out = (gdp_routing && gdp_routing->override_c_out)
                    ? DoryBufferSlice::from(gdp_routing->c_out_buf, gdp_routing->c_out_base_off + v_c_off)
                    : DoryBufferSlice::from(live_cout_buf, c_off);
                gdp.s_in     = (gdp_routing && gdp_routing->override_s_in)
                    ? DoryBufferSlice::from(gdp_routing->s_in_buf, gdp_routing->s_in_base_off + v_s_off)
                    : DoryBufferSlice::from(live_s_buf, s_off);
                gdp.s_out    = (gdp_routing && gdp_routing->override_s_out)
                    ? DoryBufferSlice::from(gdp_routing->s_out_buf, gdp_routing->s_out_base_off + v_s_off)
                    : DoryBufferSlice::from(live_s_buf, s_off);
                if (gdp.ring_size > 0u) {
                    gdp.cur_rings = DoryBufferSlice::from(verify_cur_ring_zero_buf, 0);
                    gdp.slot_s_stride_elems = uint64_t(pool_gdp_slots) * kDoryGdpStateElems;
                    gdp.slot_conv_stride_elems = uint64_t(pool_gdp_slots) * kDoryGdpConvStateElems;
                } else {
                    gdp.slot_s_stride_elems = kDoryGdpStateElems;
                    gdp.slot_conv_stride_elems = kDoryGdpConvStateElems;
                }
            } else {
                const uint64_t s_off = uint64_t(vgdp) * kDoryGdpStateBytes;
                const uint64_t c_off = uint64_t(vgdp) * kDoryGdpConvStateBytes;
                gdp.conv_in  = DoryBufferSlice::from(live_cin_buf, c_off);
                gdp.conv_out = DoryBufferSlice::from(live_cout_buf, c_off);
                gdp.s_in     = DoryBufferSlice::from(live_s_buf, s_off);
                gdp.s_out    = DoryBufferSlice::from(live_s_buf, s_off);
                gdp.slot_ids = slot_table_slice;
                gdp.slot_s_stride_elems = uint64_t(pool_gdp_slots) * kDoryGdpStateElems;
                gdp.slot_conv_stride_elems = uint64_t(pool_gdp_slots) * kDoryGdpConvStateElems;
            }

            encode_gdp_fast(enc, gdp);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            DoryBufferSlice gdp_out_in = gnorm_slice;
            if (capture_internals) {
                record_parity_tensor(enc, cb, cap, lprefix + "post_conv_silu",
                                     DoryBufferSlice::from(gdp_conv_act_buf, 0), M_total, kDoryGdpConvDim);
                record_parity_tensor(enc, cb, cap, lprefix + "post_gdp_out",
                                     DoryBufferSlice::from(debug_gdp_m_out_buf,
                                                           uint64_t(M_total) * uint64_t(kDoryHiddenSize) * sizeof(float)),
                                     M_total, kDoryHiddenSize, /*is_f32=*/true);
                record_parity_tensor(enc, cb, cap, lprefix + "post_gdp_gnorm", gnorm_slice, M_total, kDoryHiddenSize);
                if (gdp_out_lm5) {
                    encode_rht128_fast(enc, gnorm_slice, rht_slice, M_total, kDoryHiddenSize,
                                       lw.gdp_out_w.entry->rht_seed);
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    gdp_out_in = rht_slice;
                }
            }

            DoryLinearDesc dout{};
            dout.x = gdp_out_in;
            dout.weight = &lw.gdp_out_w;
            dout.y = x_slice;
            dout.M = M_total;
            dout.out_stride = kDoryHiddenSize;
            dout.epilogue = out_epi;
            dout.epi_vec = gate_slice;
            dout.aux_in = x_slice;

            // Free concurrent overlap on Layer 37: state_update.proj reads immutable u_loop_buf -> proj_out_buf!
            if (overlap_state_update) {
                DoryLinearDesc su{};
                su.x = DoryBufferSlice::from(u_loop_buf, 0);
                su.weight = &state_update_proj_w;
                su.y = DoryBufferSlice::from(proj_out_buf, 0);
                su.M = M_total;
                su.out_stride = kDoryHiddenSize;
                su.epilogue = DoryLinearEpilogue::BiasAdd;
                su.epi_vec = DoryBufferSlice::from_tensor(state_update_proj_b);
                encode_linear_fast(enc, su);
            }
            encode_linear_auto(enc, dout, use_i8_prefill, allow_dyn_bf16_prefill);

            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        } else if (lw.kind == DoryLayerKind::Gqa) {
            const bool qkv_lm5 = weight_is_rht_lm5(lw.gqa_qkv_w);
            const bool qkv_dyn = allow_dyn_bf16_prefill &&
                                 !(use_i8_prefill && weight_supports_int8_nax(lw.gqa_qkv_w)) &&
                                 weight_supports_bf16_dynamic_nax(lw.gqa_qkv_w);
            const bool need_qkv_rht = qkv_lm5 && !mixer_in_rht_ready;
            if (need_qkv_rht || qkv_dyn) {
                if (need_qkv_rht) {
                    encode_rht128_fast(enc, y_slice, rht_slice, M_total, kDoryHiddenSize,
                                       lw.gqa_qkv_w.entry->rht_seed);
                }
                if (qkv_dyn) {
                    kd->encode_dequant_to_bf16(enc, lw.gqa_qkv_w, DoryBufferSlice::from(prefill_w_scratch_buf, 0));
                }
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }

            DoryLinearDesc dqkv{};
            dqkv.x = qkv_lm5 ? rht_slice : y_slice;
            dqkv.weight = &lw.gqa_qkv_w;
            dqkv.y = big_slice;
            dqkv.M = M_total;
            dqkv.out_stride = kDoryGqaQkvDim;
            if (qkv_dyn) {
                kd->encode_linear_bf16_dynamic(enc, DoryBufferSlice::from(prefill_w_scratch_buf, 0), dqkv);
            } else {
                encode_linear_auto(enc, dqkv, use_i8_prefill, /*allow_dyn_bf16_prefill=*/false);
            }
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            const bool is_draft_kv = (gdp_routing != nullptr) && gdp_routing->use_draft_pool;
            if (is_draft_kv && require_private_draft_page_table &&
                !slots[fixed_slot_id].has_private_draft_page_table) {
                throw std::invalid_argument(
                    "Dory2Engine::encode_decoder_layer: private draft_page_table required when draft_kv_pool_pages > 0");
            }
            const bool use_private_draft_pt =
                is_draft_kv && slots[fixed_slot_id].has_private_draft_page_table;
            uint32_t kv_plane = 0u;
            if (is_draft_kv) {
                if (layer_idx < kDoryInputLayers) kv_plane = lw.local_gqa_idx;
                else if (!lw.is_output_block)     kv_plane = kDoryInputGqaCount + lw.local_gqa_idx;
                else                              kv_plane = kDoryInputGqaCount + kDoryRecGqaCount;
            } else if (layer_idx < kDoryInputLayers) {
                kv_plane = lw.local_gqa_idx;
            } else if (!lw.is_output_block) {
                kv_plane = (cfg.kv_mode == Dory2KvMode::PerLoop)
                               ? (kDoryInputGqaCount + loop_idx * kDoryRecGqaCount + lw.local_gqa_idx)
                               : (kDoryInputGqaCount + lw.local_gqa_idx);
            } else {
                kv_plane = (cfg.kv_mode == Dory2KvMode::PerLoop)
                               ? (kDoryInputGqaCount + cfg.max_loops * kDoryRecGqaCount)
                               : (kDoryInputGqaCount + kDoryRecGqaCount);
            }

            DoryKvPoolDesc kv{};
            kv.kv_pool = DoryBufferSlice::from(is_draft_kv ? draft_kv_pool_buf : kv_pool_buf, 0);
            kv.page_table = DoryBufferSlice::from(use_private_draft_pt ? draft_page_table_buf : page_table_buf, 0);
            kv.kv_plane_idx = kv_plane;
            kv.num_kv_planes = is_draft_kv ? kDoryDraftKvPlanes : num_kv_planes;
            kv.max_pages = kv_pages_per_slot;
            kv.kv_quant = cfg.kv_quant;

            encode_kv_write_fast(
                enc, kv,
                big_slice.subslice(uint64_t(kDoryGqaKColOffset) * sizeof(uint16_t)),
                big_slice.subslice(uint64_t(kDoryGqaVColOffset) * sizeof(uint16_t)),
                kDoryGqaQkvDim,
                pos_slice,
                slot_table_slice,
                M_total,
                fixed_slot_id
            );
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            const bool o_lm5 = weight_is_rht_lm5(lw.gqa_o_w);
            const bool o_dyn = allow_dyn_bf16_prefill &&
                               !(use_i8_prefill && weight_supports_int8_nax(lw.gqa_o_w)) &&
                               weight_supports_bf16_dynamic_nax(lw.gqa_o_w);
            // Fusion B: fuse 0-ULP RHT-128 directly into Split-KV / Split-KV Reduce when M_per_slot <= 15 or multi-slot!
            const bool gqa_uses_splitkv = (num_slots > 1u) || (M_per_slot <= 15u);
            const bool fuse_gqa_o_rht = o_lm5 && !capture_internals && gqa_uses_splitkv;

            DoryGqaDesc gqa{};
            gqa.kv = kv;
            gqa.qkv = big_slice;
            gqa.qkv_stride = kDoryGqaQkvDim;
            gqa.attn_out = gnorm_slice;
            gqa.pos_table = pos_slice;
            gqa.slot_table = slot_table_slice;
            gqa.partial_o = DoryBufferSlice::from(gqa_partial_o_buf, 0);
            gqa.partial_ml = DoryBufferSlice::from(gqa_partial_ml_buf, 0);
            gqa.M_per_slot = M_per_slot;
            gqa.num_slots = num_slots;
            gqa.fixed_slot_id = fixed_slot_id;
            gqa.past_len = past_len;
            gqa.max_seq_len = max_seq_len_batch;
            gqa.max_splits_cap = kDoryDefaultSplitKvCap;
            gqa.attn_scale = kDoryGqaAttnScale;
            gqa.out_rht_seed = fuse_gqa_o_rht ? lw.gqa_o_w.entry->rht_seed : 0u;
            encode_gqa_fast(enc, gqa);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            const bool need_o_rht = o_lm5 && !fuse_gqa_o_rht;
            if (need_o_rht || o_dyn) {
                if (need_o_rht) {
                    encode_rht128_fast(enc, gnorm_slice, rht_slice, M_total, kDoryHiddenSize,
                                       lw.gqa_o_w.entry->rht_seed);
                }
                if (o_dyn) {
                    kd->encode_dequant_to_bf16(enc, lw.gqa_o_w, DoryBufferSlice::from(prefill_w_scratch_buf, 0));
                }
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }

            if (capture_internals) {
                DoryLinearDesc do_proj{};
                do_proj.x = need_o_rht ? rht_slice : gnorm_slice;
                do_proj.weight = &lw.gqa_o_w;
                do_proj.y = y_slice;
                do_proj.M = M_total;
                do_proj.out_stride = kDoryHiddenSize;
                if (o_dyn) {
                    kd->encode_linear_bf16_dynamic(enc, DoryBufferSlice::from(prefill_w_scratch_buf, 0), do_proj);
                } else {
                    encode_linear_auto(enc, do_proj, use_i8_prefill, /*allow_dyn_bf16_prefill=*/false);
                }
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                record_parity_tensor(enc, cb, cap, lprefix + "post_gqa_out", y_slice, M_total, kDoryHiddenSize);
                kd->encode_residual_gate_add(
                    enc, x_slice, y_slice, is_cond ? &lw.cond_lut : nullptr, cond_slot, x_slice, M_total, kDoryHiddenSize);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            } else {
                DoryLinearDesc do_proj{};
                do_proj.x = need_o_rht ? rht_slice : gnorm_slice;
                do_proj.weight = &lw.gqa_o_w;
                do_proj.y = x_slice;
                do_proj.M = M_total;
                do_proj.out_stride = kDoryHiddenSize;
                do_proj.epilogue = out_epi;
                do_proj.epi_vec = gate_slice;
                do_proj.aux_in = x_slice;
                if (o_dyn) {
                    kd->encode_linear_bf16_dynamic(enc, DoryBufferSlice::from(prefill_w_scratch_buf, 0), do_proj);
                } else {
                    encode_linear_auto(enc, do_proj, use_i8_prefill, /*allow_dyn_bf16_prefill=*/false);
                }
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
        } else {
            // ReLU^2 MLP (2-matrix, fused ReLU^2 on up_proj & unified inline-A6 / legacy down_proj!)
            const bool up_lm5 = weight_is_rht_lm5(lw.mlp_up_w);
            const bool up_dyn = allow_dyn_bf16_prefill &&
                                !(use_i8_prefill && weight_supports_int8_nax(lw.mlp_up_w)) &&
                                weight_supports_bf16_dynamic_nax(lw.mlp_up_w);
            const bool need_up_rht = up_lm5 && !mixer_in_rht_ready;
            if (need_up_rht || up_dyn) {
                if (need_up_rht) {
                    encode_rht128_fast(enc, y_slice, rht_slice, M_total, kDoryHiddenSize,
                                       lw.mlp_up_w.entry->rht_seed);
                }
                if (up_dyn) {
                    kd->encode_dequant_to_bf16(enc, lw.mlp_up_w, DoryBufferSlice::from(prefill_w_scratch_buf, 0));
                }
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }

            DoryLinearDesc dup{};
            dup.x = up_lm5 ? rht_slice : y_slice;
            dup.weight = &lw.mlp_up_w;
            dup.y = big_slice;
            dup.M = M_total;
            dup.out_stride = kDoryMlpIntermediate;
            dup.epilogue = DoryLinearEpilogue::Relu2;
            if (up_dyn) {
                kd->encode_linear_bf16_dynamic(enc, DoryBufferSlice::from(prefill_w_scratch_buf, 0), dup);
            } else {
                encode_linear_auto(enc, dup, use_i8_prefill, /*allow_dyn_bf16_prefill=*/false);
            }
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            if (capture_internals) {
                record_parity_tensor(enc, cb, cap, lprefix + "post_mlp_up_relu2", big_slice, M_total, kDoryMlpIntermediate);
                encode_mlp_down_dispatch(
                    enc, lw, big_slice, y_slice, M_total,
                    DoryLinearEpilogue::None, DoryBufferSlice{}, DoryBufferSlice{},
                    use_i8_prefill, allow_dyn_bf16_prefill);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                record_parity_tensor(enc, cb, cap, lprefix + "post_mlp_out", y_slice, M_total, kDoryHiddenSize);
                kd->encode_residual_gate_add(
                    enc, x_slice, y_slice, is_cond ? &lw.cond_lut : nullptr, cond_slot, x_slice, M_total, kDoryHiddenSize);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            } else {
                encode_mlp_down_dispatch(
                    enc, lw, big_slice, x_slice, M_total,
                    out_epi, gate_slice, x_slice,
                    use_i8_prefill, allow_dyn_bf16_prefill);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
        }

        if (capture_this) {
            record_parity_tensor(enc, cb, cap, lprefix + "post_layer", x_slice, M_total, kDoryHiddenSize);
        }
    }

    // Encode complete Dory 2.0 forward pass (Input 0..13 -> K x Recurrent 14..37 -> Output 38..51 -> Norm_f -> LM Head)
    void encode_forward_body(
        __strong id<MTLComputeCommandEncoder>& enc,
        id<MTLCommandBuffer> cb,
        uint32_t M_per_slot,
        uint32_t num_slots,
        uint32_t fixed_slot_id,
        uint32_t past_len,
        uint32_t max_seq_len_batch,
        uint32_t num_loops,
        uint32_t conv_bank,
        DoryBufferSlice token_ids_slice,
        DoryBufferSlice pos_slice,
        DoryBufferSlice slot_table_slice,
        bool need_last_logits,
        bool need_all_logits,
        bool need_last_argmax,
        bool need_all_argmax,
        DoryBufferSlice argmax_out_slice,
        ParityCaptureState* cap,
        const DoryGdpStateRouting* gdp_routing = nullptr
    ) {
        const uint32_t M_total = num_slots * M_per_slot;
        const bool is_draft_pool = (gdp_routing != nullptr) && gdp_routing->use_draft_pool;
        if (is_draft_pool && require_private_draft_page_table &&
            !slots[fixed_slot_id].has_private_draft_page_table) {
            throw std::invalid_argument(
                "Dory2Engine::encode_forward_body: private draft_page_table required when draft_kv_pool_pages > 0");
        }
        const DoryBufferSlice h_slice = DoryBufferSlice::from(h_buf, 0);
        const DoryBufferSlice u_loop_slice = DoryBufferSlice::from(u_loop_buf, 0);
        const DoryBufferSlice x_slice = DoryBufferSlice::from(x_buf, 0);
        const DoryBufferSlice proj_out_slice = DoryBufferSlice::from(proj_out_buf, 0);
        const DoryBufferSlice gnorm_slice = DoryBufferSlice::from(gdp_gnorm_buf, 0);

        // 0. Embedding Lookup -> h_buf
        if (!embed_is_cpu) {
            kd->encode_embed(enc, token_ids_slice, embed_w, h_slice, M_total);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
        if (cap != nullptr) {
            record_parity_tensor(enc, cb, cap, "embed_out", h_slice, M_total, kDoryHiddenSize);
        }

        // 1. Input Block (layers 0..13, unconditioned) -> updates h_buf in-place
        for (uint32_t l = 0; l < kDoryInputLayers; ++l) {
            encode_decoder_layer(
                enc, cb, l, 0u, 0u, h_slice,
                M_per_slot, num_slots, fixed_slot_id,
                past_len, max_seq_len_batch, conv_bank,
                pos_slice, slot_table_slice, cap, false, gdp_routing
            );
        }
        // Now h_buf holds h_in AND initial state s^(0) == h_in!
        if (cap != nullptr) {
            record_parity_tensor(enc, cb, cap, "h_in", h_slice, M_total, kDoryHiddenSize);
        }

        // 2. Recurrent Block (t = 0 .. K-1, layers 14..37)
        DoryBufferSlice state_in_slice = h_slice; // s^(0) == h_in without any extra copy!
        for (uint32_t t = 0; t < num_loops; ++t) {
            const uint32_t rec_slot = dory_rec_lut_slot(num_loops, t);
            const DoryBufferSlice state_out_slice = DoryBufferSlice::from(state_buf[t & 1u], 0);

            kd->encode_loop_seam_entry(
                enc, state_in_slice, h_slice, entry_norm_w, seam_lut,
                u_loop_slice, x_slice, M_total, t, rec_slot, rms_eps
            );
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            if (cap != nullptr) {
                record_parity_tensor(enc, cb, cap, "loop." + std::to_string(t) + ".u_loop", u_loop_slice, M_total, kDoryHiddenSize);
                record_parity_tensor(enc, cb, cap, "loop." + std::to_string(t) + ".post_seam_entry", x_slice, M_total, kDoryHiddenSize);
            }

            const uint32_t rec_end = kDoryInputLayers + kDoryRecurrentLayers;
            for (uint32_t l = kDoryInputLayers; l < rec_end; ++l) {
                const bool overlap_su = (l + 1u == rec_end);
                encode_decoder_layer(
                    enc, cb, l, t, rec_slot, x_slice,
                    M_per_slot, num_slots, fixed_slot_id,
                    past_len, max_seq_len_batch, conv_bank,
                    pos_slice, slot_table_slice, cap, overlap_su, gdp_routing
                );
            }

            if (cap != nullptr) {
                record_parity_tensor(enc, cb, cap, "loop." + std::to_string(t) + ".post_su_proj", proj_out_slice, M_total, kDoryHiddenSize);
            }

            kd->encode_state_update_exit(
                enc, proj_out_slice, base_alpha_raw, state_in_slice, x_slice,
                seam_lut, state_out_slice, M_total, rec_slot
            );
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            if (cap != nullptr) {
                record_parity_tensor(enc, cb, cap, "loop." + std::to_string(t) + ".post_seam_exit", state_out_slice, M_total, kDoryHiddenSize);
            }
            state_in_slice = state_out_slice;
        }

        // 3. Output Block (layers 38..51, conditioned by out_slot = K - 1)
        const uint32_t out_slot = dory_out_lut_slot(num_loops);
        const DoryBufferSlice out_x_slice = state_in_slice; // mutates final loop's state_buf in-place
        for (uint32_t l = kDoryInputLayers + kDoryRecurrentLayers; l < kDoryNumLayers; ++l) {
            encode_decoder_layer(
                enc, cb, l, 0u, out_slot, out_x_slice,
                M_per_slot, num_slots, fixed_slot_id,
                past_len, max_seq_len_batch, conv_bank,
                pos_slice, slot_table_slice, cap, false, gdp_routing
            );
        }

        // 4. Final RMSNorm & LM Head (+ optional GPU Argmax)
        const bool compute_all_head = need_all_logits || need_all_argmax || (num_slots > 1u);
        const bool compute_last_head = !compute_all_head && (need_last_logits || need_last_argmax);
        const bool need_full_norm = compute_all_head || (cap != nullptr);

        if (need_full_norm) {
            kd->encode_rmsnorm(enc, out_x_slice, norm_f_w, gnorm_slice, M_total, rms_eps);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            if (cap != nullptr) {
                record_parity_tensor(enc, cb, cap, "final_norm", gnorm_slice, M_total, kDoryHiddenSize);
            }
        } else if (compute_last_head) {
            // Fast path: only RMSNorm the last row when M_total > 1 and only last-token logits/argmax needed
            const uint64_t last_row_off = uint64_t(M_total - 1u) * uint64_t(kDoryHiddenSize) * sizeof(uint16_t);
            kd->encode_rmsnorm(enc, out_x_slice.subslice(last_row_off), norm_f_w, gnorm_slice, 1u, rms_eps);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }

        const DoryBufferSlice logits_slice = DoryBufferSlice::from(logits_buf, 0);
        const DoryBufferSlice argmax_val_slice = DoryBufferSlice::from(argmax_val_buf, 0);
        const DoryBufferSlice argmax_part_slice = DoryBufferSlice::from(argmax_partials_buf, 0);

        if (compute_all_head) {
            DoryLinearDesc head{};
            head.x = gnorm_slice;
            head.weight = &lm_head_w;
            head.y = logits_slice;
            head.M = M_total;
            head.out_stride = kDoryVocabSize;
            head.out_is_f32 = true;
            encode_linear_fast(enc, head);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            if (cap != nullptr) {
                record_parity_tensor(enc, cb, cap, "logits", logits_slice, M_total, kDoryVocabSize, /*is_f32=*/true);
            }

            if (need_all_argmax) {
                kd->encode_argmax_f32(
                    enc, logits_slice, argmax_out_slice, argmax_val_slice,
                    (M_total <= 8u) ? argmax_part_slice : DoryBufferSlice{},
                    M_total, kDoryVocabSize
                );
            } else if (need_last_argmax) {
                const uint64_t last_l_off = uint64_t(M_total - 1u) * uint64_t(kDoryVocabSize) * sizeof(float);
                kd->encode_argmax_f32(
                    enc, logits_slice.subslice(last_l_off), argmax_out_slice, argmax_val_slice,
                    argmax_part_slice, 1u, kDoryVocabSize
                );
            }
        } else if (compute_last_head) {
            const DoryBufferSlice head_in = need_full_norm
                ? gnorm_slice.subslice(uint64_t(M_total - 1u) * uint64_t(kDoryHiddenSize) * sizeof(uint16_t))
                : gnorm_slice;
            DoryLinearDesc head{};
            head.x = head_in;
            head.weight = &lm_head_w;
            head.y = logits_slice;
            head.M = 1u;
            head.out_stride = kDoryVocabSize;
            head.out_is_f32 = true;
            encode_linear_fast(enc, head);

            if (need_last_argmax) {
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                kd->encode_argmax_f32(
                    enc, logits_slice, argmax_out_slice, argmax_val_slice,
                    argmax_part_slice, 1u, kDoryVocabSize
                );
            }
        }
    }

    void run_forward_chunk(
        const int32_t* token_ids,
        uint32_t M,
        uint32_t num_loops,
        uint32_t slot_id,
        bool need_last_logits,
        bool need_all_logits,
        bool need_last_argmax,
        float* out_logits_last,
        float* out_logits_all,
        int32_t* out_argmax_last,
        const Dory2ParityHooks* parity_hooks
    ) {
        if (M == 0u) return;
        if (M > max_m) {
            throw std::invalid_argument("Dory2Engine::run_forward_chunk: M exceeds prefill_chunk");
        }
        require_slot_capacity(slot_id, M, "forward");

        const bool use_parity = (parity_hooks != nullptr && parity_hooks->enabled && parity_hooks->on_tensor);
        const bool want_all_logits = need_all_logits || use_parity;
        if (want_all_logits) {
            ensure_logits_capacity(M);
        }

        if (embed_is_cpu) {
            fill_cpu_embed_rows(token_ids, M);
        } else {
            std::memcpy(tok_ids_buf.contents, token_ids, size_t(M) * sizeof(int32_t));
        }

        auto& sl = slots[slot_id];
        invalidate_verify_ring(slot_id);
        const uint32_t past_len = sl.seq_len;
        auto* pos_ptr = static_cast<int32_t*>(pos_buf.contents);
        for (uint32_t i = 0; i < M; ++i) {
            pos_ptr[i] = static_cast<int32_t>(past_len + i);
        }

        ParityCaptureState cap;
        ParityCaptureState* cap_ptr = nullptr;
        if (use_parity) {
            cap.hooks = parity_hooks;
            for (uint32_t l : parity_hooks->layer_filter) cap.layer_filter_set.insert(l);
            cap_ptr = &cap;
        }

        id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)ctx->mtl_queue_raw();
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc =
                [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

            encode_forward_body(
                enc, cb,
                /*M_per_slot=*/M,
                /*num_slots=*/1u,
                /*fixed_slot_id=*/slot_id,
                /*past_len=*/past_len,
                /*max_seq_len_batch=*/past_len + M,
                /*num_loops=*/num_loops,
                /*conv_bank=*/sl.conv_cur,
                DoryBufferSlice::from(tok_ids_buf, 0),
                DoryBufferSlice::from(pos_buf, 0),
                DoryBufferSlice{},
                need_last_logits,
                want_all_logits,
                need_last_argmax,
                /*need_all_argmax=*/false,
                DoryBufferSlice::from(argmax_id_buf, 0),
                cap_ptr
            );

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            mark_kv_positions_written(slot_id, past_len, M);
            if (cb.status != MTLCommandBufferStatusCompleted) {
                // Critical Review #3 P0.5: invalidate affected slot so corrupted in-place GPU writes are never reused!
                reset_slot_internal(slot_id, /*reset_page_table=*/false);
                std::string msg = cb.error ? cb.error.localizedDescription.UTF8String : "unknown";
                throw std::runtime_error("Dory2Engine Metal forward CB failed: " + msg);
            }
        }

        // Advance slot state ONLY after GPU forward completes successfully!
        sl.conv_cur ^= 1u;
        sl.seq_len += M;
        sl.active_num_loops = num_loops;

        if (out_logits_all != nullptr) {
            std::memcpy(out_logits_all, logits_buf.contents, size_t(M) * size_t(kDoryVocabSize) * sizeof(float));
        }
        if (out_logits_last != nullptr) {
            const float* src = static_cast<const float*>(logits_buf.contents) +
                               (want_all_logits ? size_t(M - 1u) * size_t(kDoryVocabSize) : 0u);
            std::memcpy(out_logits_last, src, size_t(kDoryVocabSize) * sizeof(float));
        }
        if (out_argmax_last != nullptr) {
            *out_argmax_last = static_cast<const int32_t*>(argmax_id_buf.contents)[0];
        }
        if (use_parity) {
            flush_parity_captures(cap);
        }
    }

    bool is_eos_token(int32_t tok, std::span<const int32_t> extra_stops) const noexcept {
        if (has_tokenizer && !tokenizer.eos_ids().empty()) {
            for (int32_t e : tokenizer.eos_ids()) {
                if (tok == e) return true;
            }
        } else {
            if (tok == 2 || tok == 11) return true;
        }
        for (int32_t s : extra_stops) {
            if (tok == s) return true;
        }
        return false;
    }

    // Headless K_draft=1 forward chunk on independent draft KV & GDP pools (skips norm_f & lm_head!)
    void run_draft_headless_chunk(const int32_t* token_ids, uint32_t M, uint32_t slot_id) {
        if (M == 0u) return;
        auto& sl = slots[slot_id];
        invalidate_draft_ring(slot_id);
        const uint32_t past = sl.draft_seq_len;
        validate_draft_capacity(slot_id, past, M, "run_draft_headless_chunk");
        if (embed_is_cpu) {
            fill_cpu_embed_rows(token_ids, M);
        } else {
            std::memcpy(tok_ids_buf.contents, token_ids, size_t(M) * sizeof(int32_t));
        }
        auto* pos_ptr = static_cast<int32_t*>(pos_buf.contents);
        for (uint32_t i = 0; i < M; ++i) pos_ptr[i] = static_cast<int32_t>(past + i);

        DoryGdpStateRouting dr{};
        dr.use_draft_pool = true;

        id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)ctx->mtl_queue_raw();
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc =
                [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

            encode_forward_body(
                enc, cb,
                /*M_per_slot=*/M,
                /*num_slots=*/1u,
                /*fixed_slot_id=*/slot_id,
                /*past_len=*/past,
                /*max_seq_len_batch=*/past + M,
                /*num_loops=*/1u,
                /*conv_bank=*/sl.draft_conv_cur,
                DoryBufferSlice::from(tok_ids_buf, 0),
                DoryBufferSlice::from(pos_buf, 0),
                DoryBufferSlice{},
                /*need_last_logits=*/false,
                /*need_all_logits=*/false,
                /*need_last_argmax=*/false,
                /*need_all_argmax=*/false,
                DoryBufferSlice::from(argmax_id_buf, 0),
                /*cap=*/nullptr,
                &dr
            );

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            mark_draft_kv_positions_written(slot_id, past, M);
            if (cb.status != MTLCommandBufferStatusCompleted) {
                // P0.3: Draft-only CB failure MUST reset ONLY draft state (NEVER touch Target state!)
                reset_slot_draft_internal(slot_id);
                std::string msg = cb.error ? cb.error.localizedDescription.UTF8String : "unknown";
                throw std::runtime_error("Dory2Engine Metal draft CB failed: " + msg);
            }
        }
        sl.draft_seq_len += M;
        sl.draft_conv_cur ^= 1u;
    }

    // Single-CB batched GPU-DMA commit of BOTH target verify ring AND draft ring states (~0.20 ms at 574 GB/s!)
    // Also defers full-accept d_gamma catch-up into next cycle's batched M=2 draft step 0 (-6.5 ms/cycle!)
    void commit_spec_verify_batch_internal(std::span<const Dory2SpecCommitItem> items) {
        if (items.empty()) return;
        if (cfg.kv_mode != Dory2KvMode::PerLoop) {
            throw std::invalid_argument(
                "Dory2Engine::commit_spec_verify_batch: loop_draft requires per_loop KV mode");
        }
        if (draft_gdp_s_buf == nil || draft_gdp_conv_buf[0] == nil ||
            draft_ring_s_buf == nil || draft_ring_conv_buf == nil ||
            target_verify_ring_s_buf == nil || target_verify_ring_conv_buf == nil) {
            throw std::invalid_argument(
                "Dory2Engine::commit_spec_verify_batch: draft/verify ring buffers not allocated");
        }

        // Validate ALL items UPFRONT before encoding ANY GPU work!
        std::unordered_set<uint32_t> seen_slots;
        seen_slots.reserve(items.size());
        std::unordered_set<uint32_t> batch_target_write_pages;
        batch_target_write_pages.reserve(items.size() * 2u);
        for (const auto& item : items) {
            require_slot(item.slot_id, "commit_spec_verify_batch");
            if (!seen_slots.insert(item.slot_id).second) {
                throw std::invalid_argument(
                    "Dory2Engine::commit_spec_verify_batch: duplicate slot_id=" + std::to_string(item.slot_id));
            }
            if (item.target_num_loops < 2u || item.target_num_loops > cfg.max_loops) {
                throw std::invalid_argument(
                    "Dory2Engine::commit_spec_verify_batch: target_num_loops=" +
                    std::to_string(item.target_num_loops) + " out of range [2, " +
                    std::to_string(cfg.max_loops) + "]");
            }
            if (item.gamma < 1u || item.gamma > kDoryMaxDraftK) {
                throw std::invalid_argument(
                    "Dory2Engine::commit_spec_verify_batch: gamma=" + std::to_string(item.gamma) +
                    " out of range [1, " + std::to_string(kDoryMaxDraftK) + "]");
            }
            if (item.accepted > item.gamma) {
                throw std::invalid_argument(
                    "Dory2Engine::commit_spec_verify_batch: accepted=" + std::to_string(item.accepted) +
                    " > gamma=" + std::to_string(item.gamma));
            }
            const auto& sl = slots[item.slot_id];
            if (item.base_seq != sl.seq_len) {
                throw std::invalid_argument(
                    "Dory2Engine::commit_spec_verify_batch: slot " + std::to_string(item.slot_id) +
                    " base_seq=" + std::to_string(item.base_seq) +
                    " != live seq_len=" + std::to_string(sl.seq_len));
            }
            if (sl.seq_len > 0u && sl.active_num_loops != item.target_num_loops) {
                throw std::invalid_argument(
                    "Dory2Engine::commit_spec_verify_batch: slot " + std::to_string(item.slot_id) +
                    " active_num_loops=" + std::to_string(sl.active_num_loops) +
                    " != target_num_loops=" + std::to_string(item.target_num_loops));
            }
            const uint32_t logical_draft_len = sl.draft_seq_len + (sl.draft_catchup_pending ? 1u : 0u);
            if (logical_draft_len != item.base_seq) {
                throw std::invalid_argument(
                    "Dory2Engine::commit_spec_verify_batch: slot " + std::to_string(item.slot_id) +
                    " logical_draft_len=" + std::to_string(logical_draft_len) +
                    " != base_seq=" + std::to_string(item.base_seq));
            }
            const uint64_t new_seq = uint64_t(item.base_seq) + 1ULL + uint64_t(item.accepted);
            if (new_seq > uint64_t(cfg.max_seq) ||
                new_seq > uint64_t(sl.page_table.size()) * uint64_t(kDoryKvPageTokens)) {
                throw std::invalid_argument(
                    "Dory2Engine::commit_spec_verify_batch: slot " + std::to_string(item.slot_id) +
                    " committed seq_len=" + std::to_string(new_seq) + " exceeds target KV capacity");
            }
            // Review #2/#3 P1-A: Strictly prove BOTH draft_ring and target_verify_ring were freshly produced
            // for this exact slot_epoch / draft_epoch / base_seq / gamma / target_num_loops / token prefix
            // AND that zero physical KV pages or speculative positions were overwritten before commit!
            if (!sl.draft_ring_valid || !sl.verify_ring_valid) {
                throw std::invalid_argument(
                    "Dory2Engine::commit_spec_verify_batch: slot " + std::to_string(item.slot_id) +
                    " missing valid draft/verify ring state (draft_valid=" +
                    std::to_string(sl.draft_ring_valid ? 1 : 0) + ", verify_valid=" +
                    std::to_string(sl.verify_ring_valid ? 1 : 0) + ")");
            }
            if (sl.draft_ring_slot_epoch != sl.slot_epoch ||
                sl.draft_ring_draft_epoch != sl.draft_epoch ||
                sl.verify_ring_slot_epoch != sl.slot_epoch) {
                throw std::invalid_argument(
                    "Dory2Engine::commit_spec_verify_batch: slot " + std::to_string(item.slot_id) +
                    " stale draft/verify ring epoch");
            }
            if (sl.draft_ring_base_seq != item.base_seq ||
                sl.verify_ring_base_seq != item.base_seq ||
                sl.draft_ring_gamma != item.gamma ||
                sl.verify_ring_gamma != item.gamma ||
                sl.verify_ring_target_loops != item.target_num_loops) {
                throw std::invalid_argument(
                    "Dory2Engine::commit_spec_verify_batch: slot " + std::to_string(item.slot_id) +
                    " draft/verify ring metadata disagrees with commit item");
            }
            if (sl.draft_ring_tokens.size() != size_t(item.gamma) ||
                sl.verify_ring_seq_tokens.size() != size_t(1u + item.gamma) ||
                sl.verify_ring_seq_tokens[0] != sl.draft_ring_committed_tok) {
                throw std::invalid_argument(
                    "Dory2Engine::commit_spec_verify_batch: slot " + std::to_string(item.slot_id) +
                    " draft/verify committed token mismatch");
            }
            for (uint32_t j = 0u; j < item.accepted; ++j) {
                if (sl.verify_ring_seq_tokens[size_t(1u + j)] != sl.draft_ring_tokens[size_t(j)]) {
                    throw std::invalid_argument(
                        "Dory2Engine::commit_spec_verify_batch: slot " + std::to_string(item.slot_id) +
                        " accepted draft token[" + std::to_string(j) + "] disagrees between draft and verify rings");
                }
            }
            if (item.accepted == item.gamma &&
                (item.last_draft_tok != sl.verify_ring_seq_tokens[size_t(item.gamma)] ||
                 item.last_draft_tok != sl.draft_ring_tokens[size_t(item.gamma - 1u)])) {
                throw std::invalid_argument(
                    "Dory2Engine::commit_spec_verify_batch: slot " + std::to_string(item.slot_id) +
                    " full-accept last_draft_tok disagrees with verified draft tail");
            }

            // Target physical KV provenance check: NO page overwrite, remap, or overlapping speculative write!
            const uint32_t target_new_seq = static_cast<uint32_t>(new_seq);
            const uint32_t target_needed_pages = (target_new_seq + kDoryKvPageTokens - 1u) / kDoryKvPageTokens;
            if (sl.verify_ring_pages.size() < target_needed_pages ||
                sl.verify_ring_page_epochs.size() != sl.verify_ring_pages.size() ||
                sl.verify_ring_pos_write_seqs.size() != size_t(1u + item.gamma)) {
                throw std::invalid_argument(
                    "Dory2Engine::commit_spec_verify_batch: slot " + std::to_string(item.slot_id) +
                    " missing target physical KV provenance metadata");
            }
            for (uint32_t lp = 0u; lp < target_needed_pages; ++lp) {
                const uint32_t phys = sl.verify_ring_pages[lp];
                if (lp >= sl.page_table.size() || sl.page_table[lp] != phys || phys >= kv_pool_pages) {
                    throw std::invalid_argument(
                        "Dory2Engine::commit_spec_verify_batch: slot " + std::to_string(item.slot_id) +
                        " target page_table[" + std::to_string(lp) + "] changed since verify");
                }
                if (page_overwrite_epoch[phys] != sl.verify_ring_page_epochs[lp]) {
                    throw std::invalid_argument(
                        "Dory2Engine::commit_spec_verify_batch: slot " + std::to_string(item.slot_id) +
                        " target physical KV page " + std::to_string(phys) + " overwritten since verify");
                }
                const uint32_t p_start = lp * kDoryKvPageTokens;
                const uint32_t p_end = std::min(target_new_seq, p_start + kDoryKvPageTokens);
                const auto& pos_seqs = page_pos_write_seq[phys];
                for (uint32_t pos = p_start; pos < p_end; ++pos) {
                    const uint32_t off = pos - p_start;
                    if (pos < item.base_seq) {
                        if (pos_seqs[off] > sl.verify_ring_write_seq) {
                            throw std::invalid_argument(
                                "Dory2Engine::commit_spec_verify_batch: slot " + std::to_string(item.slot_id) +
                                " target prefix KV position " + std::to_string(pos) + " overwritten since verify");
                        }
                    } else {
                        const uint32_t k = pos - item.base_seq;
                        if (pos_seqs[off] != sl.verify_ring_pos_write_seqs[k]) {
                            throw std::invalid_argument(
                                "Dory2Engine::commit_spec_verify_batch: slot " + std::to_string(item.slot_id) +
                                " verified target KV position " + std::to_string(pos) + " overwritten before commit");
                        }
                    }
                }
            }
            const uint32_t first_w_lp = item.base_seq / kDoryKvPageTokens;
            const uint32_t last_w_lp = (target_new_seq - 1u) / kDoryKvPageTokens;
            for (uint32_t lp = first_w_lp; lp <= last_w_lp; ++lp) {
                const uint32_t phys = sl.verify_ring_pages[lp];
                if (!batch_target_write_pages.insert(phys).second) {
                    throw std::invalid_argument(
                        "Dory2Engine::commit_spec_verify_batch: aliased target physical write page " +
                        std::to_string(phys) + " across batch");
                }
            }
            validate_writable_pages_single(item.slot_id, item.base_seq, 1u + item.accepted, "commit_spec_verify_batch");

            // Draft physical KV provenance check: NO page overwrite, remap, or overlapping draft write!
            const uint32_t draft_new_seq = (item.accepted < item.gamma)
                ? (item.base_seq + 1u + item.accepted)
                : (item.base_seq + item.gamma);
            const uint32_t draft_needed_pages = (draft_new_seq + kDoryKvPageTokens - 1u) / kDoryKvPageTokens;
            const auto& cur_draft_pt = sl.has_private_draft_page_table ? sl.draft_page_table : sl.page_table;
            if (sl.draft_ring_pages.size() < draft_needed_pages ||
                sl.draft_ring_page_epochs.size() != sl.draft_ring_pages.size()) {
                throw std::invalid_argument(
                    "Dory2Engine::commit_spec_verify_batch: slot " + std::to_string(item.slot_id) +
                    " missing draft physical KV provenance metadata");
            }
            for (uint32_t lp = 0u; lp < draft_needed_pages; ++lp) {
                const uint32_t dphys = sl.draft_ring_pages[lp];
                if (lp >= cur_draft_pt.size() || cur_draft_pt[lp] != dphys || dphys >= draft_kv_pool_pages) {
                    throw std::invalid_argument(
                        "Dory2Engine::commit_spec_verify_batch: slot " + std::to_string(item.slot_id) +
                        " draft page_table[" + std::to_string(lp) + "] changed since rollout");
                }
                const uint64_t live_epoch = sl.has_private_draft_page_table
                    ? draft_page_epochs[dphys]
                    : page_overwrite_epoch[dphys];
                if (live_epoch != sl.draft_ring_page_epochs[lp]) {
                    throw std::invalid_argument(
                        "Dory2Engine::commit_spec_verify_batch: slot " + std::to_string(item.slot_id) +
                        " draft physical KV page " + std::to_string(dphys) + " overwritten since rollout");
                }
                const uint32_t p_start = lp * kDoryKvPageTokens;
                const uint32_t p_end = std::min(draft_new_seq, p_start + kDoryKvPageTokens);
                const auto& dpos_seqs = draft_page_pos_write_seq[dphys];
                for (uint32_t pos = p_start; pos < p_end; ++pos) {
                    const uint32_t off = pos - p_start;
                    if (pos < sl.draft_ring_start_pos) {
                        if (dpos_seqs[off] > sl.draft_ring_write_seq) {
                            throw std::invalid_argument(
                                "Dory2Engine::commit_spec_verify_batch: slot " + std::to_string(item.slot_id) +
                                " draft prefix KV position " + std::to_string(pos) + " overwritten since rollout");
                        }
                    } else {
                        const uint32_t k = pos - sl.draft_ring_start_pos;
                        if (k >= sl.draft_ring_pos_write_seqs.size() ||
                            dpos_seqs[off] != sl.draft_ring_pos_write_seqs[k]) {
                            throw std::invalid_argument(
                                "Dory2Engine::commit_spec_verify_batch: slot " + std::to_string(item.slot_id) +
                                " rolled-out draft KV position " + std::to_string(pos) + " overwritten before commit");
                        }
                    }
                }
            }
        }

        const uint64_t ts_stride = uint64_t(num_gdp_slots) * kDoryGdpStateBytes;
        const uint64_t tc_stride = uint64_t(num_gdp_slots) * kDoryGdpConvStateBytes;
        const uint64_t ds_stride = uint64_t(kDoryDraftGdpSlots) * kDoryGdpStateBytes;
        const uint64_t dc_stride = uint64_t(kDoryDraftGdpSlots) * kDoryGdpConvStateBytes;
        const uint64_t out_base  = uint64_t(kDoryInputGdpCount + cfg.max_loops * kDoryRecGdpCount);

        id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)ctx->mtl_queue_raw();
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];

            for (const auto& item : items) {
                const uint32_t sid = item.slot_id;
                const uint32_t t_ring_idx = 1u + item.accepted;
                const uint32_t d_ring_idx = (item.accepted < item.gamma) ? item.accepted : (item.gamma - 1u);
                const uint64_t in_rec_cnt = uint64_t(kDoryInputGdpCount + item.target_num_loops * kDoryRecGdpCount);

                const uint64_t t_src_s = target_ring_s_off(sid, t_ring_idx);
                const uint64_t t_src_c = target_ring_conv_off(sid, t_ring_idx);
                const uint64_t d_src_s = draft_ring_s_off(sid, d_ring_idx);
                const uint64_t d_src_c = draft_ring_conv_off(sid, d_ring_idx);

                [blit copyFromBuffer:target_verify_ring_s_buf
                        sourceOffset:t_src_s
                            toBuffer:gdp_s_buf
                   destinationOffset:uint64_t(sid) * ts_stride
                                size:in_rec_cnt * kDoryGdpStateBytes];
                [blit copyFromBuffer:target_verify_ring_conv_buf
                        sourceOffset:t_src_c
                            toBuffer:gdp_conv_buf[0]
                   destinationOffset:uint64_t(sid) * tc_stride
                                size:in_rec_cnt * kDoryGdpConvStateBytes];

                [blit copyFromBuffer:target_verify_ring_s_buf
                        sourceOffset:t_src_s + out_base * kDoryGdpStateBytes
                            toBuffer:gdp_s_buf
                   destinationOffset:uint64_t(sid) * ts_stride + out_base * kDoryGdpStateBytes
                                size:uint64_t(kDoryOutputGdpCount) * kDoryGdpStateBytes];
                [blit copyFromBuffer:target_verify_ring_conv_buf
                        sourceOffset:t_src_c + out_base * kDoryGdpConvStateBytes
                            toBuffer:gdp_conv_buf[0]
                   destinationOffset:uint64_t(sid) * tc_stride + out_base * kDoryGdpConvStateBytes
                                size:uint64_t(kDoryOutputGdpCount) * kDoryGdpConvStateBytes];

                [blit copyFromBuffer:draft_ring_s_buf
                        sourceOffset:d_src_s
                            toBuffer:draft_gdp_s_buf
                   destinationOffset:uint64_t(sid) * ds_stride
                                size:ds_stride];
                [blit copyFromBuffer:draft_ring_conv_buf
                        sourceOffset:d_src_c
                            toBuffer:draft_gdp_conv_buf[0]
                   destinationOffset:uint64_t(sid) * dc_stride
                                size:dc_stride];
            }

            [blit endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                for (const auto& item : items) {
                    reset_slot_internal(item.slot_id, /*reset_page_table=*/false);
                }
                std::string msg = cb.error ? cb.error.localizedDescription.UTF8String : "unknown";
                throw std::runtime_error("Dory2Engine Metal GPU ring-commit blit CB failed: " + msg);
            }
        }

        for (const auto& item : items) {
            auto& sl = slots[item.slot_id];
            sl.seq_len = item.base_seq + 1u + item.accepted;
            sl.conv_cur = 0u;
            sl.active_num_loops = item.target_num_loops;
            sl.draft_conv_cur = 0u;
            if (item.accepted < item.gamma) {
                sl.draft_seq_len = item.base_seq + 1u + item.accepted;
                sl.draft_catchup_pending = false;
                sl.draft_catchup_tok = 0;
            } else {
                sl.draft_seq_len = item.base_seq + item.gamma;
                sl.draft_catchup_pending = true;
                sl.draft_catchup_tok = item.last_draft_tok;
            }
            // Consume rings so duplicate/stale commits without fresh rollout+verify are impossible!
            invalidate_draft_ring(item.slot_id);
            invalidate_verify_ring(item.slot_id);
        }
    }

    void commit_spec_states_gpu(
        uint32_t slot_id,
        uint32_t target_loops,
        uint32_t accepted,
        uint32_t gamma,
        int32_t last_draft_tok,
        uint32_t base_seq
    ) {
        const Dory2SpecCommitItem item{slot_id, target_loops, accepted, gamma, last_draft_tok, base_seq};
        commit_spec_verify_batch_internal(std::span<const Dory2SpecCommitItem>(&item, 1u));
    }

    void flush_draft_catchup(uint32_t slot_id) {
        auto& sl = slots[slot_id];
        if (!sl.draft_catchup_pending) return;
        validate_draft_capacity(slot_id, sl.draft_seq_len, 1u, "flush_draft_catchup");
        const int32_t tok = sl.draft_catchup_tok;
        sl.draft_catchup_pending = false;
        sl.draft_catchup_tok = 0;
        run_draft_headless_chunk(&tok, 1u, slot_id);
    }

    void restore_gdp_anchor_internal(
        uint32_t slot_id,
        std::span<const uint8_t> blob,
        bool bump_slot_epoch,
        const std::vector<uint32_t>* new_pages = nullptr
    ) {
        require_slot(slot_id, "restore_gdp_anchor");
        if (blob.size() < sizeof(Dory2GdpAnchorHeader)) {
            throw std::invalid_argument("Dory2Engine::restore_gdp_anchor: truncated header");
        }
        Dory2GdpAnchorHeader hdr{};
        std::memcpy(&hdr, blob.data(), sizeof(hdr));

        // Validate EVERY provenance & geometry field BEFORE mutating ANY live slot state!
        if (hdr.magic != kDory2GdpAnchorMagic || hdr.version != kDory2GdpAnchorVersion) {
            throw std::invalid_argument("Dory2Engine::restore_gdp_anchor: invalid magic/version");
        }
        if (hdr.reserved0 != 0u || hdr.reserved1 != 0u) {
            throw std::invalid_argument("Dory2Engine::restore_gdp_anchor: non-zero reserved header field");
        }
        if (hdr.kv_mode != static_cast<uint8_t>(cfg.kv_mode)) {
            throw std::invalid_argument("Dory2Engine::restore_gdp_anchor: kv_mode mismatch");
        }
        if (hdr.kv_quant != static_cast<uint8_t>(cfg.kv_quant)) {
            throw std::invalid_argument("Dory2Engine::restore_gdp_anchor: kv_quant mismatch");
        }
        if (hdr.page_size != static_cast<uint16_t>(kDoryKvPageTokens)) {
            throw std::invalid_argument("Dory2Engine::restore_gdp_anchor: page_size mismatch");
        }
        if (std::memcmp(hdr.content_blake3, model_blake3, sizeof(hdr.content_blake3)) != 0) {
            throw std::invalid_argument("Dory2Engine::restore_gdp_anchor: content_blake3 provenance mismatch");
        }
        if (hdr.num_loops > cfg.max_loops) {
            throw std::invalid_argument(
                "Dory2Engine::restore_gdp_anchor: num_loops=" + std::to_string(hdr.num_loops) +
                " exceeds engine max_loops=" + std::to_string(cfg.max_loops)
            );
        }
        if (hdr.num_loops == 0u && hdr.seq_len != 0u) {
            throw std::invalid_argument("Dory2Engine::restore_gdp_anchor: num_loops==0 requires seq_len==0");
        }

        const uint16_t exp_gdp = (hdr.num_loops == 0u)
            ? uint16_t(0u)
            : static_cast<uint16_t>(kDoryInputGdpCount + uint32_t(hdr.num_loops) * kDoryRecGdpCount + kDoryOutputGdpCount);
        const uint64_t exp_payload = uint64_t(exp_gdp) * (kDoryGdpConvStateBytes + kDoryGdpStateBytes);
        if (hdr.num_gdp_slots != exp_gdp ||
            hdr.payload_bytes != exp_payload ||
            blob.size() != sizeof(Dory2GdpAnchorHeader) + static_cast<size_t>(exp_payload)) {
            throw std::invalid_argument("Dory2Engine::restore_gdp_anchor: exact payload-byte validation failed");
        }

        const std::vector<uint32_t>& target_pages = new_pages ? *new_pages : slots[slot_id].page_table;
        if (new_pages != nullptr) {
            if (target_pages.size() > kv_pages_per_slot) {
                throw std::invalid_argument("Dory2Engine::restore_gdp_anchor_with_page_table: page table exceeds kv_pages_per_slot");
            }
            std::unordered_set<uint32_t> seen;
            seen.reserve(target_pages.size());
            for (uint32_t p : target_pages) {
                if (p >= kv_pool_pages || !seen.insert(p).second) {
                    throw std::invalid_argument("Dory2Engine::restore_gdp_anchor_with_page_table: invalid or duplicate physical page");
                }
            }
            validate_page_table_cross_slot(slot_id, target_pages, hdr.seq_len, "restore_gdp_anchor_with_page_table");
        }

        if (hdr.seq_len > cfg.max_seq ||
            uint64_t(hdr.seq_len) > uint64_t(target_pages.size()) * uint64_t(kDoryKvPageTokens)) {
            throw std::invalid_argument("Dory2Engine::restore_gdp_anchor: seq_len exceeds slot KV capacity");
        }

        // All validation passed — commit atomically (no throwing ops below)!
        if (new_pages != nullptr) {
            slots[slot_id].page_table = target_pages;
            sync_slot_page_table_to_gpu(slot_id);
        }

        // Zero entire slot first so unused recurrent slots [K .. max_loops-1] are deterministic
        zero_slot_gdp(slot_id);

        if (hdr.num_loops > 0u) {
            auto* conv_base = static_cast<uint8_t*>(gdp_conv_buf[0].contents) +
                              size_t(slot_id) * size_t(num_gdp_slots) * size_t(kDoryGdpConvStateBytes);
            auto* s_base = static_cast<uint8_t*>(gdp_s_buf.contents) +
                           size_t(slot_id) * size_t(num_gdp_slots) * size_t(kDoryGdpStateBytes);

            const uint8_t* src = blob.data() + sizeof(hdr);
            auto restore_vslot = [&](uint32_t v) {
                std::memcpy(conv_base + size_t(v) * size_t(kDoryGdpConvStateBytes), src, size_t(kDoryGdpConvStateBytes));
                src += kDoryGdpConvStateBytes;
                std::memcpy(s_base + size_t(v) * size_t(kDoryGdpStateBytes), src, size_t(kDoryGdpStateBytes));
                src += kDoryGdpStateBytes;
            };

            for (uint32_t i = 0; i < kDoryInputGdpCount; ++i) restore_vslot(i);
            for (uint32_t i = 0; i < uint32_t(hdr.num_loops) * kDoryRecGdpCount; ++i) restore_vslot(kDoryInputGdpCount + i);
            const uint32_t out_base = kDoryInputGdpCount + cfg.max_loops * kDoryRecGdpCount;
            for (uint32_t i = 0; i < kDoryOutputGdpCount; ++i) restore_vslot(out_base + i);
        }

        auto& sl = slots[slot_id];
        invalidate_verify_ring(slot_id);
        invalidate_draft_ring(slot_id);
        sl.conv_cur = 0u;
        sl.seq_len = hdr.seq_len;
        sl.active_num_loops = hdr.num_loops;
        if (bump_slot_epoch) {
            ++sl.slot_epoch;
            reset_slot_draft_internal(slot_id);
        } else {
            sl.draft_seq_len = 0u;
            sl.draft_conv_cur = 0u;
            sl.draft_catchup_pending = false;
            sl.draft_catchup_tok = 0;
            zero_slot_draft_gdp(slot_id);
        }
    }
};

// ============================================================================
// Public Dory2Engine Implementation
// ============================================================================

Dory2Engine::Dory2Engine() : impl_(std::make_unique<Impl>()) {}
Dory2Engine::~Dory2Engine() = default;

void Dory2Engine::load(const Dory2EngineConfig& cfg) {
    // Critical Review #3 P0.5: Atomic staging — construct & allocate everything into a fresh Impl
    // BEFORE swapping into impl_ so any failure leaves the previously live engine 100% intact!
    auto next = std::make_unique<Impl>();
    next->validate_config(cfg);
    next->cfg = cfg;
    next->ctx = std::make_unique<MetalContext>(cfg.metallib_path);
    next->loader.load(*next->ctx, cfg.model_dir, /*load_ple=*/false, /*ple_gpu_nocopy=*/false);
    next->bind_weights();

    next->has_tokenizer = false;
    if (cfg.load_tokenizer && std::filesystem::exists(cfg.model_dir / "tokenizer.json")) {
        next->tokenizer.load(cfg.model_dir);
        next->has_tokenizer = true;
    }

    next->kd = std::make_unique<DoryKernelDispatcher>(*next->ctx);
    next->allocate_buffers();
    if (cfg.enable_sparse_mlp_down) {
        next->ensure_sparse_mlp_down_built();
    }
    next->pool_generation = impl_->pool_generation + 1u;
    next->loaded = true;
    for (uint32_t s = 0; s < next->cfg.max_slots; ++s) {
        next->reset_slot_internal(s, /*reset_page_table=*/true);
    }

    impl_ = std::move(next);
}

void Dory2Engine::warmup(uint32_t num_loops) {
    impl_->require_loaded("warmup");
    const uint32_t k = (num_loops == 0u) ? impl_->cfg.default_num_loops : num_loops;
    if (k < 1u || k > impl_->cfg.max_loops) {
        throw std::invalid_argument("Dory2Engine::warmup: num_loops out of range");
    }
    const int32_t dummy = 1;
    int32_t argmax = 0;
    reset_slot(0u);
    forward(&dummy, 1u, nullptr, nullptr, &argmax, k, 0u, nullptr);
    reset_slot(0u);
}

const Dory2EngineConfig& Dory2Engine::config() const noexcept { return impl_->cfg; }
uint32_t Dory2Engine::num_gdp_slots() const noexcept { return impl_->num_gdp_slots; }
uint32_t Dory2Engine::num_kv_planes() const noexcept { return impl_->num_kv_planes; }
uint32_t Dory2Engine::kv_pages_per_slot() const noexcept { return impl_->kv_pages_per_slot; }
uint32_t Dory2Engine::kv_pool_pages() const noexcept { return impl_->kv_pool_pages; }
uint32_t Dory2Engine::draft_kv_pool_pages() const noexcept { return impl_->draft_kv_pool_pages; }
uint64_t Dory2Engine::kv_page_bytes() const noexcept { return impl_->kv_page_bytes; }
uint64_t Dory2Engine::pool_generation() const noexcept { return impl_->pool_generation; }
uint64_t Dory2Engine::engine_instance_id() const noexcept { return impl_->engine_instance_id; }

size_t Dory2Engine::kv_page_byte_size() const {
    return static_cast<size_t>(impl_->kv_page_bytes);
}

bool Dory2Engine::read_kv_page_bytes(uint32_t page_id, void* dst, size_t dst_bytes) const {
    if (!impl_->loaded || impl_->kv_pool_buf == nil || dst == nullptr) return false;
    if (page_id >= impl_->kv_pool_pages) return false;
    const uint64_t page_b = impl_->kv_page_bytes;
    if (page_b == 0u || dst_bytes != static_cast<size_t>(page_b)) return false;
    const uint64_t byte_off = uint64_t(page_id) * page_b;
    const uint64_t pool_len = static_cast<uint64_t>([impl_->kv_pool_buf length]);
    if (byte_off > pool_len || page_b > (pool_len - byte_off)) return false;

    if (impl_->kv_pool_buf.storageMode != MTLStorageModePrivate &&
        impl_->kv_pool_buf.contents != nullptr) {
        std::memcpy(dst, static_cast<const uint8_t*>(impl_->kv_pool_buf.contents) + byte_off, dst_bytes);
        return true;
    }

    impl_->ensure_kv_page_staging(page_b);
    id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)impl_->ctx->mtl_queue_raw();
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit copyFromBuffer:impl_->kv_pool_buf
                sourceOffset:static_cast<NSUInteger>(byte_off)
                    toBuffer:impl_->kv_page_staging_buf
           destinationOffset:0
                        size:static_cast<NSUInteger>(page_b)];
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            return false;
        }
    }
    std::memcpy(dst, impl_->kv_page_staging_buf.contents, dst_bytes);
    return true;
}

bool Dory2Engine::write_kv_page_bytes(uint32_t page_id, const void* src, size_t src_bytes) {
    if (!impl_->loaded || impl_->kv_pool_buf == nil || src == nullptr) return false;
    if (page_id >= impl_->kv_pool_pages) return false;
    const uint64_t page_b = impl_->kv_page_bytes;
    if (page_b == 0u || src_bytes != static_cast<size_t>(page_b)) return false;
    const uint64_t byte_off = uint64_t(page_id) * page_b;
    const uint64_t pool_len = static_cast<uint64_t>([impl_->kv_pool_buf length]);
    if (byte_off > pool_len || page_b > (pool_len - byte_off)) return false;

    if (impl_->kv_pool_buf.storageMode != MTLStorageModePrivate &&
        impl_->kv_pool_buf.contents != nullptr) {
        std::memcpy(static_cast<uint8_t*>(impl_->kv_pool_buf.contents) + byte_off, src, src_bytes);
    } else {
        impl_->ensure_kv_page_staging(page_b);
        std::memcpy(impl_->kv_page_staging_buf.contents, src, src_bytes);
        id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)impl_->ctx->mtl_queue_raw();
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            [blit copyFromBuffer:impl_->kv_page_staging_buf
                    sourceOffset:0
                        toBuffer:impl_->kv_pool_buf
               destinationOffset:static_cast<NSUInteger>(byte_off)
                            size:static_cast<NSUInteger>(page_b)];
            [blit endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            ++impl_->page_overwrite_epoch[page_id];
            const uint64_t seq = ++impl_->global_write_seq;
            impl_->page_pos_write_seq[page_id].fill(seq);
            if (!impl_->require_private_draft_page_table && page_id < impl_->draft_page_pos_write_seq.size()) {
                if (page_id < impl_->draft_page_epochs.size()) ++impl_->draft_page_epochs[page_id];
                impl_->draft_page_pos_write_seq[page_id].fill(seq);
            }
            if (cb.status != MTLCommandBufferStatusCompleted) {
                return false;
            }
        }
        return true;
    }

    ++impl_->page_overwrite_epoch[page_id];
    const uint64_t seq = ++impl_->global_write_seq;
    impl_->page_pos_write_seq[page_id].fill(seq);
    if (!impl_->require_private_draft_page_table && page_id < impl_->draft_page_pos_write_seq.size()) {
        if (page_id < impl_->draft_page_epochs.size()) ++impl_->draft_page_epochs[page_id];
        impl_->draft_page_pos_write_seq[page_id].fill(seq);
    }
    return true;
}

void Dory2Engine::clear_slot_page_table(uint32_t slot_id) {
    impl_->require_slot(slot_id, "clear_slot_page_table");
    auto& sl = impl_->slots[slot_id];
    const uint32_t prev_committed = (sl.seq_len + kDoryKvPageTokens - 1u) / kDoryKvPageTokens;
    for (uint32_t lp = 0; lp < prev_committed && lp < sl.page_table.size(); ++lp) {
        const uint32_t phys = sl.page_table[lp];
        if (phys < impl_->kv_pool_pages && !impl_->page_used_by_other_live_slot(phys, slot_id)) {
            ++impl_->page_overwrite_epoch[phys];
        }
    }
    sl.seq_len = 0u;
    sl.active_num_loops = 0u;
    sl.conv_cur = 0u;
    impl_->invalidate_verify_ring(slot_id);
    impl_->zero_slot_gdp(slot_id);
    impl_->reset_slot_draft_internal(slot_id);
    sl.page_table.clear();
    impl_->sync_slot_page_table_to_gpu(slot_id);
    ++sl.slot_epoch;
}

void Dory2Engine::replace_slot_page(uint32_t slot_id, size_t logical_page_idx, uint32_t new_page_id) {
    impl_->require_slot(slot_id, "replace_slot_page");
    auto& sl = impl_->slots[slot_id];
    if (logical_page_idx >= sl.page_table.size()) {
        throw std::out_of_range(
            "Dory2Engine::replace_slot_page: logical_page_idx=" + std::to_string(logical_page_idx) +
            " >= page_table.size()=" + std::to_string(sl.page_table.size()));
    }
    if (new_page_id >= impl_->kv_pool_pages) {
        throw std::invalid_argument(
            "Dory2Engine::replace_slot_page: new_page_id=" + std::to_string(new_page_id) +
            " >= kv_pool_pages=" + std::to_string(impl_->kv_pool_pages));
    }
    const uint32_t old_page_id = sl.page_table[logical_page_idx];
    if (old_page_id == new_page_id) return;

    for (size_t i = 0; i < sl.page_table.size(); ++i) {
        if (i != logical_page_idx && sl.page_table[i] == new_page_id) {
            throw std::invalid_argument(
                "Dory2Engine::replace_slot_page: duplicate physical page " + std::to_string(new_page_id));
        }
    }

    // Never allow mapping another live slot's active write page (even as read-only)!
    for (uint32_t o = 0; o < impl_->cfg.max_slots; ++o) {
        if (o == slot_id || impl_->slots[o].seq_len == 0u) continue;
        const auto& osl = impl_->slots[o];
        const uint32_t o_next_write_lp = osl.seq_len / kDoryKvPageTokens;
        if (o_next_write_lp < osl.page_table.size() && osl.page_table[o_next_write_lp] == new_page_id) {
            throw std::invalid_argument(
                "Dory2Engine::replace_slot_page: new_page_id=" + std::to_string(new_page_id) +
                " aliases live slot " + std::to_string(o) + " active write page");
        }
    }

    auto candidate = sl.page_table;
    candidate[logical_page_idx] = new_page_id;
    impl_->validate_page_table_cross_slot(slot_id, candidate, sl.seq_len, "replace_slot_page");

    sl.page_table[logical_page_idx] = new_page_id;
    impl_->invalidate_verify_ring(slot_id);
    if (!sl.has_private_draft_page_table) {
        impl_->invalidate_draft_ring(slot_id);
    }
    if (logical_page_idx < size_t(impl_->kv_pages_per_slot)) {
        auto* dst = static_cast<int32_t*>(impl_->page_table_buf.contents) +
                    size_t(slot_id) * size_t(impl_->kv_pages_per_slot);
        dst[logical_page_idx] = static_cast<int32_t>(new_page_id);
    }
    if (old_page_id < impl_->kv_pool_pages && !impl_->page_used_by_other_live_slot(old_page_id, slot_id)) {
        ++impl_->page_overwrite_epoch[old_page_id];
    }
}

void Dory2Engine::zero_inactive_kv_planes(uint32_t page_id, uint32_t active_num_loops) {
    impl_->require_loaded("zero_inactive_kv_planes");
    if (page_id >= impl_->kv_pool_pages) {
        throw std::invalid_argument(
            "Dory2Engine::zero_inactive_kv_planes: page_id=" + std::to_string(page_id) +
            " >= kv_pool_pages=" + std::to_string(impl_->kv_pool_pages));
    }
    if (active_num_loops < 1u || active_num_loops > impl_->cfg.max_loops) {
        throw std::invalid_argument(
            "Dory2Engine::zero_inactive_kv_planes: active_num_loops=" + std::to_string(active_num_loops) +
            " out of range [1, " + std::to_string(impl_->cfg.max_loops) + "]");
    }
    if (impl_->cfg.kv_mode != Dory2KvMode::PerLoop || active_num_loops >= impl_->cfg.max_loops) {
        return;
    }

    const uint32_t first_inactive = kDoryInputGqaCount + active_num_loops * kDoryRecGqaCount;
    const uint32_t end_inactive   = kDoryInputGqaCount + impl_->cfg.max_loops * kDoryRecGqaCount;
    const uint64_t plane_bytes = (impl_->cfg.kv_quant == DoryKvQuant::Q8_0_G64)
        ? kDoryKvQ8PlaneBytes
        : kDoryKvBf16PlaneBytes;
    const uint64_t off = uint64_t(page_id) * impl_->kv_page_bytes + uint64_t(first_inactive) * plane_bytes;
    const uint64_t len = uint64_t(end_inactive - first_inactive) * plane_bytes;
    const uint64_t pool_len = static_cast<uint64_t>([impl_->kv_pool_buf length]);
    if (off > pool_len || len > (pool_len - off)) {
        throw std::runtime_error("Dory2Engine::zero_inactive_kv_planes: computed byte range exceeds kv_pool_buf");
    }

    auto mark_page_mutated = [&]() {
        ++impl_->page_overwrite_epoch[page_id];
        const uint64_t seq = ++impl_->global_write_seq;
        impl_->page_pos_write_seq[page_id].fill(seq);
        if (!impl_->require_private_draft_page_table && page_id < impl_->draft_page_pos_write_seq.size()) {
            if (page_id < impl_->draft_page_epochs.size()) ++impl_->draft_page_epochs[page_id];
            impl_->draft_page_pos_write_seq[page_id].fill(seq);
        }
    };

    if (impl_->kv_pool_buf.storageMode != MTLStorageModePrivate &&
        impl_->kv_pool_buf.contents != nullptr) {
        std::memset(static_cast<uint8_t*>(impl_->kv_pool_buf.contents) + off, 0, static_cast<size_t>(len));
        mark_page_mutated();
        return;
    }

    id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)impl_->ctx->mtl_queue_raw();
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit fillBuffer:impl_->kv_pool_buf
                   range:NSMakeRange(static_cast<NSUInteger>(off), static_cast<NSUInteger>(len))
                   value:0];
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        mark_page_mutated();
        if (cb.status != MTLCommandBufferStatusCompleted) {
            std::string msg = cb.error ? cb.error.localizedDescription.UTF8String : "unknown";
            throw std::runtime_error("Dory2Engine::zero_inactive_kv_planes Metal blit failed: " + msg);
        }
    }
}

void Dory2Engine::set_slot_draft_page_table(uint32_t slot_id, const std::vector<uint32_t>& pages) {
    impl_->require_slot(slot_id, "set_slot_draft_page_table");
    auto& sl = impl_->slots[slot_id];
    if (pages.size() > impl_->kv_pages_per_slot) {
        throw std::invalid_argument(
            "Dory2Engine::set_slot_draft_page_table: pages.size()=" + std::to_string(pages.size()) +
            " exceeds kv_pages_per_slot=" + std::to_string(impl_->kv_pages_per_slot));
    }
    if (uint64_t(pages.size()) * uint64_t(kDoryKvPageTokens) < uint64_t(sl.draft_seq_len)) {
        throw std::invalid_argument(
            "Dory2Engine::set_slot_draft_page_table: mapped capacity < live draft_seq_len=" +
            std::to_string(sl.draft_seq_len));
    }

    std::unordered_set<uint32_t> seen;
    seen.reserve(pages.size());
    for (uint32_t pid : pages) {
        if (pid >= impl_->draft_kv_pool_pages) {
            throw std::invalid_argument(
                "Dory2Engine::set_slot_draft_page_table: page_id=" + std::to_string(pid) +
                " >= draft_kv_pool_pages=" + std::to_string(impl_->draft_kv_pool_pages));
        }
        if (!seen.insert(pid).second) {
            throw std::invalid_argument(
                "Dory2Engine::set_slot_draft_page_table: duplicate draft page_id=" + std::to_string(pid));
        }
    }

    // Strict cross-slot exclusivity: no other slot may own any page in `pages`!
    for (uint32_t o = 0; o < impl_->cfg.max_slots; ++o) {
        if (o == slot_id || !impl_->slots[o].has_private_draft_page_table) continue;
        for (uint32_t opid : impl_->slots[o].draft_page_table) {
            if (seen.count(opid) > 0u) {
                throw std::invalid_argument(
                    "Dory2Engine::set_slot_draft_page_table: draft page_id=" + std::to_string(opid) +
                    " already owned by slot " + std::to_string(o));
            }
        }
    }

    impl_->ensure_draft_buffers();

    // Bump draft_page_epochs for newly attached, detached, or repositioned pages
    const auto& old_pages = sl.draft_page_table;
    std::unordered_set<uint32_t> bumped;
    bumped.reserve(old_pages.size() + pages.size());
    for (size_t lp = 0; lp < old_pages.size(); ++lp) {
        const uint32_t opid = old_pages[lp];
        if (lp >= pages.size() || pages[lp] != opid) {
            if (opid < impl_->draft_page_epochs.size() && bumped.insert(opid).second) {
                ++impl_->draft_page_epochs[opid];
            }
        }
    }
    for (size_t lp = 0; lp < pages.size(); ++lp) {
        const uint32_t npid = pages[lp];
        if (lp >= old_pages.size() || old_pages[lp] != npid) {
            if (npid < impl_->draft_page_epochs.size() && bumped.insert(npid).second) {
                ++impl_->draft_page_epochs[npid];
            }
        }
    }

    sl.draft_page_table = pages;
    sl.has_private_draft_page_table = true;
    impl_->invalidate_draft_ring(slot_id);
    impl_->sync_slot_draft_page_table_to_gpu(slot_id);
}

void Dory2Engine::clear_slot_draft_page_table(uint32_t slot_id) {
    impl_->require_slot(slot_id, "clear_slot_draft_page_table");
    impl_->clear_slot_draft_page_table_internal(slot_id);
}

void Dory2Engine::reset_slot_draft(uint32_t slot_id) {
    impl_->require_slot(slot_id, "reset_slot_draft");
    impl_->reset_slot_draft_internal(slot_id);
}

void Dory2Engine::set_kv_mode(Dory2KvMode mode) {
    impl_->require_loaded("set_kv_mode");
    if (impl_->cfg.kv_mode == mode) return;
    // Critical Review #3 P0.5: Atomic KV pool reallocation — stage new buffer BEFORE mutating live state!
    id<MTLDevice> dev = (__bridge id<MTLDevice>)impl_->ctx->mtl_device_raw();
    const uint32_t new_planes = (mode == Dory2KvMode::PerLoop)
        ? (kDoryInputGqaCount + kDoryRecGqaCount * impl_->cfg.max_loops + kDoryOutputGqaCount)
        : (kDoryInputGqaCount + kDoryRecGqaCount + kDoryOutputGqaCount);
    const uint64_t new_page_bytes = dory_kv_page_bytes(new_planes, impl_->cfg.kv_quant);
    uint64_t total_bytes = 0;
    if (__builtin_mul_overflow(uint64_t(impl_->kv_pool_pages), new_page_bytes, &total_bytes)) {
        throw std::runtime_error("Dory2Engine::set_kv_mode: integer overflow sizing new KV pool");
    }
    id<MTLBuffer> new_pool = alloc_private(dev, total_bytes);

    // Commit atomically ONLY after allocation succeeded!
    impl_->cfg.kv_mode = mode;
    impl_->num_kv_planes = new_planes;
    impl_->kv_page_bytes = new_page_bytes;
    impl_->kv_pool_buf = new_pool;
    impl_->kv_page_staging_buf = nil;
    impl_->kv_page_staging_bytes = 0u;
    ++impl_->pool_generation;
    const uint64_t seq = ++impl_->global_write_seq;
    for (uint32_t p = 0; p < impl_->kv_pool_pages; ++p) {
        ++impl_->page_overwrite_epoch[p];
        impl_->page_pos_write_seq[p].fill(seq);
    }
    for (uint32_t p = 0; p < impl_->draft_kv_pool_pages; ++p) {
        if (p < impl_->draft_page_epochs.size()) ++impl_->draft_page_epochs[p];
        if (p < impl_->draft_page_pos_write_seq.size()) impl_->draft_page_pos_write_seq[p].fill(seq);
    }
    reset_all_slots();
}

void Dory2Engine::set_use_wy_prefill(bool enable) noexcept {
    impl_->cfg.use_wy_prefill = enable;
}

void Dory2Engine::set_sparse_mlp_down(bool enable) {
    impl_->require_loaded("set_sparse_mlp_down");
    if (enable) {
        impl_->ensure_sparse_mlp_down_built();
    }
    impl_->cfg.enable_sparse_mlp_down = enable;
}

void Dory2Engine::set_int8_prefill(bool enable) noexcept {
    impl_->cfg.enable_int8_prefill = enable;
}

void Dory2Engine::set_loop_draft(bool enable, uint32_t draft_k) {
    impl_->require_loaded("set_loop_draft");
    if (draft_k < 1u || draft_k > kDoryMaxDraftK) {
        throw std::invalid_argument("Dory2Engine::set_loop_draft: draft_k must be in [1, 4]");
    }
    if (enable && impl_->cfg.kv_mode != Dory2KvMode::PerLoop) {
        throw std::invalid_argument("Dory2Engine::set_loop_draft: loop_draft requires per_loop KV mode");
    }
    if (enable) {
        impl_->ensure_draft_buffers();
    }
    impl_->cfg.enable_loop_draft = enable;
    impl_->cfg.loop_draft_k = draft_k;
}

void Dory2Engine::reset_slot(uint32_t slot_id) {
    impl_->require_slot(slot_id, "reset_slot");
    impl_->reset_slot_internal(slot_id, /*reset_page_table=*/false);
}

void Dory2Engine::reset_all_slots() {
    impl_->require_loaded("reset_all_slots");
    for (uint32_t s = 0; s < impl_->cfg.max_slots; ++s) {
        impl_->reset_slot_internal(s, /*reset_page_table=*/true);
    }
}

uint32_t Dory2Engine::slot_seq_len(uint32_t slot_id) const {
    impl_->require_slot(slot_id, "slot_seq_len");
    return impl_->slots[slot_id].seq_len;
}

uint32_t Dory2Engine::slot_draft_seq_len(uint32_t slot_id) const {
    impl_->require_slot(slot_id, "slot_draft_seq_len");
    const auto& sl = impl_->slots[slot_id];
    return sl.draft_seq_len + (sl.draft_catchup_pending ? 1u : 0u);
}

uint32_t Dory2Engine::slot_active_num_loops(uint32_t slot_id) const {
    impl_->require_slot(slot_id, "slot_active_num_loops");
    return impl_->slots[slot_id].active_num_loops;
}

void Dory2Engine::set_slot_num_loops(uint32_t slot_id, uint32_t num_loops) {
    impl_->require_slot(slot_id, "set_slot_num_loops");
    if (num_loops < 1u || num_loops > impl_->cfg.max_loops) {
        throw std::invalid_argument("Dory2Engine::set_slot_num_loops: num_loops out of range");
    }
    auto& sl = impl_->slots[slot_id];
    if (sl.seq_len > 0u && sl.active_num_loops != num_loops) {
        impl_->reset_slot_internal(slot_id, /*reset_page_table=*/false);
    } else if (sl.active_num_loops != num_loops) {
        impl_->invalidate_verify_ring(slot_id);
    }
    sl.active_num_loops = num_loops;
}

void Dory2Engine::set_slot_page_table(uint32_t slot_id, const std::vector<uint32_t>& pages) {
    impl_->require_slot(slot_id, "set_slot_page_table");
    const auto& sl = impl_->slots[slot_id];
    if (pages.size() > impl_->kv_pages_per_slot ||
        uint64_t(pages.size()) * uint64_t(kDoryKvPageTokens) < uint64_t(sl.seq_len)) {
        throw std::invalid_argument("Dory2Engine::set_slot_page_table: invalid page_table length");
    }
    std::unordered_set<uint32_t> seen;
    seen.reserve(pages.size());
    for (uint32_t p : pages) {
        if (p >= impl_->kv_pool_pages || !seen.insert(p).second) {
            throw std::invalid_argument("Dory2Engine::set_slot_page_table: invalid or duplicate physical page");
        }
    }
    impl_->validate_page_table_cross_slot(slot_id, pages, sl.seq_len, "set_slot_page_table");
    impl_->slots[slot_id].page_table = pages;
    impl_->invalidate_verify_ring(slot_id);
    if (!impl_->slots[slot_id].has_private_draft_page_table) {
        impl_->invalidate_draft_ring(slot_id);
    }
    impl_->sync_slot_page_table_to_gpu(slot_id);
}

const std::vector<uint32_t>& Dory2Engine::slot_page_table(uint32_t slot_id) const {
    impl_->require_slot(slot_id, "slot_page_table");
    return impl_->slots[slot_id].page_table;
}

std::vector<uint8_t> Dory2Engine::capture_gdp_anchor(uint32_t slot_id) const {
    impl_->require_slot(slot_id, "capture_gdp_anchor");
    const auto& sl = impl_->slots[slot_id];
    const uint32_t k = sl.active_num_loops; // 0 if empty/unset slot, else 1..max_loops
    const uint16_t active_gdp = (k == 0u)
        ? uint16_t(0u)
        : static_cast<uint16_t>(kDoryInputGdpCount + k * kDoryRecGdpCount + kDoryOutputGdpCount);
    const uint64_t slot_elem_bytes = kDoryGdpConvStateBytes + kDoryGdpStateBytes;
    const uint64_t payload_bytes = uint64_t(active_gdp) * slot_elem_bytes;

    std::vector<uint8_t> blob(sizeof(Dory2GdpAnchorHeader) + static_cast<size_t>(payload_bytes));
    Dory2GdpAnchorHeader hdr{};
    hdr.magic = kDory2GdpAnchorMagic;
    hdr.version = kDory2GdpAnchorVersion;
    hdr.num_loops = static_cast<uint8_t>(k);
    hdr.kv_mode = static_cast<uint8_t>(impl_->cfg.kv_mode);
    hdr.num_gdp_slots = active_gdp;
    hdr.seq_len = sl.seq_len;
    hdr.payload_bytes = payload_bytes;
    hdr.kv_quant = static_cast<uint8_t>(impl_->cfg.kv_quant);
    hdr.reserved0 = 0u;
    hdr.page_size = static_cast<uint16_t>(kDoryKvPageTokens);
    hdr.reserved1 = 0u;
    std::memcpy(hdr.content_blake3, impl_->model_blake3, sizeof(hdr.content_blake3));
    std::memcpy(blob.data(), &hdr, sizeof(hdr));

    if (k == 0u) {
        return blob;
    }

    const auto* conv_base = static_cast<const uint8_t*>(impl_->gdp_conv_buf[sl.conv_cur].contents) +
                            size_t(slot_id) * size_t(impl_->num_gdp_slots) * size_t(kDoryGdpConvStateBytes);
    const auto* s_base = static_cast<const uint8_t*>(impl_->gdp_s_buf.contents) +
                         size_t(slot_id) * size_t(impl_->num_gdp_slots) * size_t(kDoryGdpStateBytes);

    uint8_t* dst = blob.data() + sizeof(hdr);
    auto copy_vslot = [&](uint32_t v) {
        std::memcpy(dst, conv_base + size_t(v) * size_t(kDoryGdpConvStateBytes), size_t(kDoryGdpConvStateBytes));
        dst += kDoryGdpConvStateBytes;
        std::memcpy(dst, s_base + size_t(v) * size_t(kDoryGdpStateBytes), size_t(kDoryGdpStateBytes));
        dst += kDoryGdpStateBytes;
    };

    // Input (0..5) + Active Recurrent (6 .. 6 + 11*K - 1) + Output (6 + 11*max_loops .. +5)
    for (uint32_t i = 0; i < kDoryInputGdpCount; ++i) copy_vslot(i);
    for (uint32_t i = 0; i < k * kDoryRecGdpCount; ++i) copy_vslot(kDoryInputGdpCount + i);
    const uint32_t out_base = kDoryInputGdpCount + impl_->cfg.max_loops * kDoryRecGdpCount;
    for (uint32_t i = 0; i < kDoryOutputGdpCount; ++i) copy_vslot(out_base + i);

    return blob;
}

void Dory2Engine::restore_gdp_anchor(uint32_t slot_id, std::span<const uint8_t> blob) {
    impl_->restore_gdp_anchor_internal(slot_id, blob, /*bump_slot_epoch=*/true, /*new_pages=*/nullptr);
}

void Dory2Engine::restore_gdp_anchor_with_page_table(
    uint32_t slot_id,
    std::span<const uint8_t> blob,
    const std::vector<uint32_t>& pages
) {
    impl_->restore_gdp_anchor_internal(slot_id, blob, /*bump_slot_epoch=*/true, &pages);
}

Dory2SlotSnapshot Dory2Engine::snapshot_slot_state(uint32_t slot_id) const {
    impl_->require_slot(slot_id, "snapshot_slot_state");
    const auto& sl = impl_->slots[slot_id];
    Dory2SlotSnapshot snap;
    snap.slot_id = slot_id;
    snap.seq_len = sl.seq_len;
    snap.active_num_loops = sl.active_num_loops; // Preserve 0 on empty slot (P0.3)!
    snap.kv_mode = impl_->cfg.kv_mode;
    snap.kv_quant = impl_->cfg.kv_quant;
    snap.pool_generation = impl_->pool_generation;
    snap.engine_instance_id = impl_->engine_instance_id;
    snap.slot_epoch = sl.slot_epoch;
    snap.snapshot_write_seq = impl_->global_write_seq;
    snap.page_table = sl.page_table;
    const uint32_t committed_pages = (sl.seq_len + kDoryKvPageTokens - 1u) / kDoryKvPageTokens;
    snap.page_epochs.resize(committed_pages);
    for (uint32_t lp = 0; lp < committed_pages; ++lp) {
        const uint32_t p = sl.page_table[lp];
        snap.page_epochs[lp] = impl_->page_overwrite_epoch[p];
    }
    snap.gdp_anchor = capture_gdp_anchor(slot_id);
    snap.draft_epoch = sl.draft_epoch;
    snap.has_private_draft_page_table = sl.has_private_draft_page_table;
    snap.draft_page_table = sl.draft_page_table;
    if (sl.has_private_draft_page_table) {
        snap.draft_page_epochs.resize(sl.draft_page_table.size());
        for (size_t lp = 0; lp < sl.draft_page_table.size(); ++lp) {
            const uint32_t dp = sl.draft_page_table[lp];
            snap.draft_page_epochs[lp] = impl_->draft_page_epochs[dp];
        }
    }

    // P0.3: Preserve active speculative draft recurrent state & deferred catch-up metadata!
    if ((sl.draft_seq_len > 0u || sl.draft_catchup_pending) &&
        impl_->draft_gdp_s_buf != nil && impl_->draft_gdp_conv_buf[sl.draft_conv_cur] != nil) {
        snap.has_draft_state = true;
        snap.draft_seq_len = sl.draft_seq_len;
        snap.draft_catchup_pending = sl.draft_catchup_pending;
        snap.draft_catchup_tok = sl.draft_catchup_tok;
        const size_t per_vslot = size_t(kDoryGdpConvStateBytes) + size_t(kDoryGdpStateBytes);
        snap.draft_gdp_state.resize(size_t(kDoryDraftGdpSlots) * per_vslot);
        const auto* dconv_base =
            static_cast<const uint8_t*>(impl_->draft_gdp_conv_buf[sl.draft_conv_cur].contents) +
            size_t(slot_id) * size_t(kDoryDraftGdpSlots) * size_t(kDoryGdpConvStateBytes);
        const auto* ds_base =
            static_cast<const uint8_t*>(impl_->draft_gdp_s_buf.contents) +
            size_t(slot_id) * size_t(kDoryDraftGdpSlots) * size_t(kDoryGdpStateBytes);
        uint8_t* dst = snap.draft_gdp_state.data();
        for (uint32_t v = 0; v < kDoryDraftGdpSlots; ++v) {
            std::memcpy(dst, dconv_base + size_t(v) * size_t(kDoryGdpConvStateBytes), size_t(kDoryGdpConvStateBytes));
            dst += kDoryGdpConvStateBytes;
            std::memcpy(dst, ds_base + size_t(v) * size_t(kDoryGdpStateBytes), size_t(kDoryGdpStateBytes));
            dst += kDoryGdpStateBytes;
        }
    }
    return snap;
}

void Dory2Engine::rollback_slot_state(uint32_t slot_id, const Dory2SlotSnapshot& snap) {
    impl_->require_slot(slot_id, "rollback_slot_state");
    if (snap.engine_instance_id == 0u || snap.engine_instance_id != impl_->engine_instance_id) {
        throw std::invalid_argument(
            "Dory2Engine::rollback_slot_state: snapshot engine_instance_id=" +
            std::to_string(snap.engine_instance_id) + " != live=" +
            std::to_string(impl_->engine_instance_id));
    }
    if (snap.pool_generation == 0u || snap.pool_generation != impl_->pool_generation) {
        throw std::invalid_argument(
            "Dory2Engine::rollback_slot_state: stale snapshot pool_generation=" +
            std::to_string(snap.pool_generation) + " != live=" + std::to_string(impl_->pool_generation));
    }
    if (snap.slot_id != slot_id) {
        throw std::invalid_argument(
            "Dory2Engine::rollback_slot_state: snapshot slot_id=" + std::to_string(snap.slot_id) +
            " != target slot_id=" + std::to_string(slot_id));
    }
    const auto& live_sl = impl_->slots[slot_id];
    if (snap.slot_epoch == 0u || snap.slot_epoch != live_sl.slot_epoch) {
        throw std::invalid_argument(
            "Dory2Engine::rollback_slot_state: stale snapshot slot_epoch=" +
            std::to_string(snap.slot_epoch) + " != live=" + std::to_string(live_sl.slot_epoch));
    }
    if (snap.kv_mode != impl_->cfg.kv_mode || snap.kv_quant != impl_->cfg.kv_quant) {
        throw std::invalid_argument("Dory2Engine::rollback_slot_state: snapshot kv_mode/kv_quant mismatch");
    }
    if (snap.active_num_loops > impl_->cfg.max_loops ||
        (snap.active_num_loops == 0u && snap.seq_len != 0u)) {
        throw std::invalid_argument("Dory2Engine::rollback_slot_state: invalid snapshot active_num_loops/seq_len");
    }
    // Validate page table bounds, uniqueness, page epochs, per-position write integrity,
    // AND cross-slot non-aliasing BEFORE mutating ANY state!
    if (snap.page_table.size() > impl_->kv_pages_per_slot ||
        uint64_t(snap.page_table.size()) * uint64_t(kDoryKvPageTokens) < uint64_t(snap.seq_len)) {
        throw std::invalid_argument("Dory2Engine::rollback_slot_state: invalid snapshot page_table");
    }
    std::unordered_set<uint32_t> seen;
    seen.reserve(snap.page_table.size());
    for (uint32_t p : snap.page_table) {
        if (p >= impl_->kv_pool_pages || !seen.insert(p).second) {
            throw std::invalid_argument("Dory2Engine::rollback_slot_state: invalid or duplicate page in snapshot");
        }
    }
    const uint32_t committed_pages = (snap.seq_len + kDoryKvPageTokens - 1u) / kDoryKvPageTokens;
    if (snap.page_epochs.size() != committed_pages) {
        throw std::invalid_argument(
            "Dory2Engine::rollback_slot_state: snapshot page_epochs count mismatch");
    }
    for (uint32_t lp = 0; lp < committed_pages; ++lp) {
        const uint32_t p = snap.page_table[lp];
        if (lp >= live_sl.page_table.size() || live_sl.page_table[lp] != p) {
            throw std::invalid_argument(
                "Dory2Engine::rollback_slot_state: committed logical page " + std::to_string(lp) +
                " mapping changed since snapshot");
        }
        if (impl_->page_overwrite_epoch[p] != snap.page_epochs[lp]) {
            throw std::invalid_argument(
                "Dory2Engine::rollback_slot_state: committed physical page " + std::to_string(p) +
                " epoch invalidated since snapshot");
        }
        const uint32_t valid_in_page =
            ((lp + 1u) * kDoryKvPageTokens <= snap.seq_len)
                ? kDoryKvPageTokens
                : (snap.seq_len - lp * kDoryKvPageTokens);
        const auto& pos_seqs = impl_->page_pos_write_seq[p];
        for (uint32_t off = 0; off < valid_in_page; ++off) {
            if (pos_seqs[off] > snap.snapshot_write_seq) {
                throw std::invalid_argument(
                    "Dory2Engine::rollback_slot_state: committed KV position (" + std::to_string(p) +
                    "," + std::to_string(off) + ") overwritten since snapshot");
            }
        }
    }
    impl_->validate_page_table_cross_slot(slot_id, snap.page_table, snap.seq_len, "rollback_slot_state");

    if (snap.gdp_anchor.size() < sizeof(Dory2GdpAnchorHeader)) {
        throw std::invalid_argument("Dory2Engine::rollback_slot_state: invalid gdp_anchor");
    }
    Dory2GdpAnchorHeader hdr{};
    std::memcpy(&hdr, snap.gdp_anchor.data(), sizeof(hdr));
    if (hdr.num_loops != snap.active_num_loops || hdr.seq_len != snap.seq_len) {
        throw std::invalid_argument("Dory2Engine::rollback_slot_state: snapshot metadata disagrees with gdp_anchor");
    }

    if (snap.draft_epoch == 0u || snap.draft_epoch != live_sl.draft_epoch) {
        throw std::invalid_argument(
            "Dory2Engine::rollback_slot_state: stale snapshot draft_epoch=" +
            std::to_string(snap.draft_epoch) + " != live=" + std::to_string(live_sl.draft_epoch));
    }
    if (snap.has_private_draft_page_table != live_sl.has_private_draft_page_table) {
        throw std::invalid_argument(
            "Dory2Engine::rollback_slot_state: private draft_page_table ownership changed since snapshot");
    }
    if (snap.has_private_draft_page_table) {
        if (snap.draft_page_table.size() > impl_->kv_pages_per_slot ||
            snap.draft_page_epochs.size() != snap.draft_page_table.size()) {
            throw std::invalid_argument(
                "Dory2Engine::rollback_slot_state: invalid snapshot draft_page_table/draft_page_epochs");
        }
        std::unordered_set<uint32_t> seen_draft;
        seen_draft.reserve(snap.draft_page_table.size());
        for (size_t lp = 0; lp < snap.draft_page_table.size(); ++lp) {
            const uint32_t dp = snap.draft_page_table[lp];
            if (dp >= impl_->draft_kv_pool_pages || !seen_draft.insert(dp).second) {
                throw std::invalid_argument(
                    "Dory2Engine::rollback_slot_state: invalid or duplicate draft page in snapshot");
            }
            if (lp >= live_sl.draft_page_table.size() || live_sl.draft_page_table[lp] != dp) {
                throw std::invalid_argument(
                    "Dory2Engine::rollback_slot_state: draft logical page " + std::to_string(lp) +
                    " mapping changed since snapshot");
            }
            if (impl_->draft_page_epochs[dp] != snap.draft_page_epochs[lp]) {
                throw std::invalid_argument(
                    "Dory2Engine::rollback_slot_state: draft physical page " + std::to_string(dp) +
                    " epoch invalidated since snapshot");
            }
        }
        for (uint32_t o = 0; o < impl_->cfg.max_slots; ++o) {
            if (o == slot_id || !impl_->slots[o].has_private_draft_page_table) continue;
            for (uint32_t opid : impl_->slots[o].draft_page_table) {
                if (seen_draft.count(opid) > 0u) {
                    throw std::invalid_argument(
                        "Dory2Engine::rollback_slot_state: draft page " + std::to_string(opid) +
                        " owned by another slot " + std::to_string(o));
                }
            }
        }
    } else {
        if (!snap.draft_page_table.empty() || !snap.draft_page_epochs.empty()) {
            throw std::invalid_argument(
                "Dory2Engine::rollback_slot_state: unexpected draft_page_table when has_private_draft_page_table==false");
        }
    }

    if (snap.has_draft_state) {
        if (impl_->require_private_draft_page_table && !snap.has_private_draft_page_table) {
            throw std::invalid_argument(
                "Dory2Engine::rollback_slot_state: snapshot missing required private draft_page_table");
        }
        const size_t exp_draft_bytes =
            size_t(kDoryDraftGdpSlots) * (size_t(kDoryGdpConvStateBytes) + size_t(kDoryGdpStateBytes));
        if (snap.draft_gdp_state.size() != exp_draft_bytes) {
            throw std::invalid_argument("Dory2Engine::rollback_slot_state: invalid draft_gdp_state payload size");
        }
        const uint32_t logical_draft_len = snap.draft_seq_len + (snap.draft_catchup_pending ? 1u : 0u);
        if (logical_draft_len != snap.seq_len) {
            throw std::invalid_argument("Dory2Engine::rollback_slot_state: draft_seq_len disagrees with snapshot seq_len");
        }
        const auto& draft_pt = snap.has_private_draft_page_table ? snap.draft_page_table : snap.page_table;
        if (uint64_t(draft_pt.size()) * uint64_t(kDoryKvPageTokens) < uint64_t(snap.draft_seq_len)) {
            throw std::invalid_argument("Dory2Engine::rollback_slot_state: draft_page_table capacity < draft_seq_len");
        }
        const uint32_t committed_draft_pages =
            (snap.draft_seq_len + kDoryKvPageTokens - 1u) / kDoryKvPageTokens;
        for (uint32_t lp = 0; lp < committed_draft_pages; ++lp) {
            const uint32_t dp = draft_pt[lp];
            const uint32_t valid_in_page =
                ((lp + 1u) * kDoryKvPageTokens <= snap.draft_seq_len)
                    ? kDoryKvPageTokens
                    : (snap.draft_seq_len - lp * kDoryKvPageTokens);
            const auto& dpos_seqs = impl_->draft_page_pos_write_seq[dp];
            for (uint32_t off = 0; off < valid_in_page; ++off) {
                if (dpos_seqs[off] > snap.snapshot_write_seq) {
                    throw std::invalid_argument(
                        "Dory2Engine::rollback_slot_state: committed draft KV position (" +
                        std::to_string(dp) + "," + std::to_string(off) + ") overwritten since snapshot");
                }
            }
        }
        impl_->ensure_draft_buffers();
    }

    // Atomic validation + restore (zero state mutation on any exception)!
    impl_->restore_gdp_anchor_internal(slot_id, snap.gdp_anchor, /*bump_slot_epoch=*/false, &snap.page_table);

    if (snap.has_private_draft_page_table) {
        auto& sl = impl_->slots[slot_id];
        if (sl.draft_page_table.size() > snap.draft_page_table.size()) {
            for (size_t lp = snap.draft_page_table.size(); lp < sl.draft_page_table.size(); ++lp) {
                const uint32_t detached = sl.draft_page_table[lp];
                if (detached < impl_->draft_page_epochs.size()) {
                    ++impl_->draft_page_epochs[detached];
                }
            }
            sl.draft_page_table = snap.draft_page_table;
            impl_->sync_slot_draft_page_table_to_gpu(slot_id);
        }
    }

    if (snap.has_draft_state) {
        auto* dconv_base =
            static_cast<uint8_t*>(impl_->draft_gdp_conv_buf[0].contents) +
            size_t(slot_id) * size_t(kDoryDraftGdpSlots) * size_t(kDoryGdpConvStateBytes);
        auto* ds_base =
            static_cast<uint8_t*>(impl_->draft_gdp_s_buf.contents) +
            size_t(slot_id) * size_t(kDoryDraftGdpSlots) * size_t(kDoryGdpStateBytes);
        const uint8_t* src = snap.draft_gdp_state.data();
        for (uint32_t v = 0; v < kDoryDraftGdpSlots; ++v) {
            std::memcpy(dconv_base + size_t(v) * size_t(kDoryGdpConvStateBytes), src, size_t(kDoryGdpConvStateBytes));
            src += kDoryGdpConvStateBytes;
            std::memcpy(ds_base + size_t(v) * size_t(kDoryGdpStateBytes), src, size_t(kDoryGdpStateBytes));
            src += kDoryGdpStateBytes;
        }
        auto& sl = impl_->slots[slot_id];
        sl.draft_seq_len = snap.draft_seq_len;
        sl.draft_conv_cur = 0u;
        sl.draft_catchup_pending = snap.draft_catchup_pending;
        sl.draft_catchup_tok = snap.draft_catchup_tok;
    }
}

void Dory2Engine::forward(
    const int32_t* token_ids,
    uint32_t M,
    float* out_logits_last,
    float* out_logits_all,
    int32_t* out_argmax_last,
    uint32_t num_loops,
    uint32_t slot_id,
    const Dory2ParityHooks* parity_hooks
) {
    impl_->require_slot(slot_id, "forward");
    if (M == 0u) return;
    if (token_ids == nullptr) {
        throw std::invalid_argument("Dory2Engine::forward: null token_ids");
    }

    const uint32_t eff_loops = impl_->resolve_and_validate_loops(num_loops, slot_id, "forward");
    auto& sl = impl_->slots[slot_id];

    // Cache invalidation invariant: NEVER silently reuse mismatched-K state!
    if (sl.seq_len > 0u && sl.active_num_loops != eff_loops) {
        impl_->reset_slot_internal(slot_id, /*reset_page_table=*/false);
    }
    sl.active_num_loops = eff_loops;

    // Validate full request capacity & cross-slot writable page ownership upfront!
    impl_->require_slot_capacity(slot_id, M, "forward");
    impl_->validate_writable_pages_single(slot_id, sl.seq_len, M, "forward");

    uint32_t off = 0u;
    while (off < M) {
        const uint32_t chunk = std::min(impl_->max_m, M - off);
        const bool is_last = (off + chunk == M);
        float* chunk_all = out_logits_all
                               ? (out_logits_all + size_t(off) * size_t(kDoryVocabSize))
                               : nullptr;
        impl_->run_forward_chunk(
            token_ids + off,
            chunk,
            eff_loops,
            slot_id,
            is_last && (out_logits_last != nullptr),
            out_logits_all != nullptr,
            is_last && (out_argmax_last != nullptr),
            is_last ? out_logits_last : nullptr,
            chunk_all,
            is_last ? out_argmax_last : nullptr,
            parity_hooks
        );
        off += chunk;
    }
}

void Dory2Engine::decode_batch_m1(
    std::span<const Dory2BatchSlotInput> inputs,
    uint32_t num_loops,
    int32_t* out_argmax_ids,
    float* out_logits_all
) {
    impl_->require_loaded("decode_batch_m1");
    if (inputs.empty()) return;
    if (inputs.size() > impl_->cfg.max_slots) {
        throw std::invalid_argument("Dory2Engine::decode_batch_m1: batch size exceeds max_slots");
    }
    if (num_loops < 1u || num_loops > impl_->cfg.max_loops) {
        throw std::invalid_argument("Dory2Engine::decode_batch_m1: num_loops out of range");
    }

    const uint32_t C = static_cast<uint32_t>(inputs.size());
    std::unordered_set<uint32_t> seen_slots;
    seen_slots.reserve(C);
    uint32_t max_seq_len_batch = 0u;

    for (uint32_t i = 0; i < C; ++i) {
        const uint32_t sid = inputs[i].slot_id;
        impl_->require_slot(sid, "decode_batch_m1");
        if (!seen_slots.insert(sid).second) {
            throw std::invalid_argument("Dory2Engine::decode_batch_m1: duplicate slot_id in batch");
        }
        const auto& sl = impl_->slots[sid];
        if (sl.seq_len > 0u && sl.active_num_loops != num_loops) {
            throw std::invalid_argument(
                "Dory2Engine::decode_batch_m1: slot " + std::to_string(sid) +
                " active_num_loops=" + std::to_string(sl.active_num_loops) +
                " != batch num_loops=" + std::to_string(num_loops)
            );
        }
        impl_->require_slot_capacity(sid, 1u, "decode_batch_m1");
        max_seq_len_batch = std::max(max_seq_len_batch, sl.seq_len + 1u);
    }
    // Critical Review #3 P0.1: enforce strictly unique writable physical pages across batch & vs live slots!
    impl_->validate_writable_pages_batch(inputs, "decode_batch_m1");

    // Harmonize conv ping-pong bank across all participating slots (zero cross-slot stale reads!)
    const uint8_t batch_bank = impl_->slots[inputs[0].slot_id].conv_cur;
    const size_t slot_conv_bytes = size_t(impl_->num_gdp_slots) * size_t(kDoryGdpConvStateBytes);
    for (uint32_t i = 1; i < C; ++i) {
        auto& sl = impl_->slots[inputs[i].slot_id];
        if (sl.conv_cur != batch_bank) {
            const size_t byte_off = size_t(inputs[i].slot_id) * slot_conv_bytes;
            std::memcpy(
                static_cast<uint8_t*>(impl_->gdp_conv_buf[batch_bank].contents) + byte_off,
                static_cast<const uint8_t*>(impl_->gdp_conv_buf[sl.conv_cur].contents) + byte_off,
                slot_conv_bytes
            );
            sl.conv_cur = batch_bank;
        }
    }

    impl_->ensure_logits_capacity(C);

    auto* tok_ptr = static_cast<int32_t*>(impl_->tok_ids_buf.contents);
    auto* pos_ptr = static_cast<int32_t*>(impl_->pos_buf.contents);
    auto* st_ptr = static_cast<int32_t*>(impl_->slot_table_buf.contents);
    std::vector<int32_t> cpu_toks;
    if (impl_->embed_is_cpu) cpu_toks.resize(C);

    for (uint32_t i = 0; i < C; ++i) {
        const uint32_t sid = inputs[i].slot_id;
        impl_->invalidate_verify_ring(sid);
        tok_ptr[i] = inputs[i].token_id;
        if (impl_->embed_is_cpu) cpu_toks[i] = inputs[i].token_id;
        pos_ptr[i] = static_cast<int32_t>(impl_->slots[sid].seq_len);
        st_ptr[i] = static_cast<int32_t>(sid);
    }
    if (impl_->embed_is_cpu) {
        impl_->fill_cpu_embed_rows(cpu_toks.data(), C);
    }

    id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)impl_->ctx->mtl_queue_raw();
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc =
            [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

        impl_->encode_forward_body(
            enc, cb,
            /*M_per_slot=*/1u,
            /*num_slots=*/C,
            /*fixed_slot_id=*/inputs[0].slot_id,
            /*past_len=*/0u,
            /*max_seq_len_batch=*/max_seq_len_batch,
            /*num_loops=*/num_loops,
            /*conv_bank=*/batch_bank,
            DoryBufferSlice::from(impl_->tok_ids_buf, 0),
            DoryBufferSlice::from(impl_->pos_buf, 0),
            DoryBufferSlice::from(impl_->slot_table_buf, 0),
            /*need_last_logits=*/false,
            /*need_all_logits=*/(out_logits_all != nullptr),
            /*need_last_argmax=*/false,
            /*need_all_argmax=*/(out_argmax_ids != nullptr),
            DoryBufferSlice::from(impl_->argmax_id_buf, 0),
            /*cap=*/nullptr
        );

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        for (uint32_t i = 0; i < C; ++i) {
            impl_->mark_kv_positions_written(inputs[i].slot_id, impl_->slots[inputs[i].slot_id].seq_len, 1u);
        }
        if (cb.status != MTLCommandBufferStatusCompleted) {
            for (uint32_t i = 0; i < C; ++i) {
                impl_->reset_slot_internal(inputs[i].slot_id, /*reset_page_table=*/false);
            }
            std::string msg = cb.error ? cb.error.localizedDescription.UTF8String : "unknown";
            throw std::runtime_error("Dory2Engine Metal decode_batch_m1 CB failed: " + msg);
        }
    }

    for (uint32_t i = 0; i < C; ++i) {
        auto& sl = impl_->slots[inputs[i].slot_id];
        sl.conv_cur = static_cast<uint8_t>(batch_bank ^ 1u);
        sl.seq_len += 1u;
        sl.active_num_loops = num_loops;
    }

    if (out_argmax_ids != nullptr) {
        std::memcpy(out_argmax_ids, impl_->argmax_id_buf.contents, size_t(C) * sizeof(int32_t));
    }
    if (out_logits_all != nullptr) {
        std::memcpy(out_logits_all, impl_->logits_buf.contents, size_t(C) * size_t(kDoryVocabSize) * sizeof(float));
    }
}

uint32_t Dory2Engine::decode_burst_greedy(
    int32_t first_token,
    uint32_t burst_len,
    int32_t* out_tokens,
    uint32_t num_loops,
    uint32_t slot_id,
    bool stop_on_eos,
    std::span<const int32_t> extra_stop_ids
) {
    impl_->require_slot(slot_id, "decode_burst_greedy");
    if (burst_len == 0u) return 0u;
    if (out_tokens == nullptr) {
        throw std::invalid_argument("Dory2Engine::decode_burst_greedy: null out_tokens");
    }

    const uint32_t eff_loops = impl_->resolve_and_validate_loops(num_loops, slot_id, "decode_burst_greedy");
    auto& sl = impl_->slots[slot_id];
    if (sl.seq_len > 0u && sl.active_num_loops != eff_loops) {
        impl_->reset_slot_internal(slot_id, /*reset_page_table=*/false);
    }
    sl.active_num_loops = eff_loops;
    impl_->require_slot_capacity(slot_id, burst_len, "decode_burst_greedy");
    impl_->validate_writable_pages_single(slot_id, sl.seq_len, burst_len, "decode_burst_greedy");

    // Fallback when embed_tokens lives in CPU-only mmap embed.bin
    if (impl_->embed_is_cpu) {
        int32_t tok = first_token;
        uint32_t emitted = 0u;
        for (uint32_t s = 0; s < burst_len; ++s) {
            int32_t nxt = 0;
            forward(&tok, 1u, nullptr, nullptr, &nxt, eff_loops, slot_id, nullptr);
            if (stop_on_eos && impl_->is_eos_token(nxt, extra_stop_ids)) {
                return emitted;
            }
            out_tokens[emitted++] = nxt;
            tok = nxt;
        }
        return emitted;
    }

    // GPU-resident burst: encode consecutive M=1 steps in ONE Metal command buffer!
    // Critical Review #3 P0.2: when stop_on_eos && step_b > 1, route intermediate steps s=0..step_b-2
    // directly through burst_ring_{s,conv}_buf (ZERO extra DRAM writes, ZERO CPU syncs!) and route
    // the final step s=step_b-1 directly back into live gdp_s_buf / gdp_conv_buf!
    // If EOS hits at stop_idx < step_b - 1, restore ONLY active vgdp entries from burst_ring[stop_idx]
    // so live GDP state, conv state, and seq_len match step-by-step B=1 execution BIT-FOR-BIT!
    id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)impl_->ctx->mtl_queue_raw();
    auto* btok_i32 = static_cast<int32_t*>(impl_->burst_tok_buf.contents);
    auto* bpos_i32 = static_cast<int32_t*>(impl_->burst_pos_buf.contents);

    const uint32_t max_chunk = stop_on_eos ? kDoryEosBurstCap : kDoryMaxBurstPerCb;
    const uint64_t ring_s_stride = uint64_t(impl_->num_gdp_slots) * kDoryGdpStateBytes;
    const uint64_t ring_c_stride = uint64_t(impl_->num_gdp_slots) * kDoryGdpConvStateBytes;

    uint32_t produced = 0u;
    int32_t cur_tok = first_token;
    impl_->invalidate_verify_ring(slot_id);

    while (produced < burst_len) {
        const uint32_t step_b = std::min(max_chunk, burst_len - produced);
        const bool use_eos_ring = stop_on_eos && (step_b > 1u);
        if (use_eos_ring) {
            impl_->ensure_burst_ring_buffers();
        }

        btok_i32[0] = cur_tok;
        const uint32_t base_seq = sl.seq_len;
        for (uint32_t s = 0; s < step_b; ++s) {
            bpos_i32[size_t(s) * size_t(kDoryBurstStrideI32)] = static_cast<int32_t>(base_seq + s);
        }

        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc =
                [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

            for (uint32_t s = 0; s < step_b; ++s) {
                const uint32_t step_bank = sl.conv_cur ^ (s & 1u);
                const DoryBufferSlice tok_in = DoryBufferSlice::from(
                    impl_->burst_tok_buf, uint64_t(s) * kDoryBurstStrideBytes);
                const DoryBufferSlice tok_out = DoryBufferSlice::from(
                    impl_->burst_tok_buf, uint64_t(s + 1u) * kDoryBurstStrideBytes);
                const DoryBufferSlice pos_in = DoryBufferSlice::from(
                    impl_->burst_pos_buf, uint64_t(s) * kDoryBurstStrideBytes);

                DoryGdpStateRouting routing{};
                const DoryGdpStateRouting* routing_ptr = nullptr;
                if (use_eos_ring) {
                    if (s > 0u) {
                        routing.override_s_in = true;
                        routing.s_in_buf = impl_->burst_ring_s_buf;
                        routing.s_in_base_off = uint64_t(s - 1u) * ring_s_stride;
                        routing.override_c_in = true;
                        routing.c_in_buf = impl_->burst_ring_conv_buf;
                        routing.c_in_base_off = uint64_t(s - 1u) * ring_c_stride;
                    }
                    if (s + 1u < step_b) {
                        routing.override_s_out = true;
                        routing.s_out_buf = impl_->burst_ring_s_buf;
                        routing.s_out_base_off = uint64_t(s) * ring_s_stride;
                        routing.override_c_out = true;
                        routing.c_out_buf = impl_->burst_ring_conv_buf;
                        routing.c_out_base_off = uint64_t(s) * ring_c_stride;
                    } else {
                        // Final step writes directly to live gdp_s_buf[slot_id] & gdp_conv_buf[sl.conv_cur ^ 1][slot_id]
                        routing.override_c_out = true;
                        routing.c_out_buf = impl_->gdp_conv_buf[sl.conv_cur ^ 1u];
                        routing.c_out_base_off = uint64_t(slot_id) * ring_c_stride;
                    }
                    routing_ptr = &routing;
                }

                impl_->encode_forward_body(
                    enc, cb,
                    /*M_per_slot=*/1u,
                    /*num_slots=*/1u,
                    /*fixed_slot_id=*/slot_id,
                    /*past_len=*/base_seq + s,
                    /*max_seq_len_batch=*/base_seq + s + 1u,
                    /*num_loops=*/eff_loops,
                    /*conv_bank=*/step_bank,
                    tok_in,
                    pos_in,
                    DoryBufferSlice{},
                    /*need_last_logits=*/false,
                    /*need_all_logits=*/false,
                    /*need_last_argmax=*/true,
                    /*need_all_argmax=*/false,
                    tok_out,
                    /*cap=*/nullptr,
                    routing_ptr
                );

                if (s + 1u < step_b) {
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }
            }

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            impl_->mark_kv_positions_written(slot_id, base_seq, step_b);
            if (cb.status != MTLCommandBufferStatusCompleted) {
                impl_->reset_slot_internal(slot_id, /*reset_page_table=*/false);
                std::string msg = cb.error ? cb.error.localizedDescription.UTF8String : "unknown";
                throw std::runtime_error("Dory2Engine Metal decode_burst_greedy CB failed: " + msg);
            }
        }

        if (use_eos_ring) {
            uint32_t stop_idx = step_b; // step_b means no EOS encountered
            for (uint32_t s = 0; s < step_b; ++s) {
                const int32_t tok = btok_i32[size_t(s + 1u) * size_t(kDoryBurstStrideI32)];
                if (impl_->is_eos_token(tok, extra_stop_ids)) {
                    stop_idx = s;
                    break;
                }
                out_tokens[produced++] = tok;
                cur_tok = tok;
            }
            if (stop_idx < step_b - 1u) {
                // Early EOS at step stop_idx: restore exact post-step-(stop_idx) GDP + conv state!
                const auto* src_s = static_cast<const uint8_t*>(impl_->burst_ring_s_buf.contents) +
                                    size_t(stop_idx) * size_t(ring_s_stride);
                const auto* src_c = static_cast<const uint8_t*>(impl_->burst_ring_conv_buf.contents) +
                                    size_t(stop_idx) * size_t(ring_c_stride);
                auto* dst_s = static_cast<uint8_t*>(impl_->gdp_s_buf.contents) +
                              size_t(slot_id) * size_t(ring_s_stride);
                auto* dst_c = static_cast<uint8_t*>(impl_->gdp_conv_buf[0].contents) +
                              size_t(slot_id) * size_t(ring_c_stride);

                auto copy_active = [&](uint32_t v) {
                    std::memcpy(dst_s + size_t(v) * size_t(kDoryGdpStateBytes),
                                src_s + size_t(v) * size_t(kDoryGdpStateBytes),
                                size_t(kDoryGdpStateBytes));
                    std::memcpy(dst_c + size_t(v) * size_t(kDoryGdpConvStateBytes),
                                src_c + size_t(v) * size_t(kDoryGdpConvStateBytes),
                                size_t(kDoryGdpConvStateBytes));
                };
                for (uint32_t i = 0; i < kDoryInputGdpCount; ++i) copy_active(i);
                for (uint32_t i = 0; i < eff_loops * kDoryRecGdpCount; ++i) copy_active(kDoryInputGdpCount + i);
                const uint32_t out_base = kDoryInputGdpCount + impl_->cfg.max_loops * kDoryRecGdpCount;
                for (uint32_t i = 0; i < kDoryOutputGdpCount; ++i) copy_active(out_base + i);

                sl.seq_len = base_seq + stop_idx + 1u;
                sl.conv_cur = 0u;
                sl.active_num_loops = eff_loops;
                return produced;
            }
            // No EOS (or EOS on the exact final step step_b - 1): live buffers already hold exact state!
            sl.seq_len = base_seq + step_b;
            sl.conv_cur = static_cast<uint8_t>((sl.conv_cur ^ 1u) & 1u);
            sl.active_num_loops = eff_loops;
            if (stop_idx < step_b) {
                return produced;
            }
        } else {
            sl.seq_len += step_b;
            sl.conv_cur = static_cast<uint8_t>((sl.conv_cur ^ (step_b & 1u)) & 1u);
            sl.active_num_loops = eff_loops;

            for (uint32_t s = 0; s < step_b; ++s) {
                const int32_t tok = btok_i32[size_t(s + 1u) * size_t(kDoryBurstStrideI32)];
                if (stop_on_eos && impl_->is_eos_token(tok, extra_stop_ids)) {
                    return produced;
                }
                out_tokens[produced++] = tok;
                cur_tok = tok;
            }
        }
    }

    return produced;
}

void Dory2Engine::prefill_for_speculation(
    const int32_t* token_ids,
    uint32_t M,
    uint32_t target_num_loops,
    float* out_logits_last,
    int32_t* out_argmax_last,
    uint32_t slot_id
) {
    impl_->require_slot(slot_id, "prefill_for_speculation");
    if (impl_->cfg.kv_mode != Dory2KvMode::PerLoop) {
        throw std::invalid_argument("Dory2Engine::prefill_for_speculation: loop_draft requires per_loop KV mode");
    }
    if (M == 0u) return;
    if (token_ids == nullptr) {
        throw std::invalid_argument("Dory2Engine::prefill_for_speculation: null token_ids");
    }
    const uint32_t eff_loops = impl_->resolve_and_validate_loops(target_num_loops, slot_id, "prefill_for_speculation");

    auto& sl = impl_->slots[slot_id];
    const uint32_t logical_draft_len = sl.draft_seq_len + (sl.draft_catchup_pending ? 1u : 0u);
    const bool will_reset = (sl.seq_len > 0u) && (sl.active_num_loops != eff_loops || logical_draft_len != sl.seq_len);
    const uint32_t draft_start = will_reset ? 0u : sl.draft_seq_len;
    const uint32_t draft_count = will_reset ? M : (M + (sl.draft_catchup_pending ? 1u : 0u));
    impl_->validate_draft_capacity(slot_id, draft_start, draft_count, "prefill_for_speculation");
    impl_->ensure_draft_buffers();

    if (will_reset) {
        const bool had_priv_pt = sl.has_private_draft_page_table;
        const std::vector<uint32_t> saved_priv_pt = sl.draft_page_table;
        impl_->reset_slot_internal(slot_id, /*reset_page_table=*/false);
        if (had_priv_pt) {
            set_slot_draft_page_table(slot_id, saved_priv_pt);
        }
    } else if (sl.draft_catchup_pending) {
        impl_->flush_draft_catchup(slot_id);
    }

    // 1. Target prefill at target_num_loops
    forward(token_ids, M, out_logits_last, nullptr, out_argmax_last, eff_loops, slot_id, nullptr);

    // 2. Independent K_draft=1 headless prefill (keeps draft_seq_len == target_seq_len!)
    uint32_t off = 0u;
    while (off < M) {
        const uint32_t chunk = std::min(impl_->max_m, M - off);
        impl_->run_draft_headless_chunk(token_ids + off, chunk, slot_id);
        off += chunk;
    }
}

Dory2SpeculateStepResult Dory2Engine::speculate_step_greedy(
    int32_t pending_token,
    uint32_t target_num_loops,
    uint32_t draft_k,
    uint32_t slot_id,
    bool stop_on_eos,
    std::span<const int32_t> extra_stop_ids
) {
    impl_->require_slot(slot_id, "speculate_step_greedy");
    if (impl_->cfg.kv_mode != Dory2KvMode::PerLoop) {
        throw std::invalid_argument("Dory2Engine::speculate_step_greedy: loop_draft requires per_loop KV mode");
    }
    if (draft_k < 1u || draft_k > kDoryMaxDraftK) {
        throw std::invalid_argument("Dory2Engine::speculate_step_greedy: draft_k must be in [1, 4]");
    }
    const uint32_t eff_loops = impl_->resolve_and_validate_loops(target_num_loops, slot_id, "speculate_step_greedy");
    if (eff_loops < 2u) {
        throw std::invalid_argument("Dory2Engine::speculate_step_greedy: target_num_loops must be >= 2");
    }

    auto& sl = impl_->slots[slot_id];
    const uint32_t logical_draft_len = sl.draft_seq_len + (sl.draft_catchup_pending ? 1u : 0u);
    if (sl.seq_len != logical_draft_len) {
        throw std::logic_error(
            "Dory2Engine::speculate_step_greedy: draft_seq_len (" + std::to_string(logical_draft_len) +
            ") != target seq_len (" + std::to_string(sl.seq_len) + "); call prefill_for_speculation first");
    }
    if (sl.seq_len > 0u && sl.active_num_loops != eff_loops) {
        throw std::logic_error("Dory2Engine::speculate_step_greedy: slot active_num_loops mismatch");
    }
    if (impl_->require_private_draft_page_table && !sl.has_private_draft_page_table) {
        throw std::invalid_argument(
            "Dory2Engine::speculate_step_greedy: private draft_page_table required when draft_kv_pool_pages > 0");
    }

    const auto& active_draft_pt = sl.has_private_draft_page_table ? sl.draft_page_table : sl.page_table;
    const uint64_t target_cap = std::min<uint64_t>(
        impl_->cfg.max_seq, uint64_t(sl.page_table.size()) * uint64_t(kDoryKvPageTokens));
    const uint64_t draft_cap = std::min<uint64_t>(
        impl_->cfg.max_seq, uint64_t(active_draft_pt.size()) * uint64_t(kDoryKvPageTokens));
    const uint64_t mapped_cap = std::min(target_cap, draft_cap);
    if (uint64_t(sl.seq_len) + 1ULL > mapped_cap) {
        throw std::runtime_error("Dory2Engine::speculate_step_greedy: slot KV capacity exhausted");
    }

    impl_->ensure_draft_buffers();

    const uint32_t rem_cap = static_cast<uint32_t>(mapped_cap - uint64_t(sl.seq_len));
    if (rem_cap < 2u) {
        impl_->validate_draft_capacity(
            slot_id, sl.draft_seq_len, (sl.draft_catchup_pending ? 1u : 0u) + 1u, "speculate_step_greedy");
        impl_->flush_draft_catchup(slot_id);
        Dory2SpeculateStepResult res{};
        int32_t nxt = 0;
        forward(&pending_token, 1u, nullptr, nullptr, &nxt, eff_loops, slot_id, nullptr);
        impl_->run_draft_headless_chunk(&pending_token, 1u, slot_id);
        if (stop_on_eos && impl_->is_eos_token(nxt, extra_stop_ids)) {
            res.hit_eos = true;
        } else {
            res.tokens.push_back(nxt);
        }
        return res;
    }

    const uint32_t gamma = std::min(draft_k, rem_cap - 1u);
    const uint32_t M_verify = 1u + gamma;
    const uint32_t base_seq = sl.seq_len;
    const bool has_d0_catchup = sl.draft_catchup_pending;
    const int32_t d0_catchup_tok = sl.draft_catchup_tok;
    const uint32_t draft_start = has_d0_catchup ? (base_seq - 1u) : base_seq;
    const uint32_t draft_count = has_d0_catchup ? (gamma + 1u) : gamma;
    impl_->validate_draft_capacity(slot_id, draft_start, draft_count, "speculate_step_greedy");
    impl_->validate_writable_pages_single(slot_id, base_seq, M_verify, "speculate_step_greedy");
    impl_->ensure_logits_capacity(M_verify);
    impl_->invalidate_draft_ring(slot_id);
    impl_->invalidate_verify_ring(slot_id);

    id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)impl_->ctx->mtl_queue_raw();

    auto* stok = static_cast<int32_t*>(impl_->spec_tok_buf.contents);
    auto* spos = static_cast<int32_t*>(impl_->spec_pos_buf.contents);
    stok[0] = pending_token;
    for (uint32_t i = 0; i < M_verify; ++i) spos[i] = static_cast<int32_t>(base_seq + i);
    if (has_d0_catchup) {
        auto* d0t = static_cast<int32_t*>(impl_->spec_d0_tok_buf.contents);
        auto* d0p = static_cast<int32_t*>(impl_->spec_d0_pos_buf.contents);
        d0t[0] = d0_catchup_tok;
        d0t[1] = pending_token;
        d0p[0] = static_cast<int32_t>(base_seq - 1u);
        d0p[1] = static_cast<int32_t>(base_seq);
    }

    if (impl_->embed_is_cpu) {
        for (uint32_t s = 0; s < gamma; ++s) {
            const bool step_m2 = (s == 0u && has_d0_catchup);
            if (step_m2) {
                const int32_t pair[2] = {d0_catchup_tok, pending_token};
                impl_->fill_cpu_embed_rows(pair, 2u);
            } else {
                const int32_t cur_t = stok[s];
                impl_->fill_cpu_embed_rows(&cur_t, 1u);
            }
            DoryGdpStateRouting dr{};
            dr.use_draft_pool = true;
            if (s > 0u) {
                dr.override_s_in = true;  dr.s_in_buf = impl_->draft_ring_s_buf;     dr.s_in_base_off = impl_->draft_ring_s_off(slot_id, s - 1u);
                dr.override_c_in = true;  dr.c_in_buf = impl_->draft_ring_conv_buf;  dr.c_in_base_off = impl_->draft_ring_conv_off(slot_id, s - 1u);
            }
            dr.override_s_out = true; dr.s_out_buf = impl_->draft_ring_s_buf;    dr.s_out_base_off = impl_->draft_ring_s_off(slot_id, s);
            dr.override_c_out = true; dr.c_out_buf = impl_->draft_ring_conv_buf; dr.c_out_base_off = impl_->draft_ring_conv_off(slot_id, s);
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                impl_->encode_forward_body(
                    enc, cb, step_m2 ? 2u : 1u, 1u, slot_id,
                    step_m2 ? (base_seq - 1u) : (base_seq + s),
                    base_seq + s + 1u, 1u, sl.draft_conv_cur,
                    step_m2 ? DoryBufferSlice::from(impl_->spec_d0_tok_buf, 0)
                            : DoryBufferSlice::from(impl_->spec_tok_buf, uint64_t(s) * sizeof(int32_t)),
                    step_m2 ? DoryBufferSlice::from(impl_->spec_d0_pos_buf, 0)
                            : DoryBufferSlice::from(impl_->spec_pos_buf, uint64_t(s) * sizeof(int32_t)),
                    DoryBufferSlice{}, false, false, true, false,
                    DoryBufferSlice::from(impl_->spec_tok_buf, uint64_t(s + 1u) * sizeof(int32_t)),
                    nullptr, &dr);
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                impl_->mark_draft_kv_positions_written(
                    slot_id, step_m2 ? (base_seq - 1u) : (base_seq + s), step_m2 ? 2u : 1u);
                if (cb.status != MTLCommandBufferStatusCompleted) {
                    impl_->reset_slot_draft_internal(slot_id);
                    throw std::runtime_error("Dory2Engine speculate_step_greedy CPU-embed draft CB failed");
                }
            }
        }
        impl_->fill_cpu_embed_rows(stok, M_verify);
        DoryGdpStateRouting vr{};
        vr.verify_ring_size = M_verify + 1u;
        vr.override_s_out = true; vr.s_out_buf = impl_->target_verify_ring_s_buf;    vr.s_out_base_off = impl_->target_ring_s_off(slot_id, 0u);
        vr.override_c_out = true; vr.c_out_buf = impl_->target_verify_ring_conv_buf; vr.c_out_base_off = impl_->target_ring_conv_off(slot_id, 0u);
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            impl_->encode_forward_body(
                enc, cb, M_verify, 1u, slot_id, base_seq, base_seq + M_verify, eff_loops, sl.conv_cur,
                DoryBufferSlice::from(impl_->spec_tok_buf, 0),
                DoryBufferSlice::from(impl_->spec_pos_buf, 0),
                DoryBufferSlice{}, false, false, false, true,
                DoryBufferSlice::from(impl_->argmax_id_buf, 0),
                nullptr, &vr);
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            impl_->mark_kv_positions_written(slot_id, base_seq, M_verify);
            if (cb.status != MTLCommandBufferStatusCompleted) {
                impl_->reset_slot_internal(slot_id, false);
                throw std::runtime_error("Dory2Engine speculate_step_greedy CPU-embed verify CB failed");
            }
        }
    } else {
        // GPU-resident SINGLE command buffer: gamma x (K_draft=1) rollout (with M=2 fused catchup on s=0!)
        // -> M_verify x (K_target) batched verify!
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc =
                [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

            for (uint32_t s = 0; s < gamma; ++s) {
                const bool step_m2 = (s == 0u && has_d0_catchup);
                DoryGdpStateRouting dr{};
                dr.use_draft_pool = true;
                if (s > 0u) {
                    dr.override_s_in = true;  dr.s_in_buf = impl_->draft_ring_s_buf;     dr.s_in_base_off = impl_->draft_ring_s_off(slot_id, s - 1u);
                    dr.override_c_in = true;  dr.c_in_buf = impl_->draft_ring_conv_buf;  dr.c_in_base_off = impl_->draft_ring_conv_off(slot_id, s - 1u);
                }
                dr.override_s_out = true; dr.s_out_buf = impl_->draft_ring_s_buf;    dr.s_out_base_off = impl_->draft_ring_s_off(slot_id, s);
                dr.override_c_out = true; dr.c_out_buf = impl_->draft_ring_conv_buf; dr.c_out_base_off = impl_->draft_ring_conv_off(slot_id, s);

                impl_->encode_forward_body(
                    enc, cb,
                    /*M_per_slot=*/step_m2 ? 2u : 1u,
                    /*num_slots=*/1u,
                    /*fixed_slot_id=*/slot_id,
                    /*past_len=*/step_m2 ? (base_seq - 1u) : (base_seq + s),
                    /*max_seq_len_batch=*/base_seq + s + 1u,
                    /*num_loops=*/1u,
                    /*conv_bank=*/sl.draft_conv_cur,
                    step_m2 ? DoryBufferSlice::from(impl_->spec_d0_tok_buf, 0)
                            : DoryBufferSlice::from(impl_->spec_tok_buf, uint64_t(s) * sizeof(int32_t)),
                    step_m2 ? DoryBufferSlice::from(impl_->spec_d0_pos_buf, 0)
                            : DoryBufferSlice::from(impl_->spec_pos_buf, uint64_t(s) * sizeof(int32_t)),
                    DoryBufferSlice{},
                    /*need_last_logits=*/false,
                    /*need_all_logits=*/false,
                    /*need_last_argmax=*/true,
                    /*need_all_argmax=*/false,
                    DoryBufferSlice::from(impl_->spec_tok_buf, uint64_t(s + 1u) * sizeof(int32_t)),
                    /*cap=*/nullptr,
                    &dr
                );
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }

            DoryGdpStateRouting vr{};
            vr.verify_ring_size = M_verify + 1u;
            vr.override_s_out = true; vr.s_out_buf = impl_->target_verify_ring_s_buf;    vr.s_out_base_off = impl_->target_ring_s_off(slot_id, 0u);
            vr.override_c_out = true; vr.c_out_buf = impl_->target_verify_ring_conv_buf; vr.c_out_base_off = impl_->target_ring_conv_off(slot_id, 0u);

            impl_->encode_forward_body(
                enc, cb,
                /*M_per_slot=*/M_verify,
                /*num_slots=*/1u,
                /*fixed_slot_id=*/slot_id,
                /*past_len=*/base_seq,
                /*max_seq_len_batch=*/base_seq + M_verify,
                /*num_loops=*/eff_loops,
                /*conv_bank=*/sl.conv_cur,
                DoryBufferSlice::from(impl_->spec_tok_buf, 0),
                DoryBufferSlice::from(impl_->spec_pos_buf, 0),
                DoryBufferSlice{},
                /*need_last_logits=*/false,
                /*need_all_logits=*/false,
                /*need_last_argmax=*/false,
                /*need_all_argmax=*/true,
                DoryBufferSlice::from(impl_->argmax_id_buf, 0),
                /*cap=*/nullptr,
                &vr
            );

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            impl_->mark_draft_kv_positions_written(slot_id, draft_start, draft_count);
            impl_->mark_kv_positions_written(slot_id, base_seq, M_verify);
            if (cb.status != MTLCommandBufferStatusCompleted) {
                impl_->reset_slot_internal(slot_id, /*reset_page_table=*/false);
                std::string msg = cb.error ? cb.error.localizedDescription.UTF8String : "unknown";
                throw std::runtime_error("Dory2Engine Metal speculate_step_greedy CB failed: " + msg);
            }
        }
    }

    const auto* t_ids = static_cast<const int32_t*>(impl_->argmax_id_buf.contents);
    Dory2SpeculateStepResult res{};
    res.num_drafted = gamma;
    uint32_t accepted = 0u;

    for (uint32_t i = 0; i < gamma; ++i) {
        const int32_t target_tok = t_ids[i];
        if (stop_on_eos && impl_->is_eos_token(target_tok, extra_stop_ids)) {
            res.hit_eos = true;
            break;
        }
        res.tokens.push_back(target_tok);
        if (target_tok == stok[i + 1u]) {
            ++accepted;
        } else {
            break;
        }
    }

    if (accepted == gamma && !res.hit_eos) {
        const int32_t bonus_tok = t_ids[gamma];
        if (stop_on_eos && impl_->is_eos_token(bonus_tok, extra_stop_ids)) {
            res.hit_eos = true;
        } else {
            res.tokens.push_back(bonus_tok);
        }
    }
    res.num_accepted = accepted;

    impl_->record_draft_ring(slot_id, base_seq, draft_start, draft_count, gamma, pending_token, stok + 1u);
    impl_->record_verify_ring(slot_id, base_seq, eff_loops, gamma, stok);
    impl_->commit_spec_states_gpu(slot_id, eff_loops, accepted, gamma, stok[gamma], base_seq);
    return res;
}

Dory2SpeculateStepResult Dory2Engine::speculate_step_sampled(
    int32_t pending_token,
    uint32_t target_num_loops,
    const SamplingParams& params,
    std::mt19937_64& rng,
    const std::unordered_map<int32_t, int32_t>* seen_counts,
    uint32_t draft_k,
    uint32_t slot_id,
    bool stop_on_eos
) {
    if (params.temperature <= 0.0f &&
        params.presence_penalty == 0.0f &&
        params.repetition_penalty == 1.0f) {
        return speculate_step_greedy(pending_token, target_num_loops, draft_k, slot_id, stop_on_eos, params.stop_token_ids);
    }

    impl_->require_slot(slot_id, "speculate_step_sampled");
    if (impl_->cfg.kv_mode != Dory2KvMode::PerLoop) {
        throw std::invalid_argument("Dory2Engine::speculate_step_sampled: loop_draft requires per_loop KV mode");
    }
    if (draft_k < 1u || draft_k > kDoryMaxDraftK) {
        throw std::invalid_argument("Dory2Engine::speculate_step_sampled: draft_k must be in [1, 4]");
    }
    const uint32_t eff_loops = impl_->resolve_and_validate_loops(target_num_loops, slot_id, "speculate_step_sampled");
    if (eff_loops < 2u) {
        throw std::invalid_argument("Dory2Engine::speculate_step_sampled: target_num_loops must be >= 2");
    }

    auto& sl = impl_->slots[slot_id];
    const uint32_t logical_draft_len = sl.draft_seq_len + (sl.draft_catchup_pending ? 1u : 0u);
    if (sl.seq_len != logical_draft_len) {
        throw std::logic_error("Dory2Engine::speculate_step_sampled: draft_seq_len != target seq_len");
    }
    if (sl.seq_len > 0u && sl.active_num_loops != eff_loops) {
        throw std::logic_error("Dory2Engine::speculate_step_sampled: slot active_num_loops mismatch");
    }
    if (impl_->require_private_draft_page_table && !sl.has_private_draft_page_table) {
        throw std::invalid_argument(
            "Dory2Engine::speculate_step_sampled: private draft_page_table required when draft_kv_pool_pages > 0");
    }

    const auto& active_draft_pt = sl.has_private_draft_page_table ? sl.draft_page_table : sl.page_table;
    const uint64_t target_cap = std::min<uint64_t>(
        impl_->cfg.max_seq, uint64_t(sl.page_table.size()) * uint64_t(kDoryKvPageTokens));
    const uint64_t draft_cap = std::min<uint64_t>(
        impl_->cfg.max_seq, uint64_t(active_draft_pt.size()) * uint64_t(kDoryKvPageTokens));
    const uint64_t mapped_cap = std::min(target_cap, draft_cap);
    if (uint64_t(sl.seq_len) + 1ULL > mapped_cap) {
        throw std::runtime_error("Dory2Engine::speculate_step_sampled: slot KV capacity exhausted");
    }

    impl_->ensure_draft_buffers();

    const uint32_t rem_cap = static_cast<uint32_t>(mapped_cap - uint64_t(sl.seq_len));
    if (rem_cap < 2u) {
        impl_->validate_draft_capacity(
            slot_id, sl.draft_seq_len, (sl.draft_catchup_pending ? 1u : 0u) + 1u, "speculate_step_sampled");
        impl_->flush_draft_catchup(slot_id);
        Dory2SpeculateStepResult res{};
        std::vector<float> lg(kDoryVocabSize);
        forward(&pending_token, 1u, lg.data(), nullptr, nullptr, eff_loops, slot_id, nullptr);
        impl_->run_draft_headless_chunk(&pending_token, 1u, slot_id);
        std::vector<double> probs;
        compute_filtered_probs(lg.data(), kDoryVocabSize, params, seen_counts, probs);
        const int32_t nxt = sample_from_probs(probs, rng);
        if (stop_on_eos && impl_->is_eos_token(nxt, params.stop_token_ids)) res.hit_eos = true;
        else res.tokens.push_back(nxt);
        return res;
    }

    const uint32_t gamma = std::min(draft_k, rem_cap - 1u);
    const uint32_t M_verify = 1u + gamma;
    const uint32_t base_seq = sl.seq_len;
    const bool has_d0_catchup = sl.draft_catchup_pending;
    const int32_t d0_catchup_tok = sl.draft_catchup_tok;
    const uint32_t draft_start = has_d0_catchup ? (base_seq - 1u) : base_seq;
    const uint32_t draft_count = has_d0_catchup ? (gamma + 1u) : gamma;
    impl_->validate_draft_capacity(slot_id, draft_start, draft_count, "speculate_step_sampled");
    impl_->validate_writable_pages_single(slot_id, base_seq, M_verify, "speculate_step_sampled");
    impl_->ensure_logits_capacity(M_verify);
    impl_->invalidate_draft_ring(slot_id);
    impl_->invalidate_verify_ring(slot_id);

    id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)impl_->ctx->mtl_queue_raw();

    auto* stok = static_cast<int32_t*>(impl_->spec_tok_buf.contents);
    auto* spos = static_cast<int32_t*>(impl_->spec_pos_buf.contents);
    stok[0] = pending_token;
    for (uint32_t i = 0; i < M_verify; ++i) spos[i] = static_cast<int32_t>(base_seq + i);
    if (has_d0_catchup) {
        auto* d0t = static_cast<int32_t*>(impl_->spec_d0_tok_buf.contents);
        auto* d0p = static_cast<int32_t*>(impl_->spec_d0_pos_buf.contents);
        d0t[0] = d0_catchup_tok;
        d0t[1] = pending_token;
        d0p[0] = static_cast<int32_t>(base_seq - 1u);
        d0p[1] = static_cast<int32_t>(base_seq);
    }

    std::unordered_map<int32_t, int32_t> local_seen;
    if (seen_counts != nullptr) local_seen = *seen_counts;
    const bool track_seen = (params.presence_penalty != 0.0f || params.repetition_penalty != 1.0f);

    std::vector<std::vector<double>> q_probs(gamma);
    for (uint32_t s = 0; s < gamma; ++s) {
        const bool step_m2 = (s == 0u && has_d0_catchup);
        if (impl_->embed_is_cpu) {
            if (step_m2) {
                const int32_t pair[2] = {d0_catchup_tok, pending_token};
                impl_->fill_cpu_embed_rows(pair, 2u);
            } else {
                impl_->fill_cpu_embed_rows(stok + s, 1u);
            }
        }
        DoryGdpStateRouting dr{};
        dr.use_draft_pool = true;
        if (s > 0u) {
            dr.override_s_in = true;  dr.s_in_buf = impl_->draft_ring_s_buf;     dr.s_in_base_off = impl_->draft_ring_s_off(slot_id, s - 1u);
            dr.override_c_in = true;  dr.c_in_buf = impl_->draft_ring_conv_buf;  dr.c_in_base_off = impl_->draft_ring_conv_off(slot_id, s - 1u);
        }
        dr.override_s_out = true; dr.s_out_buf = impl_->draft_ring_s_buf;    dr.s_out_base_off = impl_->draft_ring_s_off(slot_id, s);
        dr.override_c_out = true; dr.c_out_buf = impl_->draft_ring_conv_buf; dr.c_out_base_off = impl_->draft_ring_conv_off(slot_id, s);

        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            impl_->encode_forward_body(
                enc, cb, step_m2 ? 2u : 1u, 1u, slot_id,
                step_m2 ? (base_seq - 1u) : (base_seq + s),
                base_seq + s + 1u, 1u, sl.draft_conv_cur,
                step_m2 ? DoryBufferSlice::from(impl_->spec_d0_tok_buf, 0)
                        : DoryBufferSlice::from(impl_->spec_tok_buf, uint64_t(s) * sizeof(int32_t)),
                step_m2 ? DoryBufferSlice::from(impl_->spec_d0_pos_buf, 0)
                        : DoryBufferSlice::from(impl_->spec_pos_buf, uint64_t(s) * sizeof(int32_t)),
                DoryBufferSlice{}, /*need_last_logits=*/true, false, false, false,
                DoryBufferSlice::from(impl_->argmax_id_buf, 0), nullptr, &dr);
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            impl_->mark_draft_kv_positions_written(
                slot_id, step_m2 ? (base_seq - 1u) : (base_seq + s), step_m2 ? 2u : 1u);
            if (cb.status != MTLCommandBufferStatusCompleted) {
                impl_->reset_slot_draft_internal(slot_id);
                throw std::runtime_error("Dory2Engine speculate_step_sampled draft CB failed");
            }
        }
        const auto* lg = static_cast<const float*>(impl_->logits_buf.contents);
        compute_filtered_probs(lg, kDoryVocabSize, params, track_seen ? &local_seen : nullptr, q_probs[s]);
        const int32_t d_tok = sample_from_probs(q_probs[s], rng);
        stok[s + 1u] = d_tok;
        if (track_seen) ++local_seen[d_tok];
    }

    if (impl_->embed_is_cpu) impl_->fill_cpu_embed_rows(stok, M_verify);
    DoryGdpStateRouting vr{};
    vr.verify_ring_size = M_verify + 1u;
    vr.override_s_out = true; vr.s_out_buf = impl_->target_verify_ring_s_buf;    vr.s_out_base_off = impl_->target_ring_s_off(slot_id, 0u);
    vr.override_c_out = true; vr.c_out_buf = impl_->target_verify_ring_conv_buf; vr.c_out_base_off = impl_->target_ring_conv_off(slot_id, 0u);

    @autoreleasepool {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        impl_->encode_forward_body(
            enc, cb, M_verify, 1u, slot_id, base_seq, base_seq + M_verify, eff_loops, sl.conv_cur,
            DoryBufferSlice::from(impl_->spec_tok_buf, 0),
            DoryBufferSlice::from(impl_->spec_pos_buf, 0),
            DoryBufferSlice{}, false, /*need_all_logits=*/true, false, false,
            DoryBufferSlice::from(impl_->argmax_id_buf, 0), nullptr, &vr);
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        impl_->mark_kv_positions_written(slot_id, base_seq, M_verify);
        if (cb.status != MTLCommandBufferStatusCompleted) {
            impl_->reset_slot_internal(slot_id, false);
            throw std::runtime_error("Dory2Engine speculate_step_sampled verify CB failed");
        }
    }

    const auto* all_logits = static_cast<const float*>(impl_->logits_buf.contents);
    std::unordered_map<int32_t, int32_t> verify_seen;
    if (seen_counts != nullptr) verify_seen = *seen_counts;
    std::vector<double> p_probs;
    std::vector<double> resid(kDoryVocabSize);
    std::uniform_real_distribution<double> u01(0.0, 1.0);

    Dory2SpeculateStepResult res{};
    res.num_drafted = gamma;
    uint32_t accepted = 0u;

    for (uint32_t i = 0; i < gamma; ++i) {
        compute_filtered_probs(all_logits + size_t(i) * size_t(kDoryVocabSize), kDoryVocabSize,
                               params, track_seen ? &verify_seen : nullptr, p_probs);
        const int32_t d_tok = stok[i + 1u];
        const double p_d = p_probs[size_t(d_tok)];
        const double q_d = q_probs[i][size_t(d_tok)];
        const double u = u01(rng);

        if (u * q_d < p_d) {
            if (stop_on_eos && impl_->is_eos_token(d_tok, params.stop_token_ids)) {
                res.hit_eos = true;
                break;
            }
            res.tokens.push_back(d_tok);
            if (track_seen) ++verify_seen[d_tok];
            ++accepted;
        } else {
            double z = 0.0;
            for (size_t v = 0; v < kDoryVocabSize; ++v) {
                const double rv = std::max(0.0, p_probs[v] - q_probs[i][v]);
                resid[v] = rv;
                z += rv;
            }
            const int32_t corr = (z > 1e-12) ? sample_from_probs(resid, rng) : sample_from_probs(p_probs, rng);
            if (stop_on_eos && impl_->is_eos_token(corr, params.stop_token_ids)) {
                res.hit_eos = true;
            } else {
                res.tokens.push_back(corr);
            }
            break;
        }
    }

    if (accepted == gamma && !res.hit_eos) {
        compute_filtered_probs(all_logits + size_t(gamma) * size_t(kDoryVocabSize), kDoryVocabSize,
                               params, track_seen ? &verify_seen : nullptr, p_probs);
        const int32_t bonus = sample_from_probs(p_probs, rng);
        if (stop_on_eos && impl_->is_eos_token(bonus, params.stop_token_ids)) {
            res.hit_eos = true;
        } else {
            res.tokens.push_back(bonus);
        }
    }
    res.num_accepted = accepted;

    impl_->record_draft_ring(slot_id, base_seq, draft_start, draft_count, gamma, pending_token, stok + 1u);
    impl_->record_verify_ring(slot_id, base_seq, eff_loops, gamma, stok);
    impl_->commit_spec_states_gpu(slot_id, eff_loops, accepted, gamma, stok[gamma], base_seq);
    return res;
}

void Dory2Engine::prefill_draft_headless(const int32_t* token_ids, uint32_t M, uint32_t slot_id) {
    impl_->require_slot(slot_id, "prefill_draft_headless");
    if (impl_->cfg.kv_mode != Dory2KvMode::PerLoop) {
        throw std::invalid_argument("Dory2Engine::prefill_draft_headless: loop_draft requires per_loop KV mode");
    }
    if (M == 0u) return;
    if (token_ids == nullptr) {
        throw std::invalid_argument("Dory2Engine::prefill_draft_headless: null token_ids");
    }

    auto& sl = impl_->slots[slot_id];
    const uint32_t total_needed = M + (sl.draft_catchup_pending ? 1u : 0u);
    impl_->validate_draft_capacity(slot_id, sl.draft_seq_len, total_needed, "prefill_draft_headless");
    impl_->ensure_draft_buffers();

    if (sl.draft_catchup_pending) {
        impl_->flush_draft_catchup(slot_id);
    }
    uint32_t off = 0u;
    while (off < M) {
        const uint32_t chunk = std::min(impl_->max_m, M - off);
        impl_->run_draft_headless_chunk(token_ids + off, chunk, slot_id);
        off += chunk;
    }
}

void Dory2Engine::draft_rollout_greedy(
    uint32_t slot_id,
    int32_t committed_token,
    uint32_t gamma,
    int32_t* out_draft_tokens
) {
    impl_->require_slot(slot_id, "draft_rollout_greedy");
    if (impl_->cfg.kv_mode != Dory2KvMode::PerLoop) {
        throw std::invalid_argument("Dory2Engine::draft_rollout_greedy: loop_draft requires per_loop KV mode");
    }
    if (gamma < 1u || gamma > kDoryMaxDraftK) {
        throw std::invalid_argument("Dory2Engine::draft_rollout_greedy: gamma must be in [1, 4]");
    }
    if (out_draft_tokens == nullptr) {
        throw std::invalid_argument("Dory2Engine::draft_rollout_greedy: null out_draft_tokens");
    }

    const auto& sl = impl_->slots[slot_id];
    const uint32_t base_seq = sl.seq_len;
    const uint32_t logical_draft_len = sl.draft_seq_len + (sl.draft_catchup_pending ? 1u : 0u);
    if (logical_draft_len != base_seq) {
        throw std::logic_error(
            "Dory2Engine::draft_rollout_greedy: logical_draft_len (" + std::to_string(logical_draft_len) +
            ") != target seq_len (" + std::to_string(base_seq) + ")");
    }
    const bool has_d0 = sl.draft_catchup_pending;
    if (has_d0 && base_seq == 0u) {
        throw std::logic_error("Dory2Engine::draft_rollout_greedy: draft_catchup_pending with base_seq==0");
    }
    const int32_t d0_tok = sl.draft_catchup_tok;
    const uint32_t draft_start = has_d0 ? (base_seq - 1u) : base_seq;
    const uint32_t draft_count = has_d0 ? (gamma + 1u) : gamma;
    impl_->validate_draft_capacity(slot_id, draft_start, draft_count, "draft_rollout_greedy");
    impl_->ensure_draft_buffers();
    impl_->invalidate_draft_ring(slot_id);
    impl_->invalidate_verify_ring(slot_id);

    auto* stok = static_cast<int32_t*>(impl_->spec_tok_buf.contents);
    auto* spos = static_cast<int32_t*>(impl_->spec_pos_buf.contents);
    stok[0] = committed_token;
    for (uint32_t i = 0; i <= gamma; ++i) {
        spos[i] = static_cast<int32_t>(base_seq + i);
    }
    if (has_d0) {
        auto* d0t = static_cast<int32_t*>(impl_->spec_d0_tok_buf.contents);
        auto* d0p = static_cast<int32_t*>(impl_->spec_d0_pos_buf.contents);
        d0t[0] = d0_tok;
        d0t[1] = committed_token;
        d0p[0] = static_cast<int32_t>(base_seq - 1u);
        d0p[1] = static_cast<int32_t>(base_seq);
    }

    id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)impl_->ctx->mtl_queue_raw();
    if (impl_->embed_is_cpu) {
        for (uint32_t s = 0; s < gamma; ++s) {
            const bool step_m2 = (s == 0u && has_d0);
            if (step_m2) {
                const int32_t pair[2] = {d0_tok, committed_token};
                impl_->fill_cpu_embed_rows(pair, 2u);
            } else {
                const int32_t cur_t = stok[s];
                impl_->fill_cpu_embed_rows(&cur_t, 1u);
            }
            DoryGdpStateRouting dr{};
            dr.use_draft_pool = true;
            if (s > 0u) {
                dr.override_s_in = true;  dr.s_in_buf = impl_->draft_ring_s_buf;     dr.s_in_base_off = impl_->draft_ring_s_off(slot_id, s - 1u);
                dr.override_c_in = true;  dr.c_in_buf = impl_->draft_ring_conv_buf;  dr.c_in_base_off = impl_->draft_ring_conv_off(slot_id, s - 1u);
            }
            dr.override_s_out = true; dr.s_out_buf = impl_->draft_ring_s_buf;    dr.s_out_base_off = impl_->draft_ring_s_off(slot_id, s);
            dr.override_c_out = true; dr.c_out_buf = impl_->draft_ring_conv_buf; dr.c_out_base_off = impl_->draft_ring_conv_off(slot_id, s);

            @autoreleasepool {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc =
                    [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                impl_->encode_forward_body(
                    enc, cb,
                    /*M_per_slot=*/step_m2 ? 2u : 1u,
                    /*num_slots=*/1u,
                    /*fixed_slot_id=*/slot_id,
                    /*past_len=*/step_m2 ? (base_seq - 1u) : (base_seq + s),
                    /*max_seq_len_batch=*/base_seq + s + 1u,
                    /*num_loops=*/1u,
                    /*conv_bank=*/sl.draft_conv_cur,
                    step_m2 ? DoryBufferSlice::from(impl_->spec_d0_tok_buf, 0)
                            : DoryBufferSlice::from(impl_->spec_tok_buf, uint64_t(s) * sizeof(int32_t)),
                    step_m2 ? DoryBufferSlice::from(impl_->spec_d0_pos_buf, 0)
                            : DoryBufferSlice::from(impl_->spec_pos_buf, uint64_t(s) * sizeof(int32_t)),
                    DoryBufferSlice{},
                    /*need_last_logits=*/false,
                    /*need_all_logits=*/false,
                    /*need_last_argmax=*/true,
                    /*need_all_argmax=*/false,
                    DoryBufferSlice::from(impl_->spec_tok_buf, uint64_t(s + 1u) * sizeof(int32_t)),
                    /*cap=*/nullptr,
                    &dr
                );
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                impl_->mark_draft_kv_positions_written(
                    slot_id, step_m2 ? (base_seq - 1u) : (base_seq + s), step_m2 ? 2u : 1u);
                if (cb.status != MTLCommandBufferStatusCompleted) {
                    impl_->reset_slot_draft_internal(slot_id);
                    std::string msg = cb.error ? cb.error.localizedDescription.UTF8String : "unknown";
                    throw std::runtime_error("Dory2Engine::draft_rollout_greedy CPU-embed CB failed: " + msg);
                }
            }
        }
    } else {
        // Single Metal command buffer for all gamma steps writing ONLY to draft_ring[slot_id][0..gamma-1]
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc =
                [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

            for (uint32_t s = 0; s < gamma; ++s) {
                const bool step_m2 = (s == 0u && has_d0);
                DoryGdpStateRouting dr{};
                dr.use_draft_pool = true;
                if (s > 0u) {
                    dr.override_s_in = true;  dr.s_in_buf = impl_->draft_ring_s_buf;     dr.s_in_base_off = impl_->draft_ring_s_off(slot_id, s - 1u);
                    dr.override_c_in = true;  dr.c_in_buf = impl_->draft_ring_conv_buf;  dr.c_in_base_off = impl_->draft_ring_conv_off(slot_id, s - 1u);
                }
                dr.override_s_out = true; dr.s_out_buf = impl_->draft_ring_s_buf;    dr.s_out_base_off = impl_->draft_ring_s_off(slot_id, s);
                dr.override_c_out = true; dr.c_out_buf = impl_->draft_ring_conv_buf; dr.c_out_base_off = impl_->draft_ring_conv_off(slot_id, s);

                impl_->encode_forward_body(
                    enc, cb,
                    /*M_per_slot=*/step_m2 ? 2u : 1u,
                    /*num_slots=*/1u,
                    /*fixed_slot_id=*/slot_id,
                    /*past_len=*/step_m2 ? (base_seq - 1u) : (base_seq + s),
                    /*max_seq_len_batch=*/base_seq + s + 1u,
                    /*num_loops=*/1u,
                    /*conv_bank=*/sl.draft_conv_cur,
                    step_m2 ? DoryBufferSlice::from(impl_->spec_d0_tok_buf, 0)
                            : DoryBufferSlice::from(impl_->spec_tok_buf, uint64_t(s) * sizeof(int32_t)),
                    step_m2 ? DoryBufferSlice::from(impl_->spec_d0_pos_buf, 0)
                            : DoryBufferSlice::from(impl_->spec_pos_buf, uint64_t(s) * sizeof(int32_t)),
                    DoryBufferSlice{},
                    /*need_last_logits=*/false,
                    /*need_all_logits=*/false,
                    /*need_last_argmax=*/true,
                    /*need_all_argmax=*/false,
                    DoryBufferSlice::from(impl_->spec_tok_buf, uint64_t(s + 1u) * sizeof(int32_t)),
                    /*cap=*/nullptr,
                    &dr
                );
                if (s + 1u < gamma) {
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }
            }

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            impl_->mark_draft_kv_positions_written(slot_id, draft_start, draft_count);
            if (cb.status != MTLCommandBufferStatusCompleted) {
                impl_->reset_slot_draft_internal(slot_id);
                std::string msg = cb.error ? cb.error.localizedDescription.UTF8String : "unknown";
                throw std::runtime_error("Dory2Engine::draft_rollout_greedy CB failed: " + msg);
            }
        }
    }

    impl_->record_draft_ring(slot_id, base_seq, draft_start, draft_count, gamma, committed_token, stok + 1u);
    for (uint32_t s = 0; s < gamma; ++s) {
        out_draft_tokens[s] = stok[s + 1u];
    }
}

void Dory2Engine::draft_rollout_sampled(
    uint32_t slot_id,
    int32_t committed_token,
    uint32_t gamma,
    const SamplingParams& params,
    std::mt19937_64& rng,
    const std::unordered_map<int32_t, int32_t>* seen_counts,
    std::vector<int32_t>& out_draft_tokens,
    std::vector<detail::FilteredDistribution>& out_draft_dists
) {
    impl_->require_slot(slot_id, "draft_rollout_sampled");
    if (impl_->cfg.kv_mode != Dory2KvMode::PerLoop) {
        throw std::invalid_argument("Dory2Engine::draft_rollout_sampled: loop_draft requires per_loop KV mode");
    }
    if (gamma < 1u || gamma > kDoryMaxDraftK) {
        throw std::invalid_argument("Dory2Engine::draft_rollout_sampled: gamma must be in [1, 4]");
    }

    const auto& sl = impl_->slots[slot_id];
    const uint32_t base_seq = sl.seq_len;
    const uint32_t logical_draft_len = sl.draft_seq_len + (sl.draft_catchup_pending ? 1u : 0u);
    if (logical_draft_len != base_seq) {
        throw std::logic_error(
            "Dory2Engine::draft_rollout_sampled: logical_draft_len (" + std::to_string(logical_draft_len) +
            ") != target seq_len (" + std::to_string(base_seq) + ")");
    }
    const bool has_d0 = sl.draft_catchup_pending;
    if (has_d0 && base_seq == 0u) {
        throw std::logic_error("Dory2Engine::draft_rollout_sampled: draft_catchup_pending with base_seq==0");
    }
    const int32_t d0_tok = sl.draft_catchup_tok;
    const uint32_t draft_start = has_d0 ? (base_seq - 1u) : base_seq;
    const uint32_t draft_count = has_d0 ? (gamma + 1u) : gamma;
    impl_->validate_draft_capacity(slot_id, draft_start, draft_count, "draft_rollout_sampled");
    impl_->ensure_draft_buffers();
    impl_->ensure_logits_capacity(1u);
    impl_->invalidate_draft_ring(slot_id);
    impl_->invalidate_verify_ring(slot_id);

    auto* stok = static_cast<int32_t*>(impl_->spec_tok_buf.contents);
    auto* spos = static_cast<int32_t*>(impl_->spec_pos_buf.contents);
    stok[0] = committed_token;
    for (uint32_t i = 0; i <= gamma; ++i) {
        spos[i] = static_cast<int32_t>(base_seq + i);
    }
    if (has_d0) {
        auto* d0t = static_cast<int32_t*>(impl_->spec_d0_tok_buf.contents);
        auto* d0p = static_cast<int32_t*>(impl_->spec_d0_pos_buf.contents);
        d0t[0] = d0_tok;
        d0t[1] = committed_token;
        d0p[0] = static_cast<int32_t>(base_seq - 1u);
        d0p[1] = static_cast<int32_t>(base_seq);
    }

    const bool track_seen = (params.presence_penalty != 0.0f || params.repetition_penalty != 1.0f);
    std::unordered_map<int32_t, int32_t> local_seen;
    if (track_seen && seen_counts != nullptr) {
        // committed_token is already accounted for in caller's seen_counts — do NOT re-increment it!
        local_seen = *seen_counts;
    }

    out_draft_tokens.clear();
    out_draft_tokens.reserve(gamma);
    out_draft_dists.clear();
    out_draft_dists.reserve(gamma);

    id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)impl_->ctx->mtl_queue_raw();
    for (uint32_t s = 0; s < gamma; ++s) {
        const bool step_m2 = (s == 0u && has_d0);
        if (impl_->embed_is_cpu) {
            if (step_m2) {
                const int32_t pair[2] = {d0_tok, committed_token};
                impl_->fill_cpu_embed_rows(pair, 2u);
            } else {
                impl_->fill_cpu_embed_rows(stok + s, 1u);
            }
        }
        DoryGdpStateRouting dr{};
        dr.use_draft_pool = true;
        if (s > 0u) {
            dr.override_s_in = true;  dr.s_in_buf = impl_->draft_ring_s_buf;     dr.s_in_base_off = impl_->draft_ring_s_off(slot_id, s - 1u);
            dr.override_c_in = true;  dr.c_in_buf = impl_->draft_ring_conv_buf;  dr.c_in_base_off = impl_->draft_ring_conv_off(slot_id, s - 1u);
        }
        dr.override_s_out = true; dr.s_out_buf = impl_->draft_ring_s_buf;    dr.s_out_base_off = impl_->draft_ring_s_off(slot_id, s);
        dr.override_c_out = true; dr.c_out_buf = impl_->draft_ring_conv_buf; dr.c_out_base_off = impl_->draft_ring_conv_off(slot_id, s);

        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc =
                [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            impl_->encode_forward_body(
                enc, cb,
                /*M_per_slot=*/step_m2 ? 2u : 1u,
                /*num_slots=*/1u,
                /*fixed_slot_id=*/slot_id,
                /*past_len=*/step_m2 ? (base_seq - 1u) : (base_seq + s),
                /*max_seq_len_batch=*/base_seq + s + 1u,
                /*num_loops=*/1u,
                /*conv_bank=*/sl.draft_conv_cur,
                step_m2 ? DoryBufferSlice::from(impl_->spec_d0_tok_buf, 0)
                        : DoryBufferSlice::from(impl_->spec_tok_buf, uint64_t(s) * sizeof(int32_t)),
                step_m2 ? DoryBufferSlice::from(impl_->spec_d0_pos_buf, 0)
                        : DoryBufferSlice::from(impl_->spec_pos_buf, uint64_t(s) * sizeof(int32_t)),
                DoryBufferSlice{},
                /*need_last_logits=*/true,
                /*need_all_logits=*/false,
                /*need_last_argmax=*/false,
                /*need_all_argmax=*/false,
                DoryBufferSlice::from(impl_->argmax_id_buf, 0),
                /*cap=*/nullptr,
                &dr
            );
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            impl_->mark_draft_kv_positions_written(
                slot_id, step_m2 ? (base_seq - 1u) : (base_seq + s), step_m2 ? 2u : 1u);
            if (cb.status != MTLCommandBufferStatusCompleted) {
                out_draft_tokens.clear();
                out_draft_dists.clear();
                impl_->reset_slot_draft_internal(slot_id);
                std::string msg = cb.error ? cb.error.localizedDescription.UTF8String : "unknown";
                throw std::runtime_error("Dory2Engine::draft_rollout_sampled CB failed: " + msg);
            }
        }

        const auto* lg = static_cast<const float*>(impl_->logits_buf.contents);
        detail::FilteredDistribution q_dist;
        int32_t d_tok = 0;
        if (params.temperature <= 0.0f) {
            d_tok = detail::greedy_argmax_penalized(
                lg, kDoryVocabSize, params, track_seen ? &local_seen : nullptr);
            q_dist.dense = false;
            q_dist.ids.push_back(d_tok);
            q_dist.probs.push_back(1.0);
        } else {
            q_dist = detail::build_filtered_distribution(
                lg, kDoryVocabSize, params, track_seen ? &local_seen : nullptr);
            d_tok = q_dist.sample(rng);
        }
        stok[s + 1u] = d_tok;
        out_draft_tokens.push_back(d_tok);
        out_draft_dists.push_back(std::move(q_dist));
        if (track_seen) {
            ++local_seen[d_tok];
        }
    }
    impl_->record_draft_ring(slot_id, base_seq, draft_start, draft_count, gamma, committed_token, out_draft_tokens.data());
}

void Dory2Engine::verify_draft_target(
    uint32_t slot_id,
    const int32_t* seq_tokens,
    uint32_t M_verify,
    uint32_t target_num_loops,
    float* out_logits_all,
    int32_t* out_argmax_all
) {
    impl_->require_slot(slot_id, "verify_draft_target");
    if (impl_->cfg.kv_mode != Dory2KvMode::PerLoop) {
        throw std::invalid_argument("Dory2Engine::verify_draft_target: loop_draft requires per_loop KV mode");
    }
    if (M_verify < 2u || M_verify > kDoryMaxDraftK + 1u) {
        throw std::invalid_argument("Dory2Engine::verify_draft_target: M_verify must be in [2, 5]");
    }
    if (target_num_loops < 2u || target_num_loops > impl_->cfg.max_loops) {
        throw std::invalid_argument(
            "Dory2Engine::verify_draft_target: target_num_loops=" + std::to_string(target_num_loops) +
            " out of range [2, " + std::to_string(impl_->cfg.max_loops) + "]");
    }
    if (seq_tokens == nullptr) {
        throw std::invalid_argument("Dory2Engine::verify_draft_target: null seq_tokens");
    }

    const auto& sl = impl_->slots[slot_id];
    if (sl.seq_len > 0u && sl.active_num_loops != target_num_loops) {
        throw std::invalid_argument(
            "Dory2Engine::verify_draft_target: slot " + std::to_string(slot_id) +
            " active_num_loops=" + std::to_string(sl.active_num_loops) +
            " != target_num_loops=" + std::to_string(target_num_loops));
    }

    const uint32_t base_seq = sl.seq_len;
    impl_->require_slot_capacity(slot_id, M_verify, "verify_draft_target");
    impl_->validate_writable_pages_single(slot_id, base_seq, M_verify, "verify_draft_target");
    impl_->ensure_draft_buffers();
    impl_->ensure_logits_capacity(M_verify);
    impl_->invalidate_verify_ring(slot_id);

    auto* stok = static_cast<int32_t*>(impl_->spec_tok_buf.contents);
    auto* spos = static_cast<int32_t*>(impl_->spec_pos_buf.contents);
    std::memcpy(stok, seq_tokens, size_t(M_verify) * sizeof(int32_t));
    for (uint32_t i = 0; i < M_verify; ++i) {
        spos[i] = static_cast<int32_t>(base_seq + i);
    }
    if (impl_->embed_is_cpu) {
        impl_->fill_cpu_embed_rows(seq_tokens, M_verify);
    }

    DoryGdpStateRouting vr{};
    vr.verify_ring_size = M_verify + 1u;
    vr.override_s_out = true;
    vr.s_out_buf = impl_->target_verify_ring_s_buf;
    vr.s_out_base_off = impl_->target_ring_s_off(slot_id, 0u);
    vr.override_c_out = true;
    vr.c_out_buf = impl_->target_verify_ring_conv_buf;
    vr.c_out_base_off = impl_->target_ring_conv_off(slot_id, 0u);

    id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)impl_->ctx->mtl_queue_raw();
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc =
            [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

        impl_->encode_forward_body(
            enc, cb,
            /*M_per_slot=*/M_verify,
            /*num_slots=*/1u,
            /*fixed_slot_id=*/slot_id,
            /*past_len=*/base_seq,
            /*max_seq_len_batch=*/base_seq + M_verify,
            /*num_loops=*/target_num_loops,
            /*conv_bank=*/sl.conv_cur,
            DoryBufferSlice::from(impl_->spec_tok_buf, 0),
            DoryBufferSlice::from(impl_->spec_pos_buf, 0),
            DoryBufferSlice{},
            /*need_last_logits=*/false,
            /*need_all_logits=*/(out_logits_all != nullptr),
            /*need_last_argmax=*/false,
            /*need_all_argmax=*/(out_argmax_all != nullptr),
            DoryBufferSlice::from(impl_->argmax_id_buf, 0),
            /*cap=*/nullptr,
            &vr
        );

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        impl_->mark_kv_positions_written(slot_id, base_seq, M_verify);
        if (cb.status != MTLCommandBufferStatusCompleted) {
            impl_->reset_slot_internal(slot_id, /*reset_page_table=*/false);
            std::string msg = cb.error ? cb.error.localizedDescription.UTF8String : "unknown";
            throw std::runtime_error("Dory2Engine::verify_draft_target CB failed: " + msg);
        }
    }

    impl_->record_verify_ring(slot_id, base_seq, target_num_loops, M_verify - 1u, seq_tokens);
    if (out_logits_all != nullptr) {
        std::memcpy(out_logits_all, impl_->logits_buf.contents,
                    size_t(M_verify) * size_t(kDoryVocabSize) * sizeof(float));
    }
    if (out_argmax_all != nullptr) {
        std::memcpy(out_argmax_all, impl_->argmax_id_buf.contents,
                    size_t(M_verify) * sizeof(int32_t));
    }
}

void Dory2Engine::commit_spec_verify_batch(std::span<const Dory2SpecCommitItem> items) {
    impl_->require_loaded("commit_spec_verify_batch");
    impl_->commit_spec_verify_batch_internal(items);
}

GenerateStats Dory2Engine::generate(
    const std::vector<int32_t>& prompt_ids,
    const SamplingParams& params,
    std::vector<int32_t>& out_generated_ids,
    uint32_t num_loops,
    uint32_t burst_len,
    uint32_t slot_id,
    const std::function<void(int32_t, std::string_view)>& on_token
) {
    impl_->require_slot(slot_id, "generate");
    GenerateStats stats{};
    out_generated_ids.clear();
    if (prompt_ids.empty()) return stats;

    const uint32_t eff_loops = impl_->resolve_and_validate_loops(num_loops, slot_id, "generate");
    if (prompt_ids.size() > impl_->cfg.max_seq) {
        throw std::runtime_error("Dory2Engine::generate: prompt exceeds max_seq");
    }
    stats.prompt_tokens = static_cast<uint32_t>(prompt_ids.size());
    const uint32_t max_new = std::min(params.max_tokens, impl_->cfg.max_seq - stats.prompt_tokens);

    // Review #2 P2.1: preserve caller-attached private draft_page_table across generate()'s internal reset
    const bool had_priv_draft_pt = impl_->slots[slot_id].has_private_draft_page_table;
    const std::vector<uint32_t> saved_priv_draft_pt = impl_->slots[slot_id].draft_page_table;
    reset_slot(slot_id);
    if (had_priv_draft_pt) {
        set_slot_draft_page_table(slot_id, saved_priv_draft_pt);
    }
    set_slot_num_loops(slot_id, eff_loops);

    const bool greedy_fast = (params.temperature <= 0.0f &&
                              params.presence_penalty == 0.0f &&
                              params.repetition_penalty == 1.0f);
    const bool use_loop_draft = impl_->cfg.enable_loop_draft &&
                                (impl_->cfg.kv_mode == Dory2KvMode::PerLoop) &&
                                (eff_loops >= 2u);
    Sampler sampler(params.seed);
    std::mt19937_64 spec_rng(params.seed);
    std::unordered_map<int32_t, int32_t> seen_counts;
    std::vector<float> logits(greedy_fast ? 0u : size_t(kDoryVocabSize));
    int32_t next_tok = 0;

    // 1. Prefill
    const auto t_pre0 = std::chrono::steady_clock::now();
    if (use_loop_draft) {
        prefill_for_speculation(
            prompt_ids.data(),
            static_cast<uint32_t>(prompt_ids.size()),
            eff_loops,
            greedy_fast ? nullptr : logits.data(),
            greedy_fast ? &next_tok : nullptr,
            slot_id
        );
    } else {
        forward(
            prompt_ids.data(),
            static_cast<uint32_t>(prompt_ids.size()),
            greedy_fast ? nullptr : logits.data(),
            nullptr,
            greedy_fast ? &next_tok : nullptr,
            eff_loops,
            slot_id,
            nullptr
        );
    }
    const auto t_pre1 = std::chrono::steady_clock::now();
    stats.prefill_ms = std::chrono::duration<double, std::milli>(t_pre1 - t_pre0).count();

    if (max_new == 0u) return stats;
    if (!greedy_fast) {
        next_tok = sampler.sample(logits.data(), kDoryVocabSize, params, &seen_counts);
    }

    auto emit = [&](int32_t tok) {
        out_generated_ids.push_back(tok);
        stats.generated_tokens = static_cast<uint32_t>(out_generated_ids.size());
        if (on_token) {
            on_token(tok, impl_->has_tokenizer ? impl_->tokenizer.token_bytes(tok) : std::string_view{});
        }
    };

    // 2. Decode
    const auto t_dec0 = std::chrono::steady_clock::now();
    if (impl_->is_eos_token(next_tok, params.stop_token_ids)) {
        const auto t_dec1 = std::chrono::steady_clock::now();
        stats.decode_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
        return stats;
    }

    emit(next_tok);
    ++seen_counts[next_tok];

    if (use_loop_draft) {
        const uint32_t dk = std::clamp(impl_->cfg.loop_draft_k, 1u, kDoryMaxDraftK);
        while (out_generated_ids.size() < max_new) {
            const uint32_t rem = max_new - static_cast<uint32_t>(out_generated_ids.size());
            if (rem <= 1u) {
                // P1.3: Execute a single standard M=1 step when <= 1 token remains so
                // speculative state NEVER advances past the generation budget!
                impl_->flush_draft_catchup(slot_id);
                int32_t cur_tok = next_tok;
                int32_t nxt = 0;
                if (greedy_fast) {
                    forward(&cur_tok, 1u, nullptr, nullptr, &nxt, eff_loops, slot_id, nullptr);
                } else {
                    forward(&cur_tok, 1u, logits.data(), nullptr, nullptr, eff_loops, slot_id, nullptr);
                    std::vector<double> probs;
                    const bool track_seen = (params.presence_penalty != 0.0f || params.repetition_penalty != 1.0f);
                    compute_filtered_probs(logits.data(), kDoryVocabSize, params,
                                           track_seen ? &seen_counts : nullptr, probs);
                    nxt = sample_from_probs(probs, spec_rng);
                }
                impl_->run_draft_headless_chunk(&cur_tok, 1u, slot_id);
                if (impl_->is_eos_token(nxt, params.stop_token_ids)) break;
                emit(nxt);
                ++seen_counts[nxt];
                next_tok = nxt;
                break;
            }
            const uint32_t step_draft_k = std::min<uint32_t>(dk, rem - 1u);
            const Dory2SpeculateStepResult sr = greedy_fast
                ? speculate_step_greedy(next_tok, eff_loops, step_draft_k, slot_id, /*stop_on_eos=*/true, params.stop_token_ids)
                : speculate_step_sampled(next_tok, eff_loops, params, spec_rng, &seen_counts, step_draft_k, slot_id, /*stop_on_eos=*/true);
            for (int32_t tok : sr.tokens) {
                if (out_generated_ids.size() >= max_new) break;
                emit(tok);
                ++seen_counts[tok];
                next_tok = tok;
            }
            if (sr.hit_eos || sr.tokens.empty() || rem <= sr.tokens.size()) break;
        }
    } else if (greedy_fast) {
        const uint32_t b_step = std::clamp(burst_len, 1u, kDoryMaxBurstPerCb);
        std::vector<int32_t> burst_out(b_step);
        while (out_generated_ids.size() < max_new) {
            const uint32_t rem = max_new - static_cast<uint32_t>(out_generated_ids.size());
            const uint32_t n = std::min(b_step, rem);
            const uint32_t got = decode_burst_greedy(
                next_tok, n, burst_out.data(), eff_loops, slot_id,
                /*stop_on_eos=*/true, params.stop_token_ids
            );
            for (uint32_t i = 0; i < got; ++i) {
                emit(burst_out[i]);
                next_tok = burst_out[i];
            }
            if (got < n) break; // Hit EOS inside burst!
        }
    } else {
        while (out_generated_ids.size() < max_new) {
            int32_t cur_tok = next_tok;
            forward(&cur_tok, 1u, logits.data(), nullptr, nullptr, eff_loops, slot_id, nullptr);
            next_tok = sampler.sample(logits.data(), kDoryVocabSize, params, &seen_counts);
            if (impl_->is_eos_token(next_tok, params.stop_token_ids)) break;
            emit(next_tok);
            ++seen_counts[next_tok];
        }
    }

    const auto t_dec1 = std::chrono::steady_clock::now();
    stats.decode_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
    return stats;
}

void Dory2Engine::dump_intermediates(
    const std::vector<int32_t>& tokens,
    uint32_t num_loops,
    const std::filesystem::path& dump_dir,
    bool seq_decode,
    bool capture_layer_internals,
    uint32_t slot_id,
    uint32_t prefill_len
) {
    impl_->require_slot(slot_id, "dump_intermediates");
    if (tokens.empty()) {
        throw std::invalid_argument("Dory2Engine::dump_intermediates: tokens is empty");
    }
    if (prefill_len > 0u && seq_decode) {
        throw std::invalid_argument("Dory2Engine::dump_intermediates: prefill_len > 0 conflicts with seq_decode");
    }
    if (prefill_len > tokens.size()) {
        throw std::invalid_argument("Dory2Engine::dump_intermediates: prefill_len exceeds tokens.size()");
    }
    const uint32_t eff_loops = impl_->resolve_and_validate_loops(num_loops, slot_id, "dump_intermediates");
    std::filesystem::create_directories(dump_dir);

    reset_slot(slot_id);
    set_slot_num_loops(slot_id, eff_loops);

    struct AccumTensor {
        uint32_t rows = 0;
        uint32_t cols = 0;
        std::vector<float> data;
    };
    std::vector<std::string> tag_order;
    std::unordered_map<std::string, AccumTensor> accum;

    Dory2ParityHooks hooks;
    hooks.enabled = true;
    hooks.capture_layer_internals = capture_layer_internals;
    hooks.on_tensor = [&](const std::string& tag, const float* data_f32, uint32_t rows, uint32_t cols) {
        auto it = accum.find(tag);
        if (it == accum.end()) {
            tag_order.push_back(tag);
            AccumTensor t;
            t.rows = rows;
            t.cols = cols;
            t.data.assign(data_f32, data_f32 + size_t(rows) * size_t(cols));
            accum.emplace(tag, std::move(t));
        } else {
            if (it->second.cols != cols) {
                throw std::runtime_error("Dory2Engine::dump_intermediates: col mismatch on tag " + tag);
            }
            it->second.rows += rows;
            it->second.data.insert(it->second.data.end(), data_f32, data_f32 + size_t(rows) * size_t(cols));
        }
    };

    if (prefill_len > 0u) {
        forward(tokens.data(), prefill_len, nullptr, nullptr, nullptr, eff_loops, slot_id, &hooks);
        for (size_t i = prefill_len; i < tokens.size(); ++i) {
            int32_t tok = tokens[i];
            forward(&tok, 1u, nullptr, nullptr, nullptr, eff_loops, slot_id, &hooks);
        }
    } else if (seq_decode) {
        for (size_t i = 0; i < tokens.size(); ++i) {
            int32_t tok = tokens[i];
            forward(&tok, 1u, nullptr, nullptr, nullptr, eff_loops, slot_id, &hooks);
        }
    } else {
        forward(tokens.data(), static_cast<uint32_t>(tokens.size()),
                nullptr, nullptr, nullptr, eff_loops, slot_id, &hooks);
    }

    JsonValue manifest = JsonValue::object();
    manifest.set("model_dir", JsonValue(impl_->cfg.model_dir.string()));
    manifest.set("content_blake3", JsonValue(impl_->loader.manifest().content_blake3));
    manifest.set("quant_mode", JsonValue(std::string(quant_mode_name(impl_->loader.manifest().quant_mode))));
    manifest.set("num_loops", JsonValue(static_cast<int64_t>(eff_loops)));
    manifest.set("kv_mode", JsonValue(std::string(dory2_kv_mode_name(impl_->cfg.kv_mode))));
    manifest.set("kv_quant", JsonValue(std::string(dory_kv_quant_name(impl_->cfg.kv_quant))));
    manifest.set("use_wy_prefill", JsonValue(impl_->cfg.use_wy_prefill));
    manifest.set("seq_decode", JsonValue(seq_decode));
    if (prefill_len > 0u) {
        manifest.set("prefill_len", JsonValue(static_cast<int64_t>(prefill_len)));
    }

    JsonValue tok_arr = JsonValue::array();
    for (int32_t t : tokens) tok_arr.push_back(JsonValue(static_cast<int64_t>(t)));
    manifest.set("tokens", std::move(tok_arr));

    JsonValue tensors_obj = JsonValue::object();
    for (const auto& tag : tag_order) {
        const auto& t = accum.at(tag);
        const std::string fname = tag + ".bin";
        write_binary_file(dump_dir / fname, t.data.data(), t.data.size() * sizeof(float));

        JsonValue info = JsonValue::object();
        info.set("file", JsonValue(fname));
        info.set("dtype", JsonValue("float32"));
        const bool is_cpu_reconstructed = tag.ends_with(".post_state_update");
        info.set("capture_source", JsonValue(is_cpu_reconstructed ? "cpu_reconstructed" : "gpu_direct"));
        JsonValue sh = JsonValue::array();
        sh.push_back(JsonValue(static_cast<int64_t>(t.rows)));
        sh.push_back(JsonValue(static_cast<int64_t>(t.cols)));
        info.set("shape", std::move(sh));
        tensors_obj.set(tag, std::move(info));
    }
    manifest.set("tensors", std::move(tensors_obj));

    const std::string json_str = manifest.dump(2) + "\n";
    write_binary_file(dump_dir / "manifest.json", json_str.data(), json_str.size());
}

const Dory2Tokenizer& Dory2Engine::tokenizer() const noexcept { return impl_->tokenizer; }
bool Dory2Engine::has_tokenizer() const noexcept { return impl_->has_tokenizer; }
const HmqManifest& Dory2Engine::manifest() const noexcept { return impl_->loader.manifest(); }
const Dory2Config& Dory2Engine::dory2_config() const noexcept { return impl_->dory_cfg; }
const MetalContext& Dory2Engine::metal_context() const noexcept { return *impl_->ctx; }
const HmqModelLoader& Dory2Engine::loader() const noexcept { return impl_->loader; }
const DoryKernelDispatcher& Dory2Engine::kernel_dispatcher() const noexcept { return *impl_->kd; }

} // namespace hm
