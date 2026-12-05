#pragma once

#include "hm/kernels.hpp"
#include "hm/loader.hpp"
#include "hm/metal_context.hpp"
#include "hm/qsa_ple.hpp"
#include "hm/sampler.hpp"
#include "hm/types.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <queue>
#include <random>
#include <span>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

namespace hm {

// ============================================================================
// 1. MTP3 Draft & Speculative Verification Data Structures (Pure C++20)
// ============================================================================

struct MtpDraftResult {
    std::vector<int32_t> draft_tokens; // Proposed K tokens (K <= 3)
    std::vector<float> draft_logprobs; // Exact log q_k(draft_tokens[k]) for each step
    std::vector<float> draft_logits;   // Optional [K * vocab_size] FP32 (populated when return_logits=true)
    uint32_t start_pos = 0;            // MTP KV cache position before drafting
    uint32_t end_pos = 0;              // MTP KV cache position after drafting (start_pos + K)
    double draft_ms = 0.0;             // Elapsed GPU + host wall time in ms for K draft steps
};

struct SpeculativeVerifyResult {
    std::vector<int32_t> emitted_tokens; // Length in [1, K + 1]: accepted drafts + (correction or bonus token)
    uint32_t num_drafted = 0;            // K
    uint32_t num_accepted = 0;           // 0 .. K (draft tokens accepted; excludes correction/bonus)
    bool all_accepted = false;           // True iff num_accepted == num_drafted (bonus token emitted)
    int32_t rejected_index = -1;         // First rejected draft index in [0, K-1], or -1 if all accepted
};

namespace detail {

inline float apply_sampling_penalties(
    float v,
    int32_t id,
    const SamplingParams& p,
    const std::unordered_map<int32_t, int32_t>* seen_counts
) noexcept {
    if (seen_counts) {
        auto it = seen_counts->find(id);
        if (it != seen_counts->end() && it->second > 0) {
            v -= p.presence_penalty;
            if (p.repetition_penalty != 1.0f) {
                v = (v > 0.0f) ? (v / p.repetition_penalty) : (v * p.repetition_penalty);
            }
        }
    }
    return v;
}

inline int32_t greedy_argmax_penalized(
    const float* logits,
    size_t vocab_size,
    const SamplingParams& p,
    const std::unordered_map<int32_t, int32_t>* seen_counts
) noexcept {
    if (vocab_size == 0) return 0;
    const bool has_penalties = (seen_counts != nullptr && !seen_counts->empty() &&
                                (p.presence_penalty != 0.0f || p.repetition_penalty != 1.0f));
    int32_t best_id = 0;
    float best_val = has_penalties ? apply_sampling_penalties(logits[0], 0, p, seen_counts) : logits[0];
    if (!has_penalties) {
        for (size_t i = 1; i < vocab_size; ++i) {
            if (logits[i] > best_val) {
                best_val = logits[i];
                best_id = static_cast<int32_t>(i);
            }
        }
    } else {
        for (size_t i = 1; i < vocab_size; ++i) {
            const float v = apply_sampling_penalties(logits[i], static_cast<int32_t>(i), p, seen_counts);
            if (v > best_val) {
                best_val = v;
                best_id = static_cast<int32_t>(i);
            }
        }
    }
    return best_id;
}

struct FilteredDistribution {
    std::vector<int32_t> ids;
    std::vector<double> probs;
    bool dense = false;
    std::vector<double> dense_probs;

    double prob_of(int32_t id) const noexcept {
        if (id < 0) return 0.0;
        if (dense) {
            const size_t uid = static_cast<size_t>(id);
            return (uid < dense_probs.size()) ? dense_probs[uid] : 0.0;
        }
        for (size_t i = 0; i < ids.size(); ++i) {
            if (ids[i] == id) return probs[i];
        }
        return 0.0;
    }

    int32_t sample(std::mt19937_64& rng) const {
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        const double r = u01(rng);
        double acc = 0.0;
        if (dense) {
            for (size_t i = 0; i < dense_probs.size(); ++i) {
                acc += dense_probs[i];
                if (r < acc) return static_cast<int32_t>(i);
            }
            return dense_probs.empty() ? 0 : static_cast<int32_t>(dense_probs.size() - 1);
        }
        for (size_t i = 0; i < probs.size(); ++i) {
            acc += probs[i];
            if (r < acc) return ids[i];
        }
        return ids.empty() ? 0 : ids.back();
    }
};

// Exact temperature + top-k + top-p + penalty filtered probability distribution matching hm::Sampler.
inline FilteredDistribution build_filtered_distribution(
    const float* logits,
    size_t vocab_size,
    const SamplingParams& p,
    const std::unordered_map<int32_t, int32_t>* seen_counts
) {
    FilteredDistribution dist;
    if (vocab_size == 0) return dist;

    const double inv_temp = 1.0 / static_cast<double>(std::max(p.temperature, 1e-6f));
    const bool has_penalties = (seen_counts != nullptr && !seen_counts->empty() &&
                                (p.presence_penalty != 0.0f || p.repetition_penalty != 1.0f));
    const bool use_topk = (p.top_k > 0 && static_cast<size_t>(p.top_k) < vocab_size);
    const bool use_topp = (p.top_p > 0.0f && p.top_p < 1.0f);

    // Pure temperature softmax without top-k / top-p truncation: single O(V) dense pass
    if (!use_topk && !use_topp) {
        dist.dense = true;
        dist.dense_probs.resize(vocab_size);
        float max_l = -1e38f;
        for (size_t i = 0; i < vocab_size; ++i) {
            const float v = has_penalties
                                ? apply_sampling_penalties(logits[i], static_cast<int32_t>(i), p, seen_counts)
                                : logits[i];
            if (v > max_l) max_l = v;
        }
        double sum = 0.0;
        for (size_t i = 0; i < vocab_size; ++i) {
            const float v = has_penalties
                                ? apply_sampling_penalties(logits[i], static_cast<int32_t>(i), p, seen_counts)
                                : logits[i];
            const double pr = std::exp((static_cast<double>(v) - static_cast<double>(max_l)) * inv_temp);
            dist.dense_probs[i] = pr;
            sum += pr;
        }
        const double inv_sum = (sum > 0.0) ? (1.0 / sum) : (1.0 / static_cast<double>(vocab_size));
        for (double& pr : dist.dense_probs) pr *= inv_sum;
        return dist;
    }

    std::vector<std::pair<float, int32_t>> cands;
    if (use_topk) {
        const size_t k = static_cast<size_t>(p.top_k);
        // Min-heap of size k where top() is the smallest value (largest id on tie)
        struct WorseFirst {
            bool operator()(const std::pair<float, int32_t>& a,
                            const std::pair<float, int32_t>& b) const noexcept {
                if (a.first != b.first) return a.first > b.first;
                return a.second < b.second;
            }
        };
        std::vector<std::pair<float, int32_t>> heap;
        heap.reserve(k);
        WorseFirst cmp;
        for (size_t i = 0; i < vocab_size; ++i) {
            const int32_t id = static_cast<int32_t>(i);
            const float v = has_penalties ? apply_sampling_penalties(logits[i], id, p, seen_counts) : logits[i];
            if (heap.size() < k) {
                heap.emplace_back(v, id);
                if (heap.size() == k) std::make_heap(heap.begin(), heap.end(), cmp);
            } else if (v > heap.front().first) {
                std::pop_heap(heap.begin(), heap.end(), cmp);
                heap.back() = {v, id};
                std::push_heap(heap.begin(), heap.end(), cmp);
            }
        }
        cands = std::move(heap);
    } else {
        cands.resize(vocab_size);
        for (size_t i = 0; i < vocab_size; ++i) {
            const int32_t id = static_cast<int32_t>(i);
            const float v = has_penalties ? apply_sampling_penalties(logits[i], id, p, seen_counts) : logits[i];
            cands[i] = {v, id};
        }
    }

    std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    });

    const double max_l = static_cast<double>(cands[0].first);
    std::vector<double> probs(cands.size());
    double sum = 0.0;
    for (size_t i = 0; i < cands.size(); ++i) {
        const double pr = std::exp((static_cast<double>(cands[i].first) - max_l) * inv_temp);
        probs[i] = pr;
        sum += pr;
    }
    const double inv_sum = (sum > 0.0) ? (1.0 / sum) : (1.0 / static_cast<double>(probs.size()));
    for (double& pr : probs) pr *= inv_sum;

    size_t keep = probs.size();
    if (use_topp) {
        double cum = 0.0;
        for (size_t i = 0; i < probs.size(); ++i) {
            cum += probs[i];
            if (cum >= static_cast<double>(p.top_p)) {
                keep = i + 1;
                break;
            }
        }
    }

    double kept_sum = 0.0;
    for (size_t i = 0; i < keep; ++i) kept_sum += probs[i];
    const double inv_kept = (kept_sum > 0.0) ? (1.0 / kept_sum) : (1.0 / static_cast<double>(keep));

    dist.dense = false;
    dist.ids.resize(keep);
    dist.probs.resize(keep);
    for (size_t i = 0; i < keep; ++i) {
        dist.ids[i] = cands[i].second;
        dist.probs[i] = probs[i] * inv_kept;
    }
    return dist;
}

inline int32_t sample_residual_distribution(
    const FilteredDistribution& p_dist,
    const FilteredDistribution& q_dist,
    std::mt19937_64& rng
) {
    // Only tokens with p(v) > 0 can have max(0, p(v) - q(v)) > 0.
    std::vector<int32_t> r_ids;
    std::vector<double> r_probs;
    double z = 0.0;

    if (p_dist.dense) {
        r_ids.reserve(64);
        r_probs.reserve(64);
        for (size_t i = 0; i < p_dist.dense_probs.size(); ++i) {
            const double diff = p_dist.dense_probs[i] - q_dist.prob_of(static_cast<int32_t>(i));
            if (diff > 0.0) {
                r_ids.push_back(static_cast<int32_t>(i));
                r_probs.push_back(diff);
                z += diff;
            }
        }
    } else {
        r_ids.reserve(p_dist.ids.size());
        r_probs.reserve(p_dist.ids.size());
        for (size_t i = 0; i < p_dist.ids.size(); ++i) {
            const int32_t id = p_dist.ids[i];
            const double diff = p_dist.probs[i] - q_dist.prob_of(id);
            if (diff > 0.0) {
                r_ids.push_back(id);
                r_probs.push_back(diff);
                z += diff;
            }
        }
    }

    if (z <= 1e-12 || r_ids.empty()) {
        return p_dist.sample(rng);
    }

    std::uniform_real_distribution<double> u01(0.0, z);
    const double r = u01(rng);
    double acc = 0.0;
    for (size_t i = 0; i < r_probs.size(); ++i) {
        acc += r_probs[i];
        if (r < acc) return r_ids[i];
    }
    return r_ids.back();
}

} // namespace detail

// Exact greedy AND stochastic speculative rejection sampling (Leviathan et al. 2023).
//   - Greedy (params.temperature <= 0): 100% bit-exact parity with standard autoregressive argmax.
//   - Stochastic (params.temperature > 0): accept draft d_i with prob min(1, p_target(d_i) / p_draft(d_i));
//     on first rejection sample from normalized max(0, p_target - p_draft); if all K accepted,
//     sample bonus token K+1 from p_target[K]. 100% lossless target distribution!
//   - target_logits: [(K + 1) * vocab_size] FP32
//   - draft_logits : [K * vocab_size] FP32 (may be nullptr when temperature <= 0 or K == 0)
inline SpeculativeVerifyResult verify_speculative(
    std::span<const int32_t> draft_tokens,
    const float* target_logits,
    const float* draft_logits,
    size_t vocab_size,
    const SamplingParams& params,
    std::mt19937_64& rng,
    const std::unordered_map<int32_t, int32_t>* seen_counts = nullptr
) {
    const uint32_t K = static_cast<uint32_t>(draft_tokens.size());
    SpeculativeVerifyResult res{};
    res.num_drafted = K;
    res.emitted_tokens.reserve(K + 1u);

    if (!target_logits || vocab_size == 0) {
        throw std::invalid_argument("verify_speculative: target_logits and vocab_size must be non-zero");
    }

    const bool has_penalties = (params.presence_penalty != 0.0f || params.repetition_penalty != 1.0f);
    std::unordered_map<int32_t, int32_t> local_seen;
    const std::unordered_map<int32_t, int32_t>* active_seen = seen_counts;
    if (has_penalties) {
        if (seen_counts) local_seen = *seen_counts;
        active_seen = &local_seen;
    }

    // --- Path A: Deterministic Greedy (100% bit-exact parity with autoregressive decoding) ---
    if (params.temperature <= 0.0f) {
        for (uint32_t i = 0; i < K; ++i) {
            const float* t_row = target_logits + size_t(i) * vocab_size;
            const int32_t target_tok = detail::greedy_argmax_penalized(t_row, vocab_size, params, active_seen);
            if (target_tok == draft_tokens[i]) {
                res.emitted_tokens.push_back(draft_tokens[i]);
                ++res.num_accepted;
                if (has_penalties) ++local_seen[draft_tokens[i]];
            } else {
                res.emitted_tokens.push_back(target_tok);
                res.all_accepted = false;
                res.rejected_index = static_cast<int32_t>(i);
                return res;
            }
        }
        // All K draft tokens accepted -> emit bonus token from row K
        const float* bonus_row = target_logits + size_t(K) * vocab_size;
        const int32_t bonus_tok = detail::greedy_argmax_penalized(bonus_row, vocab_size, params, active_seen);
        res.emitted_tokens.push_back(bonus_tok);
        res.all_accepted = true;
        res.rejected_index = -1;
        return res;
    }

    // --- Path B: Exact Stochastic Speculative Rejection Sampling (Leviathan et al. 2023) ---
    if (K > 0 && !draft_logits) {
        throw std::invalid_argument("verify_speculative: draft_logits required when temperature > 0 and K > 0");
    }

    std::uniform_real_distribution<double> u01(0.0, 1.0);
    for (uint32_t i = 0; i < K; ++i) {
        const float* t_row = target_logits + size_t(i) * vocab_size;
        const float* d_row = draft_logits + size_t(i) * vocab_size;
        auto p_dist = detail::build_filtered_distribution(t_row, vocab_size, params, active_seen);
        auto q_dist = detail::build_filtered_distribution(d_row, vocab_size, params, active_seen);

        const int32_t d_tok = draft_tokens[i];
        const double p_x = p_dist.prob_of(d_tok);
        const double q_x = q_dist.prob_of(d_tok);
        const double accept_prob = (q_x > 0.0) ? std::min(1.0, p_x / q_x) : ((p_x > 0.0) ? 1.0 : 0.0);

        if (u01(rng) < accept_prob) {
            res.emitted_tokens.push_back(d_tok);
            ++res.num_accepted;
            if (has_penalties) ++local_seen[d_tok];
        } else {
            const int32_t repl_tok = detail::sample_residual_distribution(p_dist, q_dist, rng);
            res.emitted_tokens.push_back(repl_tok);
            res.all_accepted = false;
            res.rejected_index = static_cast<int32_t>(i);
            return res;
        }
    }

    // All K accepted -> sample bonus token from p_target[K]
    const float* bonus_row = target_logits + size_t(K) * vocab_size;
    auto bonus_dist = detail::build_filtered_distribution(bonus_row, vocab_size, params, active_seen);
    res.emitted_tokens.push_back(bonus_dist.sample(rng));
    res.all_accepted = true;
    res.rejected_index = -1;
    return res;
}

// Direct probability-vector variant of Leviathan-2023 stochastic rejection sampling.
// target_probs: [(K + 1) * vocab_size] normalized probabilities
// draft_probs : [K * vocab_size] normalized probabilities
inline SpeculativeVerifyResult verify_speculative_probs(
    std::span<const int32_t> draft_tokens,
    const float* target_probs,
    const float* draft_probs,
    size_t vocab_size,
    std::mt19937_64& rng
) {
    const uint32_t K = static_cast<uint32_t>(draft_tokens.size());
    SpeculativeVerifyResult res{};
    res.num_drafted = K;
    res.emitted_tokens.reserve(K + 1u);

    if (!target_probs || vocab_size == 0 || (K > 0 && !draft_probs)) {
        throw std::invalid_argument("verify_speculative_probs: invalid probability pointers or vocab_size");
    }

    auto sample_row = [&](const float* row) -> int32_t {
        double sum = 0.0;
        for (size_t v = 0; v < vocab_size; ++v) sum += std::max(0.0, static_cast<double>(row[v]));
        std::uniform_real_distribution<double> u(0.0, sum > 0.0 ? sum : 1.0);
        const double r = u(rng);
        double acc = 0.0;
        for (size_t v = 0; v < vocab_size; ++v) {
            acc += std::max(0.0, static_cast<double>(row[v]));
            if (r < acc) return static_cast<int32_t>(v);
        }
        return static_cast<int32_t>(vocab_size - 1);
    };

    std::uniform_real_distribution<double> u01(0.0, 1.0);
    for (uint32_t i = 0; i < K; ++i) {
        const float* p = target_probs + size_t(i) * vocab_size;
        const float* q = draft_probs + size_t(i) * vocab_size;
        const int32_t d = draft_tokens[i];
        const double p_x = (d >= 0 && static_cast<size_t>(d) < vocab_size) ? static_cast<double>(p[d]) : 0.0;
        const double q_x = (d >= 0 && static_cast<size_t>(d) < vocab_size) ? static_cast<double>(q[d]) : 0.0;
        const double accept_prob = (q_x > 0.0) ? std::min(1.0, p_x / q_x) : ((p_x > 0.0) ? 1.0 : 0.0);

        if (u01(rng) < accept_prob) {
            res.emitted_tokens.push_back(d);
            ++res.num_accepted;
        } else {
            double z = 0.0;
            for (size_t v = 0; v < vocab_size; ++v) {
                const double diff = static_cast<double>(p[v]) - static_cast<double>(q[v]);
                if (diff > 0.0) z += diff;
            }
            int32_t repl = 0;
            if (z <= 1e-12) {
                repl = sample_row(p);
            } else {
                std::uniform_real_distribution<double> ur(0.0, z);
                const double r = ur(rng);
                double acc = 0.0;
                repl = static_cast<int32_t>(vocab_size - 1);
                for (size_t v = 0; v < vocab_size; ++v) {
                    const double diff = static_cast<double>(p[v]) - static_cast<double>(q[v]);
                    if (diff > 0.0) {
                        acc += diff;
                        if (r < acc) {
                            repl = static_cast<int32_t>(v);
                            break;
                        }
                    }
                }
            }
            res.emitted_tokens.push_back(repl);
            res.all_accepted = false;
            res.rejected_index = static_cast<int32_t>(i);
            return res;
        }
    }

    res.emitted_tokens.push_back(sample_row(target_probs + size_t(K) * vocab_size));
    res.all_accepted = true;
    res.rejected_index = -1;
    return res;
}

// ============================================================================
// 2. Metal 4.1 Batched MTP & GDN Kernel Dispatcher (Pure C++20 Interface)
// ============================================================================

class MtpBatchDispatcher {
public:
    explicit MtpBatchDispatcher(const MetalContext& ctx);

    // Fuse e [M, hidden] + hs [M * hc_count, hidden] -> x_mtp [M, hc_count * hidden]
    void encode_mtp_broadcast_add_hc4(
        void* mtl_encoder_raw,
        void* e_buf, uint64_t e_off,
        void* hs_buf, uint64_t hs_off,
        void* x_mtp_buf, uint64_t x_mtp_off,
        uint32_t M,
        uint32_t hidden = 2048,
        uint32_t hc_count = 4
    ) const;

    // Batched causal conv1d+SiLU across C=1..8 concurrent slots in ONE launch
    void encode_gdn_conv1d_silu_batched(
        void* mtl_encoder_raw,
        void* qkvz_buf, uint64_t qkvz_off,
        const LoadedTensor& conv_w,
        void* conv_state_pool_buf, uint64_t conv_state_pool_off,
        void* qkv_out_buf, uint64_t qkv_out_off,
        void* slot_ids_buf, uint64_t slot_ids_off,
        void* slot_offsets_buf, uint64_t slot_offsets_off,
        uint32_t num_slots,
        uint32_t conv_dim = 8192,
        uint32_t src_stride = 12288,
        uint32_t conv_state_stride = 8192u * 3u
    ) const;

    // Batched register-resident GDN recurrence across C=1..8 slots (Grid: 4 x 32 x C)
    void encode_gdn_delta_recurrent_batched(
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
        uint32_t num_k_heads = 16,
        uint32_t num_v_heads = 32,
        uint32_t head_dim = 128,
        uint32_t conv_dim = 8192,
        uint32_t ab_stride = 64,
        uint32_t state_slot_stride = 32u * 128u * 128u,
        float eps = 1e-6f
    ) const;

    // Full batched GDN core: conv1d_silu_batched -> delta_recurrent_batched -> rmsnorm_gated
    void encode_gdn_core_batched(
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
        float eps = 1e-6f
    ) const;

    // Coalesced 128-bit GPU snapshot save/restore copy for GDN state rollback & PrefixCache anchors
    void encode_gdn_state_snapshot_copy(
        void* mtl_encoder_raw,
        void* src_buf, uint64_t src_off,
        void* dst_buf, uint64_t dst_off,
        uint64_t src_base_bytes,
        uint64_t dst_base_bytes,
        uint64_t src_layer_stride_bytes,
        uint64_t dst_layer_stride_bytes,
        uint32_t bytes_per_layer,
        uint32_t num_layers = 1
    ) const;

    // Fast GPU exact log-softmax logprob for K selected tokens using max_vals from hm_argmax_f32
    void encode_selected_logprob_f32(
        void* mtl_encoder_raw,
        void* logits_f32_buf, uint64_t logits_f32_off,
        void* selected_ids_buf, uint64_t selected_ids_off,
        void* max_vals_buf, uint64_t max_vals_off,
        void* out_logprobs_buf, uint64_t out_logprobs_off,
        uint32_t K,
        uint32_t vocab_size = 248320
    ) const;

private:
    const MetalContext& ctx_;
};

// ============================================================================
// 3. Qwen4 MTP3 Drafter (Real Weights, Own QSA KV Cache + Exact Rollback)
// ============================================================================

struct Mtp3Config {
    uint32_t max_seq_len = 8192;
    uint32_t max_slots = 1;       // 1 for single-seq, up to 8 for continuous batching
    uint32_t max_draft_k = 3;     // Qwen4 MTP3 default K = 3
    uint32_t prefill_chunk = 512;
    bool fast_i8_prefill = false;
};

class Mtp3Drafter {
public:
    Mtp3Drafter();
    ~Mtp3Drafter();

    Mtp3Drafter(const Mtp3Drafter&) = delete;
    Mtp3Drafter& operator=(const Mtp3Drafter&) = delete;

    // Returns true if the loaded HMQ manifest contains Qwen4 `mtp.*` weights.
    static bool has_mtp_weights(const HmqManifest& manifest) noexcept;

    // Bind all `mtp.*` + `embed_tokens` + `lm_head` weights from an already-loaded HmqModelLoader
    // and allocate MTP's own QSA KV cache(s) + scratch buffers.
    void init(const MetalContext& ctx, const HmqModelLoader& loader, Mtp3Config cfg = {});

    bool is_initialized() const noexcept;
    const Mtp3Config& config() const noexcept;
    uint32_t vocab_size() const noexcept;

    // Reset MTP QSA KV cache & indexer state for `slot_id`.
    void reset(uint32_t slot_id = 0);

    // Cleanly roll back MTP's QSA KV cache and indexer compression tail to `pos <= seq_len(slot_id)`.
    void rollback_to(uint32_t pos, uint32_t slot_id = 0);

    // Current MTP KV cache sequence length for `slot_id`.
    uint32_t seq_len(uint32_t slot_id = 0) const noexcept;

    // Sync MTP QSA KV cache on M tokens starting at `past_len` (no lm_head computed).
    // h_streams_4 : [M, 8192] BF16 (4-stream trunk hidden states before final mixer)
    // next_tokens : [M] int32 (shifted next tokens aligned with h_streams_4)
    void prefill_mtp(
        const bf16_t* h_streams_4,
        const int32_t* next_tokens,
        uint32_t M,
        uint32_t past_len,
        uint32_t slot_id = 0,
        const int32_t* rope_pos_3d = nullptr
    );

    // Zero-copy GPU buffer variant of prefill_mtp (h_streams_buf is bridged id<MTLBuffer>).
    void prefill_mtp_gpu(
        void* h_streams_buf,
        uint64_t h_streams_off,
        const int32_t* next_tokens,
        uint32_t M,
        uint32_t past_len,
        uint32_t slot_id = 0,
        const int32_t* rope_pos_3d = nullptr
    );

    // Run K chained MTP draft steps (default K=3) starting from 4-stream hidden `h_last_4stream [8192]`
    // and `committed_token` at MTP KV position `pos`.
    //   - Greedy (sampling == nullptr or sampling->temperature <= 0 with no penalties):
    //     executes ALL K steps inside a SINGLE fused Metal command buffer via GPU argmax + logprob!
    //   - Stochastic (sampling->temperature > 0):
    //     samples each step with exact filtered distribution matching verify_speculative().
    MtpDraftResult draft_k(
        const bf16_t* h_last_4stream,
        int32_t committed_token,
        uint32_t pos,
        uint32_t K = 3,
        bool return_logits = false,
        const SamplingParams* sampling = nullptr,
        std::mt19937_64* rng = nullptr,
        const std::unordered_map<int32_t, int32_t>* seen_counts = nullptr,
        uint32_t slot_id = 0
    );

    // Zero-copy GPU buffer variant of draft_k (h_last_buf is bridged id<MTLBuffer>).
    MtpDraftResult draft_k_gpu(
        void* h_last_buf,
        uint64_t h_last_off,
        int32_t committed_token,
        uint32_t pos,
        uint32_t K = 3,
        bool return_logits = false,
        const SamplingParams* sampling = nullptr,
        std::mt19937_64* rng = nullptr,
        const std::unordered_map<int32_t, int32_t>* seen_counts = nullptr,
        uint32_t slot_id = 0
    );

    // Static convenience alias to exact Leviathan-2023 speculative verifier.
    static SpeculativeVerifyResult verify_speculative(
        std::span<const int32_t> draft_tokens,
        const float* target_logits,
        const float* draft_logits,
        size_t vocab_size,
        const SamplingParams& params,
        std::mt19937_64& rng,
        const std::unordered_map<int32_t, int32_t>* seen_counts = nullptr
    ) {
        return hm::verify_speculative(draft_tokens, target_logits, draft_logits, vocab_size, params, rng, seen_counts);
    }

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace hm
