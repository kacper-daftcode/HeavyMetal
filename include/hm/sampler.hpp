#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <unordered_map>
#include <utility>
#include <vector>

namespace hm {

struct SamplingParams {
    float temperature = 0.0f;       // 0.0 = deterministic greedy
    float top_p = 0.95f;
    float min_p = 0.0f;             // 0.0 = disabled; keeps tokens with prob >= min_p * max_prob
    int32_t top_k = 20;
    float presence_penalty = 0.0f;
    float repetition_penalty = 1.0f;
    uint32_t max_tokens = 512;
    uint64_t seed = 42;
    std::vector<int32_t> stop_token_ids = {248046, 248044}; // <|im_end|>, <|endoftext|>
};

class Sampler {
public:
    explicit Sampler(uint64_t seed = 42) : rng_(seed) {}

    void reset_seed(uint64_t seed) { rng_.seed(seed); }

    // Sample next token ID from FP32 logits [vocab_size].
    // `seen_counts` tracks generated token frequencies for presence/repetition penalties.
    int32_t sample(
        const float* logits,
        size_t vocab_size,
        const SamplingParams& p,
        const std::unordered_map<int32_t, int32_t>* seen_counts = nullptr
    ) {
        if (!logits || vocab_size == 0) return 0;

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

        // Greedy fast path (with or without penalties): single O(V) pass, zero allocations!
        if (p.temperature <= 0.0f) {
            int32_t best_id = 0;
            float best_val = neg_inf;
            if (!has_penalties) {
                for (size_t i = 0; i < vocab_size; ++i) {
                    const float v = logits[i];
                    if (v > best_val) {
                        best_val = v;
                        best_id = static_cast<int32_t>(i);
                    }
                }
            } else {
                for (size_t i = 0; i < vocab_size; ++i) {
                    const float v = get_logit(i);
                    if (v > best_val) {
                        best_val = v;
                        best_id = static_cast<int32_t>(i);
                    }
                }
            }
            return best_id;
        }

        const double inv_temp = 1.0 / static_cast<double>(std::max(p.temperature, 1e-6f));
        const bool use_topk = (p.top_k > 0 && static_cast<size_t>(p.top_k) < vocab_size);
        const bool use_topp = (p.top_p > 0.0f && p.top_p < 1.0f);
        const bool use_minp = (p.min_p > 0.0f);

        // Pure temperature softmax (with optional min_p) without top-k / top-p truncation:
        // O(V) without sorting 248K pairs! Note prob_i >= min_p * max_prob iff exp((v - max_l)*inv_temp) >= min_p.
        if (!use_topk && !use_topp) {
            float max_l = neg_inf;
            int32_t max_id = 0;
            for (size_t i = 0; i < vocab_size; ++i) {
                const float v = get_logit(i);
                if (v > max_l) {
                    max_l = v;
                    max_id = static_cast<int32_t>(i);
                }
            }
            if (!std::isfinite(max_l)) return max_id;
            if (use_minp && p.min_p >= 1.0f) return max_id;

            const double minp_thresh = use_minp ? static_cast<double>(p.min_p) : 0.0;
            std::vector<double> probs(vocab_size);
            double sum = 0.0;
            for (size_t i = 0; i < vocab_size; ++i) {
                const float v = get_logit(i);
                double pr = std::isfinite(v)
                                ? std::exp((static_cast<double>(v) - static_cast<double>(max_l)) * inv_temp)
                                : 0.0;
                if (use_minp && static_cast<int32_t>(i) != max_id && pr < minp_thresh) {
                    pr = 0.0;
                }
                probs[i] = pr;
                sum += pr;
            }
            if (!(sum > 0.0) || !std::isfinite(sum)) return max_id;

            std::uniform_real_distribution<double> u01(0.0, sum);
            const double r = u01(rng_);
            double acc = 0.0;
            for (size_t i = 0; i < vocab_size; ++i) {
                acc += probs[i];
                if (r < acc) return static_cast<int32_t>(i);
            }
            return max_id;
        }

        // Candidate selection: size-k min-heap (zero 2 MiB full-vocab copy!) or full vocab for top-p only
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
                const int32_t id = static_cast<int32_t>(i);
                const float v = get_logit(i);
                if (cands.size() < k) {
                    cands.emplace_back(v, id);
                    if (cands.size() == k) std::make_heap(cands.begin(), cands.end(), cmp);
                } else if (v > cands.front().first) {
                    std::pop_heap(cands.begin(), cands.end(), cmp);
                    cands.back() = {v, id};
                    std::push_heap(cands.begin(), cands.end(), cmp);
                }
            }
        } else {
            cands.resize(vocab_size);
            for (size_t i = 0; i < vocab_size; ++i) {
                cands[i] = {get_logit(i), static_cast<int32_t>(i)};
            }
        }

        std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) {
            if (a.first != b.first) return a.first > b.first;
            return a.second < b.second;
        });

        const double max_l = static_cast<double>(cands[0].first);
        if (!std::isfinite(max_l)) return cands[0].second;

        double sum = 0.0;
        std::vector<double> probs(cands.size());
        for (size_t i = 0; i < cands.size(); ++i) {
            const double val = static_cast<double>(cands[i].first);
            const double pr = std::isfinite(val) ? std::exp((val - max_l) * inv_temp) : 0.0;
            probs[i] = pr;
            sum += pr;
        }
        if (!(sum > 0.0) || !std::isfinite(sum)) return cands[0].second;
        const double inv_sum = 1.0 / sum;
        for (double& pr : probs) pr *= inv_sum;

        // min_p relative probability truncation (always keeps top-1)
        size_t keep = probs.size();
        if (use_minp) {
            if (p.min_p >= 1.0f) {
                keep = 1;
            } else {
                const double min_thresh = static_cast<double>(p.min_p) * probs[0];
                size_t k_minp = 1;
                while (k_minp < keep && probs[k_minp] >= min_thresh) {
                    ++k_minp;
                }
                keep = k_minp;
            }
            if (use_topp && keep > 1) {
                double minp_sum = 0.0;
                for (size_t i = 0; i < keep; ++i) minp_sum += probs[i];
                if (minp_sum > 0.0 && std::isfinite(minp_sum)) {
                    const double inv_minp = 1.0 / minp_sum;
                    for (size_t i = 0; i < keep; ++i) probs[i] *= inv_minp;
                }
            }
        }

        // Top-p nucleus truncation
        if (use_topp) {
            double cum = 0.0;
            for (size_t i = 0; i < keep; ++i) {
                cum += probs[i];
                if (cum >= static_cast<double>(p.top_p)) {
                    keep = i + 1;
                    break;
                }
            }
        }

        double kept_sum = 0.0;
        for (size_t i = 0; i < keep; ++i) kept_sum += probs[i];
        if (!(kept_sum > 0.0) || !std::isfinite(kept_sum)) {
            return cands[0].second;
        }

        std::uniform_real_distribution<double> u01(0.0, kept_sum);
        const double r = u01(rng_);
        double acc = 0.0;
        for (size_t i = 0; i < keep; ++i) {
            acc += probs[i];
            if (r < acc) return cands[i].second;
        }
        return cands[keep - 1].second;
    }

private:
    std::mt19937_64 rng_;
};

} // namespace hm
