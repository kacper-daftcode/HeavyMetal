#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <random>
#include <unordered_map>
#include <vector>

namespace hm {

struct SamplingParams {
    float temperature = 0.0f;       // 0.0 = deterministic greedy
    float top_p = 0.95f;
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
        if (p.temperature <= 0.0f && p.presence_penalty == 0.0f && p.repetition_penalty == 1.0f) {
            int32_t best_id = 0;
            float best_val = logits[0];
            for (size_t i = 1; i < vocab_size; ++i) {
                if (logits[i] > best_val) {
                    best_val = logits[i];
                    best_id = static_cast<int32_t>(i);
                }
            }
            return best_id;
        }

        // Fast candidate pre-filter: find top-K (or full vocab if top_k <= 0)
        std::vector<std::pair<float, int32_t>> cands;
        if (p.top_k > 0 && static_cast<size_t>(p.top_k) < vocab_size) {
            cands.reserve(static_cast<size_t>(p.top_k) * 2);
            // Quick threshold pass using partial sort on full vector
            std::vector<std::pair<float, int32_t>> all(vocab_size);
            for (size_t i = 0; i < vocab_size; ++i) {
                float v = logits[i];
                if (seen_counts) {
                    auto it = seen_counts->find(static_cast<int32_t>(i));
                    if (it != seen_counts->end() && it->second > 0) {
                        v -= p.presence_penalty;
                        if (p.repetition_penalty != 1.0f) {
                            v = (v > 0.0f) ? (v / p.repetition_penalty) : (v * p.repetition_penalty);
                        }
                    }
                }
                all[i] = {v, static_cast<int32_t>(i)};
            }
            const size_t k = static_cast<size_t>(p.top_k);
            std::nth_element(all.begin(), all.begin() + k, all.end(),
                             [](const auto& a, const auto& b) { return a.first > b.first; });
            all.resize(k);
            std::sort(all.begin(), all.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });
            cands = std::move(all);
        } else {
            cands.resize(vocab_size);
            for (size_t i = 0; i < vocab_size; ++i) {
                float v = logits[i];
                if (seen_counts) {
                    auto it = seen_counts->find(static_cast<int32_t>(i));
                    if (it != seen_counts->end() && it->second > 0) {
                        v -= p.presence_penalty;
                        if (p.repetition_penalty != 1.0f) {
                            v = (v > 0.0f) ? (v / p.repetition_penalty) : (v * p.repetition_penalty);
                        }
                    }
                }
                cands[i] = {v, static_cast<int32_t>(i)};
            }
            std::sort(cands.begin(), cands.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });
        }

        if (p.temperature <= 0.0f) {
            return cands[0].second;
        }

        // Temperature-scaled softmax
        const float inv_temp = 1.0f / p.temperature;
        const float max_l = cands[0].first;
        double sum = 0.0;
        std::vector<double> probs(cands.size());
        for (size_t i = 0; i < cands.size(); ++i) {
            double pr = std::exp(static_cast<double>((cands[i].first - max_l) * inv_temp));
            probs[i] = pr;
            sum += pr;
        }
        for (double& pr : probs) pr /= sum;

        // Top-p nucleus truncation
        size_t keep = probs.size();
        if (p.top_p > 0.0f && p.top_p < 1.0f) {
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

        std::uniform_real_distribution<double> u01(0.0, kept_sum);
        double r = u01(rng_);
        double acc = 0.0;
        for (size_t i = 0; i < keep; ++i) {
            acc += probs[i];
            if (r <= acc) return cands[i].second;
        }
        return cands[keep - 1].second;
    }

private:
    std::mt19937_64 rng_;
};

} // namespace hm
