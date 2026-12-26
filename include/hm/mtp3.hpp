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
#include <limits>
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
    const std::unordered_map<int32_t, int32_t>* seen_counts,
    const int32_t* id_map = nullptr
) noexcept {
    if (!logits || vocab_size == 0) return 0;
    const bool has_penalties = (seen_counts != nullptr && !seen_counts->empty() &&
                                (p.presence_penalty != 0.0f || p.repetition_penalty != 1.0f));
    int32_t best_id = id_map ? id_map[0] : 0;
    float best_val = -std::numeric_limits<float>::infinity();
    if (!has_penalties) {
        for (size_t i = 0; i < vocab_size; ++i) {
            const float v = logits[i];
            if (v > best_val) {
                best_val = v;
                best_id = id_map ? id_map[i] : static_cast<int32_t>(i);
            }
        }
    } else {
        for (size_t i = 0; i < vocab_size; ++i) {
            const int32_t orig_id = id_map ? id_map[i] : static_cast<int32_t>(i);
            const float v = apply_sampling_penalties(logits[i], orig_id, p, seen_counts);
            if (v > best_val) {
                best_val = v;
                best_id = orig_id;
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
// When `id_map != nullptr`, entry `i` maps to original vocab ID `id_map[i]` and the returned
// FilteredDistribution is always sparse over original vocab IDs (lossless Leviathan-2023 q_dist!).
inline FilteredDistribution build_filtered_distribution(
    const float* logits,
    size_t vocab_size,
    const SamplingParams& p,
    const std::unordered_map<int32_t, int32_t>* seen_counts,
    const int32_t* id_map = nullptr
) {
    FilteredDistribution dist;
    if (!logits || vocab_size == 0) return dist;

    const double inv_temp = 1.0 / static_cast<double>(std::max(p.temperature, 1e-6f));
    const bool has_penalties = (seen_counts != nullptr && !seen_counts->empty() &&
                                (p.presence_penalty != 0.0f || p.repetition_penalty != 1.0f));
    const bool use_topk = (p.top_k > 0 && static_cast<size_t>(p.top_k) < vocab_size);
    const bool use_topp = (p.top_p > 0.0f && p.top_p < 1.0f);
    const bool use_minp = (p.min_p > 0.0f);
    const float neg_inf = -std::numeric_limits<float>::infinity();

    auto safe_logit = [&](size_t i) noexcept -> float {
        const int32_t orig_id = id_map ? id_map[i] : static_cast<int32_t>(i);
        const float raw = has_penalties
                              ? apply_sampling_penalties(logits[i], orig_id, p, seen_counts)
                              : logits[i];
        return std::isnan(raw) ? neg_inf : raw;
    };

    // Pure temperature softmax (with optional min_p) without top-k / top-p truncation: single O(V) pass
    if (!use_topk && !use_topp) {
        float max_l = neg_inf;
        size_t max_idx = 0;
        for (size_t i = 0; i < vocab_size; ++i) {
            const float v = safe_logit(i);
            if (v > max_l || (v == max_l && id_map != nullptr && id_map[i] < id_map[max_idx])) {
                max_l = v;
                max_idx = i;
            }
        }
        if (use_minp && p.min_p >= 1.0f) {
            dist.dense = false;
            dist.ids = {id_map ? id_map[max_idx] : static_cast<int32_t>(max_idx)};
            dist.probs = {1.0};
            return dist;
        }
        const double minp_thresh = use_minp ? static_cast<double>(p.min_p) : 0.0;
        if (id_map != nullptr) {
            dist.dense = false;
            dist.ids.resize(vocab_size);
            dist.probs.resize(vocab_size);
            double sum = 0.0;
            if (std::isfinite(max_l)) {
                for (size_t i = 0; i < vocab_size; ++i) {
                    const float v = safe_logit(i);
                    double pr = std::isfinite(v)
                                    ? std::exp((static_cast<double>(v) - static_cast<double>(max_l)) * inv_temp)
                                    : 0.0;
                    if (use_minp && i != max_idx && pr < minp_thresh) pr = 0.0;
                    dist.ids[i] = id_map[i];
                    dist.probs[i] = pr;
                    sum += pr;
                }
            } else {
                for (size_t i = 0; i < vocab_size; ++i) dist.ids[i] = id_map[i];
            }
            if (sum > 0.0 && std::isfinite(sum)) {
                const double inv_sum = 1.0 / sum;
                for (double& pr : dist.probs) pr *= inv_sum;
            } else {
                const double unif = 1.0 / static_cast<double>(vocab_size);
                for (double& pr : dist.probs) pr = unif;
            }
            return dist;
        }
        dist.dense = true;
        dist.dense_probs.resize(vocab_size);
        double sum = 0.0;
        if (std::isfinite(max_l)) {
            for (size_t i = 0; i < vocab_size; ++i) {
                const float v = safe_logit(i);
                double pr = std::isfinite(v)
                                ? std::exp((static_cast<double>(v) - static_cast<double>(max_l)) * inv_temp)
                                : 0.0;
                if (use_minp && i != max_idx && pr < minp_thresh) pr = 0.0;
                dist.dense_probs[i] = pr;
                sum += pr;
            }
        }
        if (sum > 0.0 && std::isfinite(sum)) {
            const double inv_sum = 1.0 / sum;
            for (double& pr : dist.dense_probs) pr *= inv_sum;
        } else {
            const double unif = 1.0 / static_cast<double>(vocab_size);
            for (double& pr : dist.dense_probs) pr = unif;
        }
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
            const int32_t id = id_map ? id_map[i] : static_cast<int32_t>(i);
            const float v = safe_logit(i);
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
            cands[i] = {safe_logit(i), id_map ? id_map[i] : static_cast<int32_t>(i)};
        }
    }

    std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    });

    const double max_l = static_cast<double>(cands[0].first);
    std::vector<double> probs(cands.size(), 0.0);
    double sum = 0.0;
    if (std::isfinite(max_l)) {
        for (size_t i = 0; i < cands.size(); ++i) {
            const double val = static_cast<double>(cands[i].first);
            const double pr = std::isfinite(val) ? std::exp((val - max_l) * inv_temp) : 0.0;
            probs[i] = pr;
            sum += pr;
        }
    }
    if (sum > 0.0 && std::isfinite(sum)) {
        const double inv_sum = 1.0 / sum;
        for (double& pr : probs) pr *= inv_sum;
    } else {
        const double unif = 1.0 / static_cast<double>(probs.size());
        for (double& pr : probs) pr = unif;
    }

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
    const bool valid_kept = (kept_sum > 0.0 && std::isfinite(kept_sum));
    const double inv_kept = valid_kept ? (1.0 / kept_sum) : (1.0 / static_cast<double>(keep));

    dist.dense = false;
    dist.ids.resize(keep);
    dist.probs.resize(keep);
    for (size_t i = 0; i < keep; ++i) {
        dist.ids[i] = cands[i].second;
        dist.probs[i] = valid_kept ? (probs[i] * inv_kept) : inv_kept;
    }
    return dist;
}

// Fast O(K <= 64) exact double-precision FilteredDistribution builder from GPU-extracted
// sorted top-K (ids, raw_logits). Produces bit-exact parity with build_filtered_distribution()
// when no penalties are active and 0 < top_k <= 64!
inline FilteredDistribution build_filtered_distribution_from_topk(
    const int32_t* ids,
    const float* raw_logits,
    size_t count,
    const SamplingParams& p
) {
    FilteredDistribution dist;
    if (!ids || !raw_logits || count == 0) return dist;

    const double inv_temp = 1.0 / static_cast<double>(std::max(p.temperature, 1e-6f));
    const bool use_topp = (p.top_p > 0.0f && p.top_p < 1.0f);
    const bool use_minp = (p.min_p > 0.0f);
    const double max_l = static_cast<double>(raw_logits[0]);

    double probs[64];
    const size_t n = std::min<size_t>(count, 64u);
    double sum = 0.0;
    if (std::isfinite(max_l)) {
        for (size_t i = 0; i < n; ++i) {
            const double val = static_cast<double>(raw_logits[i]);
            const double pr = std::isfinite(val) ? std::exp((val - max_l) * inv_temp) : 0.0;
            probs[i] = pr;
            sum += pr;
        }
    } else {
        for (size_t i = 0; i < n; ++i) probs[i] = 0.0;
    }
    if (sum > 0.0 && std::isfinite(sum)) {
        const double inv_sum = 1.0 / sum;
        for (size_t i = 0; i < n; ++i) probs[i] *= inv_sum;
    } else {
        const double unif = 1.0 / static_cast<double>(n);
        for (size_t i = 0; i < n; ++i) probs[i] = unif;
    }

    size_t keep = n;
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
    const bool valid_kept = (kept_sum > 0.0 && std::isfinite(kept_sum));
    const double inv_kept = valid_kept ? (1.0 / kept_sum) : (1.0 / static_cast<double>(keep));

    dist.dense = false;
    dist.ids.resize(keep);
    dist.probs.resize(keep);
    for (size_t i = 0; i < keep; ++i) {
        dist.ids[i] = ids[i];
        dist.probs[i] = valid_kept ? (probs[i] * inv_kept) : inv_kept;
    }
    return dist;
}

// Fast O(K <= 64) 100% EXACT nucleus (top_p < 1.0, top_k == 0) FilteredDistribution builder
// using GPU-extracted sorted top-64 (ids, raw_logits) + exact full-vocab Z = sum_i exp((x_i - max) / temp).
// Returns empty FilteredDistribution if top-64 cumulative probability < top_p + 1e-5 (triggering exact CPU fallback).
inline FilteredDistribution build_filtered_distribution_from_topk_with_z(
    const int32_t* ids,
    const float* raw_logits,
    size_t count,
    float total_exp_sum,
    const SamplingParams& p
) {
    FilteredDistribution dist;
    if (!ids || !raw_logits || count == 0 || !(total_exp_sum > 0.0f) || !std::isfinite(total_exp_sum)) {
        return dist;
    }
    const double inv_temp = 1.0 / static_cast<double>(std::max(p.temperature, 1e-6f));
    const double max_l = static_cast<double>(raw_logits[0]);
    if (!std::isfinite(max_l)) return dist;

    const double Z = static_cast<double>(total_exp_sum);
    const double inv_Z = 1.0 / Z;
    const size_t n = std::min<size_t>(count, 64u);
    const double target_p = static_cast<double>(p.top_p);

    double probs[64];
    double cum = 0.0;
    size_t keep = 0;
    for (size_t i = 0; i < n; ++i) {
        const double val = static_cast<double>(raw_logits[i]);
        const double pr = std::isfinite(val) ? (std::exp((val - max_l) * inv_temp) * inv_Z) : 0.0;
        probs[i] = pr;
        cum += pr;
        if (keep == 0 && cum >= target_p) {
            keep = i + 1;
        }
    }
    // Require safety margin (1e-5) so FP32 vs FP64 Z rounding can never mis-truncate the nucleus boundary!
    if (keep == 0 || (keep == n && cum < target_p + 1e-5)) {
        return dist; // Rare high-entropy token: fall back to exact full-vocab scan
    }

    double kept_sum = 0.0;
    for (size_t i = 0; i < keep; ++i) kept_sum += probs[i];
    if (!(kept_sum > 0.0) || !std::isfinite(kept_sum)) return dist;
    const double inv_kept = 1.0 / kept_sum;

    dist.dense = false;
    dist.ids.resize(keep);
    dist.probs.resize(keep);
    for (size_t i = 0; i < keep; ++i) {
        dist.ids[i] = ids[i];
        dist.probs[i] = probs[i] * inv_kept;
    }
    return dist;
}

// Fast O(K <= 64) 100% EXACT full-softmax sampler (top_k == 0, top_p >= 1.0, !has_penalties)
// using GPU-extracted sorted top-64 + exact full-vocab Z. Draws u ~ U(0, Z - excl_exp);
// if u falls inside top-64 mass (>99% of tokens!), samples in ~1 us; else scans full_logits exactly!
inline int32_t sample_full_softmax_from_topk_with_z(
    const int32_t* ids,
    const float* raw_logits,
    size_t count,
    float total_exp_sum,
    const float* full_logits,
    size_t vocab_size,
    const SamplingParams& p,
    std::mt19937_64& rng,
    int32_t exclude_id = -1
) {
    const double inv_temp = 1.0 / static_cast<double>(std::max(p.temperature, 1e-6f));
    const double max_l = (count > 0 && raw_logits) ? static_cast<double>(raw_logits[0]) : -1e30;
    if (ids && raw_logits && count > 0 && std::isfinite(max_l) &&
        total_exp_sum > 0.0f && std::isfinite(total_exp_sum)) {
        const size_t n = std::min<size_t>(count, 64u);
        double exps[64];
        double top_sum = 0.0;
        double excl_exp = 0.0;
        bool excl_in_top = false;
        for (size_t i = 0; i < n; ++i) {
            const double val = static_cast<double>(raw_logits[i]);
            const double e = std::isfinite(val) ? std::exp((val - max_l) * inv_temp) : 0.0;
            if (ids[i] == exclude_id) {
                exps[i] = 0.0;
                excl_exp = e;
                excl_in_top = true;
            } else {
                exps[i] = e;
                top_sum += e;
            }
        }
        if (exclude_id >= 0 && !excl_in_top && full_logits && static_cast<size_t>(exclude_id) < vocab_size) {
            const double v = static_cast<double>(full_logits[exclude_id]);
            if (std::isfinite(v)) excl_exp = std::exp((v - max_l) * inv_temp);
        }
        const double Z_eff = std::max(top_sum, static_cast<double>(total_exp_sum) - excl_exp);
        if (Z_eff > 1e-12 && std::isfinite(Z_eff)) {
            std::uniform_real_distribution<double> udist(0.0, Z_eff);
            const double r = udist(rng);
            if (r < top_sum) {
                double acc = 0.0;
                int32_t last_valid = ids[0];
                for (size_t i = 0; i < n; ++i) {
                    if (exps[i] > 0.0) {
                        last_valid = ids[i];
                        acc += exps[i];
                        if (r < acc) return last_valid;
                    }
                }
                return last_valid;
            }
            // Rare tail draw (< 1%): sample strictly from tokens NOT in top-64 for 100% exact marginal!
            if (full_logits && vocab_size > 0) {
                auto in_top = [&](int32_t tok) noexcept -> bool {
                    for (size_t j = 0; j < n; ++j) {
                        if (ids[j] == tok) return true;
                    }
                    return false;
                };
                double exact_tail_z = 0.0;
                for (size_t i = 0; i < vocab_size; ++i) {
                    const int32_t ti = static_cast<int32_t>(i);
                    if (ti == exclude_id || in_top(ti)) continue;
                    const float v = full_logits[i];
                    if (std::isfinite(v)) exact_tail_z += std::exp((static_cast<double>(v) - max_l) * inv_temp);
                }
                if (exact_tail_z > 1e-12) {
                    std::uniform_real_distribution<double> u2(0.0, exact_tail_z);
                    const double r2 = u2(rng);
                    double acc = 0.0;
                    int32_t last_id = ids[0];
                    for (size_t i = 0; i < vocab_size; ++i) {
                        const int32_t ti = static_cast<int32_t>(i);
                        if (ti == exclude_id || in_top(ti)) continue;
                        const float v = full_logits[i];
                        if (std::isfinite(v)) {
                            last_id = ti;
                            acc += std::exp((static_cast<double>(v) - max_l) * inv_temp);
                            if (r2 < acc) return last_id;
                        }
                    }
                    return last_id;
                }
            }
        }
    }
    // Fallback
    auto full_dist = build_filtered_distribution(full_logits, vocab_size, p, nullptr);
    return full_dist.sample(rng);
}

inline int32_t sample_residual_distribution(
    const FilteredDistribution& p_dist,
    const FilteredDistribution& q_dist,
    std::mt19937_64& rng
) {
    // Only tokens with p(v) > 0 can have max(0, p(v) - q(v)) > 0.
    // Guaranteed O(V) worst-case even for top_k=0, top_p=0.99, temp=2.0!
    if (p_dist.dense) {
        const size_t V = p_dist.dense_probs.size();
        if (V == 0) return 0;

        std::vector<double> r_dense(V);
        double z = 0.0;
        if (q_dist.dense) {
            const size_t qV = q_dist.dense_probs.size();
            for (size_t i = 0; i < V; ++i) {
                const double qv = (i < qV) ? q_dist.dense_probs[i] : 0.0;
                const double diff = p_dist.dense_probs[i] - qv;
                if (diff > 0.0) {
                    r_dense[i] = diff;
                    z += diff;
                } else {
                    r_dense[i] = 0.0;
                }
            }
        } else {
            // O(V + |q|): copy dense p, subtract sparse q, clamp & accumulate z
            r_dense = p_dist.dense_probs;
            for (size_t j = 0; j < q_dist.ids.size(); ++j) {
                const int32_t id = q_dist.ids[j];
                if (id >= 0 && static_cast<size_t>(id) < V) {
                    r_dense[static_cast<size_t>(id)] -= q_dist.probs[j];
                }
            }
            for (size_t i = 0; i < V; ++i) {
                if (r_dense[i] > 0.0) {
                    z += r_dense[i];
                } else {
                    r_dense[i] = 0.0;
                }
            }
        }

        if (!(z > 1e-12) || !std::isfinite(z)) {
            return p_dist.sample(rng);
        }

        std::uniform_real_distribution<double> u01(0.0, z);
        const double r = u01(rng);
        double acc = 0.0;
        int32_t last_pos = 0;
        for (size_t i = 0; i < V; ++i) {
            if (r_dense[i] > 0.0) {
                last_pos = static_cast<int32_t>(i);
                acc += r_dense[i];
                if (r < acc) return last_pos;
            }
        }
        return last_pos;
    }

    std::vector<int32_t> r_ids;
    std::vector<double> r_probs;
    r_ids.reserve(p_dist.ids.size());
    r_probs.reserve(p_dist.ids.size());
    double z = 0.0;

    if (q_dist.dense) {
        const size_t qV = q_dist.dense_probs.size();
        for (size_t i = 0; i < p_dist.ids.size(); ++i) {
            const int32_t id = p_dist.ids[i];
            const double qv = (id >= 0 && static_cast<size_t>(id) < qV)
                                  ? q_dist.dense_probs[static_cast<size_t>(id)]
                                  : 0.0;
            const double diff = p_dist.probs[i] - qv;
            if (diff > 0.0) {
                r_ids.push_back(id);
                r_probs.push_back(diff);
                z += diff;
            }
        }
    } else if (q_dist.ids.size() <= 64u &&
               p_dist.ids.size() * q_dist.ids.size() <= 4096u) {
        for (size_t i = 0; i < p_dist.ids.size(); ++i) {
            const int32_t id = p_dist.ids[i];
            const double diff = p_dist.probs[i] - q_dist.prob_of(id);
            if (diff > 0.0) {
                r_ids.push_back(id);
                r_probs.push_back(diff);
                z += diff;
            }
        }
    } else {
        std::unordered_map<int32_t, double> q_map;
        q_map.reserve(q_dist.ids.size());
        for (size_t j = 0; j < q_dist.ids.size(); ++j) {
            q_map[q_dist.ids[j]] = q_dist.probs[j];
        }
        for (size_t i = 0; i < p_dist.ids.size(); ++i) {
            const int32_t id = p_dist.ids[i];
            auto it = q_map.find(id);
            const double qv = (it != q_map.end()) ? it->second : 0.0;
            const double diff = p_dist.probs[i] - qv;
            if (diff > 0.0) {
                r_ids.push_back(id);
                r_probs.push_back(diff);
                z += diff;
            }
        }
    }

    if (!(z > 1e-12) || !std::isfinite(z) || r_ids.empty()) {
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

struct MtpDraftResult {
    std::vector<int32_t> draft_tokens; // Proposed K tokens (K <= 3)
    std::vector<float> draft_logprobs; // Exact log q_k(draft_tokens[k]) for each step
    std::vector<float> draft_logits;   // Optional [K * vocab_size] FP32 (populated when return_logits=true)
    uint32_t start_pos = 0;            // MTP KV cache position before drafting
    uint32_t end_pos = 0;              // MTP KV cache position after drafting (start_pos + K)
    double draft_ms = 0.0;             // Elapsed GPU + host wall time in ms for K draft steps
    std::vector<detail::FilteredDistribution> draft_dists; // Precomputed filtered q_k (eliminates 3 MiB/slot draft_logits copy!)
};

struct SpeculativeVerifyResult {
    std::vector<int32_t> emitted_tokens; // Length in [1, K + 1]: accepted drafts + (correction or bonus token)
    uint32_t num_drafted = 0;            // K
    uint32_t num_accepted = 0;           // 0 .. K (draft tokens accepted; excludes correction/bonus)
    bool all_accepted = false;           // True iff num_accepted == num_drafted (bonus token emitted)
    int32_t rejected_index = -1;         // First rejected draft index in [0, K-1], or -1 if all accepted
};

// Fast O(K * 64) 100% EXACT stochastic verification for full-softmax (top_k == 0, top_p >= 1.0, !has_penalties)
// when draft_tokens are deterministic 1-hot drafts (e.g. N-gram prompt-lookup, q(d_i) = 1.0) or K == 0!
inline bool try_verify_speculative_onehot_topk_z(
    std::span<const int32_t> draft_tokens,
    const float* target_logits,
    size_t vocab_size,
    const int32_t* topk_ids,
    const float* topk_vals,
    const uint32_t* topk_counts,
    uint32_t topk_stride,
    const float* exp_sums,
    const SamplingParams& params,
    std::mt19937_64& rng,
    SpeculativeVerifyResult& out_res
) {
    const uint32_t K = static_cast<uint32_t>(draft_tokens.size());
    if (!topk_ids || !topk_vals || !topk_counts || !exp_sums || topk_stride == 0u) return false;
    for (uint32_t r = 0; r <= K; ++r) {
        if (topk_counts[r] == 0u || topk_counts[r] > topk_stride ||
            !(exp_sums[r] > 0.0f) || !std::isfinite(exp_sums[r])) {
            return false;
        }
    }
    const double inv_temp = 1.0 / static_cast<double>(std::max(params.temperature, 1e-6f));
    out_res = SpeculativeVerifyResult{};
    out_res.num_drafted = K;
    out_res.emitted_tokens.reserve(K + 1u);

    std::uniform_real_distribution<double> u01(0.0, 1.0);
    for (uint32_t i = 0; i < K; ++i) {
        const size_t off = size_t(i) * size_t(topk_stride);
        const int32_t* r_ids = topk_ids + off;
        const float* r_vals = topk_vals + off;
        const uint32_t cnt = topk_counts[i];
        const float Z = exp_sums[i];
        const float* full_row = target_logits ? (target_logits + size_t(i) * vocab_size) : nullptr;
        const int32_t d = draft_tokens[i];
        const double max_l = static_cast<double>(r_vals[0]);

        double p_d = 0.0;
        bool found_d = false;
        for (uint32_t j = 0; j < cnt; ++j) {
            if (r_ids[j] == d) {
                const double v = static_cast<double>(r_vals[j]);
                if (std::isfinite(v)) p_d = std::exp((v - max_l) * inv_temp) / static_cast<double>(Z);
                found_d = true;
                break;
            }
        }
        if (!found_d && full_row && d >= 0 && static_cast<size_t>(d) < vocab_size) {
            const double v = static_cast<double>(full_row[d]);
            if (std::isfinite(v)) p_d = std::exp((v - max_l) * inv_temp) / static_cast<double>(Z);
        }
        p_d = std::clamp(p_d, 0.0, 1.0);

        if (u01(rng) < p_d) {
            out_res.emitted_tokens.push_back(d);
            ++out_res.num_accepted;
        } else {
            const int32_t corr = detail::sample_full_softmax_from_topk_with_z(
                r_ids, r_vals, cnt, Z, full_row, vocab_size, params, rng, d);
            out_res.emitted_tokens.push_back(corr);
            out_res.all_accepted = false;
            out_res.rejected_index = static_cast<int32_t>(i);
            return true;
        }
    }

    const size_t off_k = size_t(K) * size_t(topk_stride);
    const float* bonus_row = target_logits ? (target_logits + size_t(K) * vocab_size) : nullptr;
    const int32_t bonus = detail::sample_full_softmax_from_topk_with_z(
        topk_ids + off_k, topk_vals + off_k, topk_counts[K], exp_sums[K],
        bonus_row, vocab_size, params, rng, -1);
    out_res.emitted_tokens.push_back(bonus);
    out_res.all_accepted = true;
    out_res.rejected_index = -1;
    return true;
}

// Exact greedy AND stochastic speculative rejection sampling (Leviathan et al. 2023).
//   - Greedy (params.temperature <= 0): 100% bit-exact parity with standard autoregressive argmax.
//     When `precomputed_target_argmax` (>= K + 1 entries) is provided and no penalties are active,
//     verifies in O(K) without touching `target_logits`!
//   - Stochastic (params.temperature > 0): accept draft d_i with prob min(1, p_target(d_i) / p_draft(d_i));
//     on first rejection sample from normalized max(0, p_target - p_draft); if all K accepted,
//     sample bonus token K+1 from p_target[K]. 100% lossless target distribution!
//     When `precomputed_draft_dists` (>= K entries) is provided, skips rebuilding q_dist from `draft_logits`!
//   - target_logits: [(K + 1) * vocab_size] FP32 (may be nullptr if greedy fast-path uses precomputed_target_argmax)
//   - draft_logits : [K * vocab_size] FP32 (may be nullptr when temperature <= 0, K == 0, or precomputed_draft_dists provided)
inline SpeculativeVerifyResult verify_speculative(
    std::span<const int32_t> draft_tokens,
    const float* target_logits,
    const float* draft_logits,
    size_t vocab_size,
    const SamplingParams& params,
    std::mt19937_64& rng,
    const std::unordered_map<int32_t, int32_t>* seen_counts = nullptr,
    std::span<const detail::FilteredDistribution> precomputed_draft_dists = {},
    std::span<const int32_t> precomputed_target_argmax = {},
    std::span<const detail::FilteredDistribution> precomputed_target_dists = {},
    const int32_t* target_id_map = nullptr
) {
    const uint32_t K = static_cast<uint32_t>(draft_tokens.size());
    SpeculativeVerifyResult res{};
    res.num_drafted = K;
    res.emitted_tokens.reserve(K + 1u);

    const bool has_penalties = (params.presence_penalty != 0.0f || params.repetition_penalty != 1.0f);

    // --- Fast Path A0: GPU-Precomputed Argmax Greedy (ZERO 248K-float CPU scans!) ---
    if (params.temperature <= 0.0f && !has_penalties &&
        precomputed_target_argmax.size() >= size_t(K + 1u)) {
        for (uint32_t i = 0; i < K; ++i) {
            const int32_t target_tok = precomputed_target_argmax[i];
            if (target_tok == draft_tokens[i]) {
                res.emitted_tokens.push_back(draft_tokens[i]);
                ++res.num_accepted;
            } else {
                res.emitted_tokens.push_back(target_tok);
                res.all_accepted = false;
                res.rejected_index = static_cast<int32_t>(i);
                return res;
            }
        }
        res.emitted_tokens.push_back(precomputed_target_argmax[K]);
        res.all_accepted = true;
        res.rejected_index = -1;
        return res;
    }

    const bool has_precomputed_p = (!has_penalties && params.temperature > 0.0f &&
                                    precomputed_target_dists.size() >= size_t(K + 1u));
    if (!has_precomputed_p && (!target_logits || vocab_size == 0)) {
        throw std::invalid_argument("verify_speculative: target_logits and vocab_size must be non-zero");
    }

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
            const int32_t target_tok =
                detail::greedy_argmax_penalized(t_row, vocab_size, params, active_seen, target_id_map);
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
        const int32_t bonus_tok =
            detail::greedy_argmax_penalized(bonus_row, vocab_size, params, active_seen, target_id_map);
        res.emitted_tokens.push_back(bonus_tok);
        res.all_accepted = true;
        res.rejected_index = -1;
        return res;
    }

    // --- Path B: Exact Stochastic Speculative Rejection Sampling (Leviathan et al. 2023) ---
    const bool has_precomputed_q = (precomputed_draft_dists.size() >= size_t(K));
    if (K > 0 && !draft_logits && !has_precomputed_q) {
        throw std::invalid_argument(
            "verify_speculative: draft_logits or precomputed_draft_dists required when temperature > 0 and K > 0");
    }

    std::uniform_real_distribution<double> u01(0.0, 1.0);
    for (uint32_t i = 0; i < K; ++i) {
        detail::FilteredDistribution computed_p;
        const detail::FilteredDistribution* p_ptr = nullptr;
        if (has_precomputed_p && !precomputed_target_dists[i].ids.empty()) {
            p_ptr = &precomputed_target_dists[i];
        } else {
            const float* t_row = target_logits + size_t(i) * vocab_size;
            computed_p = detail::build_filtered_distribution(t_row, vocab_size, params, active_seen, target_id_map);
            p_ptr = &computed_p;
        }
        const detail::FilteredDistribution& p_dist = *p_ptr;

        detail::FilteredDistribution computed_q;
        const detail::FilteredDistribution* q_ptr = nullptr;
        if (has_precomputed_q) {
            q_ptr = &precomputed_draft_dists[i];
        } else {
            const float* d_row = draft_logits + size_t(i) * vocab_size;
            computed_q = detail::build_filtered_distribution(d_row, vocab_size, params, active_seen);
            q_ptr = &computed_q;
        }
        const detail::FilteredDistribution& q_dist = *q_ptr;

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
    if (has_precomputed_p && !precomputed_target_dists[K].ids.empty()) {
        res.emitted_tokens.push_back(precomputed_target_dists[K].sample(rng));
    } else {
        const float* bonus_row = target_logits + size_t(K) * vocab_size;
        auto bonus_dist = detail::build_filtered_distribution(bonus_row, vocab_size, params, active_seen, target_id_map);
        res.emitted_tokens.push_back(bonus_dist.sample(rng));
    }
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
    const MetalContext& context() const noexcept { return ctx_; }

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

    // Coalesced 128-bit GPU batched rollback across multiple rejected slots in ONE launch per layer
    void encode_gdn_state_rollback_batch(
        void* mtl_encoder_raw,
        void* src_hist_buf, uint64_t src_hist_off,
        void* dst_state_buf, uint64_t dst_state_off,
        void* slot_ids_buf, uint64_t slot_ids_off,
        void* accepted_counts_buf, uint64_t accepted_counts_off,
        uint32_t num_slots,
        uint32_t bytes_per_slot,
        uint32_t hist_per_slot = 3
    ) const;

    // Fast GPU exact log-softmax logprob for K selected tokens using max_vals from hm_argmax_f32
    void encode_selected_logprob_f32(
        void* mtl_encoder_raw,
        void* logits_f32_buf, uint64_t logits_f32_off,
        void* selected_ids_buf, uint64_t selected_ids_off,
        void* max_vals_buf, uint64_t max_vals_off,
        void* out_logprobs_buf, uint64_t out_logprobs_off,
        uint32_t K,
        uint32_t vocab_size = 248320,
        bool use_max_as_selected = false
    ) const;

private:
    const MetalContext& ctx_;
    void* pso_mtp_broadcast_add_hc4_ = nullptr;
    void* pso_gdn_conv1d_silu_batched_ = nullptr;
    void* pso_gdn_delta_recurrent_batched_ = nullptr;
    void* pso_gdn_rmsnorm_gated_ = nullptr;
    void* pso_gdn_state_snapshot_copy_ = nullptr;
    void* pso_gdn_state_rollback_batch_ = nullptr;
    void* pso_selected_logprob_f32_ = nullptr;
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
    bool use_affine4_draft_head = true;  // On-the-fly 4-bit draft lm_head (0 target KL loss!)
    bool quantize_hc_affine8 = false;    // Optional 8-bit HC weights inside MTP3 drafter (off by default: 0 KL!)
    // Optional Core vocab shortlist (original Qwen4 vocab IDs) for pruned 4-bit draft lm_head
    // (0 target KL loss via exact Leviathan-2023 verify!). Empty = full 248,320 vocab.
    std::vector<int32_t> draft_vocab_core_ids;
    uint32_t max_dynamic_extra_vocab = 4096; // Cap on per-batch prompt-unique extra vocab rows
    // Prefix length within `draft_vocab_core_ids` used for Lite profile (e.g. Core 48K inside Core 96K -> +0 B RAM!)
    uint32_t lite_core_vocab_size = 0;
    uint32_t lite_moe_topk = 8;
};

struct MtpBatchDraftItem {
    uint32_t slot_id = 0;
    ModelProfile profile = ModelProfile::Full;
    const bf16_t* h_last_4stream = nullptr; // [8192] BF16 (used when h_last_buf == nullptr)
    void* h_last_buf = nullptr;             // Optional zero-copy GPU buffer (bridged id<MTLBuffer>)
    uint64_t h_last_off = 0;                // Byte offset into h_last_buf
    int32_t committed_token = 0;
    uint32_t pos = 0;
    uint32_t k = 3;
    bool return_logits = false;             // Copy full [k * vocab] FP32 logits (ignored if return_dists == true)
    bool return_dists = false;              // Return precomputed FilteredDistributions (zero 3 MiB logits copy)
    const SamplingParams* sampling = nullptr;
    std::mt19937_64* rng = nullptr;
    const std::unordered_map<int32_t, int32_t>* seen_counts = nullptr;
    // Optional fused 1-token MTP KV sync (e.g., after an all-accepted bonus-token step):
    // When has_sync_step == true, encodes a run_head=false MTP forward step at `sync_pos`
    // using `sync_h_4stream` and `sync_token` IN THE SAME Metal command buffer right before k=0!
    bool has_sync_step = false;
    const bf16_t* sync_h_4stream = nullptr;
    int32_t sync_token = 0;
    uint32_t sync_pos = 0;
    // Skip hm_selected_logprob_f32 in greedy path when caller does not inspect draft_logprobs!
    bool need_logprobs = true;
    // Prompt-augmented dynamic shortlist: unique token IDs from prompt/context outside Core shortlist
    std::span<const int32_t> extra_vocab_ids;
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
    bool has_vocab_shortlist() const noexcept;
    uint32_t core_shortlist_size() const noexcept;
    bool is_in_core_shortlist(int32_t token_id) const noexcept;
    uint32_t lite_core_shortlist_size() const noexcept;
    bool is_in_lite_core_shortlist(int32_t token_id) const noexcept;
    // Shared zero-extra-RAM access to MTP3's 4-bit lm_head buffer & core vocab IDs for Lite trunk lm_head!
    const QuantizedAffine4Matrix& shared_lm_head_a4() const noexcept;
    const std::vector<int32_t>& core_vocab_ids() const noexcept;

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
        const int32_t* rope_pos_3d = nullptr,
        ModelProfile profile = ModelProfile::Full
    );

    // Zero-copy GPU buffer variant of prefill_mtp (h_streams_buf is bridged id<MTLBuffer>).
    void prefill_mtp_gpu(
        void* h_streams_buf,
        uint64_t h_streams_off,
        const int32_t* next_tokens,
        uint32_t M,
        uint32_t past_len,
        uint32_t slot_id = 0,
        const int32_t* rope_pos_3d = nullptr,
        ModelProfile profile = ModelProfile::Full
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

    // Batched K-step MTP3 drafting across C concurrent slots with unified M=C GPU passes:
    //   - Greedy without penalties: encodes ALL K steps into ONE Metal command buffer
    //     (reading lm_head and MTP dense/MoE weights ONCE per k-step across all C slots!).
    //   - Stochastic or mixed: encodes ONE M=C command buffer per k-step (K CBs instead of C*K).
    std::vector<MtpDraftResult> draft_k_batch(std::span<const MtpBatchDraftItem> items);

    // Static convenience alias to exact Leviathan-2023 speculative verifier.
    static SpeculativeVerifyResult verify_speculative(
        std::span<const int32_t> draft_tokens,
        const float* target_logits,
        const float* draft_logits,
        size_t vocab_size,
        const SamplingParams& params,
        std::mt19937_64& rng,
        const std::unordered_map<int32_t, int32_t>* seen_counts = nullptr,
        std::span<const detail::FilteredDistribution> precomputed_draft_dists = {},
        std::span<const int32_t> precomputed_target_argmax = {}
    ) {
        return hm::verify_speculative(draft_tokens, target_logits, draft_logits, vocab_size,
                                      params, rng, seen_counts, precomputed_draft_dists,
                                      precomputed_target_argmax);
    }

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace hm
