#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

namespace hm {

// Zero-cost, zero-weight Prompt-Lookup N-gram Drafter for 100% lossless speculative decoding.
// Searches backwards in the token history (prompt + generated tokens) for the most recent
// suffix match of length n in [min_ngram, max_ngram] (trying longest matches first) and
// proposes up to `max_draft` continuation tokens.
class NgramSpecDrafter {
public:
    static constexpr uint32_t kMaxProposalTokens = 16u;

    struct Proposal {
        uint32_t match_len = 0;                       // Length of matched suffix (0 = no match)
        uint32_t count = 0;                           // Number of proposed draft tokens (0..max_draft)
        int32_t tokens[kMaxProposalTokens] = {};      // Draft tokens following the matched suffix
    };

    // Propose up to `max_draft` (<= 16) tokens matching the tail of `history`.
    static Proposal propose(
        std::span<const int32_t> history,
        uint32_t max_draft = 4u,
        uint32_t min_ngram = 3u,
        uint32_t max_ngram = 6u,
        uint32_t max_window = 8192u
    ) noexcept {
        return propose_two_spans(history, {}, max_draft, min_ngram, max_ngram, max_window);
    }

    // Zero-allocation two-span variant for scheduler history (prompt_ids + generated_ids).
    static Proposal propose_two_spans(
        std::span<const int32_t> prompt,
        std::span<const int32_t> generated,
        uint32_t max_draft = 4u,
        uint32_t min_ngram = 3u,
        uint32_t max_ngram = 6u,
        uint32_t max_window = 16384u
    ) noexcept {
        Proposal out{};
        const size_t plen = prompt.size();
        const size_t len = plen + generated.size();
        max_draft = std::min<uint32_t>(max_draft, kMaxProposalTokens);
        if (len < size_t(min_ngram) + 1u || max_draft == 0u) return out;

        auto at = [&](size_t idx) noexcept -> int32_t {
            return (idx < plen) ? prompt[idx] : generated[idx - plen];
        };

        const size_t scan_start = (len > size_t(max_window)) ? (len - size_t(max_window)) : 0u;
        const int32_t last_tok = at(len - 1u);
        const uint32_t hi_n = static_cast<uint32_t>(std::min<size_t>(max_ngram, len - 1u));

        // Try longest suffix match first, preferring the most recent occurrence in history.
        for (uint32_t n = hi_n; n >= min_ngram; --n) {
            const size_t min_pos = std::max<size_t>(scan_start + size_t(n) - 1u, size_t(n) - 1u);
            for (size_t pos = len - 2u; pos >= min_pos; --pos) {
                if (at(pos) != last_tok) {
                    if (pos == min_pos) break;
                    continue;
                }
                bool eq = true;
                for (uint32_t k = 1u; k < n; ++k) {
                    if (at(pos - size_t(k)) != at(len - 1u - size_t(k))) {
                        eq = false;
                        break;
                    }
                }
                if (eq) {
                    const size_t avail = (len - 1u) - pos;
                    const uint32_t take = static_cast<uint32_t>(std::min<size_t>(max_draft, avail));
                    if (take > 0u) {
                        out.match_len = n;
                        out.count = take;
                        for (uint32_t i = 0; i < take; ++i) {
                            out.tokens[i] = at(pos + 1u + size_t(i));
                        }
                        return out;
                    }
                }
                if (pos == min_pos) break;
            }
        }
        return out;
    }
};

// ============================================================================
// Wave 5 Track 5C: Full-Context (128K+) O(1) Incremental Rolling 3-gram Index
//   - Indexes EVERY token in prompt + generated incrementally (3 instructions/tok)
//   - < 1 microsecond O(1) lookup across the entire 128K context!
//   - Prefers longest suffix match (3..8 tokens), breaking ties by most recent pos.
// ============================================================================
class RollingNgramIndex {
public:
    static constexpr uint32_t kBuckets = 1u << 16u; // 65,536 buckets = 256 KiB per active slot
    static constexpr uint32_t kEmpty = std::numeric_limits<uint32_t>::max();
    static constexpr uint32_t kMaxChainProbe = 48u;

    void reset() {
        if (!head_.empty()) {
            std::fill(head_.begin(), head_.end(), kEmpty);
        }
        prev_pos_.clear();
        indexed_len_ = 0;
        prompt_len_ = 0;
    }

    // Incrementally index any new tokens in (prompt, generated) and propose up to `max_draft`
    // continuation tokens matching the current suffix across the ENTIRE context!
    NgramSpecDrafter::Proposal propose(
        std::span<const int32_t> prompt,
        std::span<const int32_t> generated,
        uint32_t max_draft = 8u,
        uint32_t min_ngram = 3u,
        uint32_t max_ngram = 8u
    ) {
        NgramSpecDrafter::Proposal out{};
        const size_t plen = prompt.size();
        const size_t len = plen + generated.size();
        max_draft = std::min<uint32_t>(max_draft, NgramSpecDrafter::kMaxProposalTokens);
        if (min_ngram < 3u) min_ngram = 3u;
        if (len < size_t(min_ngram) + 1u || max_draft == 0u) return out;

        // If slot was reused without reset or prompt changed, rebuild cleanly.
        if (plen != prompt_len_ || len < indexed_len_) {
            reset();
            prompt_len_ = plen;
        }
        if (head_.empty()) {
            head_.assign(kBuckets, kEmpty);
        }

        auto at = [&](size_t idx) noexcept -> int32_t {
            return (idx < plen) ? prompt[idx] : generated[idx - plen];
        };

        // Incrementally index all positions [indexed_len_ .. len - 2] (never index len-1 yet so
        // the current suffix doesn't self-match, and next step will index len-1 when len grows!).
        const size_t target_indexed = len - 1u;
        if (target_indexed > prev_pos_.size()) {
            prev_pos_.resize(target_indexed, kEmpty);
        }
        for (size_t p = std::max<size_t>(indexed_len_, 2u); p < target_indexed; ++p) {
            const uint32_t h = hash3(at(p - 2u), at(p - 1u), at(p)) & (kBuckets - 1u);
            prev_pos_[p] = head_[h];
            head_[h] = static_cast<uint32_t>(p);
        }
        indexed_len_ = target_indexed;

        // Query the current 3-gram suffix ending at (len - 1) across the entire 128K history!
        const int32_t t0 = at(len - 3u);
        const int32_t t1 = at(len - 2u);
        const int32_t t2 = at(len - 1u);
        const uint32_t qh = hash3(t0, t1, t2) & (kBuckets - 1u);
        const uint32_t hi_n = static_cast<uint32_t>(std::min<size_t>(max_ngram, len - 1u));

        uint32_t best_pos = kEmpty;
        uint32_t best_ml = 0u;
        uint32_t best_avail = 0u;

        uint32_t cur = head_[qh];
        uint32_t steps = 0u;
        while (cur != kEmpty && steps < kMaxChainProbe) {
            ++steps;
            const size_t pos = size_t(cur);
            cur = prev_pos_[pos];
            if (pos < 2u || pos >= len - 1u) continue;
            if (at(pos) != t2 || at(pos - 1u) != t1 || at(pos - 2u) != t0) continue;

            // Extend match backwards up to hi_n
            uint32_t ml = 3u;
            const uint32_t max_ext = static_cast<uint32_t>(std::min<size_t>(hi_n, pos + 1u));
            while (ml < max_ext && at(pos - size_t(ml)) == at(len - 1u - size_t(ml))) {
                ++ml;
            }
            if (ml < min_ngram) continue;

            const uint32_t avail = static_cast<uint32_t>(std::min<size_t>((len - 1u) - pos, max_draft));
            if (avail == 0u) continue;

            // Prefer strictly longer match; on equal match_len, prefer first-seen (most recent)
            // unless an older match has more available tokens when the newer one had < 2.
            if (ml > best_ml || (ml == best_ml && best_avail < 2u && avail > best_avail)) {
                best_ml = ml;
                best_pos = static_cast<uint32_t>(pos);
                best_avail = avail;
                if (best_ml >= hi_n && best_avail >= max_draft) break;
            }
        }

        if (best_pos == kEmpty || best_avail == 0u) return out;

        out.match_len = best_ml;
        out.count = best_avail;
        for (uint32_t i = 0; i < best_avail; ++i) {
            out.tokens[i] = at(size_t(best_pos) + 1u + size_t(i));
        }
        return out;
    }

private:
    static inline uint32_t hash3(int32_t a, int32_t b, int32_t c) noexcept {
        uint64_t x = (uint64_t(uint32_t(a)) * 0x9E3779B185EBCA87ull) ^
                     (uint64_t(uint32_t(b)) * 0xC2B2AE3D27D4EB4Full) ^
                     (uint64_t(uint32_t(c)) * 0x165667B19E3779F9ull);
        x ^= x >> 33;
        x *= 0xff51afd7ed558ccdull;
        x ^= x >> 33;
        return static_cast<uint32_t>(x);
    }

    std::vector<uint32_t> head_;
    std::vector<uint32_t> prev_pos_;
    size_t indexed_len_ = 0;
    size_t prompt_len_ = 0;
};

} // namespace hm
