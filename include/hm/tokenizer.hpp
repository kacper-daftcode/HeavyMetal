#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace hm {

// Native C++20 BPE tokenizer for Qwen4 (tiktoken.model + tokenizer_config.json).
// Zero external dependencies; O(N) hand-written UTF-8 pre-tokenizer matching Qwen4 pat_str,
// flat open-addressing hash table (~8 MiB), fast-path whole-piece lookup, and O(L log L) BPE merge.
class Qwen4Tokenizer {
public:
    static constexpr int32_t kExpectedVocabSize = 248320;
    static constexpr int32_t kNumReservedSpecial = 276;

    Qwen4Tokenizer() = default;

    // Load from a directory containing tiktoken.model and tokenizer_config.json
    void load(const std::filesystem::path& model_dir);

    std::vector<int32_t> encode(std::string_view text, bool allow_special = true) const;
    std::string decode(const std::vector<int32_t>& ids, bool skip_special = false) const;
    std::string_view token_bytes(int32_t id) const noexcept;

    int32_t vocab_size() const noexcept { return static_cast<int32_t>(id_to_slice_.size()); }
    int32_t num_base_tokens() const noexcept { return num_base_tokens_; }
    int32_t eos_id() const noexcept { return eos_id_; }
    int32_t pad_id() const noexcept { return pad_id_; }
    int32_t im_start_id() const noexcept { return im_start_id_; }
    int32_t im_end_id() const noexcept { return im_end_id_; }
    int32_t find_special(std::string_view s) const noexcept;
    bool is_special(int32_t id) const noexcept { return id >= num_base_tokens_; }

    double last_load_ms() const noexcept { return last_load_ms_; }

private:
    struct ByteSlice {
        uint32_t offset = 0;
        uint32_t length = 0;
    };

    struct HashSlot {
        uint64_t hash = 0;
        int32_t rank = -1; // -1 == empty
    };

    void encode_ordinary(std::string_view text, std::vector<int32_t>& out) const;
    void bpe_encode_piece(std::string_view piece, std::vector<int32_t>& out) const;
    int32_t lookup_rank(std::string_view bytes) const noexcept;
    void insert_rank(std::string_view bytes, int32_t rank);

    std::vector<uint8_t> byte_pool_;
    std::vector<ByteSlice> id_to_slice_;
    std::vector<HashSlot> hash_table_;
    uint32_t hash_mask_ = 0;

    // Special tokens (longest-first per leading byte for fast scanning)
    uint64_t special_lead_bitmap_[4]{0, 0, 0, 0};
    std::vector<std::pair<std::string, int32_t>> specials_by_lead_[256];
    std::unordered_map<std::string, int32_t> special_map_;

    int32_t num_base_tokens_ = 0;
    int32_t eos_id_ = 248046;      // <|im_end|>
    int32_t pad_id_ = 248044;      // <|endoftext|>
    int32_t im_start_id_ = 248045; // <|im_start|>
    int32_t im_end_id_ = 248046;   // <|im_end|>
    double last_load_ms_ = 0.0;
};

// Build a deterministic, language-aware Core vocabulary shortlist of `target_size` original Qwen4
// token IDs for pruned draft/lite lm_head projections:
//   - Mandatory: all special tokens (276), all single-byte / non-UTF-8 raw-byte fallback tokens (~1,072),
//     all Polish diacritic tokens (1,693 — 88% of which sit at ranks 150K..248K!), and common
//     typographic/currency/math symbols (~358).
//   - Remaining budget: highest-frequency (lowest BPE rank) ASCII (EN/code/JSON/numbers), then Latin-ext.
//   - When `priority_prefix_size > 0 && priority_prefix_size < target_size`, places the exact
//     `priority_prefix_size` shortlist first (sorted ascending), followed by the remaining
//     `target_size - priority_prefix_size` tokens (sorted ascending). This allows Lite trunk+draft
//     to read the first `priority_prefix_size` rows (e.g. Core 48K) of Full MTP3's Core 96K 4-bit
//     lm_head buffer with +0 B extra weight RAM!
std::vector<int32_t> build_qwen4_vocab_shortlist(
    const Qwen4Tokenizer& tokenizer,
    uint32_t target_size = 98304u,
    uint32_t priority_prefix_size = 0u
);

} // namespace hm
