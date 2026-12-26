#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace hm {

// Image preprocessing configuration embedded in tekken.json ("image" section).
struct TekkenImageConfig {
    int32_t image_patch_size = 14;
    int32_t max_image_size = 1540;
    int32_t spatial_merge_size = 2;
};

// Model settings schema embedded in tekken.json ("model_settings_builder" section, v15+).
struct TekkenModelSettingsConfig {
    bool has_reasoning_effort = false;
    bool reasoning_effort_accepts_none = true;
    std::string reasoning_effort_default = "high";
    std::vector<std::string> reasoning_effort_values; // e.g. {"low", "high", "max"}
    bool has_json_schema = false;
};

class TekkenTokenizer;

// Incremental UTF-8 streaming decoder for TekkenTokenizer.
// Buffers incomplete multi-byte UTF-8 sequences across token boundaries so every
// emitted chunk is guaranteed valid UTF-8, and matches TekkenTokenizer::decode()
// bit-for-bit across any token boundary split.
class TekkenStreamDecoder {
public:
    explicit TekkenStreamDecoder(
        const TekkenTokenizer& tokenizer,
        bool skip_special_tokens = true
    ) noexcept
        : tok_(&tokenizer), skip_special_(skip_special_tokens) {}

    // Feed a single token ID and return newly completed valid UTF-8 text.
    std::string push(int32_t token_id);

    // Feed a batch of token IDs and return newly completed valid UTF-8 text.
    std::string push_batch(const std::vector<int32_t>& token_ids);

    // Flush any remaining buffered bytes at end-of-stream (replacing truncated UTF-8 with U+FFFD).
    std::string flush();

    void reset() noexcept { pending_.clear(); }

private:
    const TekkenTokenizer* tok_ = nullptr;
    bool skip_special_ = true;
    std::string pending_;
};

// Native zero-dependency C++20 Mistral Tekken v15 BPE tokenizer (tekken.json).
// Supports:
//   - 262,144 vocab (1,000 special tokens 0..999 + 261,144 base BPE ranks offset by +1000)
//   - Exact Tekken v15 regex pre-tokenizer with Unicode 16 categories and right-aligned
//     3-digit number chunking (`\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))`)
//   - Exact rank-priority tiktoken BPE merging (stack fast-path <= 64 B, O(L log L) heap > 64 B)
//   - Zero-DOM streaming JSON loader for tekken.json (~30-50 ms load time)
//   - Incremental UTF-8 streaming decoder (`TekkenStreamDecoder`)
class TekkenTokenizer {
public:
    static constexpr int32_t kDefaultVocabSize = 262144;
    static constexpr int32_t kDefaultNumSpecialTokens = 1000;

    TekkenTokenizer() = default;

    // Load from a model directory containing tekken.json, or a direct path to tekken.json.
    void load(const std::filesystem::path& model_dir_or_file);

    // Load directly from an in-memory tekken.json payload (useful for standalone tests).
    void load_from_json(std::string_view json_payload);

    // Encode text into Tekken token IDs.
    //   - add_bos: prepend BOS token (<s>, ID 1)
    //   - add_eos: append EOS token (</s>, ID 2)
    //   - parse_special: when false (default, matching mistral_common Tekkenizer.encode
    //     and anti-injection mode), encodes text purely via pre-tokenizer + BPE without
    //     matching any special token strings; when true, greedily matches special token
    //     strings (0..num_special_tokens-1) longest-first.
    std::vector<int32_t> encode(
        std::string_view text,
        bool add_bos = false,
        bool add_eos = false,
        bool parse_special = false
    ) const;

    // Anti-injection literal encoding (never matches special tokens, never adds BOS/EOS).
    std::vector<int32_t> encode_literal(std::string_view text) const {
        return encode(text, false, false, false);
    }

    // Decode token IDs to UTF-8 string (replacing ill-formed UTF-8 runs with U+FFFD,
    // matching mistral_common Tekkenizer.decode with IGNORE / KEEP policy).
    std::string decode(const std::vector<int32_t>& ids, bool skip_special_tokens = true) const;

    // Decode raw concatenated token bytes without UTF-8 lossy replacement.
    std::string decode_raw_bytes(const std::vector<int32_t>& ids, bool skip_special_tokens = false) const;

    // Create an incremental UTF-8 streaming decoder bound to this tokenizer.
    TekkenStreamDecoder make_stream_decoder(bool skip_special_tokens = true) const noexcept {
        return TekkenStreamDecoder(*this, skip_special_tokens);
    }

    // Raw byte sequence for any token ID (UTF-8 token_str for special tokens, raw BPE bytes for regular tokens).
    std::string_view token_bytes(int32_t id) const noexcept;

    // Vocabulary & version metadata
    int32_t vocab_size() const noexcept { return vocab_size_; }
    int32_t num_special_tokens() const noexcept { return num_special_tokens_; }
    int32_t num_base_tokens() const noexcept { return vocab_size_ - num_special_tokens_; }
    const std::string& version() const noexcept { return version_; }
    const std::string& pattern() const noexcept { return pattern_; }
    bool right_aligned_3digit_numbers() const noexcept { return right_aligned_3digit_numbers_; }

    // Standard & Mistral 5 v15 special token IDs (-1 if absent)
    int32_t unk_id() const noexcept { return unk_id_; }
    int32_t bos_id() const noexcept { return bos_id_; }
    int32_t eos_id() const noexcept { return eos_id_; }
    const std::vector<int32_t>& eos_ids() const noexcept { return eos_ids_; }
    int32_t pad_id() const noexcept { return pad_id_; }
    int32_t inst_open_id() const noexcept { return inst_open_id_; }
    int32_t inst_close_id() const noexcept { return inst_close_id_; }
    int32_t available_tools_open_id() const noexcept { return available_tools_open_id_; }
    int32_t available_tools_close_id() const noexcept { return available_tools_close_id_; }
    int32_t tool_results_open_id() const noexcept { return tool_results_open_id_; }
    int32_t tool_results_close_id() const noexcept { return tool_results_close_id_; }
    int32_t tool_calls_id() const noexcept { return tool_calls_id_; }
    int32_t img_id() const noexcept { return img_id_; }
    int32_t img_break_id() const noexcept { return img_break_id_; }
    int32_t img_end_id() const noexcept { return img_end_id_; }
    int32_t prefix_id() const noexcept { return prefix_id_; }
    int32_t middle_id() const noexcept { return middle_id_; }
    int32_t suffix_id() const noexcept { return suffix_id_; }
    int32_t system_prompt_open_id() const noexcept { return system_prompt_open_id_; }
    int32_t system_prompt_close_id() const noexcept { return system_prompt_close_id_; }
    int32_t tool_content_id() const noexcept { return tool_content_id_; }
    int32_t args_id() const noexcept { return args_id_; }
    int32_t call_id_token() const noexcept { return call_id_token_; }
    int32_t think_open_id() const noexcept { return think_open_id_; }
    int32_t think_close_id() const noexcept { return think_close_id_; }
    int32_t model_settings_open_id() const noexcept { return model_settings_open_id_; }
    int32_t model_settings_close_id() const noexcept { return model_settings_close_id_; }

    int32_t find_special(std::string_view s) const noexcept;
    bool is_special(int32_t id) const noexcept {
        return id >= 0 && id < num_special_tokens_;
    }
    bool is_control(int32_t id) const noexcept;
    bool is_byte(int32_t id) const noexcept {
        const int32_t inner = id - num_special_tokens_;
        return inner >= 0 && inner < 256;
    }

    const std::optional<TekkenImageConfig>& image_config() const noexcept {
        return image_config_;
    }
    const std::optional<TekkenModelSettingsConfig>& model_settings_config() const noexcept {
        return model_settings_config_;
    }

    double last_load_ms() const noexcept { return last_load_ms_; }

private:
    struct ByteSlice {
        uint32_t offset = 0;
        uint32_t length = 0;
    };

    struct HashSlot {
        uint64_t hash = 0;
        int32_t rank = -1; // inner BPE rank in [0, inner_vocab_size); -1 == empty
    };

    void encode_ordinary(std::string_view text, std::vector<int32_t>& out) const;
    void bpe_encode_piece(std::string_view piece, std::vector<int32_t>& out) const;
    int32_t lookup_rank(std::string_view bytes) const noexcept;
    void insert_rank(std::string_view bytes, int32_t rank);
    void clear_state() noexcept;

    std::vector<uint8_t> byte_pool_;
    std::vector<ByteSlice> id_to_slice_;    // indexed by full token ID [0, vocab_size_)
    std::vector<uint8_t> id_is_control_;    // indexed by full token ID [0, vocab_size_)
    std::vector<HashSlot> hash_table_;      // maps raw byte sequence -> inner rank
    uint32_t hash_mask_ = 0;

    // Special token matching tables (longest-first per leading byte)
    uint64_t special_lead_bitmap_[4]{0, 0, 0, 0};
    std::vector<std::pair<std::string, int32_t>> specials_by_lead_[256];
    std::unordered_map<std::string, int32_t> special_map_;

    int32_t vocab_size_ = 0;
    int32_t num_special_tokens_ = 0;
    std::string version_;
    std::string pattern_;
    bool right_aligned_3digit_numbers_ = true;

    int32_t unk_id_ = -1;
    int32_t bos_id_ = -1;
    int32_t eos_id_ = -1;
    std::vector<int32_t> eos_ids_;
    int32_t pad_id_ = -1;
    int32_t inst_open_id_ = -1;
    int32_t inst_close_id_ = -1;
    int32_t available_tools_open_id_ = -1;
    int32_t available_tools_close_id_ = -1;
    int32_t tool_results_open_id_ = -1;
    int32_t tool_results_close_id_ = -1;
    int32_t tool_calls_id_ = -1;
    int32_t img_id_ = -1;
    int32_t img_break_id_ = -1;
    int32_t img_end_id_ = -1;
    int32_t prefix_id_ = -1;
    int32_t middle_id_ = -1;
    int32_t suffix_id_ = -1;
    int32_t system_prompt_open_id_ = -1;
    int32_t system_prompt_close_id_ = -1;
    int32_t tool_content_id_ = -1;
    int32_t args_id_ = -1;
    int32_t call_id_token_ = -1;
    int32_t think_open_id_ = -1;
    int32_t think_close_id_ = -1;
    int32_t model_settings_open_id_ = -1;
    int32_t model_settings_close_id_ = -1;

    std::optional<TekkenImageConfig> image_config_;
    std::optional<TekkenModelSettingsConfig> model_settings_config_;
    double last_load_ms_ = 0.0;
};

using NemoChonkTokenizer = TekkenTokenizer;

} // namespace hm
