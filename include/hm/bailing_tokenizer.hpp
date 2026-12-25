#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace hm {

// Native zero-dependency C++20 HuggingFace ByteLevel BPE tokenizer supporting both:
//   - Edge0 / BailingMoeV3 (NFC normalizer, Bailing contraction regex, ignore_merges=false)
//   - NVIDIA Dory 2.0 (normalizer=null, Tekken case-splitting regex, ignore_merges=true, dual EOS)
class BailingTokenizer {
public:
    enum class NormalizerMode : uint8_t {
        NFC = 0,
        None = 1,
    };

    enum class PreTokenizerMode : uint8_t {
        Bailing = 0,
        TekkenCaseSplit = 1,
    };

    BailingTokenizer() = default;

    // Load from a model directory containing tokenizer.json (or direct path to tokenizer.json).
    // Automatically detects normalizer, pre_tokenizer regex, ignore_merges, special tokens,
    // and multi-EOS list (including sibling generation_config.json when present).
    void load(const std::filesystem::path& model_dir_or_file);

    // Standard HuggingFace-compatible encoding:
    //   - allow_special = true: matches ALL added_tokens (both special=true and special=false),
    //     100% bit-exact with HuggingFace `tokenizers.Tokenizer.from_file(...)`.
    //   - allow_special = false: suppresses special=true added tokens (e.g. <|im_start|>, <|im_end|>,
    //     <|role_end|>, <role>) while still matching special=false added tokens (e.g. Dory2 IDs 12..17
    //     <think>, </think>, <tool_call>, </tool_call>, <tool_response>, </tool_response>),
    //     matching HuggingFace `split_special_tokens=True` and preserving Edge0 compatibility.
    std::vector<int32_t> encode(std::string_view text, bool allow_special = true) const;

    // Security / Anti-Injection Literal Mode:
    //   Encodes `text` purely via normalizer + pre-tokenizer + BPE without matching ANY added_tokens
    //   (neither special=true NOR special=false tokens such as Dory2 IDs 12..17 <think>, </think>,
    //   <tool_call>, </tool_call>, <tool_response>, </tool_response>).
    //   Use this on untrusted user, system, or tool-response text so adversarial inputs cannot
    //   inject protocol control tokens into the token stream.
    std::vector<int32_t> encode_literal(std::string_view text) const;

    std::string decode(const std::vector<int32_t>& ids, bool skip_special = false) const;
    std::string_view token_bytes(int32_t id) const noexcept;

    int32_t vocab_size() const noexcept { return static_cast<int32_t>(id_to_slice_.size()); }
    int32_t num_base_tokens() const noexcept { return num_base_tokens_; }
    int32_t bos_id() const noexcept { return bos_id_; }
    int32_t eos_id() const noexcept { return eos_id_; }
    const std::vector<int32_t>& eos_ids() const noexcept { return eos_ids_; }
    int32_t pad_id() const noexcept { return pad_id_; }
    int32_t im_start_id() const noexcept { return im_start_id_; }
    int32_t im_end_id() const noexcept { return im_end_id_; }
    int32_t role_open_id() const noexcept { return role_open_id_; }
    int32_t role_close_id() const noexcept { return role_close_id_; }
    int32_t think_open_id() const noexcept { return think_open_id_; }
    int32_t think_close_id() const noexcept { return think_close_id_; }
    int32_t tool_call_open_id() const noexcept { return tool_call_open_id_; }
    int32_t tool_call_close_id() const noexcept { return tool_call_close_id_; }
    int32_t tool_response_open_id() const noexcept { return tool_response_open_id_; }
    int32_t tool_response_close_id() const noexcept { return tool_response_close_id_; }
    int32_t find_special(std::string_view s) const noexcept;
    bool is_special(int32_t id) const noexcept;

    NormalizerMode normalizer_mode() const noexcept { return normalizer_mode_; }
    PreTokenizerMode pre_tokenizer_mode() const noexcept { return pre_tokenizer_mode_; }
    bool ignore_merges() const noexcept { return ignore_merges_; }

    double last_load_ms() const noexcept { return last_load_ms_; }

private:
    struct ByteSlice {
        uint32_t offset = 0;
        uint32_t length = 0;
    };

    struct MergeSlot {
        uint64_t key = 0;      // (uint64_t(left_id) << 32) | uint32_t(right_id)
        int32_t rank = -1;     // -1 == empty
        int32_t merged_id = -1;
    };

    struct PieceSlot {
        uint64_t hash = 0;
        int32_t id = -1;       // -1 == empty
    };

    struct AddedToken {
        std::string text;
        int32_t id = -1;
        bool special = false;
    };

    void encode_ordinary(std::string_view text, std::vector<int32_t>& out) const;
    void bpe_encode_piece(std::string_view piece, std::vector<int32_t>& out) const;
    int32_t lookup_whole_piece(std::string_view bytes) const noexcept;
    bool lookup_merge(int32_t left, int32_t right, int32_t& out_rank, int32_t& out_merged) const noexcept;

    std::vector<uint8_t> byte_pool_;
    std::vector<ByteSlice> id_to_slice_;
    std::vector<uint8_t> id_is_special_;
    int32_t byte_to_id_[256];

    // Open-addressing hash tables for fast whole-piece lookup and exact BPE pair merge lookup
    std::vector<PieceSlot> piece_table_;
    uint32_t piece_mask_ = 0;
    std::vector<MergeSlot> merge_table_;
    uint32_t merge_mask_ = 0;

    // Added tokens (both special=true and special=false, longest-first per leading byte)
    uint64_t all_added_lead_bitmap_[4]{0, 0, 0, 0};
    std::vector<AddedToken> all_added_by_lead_[256];
    uint64_t non_special_added_lead_bitmap_[4]{0, 0, 0, 0};
    std::vector<AddedToken> non_special_added_by_lead_[256];
    std::unordered_map<std::string, int32_t> special_map_;

    NormalizerMode normalizer_mode_ = NormalizerMode::NFC;
    PreTokenizerMode pre_tokenizer_mode_ = PreTokenizerMode::Bailing;
    bool ignore_merges_ = false;

    int32_t num_base_tokens_ = 0;
    int32_t bos_id_ = 156891;         // Edge0: <|startoftext|>, Dory2: <s> (1)
    int32_t pad_id_ = 156892;         // Edge0: <|endoftext|>, Dory2: <|im_end|> (11)
    int32_t eos_id_ = 156895;         // Edge0: <|role_end|>, Dory2: <|im_end|> (11)
    std::vector<int32_t> eos_ids_;    // Edge0: {156895}, Dory2: {2, 11}
    int32_t im_start_id_ = -1;        // Dory2: <|im_start|> (10)
    int32_t im_end_id_ = -1;          // Dory2: <|im_end|> (11)
    int32_t role_open_id_ = 157151;   // Edge0: <role>
    int32_t role_close_id_ = 157152;  // Edge0: </role>
    int32_t think_open_id_ = 156903;  // Edge0: <think>, Dory2: <think> (12)
    int32_t think_close_id_ = 156904; // Edge0: </think>, Dory2: </think> (13)
    int32_t tool_call_open_id_ = -1;      // Dory2: <tool_call> (14)
    int32_t tool_call_close_id_ = -1;     // Dory2: </tool_call> (15)
    int32_t tool_response_open_id_ = -1;  // Dory2: <tool_response> (16)
    int32_t tool_response_close_id_ = -1; // Dory2: </tool_response> (17)
    double last_load_ms_ = 0.0;
};

using Dory2Tokenizer = BailingTokenizer;

} // namespace hm
