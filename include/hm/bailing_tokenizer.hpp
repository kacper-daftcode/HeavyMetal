#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace hm {

// Native zero-dependency C++20 ByteLevel BPE tokenizer for Edge0 / BailingMoeV3
// (loads HuggingFace `tokenizer.json` directly: 156,891 base tokens + 156,635 merges + 262 added tokens).
class BailingTokenizer {
public:
    BailingTokenizer() = default;

    // Load from a model directory containing tokenizer.json (or direct path to tokenizer.json)
    void load(const std::filesystem::path& model_dir_or_file);

    std::vector<int32_t> encode(std::string_view text, bool allow_special = true) const;
    std::string decode(const std::vector<int32_t>& ids, bool skip_special = false) const;
    std::string_view token_bytes(int32_t id) const noexcept;

    int32_t vocab_size() const noexcept { return static_cast<int32_t>(id_to_slice_.size()); }
    int32_t num_base_tokens() const noexcept { return num_base_tokens_; }
    int32_t bos_id() const noexcept { return bos_id_; }
    int32_t eos_id() const noexcept { return eos_id_; }
    int32_t pad_id() const noexcept { return pad_id_; }
    int32_t role_open_id() const noexcept { return role_open_id_; }
    int32_t role_close_id() const noexcept { return role_close_id_; }
    int32_t think_open_id() const noexcept { return think_open_id_; }
    int32_t think_close_id() const noexcept { return think_close_id_; }
    int32_t find_special(std::string_view s) const noexcept;
    bool is_special(int32_t id) const noexcept;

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

    int32_t num_base_tokens_ = 0;
    int32_t bos_id_ = 156891;         // <|startoftext|>
    int32_t pad_id_ = 156892;         // <|endoftext|>
    int32_t eos_id_ = 156895;         // <|role_end|>
    int32_t role_open_id_ = 157151;   // <role>
    int32_t role_close_id_ = 157152;  // </role>
    int32_t think_open_id_ = 156903;  // <think>
    int32_t think_close_id_ = 156904; // </think>
    double last_load_ms_ = 0.0;
};

} // namespace hm
