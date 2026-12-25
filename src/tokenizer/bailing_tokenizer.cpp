#include "hm/bailing_tokenizer.hpp"
#include "hm/json.hpp"
#include "unicode_tables.hpp"

#include <CoreFoundation/CoreFoundation.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <fstream>
#include <limits>
#include <queue>
#include <sstream>
#include <stdexcept>

namespace hm {
namespace {

inline uint64_t hash_bytes(std::string_view s) noexcept {
    uint64_t h = 0xcbf29ce484222325ull;
    for (unsigned char c : s) {
        h ^= c;
        h *= 0x100000001b3ull;
    }
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdull;
    h ^= h >> 33;
    return h;
}

inline uint64_t hash_u64(uint64_t k) noexcept {
    k ^= k >> 33;
    k *= 0xff51afd7ed558ccdull;
    k ^= k >> 33;
    k *= 0xc4ceb9fe1a85ec53ull;
    k ^= k >> 33;
    return k;
}

inline char ascii_lower(char c) noexcept {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
}

inline uint32_t decode_utf8(std::string_view s, size_t pos, size_t& next_pos) noexcept {
    const unsigned char c0 = static_cast<unsigned char>(s[pos]);
    if (c0 < 0x80u) {
        next_pos = pos + 1;
        return c0;
    }
    if ((c0 & 0xE0u) == 0xC0u && pos + 1 < s.size()) {
        const unsigned char c1 = static_cast<unsigned char>(s[pos + 1]);
        if ((c1 & 0xC0u) == 0x80u) {
            const uint32_t cp = ((c0 & 0x1Fu) << 6) | (c1 & 0x3Fu);
            if (cp >= 0x80u) {
                next_pos = pos + 2;
                return cp;
            }
        }
        next_pos = pos + 1;
        return 0xFFFDu;
    }
    if ((c0 & 0xF0u) == 0xE0u && pos + 2 < s.size()) {
        const unsigned char c1 = static_cast<unsigned char>(s[pos + 1]);
        const unsigned char c2 = static_cast<unsigned char>(s[pos + 2]);
        if ((c1 & 0xC0u) == 0x80u && (c2 & 0xC0u) == 0x80u) {
            const uint32_t cp = ((c0 & 0x0Fu) << 12) | ((c1 & 0x3Fu) << 6) | (c2 & 0x3Fu);
            if (cp >= 0x800u && (cp < 0xD800u || cp > 0xDFFFu)) {
                next_pos = pos + 3;
                return cp;
            }
        }
        next_pos = pos + 1;
        return 0xFFFDu;
    }
    if ((c0 & 0xF8u) == 0xF0u && pos + 3 < s.size()) {
        const unsigned char c1 = static_cast<unsigned char>(s[pos + 1]);
        const unsigned char c2 = static_cast<unsigned char>(s[pos + 2]);
        const unsigned char c3 = static_cast<unsigned char>(s[pos + 3]);
        if ((c1 & 0xC0u) == 0x80u && (c2 & 0xC0u) == 0x80u && (c3 & 0xC0u) == 0x80u) {
            const uint32_t cp = ((c0 & 0x07u) << 18) | ((c1 & 0x3Fu) << 12) |
                                ((c2 & 0x3Fu) << 6) | (c3 & 0x3Fu);
            if (cp >= 0x10000u && cp <= 0x10FFFFu) {
                next_pos = pos + 4;
                return cp;
            }
        }
        next_pos = pos + 1;
        return 0xFFFDu;
    }
    next_pos = pos + 1;
    return 0xFFFDu;
}

// GPT-2 ByteLevel BPE inverse map: unicode codepoint (<= 323) -> raw byte (0..255).
const std::array<int16_t, 512>& gpt2_unicode_to_byte() {
    static const std::array<int16_t, 512> tbl = []() {
        std::array<int16_t, 512> t;
        t.fill(-1);
        std::array<bool, 256> direct{};
        auto mark = [&](int lo, int hi) {
            for (int b = lo; b <= hi; ++b) {
                direct[static_cast<size_t>(b)] = true;
                t[static_cast<size_t>(b)] = static_cast<int16_t>(b);
            }
        };
        mark('!', '~');
        mark(0xA1, 0xAC);
        mark(0xAE, 0xFF);
        int extra = 256;
        for (int b = 0; b < 256; ++b) {
            if (!direct[static_cast<size_t>(b)]) {
                t[static_cast<size_t>(extra++)] = static_cast<int16_t>(b);
            }
        }
        return t;
    }();
    return tbl;
}

void decode_gpt2_bytelevel_token(std::string_view token_str, std::vector<uint8_t>& out) {
    out.clear();
    const auto& u2b = gpt2_unicode_to_byte();
    size_t pos = 0;
    const size_t n = token_str.size();
    while (pos < n) {
        size_t nxt = pos;
        const uint32_t cp = decode_utf8(token_str, pos, nxt);
        if (cp < u2b.size() && u2b[cp] >= 0) {
            out.push_back(static_cast<uint8_t>(u2b[cp]));
        } else {
            // Non-bytelevel fallback: copy raw UTF-8 bytes
            for (size_t i = pos; i < nxt; ++i) {
                out.push_back(static_cast<uint8_t>(token_str[i]));
            }
        }
        pos = nxt;
    }
}

// Exact O(1)-amortized scanner implementing Edge0 / BailingMoeV3 pre_tokenizer regex:
//   '(?i:[sdmt]|ll|ve|re)
//   |[^\r\n\p{L}\p{N}]?+\p{L}+
//   |\p{N}
//   | ?[^\s\p{L}\p{N}]++[\r\n]*
//   |\s*[\r\n]
//   |\s+(?!\S)
//   |\s+
size_t next_bailing_piece_end(std::string_view s, size_t pos) noexcept {
    const size_t n = s.size();
    if (pos >= n) return n;

    // Branch 1: '(?i:[sdmt]|ll|ve|re)
    if (s[pos] == '\'' && pos + 1 < n) {
        const char c1 = ascii_lower(s[pos + 1]);
        if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
            return pos + 2;
        }
        if (pos + 2 < n) {
            const char c2 = ascii_lower(s[pos + 2]);
            if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
                return pos + 3;
            }
        }
    }

    size_t p1 = pos;
    const uint32_t cp0 = decode_utf8(s, pos, p1);
    const bool l0 = unicode::is_letter(cp0);
    const bool n0 = unicode::is_number(cp0);

    // Branch 2: [^\r\n\p{L}\p{N}]?+\p{L}+
    if (l0) {
        size_t cur = p1;
        while (cur < n) {
            size_t nxt = cur;
            uint32_t cp = decode_utf8(s, cur, nxt);
            if (!unicode::is_letter(cp)) break;
            cur = nxt;
        }
        return cur;
    }
    if (cp0 != '\r' && cp0 != '\n' && !n0 && p1 < n) {
        size_t p2 = p1;
        const uint32_t cp1 = decode_utf8(s, p1, p2);
        if (unicode::is_letter(cp1)) {
            size_t cur = p2;
            while (cur < n) {
                size_t nxt = cur;
                uint32_t cp = decode_utf8(s, cur, nxt);
                if (!unicode::is_letter(cp)) break;
                cur = nxt;
            }
            return cur;
        }
    }

    // Branch 3: \p{N}
    if (n0) {
        return p1;
    }

    // Branch 4:  ?[^\s\p{L}\p{N}]++[\r\n]*
    {
        size_t cur = pos;
        if (s[cur] == ' ') ++cur;
        if (cur < n) {
            size_t nxt = cur;
            uint32_t cp = decode_utf8(s, cur, nxt);
            auto is_punct_or_sym = [](uint32_t c) noexcept {
                return !unicode::is_whitespace(c) && !unicode::is_letter(c) && !unicode::is_number(c);
            };
            if (is_punct_or_sym(cp)) {
                cur = nxt;
                while (cur < n) {
                    size_t n2 = cur;
                    uint32_t c2 = decode_utf8(s, cur, n2);
                    if (!is_punct_or_sym(c2)) break;
                    cur = n2;
                }
                while (cur < n && (s[cur] == '\r' || s[cur] == '\n')) ++cur;
                return cur;
            }
        }
    }

    // Branches 5, 6, 7: \s*[\r\n] | \s+(?!\S) | \s+
    if (unicode::is_whitespace(cp0)) {
        size_t cur = pos;
        size_t last_nl_end = 0;
        size_t prev_ws_end = pos;
        size_t ws_count = 0;
        while (cur < n) {
            size_t nxt = cur;
            uint32_t cp = decode_utf8(s, cur, nxt);
            if (!unicode::is_whitespace(cp)) break;
            prev_ws_end = cur;
            cur = nxt;
            ++ws_count;
            if (cp == '\r' || cp == '\n') last_nl_end = cur;
        }
        if (last_nl_end > 0) return last_nl_end;
        if (cur == n) return n;
        if (ws_count >= 2) return prev_ws_end;
        return cur;
    }

    return p1;
}

// Exact O(1)-amortized scanner implementing Tekken / Dory 2.0 pre_tokenizer regex:
//   [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+
//   |[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*
//   |\p{N}
//   | ?[^\s\p{L}\p{N}]+[\r\n/]*
//   |\s*[\r\n]+
//   |\s+(?!\S)
//   |\s+
inline bool is_tekken_A(uint32_t cp) noexcept {
    // [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}] = (L \ Ll) U M
    return (unicode::is_letter(cp) && !unicode::is_lower(cp)) || unicode::is_mark(cp);
}

inline bool is_tekken_B(uint32_t cp) noexcept {
    // [\p{Ll}\p{Lm}\p{Lo}\p{M}] = (L \ (Lu U Lt)) U M
    return (unicode::is_letter(cp) && !unicode::is_upper_or_title(cp)) || unicode::is_mark(cp);
}

inline bool is_tekken_P(uint32_t cp) noexcept {
    // [^\r\n\p{L}\p{N}] (note: \p{M} IS included in P!)
    return cp != '\r' && cp != '\n' && !unicode::is_letter(cp) && !unicode::is_number(cp);
}

inline bool is_tekken_Q(uint32_t cp) noexcept {
    // [^\s\p{L}\p{N}]
    return !unicode::is_whitespace(cp) && !unicode::is_letter(cp) && !unicode::is_number(cp);
}

// Exact PCRE/fancy-regex greedy match for A* B+ starting at `start`.
// Returns end offset on match, or std::string_view::npos on failure.
size_t try_tekken_A_star_B_plus(std::string_view s, size_t start) noexcept {
    const size_t n = s.size();
    if (start >= n) return std::string_view::npos;

    size_t cur = start;
    size_t last_in_B_end = 0;
    uint32_t stop_cp = 0;
    size_t stop_nxt = cur;
    bool have_stop = false;

    while (cur < n) {
        size_t nxt = cur;
        const uint32_t cp = decode_utf8(s, cur, nxt);
        if (!is_tekken_A(cp)) {
            stop_cp = cp;
            stop_nxt = nxt;
            have_stop = true;
            break;
        }
        if (is_tekken_B(cp)) {
            last_in_B_end = nxt;
        }
        cur = nxt;
    }

    // If the codepoint right after A* is in B (i.e. B \ A = Ll), B+ starts there greedily.
    if (have_stop && is_tekken_B(stop_cp)) {
        cur = stop_nxt;
        while (cur < n) {
            size_t nxt = cur;
            const uint32_t cp = decode_utf8(s, cur, nxt);
            if (!is_tekken_B(cp)) break;
            cur = nxt;
        }
        return cur;
    }

    // Otherwise greedy A* backtracks to the rightmost codepoint in [start, endA) belonging to B
    // (i.e. A ∩ B = Lm|Lo|M). Every following codepoint in [start, endA) is in A \ B (not in B),
    // and the stopping codepoint (if any) is also not in B, so B+ matches that single codepoint.
    if (last_in_B_end > 0) {
        return last_in_B_end;
    }
    return std::string_view::npos;
}

// Exact PCRE/fancy-regex greedy match for A+ B* starting at `start`.
// Returns end offset on match, or std::string_view::npos on failure.
size_t try_tekken_A_plus_B_star(std::string_view s, size_t start) noexcept {
    const size_t n = s.size();
    if (start >= n) return std::string_view::npos;

    size_t cur = start;
    size_t nxt0 = cur;
    const uint32_t cp0 = decode_utf8(s, cur, nxt0);
    if (!is_tekken_A(cp0)) return std::string_view::npos;

    cur = nxt0;
    while (cur < n) {
        size_t nxt = cur;
        const uint32_t cp = decode_utf8(s, cur, nxt);
        if (!is_tekken_A(cp)) break;
        cur = nxt;
    }
    while (cur < n) {
        size_t nxt = cur;
        const uint32_t cp = decode_utf8(s, cur, nxt);
        if (!is_tekken_B(cp)) break;
        cur = nxt;
    }
    return cur;
}

size_t next_tekken_piece_end(std::string_view s, size_t pos) noexcept {
    const size_t n = s.size();
    if (pos >= n) return n;

    size_t p1 = pos;
    const uint32_t cp0 = decode_utf8(s, pos, p1);
    const bool p0 = is_tekken_P(cp0);

    // Branch 1: P? A* B+ (greedy P? tries consuming cp0 first, then backtracks to 0)
    if (p0) {
        const size_t e1 = try_tekken_A_star_B_plus(s, p1);
        if (e1 != std::string_view::npos) return e1;
    }
    {
        const size_t e0 = try_tekken_A_star_B_plus(s, pos);
        if (e0 != std::string_view::npos) return e0;
    }

    // Branch 2: P? A+ B*
    if (p0) {
        const size_t e1 = try_tekken_A_plus_B_star(s, p1);
        if (e1 != std::string_view::npos) return e1;
    }
    {
        const size_t e0 = try_tekken_A_plus_B_star(s, pos);
        if (e0 != std::string_view::npos) return e0;
    }

    // Branch 3: \p{N}
    if (unicode::is_number(cp0)) {
        return p1;
    }

    // Branch 4:  ?[^\s\p{L}\p{N}]+[\r\n/]*
    {
        size_t cur = pos;
        if (s[cur] == ' ') ++cur;
        if (cur < n) {
            size_t nxt = cur;
            const uint32_t cp = decode_utf8(s, cur, nxt);
            if (is_tekken_Q(cp)) {
                cur = nxt;
                while (cur < n) {
                    size_t n2 = cur;
                    const uint32_t c2 = decode_utf8(s, cur, n2);
                    if (!is_tekken_Q(c2)) break;
                    cur = n2;
                }
                while (cur < n && (s[cur] == '\r' || s[cur] == '\n' || s[cur] == '/')) ++cur;
                return cur;
            }
        }
    }

    // Branches 5, 6, 7: \s*[\r\n]+ | \s+(?!\S) | \s+
    if (unicode::is_whitespace(cp0)) {
        size_t cur = pos;
        size_t last_nl_end = 0;
        size_t prev_ws_end = pos;
        size_t ws_count = 0;
        while (cur < n) {
            size_t nxt = cur;
            const uint32_t cp = decode_utf8(s, cur, nxt);
            if (!unicode::is_whitespace(cp)) break;
            prev_ws_end = cur;
            cur = nxt;
            ++ws_count;
            if (cp == '\r' || cp == '\n') last_nl_end = cur;
        }
        if (last_nl_end > 0) return last_nl_end;
        if (cur == n) return n;
        if (ws_count >= 2) return prev_ws_end;
        return cur;
    }

    return p1;
}

bool normalizer_has_nfc(const JsonValue* norm) noexcept {
    if (!norm || norm->is_null() || !norm->is_object()) return false;
    if (const auto* ty = norm->find("type"); ty && ty->is_string()) {
        if (ty->as_string() == "NFC") return true;
        if (ty->as_string() == "Sequence") {
            if (const auto* arr = norm->find("normalizers"); arr && arr->is_array()) {
                for (const auto& sub : arr->as_array()) {
                    if (normalizer_has_nfc(&sub)) return true;
                }
            }
        }
    }
    return false;
}

bool pretokenizer_is_tekken(const JsonValue* pre) noexcept {
    if (!pre || pre->is_null() || !pre->is_object()) return false;
    if (const auto* ty = pre->find("type"); ty && ty->is_string()) {
        if (ty->as_string() == "Split") {
            if (const auto* pat = pre->find("pattern"); pat && pat->is_object()) {
                if (const auto* rx = pat->find("Regex"); rx && rx->is_string()) {
                    const std::string& r = rx->as_string();
                    if (r.find("\\p{Lu}") != std::string::npos ||
                        r.find("\\p{Lt}") != std::string::npos) {
                        return true;
                    }
                }
            }
        } else if (ty->as_string() == "Sequence") {
            if (const auto* arr = pre->find("pretokenizers"); arr && arr->is_array()) {
                for (const auto& sub : arr->as_array()) {
                    if (pretokenizer_is_tekken(&sub)) return true;
                }
            }
        }
    }
    return false;
}

uint32_t next_pow2_u32(size_t n) noexcept {
    uint32_t p = 1024u;
    while (p < n && p < (1u << 26)) p <<= 1u;
    return p;
}

} // namespace

void BailingTokenizer::load(const std::filesystem::path& model_dir_or_file) {
    const auto t0 = std::chrono::steady_clock::now();

    std::filesystem::path tok_path = model_dir_or_file;
    if (std::filesystem::is_directory(tok_path)) {
        tok_path /= "tokenizer.json";
    }
    std::ifstream ifs(tok_path, std::ios::binary);
    if (!ifs) {
        throw std::runtime_error("Cannot open Bailing tokenizer.json at: " + tok_path.string());
    }
    std::string raw((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    JsonValue root = JsonValue::parse(raw);

    const auto& model_obj = root.at("model").as_object();
    const JsonValue* vocab_val = nullptr;
    const JsonValue* merges_val = nullptr;
    ignore_merges_ = false;
    for (const auto& [k, v] : model_obj) {
        if (k == "vocab") vocab_val = &v;
        else if (k == "merges") merges_val = &v;
        else if (k == "ignore_merges" && v.is_bool()) ignore_merges_ = v.as_bool();
    }
    if (!vocab_val || !vocab_val->is_object() || !merges_val || !merges_val->is_array()) {
        throw std::runtime_error("Invalid BPE model section in tokenizer.json: " + tok_path.string());
    }

    // Auto-detect normalizer ("normalizer": null -> skip CoreFoundation NFC; NFC -> keep NFC for Edge0)
    const JsonValue* norm_val = root.find("normalizer");
    if (!norm_val || norm_val->is_null()) {
        normalizer_mode_ = NormalizerMode::None;
    } else {
        normalizer_mode_ = normalizer_has_nfc(norm_val) ? NormalizerMode::NFC : NormalizerMode::None;
    }

    // Auto-detect pre_tokenizer regex (Tekken/Dory2 case-splitting vs Edge0/Bailing contractions)
    const JsonValue* pre_val = root.find("pre_tokenizer");
    pre_tokenizer_mode_ = pretokenizer_is_tekken(pre_val)
                              ? PreTokenizerMode::TekkenCaseSplit
                              : PreTokenizerMode::Bailing;

    const auto& vocab_entries = vocab_val->as_object();
    const auto& merge_entries = merges_val->as_array();

    // Find max token ID across vocab and added_tokens
    int32_t max_base_id = -1;
    for (const auto& [tok_str, id_v] : vocab_entries) {
        const int32_t id = static_cast<int32_t>(id_v.as_int());
        if (id > max_base_id) max_base_id = id;
    }
    num_base_tokens_ = max_base_id + 1;

    int32_t max_all_id = max_base_id;
    const JsonValue* added_val = root.find("added_tokens");
    if (added_val && added_val->is_array()) {
        for (const auto& item : added_val->as_array()) {
            const int32_t id = static_cast<int32_t>(item.at("id").as_int());
            if (id > max_all_id) max_all_id = id;
        }
    }

    // Track added token IDs so they are never placed into the ordinary BPE piece_table_ or byte_to_id_
    // (in Dory2, added_tokens 0..999 also appear inside model.vocab).
    std::vector<uint8_t> id_is_added(static_cast<size_t>(max_all_id + 1), 0u);
    if (added_val && added_val->is_array()) {
        for (const auto& item : added_val->as_array()) {
            const int32_t id = static_cast<int32_t>(item.at("id").as_int());
            if (id >= 0 && static_cast<size_t>(id) < id_is_added.size()) {
                id_is_added[static_cast<size_t>(id)] = 1u;
            }
        }
    }

    byte_pool_.clear();
    byte_pool_.reserve(4 * 1024 * 1024);
    id_to_slice_.assign(static_cast<size_t>(max_all_id + 1), ByteSlice{0, 0});
    id_is_special_.assign(static_cast<size_t>(max_all_id + 1), 0u);
    for (int i = 0; i < 256; ++i) byte_to_id_[i] = -1;

    // Build piece lookup table (raw bytes -> token_id) for non-added base vocab entries
    const uint32_t p_cap = next_pow2_u32(vocab_entries.size() * 3u);
    piece_table_.assign(p_cap, PieceSlot{0, -1});
    piece_mask_ = p_cap - 1u;

    auto insert_piece = [&](std::string_view bytes, int32_t id) {
        const uint64_t h = hash_bytes(bytes);
        uint32_t idx = static_cast<uint32_t>(h) & piece_mask_;
        while (piece_table_[idx].id >= 0) {
            idx = (idx + 1u) & piece_mask_;
        }
        piece_table_[idx] = PieceSlot{h, id};
    };

    // Temporary map from ByteLevel JSON string -> token ID for resolving merges
    std::unordered_map<std::string_view, int32_t> str_to_id;
    str_to_id.reserve(vocab_entries.size() * 2u);

    std::vector<uint8_t> tmp_bytes;
    tmp_bytes.reserve(64);

    for (const auto& [tok_str, id_v] : vocab_entries) {
        const int32_t id = static_cast<int32_t>(id_v.as_int());
        if (id < 0 || id > max_base_id) continue;
        str_to_id.emplace(tok_str, id);
        if (id_is_added[static_cast<size_t>(id)] != 0u) continue;

        decode_gpt2_bytelevel_token(tok_str, tmp_bytes);
        const uint32_t off = static_cast<uint32_t>(byte_pool_.size());
        const uint32_t len = static_cast<uint32_t>(tmp_bytes.size());
        byte_pool_.insert(byte_pool_.end(), tmp_bytes.begin(), tmp_bytes.end());
        id_to_slice_[static_cast<size_t>(id)] = ByteSlice{off, len};

        std::string_view sv(reinterpret_cast<const char*>(byte_pool_.data() + off), len);
        insert_piece(sv, id);
        if (len == 1u) {
            byte_to_id_[tmp_bytes[0]] = id;
        }
    }

    for (int b = 0; b < 256; ++b) {
        if (byte_to_id_[b] < 0) {
            throw std::runtime_error("BailingTokenizer missing single-byte token for byte " + std::to_string(b));
        }
    }

    // Build exact BPE merge hash table: (left_id, right_id) -> (rank, merged_id)
    const uint32_t m_cap = next_pow2_u32(merge_entries.size() * 3u);
    merge_table_.assign(m_cap, MergeSlot{0, -1, -1});
    merge_mask_ = m_cap - 1u;

    std::string combined;
    combined.reserve(64);
    for (size_t rank = 0; rank < merge_entries.size(); ++rank) {
        const auto& me = merge_entries[rank];
        std::string_view a_sv, b_sv;
        if (me.is_array() && me.as_array().size() == 2) {
            a_sv = me.as_array()[0].as_string();
            b_sv = me.as_array()[1].as_string();
        } else if (me.is_string()) {
            const std::string& s = me.as_string();
            const size_t sp = s.find(' ');
            if (sp == std::string::npos) continue;
            a_sv = std::string_view(s.data(), sp);
            b_sv = std::string_view(s.data() + sp + 1, s.size() - sp - 1);
        } else {
            continue;
        }

        auto ita = str_to_id.find(a_sv);
        auto itb = str_to_id.find(b_sv);
        if (ita == str_to_id.end() || itb == str_to_id.end()) continue;

        combined.assign(a_sv);
        combined.append(b_sv);
        auto itm = str_to_id.find(combined);
        if (itm == str_to_id.end()) continue;

        // Defensive P1 guard: never allow ordinary BPE merges to consume or produce any
        // added-token ID (protects encode_literal anti-injection against future tokenizer artifacts).
        if (id_is_added[static_cast<size_t>(ita->second)] != 0u ||
            id_is_added[static_cast<size_t>(itb->second)] != 0u ||
            id_is_added[static_cast<size_t>(itm->second)] != 0u) {
            continue;
        }

        const uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(ita->second)) << 32) |
                             static_cast<uint32_t>(itb->second);
        uint32_t idx = static_cast<uint32_t>(hash_u64(key)) & merge_mask_;
        while (merge_table_[idx].rank >= 0) {
            if (merge_table_[idx].key == key) break;
            idx = (idx + 1u) & merge_mask_;
        }
        if (merge_table_[idx].rank < 0) {
            merge_table_[idx] = MergeSlot{key, static_cast<int32_t>(rank), itm->second};
        }
    }

    // Load added tokens (both special=true and special=false)
    special_map_.clear();
    std::memset(all_added_lead_bitmap_, 0, sizeof(all_added_lead_bitmap_));
    std::memset(non_special_added_lead_bitmap_, 0, sizeof(non_special_added_lead_bitmap_));
    for (auto& v : all_added_by_lead_) v.clear();
    for (auto& v : non_special_added_by_lead_) v.clear();

    if (added_val && added_val->is_array()) {
        for (const auto& item : added_val->as_array()) {
            const int32_t id = static_cast<int32_t>(item.at("id").as_int());
            const std::string& content = item.at("content").as_string();
            bool is_sp = false;
            if (const auto* spv = item.find("special"); spv && spv->is_bool()) {
                is_sp = spv->as_bool();
            }
            if (id < 0 || static_cast<size_t>(id) >= id_to_slice_.size()) continue;

            const uint32_t off = static_cast<uint32_t>(byte_pool_.size());
            const uint32_t len = static_cast<uint32_t>(content.size());
            byte_pool_.insert(byte_pool_.end(), content.begin(), content.end());
            id_to_slice_[static_cast<size_t>(id)] = ByteSlice{off, len};
            id_is_special_[static_cast<size_t>(id)] = is_sp ? 1u : 0u;

            special_map_[content] = id;
            if (!content.empty()) {
                const unsigned char lead = static_cast<unsigned char>(content[0]);
                all_added_lead_bitmap_[lead >> 6] |= (1ull << (lead & 63));
                all_added_by_lead_[lead].push_back(AddedToken{content, id, is_sp});
                if (!is_sp) {
                    non_special_added_lead_bitmap_[lead >> 6] |= (1ull << (lead & 63));
                    non_special_added_by_lead_[lead].push_back(AddedToken{content, id, false});
                }
            }
        }
    }

    auto sort_longest = [](std::vector<AddedToken>& vec) {
        std::sort(vec.begin(), vec.end(), [](const AddedToken& a, const AddedToken& b) {
            return a.text.size() > b.text.size();
        });
    };
    for (auto& v : all_added_by_lead_) sort_longest(v);
    for (auto& v : non_special_added_by_lead_) sort_longest(v);

    bos_id_ = -1;
    pad_id_ = -1;
    eos_id_ = -1;
    im_start_id_ = -1;
    im_end_id_ = -1;
    role_open_id_ = -1;
    role_close_id_ = -1;
    think_open_id_ = -1;
    think_close_id_ = -1;
    tool_call_open_id_ = -1;
    tool_call_close_id_ = -1;
    tool_response_open_id_ = -1;
    tool_response_close_id_ = -1;
    eos_ids_.clear();

    if (int32_t id = find_special("<|startoftext|>"); id >= 0) bos_id_ = id;
    else if (int32_t id = find_special("<s>"); id >= 0) bos_id_ = id;

    if (int32_t id = find_special("<|im_start|>"); id >= 0) im_start_id_ = id;
    if (int32_t id = find_special("<|im_end|>"); id >= 0) im_end_id_ = id;

    if (int32_t id = find_special("<|role_end|>"); id >= 0) eos_id_ = id;
    else if (im_end_id_ >= 0) eos_id_ = im_end_id_;
    else if (int32_t id = find_special("</s>"); id >= 0) eos_id_ = id;

    if (int32_t id = find_special("<|endoftext|>"); id >= 0) pad_id_ = id;
    else if (im_end_id_ >= 0) pad_id_ = im_end_id_;

    if (int32_t id = find_special("<role>"); id >= 0) role_open_id_ = id;
    if (int32_t id = find_special("</role>"); id >= 0) role_close_id_ = id;
    if (int32_t id = find_special("<think>"); id >= 0) think_open_id_ = id;
    if (int32_t id = find_special("</think>"); id >= 0) think_close_id_ = id;
    if (int32_t id = find_special("<tool_call>"); id >= 0) tool_call_open_id_ = id;
    if (int32_t id = find_special("</tool_call>"); id >= 0) tool_call_close_id_ = id;
    if (int32_t id = find_special("<tool_response>"); id >= 0) tool_response_open_id_ = id;
    if (int32_t id = find_special("</tool_response>"); id >= 0) tool_response_close_id_ = id;

    auto push_eos_unique = [&](int32_t id) {
        if (id < 0 || static_cast<size_t>(id) >= id_to_slice_.size()) return;
        if (std::find(eos_ids_.begin(), eos_ids_.end(), id) == eos_ids_.end()) {
            eos_ids_.push_back(id);
        }
    };

    // Load multi-EOS list from sibling generation_config.json when present (e.g. Dory2 [2, 11])
    const std::filesystem::path gen_cfg_path = tok_path.parent_path() / "generation_config.json";
    if (std::filesystem::exists(gen_cfg_path)) {
        try {
            std::ifstream gfs(gen_cfg_path, std::ios::binary);
            if (gfs) {
                std::string graw((std::istreambuf_iterator<char>(gfs)), std::istreambuf_iterator<char>());
                JsonValue gcfg = JsonValue::parse(graw);
                if (const auto* ev = gcfg.find("eos_token_id")) {
                    if (ev->is_array()) {
                        for (const auto& item : ev->as_array()) {
                            if (item.is_int()) push_eos_unique(static_cast<int32_t>(item.as_int()));
                        }
                    } else if (ev->is_int()) {
                        push_eos_unique(static_cast<int32_t>(ev->as_int()));
                    }
                }
            }
        } catch (...) {
            // Fall back cleanly to tokenizer metadata if generation_config.json is malformed
        }
    }
    if (eos_ids_.empty()) {
        if (role_open_id_ < 0 && im_end_id_ >= 0) {
            if (int32_t s_end = find_special("</s>"); s_end >= 0) push_eos_unique(s_end);
            push_eos_unique(im_end_id_);
        } else if (eos_id_ >= 0) {
            push_eos_unique(eos_id_);
        }
    }

    const auto t1 = std::chrono::steady_clock::now();
    last_load_ms_ = std::chrono::duration<double, std::milli>(t1 - t0).count();
}

int32_t BailingTokenizer::find_special(std::string_view s) const noexcept {
    auto it = special_map_.find(std::string(s));
    return (it == special_map_.end()) ? -1 : it->second;
}

bool BailingTokenizer::is_special(int32_t id) const noexcept {
    if (id < 0 || static_cast<size_t>(id) >= id_is_special_.size()) return false;
    return id_is_special_[static_cast<size_t>(id)] != 0u;
}

std::string_view BailingTokenizer::token_bytes(int32_t id) const noexcept {
    if (id < 0 || static_cast<size_t>(id) >= id_to_slice_.size()) return {};
    const auto& sl = id_to_slice_[static_cast<size_t>(id)];
    if (sl.length == 0 ||
        static_cast<size_t>(sl.offset) + static_cast<size_t>(sl.length) > byte_pool_.size()) {
        return {};
    }
    return std::string_view(reinterpret_cast<const char*>(byte_pool_.data() + sl.offset), sl.length);
}

int32_t BailingTokenizer::lookup_whole_piece(std::string_view bytes) const noexcept {
    if (piece_table_.empty()) return -1;
    const uint64_t h = hash_bytes(bytes);
    uint32_t idx = static_cast<uint32_t>(h) & piece_mask_;
    const size_t cap = piece_table_.size();
    for (size_t probes = 0; probes < cap; ++probes) {
        const auto& sl = piece_table_[idx];
        if (sl.id < 0) return -1;
        if (sl.hash == h) {
            const auto& bs = id_to_slice_[static_cast<size_t>(sl.id)];
            if (bs.length == bytes.size() &&
                (bs.length == 0 ||
                 std::memcmp(byte_pool_.data() + bs.offset, bytes.data(), bs.length) == 0)) {
                return sl.id;
            }
        }
        idx = (idx + 1u) & piece_mask_;
    }
    return -1;
}

bool BailingTokenizer::lookup_merge(
    int32_t left,
    int32_t right,
    int32_t& out_rank,
    int32_t& out_merged
) const noexcept {
    if (merge_table_.empty()) return false;
    const uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(left)) << 32) |
                         static_cast<uint32_t>(right);
    uint32_t idx = static_cast<uint32_t>(hash_u64(key)) & merge_mask_;
    const size_t cap = merge_table_.size();
    for (size_t probes = 0; probes < cap; ++probes) {
        const auto& sl = merge_table_[idx];
        if (sl.rank < 0) return false;
        if (sl.key == key) {
            out_rank = sl.rank;
            out_merged = sl.merged_id;
            return true;
        }
        idx = (idx + 1u) & merge_mask_;
    }
    return false;
}

void BailingTokenizer::bpe_encode_piece(std::string_view piece, std::vector<int32_t>& out) const {
    const size_t n = piece.size();
    if (n == 0) return;

    if (n == 1) {
        out.push_back(byte_to_id_[static_cast<unsigned char>(piece[0])]);
        return;
    }

    // HuggingFace BPE `ignore_merges = true`: check direct whole-piece vocab hit BEFORE merges.
    if (ignore_merges_) {
        const int32_t whole_id = lookup_whole_piece(piece);
        if (whole_id >= 0) {
            out.push_back(whole_id);
            return;
        }
    }

    // Exact merge-rank simulation matching Rust `tokenizers::bpe::word::Word::merge_all`
    // (always merges the single leftmost occurrence of the globally lowest-rank adjacent pair).
    constexpr int32_t kInf = std::numeric_limits<int32_t>::max();

    if (n <= 64) {
        int32_t ids[64];
        size_t count = n;
        for (size_t i = 0; i < n; ++i) {
            ids[i] = byte_to_id_[static_cast<unsigned char>(piece[i])];
        }

        while (count > 1) {
            int32_t best_rank = kInf;
            int32_t best_merged = -1;
            size_t best_i = 0;
            for (size_t i = 0; i + 1 < count; ++i) {
                int32_t r = 0, m = 0;
                if (lookup_merge(ids[i], ids[i + 1], r, m) && r < best_rank) {
                    best_rank = r;
                    best_merged = m;
                    best_i = i;
                }
            }
            if (best_rank == kInf) break;

            ids[best_i] = best_merged;
            if (best_i + 2 < count) {
                std::memmove(ids + best_i + 1, ids + best_i + 2, (count - best_i - 2) * sizeof(int32_t));
            }
            --count;
        }
        for (size_t i = 0; i < count; ++i) out.push_back(ids[i]);
        return;
    }

    // O(L log L) min-heap + doubly-linked list for long pieces (> 64 bytes)
    struct Node {
        int32_t id;
        int32_t prev;
        int32_t next;
        bool alive;
    };
    struct HeapItem {
        int32_t rank;
        int32_t left_idx;
        int32_t merged_id;
        int32_t left_id;
        int32_t right_id;
        bool operator>(const HeapItem& o) const noexcept {
            return (rank != o.rank) ? (rank > o.rank) : (left_idx > o.left_idx);
        }
    };

    std::vector<Node> nodes(n);
    for (size_t i = 0; i < n; ++i) {
        nodes[i] = Node{
            byte_to_id_[static_cast<unsigned char>(piece[i])],
            static_cast<int32_t>(i) - 1,
            (i + 1 < n) ? static_cast<int32_t>(i + 1) : -1,
            true
        };
    }

    std::priority_queue<HeapItem, std::vector<HeapItem>, std::greater<HeapItem>> pq;
    auto push_pair = [&](int32_t li) {
        if (li < 0 || !nodes[static_cast<size_t>(li)].alive) return;
        const int32_t ri = nodes[static_cast<size_t>(li)].next;
        if (ri < 0 || !nodes[static_cast<size_t>(ri)].alive) return;
        int32_t r = 0, m = 0;
        if (lookup_merge(nodes[static_cast<size_t>(li)].id, nodes[static_cast<size_t>(ri)].id, r, m)) {
            pq.push(HeapItem{r, li, m, nodes[static_cast<size_t>(li)].id, nodes[static_cast<size_t>(ri)].id});
        }
    };
    for (size_t i = 0; i + 1 < n; ++i) push_pair(static_cast<int32_t>(i));

    while (!pq.empty()) {
        HeapItem top = pq.top();
        pq.pop();
        const int32_t li = top.left_idx;
        if (!nodes[static_cast<size_t>(li)].alive) continue;
        const int32_t ri = nodes[static_cast<size_t>(li)].next;
        if (ri < 0 || !nodes[static_cast<size_t>(ri)].alive) continue;
        if (nodes[static_cast<size_t>(li)].id != top.left_id ||
            nodes[static_cast<size_t>(ri)].id != top.right_id) {
            continue;
        }
        nodes[static_cast<size_t>(li)].id = top.merged_id;
        const int32_t next_ri = nodes[static_cast<size_t>(ri)].next;
        nodes[static_cast<size_t>(li)].next = next_ri;
        if (next_ri >= 0) nodes[static_cast<size_t>(next_ri)].prev = li;
        nodes[static_cast<size_t>(ri)].alive = false;

        push_pair(nodes[static_cast<size_t>(li)].prev);
        push_pair(li);
    }

    for (int32_t cur = 0; cur >= 0; cur = nodes[static_cast<size_t>(cur)].next) {
        if (nodes[static_cast<size_t>(cur)].alive) {
            out.push_back(nodes[static_cast<size_t>(cur)].id);
        }
    }
}

void BailingTokenizer::encode_ordinary(std::string_view text, std::vector<int32_t>& out) const {
    if (text.empty()) return;

    std::string nfc_storage;
    std::string_view src = text;
    if (normalizer_mode_ == NormalizerMode::NFC) {
        // Fast-path ASCII check: skip CoreFoundation NFC normalization when text is pure ASCII.
        bool has_non_ascii = false;
        for (unsigned char b : text) {
            if (b >= 0x80u) {
                has_non_ascii = true;
                break;
            }
        }
        if (has_non_ascii) {
            CFStringRef cf_in = CFStringCreateWithBytes(
                kCFAllocatorDefault,
                reinterpret_cast<const UInt8*>(text.data()),
                static_cast<CFIndex>(text.size()),
                kCFStringEncodingUTF8,
                false);
            if (cf_in != nullptr) {
                CFMutableStringRef cf_mut = CFStringCreateMutableCopy(kCFAllocatorDefault, 0, cf_in);
                CFRelease(cf_in);
                if (cf_mut != nullptr) {
                    CFStringNormalize(cf_mut, kCFStringNormalizationFormC);
                    CFIndex max_len = CFStringGetMaximumSizeForEncoding(
                        CFStringGetLength(cf_mut), kCFStringEncodingUTF8) + 1;
                    nfc_storage.resize(static_cast<size_t>(max_len));
                    CFIndex used = 0;
                    CFIndex converted = CFStringGetBytes(
                        cf_mut,
                        CFRangeMake(0, CFStringGetLength(cf_mut)),
                        kCFStringEncodingUTF8,
                        0,
                        false,
                        reinterpret_cast<UInt8*>(nfc_storage.data()),
                        max_len,
                        &used);
                    CFRelease(cf_mut);
                    if (converted > 0 || used == 0) {
                        nfc_storage.resize(static_cast<size_t>(used));
                        src = nfc_storage;
                    }
                }
            }
        }
    }

    size_t pos = 0;
    const size_t n = src.size();
    if (pre_tokenizer_mode_ == PreTokenizerMode::TekkenCaseSplit) {
        while (pos < n) {
            const size_t end = next_tekken_piece_end(src, pos);
            bpe_encode_piece(src.substr(pos, end - pos), out);
            pos = end;
        }
    } else {
        while (pos < n) {
            const size_t end = next_bailing_piece_end(src, pos);
            bpe_encode_piece(src.substr(pos, end - pos), out);
            pos = end;
        }
    }
}

std::vector<int32_t> BailingTokenizer::encode_literal(std::string_view text) const {
    std::vector<int32_t> out;
    out.reserve(text.size() / 3 + 8);
    if (text.empty()) return out;
    encode_ordinary(text, out);
    return out;
}

std::vector<int32_t> BailingTokenizer::encode(std::string_view text, bool allow_special) const {
    std::vector<int32_t> out;
    out.reserve(text.size() / 3 + 8);
    if (text.empty()) return out;

    const uint64_t* bitmap = allow_special ? all_added_lead_bitmap_ : non_special_added_lead_bitmap_;
    const auto* by_lead = allow_special ? all_added_by_lead_ : non_special_added_by_lead_;

    size_t pos = 0;
    size_t seg_start = 0;
    const size_t n = text.size();
    while (pos < n) {
        const unsigned char c = static_cast<unsigned char>(text[pos]);
        if ((bitmap[c >> 6] & (1ull << (c & 63))) != 0ull) {
            int32_t matched_id = -1;
            size_t matched_len = 0;
            for (const auto& tok : by_lead[c]) {
                if (pos + tok.text.size() <= n &&
                    std::memcmp(text.data() + pos, tok.text.data(), tok.text.size()) == 0) {
                    matched_id = tok.id;
                    matched_len = tok.text.size();
                    break;
                }
            }
            if (matched_id >= 0) {
                if (pos > seg_start) {
                    encode_ordinary(text.substr(seg_start, pos - seg_start), out);
                }
                out.push_back(matched_id);
                pos += matched_len;
                seg_start = pos;
                continue;
            }
        }
        ++pos;
    }
    if (seg_start < n) {
        encode_ordinary(text.substr(seg_start, n - seg_start), out);
    }
    return out;
}

std::string BailingTokenizer::decode(const std::vector<int32_t>& ids, bool skip_special) const {
    std::string out;
    out.reserve(ids.size() * 4);
    for (int32_t id : ids) {
        if (skip_special && is_special(id)) continue;
        std::string_view sv = token_bytes(id);
        out.append(sv.data(), sv.size());
    }
    return out;
}

} // namespace hm
