#include "hm/tekken_tokenizer.hpp"
#include "hm/json.hpp"
#include "unicode_tables_v16.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <fstream>
#include <limits>
#include <queue>
#include <stdexcept>
#include <unordered_set>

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

inline int8_t b64_val(unsigned char c) noexcept {
    if (c >= 'A' && c <= 'Z') return static_cast<int8_t>(c - 'A');
    if (c >= 'a' && c <= 'z') return static_cast<int8_t>(c - 'a' + 26);
    if (c >= '0' && c <= '9') return static_cast<int8_t>(c - '0' + 52);
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
}

void decode_base64_tekken(std::string_view b64, std::vector<uint8_t>& out) {
    out.clear();
    out.reserve((b64.size() * 3u) / 4u + 1u);
    uint32_t acc = 0;
    int bits = 0;
    for (unsigned char c : b64) {
        if (c == '=') break;
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') continue;
        const int8_t v = b64_val(c);
        if (v < 0) {
            throw std::runtime_error("Invalid base64 character in tekken.json token_bytes");
        }
        acc = (acc << 6) | static_cast<uint32_t>(v);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<uint8_t>((acc >> bits) & 0xFFu));
        }
    }
}

uint32_t next_pow2_u32(size_t n) noexcept {
    uint32_t p = 1024u;
    while (p < n && p < (1u << 26)) p <<= 1u;
    return p;
}

// Decode one UTF-8 codepoint starting at `pos`; advances `next_pos`.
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

// WHATWG / Rust String::from_utf8_lossy / Python errors="replace" streaming UTF-8 drainer.
void drain_utf8_lossy(std::string& pending, bool is_eof, std::string& out_valid) {
    static constexpr std::string_view kReplacement = "\xEF\xBF\xBD";

    const size_t n = pending.size();
    size_t i = 0;

    while (i < n) {
        const unsigned char b0 = static_cast<unsigned char>(pending[i]);
        if (b0 < 0x80u) {
            out_valid.push_back(static_cast<char>(b0));
            ++i;
            continue;
        }
        if (b0 >= 0xC2u && b0 <= 0xDFu) {
            if (i + 1 >= n) {
                if (is_eof) {
                    out_valid += kReplacement;
                    i = n;
                }
                break;
            }
            const unsigned char b1 = static_cast<unsigned char>(pending[i + 1]);
            if ((b1 & 0xC0u) == 0x80u) {
                out_valid.append(pending.data() + i, 2);
                i += 2;
            } else {
                out_valid += kReplacement;
                ++i;
            }
            continue;
        }
        if (b0 >= 0xE0u && b0 <= 0xEFu) {
            if (i + 1 >= n) {
                if (is_eof) {
                    out_valid += kReplacement;
                    i = n;
                }
                break;
            }
            const unsigned char b1 = static_cast<unsigned char>(pending[i + 1]);
            bool b1_ok = true;
            if (b0 == 0xE0u) b1_ok = (b1 >= 0xA0u && b1 <= 0xBFu);
            else if (b0 == 0xEDu) b1_ok = (b1 >= 0x80u && b1 <= 0x9Fu);
            else b1_ok = ((b1 & 0xC0u) == 0x80u);
            if (!b1_ok) {
                out_valid += kReplacement;
                ++i;
                continue;
            }
            if (i + 2 >= n) {
                if (is_eof) {
                    out_valid += kReplacement;
                    i = n;
                }
                break;
            }
            const unsigned char b2 = static_cast<unsigned char>(pending[i + 2]);
            if ((b2 & 0xC0u) == 0x80u) {
                out_valid.append(pending.data() + i, 3);
                i += 3;
            } else {
                out_valid += kReplacement;
                i += 2;
            }
            continue;
        }
        if (b0 >= 0xF0u && b0 <= 0xF4u) {
            if (i + 1 >= n) {
                if (is_eof) {
                    out_valid += kReplacement;
                    i = n;
                }
                break;
            }
            const unsigned char b1 = static_cast<unsigned char>(pending[i + 1]);
            bool b1_ok = true;
            if (b0 == 0xF0u) b1_ok = (b1 >= 0x90u && b1 <= 0xBFu);
            else if (b0 == 0xF4u) b1_ok = (b1 >= 0x80u && b1 <= 0x8Fu);
            else b1_ok = ((b1 & 0xC0u) == 0x80u);
            if (!b1_ok) {
                out_valid += kReplacement;
                ++i;
                continue;
            }
            if (i + 2 >= n) {
                if (is_eof) {
                    out_valid += kReplacement;
                    i = n;
                }
                break;
            }
            const unsigned char b2 = static_cast<unsigned char>(pending[i + 2]);
            if ((b2 & 0xC0u) != 0x80u) {
                out_valid += kReplacement;
                i += 2;
                continue;
            }
            if (i + 3 >= n) {
                if (is_eof) {
                    out_valid += kReplacement;
                    i = n;
                }
                break;
            }
            const unsigned char b3 = static_cast<unsigned char>(pending[i + 3]);
            if ((b3 & 0xC0u) == 0x80u) {
                out_valid.append(pending.data() + i, 4);
                i += 4;
            } else {
                out_valid += kReplacement;
                i += 3;
            }
            continue;
        }
        // Invalid byte (0x80..0xC1, 0xF5..0xFF)
        out_valid += kReplacement;
        ++i;
    }

    if (i > 0) {
        pending.erase(0, i);
    }
}

// ============================================================================
// Exact Tekken v15 Regex Pre-Tokenizer (Unicode 16)
//   [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+
//   |[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*
//   |\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))
//   |\p{N}{1,2}
//   | ?[^\s\p{L}\p{N}]+[\r\n/]*
//   |\s*[\r\n]+
//   |\s+(?!\S)
//   |\s+
// ============================================================================

inline bool is_tekken_A(uint32_t cp) noexcept {
    // [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}] = (L \ Ll) U M
    return (unicode_v16::is_letter(cp) && !unicode_v16::is_lower(cp)) || unicode_v16::is_mark(cp);
}

inline bool is_tekken_B(uint32_t cp) noexcept {
    // [\p{Ll}\p{Lm}\p{Lo}\p{M}] = (L \ (Lu U Lt)) U M
    return (unicode_v16::is_letter(cp) && !unicode_v16::is_upper_or_title(cp)) || unicode_v16::is_mark(cp);
}

inline bool is_tekken_P(uint32_t cp) noexcept {
    // [^\r\n\p{L}\p{N}] (note: \p{M} IS included in P)
    return cp != '\r' && cp != '\n' && !unicode_v16::is_letter(cp) && !unicode_v16::is_number(cp);
}

inline bool is_tekken_Q(uint32_t cp) noexcept {
    // [^\s\p{L}\p{N}]
    return !unicode_v16::is_whitespace(cp) && !unicode_v16::is_letter(cp) && !unicode_v16::is_number(cp);
}

// Exact greedy PCRE/fancy-regex match for A* B+ starting at `start`.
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

    if (last_in_B_end > 0) {
        return last_in_B_end;
    }
    return std::string_view::npos;
}

// Exact greedy PCRE/fancy-regex match for A+ B* starting at `start`.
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

// Non-number branches of Tekken v15 regex (called when cp0 is NOT a number, or single-digit mode).
size_t next_tekken_non_number_piece_end(std::string_view s, size_t pos, uint32_t cp0, size_t p1) noexcept {
    const size_t n = s.size();
    const bool p0 = is_tekken_P(cp0);

    // Branch 1: P? A* B+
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
    if (unicode_v16::is_whitespace(cp0)) {
        size_t cur = pos;
        size_t last_nl_end = 0;
        size_t prev_ws_end = pos;
        size_t ws_count = 0;
        while (cur < n) {
            size_t nxt = cur;
            const uint32_t cp = decode_utf8(s, cur, nxt);
            if (!unicode_v16::is_whitespace(cp)) break;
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

// ============================================================================
// Fast Zero-DOM Streaming JSON Scanner for tekken.json
// ============================================================================

class TekkenJsonScanner {
public:
    explicit TekkenJsonScanner(std::string_view s) noexcept : s_(s) {}

    void skip_ws() noexcept {
        while (pos_ < s_.size()) {
            const char c = s_[pos_];
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') ++pos_;
            else break;
        }
    }

    char peek() const {
        if (pos_ >= s_.size()) throw std::runtime_error("Unexpected EOF in tekken.json");
        return s_[pos_];
    }

    char get() {
        const char c = peek();
        ++pos_;
        return c;
    }

    size_t pos() const noexcept { return pos_; }
    bool eof() const noexcept { return pos_ >= s_.size(); }

    // Parse a JSON string into `out` (fast path when no backslash escapes).
    void parse_string_into(std::string& out) {
        out.clear();
        if (get() != '"') throw std::runtime_error("Expected '\"' in tekken.json");
        const size_t start = pos_;
        while (pos_ < s_.size()) {
            const char c = s_[pos_++];
            if (c == '"') {
                out.assign(s_.data() + start, (pos_ - 1) - start);
                return;
            }
            if (c == '\\') {
                out.assign(s_.data() + start, (pos_ - 1) - start);
                // Slow path for escaped strings
                for (;;) {
                    const char esc = get();
                    switch (esc) {
                        case '"': out.push_back('"'); break;
                        case '\\': out.push_back('\\'); break;
                        case '/': out.push_back('/'); break;
                        case 'b': out.push_back('\b'); break;
                        case 'f': out.push_back('\f'); break;
                        case 'n': out.push_back('\n'); break;
                        case 'r': out.push_back('\r'); break;
                        case 't': out.push_back('\t'); break;
                        case 'u': {
                            uint32_t cp = parse_hex4();
                            if (cp >= 0xD800u && cp <= 0xDBFFu) {
                                if (pos_ + 1 >= s_.size() || s_[pos_] != '\\' || s_[pos_ + 1] != 'u') {
                                    throw std::runtime_error("Unpaired UTF-16 surrogate in tekken.json");
                                }
                                pos_ += 2;
                                uint32_t lo = parse_hex4();
                                if (lo < 0xDC00u || lo > 0xDFFFu) {
                                    throw std::runtime_error("Invalid UTF-16 low surrogate in tekken.json");
                                }
                                cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                            } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
                                throw std::runtime_error("Unpaired UTF-16 low surrogate in tekken.json");
                            }
                            append_utf8(out, cp);
                            break;
                        }
                        default:
                            throw std::runtime_error("Invalid JSON escape in tekken.json");
                    }
                    const size_t seg = pos_;
                    while (pos_ < s_.size() && s_[pos_] != '"' && s_[pos_] != '\\') ++pos_;
                    out.append(s_.data() + seg, pos_ - seg);
                    if (pos_ >= s_.size()) throw std::runtime_error("Unterminated string in tekken.json");
                    if (s_[pos_++] == '"') return;
                }
            }
        }
        throw std::runtime_error("Unterminated string in tekken.json");
    }

    int64_t parse_int64() {
        skip_ws();
        bool neg = false;
        if (peek() == '-') {
            neg = true;
            ++pos_;
        }
        if (pos_ >= s_.size() || s_[pos_] < '0' || s_[pos_] > '9') {
            throw std::runtime_error("Expected integer in tekken.json");
        }
        uint64_t val = 0;
        while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') {
            val = val * 10u + static_cast<uint64_t>(s_[pos_++] - '0');
        }
        return neg ? -static_cast<int64_t>(val) : static_cast<int64_t>(val);
    }

    // Skip an arbitrary JSON value and return its exact source span.
    std::string_view skip_value() {
        skip_ws();
        const size_t start = pos_;
        const char c = peek();
        if (c == '"') {
            skip_string();
        } else if (c == '{' || c == '[') {
            int depth = 0;
            bool in_str = false;
            while (pos_ < s_.size()) {
                const char ch = s_[pos_++];
                if (in_str) {
                    if (ch == '\\') {
                        if (pos_ >= s_.size()) throw std::runtime_error("Truncated escape in tekken.json");
                        ++pos_;
                    } else if (ch == '"') {
                        in_str = false;
                    }
                } else {
                    if (ch == '"') {
                        in_str = true;
                    } else if (ch == '{' || ch == '[') {
                        ++depth;
                    } else if (ch == '}' || ch == ']') {
                        if (--depth == 0) break;
                    }
                }
            }
            if (depth != 0) throw std::runtime_error("Unterminated container in tekken.json");
        } else {
            while (pos_ < s_.size()) {
                const char ch = s_[pos_];
                if (ch == ',' || ch == '}' || ch == ']' ||
                    ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r') {
                    break;
                }
                ++pos_;
            }
        }
        return s_.substr(start, pos_ - start);
    }

private:
    std::string_view s_;
    size_t pos_ = 0;

    void skip_string() {
        if (get() != '"') throw std::runtime_error("Expected '\"'");
        while (pos_ < s_.size()) {
            const char ch = s_[pos_++];
            if (ch == '\\') {
                if (pos_ >= s_.size()) throw std::runtime_error("Truncated escape in tekken.json");
                ++pos_;
            } else if (ch == '"') {
                return;
            }
        }
        throw std::runtime_error("Unterminated string in tekken.json");
    }

    uint32_t parse_hex4() {
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = get();
            v <<= 4;
            if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(10 + c - 'a');
            else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(10 + c - 'A');
            else throw std::runtime_error("Invalid hex escape in tekken.json");
        }
        return v;
    }

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp <= 0x7Fu) {
            out.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FFu) {
            out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0xFFFFu) {
            out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else {
            out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
    }
};

} // namespace

// ============================================================================
// TekkenStreamDecoder
// ============================================================================

std::string TekkenStreamDecoder::push(int32_t token_id) {
    if (!tok_ || token_id < 0 || token_id >= tok_->vocab_size()) {
        return {};
    }
    std::string out;
    if (tok_->is_special(token_id)) {
        if (!pending_.empty()) {
            drain_utf8_lossy(pending_, true, out);
        }
        if (!skip_special_) {
            std::string_view sv = tok_->token_bytes(token_id);
            out.append(sv.data(), sv.size());
        }
        return out;
    }

    std::string_view sv = tok_->token_bytes(token_id);
    if (!sv.empty()) {
        pending_.append(sv.data(), sv.size());
        drain_utf8_lossy(pending_, false, out);
    }
    return out;
}

std::string TekkenStreamDecoder::push_batch(const std::vector<int32_t>& token_ids) {
    std::string out;
    out.reserve(token_ids.size() * 4u);
    for (int32_t id : token_ids) {
        out += push(id);
    }
    return out;
}

std::string TekkenStreamDecoder::flush() {
    std::string out;
    if (!pending_.empty()) {
        drain_utf8_lossy(pending_, true, out);
    }
    return out;
}

// ============================================================================
// TekkenTokenizer
// ============================================================================

void TekkenTokenizer::clear_state() noexcept {
    byte_pool_.clear();
    id_to_slice_.clear();
    id_is_control_.clear();
    hash_table_.clear();
    hash_mask_ = 0;
    std::memset(special_lead_bitmap_, 0, sizeof(special_lead_bitmap_));
    for (auto& v : specials_by_lead_) v.clear();
    special_map_.clear();
    vocab_size_ = 0;
    num_special_tokens_ = 0;
    version_.clear();
    pattern_.clear();
    right_aligned_3digit_numbers_ = true;
    unk_id_ = bos_id_ = eos_id_ = pad_id_ = -1;
    eos_ids_.clear();
    inst_open_id_ = inst_close_id_ = -1;
    available_tools_open_id_ = available_tools_close_id_ = -1;
    tool_results_open_id_ = tool_results_close_id_ = -1;
    tool_calls_id_ = -1;
    img_id_ = img_break_id_ = img_end_id_ = -1;
    prefix_id_ = middle_id_ = suffix_id_ = -1;
    system_prompt_open_id_ = system_prompt_close_id_ = -1;
    tool_content_id_ = args_id_ = call_id_token_ = -1;
    think_open_id_ = think_close_id_ = -1;
    model_settings_open_id_ = model_settings_close_id_ = -1;
    image_config_.reset();
    model_settings_config_.reset();
}

void TekkenTokenizer::insert_rank(std::string_view bytes, int32_t rank) {
    if (hash_table_.empty() || rank < 0) {
        throw std::runtime_error("TekkenTokenizer::insert_rank invalid state");
    }
    const uint64_t h = hash_bytes(bytes);
    uint32_t idx = static_cast<uint32_t>(h) & hash_mask_;
    const size_t cap = hash_table_.size();
    for (size_t probes = 0; probes < cap; ++probes) {
        if (hash_table_[idx].rank < 0) {
            hash_table_[idx].hash = h;
            hash_table_[idx].rank = rank;
            return;
        }
        idx = (idx + 1u) & hash_mask_;
    }
    throw std::runtime_error("TekkenTokenizer hash table capacity exceeded");
}

int32_t TekkenTokenizer::lookup_rank(std::string_view bytes) const noexcept {
    if (hash_table_.empty()) return -1;
    const uint64_t h = hash_bytes(bytes);
    uint32_t idx = static_cast<uint32_t>(h) & hash_mask_;
    const size_t cap = hash_table_.size();
    for (size_t probes = 0; probes < cap; ++probes) {
        const auto& slot = hash_table_[idx];
        if (slot.rank < 0) return -1;
        if (slot.hash == h) {
            const int32_t full_id = slot.rank + num_special_tokens_;
            const auto& sl = id_to_slice_[static_cast<size_t>(full_id)];
            if (sl.length == bytes.size() &&
                (sl.length == 0 ||
                 std::memcmp(byte_pool_.data() + sl.offset, bytes.data(), sl.length) == 0)) {
                return slot.rank;
            }
        }
        idx = (idx + 1u) & hash_mask_;
    }
    return -1;
}

void TekkenTokenizer::load(const std::filesystem::path& model_dir_or_file) {
    std::filesystem::path tok_path = model_dir_or_file;
    if (std::filesystem::is_directory(tok_path)) {
        tok_path /= "tekken.json";
    }
    std::ifstream ifs(tok_path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        throw std::runtime_error("Cannot open Tekken tokenizer file at: " + tok_path.string());
    }
    const std::streamsize sz = ifs.tellg();
    if (sz <= 0) {
        throw std::runtime_error("Empty Tekken tokenizer file at: " + tok_path.string());
    }
    ifs.seekg(0, std::ios::beg);
    std::string raw(static_cast<size_t>(sz), '\0');
    if (!ifs.read(raw.data(), sz)) {
        throw std::runtime_error("Failed reading Tekken tokenizer file at: " + tok_path.string());
    }
    load_from_json(raw);
}

void TekkenTokenizer::load_from_json(std::string_view json_payload) {
    const auto t0 = std::chrono::steady_clock::now();
    clear_state();

    try {
        // Phase 1: Scan top-level JSON object spans without building a 33 MB DOM for `vocab`.
        TekkenJsonScanner top(json_payload);
        top.skip_ws();
        if (top.get() != '{') {
            throw std::runtime_error("tekken.json root must be a JSON object");
        }

        std::string_view config_span;
        std::string_view special_span;
        std::string_view vocab_span;
        std::string_view image_span;
        std::string_view mm_span;
        std::string_view settings_span;

        std::string key;
        top.skip_ws();
        if (top.peek() != '}') {
            for (;;) {
                top.skip_ws();
                top.parse_string_into(key);
                top.skip_ws();
                if (top.get() != ':') {
                    throw std::runtime_error("Expected ':' in tekken.json top-level object");
                }
                const std::string_view val_span = top.skip_value();
                if (key == "config") config_span = val_span;
                else if (key == "special_tokens") special_span = val_span;
                else if (key == "vocab") vocab_span = val_span;
                else if (key == "image") image_span = val_span;
                else if (key == "multimodal") mm_span = val_span;
                else if (key == "model_settings_builder") settings_span = val_span;

                top.skip_ws();
                const char sep = top.get();
                if (sep == '}') break;
                if (sep != ',') {
                    throw std::runtime_error("Expected ',' or '}' in tekken.json top-level object");
                }
            }
        }

        if (config_span.empty() || vocab_span.empty()) {
            throw std::runtime_error("tekken.json missing required 'config' or 'vocab' section");
        }

        // Phase 2: Parse config
        const JsonValue cfg = JsonValue::parse(config_span);
        if (!cfg.is_object()) {
            throw std::runtime_error("tekken.json 'config' must be an object");
        }
        if (const auto* p = cfg.find("pattern"); p && p->is_string()) {
            pattern_ = p->as_string();
        }
        if (const auto* v = cfg.find("version"); v && v->is_string()) {
            version_ = v->as_string();
        }
        vocab_size_ = static_cast<int32_t>(cfg.at("default_vocab_size").as_int());
        num_special_tokens_ = static_cast<int32_t>(cfg.at("default_num_special_tokens").as_int());
        if (vocab_size_ <= 0 || num_special_tokens_ < 0 || num_special_tokens_ > vocab_size_) {
            throw std::runtime_error("Invalid default_vocab_size / default_num_special_tokens in tekken.json");
        }
        const int32_t inner_vocab_size = vocab_size_ - num_special_tokens_;

        // Detect whether pattern uses v15 right-aligned 3-digit grouping lookahead.
        right_aligned_3digit_numbers_ =
            pattern_.empty() ||
            pattern_.find("\\p{N}{1,3}(?=(?:\\p{N}{3})*(?!\\p{N}))") != std::string::npos;

        // Phase 3: Parse optional image config
        const std::string_view active_img_span = !image_span.empty() ? image_span : mm_span;
        if (!active_img_span.empty() && active_img_span != "null") {
            const JsonValue img_cfg = JsonValue::parse(active_img_span);
            if (img_cfg.is_object()) {
                TekkenImageConfig ic;
                if (const auto* ps = img_cfg.find("image_patch_size"); ps && ps->is_int()) {
                    ic.image_patch_size = static_cast<int32_t>(ps->as_int());
                }
                if (const auto* ms = img_cfg.find("max_image_size"); ms && ms->is_int()) {
                    ic.max_image_size = static_cast<int32_t>(ms->as_int());
                }
                if (const auto* sm = img_cfg.find("spatial_merge_size"); sm && sm->is_int()) {
                    ic.spatial_merge_size = static_cast<int32_t>(sm->as_int());
                }
                image_config_ = ic;
            }
        }

        // Phase 4: Parse optional model_settings_builder
        if (!settings_span.empty() && settings_span != "null") {
            const JsonValue msb = JsonValue::parse(settings_span);
            if (msb.is_object()) {
                TekkenModelSettingsConfig msc;
                if (const auto* re = msb.find("reasoning_effort"); re && re->is_object()) {
                    msc.has_reasoning_effort = true;
                    if (const auto* an = re->find("accepts_none"); an && an->is_bool()) {
                        msc.reasoning_effort_accepts_none = an->as_bool();
                    }
                    if (const auto* def = re->find("default"); def && def->is_string()) {
                        msc.reasoning_effort_default = def->as_string();
                    }
                    if (const auto* vals = re->find("values"); vals && vals->is_array()) {
                        for (const auto& v : vals->as_array()) {
                            if (v.is_string()) msc.reasoning_effort_values.push_back(v.as_string());
                        }
                    }
                }
                if (const auto* js = msb.find("json_schema"); js && js->is_object()) {
                    msc.has_json_schema = true;
                }
                model_settings_config_ = std::move(msc);
            }
        }

        // Phase 5: Allocate storage and load special_tokens (0..num_special_tokens_-1)
        byte_pool_.reserve(static_cast<size_t>(inner_vocab_size) * 12u + 32768u);
        id_to_slice_.assign(static_cast<size_t>(vocab_size_), ByteSlice{0, 0});
        id_is_control_.assign(static_cast<size_t>(vocab_size_), 0u);

        struct SpecialEntry {
            int32_t rank = -1;
            std::string token_str;
            bool is_control = true;
        };
        std::vector<SpecialEntry> loaded_specials;
        loaded_specials.reserve(static_cast<size_t>(num_special_tokens_));

        if (!special_span.empty() && special_span != "null") {
            const JsonValue sp_arr = JsonValue::parse(special_span);
            if (!sp_arr.is_array()) {
                throw std::runtime_error("tekken.json 'special_tokens' must be an array");
            }
            for (const auto& item : sp_arr.as_array()) {
                SpecialEntry se;
                se.rank = static_cast<int32_t>(item.at("rank").as_int());
                se.token_str = item.at("token_str").as_string();
                if (const auto* ctrl = item.find("is_control"); ctrl && ctrl->is_bool()) {
                    se.is_control = ctrl->as_bool();
                }
                loaded_specials.push_back(std::move(se));
            }
        } else {
            // Deprecated v3/v7 fallback special tokens (matching Tekkenizer.DEPRECATED_SPECIAL_TOKENS)
            static constexpr const char* kDeprecatedSpecials[20] = {
                "<unk>", "<s>", "</s>", "[INST]", "[/INST]",
                "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]", "[TOOL_RESULTS]", "[/TOOL_RESULTS]",
                "[TOOL_CALLS]", "[IMG]", "<pad>", "[IMG_BREAK]", "[IMG_END]",
                "[PREFIX]", "[MIDDLE]", "[SUFFIX]", "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]",
                "[TOOL_CONTENT]",
            };
            const int32_t count = std::min<int32_t>(20, num_special_tokens_);
            for (int32_t i = 0; i < count; ++i) {
                loaded_specials.push_back(SpecialEntry{i, kDeprecatedSpecials[i], true});
            }
        }

        if (static_cast<int32_t>(loaded_specials.size()) > num_special_tokens_) {
            throw std::runtime_error("tekken.json has more special_tokens than default_num_special_tokens");
        }

        // Fill remaining special slots up to num_special_tokens_ with <SPECIAL_{id}>
        for (int32_t i = static_cast<int32_t>(loaded_specials.size()); i < num_special_tokens_; ++i) {
            loaded_specials.push_back(SpecialEntry{i, "<SPECIAL_" + std::to_string(i) + ">", true});
        }

        for (const auto& se : loaded_specials) {
            if (se.rank < 0 || se.rank >= num_special_tokens_) {
                throw std::runtime_error("tekken.json special token rank out of bounds: " + std::to_string(se.rank));
            }
            const uint32_t off = static_cast<uint32_t>(byte_pool_.size());
            const uint32_t len = static_cast<uint32_t>(se.token_str.size());
            byte_pool_.insert(byte_pool_.end(), se.token_str.begin(), se.token_str.end());
            id_to_slice_[static_cast<size_t>(se.rank)] = ByteSlice{off, len};
            id_is_control_[static_cast<size_t>(se.rank)] = se.is_control ? 1u : 0u;

            if (!special_map_.emplace(se.token_str, se.rank).second) {
                throw std::runtime_error("Duplicate special token in tekken.json: " + se.token_str);
            }
            if (!se.token_str.empty()) {
                const unsigned char lead = static_cast<unsigned char>(se.token_str[0]);
                special_lead_bitmap_[lead >> 6] |= (1ull << (lead & 63));
                specials_by_lead_[lead].emplace_back(se.token_str, se.rank);
            }
        }
        for (auto& vec : specials_by_lead_) {
            std::sort(vec.begin(), vec.end(), [](const auto& a, const auto& b) {
                return a.first.size() > b.first.size();
            });
        }

        // Phase 6: Stream-parse `vocab` array directly into byte_pool_ + hash_table_
        const uint32_t table_cap = next_pow2_u32(static_cast<size_t>(inner_vocab_size) * 3u);
        hash_table_.assign(table_cap, HashSlot{0, -1});
        hash_mask_ = table_cap - 1u;

        TekkenJsonScanner vs(vocab_span);
        vs.skip_ws();
        if (vs.get() != '[') {
            throw std::runtime_error("tekken.json 'vocab' must be a JSON array");
        }

        std::string field_name;
        std::string b64_buf;
        std::vector<uint8_t> decoded_bytes;
        b64_buf.reserve(256);
        decoded_bytes.reserve(128);

        int32_t loaded_vocab = 0;
        vs.skip_ws();
        if (vs.peek() != ']') {
            for (;;) {
                vs.skip_ws();
                if (loaded_vocab >= inner_vocab_size) {
                    // Truncate to inner_vocab_size (matching Tekkenizer._reload_mergeable_ranks)
                    vs.skip_value();
                } else {
                    if (vs.get() != '{') {
                        throw std::runtime_error("Expected object inside tekken.json 'vocab'");
                    }
                    int32_t rank = -1;
                    bool has_bytes = false;
                    vs.skip_ws();
                    if (vs.peek() != '}') {
                        for (;;) {
                            vs.skip_ws();
                            vs.parse_string_into(field_name);
                            vs.skip_ws();
                            if (vs.get() != ':') {
                                throw std::runtime_error("Expected ':' in tekken.json vocab entry");
                            }
                            vs.skip_ws();
                            if (field_name == "rank") {
                                rank = static_cast<int32_t>(vs.parse_int64());
                            } else if (field_name == "token_bytes") {
                                vs.parse_string_into(b64_buf);
                                has_bytes = true;
                            } else {
                                // Skip token_str (and any extra fields) with zero allocations
                                (void)vs.skip_value();
                            }
                            vs.skip_ws();
                            const char c = vs.get();
                            if (c == '}') break;
                            if (c != ',') {
                                throw std::runtime_error("Expected ',' or '}' in tekken.json vocab entry");
                            }
                        }
                    }

                    if (rank != loaded_vocab || !has_bytes) {
                        throw std::runtime_error(
                            "Invalid tekken.json vocab entry at index " + std::to_string(loaded_vocab) +
                            " (rank=" + std::to_string(rank) + ")");
                    }
                    decode_base64_tekken(b64_buf, decoded_bytes);
                    if (rank < 256 && (decoded_bytes.size() != 1u || decoded_bytes[0] != static_cast<uint8_t>(rank))) {
                        throw std::runtime_error(
                            "Tekken base byte token mismatch at rank " + std::to_string(rank));
                    }

                    if (byte_pool_.size() > std::numeric_limits<uint32_t>::max() - decoded_bytes.size()) {
                        throw std::runtime_error("TekkenTokenizer byte pool exceeds 4 GiB limit");
                    }
                    const uint32_t off = static_cast<uint32_t>(byte_pool_.size());
                    const uint32_t len = static_cast<uint32_t>(decoded_bytes.size());
                    byte_pool_.insert(byte_pool_.end(), decoded_bytes.begin(), decoded_bytes.end());
                    const int32_t full_id = rank + num_special_tokens_;
                    id_to_slice_[static_cast<size_t>(full_id)] = ByteSlice{off, len};
                    insert_rank(
                        std::string_view(reinterpret_cast<const char*>(byte_pool_.data() + off), len),
                        rank);
                    ++loaded_vocab;
                }

                vs.skip_ws();
                const char sep = vs.get();
                if (sep == ']') break;
                if (sep != ',') {
                    throw std::runtime_error("Expected ',' or ']' in tekken.json 'vocab' array");
                }
            }
        }

        if (loaded_vocab < inner_vocab_size) {
            throw std::runtime_error(
                "tekken.json 'vocab' has fewer entries (" + std::to_string(loaded_vocab) +
                ") than required inner_vocab_size (" + std::to_string(inner_vocab_size) + ")");
        }

        // Phase 7: Resolve named special token IDs
        unk_id_ = find_special("<unk>");
        bos_id_ = find_special("<s>");
        eos_id_ = find_special("</s>");
        pad_id_ = find_special("<pad>");
        inst_open_id_ = find_special("[INST]");
        inst_close_id_ = find_special("[/INST]");
        available_tools_open_id_ = find_special("[AVAILABLE_TOOLS]");
        available_tools_close_id_ = find_special("[/AVAILABLE_TOOLS]");
        tool_results_open_id_ = find_special("[TOOL_RESULTS]");
        tool_results_close_id_ = find_special("[/TOOL_RESULTS]");
        tool_calls_id_ = find_special("[TOOL_CALLS]");
        img_id_ = find_special("[IMG]");
        img_break_id_ = find_special("[IMG_BREAK]");
        img_end_id_ = find_special("[IMG_END]");
        prefix_id_ = find_special("[PREFIX]");
        middle_id_ = find_special("[MIDDLE]");
        suffix_id_ = find_special("[SUFFIX]");
        system_prompt_open_id_ = find_special("[SYSTEM_PROMPT]");
        system_prompt_close_id_ = find_special("[/SYSTEM_PROMPT]");
        tool_content_id_ = find_special("[TOOL_CONTENT]");
        args_id_ = find_special("[ARGS]");
        call_id_token_ = find_special("[CALL_ID]");
        think_open_id_ = find_special("[THINK]");
        think_close_id_ = find_special("[/THINK]");
        model_settings_open_id_ = find_special("[MODEL_SETTINGS]");
        model_settings_close_id_ = find_special("[/MODEL_SETTINGS]");

        if (eos_id_ >= 0) {
            eos_ids_.push_back(eos_id_);
        }
    } catch (...) {
        clear_state();
        throw;
    }

    const auto t1 = std::chrono::steady_clock::now();
    last_load_ms_ = std::chrono::duration<double, std::milli>(t1 - t0).count();
}

int32_t TekkenTokenizer::find_special(std::string_view s) const noexcept {
    auto it = special_map_.find(std::string(s));
    return (it == special_map_.end()) ? -1 : it->second;
}

bool TekkenTokenizer::is_control(int32_t id) const noexcept {
    if (id < 0 || static_cast<size_t>(id) >= id_is_control_.size()) return false;
    return id_is_control_[static_cast<size_t>(id)] != 0u;
}

std::string_view TekkenTokenizer::token_bytes(int32_t id) const noexcept {
    if (id < 0 || static_cast<size_t>(id) >= id_to_slice_.size()) return {};
    const auto& sl = id_to_slice_[static_cast<size_t>(id)];
    if (sl.length == 0 ||
        static_cast<size_t>(sl.offset) + static_cast<size_t>(sl.length) > byte_pool_.size()) {
        return {};
    }
    return std::string_view(reinterpret_cast<const char*>(byte_pool_.data() + sl.offset), sl.length);
}

void TekkenTokenizer::bpe_encode_piece(std::string_view piece, std::vector<int32_t>& out) const {
    const size_t n = piece.size();
    if (n == 0) return;

    // Fast path: whole piece already in vocab (matches Rust tiktoken encode_ordinary).
    if (const int32_t r = lookup_rank(piece); r >= 0) {
        out.push_back(r + num_special_tokens_);
        return;
    }
    if (n == 1) {
        const int32_t r = lookup_rank(piece);
        if (r < 0) throw std::runtime_error("Single byte missing from Tekken BPE vocab");
        out.push_back(r + num_special_tokens_);
        return;
    }

    constexpr int32_t kInf = std::numeric_limits<int32_t>::max();

    // Fast zero-allocation stack path for typical pieces (n <= 64 bytes)
    if (n <= 64) {
        uint8_t starts[65];
        int32_t pair_rank[64];
        size_t count = n;
        for (size_t i = 0; i <= n; ++i) starts[i] = static_cast<uint8_t>(i);
        for (size_t i = 0; i + 1 < n; ++i) {
            const int32_t r = lookup_rank(piece.substr(i, 2));
            pair_rank[i] = (r >= 0) ? r : kInf;
        }
        pair_rank[n - 1] = kInf;

        while (count > 1) {
            int32_t best_r = kInf;
            size_t best_i = 0;
            for (size_t i = 0; i + 1 < count; ++i) {
                if (pair_rank[i] < best_r) {
                    best_r = pair_rank[i];
                    best_i = i;
                }
            }
            if (best_r == kInf) break;

            for (size_t j = best_i + 1; j < count; ++j) {
                starts[j] = starts[j + 1];
                pair_rank[j] = pair_rank[j + 1];
            }
            --count;

            if (best_i > 0) {
                const int32_t r = lookup_rank(
                    piece.substr(starts[best_i - 1], starts[best_i + 1] - starts[best_i - 1]));
                pair_rank[best_i - 1] = (r >= 0) ? r : kInf;
            }
            if (best_i + 1 < count) {
                const int32_t r = lookup_rank(
                    piece.substr(starts[best_i], starts[best_i + 2] - starts[best_i]));
                pair_rank[best_i] = (r >= 0) ? r : kInf;
            } else {
                pair_rank[best_i] = kInf;
            }
        }

        for (size_t i = 0; i < count; ++i) {
            const int32_t r = lookup_rank(piece.substr(starts[i], starts[i + 1] - starts[i]));
            if (r < 0) throw std::runtime_error("Token piece missing from Tekken BPE vocab");
            out.push_back(r + num_special_tokens_);
        }
        return;
    }

    // O(L log L) min-heap + doubly-linked list for arbitrarily long pieces (> 64 bytes)
    struct Node {
        uint32_t start;
        uint32_t end;
        int32_t prev;
        int32_t next;
        bool alive;
    };
    std::vector<Node> nodes(n);
    for (size_t i = 0; i < n; ++i) {
        nodes[i] = Node{
            static_cast<uint32_t>(i),
            static_cast<uint32_t>(i + 1),
            static_cast<int32_t>(i) - 1,
            (i + 1 < n) ? static_cast<int32_t>(i + 1) : -1,
            true
        };
    }

    struct HeapEntry {
        int32_t rank;
        int32_t left;
        uint32_t expected_end;
        bool operator>(const HeapEntry& o) const noexcept {
            if (rank != o.rank) return rank > o.rank;
            return left > o.left;
        }
    };
    std::priority_queue<HeapEntry, std::vector<HeapEntry>, std::greater<HeapEntry>> pq;

    auto push_pair = [&](int32_t left) {
        const int32_t right = nodes[static_cast<size_t>(left)].next;
        if (right < 0) return;
        const std::string_view sub = piece.substr(
            nodes[static_cast<size_t>(left)].start,
            nodes[static_cast<size_t>(right)].end - nodes[static_cast<size_t>(left)].start);
        const int32_t r = lookup_rank(sub);
        if (r >= 0) {
            pq.push(HeapEntry{r, left, nodes[static_cast<size_t>(right)].end});
        }
    };

    for (size_t i = 0; i + 1 < n; ++i) {
        push_pair(static_cast<int32_t>(i));
    }

    while (!pq.empty()) {
        const HeapEntry top = pq.top();
        pq.pop();
        auto& ln = nodes[static_cast<size_t>(top.left)];
        if (!ln.alive || ln.next < 0) continue;
        auto& rn = nodes[static_cast<size_t>(ln.next)];
        if (!rn.alive || rn.end != top.expected_end) continue;

        ln.end = rn.end;
        ln.next = rn.next;
        rn.alive = false;
        if (ln.next >= 0) {
            nodes[static_cast<size_t>(ln.next)].prev = top.left;
        }
        if (ln.prev >= 0) push_pair(ln.prev);
        if (ln.next >= 0) push_pair(top.left);
    }

    for (int32_t cur = 0; cur >= 0; cur = nodes[static_cast<size_t>(cur)].next) {
        const auto& nd = nodes[static_cast<size_t>(cur)];
        const int32_t r = lookup_rank(piece.substr(nd.start, nd.end - nd.start));
        if (r < 0) throw std::runtime_error("Token piece missing from Tekken BPE vocab");
        out.push_back(r + num_special_tokens_);
    }
}

void TekkenTokenizer::encode_ordinary(std::string_view text, std::vector<int32_t>& out) const {
    const size_t n = text.size();
    size_t pos = 0;
    std::vector<size_t> num_offsets;

    while (pos < n) {
        size_t p1 = pos;
        const uint32_t cp0 = decode_utf8(text, pos, p1);

        // Number branch:
        // Branches 1 & 2 (P? A* B+ | P? A+ B*) CANNOT match starting on \p{N},
        // because P, A, and B all exclude \p{N}.
        if (unicode_v16::is_number(cp0)) {
            if (!right_aligned_3digit_numbers_) {
                bpe_encode_piece(text.substr(pos, p1 - pos), out);
                pos = p1;
                continue;
            }
            // Exact O(K) right-aligned 3-digit chunking:
            //   \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))
            // e.g. "12345" -> "12", "345"; "123456" -> "123", "456"; "1234" -> "1", "234".
            num_offsets.clear();
            num_offsets.push_back(pos);
            num_offsets.push_back(p1);
            size_t cur = p1;
            while (cur < n) {
                size_t nxt = cur;
                const uint32_t cp = decode_utf8(text, cur, nxt);
                if (!unicode_v16::is_number(cp)) break;
                num_offsets.push_back(nxt);
                cur = nxt;
            }
            const size_t num_digits = num_offsets.size() - 1u;
            size_t first_chunk = num_digits % 3u;
            if (first_chunk == 0u) first_chunk = 3u;
            bpe_encode_piece(text.substr(num_offsets[0], num_offsets[first_chunk] - num_offsets[0]), out);
            for (size_t d = first_chunk; d < num_digits; d += 3u) {
                bpe_encode_piece(text.substr(num_offsets[d], num_offsets[d + 3u] - num_offsets[d]), out);
            }
            pos = cur;
            continue;
        }

        const size_t end = next_tekken_non_number_piece_end(text, pos, cp0, p1);
        bpe_encode_piece(text.substr(pos, end - pos), out);
        pos = end;
    }
}

std::vector<int32_t> TekkenTokenizer::encode(
    std::string_view text,
    bool add_bos,
    bool add_eos,
    bool parse_special
) const {
    if (hash_table_.empty()) {
        throw std::runtime_error("TekkenTokenizer::encode called before load()");
    }
    std::vector<int32_t> out;
    out.reserve(text.size() / 3u + 8u);

    if (add_bos) {
        if (bos_id_ < 0) throw std::runtime_error("TekkenTokenizer has no BOS token <s>");
        out.push_back(bos_id_);
    }

    if (!text.empty()) {
        if (!parse_special) {
            encode_ordinary(text, out);
        } else {
            size_t pos = 0;
            size_t seg_start = 0;
            const size_t n = text.size();
            while (pos < n) {
                const unsigned char c = static_cast<unsigned char>(text[pos]);
                if ((special_lead_bitmap_[c >> 6] & (1ull << (c & 63))) != 0ull) {
                    int32_t matched_id = -1;
                    size_t matched_len = 0;
                    for (const auto& [stext, sid] : specials_by_lead_[c]) {
                        if (pos + stext.size() <= n &&
                            std::memcmp(text.data() + pos, stext.data(), stext.size()) == 0) {
                            matched_id = sid;
                            matched_len = stext.size();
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
        }
    }

    if (add_eos) {
        if (eos_id_ < 0) throw std::runtime_error("TekkenTokenizer has no EOS token </s>");
        out.push_back(eos_id_);
    }
    return out;
}

std::string TekkenTokenizer::decode(const std::vector<int32_t>& ids, bool skip_special_tokens) const {
    TekkenStreamDecoder dec(*this, skip_special_tokens);
    std::string out = dec.push_batch(ids);
    out += dec.flush();
    return out;
}

std::string TekkenTokenizer::decode_raw_bytes(const std::vector<int32_t>& ids, bool skip_special_tokens) const {
    std::string out;
    out.reserve(ids.size() * 4u);
    for (int32_t id : ids) {
        if (id < 0 || id >= vocab_size_) continue;
        if (skip_special_tokens && is_special(id)) continue;
        std::string_view sv = token_bytes(id);
        out.append(sv.data(), sv.size());
    }
    return out;
}

} // namespace hm
