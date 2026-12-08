#include "hm/tokenizer.hpp"
#include "hm/json.hpp"
#include "unicode_tables.hpp"

#include <algorithm>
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
    // Fast FNV-1a + avalanche finalizer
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

void decode_base64(std::string_view b64, std::vector<uint8_t>& out) {
    out.clear();
    uint32_t acc = 0;
    int bits = 0;
    for (unsigned char c : b64) {
        if (c == '=') break;
        int8_t v = b64_val(c);
        if (v < 0) throw std::runtime_error("Invalid base64 char in tiktoken.model");
        acc = (acc << 6) | static_cast<uint32_t>(v);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<uint8_t>((acc >> bits) & 0xFFu));
        }
    }
}

// Decode one UTF-8 codepoint starting at `pos`; advances `next_pos`.
// Validates continuation bytes, rejects overlong encodings, UTF-16 surrogates,
// and codepoints > U+10FFFF; invalid sequences consume 1 byte and return U+FFFD.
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

inline char ascii_lower(char c) noexcept {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
}

// Exact O(1)-amortized scanner implementing Qwen4's tiktoken pat_str:
//   (?i:'s|'t|'re|'ve|'m|'ll|'d)
//   |[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
//   |\p{N}
//   | ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
//   |\s*[\r\n]+
//   |\s+(?!\S)
//   |\s+
size_t next_qwen4_piece_end(std::string_view s, size_t pos) noexcept {
    const size_t n = s.size();
    if (pos >= n) return n;

    // Branch 1: (?i:'s|'t|'re|'ve|'m|'ll|'d)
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
    const bool m0 = unicode::is_mark(cp0);
    const bool n0 = unicode::is_number(cp0);

    // Branch 2: [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
    if (l0 || m0) {
        size_t cur = p1;
        while (cur < n) {
            size_t nxt = cur;
            uint32_t cp = decode_utf8(s, cur, nxt);
            if (!unicode::is_letter(cp) && !unicode::is_mark(cp)) break;
            cur = nxt;
        }
        return cur;
    }
    if (cp0 != '\r' && cp0 != '\n' && !n0 && p1 < n) {
        size_t p2 = p1;
        const uint32_t cp1 = decode_utf8(s, p1, p2);
        if (unicode::is_letter(cp1) || unicode::is_mark(cp1)) {
            size_t cur = p2;
            while (cur < n) {
                size_t nxt = cur;
                uint32_t cp = decode_utf8(s, cur, nxt);
                if (!unicode::is_letter(cp) && !unicode::is_mark(cp)) break;
                cur = nxt;
            }
            return cur;
        }
    }

    // Branch 3: \p{N} (single Unicode number codepoint)
    if (n0) {
        return p1;
    }

    // Branch 4:  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
    {
        size_t cur = pos;
        if (s[cur] == ' ') ++cur;
        if (cur < n) {
            size_t nxt = cur;
            uint32_t cp = decode_utf8(s, cur, nxt);
            auto is_punct_or_sym = [](uint32_t c) noexcept {
                return !unicode::is_whitespace(c) && !unicode::is_letter(c) &&
                       !unicode::is_mark(c) && !unicode::is_number(c);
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

    // Branches 5, 6, 7: whitespace runs (\s*[\r\n]+ | \s+(?!\S) | \s+)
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
        // Branch 5: \s*[\r\n]+
        if (last_nl_end > 0) {
            return last_nl_end;
        }
        // Branch 6: \s+(?!\S)
        if (cur == n) {
            return n; // EOF -> no following \S
        }
        if (ws_count >= 2) {
            return prev_ws_end; // leave final whitespace char for next token
        }
        // Branch 7: \s+
        return cur;
    }

    // Unreachable for valid UTF-8, safety fallback advances 1 codepoint
    return p1;
}

} // namespace

void Qwen4Tokenizer::insert_rank(std::string_view bytes, int32_t rank) {
    if (hash_table_.empty() || rank < 0) {
        throw std::runtime_error("Qwen4Tokenizer::insert_rank invalid table state or negative rank");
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
    throw std::runtime_error("Qwen4Tokenizer hash table capacity exceeded");
}

int32_t Qwen4Tokenizer::lookup_rank(std::string_view bytes) const noexcept {
    if (hash_table_.empty()) return -1;
    const uint64_t h = hash_bytes(bytes);
    uint32_t idx = static_cast<uint32_t>(h) & hash_mask_;
    const size_t cap = hash_table_.size();
    for (size_t probes = 0; probes < cap; ++probes) {
        const auto& slot = hash_table_[idx];
        if (slot.rank < 0) return -1;
        if (slot.hash == h) {
            const auto& sl = id_to_slice_[static_cast<size_t>(slot.rank)];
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

void Qwen4Tokenizer::load(const std::filesystem::path& model_dir) {
    const auto t0 = std::chrono::steady_clock::now();

    const auto vocab_path = model_dir / "tiktoken.model";
    std::ifstream ifs(vocab_path, std::ios::binary);
    if (!ifs) {
        throw std::runtime_error("Cannot open tiktoken.model at: " + vocab_path.string());
    }
    std::string content((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());

    byte_pool_.clear();
    byte_pool_.reserve(4 * 1024 * 1024);
    id_to_slice_.clear();
    id_to_slice_.reserve(kExpectedVocabSize);

    // 1M-slot open-addressing hash table (load factor ~0.24 for 248k tokens -> ~1.15 probes).
    // Dynamically doubles if load factor would exceed 0.50 so open-addressing never saturates.
    constexpr uint32_t kInitialTableSize = 1u << 20;
    constexpr uint32_t kMaxTableSize = 1u << 25;     // Up to 16M tokens at <= 0.50 load factor
    constexpr int32_t kMaxSupportedRank = (1 << 24) - kNumReservedSpecial - 1;
    hash_table_.assign(kInitialTableSize, HashSlot{0, -1});
    hash_mask_ = kInitialTableSize - 1u;

    auto grow_hash_table = [&]() {
        const size_t old_size = hash_table_.size();
        if (old_size >= kMaxTableSize) {
            throw std::runtime_error("tiktoken.model exceeds maximum supported vocabulary size");
        }
        const uint32_t new_size = static_cast<uint32_t>(old_size * 2u);
        const uint32_t new_mask = new_size - 1u;
        std::vector<HashSlot> next_table(new_size, HashSlot{0, -1});
        for (const auto& slot : hash_table_) {
            if (slot.rank < 0) continue;
            uint32_t idx = static_cast<uint32_t>(slot.hash) & new_mask;
            while (next_table[idx].rank >= 0) {
                idx = (idx + 1u) & new_mask;
            }
            next_table[idx] = slot;
        }
        hash_table_ = std::move(next_table);
        hash_mask_ = new_mask;
    };

    try {
        std::vector<uint8_t> tmp_bytes;
        tmp_bytes.reserve(64);
        size_t pos = 0;
        const size_t len = content.size();
        int32_t max_rank = -1;
        size_t hash_entries = 0;

        while (pos < len) {
            size_t eol = content.find('\n', pos);
            if (eol == std::string::npos) eol = len;
            size_t line_end = eol;
            if (line_end > pos && content[line_end - 1] == '\r') --line_end;
            if (line_end > pos) {
                std::string_view line(content.data() + pos, line_end - pos);
                size_t sp = line.find(' ');
                if (sp == std::string_view::npos) {
                    throw std::runtime_error("Malformed line in tiktoken.model");
                }
                std::string_view b64 = line.substr(0, sp);
                const std::string rank_str(line.substr(sp + 1));
                size_t parsed = 0;
                const long long rank_ll = std::stoll(rank_str, &parsed);
                if (parsed != rank_str.size() || rank_ll < 0 || rank_ll > kMaxSupportedRank) {
                    throw std::runtime_error("Out-of-range or invalid rank in tiktoken.model: " + rank_str);
                }
                const int32_t rank = static_cast<int32_t>(rank_ll);
                decode_base64(b64, tmp_bytes);

                if (tmp_bytes.size() > std::numeric_limits<uint32_t>::max() ||
                    byte_pool_.size() > std::numeric_limits<uint32_t>::max() - tmp_bytes.size()) {
                    throw std::runtime_error("tiktoken.model byte pool exceeds 4 GiB limit");
                }

                if (static_cast<size_t>(rank) >= id_to_slice_.size()) {
                    id_to_slice_.resize(static_cast<size_t>(rank) + 1);
                }
                const uint32_t off = static_cast<uint32_t>(byte_pool_.size());
                const uint32_t blen = static_cast<uint32_t>(tmp_bytes.size());
                byte_pool_.insert(byte_pool_.end(), tmp_bytes.begin(), tmp_bytes.end());
                id_to_slice_[static_cast<size_t>(rank)] = ByteSlice{off, blen};

                if ((hash_entries + 1u) * 2u > hash_table_.size()) {
                    grow_hash_table();
                }
                insert_rank(std::string_view(reinterpret_cast<const char*>(byte_pool_.data() + off), blen), rank);
                ++hash_entries;
                if (rank > max_rank) max_rank = rank;
            }
            pos = eol + 1;
        }

        if (max_rank < 0) {
            throw std::runtime_error("tiktoken.model contains no valid tokens");
        }

        num_base_tokens_ = max_rank + 1;
        const int32_t final_vocab = num_base_tokens_ + kNumReservedSpecial;
        id_to_slice_.resize(static_cast<size_t>(final_vocab));

        // Parse known special tokens from tokenizer_config.json
        std::unordered_map<int32_t, std::string> known_specials;
        const auto cfg_path = model_dir / "tokenizer_config.json";
        if (std::filesystem::exists(cfg_path)) {
            std::ifstream cfs(cfg_path);
            std::ostringstream oss;
            oss << cfs.rdbuf();
            JsonValue cfg = JsonValue::parse(oss.str());
            if (const auto* atd = cfg.find("added_tokens_decoder"); atd && atd->is_object()) {
                for (const auto& [id_str, val] : atd->as_object()) {
                    size_t parsed = 0;
                    const long long tid_ll = std::stoll(id_str, &parsed);
                    if (parsed != id_str.size() || tid_ll < 0 || tid_ll >= final_vocab) continue;
                    const int32_t tid = static_cast<int32_t>(tid_ll);
                    if (const auto* c = val.find("content"); c && c->is_string()) {
                        known_specials[tid] = c->as_string();
                    }
                }
            }
        }

        special_map_.clear();
        std::memset(special_lead_bitmap_, 0, sizeof(special_lead_bitmap_));
        for (auto& v : specials_by_lead_) v.clear();

        for (int32_t tid = num_base_tokens_; tid < final_vocab; ++tid) {
            std::string text;
            auto it = known_specials.find(tid);
            if (it != known_specials.end()) {
                text = it->second;
            } else {
                text = "<|reserved_token_" + std::to_string(tid) + "|>";
            }
            if (text.size() > std::numeric_limits<uint32_t>::max() ||
                byte_pool_.size() > std::numeric_limits<uint32_t>::max() - text.size()) {
                throw std::runtime_error("Tokenizer byte pool exceeds 4 GiB limit");
            }
            const uint32_t off = static_cast<uint32_t>(byte_pool_.size());
            const uint32_t blen = static_cast<uint32_t>(text.size());
            byte_pool_.insert(byte_pool_.end(), text.begin(), text.end());
            id_to_slice_[static_cast<size_t>(tid)] = ByteSlice{off, blen};

            special_map_[text] = tid;
            if (!text.empty()) {
                unsigned char lead = static_cast<unsigned char>(text[0]);
                special_lead_bitmap_[lead >> 6] |= (1ull << (lead & 63));
                specials_by_lead_[lead].emplace_back(std::move(text), tid);
            }
        }

        // Sort special tokens per leading byte longest-first for greedy prefix match
        for (auto& vec : specials_by_lead_) {
            std::sort(vec.begin(), vec.end(), [](const auto& a, const auto& b) {
                return a.first.size() > b.first.size();
            });
        }

        if (int32_t id = find_special("<|im_end|>"); id >= 0) { eos_id_ = id; im_end_id_ = id; }
        if (int32_t id = find_special("<|im_start|>"); id >= 0) im_start_id_ = id;
        if (int32_t id = find_special("<|endoftext|>"); id >= 0) pad_id_ = id;
    } catch (...) {
        byte_pool_.clear();
        id_to_slice_.clear();
        hash_table_.clear();
        hash_mask_ = 0;
        special_map_.clear();
        std::memset(special_lead_bitmap_, 0, sizeof(special_lead_bitmap_));
        for (auto& v : specials_by_lead_) v.clear();
        num_base_tokens_ = 0;
        throw;
    }

    const auto t1 = std::chrono::steady_clock::now();
    last_load_ms_ = std::chrono::duration<double, std::milli>(t1 - t0).count();
}

int32_t Qwen4Tokenizer::find_special(std::string_view s) const noexcept {
    auto it = special_map_.find(std::string(s));
    return (it == special_map_.end()) ? -1 : it->second;
}

std::string_view Qwen4Tokenizer::token_bytes(int32_t id) const noexcept {
    if (id < 0 || static_cast<size_t>(id) >= id_to_slice_.size()) return {};
    const auto& sl = id_to_slice_[static_cast<size_t>(id)];
    if (sl.length == 0 ||
        static_cast<size_t>(sl.offset) + static_cast<size_t>(sl.length) > byte_pool_.size()) {
        return {};
    }
    return std::string_view(reinterpret_cast<const char*>(byte_pool_.data() + sl.offset), sl.length);
}

void Qwen4Tokenizer::bpe_encode_piece(std::string_view piece, std::vector<int32_t>& out) const {
    const size_t n = piece.size();
    if (n == 0) return;

    // Fast path: whole piece already in vocab (~85%+ of ordinary tokens)
    if (int32_t r = lookup_rank(piece); r >= 0) {
        out.push_back(r);
        return;
    }
    if (n == 1) {
        int32_t r = lookup_rank(piece);
        if (r < 0) throw std::runtime_error("Single byte missing from BPE vocab");
        out.push_back(r);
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
            int32_t r = lookup_rank(piece.substr(i, 2));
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

            // Merge part[best_i] and part[best_i + 1]
            for (size_t j = best_i + 1; j < count; ++j) {
                starts[j] = starts[j + 1];
                pair_rank[j] = pair_rank[j + 1];
            }
            --count;

            if (best_i > 0) {
                int32_t r = lookup_rank(piece.substr(starts[best_i - 1], starts[best_i + 1] - starts[best_i - 1]));
                pair_rank[best_i - 1] = (r >= 0) ? r : kInf;
            }
            if (best_i + 1 < count) {
                int32_t r = lookup_rank(piece.substr(starts[best_i], starts[best_i + 2] - starts[best_i]));
                pair_rank[best_i] = (r >= 0) ? r : kInf;
            } else {
                pair_rank[best_i] = kInf;
            }
        }

        for (size_t i = 0; i < count; ++i) {
            int32_t r = lookup_rank(piece.substr(starts[i], starts[i + 1] - starts[i]));
            if (r < 0) throw std::runtime_error("Token piece missing from BPE vocab");
            out.push_back(r);
        }
        return;
    }

    // O(L log L) min-heap + doubly-linked list for arbitrarily long pieces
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
        uint32_t expected_end; // Validates node wasn't already merged
        bool operator>(const HeapEntry& o) const noexcept {
            if (rank != o.rank) return rank > o.rank;
            return left > o.left;
        }
    };
    std::priority_queue<HeapEntry, std::vector<HeapEntry>, std::greater<HeapEntry>> pq;

    auto push_pair = [&](int32_t left) {
        int32_t right = nodes[static_cast<size_t>(left)].next;
        if (right < 0) return;
        std::string_view sub = piece.substr(nodes[static_cast<size_t>(left)].start,
                                            nodes[static_cast<size_t>(right)].end - nodes[static_cast<size_t>(left)].start);
        int32_t r = lookup_rank(sub);
        if (r >= 0) {
            pq.push(HeapEntry{r, left, nodes[static_cast<size_t>(right)].end});
        }
    };

    for (size_t i = 0; i + 1 < n; ++i) {
        push_pair(static_cast<int32_t>(i));
    }

    while (!pq.empty()) {
        HeapEntry top = pq.top();
        pq.pop();
        auto& ln = nodes[static_cast<size_t>(top.left)];
        if (!ln.alive || ln.next < 0) continue;
        auto& rn = nodes[static_cast<size_t>(ln.next)];
        if (!rn.alive || rn.end != top.expected_end) continue;

        // Merge rn into ln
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
        int32_t r = lookup_rank(piece.substr(nd.start, nd.end - nd.start));
        if (r < 0) throw std::runtime_error("Token piece missing from BPE vocab");
        out.push_back(r);
    }
}

void Qwen4Tokenizer::encode_ordinary(std::string_view text, std::vector<int32_t>& out) const {
    size_t pos = 0;
    const size_t n = text.size();
    while (pos < n) {
        size_t end = next_qwen4_piece_end(text, pos);
        bpe_encode_piece(text.substr(pos, end - pos), out);
        pos = end;
    }
}

std::vector<int32_t> Qwen4Tokenizer::encode(std::string_view text, bool allow_special) const {
    if (hash_table_.empty()) {
        throw std::runtime_error("Qwen4Tokenizer::encode called before load()");
    }
    std::vector<int32_t> out;
    out.reserve(text.size() / 3 + 8);
    if (!allow_special) {
        encode_ordinary(text, out);
        return out;
    }

    size_t pos = 0;
    size_t seg_start = 0;
    const size_t n = text.size();
    while (pos < n) {
        unsigned char c = static_cast<unsigned char>(text[pos]);
        if (special_lead_bitmap_[c >> 6] & (1ull << (c & 63))) {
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
    if (n > seg_start) {
        encode_ordinary(text.substr(seg_start, n - seg_start), out);
    }
    return out;
}

std::string Qwen4Tokenizer::decode(const std::vector<int32_t>& ids, bool skip_special) const {
    std::string out;
    out.reserve(ids.size() * 4);
    for (int32_t id : ids) {
        if (skip_special && is_special(id)) continue;
        std::string_view piece = token_bytes(id);
        if (!piece.empty()) {
            out.append(piece.data(), piece.size());
        }
    }
    return out;
}

namespace {

inline bool is_polish_diacritic(uint32_t cp) noexcept {
    switch (cp) {
        case 0x0104: case 0x0105: // Ą ą
        case 0x0106: case 0x0107: // Ć ć
        case 0x0118: case 0x0119: // Ę ę
        case 0x0141: case 0x0142: // Ł ł
        case 0x0143: case 0x0144: // Ń ń
        case 0x00D3: case 0x00F3: // Ó ó
        case 0x015A: case 0x015B: // Ś ś
        case 0x0179: case 0x017A: // Ź ź
        case 0x017B: case 0x017C: // Ż ż
            return true;
        default:
            return false;
    }
}

inline bool is_common_typographic_cp(uint32_t cp) noexcept {
    if (cp >= 0x2000u && cp <= 0x206Fu) return true; // General Punctuation (— – ’ “ ” … •)
    if (cp >= 0x20A0u && cp <= 0x20CFu) return true; // Currency (€ etc.)
    if (cp >= 0x2190u && cp <= 0x22FFu) return true; // Arrows & Math operators (→ ≤ ≥ ≠ ≈)
    switch (cp) {
        case 0x00A3: case 0x00A5: case 0x00A7: case 0x00A9:
        case 0x00AB: case 0x00AE: case 0x00B0: case 0x00B1:
        case 0x00B6: case 0x00B7: case 0x00BB: case 0x00D7: case 0x00F7:
            return true;
        default:
            return false;
    }
}

// Strict UTF-8 decoder for a byte sequence; returns false on any invalid/incomplete sequence.
inline bool decode_utf8_strict(std::string_view s, std::vector<uint32_t>& out_cps) {
    out_cps.clear();
    const size_t n = s.size();
    size_t i = 0;
    while (i < n) {
        const uint8_t b0 = static_cast<uint8_t>(s[i]);
        if (b0 < 0x80u) {
            out_cps.push_back(b0);
            ++i;
        } else if ((b0 & 0xE0u) == 0xC0u) {
            if (i + 1u >= n) return false;
            const uint8_t b1 = static_cast<uint8_t>(s[i + 1u]);
            if ((b1 & 0xC0u) != 0x80u) return false;
            const uint32_t cp = ((uint32_t(b0 & 0x1Fu) << 6u) | uint32_t(b1 & 0x3Fu));
            if (cp < 0x80u) return false;
            out_cps.push_back(cp);
            i += 2u;
        } else if ((b0 & 0xF0u) == 0xE0u) {
            if (i + 2u >= n) return false;
            const uint8_t b1 = static_cast<uint8_t>(s[i + 1u]);
            const uint8_t b2 = static_cast<uint8_t>(s[i + 2u]);
            if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u) return false;
            const uint32_t cp = (uint32_t(b0 & 0x0Fu) << 12u) |
                                (uint32_t(b1 & 0x3Fu) << 6u) |
                                uint32_t(b2 & 0x3Fu);
            if (cp < 0x800u || (cp >= 0xD800u && cp <= 0xDFFFu)) return false;
            out_cps.push_back(cp);
            i += 3u;
        } else if ((b0 & 0xF8u) == 0xF0u) {
            if (i + 3u >= n) return false;
            const uint8_t b1 = static_cast<uint8_t>(s[i + 1u]);
            const uint8_t b2 = static_cast<uint8_t>(s[i + 2u]);
            const uint8_t b3 = static_cast<uint8_t>(s[i + 3u]);
            if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u || (b3 & 0xC0u) != 0x80u) return false;
            const uint32_t cp = (uint32_t(b0 & 0x07u) << 18u) |
                                (uint32_t(b1 & 0x3Fu) << 12u) |
                                (uint32_t(b2 & 0x3Fu) << 6u) |
                                uint32_t(b3 & 0x3Fu);
            if (cp < 0x10000u || cp > 0x10FFFFu) return false;
            out_cps.push_back(cp);
            i += 4u;
        } else {
            return false;
        }
    }
    return true;
}

} // namespace

std::vector<int32_t> build_qwen4_vocab_shortlist(
    const Qwen4Tokenizer& tokenizer,
    uint32_t target_size,
    uint32_t priority_prefix_size
) {
    const int32_t vocab = tokenizer.vocab_size();
    if (vocab <= 0 || target_size == 0u) return {};
    if (priority_prefix_size > 0u && priority_prefix_size < target_size &&
        target_size < static_cast<uint32_t>(vocab)) {
        std::vector<int32_t> prefix = build_qwen4_vocab_shortlist(tokenizer, priority_prefix_size, 0u);
        std::vector<int32_t> full = build_qwen4_vocab_shortlist(tokenizer, target_size, 0u);
        std::vector<uint8_t> in_prefix(static_cast<size_t>(vocab), 0u);
        for (int32_t id : prefix) {
            if (id >= 0 && id < vocab) in_prefix[static_cast<size_t>(id)] = 1u;
        }
        std::vector<int32_t> out;
        out.reserve(full.size());
        out.insert(out.end(), prefix.begin(), prefix.end());
        for (int32_t id : full) {
            if (id >= 0 && id < vocab && !in_prefix[static_cast<size_t>(id)]) {
                out.push_back(id);
            }
        }
        return out;
    }
    if (target_size >= static_cast<uint32_t>(vocab)) {
        std::vector<int32_t> all(static_cast<size_t>(vocab));
        for (int32_t i = 0; i < vocab; ++i) all[static_cast<size_t>(i)] = i;
        return all;
    }

    std::vector<int32_t> mandatory;
    std::vector<int32_t> ascii_ids;
    std::vector<int32_t> latin_ext_ids;
    std::vector<int32_t> other_ids;
    mandatory.reserve(4096u);
    ascii_ids.reserve(131072u);
    latin_ext_ids.reserve(16384u);

    std::vector<uint32_t> cps;
    cps.reserve(32u);

    for (int32_t id = 0; id < vocab; ++id) {
        if (tokenizer.is_special(id)) {
            mandatory.push_back(id);
            continue;
        }
        const std::string_view bytes = tokenizer.token_bytes(id);
        if (bytes.size() <= 1u) {
            mandatory.push_back(id);
            continue;
        }
        bool all_ascii = true;
        bool all_punct_ws = true;
        for (char ch : bytes) {
            const uint8_t ub = static_cast<uint8_t>(ch);
            if (ub >= 0x80u) {
                all_ascii = false;
                all_punct_ws = false;
                break;
            }
            const bool is_alnum =
                (ub >= '0' && ub <= '9') ||
                (ub >= 'A' && ub <= 'Z') ||
                (ub >= 'a' && ub <= 'z');
            if (is_alnum) {
                all_punct_ws = false;
            }
        }
        if (all_ascii) {
            // Preserve code fences (```), JSON braces/quotes, and indentation even in tight shortlists
            if (all_punct_ws && bytes.size() <= 8u) {
                mandatory.push_back(id);
            } else {
                ascii_ids.push_back(id);
            }
            continue;
        }
        if (!decode_utf8_strict(bytes, cps)) {
            mandatory.push_back(id);
            continue;
        }
        bool has_pl = false;
        bool has_typ = false;
        bool all_latin = true;
        for (uint32_t cp : cps) {
            if (is_polish_diacritic(cp)) has_pl = true;
            if (is_common_typographic_cp(cp)) has_typ = true;
            if (cp >= 0x0250u) all_latin = false;
        }
        if (has_pl || has_typ) {
            mandatory.push_back(id);
        } else if (all_latin) {
            latin_ext_ids.push_back(id);
        } else {
            other_ids.push_back(id);
        }
    }

    std::vector<int32_t> out;
    out.reserve(target_size);

    auto append_up_to = [&](const std::vector<int32_t>& src) {
        if (out.size() >= target_size) return;
        const size_t take = std::min<size_t>(src.size(), size_t(target_size) - out.size());
        out.insert(out.end(), src.begin(), src.begin() + static_cast<std::ptrdiff_t>(take));
    };

    append_up_to(mandatory);
    append_up_to(ascii_ids);
    append_up_to(latin_ext_ids);
    append_up_to(other_ids);

    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

} // namespace hm
