#include "hm/blake3.hpp"

#include <algorithm>
#include <bit>
#include <cstring>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define HM_BLAKE3_USE_NEON 1
#else
#define HM_BLAKE3_USE_NEON 0
#endif

namespace hm {
namespace {

inline constexpr uint32_t kIv[8] = {
    0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,
    0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u,
};

inline constexpr uint8_t kMsgSchedule[7][16] = {
    { 0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15},
    { 2,  6,  3, 10,  7,  0,  4, 13,  1, 11, 12,  5,  9, 14, 15,  8},
    { 3,  4, 10, 12, 13,  2,  7, 14,  6,  5,  9,  0, 11, 15,  8,  1},
    {10,  7, 12,  9, 14,  3, 13, 15,  4,  0, 11,  2,  5,  8,  1,  6},
    {12, 13,  9, 11, 15, 10, 14,  8,  7,  2,  5,  3,  0,  1,  6,  4},
    { 9, 14, 11,  5,  8, 12, 15,  1, 13,  3,  0, 10,  2,  6,  4,  7},
    {11, 15,  5,  0,  1,  9,  8,  6, 14, 10,  2, 12,  3,  4,  7, 13},
};

inline constexpr uint32_t kFlagChunkStart        = 1u << 0;
inline constexpr uint32_t kFlagChunkEnd          = 1u << 1;
inline constexpr uint32_t kFlagParent            = 1u << 2;
inline constexpr uint32_t kFlagRoot              = 1u << 3;
inline constexpr uint32_t kFlagKeyedHash         = 1u << 4;
inline constexpr uint32_t kFlagDeriveKeyContext  = 1u << 5;
inline constexpr uint32_t kFlagDeriveKeyMaterial = 1u << 6;

inline uint32_t load_u32_le(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

inline void store_u32_le(uint8_t* p, uint32_t v) noexcept {
    p[0] = static_cast<uint8_t>(v);
    p[1] = static_cast<uint8_t>(v >> 8);
    p[2] = static_cast<uint8_t>(v >> 16);
    p[3] = static_cast<uint8_t>(v >> 24);
}

inline void words_from_le_bytes(const uint8_t* bytes, uint32_t* words, size_t num_words) noexcept {
    for (size_t i = 0; i < num_words; ++i) {
        words[i] = load_u32_le(bytes + i * 4);
    }
}

inline void g_scalar(uint32_t s[16], size_t a, size_t b, size_t c, size_t d,
                     uint32_t mx, uint32_t my) noexcept {
    s[a] = s[a] + s[b] + mx;
    s[d] = std::rotr(s[d] ^ s[a], 16);
    s[c] = s[c] + s[d];
    s[b] = std::rotr(s[b] ^ s[c], 12);
    s[a] = s[a] + s[b] + my;
    s[d] = std::rotr(s[d] ^ s[a], 8);
    s[c] = s[c] + s[d];
    s[b] = std::rotr(s[b] ^ s[c], 7);
}

inline void round_scalar(uint32_t s[16], const uint32_t m[16], size_t r) noexcept {
    const uint8_t* p = kMsgSchedule[r];
    g_scalar(s, 0, 4,  8, 12, m[p[0]],  m[p[1]]);
    g_scalar(s, 1, 5,  9, 13, m[p[2]],  m[p[3]]);
    g_scalar(s, 2, 6, 10, 14, m[p[4]],  m[p[5]]);
    g_scalar(s, 3, 7, 11, 15, m[p[6]],  m[p[7]]);
    g_scalar(s, 0, 5, 10, 15, m[p[8]],  m[p[9]]);
    g_scalar(s, 1, 6, 11, 12, m[p[10]], m[p[11]]);
    g_scalar(s, 2, 7,  8, 13, m[p[12]], m[p[13]]);
    g_scalar(s, 3, 4,  9, 14, m[p[14]], m[p[15]]);
}

void compress_scalar(const uint32_t cv[8], const uint32_t block_words[16],
                     uint64_t counter, uint32_t block_len, uint32_t flags,
                     uint32_t out[16]) noexcept {
    uint32_t s[16] = {
        cv[0], cv[1], cv[2], cv[3],
        cv[4], cv[5], cv[6], cv[7],
        kIv[0], kIv[1], kIv[2], kIv[3],
        static_cast<uint32_t>(counter),
        static_cast<uint32_t>(counter >> 32),
        block_len,
        flags,
    };

    round_scalar(s, block_words, 0);
    round_scalar(s, block_words, 1);
    round_scalar(s, block_words, 2);
    round_scalar(s, block_words, 3);
    round_scalar(s, block_words, 4);
    round_scalar(s, block_words, 5);
    round_scalar(s, block_words, 6);

    for (int i = 0; i < 8; ++i) {
        s[i] ^= s[i + 8];
        s[i + 8] ^= cv[i];
    }
    std::memcpy(out, s, sizeof(s));
}

#if HM_BLAKE3_USE_NEON
inline uint32x4_t rotr16_v(uint32x4_t v) noexcept {
    return vreinterpretq_u32_u16(vrev32q_u16(vreinterpretq_u16_u32(v)));
}

inline uint32x4_t rotr12_v(uint32x4_t v) noexcept {
    return vsriq_n_u32(vshlq_n_u32(v, 20), v, 12);
}

inline uint32x4_t rotr8_v(uint32x4_t v) noexcept {
    return vsriq_n_u32(vshlq_n_u32(v, 24), v, 8);
}

inline uint32x4_t rotr7_v(uint32x4_t v) noexcept {
    return vsriq_n_u32(vshlq_n_u32(v, 25), v, 7);
}

inline void transpose4x4(uint32x4_t& a, uint32x4_t& b, uint32x4_t& c, uint32x4_t& d) noexcept {
    uint32x4_t t0 = vtrn1q_u32(a, b);
    uint32x4_t t1 = vtrn2q_u32(a, b);
    uint32x4_t t2 = vtrn1q_u32(c, d);
    uint32x4_t t3 = vtrn2q_u32(c, d);
    a = vreinterpretq_u32_u64(vtrn1q_u64(vreinterpretq_u64_u32(t0), vreinterpretq_u64_u32(t2)));
    b = vreinterpretq_u32_u64(vtrn1q_u64(vreinterpretq_u64_u32(t1), vreinterpretq_u64_u32(t3)));
    c = vreinterpretq_u32_u64(vtrn2q_u64(vreinterpretq_u64_u32(t0), vreinterpretq_u64_u32(t2)));
    d = vreinterpretq_u32_u64(vtrn2q_u64(vreinterpretq_u64_u32(t1), vreinterpretq_u64_u32(t3)));
}

inline void g_neon(uint32x4_t s[16], size_t a, size_t b, size_t c, size_t d,
                   uint32x4_t mx, uint32x4_t my) noexcept {
    s[a] = vaddq_u32(vaddq_u32(s[a], s[b]), mx);
    s[d] = rotr16_v(veorq_u32(s[d], s[a]));
    s[c] = vaddq_u32(s[c], s[d]);
    s[b] = rotr12_v(veorq_u32(s[b], s[c]));
    s[a] = vaddq_u32(vaddq_u32(s[a], s[b]), my);
    s[d] = rotr8_v(veorq_u32(s[d], s[a]));
    s[c] = vaddq_u32(s[c], s[d]);
    s[b] = rotr7_v(veorq_u32(s[b], s[c]));
}

inline void round_neon(uint32x4_t s[16], const uint32x4_t m[16], size_t r) noexcept {
    const uint8_t* p = kMsgSchedule[r];
    g_neon(s, 0, 4,  8, 12, m[p[0]],  m[p[1]]);
    g_neon(s, 1, 5,  9, 13, m[p[2]],  m[p[3]]);
    g_neon(s, 2, 6, 10, 14, m[p[4]],  m[p[5]]);
    g_neon(s, 3, 7, 11, 15, m[p[6]],  m[p[7]]);
    g_neon(s, 0, 5, 10, 15, m[p[8]],  m[p[9]]);
    g_neon(s, 1, 6, 11, 12, m[p[10]], m[p[11]]);
    g_neon(s, 2, 7,  8, 13, m[p[12]], m[p[13]]);
    g_neon(s, 3, 4,  9, 14, m[p[14]], m[p[15]]);
}

// Hash 4 full 1024-byte chunks in parallel using ARM64 NEON (4 lanes = 4 chunks).
void hash4_chunks_neon(const uint8_t* chunks_ptr, uint64_t base_counter,
                       const uint32_t key_words[8], uint32_t base_flags,
                       uint32_t out_cvs[4][8]) noexcept {
    const uint8_t* p0 = chunks_ptr;
    const uint8_t* p1 = chunks_ptr + 1024;
    const uint8_t* p2 = chunks_ptr + 2048;
    const uint8_t* p3 = chunks_ptr + 3072;

    uint32x4_t cv[8];
    for (int i = 0; i < 8; ++i) {
        cv[i] = vdupq_n_u32(key_words[i]);
    }

    const uint32_t ctr_lo_arr[4] = {
        static_cast<uint32_t>(base_counter + 0),
        static_cast<uint32_t>(base_counter + 1),
        static_cast<uint32_t>(base_counter + 2),
        static_cast<uint32_t>(base_counter + 3),
    };
    const uint32_t ctr_hi_arr[4] = {
        static_cast<uint32_t>((base_counter + 0) >> 32),
        static_cast<uint32_t>((base_counter + 1) >> 32),
        static_cast<uint32_t>((base_counter + 2) >> 32),
        static_cast<uint32_t>((base_counter + 3) >> 32),
    };
    const uint32x4_t v_ctr_lo = vld1q_u32(ctr_lo_arr);
    const uint32x4_t v_ctr_hi = vld1q_u32(ctr_hi_arr);
    const uint32x4_t v_block_len = vdupq_n_u32(64);
    const uint32x4_t v_iv0 = vdupq_n_u32(kIv[0]);
    const uint32x4_t v_iv1 = vdupq_n_u32(kIv[1]);
    const uint32x4_t v_iv2 = vdupq_n_u32(kIv[2]);
    const uint32x4_t v_iv3 = vdupq_n_u32(kIv[3]);

    for (uint32_t blk = 0; blk < 16; ++blk) {
        const size_t off = static_cast<size_t>(blk) * 64;
        uint32x4_t m[16];
        for (int g = 0; g < 4; ++g) {
            const size_t boff = off + static_cast<size_t>(g) * 16;
            uint32_t w0[4], w1[4], w2[4], w3[4];
            std::memcpy(w0, p0 + boff, 16);
            std::memcpy(w1, p1 + boff, 16);
            std::memcpy(w2, p2 + boff, 16);
            std::memcpy(w3, p3 + boff, 16);
            uint32x4_t r0 = vld1q_u32(w0);
            uint32x4_t r1 = vld1q_u32(w1);
            uint32x4_t r2 = vld1q_u32(w2);
            uint32x4_t r3 = vld1q_u32(w3);
            transpose4x4(r0, r1, r2, r3);
            m[g * 4 + 0] = r0;
            m[g * 4 + 1] = r1;
            m[g * 4 + 2] = r2;
            m[g * 4 + 3] = r3;
        }

        uint32_t blk_flags = base_flags;
        if (blk == 0) blk_flags |= kFlagChunkStart;
        if (blk == 15) blk_flags |= kFlagChunkEnd;

        uint32x4_t s[16] = {
            cv[0], cv[1], cv[2], cv[3],
            cv[4], cv[5], cv[6], cv[7],
            v_iv0, v_iv1, v_iv2, v_iv3,
            v_ctr_lo, v_ctr_hi, v_block_len, vdupq_n_u32(blk_flags),
        };

        round_neon(s, m, 0);
        round_neon(s, m, 1);
        round_neon(s, m, 2);
        round_neon(s, m, 3);
        round_neon(s, m, 4);
        round_neon(s, m, 5);
        round_neon(s, m, 6);

        for (int i = 0; i < 8; ++i) {
            cv[i] = veorq_u32(s[i], s[i + 8]);
        }
    }

    // Transpose 8 vector registers of 4 lanes -> 4 output CVs of 8 words.
    for (int half = 0; half < 2; ++half) {
        uint32x4_t a = cv[half * 4 + 0];
        uint32x4_t b = cv[half * 4 + 1];
        uint32x4_t c = cv[half * 4 + 2];
        uint32x4_t d = cv[half * 4 + 3];
        transpose4x4(a, b, c, d);
        vst1q_u32(&out_cvs[0][half * 4], a);
        vst1q_u32(&out_cvs[1][half * 4], b);
        vst1q_u32(&out_cvs[2][half * 4], c);
        vst1q_u32(&out_cvs[3][half * 4], d);
    }
}
#endif // HM_BLAKE3_USE_NEON

struct OutputNode {
    uint32_t input_cv[8];
    uint32_t block_words[16];
    uint64_t counter;
    uint32_t block_len;
    uint32_t flags;

    void chaining_value(uint32_t out_cv[8]) const noexcept {
        uint32_t state[16];
        compress_scalar(input_cv, block_words, counter, block_len, flags, state);
        std::memcpy(out_cv, state, 8 * sizeof(uint32_t));
    }

    void root_output_bytes(uint8_t* out, size_t out_len) const noexcept {
        uint64_t output_block_counter = 0;
        while (out_len > 0) {
            uint32_t words[16];
            compress_scalar(input_cv, block_words, output_block_counter,
                            block_len, flags | kFlagRoot, words);
            uint8_t block_bytes[64];
            for (int i = 0; i < 16; ++i) {
                store_u32_le(block_bytes + i * 4, words[i]);
            }
            const size_t take = std::min<size_t>(64, out_len);
            std::memcpy(out, block_bytes, take);
            out += take;
            out_len -= take;
            ++output_block_counter;
        }
    }
};

OutputNode make_parent_output(const uint32_t left_cv[8], const uint32_t right_cv[8],
                              const uint32_t key_words[8], uint32_t flags) noexcept {
    OutputNode node{};
    std::memcpy(node.input_cv, key_words, 8 * sizeof(uint32_t));
    std::memcpy(node.block_words, left_cv, 8 * sizeof(uint32_t));
    std::memcpy(node.block_words + 8, right_cv, 8 * sizeof(uint32_t));
    node.counter = 0;
    node.block_len = 64;
    node.flags = flags | kFlagParent;
    return node;
}

void parent_cv(const uint32_t left_cv[8], const uint32_t right_cv[8],
               const uint32_t key_words[8], uint32_t flags, uint32_t out_cv[8]) noexcept {
    make_parent_output(left_cv, right_cv, key_words, flags).chaining_value(out_cv);
}

inline int hex_nibble(char c) noexcept {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

} // namespace

// -----------------------------------------------------------------------------
// Hash256
// -----------------------------------------------------------------------------

bool Hash256::is_zero() const noexcept {
    uint64_t acc = 0;
    for (size_t i = 0; i < 32; i += 8) {
        uint64_t w = 0;
        std::memcpy(&w, bytes.data() + i, sizeof(w));
        acc |= w;
    }
    return acc == 0;
}

std::string Hash256::to_hex() const {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string s(64, '0');
    for (size_t i = 0; i < 32; ++i) {
        s[2 * i]     = kHex[bytes[i] >> 4];
        s[2 * i + 1] = kHex[bytes[i] & 0x0Fu];
    }
    return s;
}

bool Hash256::from_hex(std::string_view hex, Hash256& out) noexcept {
    if (hex.size() != 64) return false;
    Hash256 tmp{};
    for (size_t i = 0; i < 32; ++i) {
        int hi = hex_nibble(hex[2 * i]);
        int lo = hex_nibble(hex[2 * i + 1]);
        if (hi < 0 || lo < 0) return false;
        tmp.bytes[i] = static_cast<uint8_t>((hi << 4) | lo);
    }
    out = tmp;
    return true;
}

uint64_t Hash256::fast_hash64() const noexcept {
    uint64_t h = 0;
    std::memcpy(&h, bytes.data(), sizeof(h));
    return h;
}

// -----------------------------------------------------------------------------
// Blake3Hasher
// -----------------------------------------------------------------------------

Blake3Hasher::Blake3Hasher() noexcept : Blake3Hasher(kIv, 0) {}

Blake3Hasher::Blake3Hasher(const uint32_t key_words[8], uint32_t flags) noexcept
    : cv_stack_len_(0), flags_(flags) {
    std::memcpy(key_words_, key_words, 8 * sizeof(uint32_t));
    reset();
}

Blake3Hasher Blake3Hasher::keyed(const std::array<uint8_t, kKeyLen>& key) noexcept {
    uint32_t kw[8];
    words_from_le_bytes(key.data(), kw, 8);
    return Blake3Hasher(kw, kFlagKeyedHash);
}

Blake3Hasher Blake3Hasher::derive_key(std::string_view context) noexcept {
    Blake3Hasher ctx_hasher(kIv, kFlagDeriveKeyContext);
    ctx_hasher.update(context.data(), context.size());
    Hash256 ctx_key = ctx_hasher.finalize();
    uint32_t kw[8];
    words_from_le_bytes(ctx_key.bytes.data(), kw, 8);
    return Blake3Hasher(kw, kFlagDeriveKeyMaterial);
}

void Blake3Hasher::reset() noexcept {
    std::memcpy(chunk_state_.cv, key_words_, 8 * sizeof(uint32_t));
    chunk_state_.chunk_counter = 0;
    std::memset(chunk_state_.block, 0, sizeof(chunk_state_.block));
    chunk_state_.block_len = 0;
    chunk_state_.blocks_compressed = 0;
    chunk_state_.flags = flags_;
    cv_stack_len_ = 0;
}

void Blake3Hasher::push_cv(const uint32_t cv[8]) noexcept {
    std::memcpy(cv_stack_[cv_stack_len_], cv, 8 * sizeof(uint32_t));
    ++cv_stack_len_;
}

void Blake3Hasher::pop_cv(uint32_t out_cv[8]) noexcept {
    --cv_stack_len_;
    std::memcpy(out_cv, cv_stack_[cv_stack_len_], 8 * sizeof(uint32_t));
}

void Blake3Hasher::add_chunk_chaining_value(uint32_t new_cv[8], uint64_t total_chunks) noexcept {
    while ((total_chunks & 1u) == 0u) {
        uint32_t left[8];
        pop_cv(left);
        parent_cv(left, new_cv, key_words_, flags_, new_cv);
        total_chunks >>= 1;
    }
    push_cv(new_cv);
}

void Blake3Hasher::update(const void* data, size_t len) noexcept {
    const auto* input = static_cast<const uint8_t*>(data);

    while (len > 0) {
        const size_t cur_chunk_len =
            static_cast<size_t>(chunk_state_.blocks_compressed) * kBlockLen +
            static_cast<size_t>(chunk_state_.block_len);

        // If the current chunk is full (1024 bytes), finalize its chaining value and start a new chunk.
        if (cur_chunk_len == kChunkLen) {
            uint32_t block_words[16];
            words_from_le_bytes(chunk_state_.block, block_words, 16);
            uint32_t state[16];
            const uint32_t start_flag = (chunk_state_.blocks_compressed == 0) ? kFlagChunkStart : 0u;
            compress_scalar(chunk_state_.cv, block_words, chunk_state_.chunk_counter,
                            chunk_state_.block_len,
                            chunk_state_.flags | start_flag | kFlagChunkEnd, state);
            uint32_t chunk_cv[8];
            std::memcpy(chunk_cv, state, sizeof(chunk_cv));

            const uint64_t total_chunks = chunk_state_.chunk_counter + 1;
            add_chunk_chaining_value(chunk_cv, total_chunks);

            std::memcpy(chunk_state_.cv, key_words_, 8 * sizeof(uint32_t));
            chunk_state_.chunk_counter = total_chunks;
            std::memset(chunk_state_.block, 0, sizeof(chunk_state_.block));
            chunk_state_.block_len = 0;
            chunk_state_.blocks_compressed = 0;
            chunk_state_.flags = flags_;
        }

#if HM_BLAKE3_USE_NEON
        // Fast path: when aligned at the start of a fresh chunk and STRICTLY more than 4 chunks remain,
        // none of these 4 chunks can be the final root chunk, so hash all 4 in parallel with NEON.
        if (chunk_state_.blocks_compressed == 0 && chunk_state_.block_len == 0 &&
            len > 4 * kChunkLen) {
            uint32_t cvs[4][8];
            const uint64_t base_ctr = chunk_state_.chunk_counter;
            hash4_chunks_neon(input, base_ctr, key_words_, flags_, cvs);
            for (int i = 0; i < 4; ++i) {
                add_chunk_chaining_value(cvs[i], base_ctr + static_cast<uint64_t>(i) + 1);
            }
            chunk_state_.chunk_counter = base_ctr + 4;
            input += 4 * kChunkLen;
            len -= 4 * kChunkLen;
            continue;
        }
#endif

        // Feed bytes into the current chunk (up to kChunkLen).
        const size_t chunk_rem = kChunkLen -
            (static_cast<size_t>(chunk_state_.blocks_compressed) * kBlockLen +
             static_cast<size_t>(chunk_state_.block_len));
        size_t take_chunk = std::min(chunk_rem, len);
        len -= take_chunk;

        while (take_chunk > 0) {
            if (chunk_state_.block_len == kBlockLen) {
                uint32_t block_words[16];
                words_from_le_bytes(chunk_state_.block, block_words, 16);
                uint32_t state[16];
                const uint32_t start_flag =
                    (chunk_state_.blocks_compressed == 0) ? kFlagChunkStart : 0u;
                compress_scalar(chunk_state_.cv, block_words, chunk_state_.chunk_counter,
                                kBlockLen, chunk_state_.flags | start_flag, state);
                std::memcpy(chunk_state_.cv, state, 8 * sizeof(uint32_t));
                ++chunk_state_.blocks_compressed;
                chunk_state_.block_len = 0;
                std::memset(chunk_state_.block, 0, sizeof(chunk_state_.block));
            }

            // Direct full-block compression when buffer is empty and >= 65 bytes remain in this chunk.
            while (chunk_state_.block_len == 0 && take_chunk > kBlockLen) {
                uint32_t block_words[16];
                words_from_le_bytes(input, block_words, 16);
                uint32_t state[16];
                const uint32_t start_flag =
                    (chunk_state_.blocks_compressed == 0) ? kFlagChunkStart : 0u;
                compress_scalar(chunk_state_.cv, block_words, chunk_state_.chunk_counter,
                                kBlockLen, chunk_state_.flags | start_flag, state);
                std::memcpy(chunk_state_.cv, state, 8 * sizeof(uint32_t));
                ++chunk_state_.blocks_compressed;
                input += kBlockLen;
                take_chunk -= kBlockLen;
            }

            const size_t want = kBlockLen - chunk_state_.block_len;
            const size_t take = std::min(want, take_chunk);
            std::memcpy(chunk_state_.block + chunk_state_.block_len, input, take);
            chunk_state_.block_len = static_cast<uint8_t>(chunk_state_.block_len + take);
            input += take;
            take_chunk -= take;
        }
    }
}

void Blake3Hasher::update_u32_le(uint32_t v) noexcept {
    uint8_t buf[4];
    store_u32_le(buf, v);
    update(buf, sizeof(buf));
}

void Blake3Hasher::update_i32_le(int32_t v) noexcept {
    update_u32_le(static_cast<uint32_t>(v));
}

void Blake3Hasher::update_u64_le(uint64_t v) noexcept {
    uint8_t buf[8];
    store_u32_le(buf, static_cast<uint32_t>(v));
    store_u32_le(buf + 4, static_cast<uint32_t>(v >> 32));
    update(buf, sizeof(buf));
}

void Blake3Hasher::finalize_xof(uint8_t* out, size_t out_len) const noexcept {
    OutputNode output{};
    std::memcpy(output.input_cv, chunk_state_.cv, 8 * sizeof(uint32_t));
    uint8_t padded_block[kBlockLen]{};
    std::memcpy(padded_block, chunk_state_.block, chunk_state_.block_len);
    words_from_le_bytes(padded_block, output.block_words, 16);
    output.counter = chunk_state_.chunk_counter;
    output.block_len = chunk_state_.block_len;
    const uint32_t start_flag = (chunk_state_.blocks_compressed == 0) ? kFlagChunkStart : 0u;
    output.flags = chunk_state_.flags | start_flag | kFlagChunkEnd;

    size_t parent_nodes_remaining = cv_stack_len_;
    while (parent_nodes_remaining > 0) {
        --parent_nodes_remaining;
        uint32_t right_cv[8];
        output.chaining_value(right_cv);
        output = make_parent_output(cv_stack_[parent_nodes_remaining], right_cv,
                                    key_words_, flags_);
    }
    output.root_output_bytes(out, out_len);
}

Hash256 Blake3Hasher::finalize() const noexcept {
    Hash256 out{};
    finalize_xof(out.bytes.data(), out.bytes.size());
    return out;
}

Hash256 blake3(const void* data, size_t len) noexcept {
    Blake3Hasher h;
    h.update(data, len);
    return h.finalize();
}

Hash256 blake3(std::string_view sv) noexcept {
    return blake3(sv.data(), sv.size());
}

Hash256 blake3(std::span<const uint8_t> data) noexcept {
    return blake3(data.data(), data.size());
}

} // namespace hm
