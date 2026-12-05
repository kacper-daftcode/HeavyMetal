#pragma once

#include <array>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <string_view>

namespace hm {

// 256-bit cryptographic digest (BLAKE3 standard 32-byte output).
struct Hash256 {
    std::array<uint8_t, 32> bytes{};

    static constexpr Hash256 zero() noexcept { return Hash256{}; }

    bool is_zero() const noexcept;
    std::string to_hex() const;
    static bool from_hex(std::string_view hex, Hash256& out) noexcept;

    // Fast 64-bit hash extractor (safe because BLAKE3 output bits are uniformly distributed).
    uint64_t fast_hash64() const noexcept;

    bool operator==(const Hash256& other) const noexcept = default;
    auto operator<=>(const Hash256& other) const noexcept = default;
};

// Official-specification compliant streaming BLAKE3 hasher (zero external dependencies).
// Supports standard hashing, keyed hashing, key derivation, and arbitrary-length XOF output.
class Blake3Hasher {
public:
    static constexpr size_t kOutLen = 32;
    static constexpr size_t kKeyLen = 32;
    static constexpr size_t kBlockLen = 64;
    static constexpr size_t kChunkLen = 1024;

    Blake3Hasher() noexcept;

    static Blake3Hasher keyed(const std::array<uint8_t, kKeyLen>& key) noexcept;
    static Blake3Hasher derive_key(std::string_view context) noexcept;

    void reset() noexcept;

    void update(const void* data, size_t len) noexcept;
    void update(std::span<const uint8_t> data) noexcept { update(data.data(), data.size()); }
    void update(std::string_view sv) noexcept { update(sv.data(), sv.size()); }
    void update_u32_le(uint32_t v) noexcept;
    void update_i32_le(int32_t v) noexcept;
    void update_u64_le(uint64_t v) noexcept;

    // Non-destructive finalization: safe to call repeatedly or continue updating afterwards.
    Hash256 finalize() const noexcept;
    void finalize_xof(uint8_t* out, size_t out_len) const noexcept;

private:
    struct ChunkState {
        uint32_t cv[8];
        uint64_t chunk_counter;
        uint8_t block[kBlockLen];
        uint8_t block_len;
        uint8_t blocks_compressed;
        uint32_t flags;
    };

    Blake3Hasher(const uint32_t key_words[8], uint32_t flags) noexcept;
    void push_cv(const uint32_t cv[8]) noexcept;
    void pop_cv(uint32_t out_cv[8]) noexcept;
    void add_chunk_chaining_value(uint32_t new_cv[8], uint64_t total_chunks) noexcept;

    ChunkState chunk_state_{};
    uint32_t key_words_[8]{};
    uint32_t cv_stack_[54][8]{};
    uint8_t cv_stack_len_ = 0;
    uint32_t flags_ = 0;
};

// One-shot BLAKE3-256 helpers.
Hash256 blake3(const void* data, size_t len) noexcept;
Hash256 blake3(std::string_view sv) noexcept;
Hash256 blake3(std::span<const uint8_t> data) noexcept;

} // namespace hm

template <>
struct std::hash<hm::Hash256> {
    size_t operator()(const hm::Hash256& h) const noexcept {
        return static_cast<size_t>(h.fast_hash64());
    }
};
