#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace hm {

// Apple Silicon hardware alignment constants (M5 Max)
inline constexpr size_t kPageSize = 16384;     // 16 KiB VM page (required for MTLBuffer NoCopy)
inline constexpr size_t kTensorAlign = 128;    // 128 B cache-line / uint4 coalesced alignment
inline constexpr uint32_t kGroupSize = 64;     // Affine quantization group size (proven optimal)
inline constexpr uint32_t kAffine6GroupBytes = 48; // 64 weights * 6b = 384b = 48 B = 3 x uint4
inline constexpr uint32_t kAffine8GroupBytes = 64; // 64 weights * 8b = 512b = 64 B = 4 x uint4

// Raw IEEE-754 bfloat16 representation (upper 16 bits of float32)
struct bf16_t {
    uint16_t bits = 0;

    constexpr bf16_t() = default;
    constexpr explicit bf16_t(uint16_t raw) : bits(raw) {}
    constexpr bool operator==(const bf16_t& o) const = default;
};
static_assert(sizeof(bf16_t) == 2);

// Convert bfloat16 -> float32 (exact)
inline float bf16_to_float(bf16_t v) noexcept {
    uint32_t u = static_cast<uint32_t>(v.bits) << 16;
    return std::bit_cast<float>(u);
}

// Convert float32 -> bfloat16 using exact IEEE-754 round-to-nearest-even (RNE).
// Matches PyTorch .to(torch.bfloat16) bit-for-bit.
inline bf16_t float_to_bf16_rne(float f) noexcept {
    uint32_t u = std::bit_cast<uint32_t>(f);
    // Preserve NaNs (quiet NaN)
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
        return bf16_t(static_cast<uint16_t>((u >> 16) | 0x0040u));
    }
    uint32_t lsb = (u >> 16) & 1u;
    uint32_t rounding_bias = 0x7FFFu + lsb;
    return bf16_t(static_cast<uint16_t>((u + rounding_bias) >> 16));
}

// Paired BF16 (scale, bias) stored per group of 64 weights (4 bytes = 1 uint32)
struct AffineScaleBias {
    bf16_t scale;
    bf16_t bias;
};
static_assert(sizeof(AffineScaleBias) == 4);

enum class DType : uint8_t {
    BF16 = 0,
    FP16 = 1,
    FP32 = 2,
    INT64 = 3,
    AFFINE6_G64 = 4, // lo4 (32 B) + hi2 (16 B) per 64-weight group + BF16 (scale, bias)
    AFFINE8_G64 = 5, // uint8 (64 B) per 64-weight group + BF16 (scale, bias)
};

inline std::string_view dtype_name(DType dt) noexcept {
    switch (dt) {
        case DType::BF16: return "bf16";
        case DType::FP16: return "fp16";
        case DType::FP32: return "fp32";
        case DType::INT64: return "i64";
        case DType::AFFINE6_G64: return "affine6_g64";
        case DType::AFFINE8_G64: return "affine8_g64";
    }
    return "unknown";
}

inline bool parse_dtype(std::string_view s, DType& out) noexcept {
    if (s == "bf16" || s == "BF16") { out = DType::BF16; return true; }
    if (s == "fp16" || s == "F16") { out = DType::FP16; return true; }
    if (s == "fp32" || s == "F32") { out = DType::FP32; return true; }
    if (s == "i64" || s == "I64") { out = DType::INT64; return true; }
    if (s == "affine6_g64") { out = DType::AFFINE6_G64; return true; }
    if (s == "affine8_g64") { out = DType::AFFINE8_G64; return true; }
    return false;
}

inline size_t align_up(size_t value, size_t alignment) noexcept {
    return (value + alignment - 1) & ~(alignment - 1);
}

enum class QuantMode : uint8_t {
    Affine6b8b = 0, // Pareto winner: routed MoE 6b, dense + head 8b, tiny + ViT + PLE BF16
    Affine8bAll = 1 // Ultra-precision mode: routed MoE 8b, dense + head 8b, tiny + ViT + PLE BF16
};

inline std::string_view quant_mode_name(QuantMode m) noexcept {
    switch (m) {
        case QuantMode::Affine6b8b: return "6b8b";
        case QuantMode::Affine8bAll: return "8b";
    }
    return "unknown";
}

} // namespace hm
