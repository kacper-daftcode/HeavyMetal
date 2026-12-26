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
inline constexpr uint32_t kAffine2GroupBytes = 16; // 64 weights * 2b = 128b = 16 B = 1 x uint4 (delta lo2 / RHT_LM2)
inline constexpr uint32_t kRhtLm3GroupBytes = 24;  // 64 weights * 3b = 192b = 24 B = lo2 (16 B) + hi1 (8 B)
inline constexpr uint32_t kAffine4GroupBytes = 32; // 64 weights * 4b = 256b = 32 B = 2 x uint4 (base hi4 / delta lo4)
inline constexpr uint32_t kAffine6GroupBytes = 48; // 64 weights * 6b = 384b = 48 B = 3 x uint4
inline constexpr uint32_t kAffine8GroupBytes = 64; // 64 weights * 8b = 512b = 64 B = 4 x uint4
inline constexpr uint32_t kPleQ4RowBytes = 68;     // 128 PLE weights @ 4-bit (64 B nibbles) + 4 B BF16 (scale, bias)
inline constexpr uint32_t kRhtLm5GroupSize = 128;         // Dory2 RHT-128 LM5 group size
inline constexpr uint32_t kRhtLm5GroupBytes = 80;         // 128 weights * 5b = 640b = 80 B = lo4 (64 B) + hi1 (16 B) = 5 x uint4
inline constexpr uint32_t kAffine6TInlineTileRows = 256;  // 4 x 64 output rows per inline transposed tile
inline constexpr uint32_t kAffine6TInlineTileBytes = 208; // 192 B (4 x 48 B lo4+hi2) + 16 B (4 x AffineScaleBias)
inline constexpr uint32_t kMxfp4GroupSize = 32;           // Native OCP MXFP4 (E2M1 + E8M0 per 32 weights)
inline constexpr uint32_t kMxfp4GroupBytes = 16;          // 32 E2M1 nibbles packed = 16 B = 1 x uint4 (+ 1 B E8M0 scale)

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
    AFFINE6_G64 = 4,      // HMQ v1: lo4 (32 B) + hi2 (16 B) per 64-weight group + BF16 (scale, bias)
    AFFINE8_G64 = 5,      // HMQ v1: uint8 (64 B) per 64-weight group + BF16 (scale, bias)
    AFFINE6_PROG_G64 = 6, // HMQ v2: W_base hi4 (32 B) + W_sb (4 B) in weights_base.hmq; W_delta lo2 (16 B) in weights_delta.hmq
    AFFINE8_PROG_G64 = 7, // HMQ v2: W_base hi4 (32 B) + W_sb (4 B) in weights_base.hmq; W_delta lo4 (32 B) in weights_delta.hmq
    UINT32 = 8,           // Raw uint32 (e.g. MLX packed 4-bit safetensors words)
    AFFINE4_G64 = 9,      // Native 4-bit MLX-compatible affine g=64: 32 B packed nibbles (2 x uint4) + BF16 (scale, bias)
    RHT_LM3_G64 = 10,     // 1D Hadamard-64 + 3-bit Gaussian Lloyd-Max: 24 B (lo2 16B + hi1 8B) + 2 B BF16 scale / 64 weights
    RHT_LM2_G64 = 11,     // 1D Hadamard-64 + 2-bit Gaussian Lloyd-Max: 16 B (lo2 16B) + 2 B BF16 scale / 64 weights
    AFFINE4_G128 = 12,    // Interleaved 4-bit affine g=128 per row: 64 B nibbles + 4 B BF16 (scale, bias) = 68 B/row (PLE)
    RHT128_LM5_G128 = 13, // Dory2/NemoChonk ABI v2: 1D Hadamard-128 + 5-bit Gaussian Lloyd-Max: 80 B (lo4 64B + hi1 16B) + 2 B FP16 scale / 128 weights
    AFFINE6_G64_T_INLINE = 14, // Dory2/NemoChonk ABI v2: Transposed inline-scale 6-bit affine g=64 along N: K x (N/256) x 208 B
    MXFP4_G32 = 15,       // Native OCP MXFP4: row-major [..., N, K/2] packed E2M1 uint8 + [..., N, K/32] E8M0 uint8 scales
    MXFP4_G32_T = 16,     // Bit-exact transposed neuron-major OCP MXFP4: [..., K, N/2] packed E2M1 uint8 + [..., K/32, N] E8M0 uint8 scales (sparse w2)
    UINT8 = 17,           // Raw uint8 (e.g. packed MXFP4 safetensors bytes & E8M0 scales)
};

inline std::string_view dtype_name(DType dt) noexcept {
    switch (dt) {
        case DType::BF16: return "bf16";
        case DType::FP16: return "fp16";
        case DType::FP32: return "fp32";
        case DType::INT64: return "i64";
        case DType::AFFINE6_G64: return "affine6_g64";
        case DType::AFFINE8_G64: return "affine8_g64";
        case DType::AFFINE6_PROG_G64: return "affine6_prog_g64";
        case DType::AFFINE8_PROG_G64: return "affine8_prog_g64";
        case DType::UINT32: return "u32";
        case DType::AFFINE4_G64: return "affine4_g64";
        case DType::RHT_LM3_G64: return "rht_lm3_g64";
        case DType::RHT_LM2_G64: return "rht_lm2_g64";
        case DType::AFFINE4_G128: return "affine4_g128";
        case DType::RHT128_LM5_G128: return "rht128_lm5_g128";
        case DType::AFFINE6_G64_T_INLINE: return "affine6_g64_t_inline";
        case DType::MXFP4_G32: return "mxfp4_g32";
        case DType::MXFP4_G32_T: return "mxfp4_g32_t";
        case DType::UINT8: return "u8";
    }
    return "unknown";
}

inline bool parse_dtype(std::string_view s, DType& out) noexcept {
    if (s == "bf16" || s == "BF16") { out = DType::BF16; return true; }
    if (s == "fp16" || s == "F16") { out = DType::FP16; return true; }
    if (s == "fp32" || s == "F32") { out = DType::FP32; return true; }
    if (s == "i64" || s == "I64") { out = DType::INT64; return true; }
    if (s == "u32" || s == "U32") { out = DType::UINT32; return true; }
    if (s == "affine4_g64") { out = DType::AFFINE4_G64; return true; }
    if (s == "affine6_g64") { out = DType::AFFINE6_G64; return true; }
    if (s == "affine8_g64") { out = DType::AFFINE8_G64; return true; }
    if (s == "affine6_prog_g64") { out = DType::AFFINE6_PROG_G64; return true; }
    if (s == "affine8_prog_g64") { out = DType::AFFINE8_PROG_G64; return true; }
    if (s == "rht_lm3_g64") { out = DType::RHT_LM3_G64; return true; }
    if (s == "rht_lm2_g64") { out = DType::RHT_LM2_G64; return true; }
    if (s == "affine4_g128") { out = DType::AFFINE4_G128; return true; }
    if (s == "rht128_lm5_g128") { out = DType::RHT128_LM5_G128; return true; }
    if (s == "affine6_g64_t_inline") { out = DType::AFFINE6_G64_T_INLINE; return true; }
    if (s == "mxfp4_g32") { out = DType::MXFP4_G32; return true; }
    if (s == "mxfp4_g32_t") { out = DType::MXFP4_G32_T; return true; }
    if (s == "u8" || s == "U8") { out = DType::UINT8; return true; }
    return false;
}

enum class ModelProfile : uint8_t {
    Full = 0, // Full-quality profile (W_base + W_delta, BF16 HC, full 248K 8b lm_head, 0.0000 KL)
    Lite = 1, // Ultra-fast lite profile (W_base 4-bit only, A8 HC, pruned lm_head shortlist, +0 B weight RAM)
};

inline std::string_view model_profile_name(ModelProfile p) noexcept {
    return (p == ModelProfile::Lite) ? "lite" : "full";
}

inline size_t align_up(size_t value, size_t alignment) noexcept {
    return (value + alignment - 1) & ~(alignment - 1);
}

enum class QuantMode : uint8_t {
    Affine6b8b = 0, // Qwen4 Pareto winner; Dory2 Cand B (MLP 6b, rest 8b)
    Affine8bAll = 1, // Ultra-precision mode: 8b dense + head (Dory2 Cand A)
    Affine4b = 2,    // Native 4-bit MLX affine g=64 (+ Recover-LoRA for Edge0 / BailingMoeV3)
    Rht3b = 3,       // Low-RAM 24 GB Mac winner: routed MoE RHT-64 Lloyd-Max 3-bit, dense/head 8b, 4-bit PLE, CPU-mmap embed
    Rht2b3b = 4,     // Ultra-Low-RAM: gate_up RHT-64 Lloyd-Max 2-bit + down RHT-64 Lloyd-Max 3-bit, 4-bit PLE, CPU-mmap embed
    BF16 = 5,        // Exact lossless BF16 weights (e.g. Dory2-4B parity reference)
    Dory6b8bV6 = 6,  // Dory2 Cand B+: MLP + GDP v_proj at 6-bit, GDP kqz/out + GQA + adapters + head at 8-bit
    Dory5b6b = 7,    // Dory2 ABI v2: Recurrent RHT-128 LM5 (5b), Input/Output/head AFFINE6_G64 (6b), MLP down AFFINE6_G64_T_INLINE (6b)
};

inline std::string_view quant_mode_name(QuantMode m) noexcept {
    switch (m) {
        case QuantMode::Affine6b8b: return "6b8b";
        case QuantMode::Affine8bAll: return "8b";
        case QuantMode::Affine4b: return "4b";
        case QuantMode::Rht3b: return "3b";
        case QuantMode::Rht2b3b: return "2b3b";
        case QuantMode::BF16: return "bf16";
        case QuantMode::Dory6b8bV6: return "6b8b_v6";
        case QuantMode::Dory5b6b: return "5b6b";
    }
    return "unknown";
}

inline bool parse_quant_mode(std::string_view s, QuantMode& out) noexcept {
    if (s == "6b8b") { out = QuantMode::Affine6b8b; return true; }
    if (s == "8b") { out = QuantMode::Affine8bAll; return true; }
    if (s == "4b") { out = QuantMode::Affine4b; return true; }
    if (s == "3b") { out = QuantMode::Rht3b; return true; }
    if (s == "2b3b") { out = QuantMode::Rht2b3b; return true; }
    if (s == "bf16") { out = QuantMode::BF16; return true; }
    if (s == "6b8b_v6") { out = QuantMode::Dory6b8bV6; return true; }
    if (s == "5b6b") { out = QuantMode::Dory5b6b; return true; }
    return false;
}

} // namespace hm
