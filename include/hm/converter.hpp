#pragma once

#include "hm/hmq_format.hpp"
#include "hm/types.hpp"

#include <filesystem>

namespace hm {

struct ConvertOptions {
    std::filesystem::path src_dir;
    std::filesystem::path dst_dir;
    QuantMode mode = QuantMode::Affine6b8b;
    bool head_bf16 = false;
    bool skip_ple = false; // If true and dst_dir/ple.bin already matches size, reuse it
    bool ple_4b = false;   // Compress ple.bin to 4-bit AFFINE4_G128 (10.13 GiB vs 38.15 GiB, +0.001 KL)
    bool cpu_embed = false; // Store embed_tokens in separate CPU-mmap embed.bin (saves 0.95 GiB GPU RAM)
    bool no_mtp = false;    // Omit MTP3 draft weights (saves 0.65 GiB GPU RAM)
    bool no_vision = false; // Omit Vision Tower weights (saves 0.83 GiB GPU RAM, text-only)
    bool include_lora = true; // For Edge0/BailingMoeV3: include Recover-LoRA adapter if present
    std::filesystem::path calib_dir; // For Dory2 --mode 5b6b: path to hm_dory2_calib_v1 calibration output
    bool allow_rtn = false;          // For Dory2 --mode 5b6b: allow experimental uncalibrated RTN conversion
    int num_threads = 0;   // 0 = auto (hardware_concurrency)
    bool verbose = true;
};

struct ConvertStats {
    size_t source_tensor_count = 0;
    size_t output_tensor_count = 0;
    uint64_t weights_bytes = 0;
    uint64_t ple_bytes = 0;
    uint64_t embed_bytes = 0;
    uint64_t vision_bytes = 0;
    double elapsed_weights_sec = 0.0;
    double elapsed_ple_sec = 0.0;
    double elapsed_total_sec = 0.0;
    uint64_t delta_bytes = 0;
};

struct RepackV2Options {
    std::filesystem::path src_hmq_dir;
    std::filesystem::path dst_hmq_dir;
    bool symlink_ple = true;
    int num_threads = 0; // 0 = auto (hardware_concurrency)
    bool verbose = true;
};

// Auto-detect checkpoint architecture (Qwen4-35B-A3B vs Edge0/BailingMoeV3) and convert to HMQ v1.
ConvertStats convert_checkpoint(const ConvertOptions& opts);

// Convert a Qwen4-35B-A3B BF16 safetensors checkpoint into HeavyMetal HMQ v1 format.
ConvertStats convert_qwen4_checkpoint(const ConvertOptions& opts);

// Losslessly repack an Edge0 / BailingMoeV3 MLX 4-bit safetensors (+ Recover-LoRA) checkpoint
// into HeavyMetal HMQ v1 (AFFINE4_G64 + Shared-X + MLA absorbed W_uk/W_uv + fused LoRA).
ConvertStats convert_bailing_checkpoint(const ConvertOptions& opts);

// Convert an NVIDIA Dory 2.0 4B (Dory2ForCausalLM) BF16 safetensors checkpoint
// into HeavyMetal HMQ v1 (Shared-X fused + precomputed Loop-FiLM LUTs).
ConvertStats convert_dory2_to_hmq(const ConvertOptions& opts);

inline ConvertStats convert_dory2_checkpoint(const ConvertOptions& opts) {
    return convert_dory2_to_hmq(opts);
}

// Convert a Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview) safetensors checkpoint
// into HeavyMetal HMQ ABI v2 (`--mode bf16` lossless or `--mode 5b6b` RTN / `--calib-dir` calibrated).
// Streams all 46.22 GiB of OCP MXFP4 routed experts layer-by-layer with bit-exact MXFP4_G32_T transpose,
// lossless BF16 vision.hmq, and CPU-mmap embed.bin.
ConvertStats convert_nemochonk_to_hmq(const ConvertOptions& opts);

// Losslessly repack an HMQ v1 directory (weights.hmq) into Progressive HMQ v2
// (weights_base.hmq + weights_delta.hmq), optionally symlinking ple.bin.
ConvertStats repack_hmq_v1_to_v2(const RepackV2Options& opts);

} // namespace hm
