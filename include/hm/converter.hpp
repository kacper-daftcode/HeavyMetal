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
    int num_threads = 0;   // 0 = auto (hardware_concurrency)
    bool verbose = true;
};

struct ConvertStats {
    size_t source_tensor_count = 0;
    size_t output_tensor_count = 0;
    uint64_t weights_bytes = 0;
    uint64_t ple_bytes = 0;
    double elapsed_weights_sec = 0.0;
    double elapsed_ple_sec = 0.0;
    double elapsed_total_sec = 0.0;
};

// Convert a Qwen4-35B-A3B BF16 safetensors checkpoint into HeavyMetal HMQ v1 format.
ConvertStats convert_qwen4_checkpoint(const ConvertOptions& opts);

} // namespace hm
