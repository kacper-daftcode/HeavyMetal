#pragma once

#include "hm/hmq_format.hpp"
#include "hm/types.hpp"

#include <string>
#include <unordered_map>
#include <vector>

namespace hm {

struct SourceTensorMeta {
    std::string name;
    DType dtype = DType::BF16;
    std::vector<int64_t> shape;
};

// Describes one output tensor in HMQ v1 (either a single source tensor or
// a Shared-X / PLE-shard vertical concatenation along axis 0).
struct ConversionItem {
    std::string dst_name;
    std::string role;
    std::string dst_file; // "weights.hmq", "ple.bin", or "embed.bin"
    DType dst_dtype = DType::BF16;
    std::vector<int64_t> dst_shape;
    std::vector<std::string> src_names; // 1 for single tensor, >1 for Shared-X / PLE concat
    std::vector<HmqSplitInfo> splits;   // Populated when src_names.size() > 1 (non-PLE)
    uint32_t rht_seed = 0;              // Non-zero for RHT_LM3_G64 / RHT_LM2_G64
};

// Build the complete, deterministic conversion plan for Qwen4-35B-A3B.
// Enforces 100% coverage: throws if any source tensor is unclassified or missing.
std::vector<ConversionItem> build_qwen4_conversion_plan(
    const Qwen4Config& cfg,
    const std::unordered_map<std::string, SourceTensorMeta>& src_tensors,
    QuantMode mode,
    bool head_bf16 = false,
    bool ple_4b = false,
    bool cpu_embed = false,
    bool no_mtp = false,
    bool no_vision = false
);

// Compute exact byte sizes for a tensor's quantized/raw payload and scale/bias table.
void compute_tensor_storage_bytes(
    DType dtype,
    const std::vector<int64_t>& shape,
    uint64_t& out_data_bytes,
    uint64_t& out_sb_bytes
);

} // namespace hm
