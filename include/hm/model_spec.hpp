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

enum class Dory2OpKind : uint8_t {
    CopyRaw = 0,               // Copy single BF16 tensor verbatim (or squeeze [C, 1, K] -> [C, K])
    FusedAxis0Raw = 1,         // Vertical concat along axis 0 in exact BF16
    QuantizeSingle = 2,        // Quantize single BF16 2D tensor (AFFINE8/6/4_G64)
    QuantizeFusedAxis0 = 3,    // Vertical concat along axis 0 + quantize (AFFINE8/6/4_G64)
    PrecomputeSeamLut = 4,     // Precompute model.loop_seam.lut [10, 4, D] BF16
    PrecomputeLayerCondLut = 5,// Precompute model.layers.{L}.loop_cond.lut [{10|4}, 3, D] BF16
    PrecomputeLayerAgateLut = 6,// Precompute model.layers.{L}.loop_cond.agate_lut [{10|4}, R] BF16
};

struct Dory2ConversionItem {
    std::string dst_name;
    std::string role;
    std::string dst_file; // "weights.hmq" or "embed.bin"
    DType dst_dtype = DType::BF16;
    std::vector<int64_t> dst_shape;
    Dory2OpKind kind = Dory2OpKind::CopyRaw;
    int layer_idx = -1;
    bool is_output_block = false;
    std::vector<std::string> src_names;
    std::vector<HmqSplitInfo> splits;
    uint32_t rht_seed = 0; // Non-zero for Dory2 ABI v2 RHT128_LM5_G128
};

// Build the complete, deterministic conversion plan for NVIDIA Dory 2.0 4B (Dory2ForCausalLM).
// Enforces 100% coverage of all 774 source BF16 tensors: throws if any expected tensor
// is missing, has wrong shape/dtype, or if any unexpected tensor is present.
std::vector<Dory2ConversionItem> build_dory2_conversion_plan(
    const Dory2Config& cfg,
    const std::unordered_map<std::string, SourceTensorMeta>& src_tensors,
    QuantMode mode,
    bool head_bf16 = false,
    bool cpu_embed = false
);

// Compute exact byte sizes for a tensor's quantized/raw payload and scale/bias table.
void compute_tensor_storage_bytes(
    DType dtype,
    const std::vector<int64_t>& shape,
    uint64_t& out_data_bytes,
    uint64_t& out_sb_bytes
);

} // namespace hm
