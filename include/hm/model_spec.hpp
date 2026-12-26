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

enum class NemoChonkOpKind : uint8_t {
    CopyRaw = 0,               // Copy single BF16/FP32 tensor verbatim (allows reshape e.g. patch_conv)
    Bf16ToFp32 = 1,            // Widen single BF16 tensor -> FP32
    FusedAxis0Bf16 = 2,        // Vertical concat along axis 0 in exact BF16
    FusedAxis0Bf16ToFp32 = 3,  // Vertical concat of BF16 tensors -> FP32 (e.g. 3x[3] -> [9])
    QuantizeSingle = 4,        // Quantize single BF16 2D tensor (RHT128_LM5_G128 / AFFINE6_G64_T_INLINE / AFFINE6_G64)
    QuantizeFusedAxis0 = 5,    // Vertical concat along axis 0 + quantize (RHT128_LM5_G128)
    StackMxfp4RowMajor = 6,    // Stack 512x [N, K/2] U8 + 512x [N, K/32] U8 -> MXFP4_G32 [512, N, K]
    StackMxfp4Transposed = 7,  // Stack + bit-exact transpose 512x [N, K/2] + [N, K/32] -> MXFP4_G32_T [512, N, K]
};

struct NemoChonkConversionItem {
    std::string dst_name;
    std::string role;
    std::string dst_file; // "weights.hmq", "vision.hmq", or "embed.bin"
    DType dst_dtype = DType::BF16;
    std::vector<int64_t> dst_shape;
    NemoChonkOpKind kind = NemoChonkOpKind::CopyRaw;
    int block_idx = -1;            // 0..39 for trunk, kNemoChonkMtpBlockIdx(40) for MTP, -1 for global/vision
    std::string expert_src_prefix; // e.g. "layers.5" or "mtp_layers.0" for StackMxfp4*
    std::string expert_proj;       // "w1" or "w2" for StackMxfp4*
    std::vector<std::string> src_names;
    std::vector<HmqSplitInfo> splits;
    uint32_t rht_seed = 0;         // Non-zero for RHT128_LM5_G128
};

// Build the complete, deterministic conversion plan for Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview).
// Enforces 100% coverage of all 60,861 source tensors (accounting explicitly for the 112 skipped *.qscale_weight
// metadata tensors): throws if any required tensor is missing, has wrong dtype/shape, or if any unexpected tensor exists.
std::vector<NemoChonkConversionItem> build_nemochonk_conversion_plan(
    const NemoChonkConfig& cfg,
    const std::unordered_map<std::string, SourceTensorMeta>& src_tensors,
    QuantMode mode,
    bool head_bf16 = false,
    bool cpu_embed = true,
    bool no_mtp = false,
    bool no_vision = false,
    size_t* out_skipped_qscale_count = nullptr
);

// Compute exact byte sizes for a tensor's quantized/raw payload and scale/bias table.
void compute_tensor_storage_bytes(
    DType dtype,
    const std::vector<int64_t>& shape,
    uint64_t& out_data_bytes,
    uint64_t& out_sb_bytes
);

} // namespace hm
