#pragma once

#include "hm/types.hpp"

#include <cstdint>
#include <filesystem>
#include <string>
#include <unordered_map>
#include <vector>

namespace hm {

inline constexpr char kHmqMagic[8] = {'H', 'M', 'Q', '1', '\0', '\0', '\0', '\0'};
inline constexpr uint32_t kHmqFormatVersion = 1;

// 64-byte binary header at offset 0 of weights.hmq
struct HmqFileHeader {
    char magic[8];
    uint32_t version;
    uint32_t group_size;
    uint32_t quant_mode;     // QuantMode
    uint32_t tensor_align;   // kTensorAlign (128)
    uint64_t tensor_count;
    uint64_t payload_bytes;  // Total bytes including header (page-aligned to 16 KiB)
    uint64_t reserved[3];
};
static_assert(sizeof(HmqFileHeader) == 64);

struct HmqSplitInfo {
    std::string name;
    int64_t dim0_size = 0; // Slice width along axis 0 (N) in the fused tensor
};

struct HmqTensorEntry {
    std::string name;
    std::string role;          // "routed", "dense", "head", "micro_bf16", "norm", "embed", "vision", "ple", "mtp_routed", "mtp_dense", "const"
    std::string file;          // "weights.hmq" or "ple.bin"
    DType dtype = DType::BF16;
    std::vector<int64_t> shape;

    uint64_t data_offset = 0;  // Byte offset of raw/quantized data in `file`
    uint64_t data_bytes = 0;   // Byte size of raw/quantized data
    uint64_t sb_offset = 0;    // Byte offset of AffineScaleBias array (0 if non-quantized)
    uint64_t sb_bytes = 0;     // Byte size of AffineScaleBias array (0 if non-quantized)
    uint32_t group_size = 0;   // 64 for affine6/8, 0 otherwise

    // For Shared-X fused tensors, records original sub-tensors along axis 0 (N)
    std::vector<HmqSplitInfo> splits;

    bool is_quantized() const noexcept {
        return dtype == DType::AFFINE6_G64 || dtype == DType::AFFINE8_G64;
    }

    int64_t numel() const noexcept {
        int64_t n = 1;
        for (int64_t d : shape) n *= d;
        return n;
    }
};

struct Qwen4Config {
    int num_hidden_layers = 40;
    int hidden_size = 2048;
    int vocab_size = 248320;
    int hc_count = 4;
    int hc_lowrank = 256;

    // Full attention (QSA)
    int num_attention_heads = 16;
    int num_key_value_heads = 2;
    int head_dim = 256;
    float partial_rotary_factor = 0.25f;
    double rope_theta = 10000000.0;
    int indexer_budget = 2048;
    int indexer_compress_ratio = 4;
    int indexer_head_dim = 128;
    int indexer_kv_heads = 1;
    int indexer_n_heads = 4;

    // Linear attention (GDN)
    int linear_conv_kernel_dim = 4;
    int linear_key_head_dim = 128;
    int linear_num_key_heads = 16;
    int linear_num_value_heads = 32;
    int linear_value_head_dim = 128;

    // MoE
    int num_experts = 256;
    int num_experts_per_tok = 8;
    int moe_intermediate_size = 512;
    int shared_expert_intermediate_size = 512;

    // PLE
    int ple_layer_id = 1; // 0-based layer index (config.json ple_layer_ids is 1-based)
    int ple_embed_dim = 2048;
    int ple_conv_kernel_size = 4;
    int ngram_size = 3;
    int heads_per_ngram = 8;
    int split_ngram_parts = 128;

    // MTP
    int mtp_num_hidden_layers = 1;

    // Vision
    int vision_depth = 27;
    int vision_hidden_size = 1152;
    int vision_intermediate_size = 4304;
    int vision_num_heads = 16;
    int vision_patch_size = 16;
    int vision_spatial_merge_size = 2;
    int vision_temporal_patch_size = 2;

    float rms_norm_eps = 1e-6f;
    int max_position_embeddings = 1048576;
    std::vector<std::string> layer_types;
};

struct HmqManifest {
    uint32_t format_version = kHmqFormatVersion;
    std::string model_type = "qwen4_moe";
    QuantMode quant_mode = QuantMode::Affine6b8b;
    uint32_t group_size = kGroupSize;
    bool head_bf16 = false;
    uint64_t weights_file_bytes = 0;
    uint64_t ple_file_bytes = 0;
    Qwen4Config config;
    std::vector<HmqTensorEntry> tensors;

    // Lookup helper (built on load / rebuild_index)
    std::unordered_map<std::string, size_t> index;

    void rebuild_index();
    const HmqTensorEntry* find(const std::string& name) const noexcept;

    void save_to_file(const std::filesystem::path& path) const;
    static HmqManifest load_from_file(const std::filesystem::path& path);
};

Qwen4Config parse_qwen4_config_file(const std::filesystem::path& config_json_path);

} // namespace hm
