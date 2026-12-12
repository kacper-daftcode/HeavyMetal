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
inline constexpr char kHmqMagicV2[8] = {'H', 'M', 'Q', '2', '\0', '\0', '\0', '\0'};
inline constexpr uint32_t kHmqFormatVersionV2 = 2;

// 64-byte binary header at offset 0 of weights.hmq / weights_base.hmq / weights_delta.hmq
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
    std::string file;          // "weights.hmq" (v1), "weights_base.hmq" (v2), or "ple.bin"
    DType dtype = DType::BF16;
    std::vector<int64_t> shape;

    uint64_t data_offset = 0;  // Byte offset of raw/quantized/base data in `file`
    uint64_t data_bytes = 0;   // Byte size of raw/quantized/base data
    uint64_t sb_offset = 0;    // Byte offset of AffineScaleBias array in `file` (0 if non-quantized)
    uint64_t sb_bytes = 0;     // Byte size of AffineScaleBias array (0 if non-quantized)
    uint32_t group_size = 0;   // 64 for affine6/8/prog/rht_lm*, 128 for affine4_g128, 0 otherwise
    uint32_t rht_seed = 0;     // Deterministic 1D RHT-64 input sign seed (non-zero for RHT_LM3_G64 / RHT_LM2_G64)

    // HMQ v2 progressive delta plane ("weights_delta.hmq"), unused (0/empty) in v1 or non-progressive tensors
    std::string delta_file;
    uint64_t delta_offset = 0;
    uint64_t delta_bytes = 0;

    // For Shared-X fused tensors, records original sub-tensors along axis 0 (N)
    std::vector<HmqSplitInfo> splits;

    bool is_progressive() const noexcept {
        return dtype == DType::AFFINE6_PROG_G64 || dtype == DType::AFFINE8_PROG_G64;
    }

    bool is_rht_lloydmax() const noexcept {
        return dtype == DType::RHT_LM3_G64 || dtype == DType::RHT_LM2_G64;
    }

    bool is_routed_expert() const noexcept {
        return role == "routed" || role == "mtp_routed" ||
               name.ends_with(".mlp.experts.gate_up_proj") || name.ends_with(".mlp.experts.down_proj");
    }

    bool is_quantized() const noexcept {
        return dtype == DType::AFFINE4_G64 || dtype == DType::AFFINE6_G64 ||
               dtype == DType::AFFINE8_G64 || is_progressive() || is_rht_lloydmax();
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

struct BailingConfig {
    int num_hidden_layers = 24;
    int hidden_size = 1536;
    int intermediate_size = 4608;
    int vocab_size = 157184;
    int first_k_dense_replace = 1;
    int layer_group_size = 4;

    // Attention (18L KDA + 6L MLA)
    int num_attention_heads = 16;
    int num_key_value_heads = 16;
    int head_dim = 128;

    // MLA
    int q_lora_rank = 256;
    int kv_lora_rank = 512;
    int qk_nope_head_dim = 128;
    int qk_rope_head_dim = 64;
    int v_head_dim = 128;
    double rope_theta = 6000000.0;
    bool rope_interleave = true;
    std::string gated_attention = "head_wise";

    // KDA (Kimi Delta Attention)
    int short_conv_kernel_size = 4;
    float kda_lower_bound = -5.0f;
    bool kda_safe_gate = true;

    // MoE
    int num_experts = 128;
    int num_experts_per_tok = 8;
    int n_group = 8;
    int topk_group = 4;
    int moe_intermediate_size = 512;
    int moe_shared_expert_intermediate_size = 512;
    int num_shared_experts = 1;
    float routed_scaling_factor = 2.5f;

    // Recover-LoRA
    bool lora_enabled = false;
    int lora_rank = 16;
    float lora_alpha = 32.0f;

    float rms_norm_eps = 1e-6f;
    int max_position_embeddings = 131072;
    int bos_token_id = 156891;
    int pad_token_id = 156892;
    int eos_token_id = 156895;

    bool is_mla_layer(int layer_idx) const noexcept {
        return ((layer_idx + 1) % layer_group_size == 0) ||
               (layer_idx >= (num_hidden_layers / layer_group_size) * layer_group_size);
    }
};

struct HmqManifest {
    uint32_t format_version = kHmqFormatVersion;
    std::string model_type = "qwen4_moe";
    QuantMode quant_mode = QuantMode::Affine6b8b;
    uint32_t group_size = kGroupSize;
    bool head_bf16 = false;
    uint64_t weights_file_bytes = 0; // weights.hmq (v1) or weights_base.hmq (v2)
    uint64_t delta_file_bytes = 0;   // weights_delta.hmq (v2 only; 0 in v1)
    uint64_t ple_file_bytes = 0;
    uint64_t embed_file_bytes = 0;   // Optional CPU-mmap embed.bin (0 = embed_tokens lives inside weights.hmq)
    Qwen4Config config;
    BailingConfig bailing_config;
    std::vector<HmqTensorEntry> tensors;

    // Lookup helper (built on load / rebuild_index)
    std::unordered_map<std::string, size_t> index;

    bool is_bailing() const noexcept {
        return model_type == "bailing_moe_v3";
    }

    bool is_progressive_v2() const noexcept {
        return format_version == kHmqFormatVersionV2 && delta_file_bytes > 0;
    }

    void rebuild_index();
    const HmqTensorEntry* find(const std::string& name) const noexcept;

    void save_to_file(const std::filesystem::path& path) const;
    static HmqManifest load_from_file(const std::filesystem::path& path);
};

Qwen4Config parse_qwen4_config_file(const std::filesystem::path& config_json_path);
BailingConfig parse_bailing_config_file(const std::filesystem::path& config_json_path);
// Detect model architecture from config.json ("bailing_moe_v3" or "qwen4_moe").
std::string detect_source_model_type(const std::filesystem::path& config_json_path);

} // namespace hm
