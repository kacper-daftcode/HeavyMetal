#pragma once

#include "hm/types.hpp"

#include <cstdint>
#include <filesystem>
#include <limits>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace hm {

enum class ModelArchitecture : uint8_t {
    Unknown = 0,
    Qwen4Moe = 1,
    BailingMoeV3 = 2,
    Dory2 = 3,
    NemoChonk = 4,
};

inline std::string_view model_architecture_name(ModelArchitecture arch) noexcept {
    switch (arch) {
        case ModelArchitecture::Qwen4Moe: return "qwen4_moe";
        case ModelArchitecture::BailingMoeV3: return "bailing_moe_v3";
        case ModelArchitecture::Dory2: return "dory2";
        case ModelArchitecture::NemoChonk: return "nemochonk";
        case ModelArchitecture::Unknown: return "unknown";
    }
    return "unknown";
}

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
    uint32_t group_size = 0;   // 64 for affine6/8/prog/rht_lm*/affine6_t_inline, 128 for affine4_g128/rht128_lm5, 0 otherwise
    uint32_t rht_seed = 0;     // Deterministic 1D RHT input sign seed (non-zero for RHT_LM3_G64 / RHT_LM2_G64 / RHT128_LM5_G128)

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

    bool is_rht128_lm5() const noexcept {
        return dtype == DType::RHT128_LM5_G128;
    }

    bool is_affine6_t_inline() const noexcept {
        return dtype == DType::AFFINE6_G64_T_INLINE;
    }

    bool is_mxfp4() const noexcept {
        return dtype == DType::MXFP4_G32 || dtype == DType::MXFP4_G32_T;
    }

    bool is_routed_expert() const noexcept {
        return role == "routed" || role == "mtp_routed" ||
               name.ends_with(".mlp.experts.gate_up_proj") || name.ends_with(".mlp.experts.down_proj") ||
               name.ends_with(".moe.experts_w1") || name.ends_with(".moe.experts_w2");
    }

    bool is_quantized() const noexcept {
        return dtype == DType::AFFINE4_G64 || dtype == DType::AFFINE6_G64 ||
               dtype == DType::AFFINE8_G64 || is_progressive() || is_rht_lloydmax() ||
               is_rht128_lm5() || is_affine6_t_inline() || is_mxfp4();
    }

    bool checked_numel(uint64_t& out) const noexcept {
        if (shape.empty()) return false;
        uint64_t n = 1;
        for (int64_t d : shape) {
            if (d <= 0) return false;
            const uint64_t ud = static_cast<uint64_t>(d);
            if (__builtin_mul_overflow(n, ud, &n)) return false;
        }
        if (n > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) return false;
        out = n;
        return true;
    }

    int64_t numel() const noexcept {
        uint64_t n = 0;
        return checked_numel(n) ? static_cast<int64_t>(n) : 0;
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

    // Dory2 compatibility mirror fields (0/false/empty for Qwen4; populated when manifest.is_dory2())
    int intermediate_size = 0;
    int linear_num_householder = 0;
    int n_input_layers = 0;
    int n_recurrent_layers = 0;
    int n_output_layers = 0;
    int n_recurrent_loops = 0;
    int loop_conditioning_hidden_size = 0;
    int loop_conditioning_max_loops = 0;
    int loop_adapter_rank = 0;
    bool loop_input_mixing = false;
    int converter_abi_version = 1;
    std::string content_blake3;
};

struct Dory2Config {
    int vocab_size = 131072;
    int hidden_size = 3072;
    bool tie_word_embeddings = false;
    float rms_norm_eps = 1e-5f;
    int max_position_embeddings = 262144;
    int bos_token_id = 1;
    int eos_token_id = 11;
    int pad_token_id = 11;
    std::vector<int> eos_token_ids = {2, 11}; // generation_config.json [</s>, <|im_end|>]

    int num_hidden_layers = 52;
    int num_attention_heads = 24;
    int num_key_value_heads = 8;
    int head_dim = 128;
    int intermediate_size = 12288;
    std::string hidden_act = "relu2";

    // Gated DeltaProduct (GDP) linear attention
    int linear_num_value_heads = 96;
    int linear_value_head_dim = 32;
    int linear_num_key_heads = 8;
    int linear_key_head_dim = 64;
    int linear_conv_kernel_dim = 4;
    int linear_num_householder = 3;

    // Elastic Latent Recurrence
    int n_input_layers = 14;
    int n_recurrent_layers = 24;
    int n_output_layers = 14;
    int n_recurrent_loops = 4;
    int loop_conditioning_hidden_size = 256;
    int loop_conditioning_max_loops = 4;
    int loop_adapter_rank = 256;
    bool loop_input_mixing = true;

    // Converter ABI & cache provenance (P0.5 / ABI v2 5b6b)
    int converter_abi_version = 1;
    std::string content_blake3;
    std::string rht_sign_algo;
    std::string lm5_codebook_id;
    std::string calibration_digest;

    // Explicit 0s so no Qwen4 defaults leak
    int vision_depth = 0;
    int mtp_num_hidden_layers = 0;

    std::vector<std::string> layer_types; // 52 entries: "linear_attention" | "full_attention" | "mlp"

    bool is_input_layer(int l) const noexcept { return l >= 0 && l < n_input_layers; }
    bool is_recurrent_layer(int l) const noexcept {
        return l >= n_input_layers && l < n_input_layers + n_recurrent_layers;
    }
    bool is_output_layer(int l) const noexcept {
        return l >= n_input_layers + n_recurrent_layers && l < num_hidden_layers;
    }
    bool has_loop_conditioning(int l) const noexcept {
        return l >= n_input_layers && l < num_hidden_layers;
    }
    int total_rec_lut_slots() const noexcept {
        return loop_conditioning_max_loops * (loop_conditioning_max_loops + 1) / 2;
    }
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

enum class NemoChonkMixerType : uint8_t {
    GDP = 0,
    DSA = 1,
};

enum class NemoChonkFfnType : uint8_t {
    NONE = 0,
    DENSE = 1,
    MOE = 2,
};

inline std::string_view nemochonk_mixer_name(NemoChonkMixerType t) noexcept {
    return (t == NemoChonkMixerType::DSA) ? "DSA" : "GDP";
}

inline std::string_view nemochonk_ffn_name(NemoChonkFfnType t) noexcept {
    switch (t) {
        case NemoChonkFfnType::NONE: return "NONE";
        case NemoChonkFfnType::DENSE: return "DENSE";
        case NemoChonkFfnType::MOE: return "MOE";
    }
    return "NONE";
}

struct NemoChonkConfig {
    // Core dimensions
    int dim = 3072;
    int n_sublayers = 72;
    int n_blocks = 40;
    int head_dim = 256;
    int hidden_dim = 12288;
    int n_heads = 16;
    int n_kv_heads = 1;
    float norm_eps = 1e-5f;
    int vocab_size = 262144;
    int max_position_embeddings = 1048576;
    bool tied_embeddings = false;
    bool unemb_logits_in_fp32 = true;
    float squared_relu_tanh_clamp_scale = 16.0f;

    // Hybrid pattern (72 chars) + parsed per-block arrays (40 blocks)
    std::string hybrid_layer_pattern =
        "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
    std::string dsa_sharing;
    std::vector<NemoChonkMixerType> block_mixer;
    std::vector<NemoChonkFfnType> block_ffn;
    std::vector<bool> block_has_indexer;
    std::vector<int> block_mixer_sublayer;
    std::vector<int> block_ffn_sublayer;

    // DSA (Sparse-MQA + Lightning Indexer)
    int dsa_topk = 2048;
    int dsa_n_heads = 4;
    int dsa_head_dim = 128;
    float dsa_norm_eps = 1e-6f;
    bool dsa_fp8_indexer = true;
    bool dsa_fp8_kv_cache = true;

    // Shortcut Latent MXFP4 MoE
    int moe_num_experts = 512;
    int moe_num_experts_per_tok = 10;
    float moe_routed_scale = 3.16f;
    int moe_expert_hidden_dim = 4096;
    int moe_num_shared_experts = 1;
    int moe_expert_latent_dim = 768;
    bool moe_shortcut_moe_pos1 = true;
    std::string moe_router_bias_space = "score";

    // Gated DeltaProduct (GDP)
    int gdp_n_qk_heads = 24;
    int gdp_n_v_heads = 24;
    int gdp_qk_head_dim = 128;
    int gdp_v_head_dim = 64;
    int gdp_conv_kernel_size = 4;
    int gdp_num_householder = 3;

    // 3-Stream WideResidual
    int wide_num_residuals = 3;
    float wide_max_forget = 0.1f;

    // Sequential MTP
    int mtp_n_layers = 1;
    int mtp_depth = 3;
    bool mtp_is_moe = true;
    bool mtp_shortcut_moe = true;
    int mtp_dsa_topk = 2048;
    int mtp_dsa_n_heads = 4;
    int mtp_dsa_head_dim = 128;
    float mtp_dsa_norm_eps = 1e-6f;
    bool mtp_dsa_fp8_indexer = true;
    bool mtp_dsa_fp8_kv_cache = false;

    // Pixtral Vision Encoder (lossless BF16 in vision.hmq)
    int vision_hidden_size = 2048;
    int vision_intermediate_size = 6144;
    int vision_num_hidden_layers = 30;
    int vision_num_attention_heads = 16;
    int vision_patch_size = 14;
    int vision_spatial_merge_size = 2;
    int vision_image_size = 1540;
    float vision_rope_theta = 10000.0f;
    int vision_image_token_id = 10;
    int vision_image_break_token_id = 12;
    int vision_image_end_token_id = 13;

    // Converter ABI v2 provenance
    int converter_abi_version = 2;
    std::string content_blake3;
    std::string rht_sign_algo;
    std::string lm5_codebook_id;
    std::string calibration_digest;

    // Parse hybrid_layer_pattern (+ optional dsa_sharing) into per-block arrays
    void rebuild_blocks_from_pattern();

    bool is_gdp_block(int b) const noexcept {
        return b >= 0 && static_cast<size_t>(b) < block_mixer.size() &&
               block_mixer[static_cast<size_t>(b)] == NemoChonkMixerType::GDP;
    }
    bool is_dsa_block(int b) const noexcept {
        return b >= 0 && static_cast<size_t>(b) < block_mixer.size() &&
               block_mixer[static_cast<size_t>(b)] == NemoChonkMixerType::DSA;
    }
    bool is_dense_ffn_block(int b) const noexcept {
        return b >= 0 && static_cast<size_t>(b) < block_ffn.size() &&
               block_ffn[static_cast<size_t>(b)] == NemoChonkFfnType::DENSE;
    }
    bool is_moe_block(int b) const noexcept {
        return b >= 0 && static_cast<size_t>(b) < block_ffn.size() &&
               block_ffn[static_cast<size_t>(b)] == NemoChonkFfnType::MOE;
    }
    bool has_ffn_block(int b) const noexcept {
        return b >= 0 && static_cast<size_t>(b) < block_ffn.size() &&
               block_ffn[static_cast<size_t>(b)] != NemoChonkFfnType::NONE;
    }
};

struct HmqManifest {
    uint32_t format_version = kHmqFormatVersion;
    uint32_t converter_abi_version = 1;
    std::string model_type = "qwen4_moe";
    QuantMode quant_mode = QuantMode::Affine6b8b;
    uint32_t group_size = kGroupSize;
    bool head_bf16 = false;
    uint64_t weights_file_bytes = 0; // weights.hmq (v1) or weights_base.hmq (v2)
    uint64_t delta_file_bytes = 0;   // weights_delta.hmq (v2 only; 0 in v1)
    uint64_t ple_file_bytes = 0;
    uint64_t embed_file_bytes = 0;   // Optional CPU-mmap embed.bin (0 = embed_tokens lives inside weights.hmq)
    uint64_t vision_file_bytes = 0;  // Optional separate BF16 vision.hmq (0 = no separate vision file)
    std::string vision_blake3;       // BLAKE3-256 hex of vision.hmq (empty if vision_file_bytes == 0)
    std::string content_blake3;      // BLAKE3 hex of config/params + tensor metadata + weights.hmq (P0.5)
    std::string rht_sign_algo;       // ABI v2 (5b6b): "hm_rht_sign_v1" (empty for ABI v1 / bf16)
    std::string lm5_codebook_id;     // ABI v2 (5b6b): "lm5_v1" (empty for ABI v1 / bf16)
    std::string calibration_digest;  // ABI v2 (5b6b): BLAKE3 hex of calib_manifest.json or "rtn_uncalibrated"
    Qwen4Config config;
    BailingConfig bailing_config;
    Dory2Config dory2_config;
    NemoChonkConfig nemochonk_config;
    std::vector<HmqTensorEntry> tensors;

    // Lookup helper (built on load / rebuild_index)
    std::unordered_map<std::string, size_t> index;

    // Explicit architecture dispatch (unknown architectures fail closed!)
    ModelArchitecture architecture() const noexcept {
        if (model_type == "qwen4_moe") return ModelArchitecture::Qwen4Moe;
        if (model_type == "bailing_moe_v3") return ModelArchitecture::BailingMoeV3;
        if (model_type == "dory2") return ModelArchitecture::Dory2;
        if (model_type == "nemochonk") return ModelArchitecture::NemoChonk;
        return ModelArchitecture::Unknown;
    }

    bool is_bailing() const noexcept {
        return architecture() == ModelArchitecture::BailingMoeV3;
    }

    bool is_dory2() const noexcept {
        return architecture() == ModelArchitecture::Dory2;
    }

    bool is_qwen4() const noexcept {
        return architecture() == ModelArchitecture::Qwen4Moe;
    }

    bool is_nemochonk() const noexcept {
        return architecture() == ModelArchitecture::NemoChonk;
    }

    bool is_progressive_v2() const noexcept {
        return format_version == kHmqFormatVersionV2 && delta_file_bytes > 0;
    }

    // Mirror Dory2 fields into `config` and force vision_depth=0, mtp_num_hidden_layers=0.
    void sync_dory2_compat_config() noexcept;

    // Mirror NemoChonk fields into `config` so generic tools see consistent metadata.
    void sync_nemochonk_compat_config() noexcept;

    void rebuild_index();
    const HmqTensorEntry* find(const std::string& name) const noexcept;

    // Strict fail-closed validation against backing files, binary HmqFileHeader(s),
    // exact dtype byte sizes, alignment, bounds, non-overlapping intervals, provenance,
    // and architecture-specific geometry/tensor catalog (called automatically by HmqModelLoader::load).
    void validate(const std::filesystem::path& model_dir) const;

    void save_to_file(const std::filesystem::path& path) const;
    static HmqManifest load_from_file(const std::filesystem::path& path);
};

Qwen4Config parse_qwen4_config_file(const std::filesystem::path& config_json_path);
BailingConfig parse_bailing_config_file(const std::filesystem::path& config_json_path);
Dory2Config parse_dory2_config_file(const std::filesystem::path& config_json_path);
NemoChonkConfig parse_nemochonk_params_file(const std::filesystem::path& params_json_path);
// Detect model architecture from config.json or params.json ("nemochonk", "dory2", "bailing_moe_v3", "qwen4_moe", or raw unknown).
std::string detect_source_model_type(const std::filesystem::path& config_json_path);
// Detect model architecture from a source checkpoint directory (checks config.json or params.json).
std::string detect_source_model_type_from_dir(const std::filesystem::path& src_dir);

} // namespace hm
