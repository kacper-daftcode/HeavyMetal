#include "hm/hmq_format.hpp"
#include "hm/json.hpp"
#include "hm/quant_spec.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace hm {
namespace {

uint64_t require_nonneg_u64(const JsonValue& v, const char* field_name) {
    if (!v.is_int()) {
        throw std::runtime_error(std::string("Manifest field '") + field_name + "' must be an integer");
    }
    const int64_t iv = v.as_int();
    if (iv < 0) {
        throw std::runtime_error(std::string("Manifest field '") + field_name + "' must be non-negative");
    }
    return static_cast<uint64_t>(iv);
}

uint32_t require_nonneg_u32(const JsonValue& v, const char* field_name) {
    const uint64_t u = require_nonneg_u64(v, field_name);
    if (u > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        throw std::runtime_error(std::string("Manifest field '") + field_name + "' overflows uint32");
    }
    return static_cast<uint32_t>(u);
}

bool is_valid_lower_hex64(std::string_view s) noexcept {
    if (s.size() != 64u) return false;
    for (char c : s) {
        const bool ok = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
        if (!ok) return false;
    }
    return true;
}

std::string_view normalize_exact_source_model_type(std::string_view s) noexcept {
    if (s == "dory2") return "dory2";
    if (s == "bailing_moe_v3") return "bailing_moe_v3";
    if (s == "qwen4_moe" || s == "qwen4_moe_text" ||
        s == "qwen3_5_moe" || s == "qwen3_5_moe_text") {
        return "qwen4_moe";
    }
    return {};
}

std::string_view exact_arch_class_to_model_type(std::string_view s) noexcept {
    if (s == "Dory2ForCausalLM") return "dory2";
    if (s == "BailingMoeV3ForCausalLM") return "bailing_moe_v3";
    if (s == "Qwen4MoeForConditionalGeneration" || s == "Qwen4MoeForCausalLM" ||
        s == "Qwen3_5MoeForConditionalGeneration" || s == "Qwen3_5MoeForCausalLM") {
        return "qwen4_moe";
    }
    return {};
}

bool config_looks_like_legacy_qwen4(const JsonValue* cfg) noexcept {
    if (!cfg || !cfg->is_object()) return false;
    const auto* ne = cfg->find("num_experts");
    if (!ne || !ne->is_int() || ne->as_int() <= 0) return false;
    const bool has_qwen4_marker =
        (cfg->find("indexer_budget") != nullptr) ||
        (cfg->find("ple_layer_id") != nullptr) ||
        (cfg->find("hc_count") != nullptr) ||
        (cfg->find("linear_key_head_dim") != nullptr && cfg->find("linear_num_value_heads") != nullptr);
    return has_qwen4_marker;
}

std::string format_shape(const std::vector<int64_t>& shape) {
    std::string out = "[";
    for (size_t i = 0; i < shape.size(); ++i) {
        if (i > 0) out += ",";
        out += std::to_string(shape[i]);
    }
    out += "]";
    return out;
}

// Recompute exact required byte sizes for data, scale/bias, and delta planes from dtype + shape.
void compute_exact_tensor_bytes(
    const HmqTensorEntry& t,
    uint32_t manifest_format_version,
    uint64_t& out_data_bytes,
    uint64_t& out_sb_bytes,
    uint64_t& out_delta_bytes,
    uint32_t& out_group_size
) {
    uint64_t numel = 0;
    if (!t.checked_numel(numel)) {
        throw std::runtime_error(
            "Invalid or overflowing shape for tensor '" + t.name + "': " + format_shape(t.shape));
    }

    auto checked_mul = [&](uint64_t a, uint64_t b, const char* what) -> uint64_t {
        uint64_t r = 0;
        if (__builtin_mul_overflow(a, b, &r)) {
            throw std::runtime_error(
                std::string("Integer overflow computing ") + what + " for tensor '" + t.name + "'");
        }
        return r;
    };

    out_data_bytes = 0;
    out_sb_bytes = 0;
    out_delta_bytes = 0;
    out_group_size = 0;

    switch (t.dtype) {
        case DType::BF16:
        case DType::FP16:
            out_data_bytes = checked_mul(numel, 2u, "data_bytes");
            return;
        case DType::FP32:
        case DType::UINT32:
            out_data_bytes = checked_mul(numel, 4u, "data_bytes");
            return;
        case DType::INT64:
            out_data_bytes = checked_mul(numel, 8u, "data_bytes");
            return;
        case DType::AFFINE4_G128: {
            if (t.shape.back() % 128 != 0) {
                throw std::runtime_error(
                    "AFFINE4_G128 tensor '" + t.name + "' last dim " +
                    std::to_string(t.shape.back()) + " is not divisible by 128");
            }
            const uint64_t groups = numel / 128u;
            out_data_bytes = checked_mul(groups, kPleQ4RowBytes, "data_bytes");
            out_group_size = 128u;
            return;
        }
        case DType::RHT128_LM5_G128: {
            if (t.shape.size() != 2 || (t.shape[1] % static_cast<int64_t>(kRhtLm5GroupSize)) != 0) {
                throw std::runtime_error(
                    "RHT128_LM5_G128 tensor '" + t.name + "' has invalid shape " + format_shape(t.shape));
            }
            const uint64_t groups = numel / kRhtLm5GroupSize;
            out_group_size = kRhtLm5GroupSize;
            out_data_bytes = checked_mul(groups, kRhtLm5GroupBytes, "data_bytes");
            out_sb_bytes = checked_mul(groups, sizeof(uint16_t), "sb_bytes");
            return;
        }
        case DType::AFFINE6_G64_T_INLINE: {
            if (t.shape.size() != 2 || (t.shape[0] % static_cast<int64_t>(kAffine6TInlineTileRows)) != 0) {
                throw std::runtime_error(
                    "AFFINE6_G64_T_INLINE tensor '" + t.name + "' has invalid shape " + format_shape(t.shape));
            }
            const uint64_t n_tiles = static_cast<uint64_t>(t.shape[0]) / kAffine6TInlineTileRows;
            const uint64_t k_cols = static_cast<uint64_t>(t.shape[1]);
            const uint64_t total_tiles = checked_mul(k_cols, n_tiles, "tile_count");
            out_group_size = kGroupSize;
            out_data_bytes = checked_mul(total_tiles, kAffine6TInlineTileBytes, "data_bytes");
            out_sb_bytes = 0;
            return;
        }
        case DType::AFFINE4_G64:
        case DType::AFFINE6_G64:
        case DType::AFFINE8_G64:
        case DType::AFFINE6_PROG_G64:
        case DType::AFFINE8_PROG_G64:
        case DType::RHT_LM3_G64:
        case DType::RHT_LM2_G64: {
            if (t.shape.size() < 2 || (t.shape.back() % static_cast<int64_t>(kGroupSize)) != 0) {
                throw std::runtime_error(
                    "Quantized g=64 tensor '" + t.name + "' has invalid shape " + format_shape(t.shape));
            }
            const uint64_t groups = numel / kGroupSize;
            out_group_size = kGroupSize;
            switch (t.dtype) {
                case DType::AFFINE4_G64:
                    out_data_bytes = checked_mul(groups, kAffine4GroupBytes, "data_bytes");
                    out_sb_bytes = checked_mul(groups, sizeof(AffineScaleBias), "sb_bytes");
                    return;
                case DType::AFFINE6_G64:
                    out_data_bytes = checked_mul(groups, kAffine6GroupBytes, "data_bytes");
                    out_sb_bytes = checked_mul(groups, sizeof(AffineScaleBias), "sb_bytes");
                    return;
                case DType::AFFINE8_G64:
                    out_data_bytes = checked_mul(groups, kAffine8GroupBytes, "data_bytes");
                    out_sb_bytes = checked_mul(groups, sizeof(AffineScaleBias), "sb_bytes");
                    return;
                case DType::AFFINE6_PROG_G64:
                    if (manifest_format_version != kHmqFormatVersionV2) {
                        throw std::runtime_error(
                            "Progressive tensor '" + t.name + "' requires HMQ format_version 2");
                    }
                    out_data_bytes = checked_mul(groups, kAffine4GroupBytes, "data_bytes");
                    out_sb_bytes = checked_mul(groups, sizeof(AffineScaleBias), "sb_bytes");
                    out_delta_bytes = checked_mul(groups, kAffine2GroupBytes, "delta_bytes");
                    return;
                case DType::AFFINE8_PROG_G64:
                    if (manifest_format_version != kHmqFormatVersionV2) {
                        throw std::runtime_error(
                            "Progressive tensor '" + t.name + "' requires HMQ format_version 2");
                    }
                    out_data_bytes = checked_mul(groups, kAffine4GroupBytes, "data_bytes");
                    out_sb_bytes = checked_mul(groups, sizeof(AffineScaleBias), "sb_bytes");
                    out_delta_bytes = checked_mul(groups, kAffine4GroupBytes, "delta_bytes");
                    return;
                case DType::RHT_LM3_G64:
                    out_data_bytes = checked_mul(groups, kRhtLm3GroupBytes, "data_bytes");
                    out_sb_bytes = checked_mul(groups, sizeof(bf16_t), "sb_bytes");
                    return;
                case DType::RHT_LM2_G64:
                    out_data_bytes = checked_mul(groups, kAffine2GroupBytes, "data_bytes");
                    out_sb_bytes = checked_mul(groups, sizeof(bf16_t), "sb_bytes");
                    return;
                default:
                    break;
            }
            break;
        }
    }
    throw std::runtime_error("Unsupported dtype in tensor '" + t.name + "'");
}

void validate_hmq_binary_header(
    const std::filesystem::path& file_path,
    uint64_t actual_disk_size,
    uint32_t expected_version,
    uint32_t expected_group_size,
    QuantMode expected_quant_mode,
    uint64_t expected_tensor_count
) {
    if (actual_disk_size < sizeof(HmqFileHeader)) {
        throw std::runtime_error(
            "HMQ file too small for 64-byte header: " + file_path.string() +
            " (" + std::to_string(actual_disk_size) + " bytes)");
    }
    std::ifstream ifs(file_path, std::ios::binary);
    if (!ifs) {
        throw std::runtime_error("Cannot open HMQ file for header validation: " + file_path.string());
    }
    HmqFileHeader hdr{};
    if (!ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr))) {
        throw std::runtime_error("Failed reading 64-byte HMQ header: " + file_path.string());
    }
    const char* expected_magic = (expected_version == kHmqFormatVersionV2) ? kHmqMagicV2 : kHmqMagic;
    if (std::memcmp(hdr.magic, expected_magic, sizeof(hdr.magic)) != 0) {
        throw std::runtime_error("Invalid HMQ magic in binary header: " + file_path.string());
    }
    if (hdr.version != expected_version) {
        throw std::runtime_error(
            "HMQ header version mismatch in " + file_path.string() + ": header=" +
            std::to_string(hdr.version) + ", manifest=" + std::to_string(expected_version));
    }
    if (hdr.group_size != expected_group_size) {
        throw std::runtime_error(
            "HMQ header group_size mismatch in " + file_path.string() + ": header=" +
            std::to_string(hdr.group_size) + ", manifest=" + std::to_string(expected_group_size));
    }
    if (hdr.quant_mode != static_cast<uint32_t>(expected_quant_mode)) {
        throw std::runtime_error(
            "HMQ header quant_mode mismatch in " + file_path.string() + ": header=" +
            std::to_string(hdr.quant_mode) + ", manifest=" +
            std::to_string(static_cast<uint32_t>(expected_quant_mode)));
    }
    if (hdr.tensor_align != static_cast<uint32_t>(kTensorAlign)) {
        throw std::runtime_error(
            "HMQ header tensor_align mismatch in " + file_path.string() + ": header=" +
            std::to_string(hdr.tensor_align) + ", expected=" + std::to_string(kTensorAlign));
    }
    if (hdr.tensor_count != expected_tensor_count) {
        throw std::runtime_error(
            "HMQ header tensor_count mismatch in " + file_path.string() + ": header=" +
            std::to_string(hdr.tensor_count) + ", manifest=" + std::to_string(expected_tensor_count));
    }
    if (hdr.payload_bytes != actual_disk_size) {
        throw std::runtime_error(
            "HMQ header payload_bytes mismatch in " + file_path.string() + ": header=" +
            std::to_string(hdr.payload_bytes) + ", disk=" + std::to_string(actual_disk_size));
    }
}

void validate_dory2_geometry_and_catalog(const HmqManifest& m) {
    const auto& dc = m.dory2_config;
    if (m.format_version != kHmqFormatVersion) {
        throw std::runtime_error("Dory2 manifest requires HMQ format_version == 1");
    }
    const QuantMode mode = m.quant_mode;
    if (mode != QuantMode::BF16 &&
        mode != QuantMode::Affine8bAll &&
        mode != QuantMode::Affine6b8b &&
        mode != QuantMode::Dory6b8bV6 &&
        mode != QuantMode::Affine4b &&
        mode != QuantMode::Dory5b6b) {
        throw std::runtime_error(
            "Unsupported Dory2 quant_mode: " + std::string(quant_mode_name(mode)));
    }
    const bool is_5b6b = (mode == QuantMode::Dory5b6b);
    const uint32_t expected_abi = is_5b6b ? 2u : 1u;
    if (m.converter_abi_version != expected_abi ||
        dc.converter_abi_version != static_cast<int>(expected_abi)) {
        throw std::runtime_error(
            "Unsupported Dory2 converter_abi_version: root=" + std::to_string(m.converter_abi_version) +
            ", config=" + std::to_string(dc.converter_abi_version) +
            " for quant_mode=" + std::string(quant_mode_name(mode)) +
            " (expected " + std::to_string(expected_abi) + ")");
    }
    if (is_5b6b) {
        if (m.rht_sign_algo != "hm_rht_sign_v1") {
            throw std::runtime_error(
                "Dory2 5b6b manifest requires rht_sign_algo == 'hm_rht_sign_v1' (got '" +
                m.rht_sign_algo + "')");
        }
        if (m.lm5_codebook_id != "lm5_v1") {
            throw std::runtime_error(
                "Dory2 5b6b manifest requires lm5_codebook_id == 'lm5_v1' (got '" +
                m.lm5_codebook_id + "')");
        }
        if (m.calibration_digest != "rtn_uncalibrated" && !is_valid_lower_hex64(m.calibration_digest)) {
            throw std::runtime_error(
                "Dory2 5b6b manifest requires calibration_digest to be a 64-lowercase-hex BLAKE3 digest "
                "or 'rtn_uncalibrated' (got '" + m.calibration_digest + "')");
        }
        if (m.rht_sign_algo != dc.rht_sign_algo ||
            m.lm5_codebook_id != dc.lm5_codebook_id ||
            m.calibration_digest != dc.calibration_digest) {
            throw std::runtime_error(
                "Dory2 5b6b manifest provenance mismatch between root and dory2_config");
        }
    } else {
        if (!m.rht_sign_algo.empty() || !m.lm5_codebook_id.empty() || !m.calibration_digest.empty()) {
            throw std::runtime_error(
                "Dory2 ABI v1 manifest must not set rht_sign_algo, lm5_codebook_id, or calibration_digest");
        }
    }
    if (m.delta_file_bytes != 0 || m.ple_file_bytes != 0) {
        throw std::runtime_error("Dory2 manifest must have delta_file_bytes == 0 and ple_file_bytes == 0");
    }
    if (dc.vision_depth != 0 || dc.mtp_num_hidden_layers != 0) {
        throw std::runtime_error("Dory2 manifest must have vision_depth == 0 and mtp_num_hidden_layers == 0");
    }
    if (dc.num_hidden_layers != 52 ||
        dc.n_input_layers != 14 ||
        dc.n_recurrent_layers != 24 ||
        dc.n_output_layers != 14 ||
        (dc.n_input_layers + dc.n_recurrent_layers + dc.n_output_layers) != dc.num_hidden_layers) {
        throw std::runtime_error(
            "Invalid Dory2 layer geometry: num_hidden_layers=" + std::to_string(dc.num_hidden_layers) +
            ", blocks=(" + std::to_string(dc.n_input_layers) + "," +
            std::to_string(dc.n_recurrent_layers) + "," + std::to_string(dc.n_output_layers) + ")");
    }
    if (dc.hidden_size != 3072 || dc.intermediate_size != 12288 || dc.vocab_size != 131072) {
        throw std::runtime_error(
            "Invalid Dory2 model dimensions: hidden_size=" + std::to_string(dc.hidden_size) +
            ", intermediate_size=" + std::to_string(dc.intermediate_size) +
            ", vocab_size=" + std::to_string(dc.vocab_size));
    }
    if (dc.num_attention_heads != 24 || dc.num_key_value_heads != 8 || dc.head_dim != 128) {
        throw std::runtime_error("Invalid Dory2 GQA geometry (expected 24Q/8KV x 128)");
    }
    if (dc.linear_num_value_heads != 96 || dc.linear_value_head_dim != 32 ||
        dc.linear_num_key_heads != 8 || dc.linear_key_head_dim != 64 ||
        dc.linear_conv_kernel_dim != 4 || dc.linear_num_householder != 3) {
        throw std::runtime_error("Invalid Dory2 GDP linear attention geometry");
    }
    if (dc.loop_conditioning_hidden_size != 256 ||
        dc.loop_conditioning_max_loops != 4 ||
        dc.n_recurrent_loops != 4 ||
        dc.loop_adapter_rank != 256) {
        throw std::runtime_error("Invalid Dory2 loop conditioning geometry");
    }
    if (!std::isfinite(dc.rms_norm_eps) || dc.rms_norm_eps <= 0.0f) {
        throw std::runtime_error("Invalid Dory2 rms_norm_eps");
    }
    if (dc.hidden_act != "relu2") {
        throw std::runtime_error("Invalid Dory2 hidden_act '" + dc.hidden_act + "' (expected 'relu2')");
    }
    if (!dc.loop_input_mixing) {
        throw std::runtime_error("Invalid Dory2 loop_input_mixing (expected true)");
    }
    if (static_cast<int>(dc.layer_types.size()) != dc.num_hidden_layers) {
        throw std::runtime_error("Invalid Dory2 layer_types count");
    }
    if (dc.layer_types[37] != "linear_attention") {
        throw std::runtime_error(
            "Invalid Dory2 layer_types[37]='" + dc.layer_types[37] +
            "' (expected canonical 'linear_attention' for concurrent out_proj || state_update.proj)");
    }

    if (mode == QuantMode::BF16 && !m.head_bf16) {
        throw std::runtime_error("Dory2 bf16 manifest must have head_bf16 == true");
    }

    const bool is_bf16 = (mode == QuantMode::BF16);
    const DType dt_mlp = is_bf16 ? DType::BF16
                       : (mode == QuantMode::Affine8bAll) ? DType::AFFINE8_G64
                       : (mode == QuantMode::Affine4b) ? DType::AFFINE4_G64
                       : DType::AFFINE6_G64;
    const DType dt_dense = is_bf16 ? DType::BF16 : DType::AFFINE8_G64;
    const DType dt_attn = is_bf16 ? DType::BF16 : DType::AFFINE8_G64;
    const DType dt_adapter = is_bf16 ? DType::BF16 : DType::AFFINE8_G64;
    const DType dt_head = (is_bf16 || m.head_bf16) ? DType::BF16
                        : is_5b6b ? DType::AFFINE6_G64
                        : DType::AFFINE8_G64;

    const int64_t V = dc.vocab_size;                       // 131072
    const int64_t D = dc.hidden_size;                      // 3072
    const int64_t D_ff = dc.intermediate_size;             // 12288
    const int64_t H_q = dc.num_attention_heads;            // 24
    const int64_t H_kv = dc.num_key_value_heads;           // 8
    const int64_t d_attn = dc.head_dim;                    // 128
    const int64_t H_V = dc.linear_num_value_heads;         // 96
    const int64_t d_V = dc.linear_value_head_dim;          // 32
    const int64_t D_V = H_V * d_V;                         // 3072
    const int64_t H_K = dc.linear_num_key_heads;           // 8
    const int64_t d_K = dc.linear_key_head_dim;            // 64
    const int64_t D_K = H_K * d_K;                         // 512
    const int64_t M = dc.linear_num_householder;           // 3
    const int64_t W_conv = dc.linear_conv_kernel_dim;      // 4
    const int64_t D_conv = M * D_V + (M + 1) * D_K;        // 11264
    const int64_t R = dc.loop_adapter_rank;                // 256
    const int64_t K_max = dc.loop_conditioning_max_loops;  // 4
    const int64_t rec_slots = dc.total_rec_lut_slots();    // 10

    size_t expected_tensor_count = 0;
    size_t count_lm5 = 0;
    size_t count_a6 = 0;
    size_t count_a6t = 0;
    size_t count_bf16 = 0;

    auto require_tensor = [&](const std::string& name,
                              DType expected_dtype,
                              std::initializer_list<int64_t> expected_shape,
                              std::initializer_list<int64_t> expected_splits = {},
                              uint32_t expected_rht_seed = 0u) {
        ++expected_tensor_count;
        const HmqTensorEntry* e = m.find(name);
        if (!e) {
            throw std::runtime_error("Dory2 manifest missing required tensor: " + name);
        }
        if (e->dtype != expected_dtype) {
            throw std::runtime_error(
                "Dory2 tensor '" + name + "' dtype mismatch: got " +
                std::string(dtype_name(e->dtype)) + ", expected " +
                std::string(dtype_name(expected_dtype)) + " for quant_mode=" +
                std::string(quant_mode_name(mode)));
        }
        const std::vector<int64_t> exp_sh(expected_shape);
        if (e->shape != exp_sh) {
            throw std::runtime_error(
                "Dory2 tensor '" + name + "' shape mismatch: got " +
                format_shape(e->shape) + ", expected " + format_shape(exp_sh));
        }
        if (e->rht_seed != expected_rht_seed) {
            throw std::runtime_error(
                "Dory2 tensor '" + name + "' rht_seed mismatch: got " +
                std::to_string(e->rht_seed) + ", expected " + std::to_string(expected_rht_seed));
        }
        if (expected_splits.size() > 0) {
            if (e->splits.size() != expected_splits.size()) {
                throw std::runtime_error(
                    "Dory2 fused tensor '" + name + "' split count mismatch: got " +
                    std::to_string(e->splits.size()) + ", expected " +
                    std::to_string(expected_splits.size()));
            }
            size_t si = 0;
            for (int64_t exp_dim0 : expected_splits) {
                if (e->splits[si].dim0_size != exp_dim0) {
                    throw std::runtime_error(
                        "Dory2 fused tensor '" + name + "' split[" + std::to_string(si) +
                        "] dim0 mismatch: got " + std::to_string(e->splits[si].dim0_size) +
                        ", expected " + std::to_string(exp_dim0));
                }
                ++si;
            }
        }
        if (e->dtype == DType::RHT128_LM5_G128) ++count_lm5;
        else if (e->dtype == DType::AFFINE6_G64) ++count_a6;
        else if (e->dtype == DType::AFFINE6_G64_T_INLINE) ++count_a6t;
        else if (e->dtype == DType::BF16) ++count_bf16;
    };

    // Global tensors (8)
    require_tensor("model.embed_tokens.weight", DType::BF16, {V, D});
    require_tensor("lm_head.weight", dt_head, {V, D});
    require_tensor("model.norm_f.weight", DType::BF16, {D});
    require_tensor("model.loop_seam.entry_norm.weight", DType::BF16, {D});
    require_tensor("model.state_update.proj.weight", DType::BF16, {D, D});
    require_tensor("model.state_update.proj.bias", DType::BF16, {D});
    require_tensor("model.state_update.base_alpha_raw", DType::BF16, {D});
    require_tensor("model.loop_seam.lut", DType::BF16, {rec_slots, 4, D});

    // All 52 layers + canonical block layer-type distribution check
    int in_gdp = 0, in_gqa = 0, rec_gdp = 0, rec_gqa = 0, out_gdp = 0, out_gqa = 0;
    for (int l = 0; l < dc.num_hidden_layers; ++l) {
        const std::string p = "model.layers." + std::to_string(l) + ".";
        const std::string& lt = dc.layer_types[static_cast<size_t>(l)];
        const bool is_rec = dc.is_recurrent_layer(l);
        require_tensor(p + "norm.weight", DType::BF16, {D});

        if (lt == "linear_attention") {
            if (dc.is_input_layer(l)) ++in_gdp;
            else if (is_rec) ++rec_gdp;
            else ++out_gdp;
            if (mode == QuantMode::Dory6b8bV6) {
                require_tensor(p + "mixer.v_proj.weight", DType::AFFINE6_G64, {M * D_V, D});
                require_tensor(p + "mixer.kqz_proj.weight", DType::AFFINE8_G64,
                               {M * D_K + D_K + D_V, D}, {M * D_K, D_K, D_V});
                require_tensor(p + "mixer.out_proj.weight", dt_dense, {D, D_V});
            } else if (is_5b6b) {
                const DType dt_l = is_rec ? DType::RHT128_LM5_G128 : DType::AFFINE6_G64;
                const uint32_t seed_in = is_rec ? dory2_rht128_seed(l, Dory2RhtSite::MixerIn) : 0u;
                const uint32_t seed_out = is_rec ? dory2_rht128_seed(l, Dory2RhtSite::MixerOut) : 0u;
                require_tensor(p + "mixer.vkqz_proj.weight", dt_l,
                               {M * D_V + M * D_K + D_K + D_V, D}, {M * D_V, M * D_K, D_K, D_V}, seed_in);
                require_tensor(p + "mixer.out_proj.weight", dt_l, {D, D_V}, {}, seed_out);
            } else {
                require_tensor(p + "mixer.vkqz_proj.weight", dt_dense,
                               {M * D_V + M * D_K + D_K + D_V, D}, {M * D_V, M * D_K, D_K, D_V});
                require_tensor(p + "mixer.out_proj.weight", dt_dense, {D, D_V});
            }
            require_tensor(p + "mixer.ab_proj.weight", DType::BF16, {H_V + M * H_V, D}, {H_V, M * H_V});
            require_tensor(p + "mixer.conv1d.weight", DType::BF16, {D_conv, W_conv});
            require_tensor(p + "mixer.A_log", DType::BF16, {H_V});
            require_tensor(p + "mixer.dt_bias", DType::BF16, {H_V});
            require_tensor(p + "mixer.norm.weight", DType::BF16, {D_V});
        } else if (lt == "full_attention") {
            if (dc.is_input_layer(l)) ++in_gqa;
            else if (is_rec) ++rec_gqa;
            else ++out_gqa;
            const DType dt_l = is_5b6b ? (is_rec ? DType::RHT128_LM5_G128 : DType::AFFINE6_G64) : dt_attn;
            const uint32_t seed_in = (is_5b6b && is_rec) ? dory2_rht128_seed(l, Dory2RhtSite::MixerIn) : 0u;
            const uint32_t seed_out = (is_5b6b && is_rec) ? dory2_rht128_seed(l, Dory2RhtSite::MixerOut) : 0u;
            require_tensor(p + "mixer.qkv_proj.weight", dt_l,
                           {(H_q + 2 * H_kv) * d_attn, D},
                           {H_q * d_attn, H_kv * d_attn, H_kv * d_attn}, seed_in);
            require_tensor(p + "mixer.o_proj.weight", dt_l, {D, H_q * d_attn}, {}, seed_out);
        } else if (lt == "mlp") {
            if (is_5b6b) {
                const DType dt_up = is_rec ? DType::RHT128_LM5_G128 : DType::AFFINE6_G64;
                const uint32_t seed_up = is_rec ? dory2_rht128_seed(l, Dory2RhtSite::MixerIn) : 0u;
                require_tensor(p + "mixer.up_proj.weight", dt_up, {D_ff, D}, {}, seed_up);
                require_tensor(p + "mixer.down_proj.weight", DType::AFFINE6_G64_T_INLINE, {D, D_ff}, {}, 0u);
            } else {
                require_tensor(p + "mixer.up_proj.weight", dt_mlp, {D_ff, D});
                require_tensor(p + "mixer.down_proj.weight", dt_mlp, {D, D_ff});
            }
        } else {
            throw std::runtime_error("Unknown Dory2 layer_type at layer " + std::to_string(l) + ": " + lt);
        }

        if (dc.has_loop_conditioning(l)) {
            const int64_t n_slots = dc.is_output_layer(l) ? K_max : rec_slots;
            const DType dt_ad = is_5b6b ? (is_rec ? DType::RHT128_LM5_G128 : DType::AFFINE6_G64) : dt_adapter;
            const uint32_t seed_dn = (is_5b6b && is_rec) ? dory2_rht128_seed(l, Dory2RhtSite::AdapterDown) : 0u;
            const uint32_t seed_up = (is_5b6b && is_rec) ? dory2_rht128_seed(l, Dory2RhtSite::AdapterUp) : 0u;
            require_tensor(p + "loop_conditioning.down_proj.weight", dt_ad, {R, D}, {}, seed_dn);
            require_tensor(p + "loop_conditioning.up_proj.weight", dt_ad, {D, R}, {}, seed_up);
            require_tensor(p + "loop_cond.lut", DType::BF16, {n_slots, 3, D});
            require_tensor(p + "loop_cond.agate_lut", DType::BF16, {n_slots, R});
        }
    }

    if (in_gdp != 6 || rec_gdp != 11 || out_gdp != 6 ||
        in_gqa != 2 || rec_gqa != 3 || out_gqa != 1) {
        throw std::runtime_error(
            "Invalid Dory2 block layer-type distribution: GDP=(" +
            std::to_string(in_gdp) + "," + std::to_string(rec_gdp) + "," + std::to_string(out_gdp) +
            "), GQA=(" + std::to_string(in_gqa) + "," + std::to_string(rec_gqa) + "," +
            std::to_string(out_gqa) + ")");
    }

    if (m.tensors.size() != expected_tensor_count) {
        throw std::runtime_error(
            "Dory2 manifest tensor count mismatch: got " + std::to_string(m.tensors.size()) +
            ", expected exact catalog count " + std::to_string(expected_tensor_count) +
            " for quant_mode=" + std::string(quant_mode_name(mode)));
    }

    if (is_5b6b) {
        const size_t exp_a6 = m.head_bf16 ? 71u : 72u;
        const size_t exp_bf16 = m.head_bf16 ? 251u : 250u;
        if (expected_tensor_count != 431u || count_lm5 != 86u || count_a6t != 23u ||
            count_a6 != exp_a6 || count_bf16 != exp_bf16) {
            throw std::runtime_error(
                "Dory2 5b6b catalog dtype count invariant failed: total=" +
                std::to_string(expected_tensor_count) + " lm5=" + std::to_string(count_lm5) +
                " a6=" + std::to_string(count_a6) + " a6_t=" + std::to_string(count_a6t) +
                " bf16=" + std::to_string(count_bf16));
        }
    }
}

std::string read_text_file(const std::filesystem::path& path) {
    std::ifstream ifs(path);
    if (!ifs) throw std::runtime_error("Cannot open file for reading: " + path.string());
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

JsonValue serialize_config(const Qwen4Config& c) {
    JsonValue o = JsonValue::object();
    o.set("num_hidden_layers", c.num_hidden_layers);
    o.set("hidden_size", c.hidden_size);
    o.set("vocab_size", c.vocab_size);
    o.set("hc_count", c.hc_count);
    o.set("hc_lowrank", c.hc_lowrank);
    o.set("num_attention_heads", c.num_attention_heads);
    o.set("num_key_value_heads", c.num_key_value_heads);
    o.set("head_dim", c.head_dim);
    o.set("partial_rotary_factor", static_cast<double>(c.partial_rotary_factor));
    o.set("rope_theta", c.rope_theta);
    o.set("indexer_budget", c.indexer_budget);
    o.set("indexer_compress_ratio", c.indexer_compress_ratio);
    o.set("indexer_head_dim", c.indexer_head_dim);
    o.set("indexer_kv_heads", c.indexer_kv_heads);
    o.set("indexer_n_heads", c.indexer_n_heads);
    o.set("linear_conv_kernel_dim", c.linear_conv_kernel_dim);
    o.set("linear_key_head_dim", c.linear_key_head_dim);
    o.set("linear_num_key_heads", c.linear_num_key_heads);
    o.set("linear_num_value_heads", c.linear_num_value_heads);
    o.set("linear_value_head_dim", c.linear_value_head_dim);
    o.set("num_experts", c.num_experts);
    o.set("num_experts_per_tok", c.num_experts_per_tok);
    o.set("moe_intermediate_size", c.moe_intermediate_size);
    o.set("shared_expert_intermediate_size", c.shared_expert_intermediate_size);
    o.set("ple_layer_id", c.ple_layer_id);
    o.set("ple_embed_dim", c.ple_embed_dim);
    o.set("ple_conv_kernel_size", c.ple_conv_kernel_size);
    o.set("ngram_size", c.ngram_size);
    o.set("heads_per_ngram", c.heads_per_ngram);
    o.set("split_ngram_parts", c.split_ngram_parts);
    o.set("mtp_num_hidden_layers", c.mtp_num_hidden_layers);
    o.set("vision_depth", c.vision_depth);
    o.set("vision_hidden_size", c.vision_hidden_size);
    o.set("vision_intermediate_size", c.vision_intermediate_size);
    o.set("vision_num_heads", c.vision_num_heads);
    o.set("vision_patch_size", c.vision_patch_size);
    o.set("vision_spatial_merge_size", c.vision_spatial_merge_size);
    o.set("vision_temporal_patch_size", c.vision_temporal_patch_size);
    o.set("rms_norm_eps", static_cast<double>(c.rms_norm_eps));
    o.set("max_position_embeddings", c.max_position_embeddings);
    JsonValue lt = JsonValue::array();
    for (const auto& s : c.layer_types) lt.push_back(s);
    o.set("layer_types", std::move(lt));
    return o;
}

Qwen4Config deserialize_config(const JsonValue& o) {
    Qwen4Config c;
    auto gi = [&](const char* k, int def) {
        if (const auto* v = o.find(k)) return static_cast<int>(v->as_int());
        return def;
    };
    auto gd = [&](const char* k, double def) {
        if (const auto* v = o.find(k)) return v->as_double();
        return def;
    };
    c.num_hidden_layers = gi("num_hidden_layers", c.num_hidden_layers);
    c.hidden_size = gi("hidden_size", c.hidden_size);
    c.vocab_size = gi("vocab_size", c.vocab_size);
    c.hc_count = gi("hc_count", c.hc_count);
    c.hc_lowrank = gi("hc_lowrank", c.hc_lowrank);
    c.num_attention_heads = gi("num_attention_heads", c.num_attention_heads);
    c.num_key_value_heads = gi("num_key_value_heads", c.num_key_value_heads);
    c.head_dim = gi("head_dim", c.head_dim);
    c.partial_rotary_factor = static_cast<float>(gd("partial_rotary_factor", c.partial_rotary_factor));
    c.rope_theta = gd("rope_theta", c.rope_theta);
    c.indexer_budget = gi("indexer_budget", c.indexer_budget);
    c.indexer_compress_ratio = gi("indexer_compress_ratio", c.indexer_compress_ratio);
    c.indexer_head_dim = gi("indexer_head_dim", c.indexer_head_dim);
    c.indexer_kv_heads = gi("indexer_kv_heads", c.indexer_kv_heads);
    c.indexer_n_heads = gi("indexer_n_heads", c.indexer_n_heads);
    c.linear_conv_kernel_dim = gi("linear_conv_kernel_dim", c.linear_conv_kernel_dim);
    c.linear_key_head_dim = gi("linear_key_head_dim", c.linear_key_head_dim);
    c.linear_num_key_heads = gi("linear_num_key_heads", c.linear_num_key_heads);
    c.linear_num_value_heads = gi("linear_num_value_heads", c.linear_num_value_heads);
    c.linear_value_head_dim = gi("linear_value_head_dim", c.linear_value_head_dim);
    c.num_experts = gi("num_experts", c.num_experts);
    c.num_experts_per_tok = gi("num_experts_per_tok", c.num_experts_per_tok);
    c.moe_intermediate_size = gi("moe_intermediate_size", c.moe_intermediate_size);
    c.shared_expert_intermediate_size = gi("shared_expert_intermediate_size", c.shared_expert_intermediate_size);
    c.ple_layer_id = gi("ple_layer_id", c.ple_layer_id);
    c.ple_embed_dim = gi("ple_embed_dim", c.ple_embed_dim);
    c.ple_conv_kernel_size = gi("ple_conv_kernel_size", c.ple_conv_kernel_size);
    c.ngram_size = gi("ngram_size", c.ngram_size);
    c.heads_per_ngram = gi("heads_per_ngram", c.heads_per_ngram);
    c.split_ngram_parts = gi("split_ngram_parts", c.split_ngram_parts);
    c.mtp_num_hidden_layers = gi("mtp_num_hidden_layers", c.mtp_num_hidden_layers);
    c.vision_depth = gi("vision_depth", c.vision_depth);
    c.vision_hidden_size = gi("vision_hidden_size", c.vision_hidden_size);
    c.vision_intermediate_size = gi("vision_intermediate_size", c.vision_intermediate_size);
    c.vision_num_heads = gi("vision_num_heads", c.vision_num_heads);
    c.vision_patch_size = gi("vision_patch_size", c.vision_patch_size);
    c.vision_spatial_merge_size = gi("vision_spatial_merge_size", c.vision_spatial_merge_size);
    c.vision_temporal_patch_size = gi("vision_temporal_patch_size", c.vision_temporal_patch_size);
    c.rms_norm_eps = static_cast<float>(gd("rms_norm_eps", c.rms_norm_eps));
    c.max_position_embeddings = gi("max_position_embeddings", c.max_position_embeddings);
    if (const auto* lt = o.find("layer_types")) {
        c.layer_types.clear();
        for (const auto& item : lt->as_array()) {
            c.layer_types.push_back(item.as_string());
        }
    }
    return c;
}

JsonValue serialize_bailing_config(const BailingConfig& c) {
    JsonValue o = JsonValue::object();
    o.set("num_hidden_layers", c.num_hidden_layers);
    o.set("hidden_size", c.hidden_size);
    o.set("intermediate_size", c.intermediate_size);
    o.set("vocab_size", c.vocab_size);
    o.set("first_k_dense_replace", c.first_k_dense_replace);
    o.set("layer_group_size", c.layer_group_size);
    o.set("num_attention_heads", c.num_attention_heads);
    o.set("num_key_value_heads", c.num_key_value_heads);
    o.set("head_dim", c.head_dim);
    o.set("q_lora_rank", c.q_lora_rank);
    o.set("kv_lora_rank", c.kv_lora_rank);
    o.set("qk_nope_head_dim", c.qk_nope_head_dim);
    o.set("qk_rope_head_dim", c.qk_rope_head_dim);
    o.set("v_head_dim", c.v_head_dim);
    o.set("rope_theta", c.rope_theta);
    o.set("rope_interleave", c.rope_interleave);
    o.set("gated_attention", c.gated_attention);
    o.set("short_conv_kernel_size", c.short_conv_kernel_size);
    o.set("kda_lower_bound", static_cast<double>(c.kda_lower_bound));
    o.set("kda_safe_gate", c.kda_safe_gate);
    o.set("num_experts", c.num_experts);
    o.set("num_experts_per_tok", c.num_experts_per_tok);
    o.set("n_group", c.n_group);
    o.set("topk_group", c.topk_group);
    o.set("moe_intermediate_size", c.moe_intermediate_size);
    o.set("moe_shared_expert_intermediate_size", c.moe_shared_expert_intermediate_size);
    o.set("num_shared_experts", c.num_shared_experts);
    o.set("routed_scaling_factor", static_cast<double>(c.routed_scaling_factor));
    o.set("lora_enabled", c.lora_enabled);
    o.set("lora_rank", c.lora_rank);
    o.set("lora_alpha", static_cast<double>(c.lora_alpha));
    o.set("rms_norm_eps", static_cast<double>(c.rms_norm_eps));
    o.set("max_position_embeddings", c.max_position_embeddings);
    o.set("bos_token_id", c.bos_token_id);
    o.set("pad_token_id", c.pad_token_id);
    o.set("eos_token_id", c.eos_token_id);
    return o;
}

BailingConfig deserialize_bailing_config(const JsonValue& o) {
    BailingConfig c;
    auto gi = [&](const char* k, int def) {
        if (const auto* v = o.find(k); v && !v->is_null()) return static_cast<int>(v->as_int());
        return def;
    };
    auto gd = [&](const char* k, double def) {
        if (const auto* v = o.find(k); v && !v->is_null()) return v->as_double();
        return def;
    };
    auto gb = [&](const char* k, bool def) {
        if (const auto* v = o.find(k); v && v->is_bool()) return v->as_bool();
        return def;
    };
    c.num_hidden_layers = gi("num_hidden_layers", c.num_hidden_layers);
    c.hidden_size = gi("hidden_size", c.hidden_size);
    c.intermediate_size = gi("intermediate_size", c.intermediate_size);
    c.vocab_size = gi("vocab_size", c.vocab_size);
    c.first_k_dense_replace = gi("first_k_dense_replace", c.first_k_dense_replace);
    c.layer_group_size = gi("layer_group_size", c.layer_group_size);
    c.num_attention_heads = gi("num_attention_heads", c.num_attention_heads);
    c.num_key_value_heads = gi("num_key_value_heads", c.num_key_value_heads);
    c.head_dim = gi("head_dim", c.head_dim);
    c.q_lora_rank = gi("q_lora_rank", c.q_lora_rank);
    c.kv_lora_rank = gi("kv_lora_rank", c.kv_lora_rank);
    c.qk_nope_head_dim = gi("qk_nope_head_dim", c.qk_nope_head_dim);
    c.qk_rope_head_dim = gi("qk_rope_head_dim", c.qk_rope_head_dim);
    c.v_head_dim = gi("v_head_dim", c.v_head_dim);
    c.rope_theta = gd("rope_theta", c.rope_theta);
    c.rope_interleave = gb("rope_interleave", c.rope_interleave);
    if (const auto* g = o.find("gated_attention"); g && g->is_string()) {
        c.gated_attention = g->as_string();
    } else if (const auto* g2 = o.find("gated_attention_proj_granularity_type"); g2 && g2->is_string()) {
        c.gated_attention = g2->as_string();
    }
    c.short_conv_kernel_size = gi("short_conv_kernel_size", c.short_conv_kernel_size);
    c.kda_lower_bound = static_cast<float>(gd("kda_lower_bound", c.kda_lower_bound));
    c.kda_safe_gate = gb("kda_safe_gate", c.kda_safe_gate);
    c.num_experts = gi("num_experts", c.num_experts);
    c.num_experts_per_tok = gi("num_experts_per_tok", c.num_experts_per_tok);
    c.n_group = gi("n_group", c.n_group);
    c.topk_group = gi("topk_group", c.topk_group);
    c.moe_intermediate_size = gi("moe_intermediate_size", c.moe_intermediate_size);
    c.moe_shared_expert_intermediate_size = gi("moe_shared_expert_intermediate_size", c.moe_shared_expert_intermediate_size);
    c.num_shared_experts = gi("num_shared_experts", c.num_shared_experts);
    c.routed_scaling_factor = static_cast<float>(gd("routed_scaling_factor", c.routed_scaling_factor));
    c.lora_enabled = gb("lora_enabled", c.lora_enabled);
    c.lora_rank = gi("lora_rank", c.lora_rank);
    c.lora_alpha = static_cast<float>(gd("lora_alpha", c.lora_alpha));
    c.rms_norm_eps = static_cast<float>(gd("rms_norm_eps", c.rms_norm_eps));
    c.max_position_embeddings = gi("max_position_embeddings", c.max_position_embeddings);
    c.bos_token_id = gi("bos_token_id", c.bos_token_id);
    c.pad_token_id = gi("pad_token_id", c.pad_token_id);
    c.eos_token_id = gi("eos_token_id", c.eos_token_id);
    return c;
}

JsonValue serialize_dory2_config(const Dory2Config& c) {
    JsonValue o = JsonValue::object();
    o.set("vocab_size", c.vocab_size);
    o.set("hidden_size", c.hidden_size);
    o.set("tie_word_embeddings", c.tie_word_embeddings);
    o.set("rms_norm_eps", static_cast<double>(c.rms_norm_eps));
    o.set("max_position_embeddings", c.max_position_embeddings);
    o.set("bos_token_id", c.bos_token_id);
    o.set("eos_token_id", c.eos_token_id);
    o.set("pad_token_id", c.pad_token_id);
    {
        JsonValue eids = JsonValue::array();
        for (int id : c.eos_token_ids) eids.push_back(id);
        o.set("eos_token_ids", std::move(eids));
    }
    o.set("num_hidden_layers", c.num_hidden_layers);
    o.set("num_attention_heads", c.num_attention_heads);
    o.set("num_key_value_heads", c.num_key_value_heads);
    o.set("head_dim", c.head_dim);
    o.set("intermediate_size", c.intermediate_size);
    o.set("hidden_act", c.hidden_act);
    o.set("linear_num_value_heads", c.linear_num_value_heads);
    o.set("linear_value_head_dim", c.linear_value_head_dim);
    o.set("linear_num_key_heads", c.linear_num_key_heads);
    o.set("linear_key_head_dim", c.linear_key_head_dim);
    o.set("linear_conv_kernel_dim", c.linear_conv_kernel_dim);
    o.set("linear_num_householder", c.linear_num_householder);
    o.set("n_input_layers", c.n_input_layers);
    o.set("n_recurrent_layers", c.n_recurrent_layers);
    o.set("n_output_layers", c.n_output_layers);
    o.set("n_recurrent_loops", c.n_recurrent_loops);
    o.set("loop_conditioning_hidden_size", c.loop_conditioning_hidden_size);
    o.set("loop_conditioning_max_loops", c.loop_conditioning_max_loops);
    o.set("loop_adapter_rank", c.loop_adapter_rank);
    o.set("loop_input_mixing", c.loop_input_mixing);
    o.set("converter_abi_version", c.converter_abi_version);
    if (!c.content_blake3.empty()) {
        o.set("content_blake3", c.content_blake3);
    }
    if (!c.rht_sign_algo.empty()) {
        o.set("rht_sign_algo", c.rht_sign_algo);
    }
    if (!c.lm5_codebook_id.empty()) {
        o.set("lm5_codebook_id", c.lm5_codebook_id);
    }
    if (!c.calibration_digest.empty()) {
        o.set("calibration_digest", c.calibration_digest);
    }
    // Explicit vision_depth & mtp_num_hidden_layers so no Qwen4 defaults leak while preserving round-trip fidelity
    o.set("vision_depth", c.vision_depth);
    o.set("mtp_num_hidden_layers", c.mtp_num_hidden_layers);
    {
        JsonValue lt = JsonValue::array();
        for (const auto& s : c.layer_types) lt.push_back(s);
        o.set("layer_types", std::move(lt));
    }
    return o;
}

Dory2Config deserialize_dory2_config(const JsonValue& o) {
    Dory2Config c;
    auto gi = [&](const char* k, int def) {
        if (const auto* v = o.find(k); v && !v->is_null()) return static_cast<int>(v->as_int());
        return def;
    };
    auto gd = [&](const char* k, double def) {
        if (const auto* v = o.find(k); v && !v->is_null()) return v->as_double();
        return def;
    };
    auto gb = [&](const char* k, bool def) {
        if (const auto* v = o.find(k); v && v->is_bool()) return v->as_bool();
        return def;
    };
    c.vocab_size = gi("vocab_size", c.vocab_size);
    c.hidden_size = gi("hidden_size", c.hidden_size);
    c.tie_word_embeddings = gb("tie_word_embeddings", c.tie_word_embeddings);
    c.rms_norm_eps = static_cast<float>(gd("rms_norm_eps", c.rms_norm_eps));
    c.max_position_embeddings = gi("max_position_embeddings", c.max_position_embeddings);
    c.bos_token_id = gi("bos_token_id", c.bos_token_id);
    c.eos_token_id = gi("eos_token_id", c.eos_token_id);
    c.pad_token_id = gi("pad_token_id", c.pad_token_id);
    if (const auto* eids = o.find("eos_token_ids"); eids && eids->is_array() && !eids->as_array().empty()) {
        c.eos_token_ids.clear();
        for (const auto& item : eids->as_array()) {
            c.eos_token_ids.push_back(static_cast<int>(item.as_int()));
        }
    }
    c.num_hidden_layers = gi("num_hidden_layers", c.num_hidden_layers);
    c.num_attention_heads = gi("num_attention_heads", c.num_attention_heads);
    c.num_key_value_heads = gi("num_key_value_heads", c.num_key_value_heads);
    c.head_dim = gi("head_dim", c.head_dim);
    c.intermediate_size = gi("intermediate_size", c.intermediate_size);
    if (const auto* ha = o.find("hidden_act"); ha && ha->is_string()) {
        c.hidden_act = ha->as_string();
    }
    c.linear_num_value_heads = gi("linear_num_value_heads", c.linear_num_value_heads);
    c.linear_value_head_dim = gi("linear_value_head_dim", c.linear_value_head_dim);
    c.linear_num_key_heads = gi("linear_num_key_heads", c.linear_num_key_heads);
    c.linear_key_head_dim = gi("linear_key_head_dim", c.linear_key_head_dim);
    c.linear_conv_kernel_dim = gi("linear_conv_kernel_dim", c.linear_conv_kernel_dim);
    c.linear_num_householder = gi("linear_num_householder", c.linear_num_householder);
    c.n_input_layers = gi("n_input_layers", c.n_input_layers);
    c.n_recurrent_layers = gi("n_recurrent_layers", c.n_recurrent_layers);
    c.n_output_layers = gi("n_output_layers", c.n_output_layers);
    c.n_recurrent_loops = gi("n_recurrent_loops", c.n_recurrent_loops);
    c.loop_conditioning_hidden_size = gi("loop_conditioning_hidden_size", c.loop_conditioning_hidden_size);
    c.loop_conditioning_max_loops = gi("loop_conditioning_max_loops", c.loop_conditioning_max_loops);
    c.loop_adapter_rank = gi("loop_adapter_rank", c.loop_adapter_rank);
    c.loop_input_mixing = gb("loop_input_mixing", c.loop_input_mixing);
    c.converter_abi_version = gi("converter_abi_version", c.converter_abi_version);
    if (const auto* cb3 = o.find("content_blake3"); cb3 && !cb3->is_null()) {
        if (!cb3->is_string()) {
            throw std::runtime_error("Manifest 'config.content_blake3' must be a string");
        }
        c.content_blake3 = cb3->as_string();
    }
    if (const auto* rsa = o.find("rht_sign_algo"); rsa && !rsa->is_null()) {
        if (!rsa->is_string()) {
            throw std::runtime_error("Manifest 'config.rht_sign_algo' must be a string");
        }
        c.rht_sign_algo = rsa->as_string();
    }
    if (const auto* lmc = o.find("lm5_codebook_id"); lmc && !lmc->is_null()) {
        if (!lmc->is_string()) {
            throw std::runtime_error("Manifest 'config.lm5_codebook_id' must be a string");
        }
        c.lm5_codebook_id = lmc->as_string();
    }
    if (const auto* cd = o.find("calibration_digest"); cd && !cd->is_null()) {
        if (!cd->is_string()) {
            throw std::runtime_error("Manifest 'config.calibration_digest' must be a string");
        }
        c.calibration_digest = cd->as_string();
    }
    c.vision_depth = gi("vision_depth", 0);
    c.mtp_num_hidden_layers = gi("mtp_num_hidden_layers", 0);
    if (const auto* lt = o.find("layer_types"); lt && lt->is_array()) {
        c.layer_types.clear();
        for (const auto& item : lt->as_array()) {
            c.layer_types.push_back(item.as_string());
        }
    }
    return c;
}

} // namespace

Qwen4Config parse_qwen4_config_file(const std::filesystem::path& config_json_path) {
    JsonValue root = JsonValue::parse(read_text_file(config_json_path));
    const JsonValue& tc = root.find("text_config") ? root.at("text_config") : root;
    Qwen4Config c = deserialize_config(tc);
    if (const auto* rp = tc.find("rope_parameters")) {
        if (const auto* th = rp->find("rope_theta")) c.rope_theta = th->as_double();
        if (const auto* prf = rp->find("partial_rotary_factor")) {
            c.partial_rotary_factor = static_cast<float>(prf->as_double());
        }
    }
    if (const auto* ple_ids = tc.find("ple_layer_ids"); ple_ids && ple_ids->is_array() && !ple_ids->as_array().empty()) {
        // config.json ple_layer_ids is 1-based (layer_idx + 1); store 0-based index internally
        c.ple_layer_id = static_cast<int>(ple_ids->as_array()[0].as_int()) - 1;
    }
    if (const auto* vc = root.find("vision_config")) {
        if (const auto* v = vc->find("depth")) c.vision_depth = static_cast<int>(v->as_int());
        if (const auto* v = vc->find("hidden_size")) c.vision_hidden_size = static_cast<int>(v->as_int());
        if (const auto* v = vc->find("intermediate_size")) c.vision_intermediate_size = static_cast<int>(v->as_int());
        if (const auto* v = vc->find("num_heads")) c.vision_num_heads = static_cast<int>(v->as_int());
        if (const auto* v = vc->find("patch_size")) c.vision_patch_size = static_cast<int>(v->as_int());
        if (const auto* v = vc->find("spatial_merge_size")) c.vision_spatial_merge_size = static_cast<int>(v->as_int());
        if (const auto* v = vc->find("temporal_patch_size")) c.vision_temporal_patch_size = static_cast<int>(v->as_int());
    }
    return c;
}

BailingConfig parse_bailing_config_file(const std::filesystem::path& config_json_path) {
    JsonValue root = JsonValue::parse(read_text_file(config_json_path));
    BailingConfig c = deserialize_bailing_config(root);
    if (const auto* rp = root.find("rope_parameters"); rp && rp->is_object()) {
        if (const auto* th = rp->find("rope_theta"); th && !th->is_null()) {
            c.rope_theta = th->as_double();
        }
    }
    return c;
}

Dory2Config parse_dory2_config_file(const std::filesystem::path& config_json_path) {
    JsonValue root = JsonValue::parse(read_text_file(config_json_path));
    Dory2Config c = deserialize_dory2_config(root);

    // If generation_config.json sits alongside config.json, load multi-EOS list (e.g. [2, 11])
    const auto gen_cfg_path = config_json_path.parent_path() / "generation_config.json";
    if (std::filesystem::exists(gen_cfg_path)) {
        try {
            JsonValue gc = JsonValue::parse(read_text_file(gen_cfg_path));
            if (const auto* e = gc.find("eos_token_id")) {
                if (e->is_array() && !e->as_array().empty()) {
                    c.eos_token_ids.clear();
                    for (const auto& item : e->as_array()) {
                        c.eos_token_ids.push_back(static_cast<int>(item.as_int()));
                    }
                } else if (e->is_int()) {
                    c.eos_token_ids = {static_cast<int>(e->as_int())};
                }
            }
        } catch (...) {
            // Keep default eos_token_ids if generation_config.json is unreadable
        }
    } else if (c.eos_token_ids.empty()) {
        c.eos_token_ids = {c.eos_token_id};
    }

    if (c.n_input_layers + c.n_recurrent_layers + c.n_output_layers != c.num_hidden_layers) {
        throw std::runtime_error(
            "Dory2 config layer block sum mismatch: n_input(" + std::to_string(c.n_input_layers) +
            ") + n_recurrent(" + std::to_string(c.n_recurrent_layers) +
            ") + n_output(" + std::to_string(c.n_output_layers) +
            ") != num_hidden_layers(" + std::to_string(c.num_hidden_layers) + ")"
        );
    }
    if (static_cast<int>(c.layer_types.size()) != c.num_hidden_layers) {
        throw std::runtime_error(
            "Dory2 config layer_types size (" + std::to_string(c.layer_types.size()) +
            ") != num_hidden_layers (" + std::to_string(c.num_hidden_layers) + ")"
        );
    }
    for (int l = 0; l < c.num_hidden_layers; ++l) {
        const auto& lt = c.layer_types[static_cast<size_t>(l)];
        if (lt != "linear_attention" && lt != "full_attention" && lt != "mlp") {
            throw std::runtime_error("Unknown Dory2 layer_type at layer " + std::to_string(l) + ": " + lt);
        }
    }
    return c;
}

std::string detect_source_model_type(const std::filesystem::path& config_json_path) {
    JsonValue root = JsonValue::parse(read_text_file(config_json_path));

    // 1. Exact model_type check (root first, then text_config.model_type if root omitted/null).
    //    Any unrecognized non-empty model_type fails closed immediately (never falls through
    //    to Qwen4 just because text_config exists!).
    std::string norm_mt;
    if (const auto* mt = root.find("model_type"); mt && mt->is_string() && !mt->as_string().empty()) {
        const std::string& raw = mt->as_string();
        const std::string_view exact = normalize_exact_source_model_type(raw);
        if (exact.empty()) {
            return raw;
        }
        norm_mt = std::string(exact);
    } else if (const auto* tc = root.find("text_config"); tc && tc->is_object()) {
        if (const auto* tmt = tc->find("model_type"); tmt && tmt->is_string() && !tmt->as_string().empty()) {
            const std::string& raw = tmt->as_string();
            const std::string_view exact = normalize_exact_source_model_type(raw);
            if (exact.empty()) {
                return raw;
            }
            norm_mt = std::string(exact);
        }
    }

    // 2. Exact architectures class-name check (no loose substring matching!).
    std::string arch_mt;
    std::string first_raw_arch;
    if (const auto* archs = root.find("architectures"); archs && archs->is_array()) {
        for (const auto& a : archs->as_array()) {
            if (!a.is_string() || a.as_string().empty()) continue;
            const std::string& s = a.as_string();
            if (first_raw_arch.empty()) first_raw_arch = s;
            const std::string_view exact = exact_arch_class_to_model_type(s);
            if (!exact.empty()) {
                if (!arch_mt.empty() && arch_mt != exact) {
                    throw std::runtime_error(
                        "Conflicting architectures in " + config_json_path.string() +
                        ": '" + arch_mt + "' vs '" + std::string(exact) + "'");
                }
                arch_mt = std::string(exact);
            }
        }
    }

    if (!norm_mt.empty() && !arch_mt.empty()) {
        if (norm_mt != arch_mt) {
            throw std::runtime_error(
                "Conflicting model_type ('" + norm_mt + "') and architectures ('" + arch_mt +
                "') in " + config_json_path.string());
        }
        return norm_mt;
    }
    if (!norm_mt.empty()) return norm_mt;
    if (!arch_mt.empty()) return arch_mt;
    if (!first_raw_arch.empty()) return first_raw_arch;
    return "unknown";
}

void HmqManifest::sync_dory2_compat_config() noexcept {
    if (!is_dory2()) return;
    dory2_config.vision_depth = 0;
    dory2_config.mtp_num_hidden_layers = 0;
    if (dory2_config.converter_abi_version <= 0) {
        dory2_config.converter_abi_version = static_cast<int>(converter_abi_version);
    }
    if (!content_blake3.empty() && dory2_config.content_blake3.empty()) {
        dory2_config.content_blake3 = content_blake3;
    } else if (content_blake3.empty() && !dory2_config.content_blake3.empty()) {
        content_blake3 = dory2_config.content_blake3;
    }
    if (!rht_sign_algo.empty() && dory2_config.rht_sign_algo.empty()) {
        dory2_config.rht_sign_algo = rht_sign_algo;
    } else if (rht_sign_algo.empty() && !dory2_config.rht_sign_algo.empty()) {
        rht_sign_algo = dory2_config.rht_sign_algo;
    }
    if (!lm5_codebook_id.empty() && dory2_config.lm5_codebook_id.empty()) {
        dory2_config.lm5_codebook_id = lm5_codebook_id;
    } else if (lm5_codebook_id.empty() && !dory2_config.lm5_codebook_id.empty()) {
        lm5_codebook_id = dory2_config.lm5_codebook_id;
    }
    if (!calibration_digest.empty() && dory2_config.calibration_digest.empty()) {
        dory2_config.calibration_digest = calibration_digest;
    } else if (calibration_digest.empty() && !dory2_config.calibration_digest.empty()) {
        calibration_digest = dory2_config.calibration_digest;
    }

    // Mirror Dory2 fields onto `config` and zero Qwen4-only defaults so nothing leaks!
    config.vision_depth = 0;
    config.mtp_num_hidden_layers = 0;
    config.num_hidden_layers = dory2_config.num_hidden_layers;
    config.hidden_size = dory2_config.hidden_size;
    config.vocab_size = dory2_config.vocab_size;
    config.num_attention_heads = dory2_config.num_attention_heads;
    config.num_key_value_heads = dory2_config.num_key_value_heads;
    config.head_dim = dory2_config.head_dim;
    config.linear_conv_kernel_dim = dory2_config.linear_conv_kernel_dim;
    config.linear_key_head_dim = dory2_config.linear_key_head_dim;
    config.linear_num_key_heads = dory2_config.linear_num_key_heads;
    config.linear_num_value_heads = dory2_config.linear_num_value_heads;
    config.linear_value_head_dim = dory2_config.linear_value_head_dim;
    config.rms_norm_eps = dory2_config.rms_norm_eps;
    config.max_position_embeddings = dory2_config.max_position_embeddings;
    config.layer_types = dory2_config.layer_types;
    config.intermediate_size = dory2_config.intermediate_size;
    config.linear_num_householder = dory2_config.linear_num_householder;
    config.n_input_layers = dory2_config.n_input_layers;
    config.n_recurrent_layers = dory2_config.n_recurrent_layers;
    config.n_output_layers = dory2_config.n_output_layers;
    config.n_recurrent_loops = dory2_config.n_recurrent_loops;
    config.loop_conditioning_hidden_size = dory2_config.loop_conditioning_hidden_size;
    config.loop_conditioning_max_loops = dory2_config.loop_conditioning_max_loops;
    config.loop_adapter_rank = dory2_config.loop_adapter_rank;
    config.loop_input_mixing = dory2_config.loop_input_mixing;
    config.converter_abi_version = dory2_config.converter_abi_version;
    config.content_blake3 = dory2_config.content_blake3;
}

void HmqManifest::rebuild_index() {
    index.clear();
    index.reserve(tensors.size());
    for (size_t i = 0; i < tensors.size(); ++i) {
        index.emplace(tensors[i].name, i);
    }
}

const HmqTensorEntry* HmqManifest::find(const std::string& name) const noexcept {
    auto it = index.find(name);
    if (it == index.end()) return nullptr;
    return &tensors[it->second];
}

void HmqManifest::save_to_file(const std::filesystem::path& path) const {
    if (!is_qwen4() && !is_bailing() && !is_dory2()) {
        throw std::runtime_error("Unsupported model_type in HmqManifest::save_to_file: " + model_type);
    }

    JsonValue root = JsonValue::object();
    root.set("format", format_version >= kHmqFormatVersionV2 ? "heavymetal-hmq/2" : "heavymetal-hmq/1");
    root.set("format_version", static_cast<int64_t>(format_version));
    if (is_dory2() || converter_abi_version != 1u) {
        root.set("converter_abi_version", static_cast<int64_t>(converter_abi_version));
    }
    root.set("model_type", model_type);
    root.set("quant_mode", std::string(quant_mode_name(quant_mode)));
    root.set("group_size", static_cast<int64_t>(group_size));
    root.set("head_bf16", head_bf16);
    root.set("weights_file_bytes", static_cast<int64_t>(weights_file_bytes));
    if (delta_file_bytes > 0 || format_version >= kHmqFormatVersionV2) {
        root.set("delta_file_bytes", static_cast<int64_t>(delta_file_bytes));
    }
    root.set("ple_file_bytes", static_cast<int64_t>(ple_file_bytes));
    if (embed_file_bytes > 0) {
        root.set("embed_file_bytes", static_cast<int64_t>(embed_file_bytes));
    }
    if (!content_blake3.empty()) {
        root.set("content_blake3", content_blake3);
    }
    if (!rht_sign_algo.empty()) {
        root.set("rht_sign_algo", rht_sign_algo);
    }
    if (!lm5_codebook_id.empty()) {
        root.set("lm5_codebook_id", lm5_codebook_id);
    }
    if (!calibration_digest.empty()) {
        root.set("calibration_digest", calibration_digest);
    }
    if (is_bailing()) {
        root.set("config", serialize_bailing_config(bailing_config));
    } else if (is_dory2()) {
        Dory2Config dc = dory2_config;
        dc.converter_abi_version = static_cast<int>(converter_abi_version);
        if (!content_blake3.empty() && dc.content_blake3.empty()) dc.content_blake3 = content_blake3;
        if (!rht_sign_algo.empty() && dc.rht_sign_algo.empty()) dc.rht_sign_algo = rht_sign_algo;
        if (!lm5_codebook_id.empty() && dc.lm5_codebook_id.empty()) dc.lm5_codebook_id = lm5_codebook_id;
        if (!calibration_digest.empty() && dc.calibration_digest.empty()) dc.calibration_digest = calibration_digest;
        root.set("config", serialize_dory2_config(dc));
    } else {
        root.set("config", serialize_config(config));
    }

    JsonValue arr = JsonValue::array();
    for (const auto& t : tensors) {
        JsonValue to = JsonValue::object();
        to.set("name", t.name);
        to.set("role", t.role);
        to.set("file", t.file);
        to.set("dtype", std::string(dtype_name(t.dtype)));
        JsonValue sh = JsonValue::array();
        for (int64_t d : t.shape) sh.push_back(d);
        to.set("shape", std::move(sh));
        to.set("data_offset", static_cast<int64_t>(t.data_offset));
        to.set("data_bytes", static_cast<int64_t>(t.data_bytes));
        if (t.sb_bytes > 0) {
            to.set("sb_offset", static_cast<int64_t>(t.sb_offset));
            to.set("sb_bytes", static_cast<int64_t>(t.sb_bytes));
            to.set("group_size", static_cast<int64_t>(t.group_size));
        } else if (t.group_size > 0) {
            to.set("group_size", static_cast<int64_t>(t.group_size));
        }
        if (t.rht_seed != 0u) {
            to.set("rht_seed", static_cast<int64_t>(t.rht_seed));
        }
        if (t.delta_bytes > 0) {
            to.set("delta_file", t.delta_file);
            to.set("delta_offset", static_cast<int64_t>(t.delta_offset));
            to.set("delta_bytes", static_cast<int64_t>(t.delta_bytes));
        }
        if (!t.splits.empty()) {
            JsonValue sp = JsonValue::array();
            for (const auto& s : t.splits) {
                JsonValue so = JsonValue::object();
                so.set("name", s.name);
                so.set("dim0", s.dim0_size);
                sp.push_back(std::move(so));
            }
            to.set("splits", std::move(sp));
        }
        arr.push_back(std::move(to));
    }
    root.set("tensors", std::move(arr));

    std::ofstream ofs(path);
    if (!ofs) throw std::runtime_error("Cannot open manifest for writing: " + path.string());
    ofs << root.dump(2) << "\n";
}

HmqManifest HmqManifest::load_from_file(const std::filesystem::path& path) {
    JsonValue root = JsonValue::parse(read_text_file(path));
    HmqManifest m;
    m.format_version = require_nonneg_u32(root.at("format_version"), "format_version");
    if (m.format_version != kHmqFormatVersion && m.format_version != kHmqFormatVersionV2) {
        throw std::runtime_error("Unsupported HMQ format version: " + std::to_string(m.format_version));
    }

    const JsonValue& cfg_val = root.at("config");
    if (!cfg_val.is_object()) {
        throw std::runtime_error("Manifest 'config' must be a JSON object");
    }

    // Legacy Qwen4 manifests that omitted model_type map to Qwen4Moe ONLY when model_type
    // is absent/empty AND config has valid Qwen4 fields; unknown model_type fails closed!
    if (const auto* mt = root.find("model_type"); mt && !mt->is_null()) {
        if (!mt->is_string()) {
            throw std::runtime_error("Manifest 'model_type' must be a string");
        }
        m.model_type = mt->as_string();
    } else {
        m.model_type.clear();
    }
    if (m.model_type.empty()) {
        if (config_looks_like_legacy_qwen4(&cfg_val)) {
            m.model_type = "qwen4_moe";
        } else {
            throw std::runtime_error("Manifest missing 'model_type' and does not match legacy Qwen4 schema");
        }
    }
    if (m.architecture() == ModelArchitecture::Unknown) {
        throw std::runtime_error("Unsupported model_type in manifest: " + m.model_type);
    }

    // Cross-check root vs nested provenance fields when both are present
    const JsonValue* root_abi = root.find("converter_abi_version");
    const JsonValue* cfg_abi = cfg_val.find("converter_abi_version");
    if (root_abi && !root_abi->is_null()) {
        m.converter_abi_version = require_nonneg_u32(*root_abi, "converter_abi_version");
    }
    if (cfg_abi && !cfg_abi->is_null()) {
        const uint32_t nested_abi = require_nonneg_u32(*cfg_abi, "config.converter_abi_version");
        if (root_abi && !root_abi->is_null() && nested_abi != m.converter_abi_version) {
            throw std::runtime_error(
                "Manifest provenance mismatch: root converter_abi_version (" +
                std::to_string(m.converter_abi_version) + ") != config.converter_abi_version (" +
                std::to_string(nested_abi) + ")");
        }
        if (!root_abi || root_abi->is_null()) {
            m.converter_abi_version = nested_abi;
        }
    }

    const JsonValue* root_b3 = root.find("content_blake3");
    const JsonValue* cfg_b3 = cfg_val.find("content_blake3");
    const bool has_root_b3 = (root_b3 != nullptr && !root_b3->is_null());
    const bool has_cfg_b3 = (cfg_b3 != nullptr && !cfg_b3->is_null());
    if (has_root_b3) {
        if (!root_b3->is_string()) {
            throw std::runtime_error("Manifest 'content_blake3' must be a string");
        }
        m.content_blake3 = root_b3->as_string();
    }
    if (has_cfg_b3) {
        if (!cfg_b3->is_string()) {
            throw std::runtime_error("Manifest 'config.content_blake3' must be a string");
        }
        const std::string& nested_b3 = cfg_b3->as_string();
        if (has_root_b3 && m.content_blake3 != nested_b3) {
            throw std::runtime_error(
                "Manifest provenance mismatch: root content_blake3 != config.content_blake3");
        }
        if (!has_root_b3 && m.architecture() != ModelArchitecture::Dory2) {
            m.content_blake3 = nested_b3;
        }
    }

    auto parse_opt_provenance_str = [&](const char* key, std::string& dst, bool& has_root, bool& has_cfg) {
        const JsonValue* rv = root.find(key);
        const JsonValue* cv = cfg_val.find(key);
        has_root = (rv != nullptr && !rv->is_null());
        has_cfg = (cv != nullptr && !cv->is_null());
        if (has_root) {
            if (!rv->is_string()) {
                throw std::runtime_error(std::string("Manifest '") + key + "' must be a string");
            }
            dst = rv->as_string();
        }
        if (has_cfg) {
            if (!cv->is_string()) {
                throw std::runtime_error(std::string("Manifest 'config.") + key + "' must be a string");
            }
            const std::string& nv = cv->as_string();
            if (has_root && dst != nv) {
                throw std::runtime_error(
                    std::string("Manifest provenance mismatch: root ") + key + " != config." + key);
            }
            if (!has_root) {
                dst = nv;
            }
        }
    };
    bool has_root_rsa = false, has_cfg_rsa = false;
    bool has_root_lmc = false, has_cfg_lmc = false;
    bool has_root_cd = false, has_cfg_cd = false;
    parse_opt_provenance_str("rht_sign_algo", m.rht_sign_algo, has_root_rsa, has_cfg_rsa);
    parse_opt_provenance_str("lm5_codebook_id", m.lm5_codebook_id, has_root_lmc, has_cfg_lmc);
    parse_opt_provenance_str("calibration_digest", m.calibration_digest, has_root_cd, has_cfg_cd);

    const std::string& qm = root.at("quant_mode").as_string();
    if (!parse_quant_mode(qm, m.quant_mode)) {
        throw std::runtime_error("Unknown quant_mode in manifest: " + qm);
    }

    m.group_size = require_nonneg_u32(root.at("group_size"), "group_size");
    if (const auto* hb = root.find("head_bf16")) m.head_bf16 = hb->as_bool();
    m.weights_file_bytes = require_nonneg_u64(root.at("weights_file_bytes"), "weights_file_bytes");
    if (const auto* dfb = root.find("delta_file_bytes"); dfb && !dfb->is_null()) {
        m.delta_file_bytes = require_nonneg_u64(*dfb, "delta_file_bytes");
    }
    m.ple_file_bytes = require_nonneg_u64(root.at("ple_file_bytes"), "ple_file_bytes");
    if (const auto* efb = root.find("embed_file_bytes"); efb && !efb->is_null()) {
        m.embed_file_bytes = require_nonneg_u64(*efb, "embed_file_bytes");
    }

    switch (m.architecture()) {
        case ModelArchitecture::BailingMoeV3:
            m.bailing_config = deserialize_bailing_config(cfg_val);
            m.config.vision_depth = 0;
            m.config.mtp_num_hidden_layers = 0;
            break;
        case ModelArchitecture::Dory2: {
            m.dory2_config = deserialize_dory2_config(cfg_val);
            // Validate Dory2 fields BEFORE sync_dory2_compat_config() normalizes/mirrors anything!
            const auto& dc = m.dory2_config;
            if (dc.vision_depth != 0 || dc.mtp_num_hidden_layers != 0) {
                throw std::runtime_error(
                    "Invalid Dory2 manifest: vision_depth and mtp_num_hidden_layers must be 0");
            }
            if (dc.hidden_act != "relu2") {
                throw std::runtime_error(
                    "Invalid Dory2 manifest: hidden_act='" + dc.hidden_act + "' (expected 'relu2')");
            }
            if (!dc.loop_input_mixing) {
                throw std::runtime_error("Invalid Dory2 manifest: loop_input_mixing must be true");
            }
            if (dc.n_input_layers + dc.n_recurrent_layers + dc.n_output_layers != dc.num_hidden_layers) {
                throw std::runtime_error(
                    "Invalid Dory2 manifest: layer block counts do not sum to num_hidden_layers");
            }
            if (static_cast<int>(dc.layer_types.size()) != dc.num_hidden_layers) {
                throw std::runtime_error(
                    "Invalid Dory2 manifest: layer_types count != num_hidden_layers");
            }
            for (int l = 0; l < dc.num_hidden_layers; ++l) {
                const auto& lt = dc.layer_types[static_cast<size_t>(l)];
                if (lt != "linear_attention" && lt != "full_attention" && lt != "mlp") {
                    throw std::runtime_error("Invalid Dory2 manifest: unknown layer_type " + lt);
                }
            }
            if (dc.num_hidden_layers == 52 && dc.layer_types[37] != "linear_attention") {
                throw std::runtime_error(
                    "Invalid Dory2 manifest: layer_types[37] must be 'linear_attention'");
            }
            const uint32_t expected_abi = (m.quant_mode == QuantMode::Dory5b6b) ? 2u : 1u;
            if (m.converter_abi_version != expected_abi ||
                (cfg_abi && !cfg_abi->is_null() && dc.converter_abi_version != static_cast<int>(expected_abi))) {
                throw std::runtime_error(
                    "Unsupported Dory2 converter_abi_version: " +
                    std::to_string(m.converter_abi_version) + " for quant_mode=" +
                    std::string(quant_mode_name(m.quant_mode)) +
                    " (expected " + std::to_string(expected_abi) + ")");
            }
            // P1.7 / P1.4: Validate root vs nested provenance consistency & format BEFORE sync_dory2_compat_config()!
            if (has_root_b3 != has_cfg_b3 || m.content_blake3 != dc.content_blake3) {
                throw std::runtime_error(
                    "Manifest provenance mismatch: root content_blake3 != config.content_blake3");
            }
            if (m.quant_mode == QuantMode::Dory5b6b) {
                if (!has_root_rsa || !has_cfg_rsa ||
                    !has_root_lmc || !has_cfg_lmc ||
                    !has_root_cd || !has_cfg_cd) {
                    throw std::runtime_error(
                        "Dory2 5b6b manifest requires rht_sign_algo, lm5_codebook_id, and calibration_digest "
                        "in both root and config");
                }
                if (m.rht_sign_algo != dc.rht_sign_algo ||
                    m.lm5_codebook_id != dc.lm5_codebook_id ||
                    m.calibration_digest != dc.calibration_digest) {
                    throw std::runtime_error(
                        "Manifest provenance mismatch between root and config ABI v2 fields");
                }
                if (m.rht_sign_algo != "hm_rht_sign_v1") {
                    throw std::runtime_error(
                        "Dory2 5b6b manifest requires rht_sign_algo == 'hm_rht_sign_v1' (got '" +
                        m.rht_sign_algo + "')");
                }
                if (m.lm5_codebook_id != "lm5_v1") {
                    throw std::runtime_error(
                        "Dory2 5b6b manifest requires lm5_codebook_id == 'lm5_v1' (got '" +
                        m.lm5_codebook_id + "')");
                }
                if (m.calibration_digest != "rtn_uncalibrated" && !is_valid_lower_hex64(m.calibration_digest)) {
                    throw std::runtime_error(
                        "Dory2 5b6b manifest requires calibration_digest to be a 64-lowercase-hex BLAKE3 digest "
                        "or 'rtn_uncalibrated' (got '" + m.calibration_digest + "')");
                }
            } else if (has_root_rsa || has_cfg_rsa || has_root_lmc || has_cfg_lmc || has_root_cd || has_cfg_cd) {
                throw std::runtime_error(
                    "Dory2 ABI v1 manifest must not set rht_sign_algo, lm5_codebook_id, or calibration_digest");
            }
            m.dory2_config.converter_abi_version = static_cast<int>(m.converter_abi_version);
            m.sync_dory2_compat_config();
            break;
        }
        case ModelArchitecture::Qwen4Moe:
            m.config = deserialize_config(cfg_val);
            break;
        case ModelArchitecture::Unknown:
            throw std::runtime_error("Unsupported model_type in manifest: " + m.model_type);
    }

    const auto& tensor_arr = root.at("tensors").as_array();
    m.tensors.reserve(tensor_arr.size());
    std::unordered_set<std::string> seen_names;
    seen_names.reserve(tensor_arr.size());

    for (const auto& to : tensor_arr) {
        HmqTensorEntry e;
        e.name = to.at("name").as_string();
        if (e.name.empty()) {
            throw std::runtime_error("Manifest contains a tensor with empty name");
        }
        if (!seen_names.insert(e.name).second) {
            throw std::runtime_error("Manifest contains duplicate tensor name: " + e.name);
        }
        e.role = to.at("role").as_string();
        e.file = to.at("file").as_string();
        if (!parse_dtype(to.at("dtype").as_string(), e.dtype)) {
            throw std::runtime_error("Unknown dtype in manifest: " + to.at("dtype").as_string());
        }
        for (const auto& d : to.at("shape").as_array()) {
            const int64_t dim = d.as_int();
            if (dim <= 0) {
                throw std::runtime_error("Non-positive dimension in tensor '" + e.name + "'");
            }
            e.shape.push_back(dim);
        }
        uint64_t checked_n = 0;
        if (!e.checked_numel(checked_n)) {
            throw std::runtime_error("Invalid or overflowing shape in tensor '" + e.name + "'");
        }
        e.data_offset = require_nonneg_u64(to.at("data_offset"), "data_offset");
        e.data_bytes = require_nonneg_u64(to.at("data_bytes"), "data_bytes");
        if (const auto* sbo = to.find("sb_offset"); sbo && !sbo->is_null()) {
            e.sb_offset = require_nonneg_u64(*sbo, "sb_offset");
        }
        if (const auto* sbb = to.find("sb_bytes"); sbb && !sbb->is_null()) {
            e.sb_bytes = require_nonneg_u64(*sbb, "sb_bytes");
        }
        if (const auto* gs = to.find("group_size"); gs && !gs->is_null()) {
            e.group_size = require_nonneg_u32(*gs, "group_size");
        }
        if (const auto* rs = to.find("rht_seed"); rs && !rs->is_null()) {
            e.rht_seed = require_nonneg_u32(*rs, "rht_seed");
        }
        if (const auto* df = to.find("delta_file"); df && !df->is_null()) {
            e.delta_file = df->as_string();
        }
        if (const auto* dof = to.find("delta_offset"); dof && !dof->is_null()) {
            e.delta_offset = require_nonneg_u64(*dof, "delta_offset");
        }
        if (const auto* db = to.find("delta_bytes"); db && !db->is_null()) {
            e.delta_bytes = require_nonneg_u64(*db, "delta_bytes");
        }
        if (const auto* sp = to.find("splits"); sp && !sp->is_null()) {
            for (const auto& so : sp->as_array()) {
                const std::string& sname = so.at("name").as_string();
                const int64_t dim0 = so.at("dim0").as_int();
                if (sname.empty() || dim0 <= 0) {
                    throw std::runtime_error("Invalid split metadata in tensor '" + e.name + "'");
                }
                e.splits.push_back({sname, dim0});
            }
        }
        m.tensors.push_back(std::move(e));
    }
    m.rebuild_index();

    // Positive 3-way architecture-specific load-time checks
    switch (m.architecture()) {
        case ModelArchitecture::Qwen4Moe:
            // Qwen requires matching affine formats for both expert projections.
            // RHT projections have independent 2/3-bit selectors, including mixed 2b3b.
            for (const auto& t : m.tensors) {
                if (!t.is_routed_expert()) continue;
                if (t.dtype != DType::AFFINE6_G64 && t.dtype != DType::AFFINE8_G64 &&
                    !(t.dtype == DType::AFFINE6_PROG_G64 && m.format_version == kHmqFormatVersionV2) &&
                    !t.is_rht_lloydmax()) {
                    throw std::runtime_error("Unsupported Qwen4 routed format " + std::string(dtype_name(t.dtype)) +
                                             " for " + t.name + ". Repack the original HMQ v1 checkpoint.");
                }
                if (t.sb_bytes == 0 || t.group_size != kGroupSize) {
                    throw std::runtime_error("Missing or incompatible expert scale data for " + t.name);
                }
                constexpr std::string_view gate = "gate_up_proj";
                if (!t.name.ends_with(gate)) continue;
                const auto* down = m.find(t.name.substr(0, t.name.size() - gate.size()) + "down_proj");
                if (down && t.dtype != down->dtype && !(t.is_rht_lloydmax() && down->is_rht_lloydmax())) {
                    throw std::runtime_error("Incompatible Qwen4 routed formats for " + t.name + " and " + down->name);
                }
            }
            break;
        case ModelArchitecture::Dory2: {
            const auto& dc = m.dory2_config;
            if (dc.n_input_layers + dc.n_recurrent_layers + dc.n_output_layers != dc.num_hidden_layers) {
                throw std::runtime_error("Invalid Dory2 manifest: layer block counts do not sum to num_hidden_layers");
            }
            if (static_cast<int>(dc.layer_types.size()) != dc.num_hidden_layers) {
                throw std::runtime_error("Invalid Dory2 manifest: layer_types count != num_hidden_layers");
            }
            for (int l = 0; l < dc.num_hidden_layers; ++l) {
                const auto& lt = dc.layer_types[static_cast<size_t>(l)];
                if (lt != "linear_attention" && lt != "full_attention" && lt != "mlp") {
                    throw std::runtime_error("Invalid Dory2 manifest: unknown layer_type " + lt);
                }
            }
            const uint32_t expected_abi = (m.quant_mode == QuantMode::Dory5b6b) ? 2u : 1u;
            if (m.converter_abi_version != expected_abi) {
                throw std::runtime_error(
                    "Unsupported Dory2 converter_abi_version: " + std::to_string(m.converter_abi_version) +
                    " for quant_mode=" + std::string(quant_mode_name(m.quant_mode)) +
                    " (expected " + std::to_string(expected_abi) + ")");
            }
            break;
        }
        case ModelArchitecture::BailingMoeV3:
            break;
        case ModelArchitecture::Unknown:
            throw std::runtime_error("Unsupported model_type in manifest: " + m.model_type);
    }
    return m;
}

void HmqManifest::validate(const std::filesystem::path& model_dir) const {
    const ModelArchitecture arch = architecture();
    if (arch == ModelArchitecture::Unknown) {
        throw std::runtime_error("HmqManifest::validate: unknown model_type '" + model_type + "'");
    }
    if (format_version != kHmqFormatVersion && format_version != kHmqFormatVersionV2) {
        throw std::runtime_error(
            "HmqManifest::validate: unsupported format_version " + std::to_string(format_version));
    }
    if (format_version == kHmqFormatVersionV2 && arch != ModelArchitecture::Qwen4Moe) {
        throw std::runtime_error(
            "HmqManifest::validate: HMQ v2 progressive format is only supported for qwen4_moe");
    }
    if (group_size != kGroupSize) {
        throw std::runtime_error(
            "HmqManifest::validate: unsupported group_size " + std::to_string(group_size) +
            " (expected " + std::to_string(kGroupSize) + ")");
    }
    if (tensors.empty()) {
        throw std::runtime_error("HmqManifest::validate: manifest contains zero tensors");
    }
    if (index.size() != tensors.size()) {
        throw std::runtime_error(
            "HmqManifest::validate: tensor index out of sync with tensors array (call rebuild_index)");
    }

    // Architecture-specific quant_mode validation
    switch (arch) {
        case ModelArchitecture::Qwen4Moe:
            if (quant_mode != QuantMode::Affine6b8b &&
                quant_mode != QuantMode::Affine8bAll &&
                quant_mode != QuantMode::Rht3b &&
                quant_mode != QuantMode::Rht2b3b &&
                quant_mode != QuantMode::BF16) {
                throw std::runtime_error(
                    "HmqManifest::validate: unsupported Qwen4 quant_mode '" +
                    std::string(quant_mode_name(quant_mode)) + "'");
            }
            break;
        case ModelArchitecture::BailingMoeV3:
            if (quant_mode != QuantMode::Affine4b &&
                quant_mode != QuantMode::Affine6b8b &&
                quant_mode != QuantMode::Affine8bAll &&
                quant_mode != QuantMode::BF16) {
                throw std::runtime_error(
                    "HmqManifest::validate: unsupported BailingMoeV3 quant_mode '" +
                    std::string(quant_mode_name(quant_mode)) + "'");
            }
            if (ple_file_bytes != 0 || delta_file_bytes != 0) {
                throw std::runtime_error(
                    "HmqManifest::validate: BailingMoeV3 must have ple_file_bytes == 0 and delta_file_bytes == 0");
            }
            break;
        case ModelArchitecture::Dory2:
            if (!is_valid_lower_hex64(content_blake3)) {
                throw std::runtime_error(
                    "HmqManifest::validate: Dory2 manifest requires valid 64-lowercase-hex content_blake3");
            }
            if (!is_valid_lower_hex64(dory2_config.content_blake3) ||
                content_blake3 != dory2_config.content_blake3) {
                throw std::runtime_error(
                    "HmqManifest::validate: root content_blake3 != dory2_config.content_blake3");
            }
            if (static_cast<int>(converter_abi_version) != dory2_config.converter_abi_version) {
                throw std::runtime_error(
                    "HmqManifest::validate: root converter_abi_version != dory2_config.converter_abi_version");
            }
            break;
        case ModelArchitecture::Unknown:
            break;
    }

    // Determine supported backing files and verify actual disk sizes & binary HMQ headers
    const std::string primary_weights_file =
        (format_version == kHmqFormatVersionV2) ? "weights_base.hmq" : "weights.hmq";

    std::unordered_map<std::string, uint64_t> file_sizes;
    auto check_backing_file = [&](const std::string& rel_name, uint64_t declared_bytes, bool is_hmq) {
        const auto fp = model_dir / rel_name;
        std::error_code ec;
        if (!std::filesystem::exists(fp, ec) || !std::filesystem::is_regular_file(fp, ec)) {
            throw std::runtime_error(
                "HmqManifest::validate: missing required backing file: " + fp.string());
        }
        const uint64_t disk_size = std::filesystem::file_size(fp, ec);
        if (ec) {
            throw std::runtime_error(
                "HmqManifest::validate: cannot stat backing file: " + fp.string());
        }
        if (declared_bytes == 0 || disk_size != declared_bytes) {
            throw std::runtime_error(
                "HmqManifest::validate: backing file size mismatch for " + rel_name +
                ": disk=" + std::to_string(disk_size) +
                ", manifest=" + std::to_string(declared_bytes));
        }
        if ((disk_size % kPageSize) != 0) {
            throw std::runtime_error(
                "HmqManifest::validate: backing file is not 16 KiB page-aligned: " + fp.string());
        }
        if (is_hmq) {
            validate_hmq_binary_header(
                fp, disk_size, format_version, group_size, quant_mode, tensors.size());
        }
        file_sizes.emplace(rel_name, disk_size);
    };

    check_backing_file(primary_weights_file, weights_file_bytes, true);

    if (format_version == kHmqFormatVersion) {
        if (delta_file_bytes != 0) {
            throw std::runtime_error(
                "HmqManifest::validate: HMQ v1 manifest must have delta_file_bytes == 0");
        }
    } else if (delta_file_bytes > 0) {
        check_backing_file("weights_delta.hmq", delta_file_bytes, true);
    }

    if (ple_file_bytes > 0) {
        if (arch != ModelArchitecture::Qwen4Moe) {
            throw std::runtime_error(
                "HmqManifest::validate: ple.bin is only supported for qwen4_moe");
        }
        check_backing_file("ple.bin", ple_file_bytes, false);
    }
    if (embed_file_bytes > 0) {
        check_backing_file("embed.bin", embed_file_bytes, false);
    }

    // Per-tensor validation + non-overlapping storage interval tracking
    struct StorageInterval {
        uint64_t begin = 0;
        uint64_t end = 0;
        std::string label;
    };
    std::unordered_map<std::string, std::vector<StorageInterval>> intervals_by_file;
    // Reserve 64-byte binary header at [0, sizeof(HmqFileHeader)) in every .hmq file
    intervals_by_file[primary_weights_file].push_back({0u, sizeof(HmqFileHeader), "<HmqFileHeader>"});
    if (file_sizes.count("weights_delta.hmq")) {
        intervals_by_file["weights_delta.hmq"].push_back({0u, sizeof(HmqFileHeader), "<HmqFileHeader>"});
    }

    std::unordered_set<std::string_view> seen_names;
    seen_names.reserve(tensors.size());

    for (size_t i = 0; i < tensors.size(); ++i) {
        const auto& t = tensors[i];
        if (t.name.empty()) {
            throw std::runtime_error("HmqManifest::validate: empty tensor name at index " + std::to_string(i));
        }
        if (!seen_names.insert(t.name).second) {
            throw std::runtime_error("HmqManifest::validate: duplicate tensor name '" + t.name + "'");
        }
        auto idx_it = index.find(t.name);
        if (idx_it == index.end() || idx_it->second != i) {
            throw std::runtime_error(
                "HmqManifest::validate: index mismatch for tensor '" + t.name + "'");
        }

        // Backing file name must be a known, present file for this manifest
        if (t.file != primary_weights_file && t.file != "ple.bin" && t.file != "embed.bin") {
            throw std::runtime_error(
                "HmqManifest::validate: unsupported backing file '" + t.file + "' for tensor '" + t.name + "'");
        }
        if (t.file == "embed.bin") {
            if (t.role != "embed") {
                throw std::runtime_error(
                    "HmqManifest::validate: embed.bin is restricted strictly to 'embed' role tensors (got role='" +
                    t.role + "' on '" + t.name + "')");
            }
            if (arch == ModelArchitecture::Dory2 && t.name != "model.embed_tokens.weight") {
                throw std::runtime_error(
                    "HmqManifest::validate: Dory2 embed.bin is restricted to 'model.embed_tokens.weight' (got '" +
                    t.name + "')");
            }
        }
        auto fs_it = file_sizes.find(t.file);
        if (fs_it == file_sizes.end()) {
            throw std::runtime_error(
                "HmqManifest::validate: tensor '" + t.name + "' references undeclared/missing file '" + t.file + "'");
        }
        const uint64_t backing_size = fs_it->second;
        const bool backing_is_hmq = (t.file == primary_weights_file);

        // Exact recomputed byte size check
        uint64_t exp_data = 0, exp_sb = 0, exp_delta = 0;
        uint32_t exp_gs = 0;
        compute_exact_tensor_bytes(t, format_version, exp_data, exp_sb, exp_delta, exp_gs);

        if (t.data_bytes != exp_data) {
            throw std::runtime_error(
                "HmqManifest::validate: data_bytes mismatch for '" + t.name + "': manifest=" +
                std::to_string(t.data_bytes) + ", expected=" + std::to_string(exp_data));
        }
        if (t.sb_bytes != exp_sb) {
            throw std::runtime_error(
                "HmqManifest::validate: sb_bytes mismatch for '" + t.name + "': manifest=" +
                std::to_string(t.sb_bytes) + ", expected=" + std::to_string(exp_sb));
        }
        if (t.delta_bytes != exp_delta) {
            throw std::runtime_error(
                "HmqManifest::validate: delta_bytes mismatch for '" + t.name + "': manifest=" +
                std::to_string(t.delta_bytes) + ", expected=" + std::to_string(exp_delta));
        }
        if (t.group_size != exp_gs) {
            throw std::runtime_error(
                "HmqManifest::validate: group_size mismatch for '" + t.name + "': manifest=" +
                std::to_string(t.group_size) + ", expected=" + std::to_string(exp_gs));
        }
        if (t.dtype == DType::RHT128_LM5_G128) {
            if (t.rht_seed == 0u) {
                throw std::runtime_error(
                    "HmqManifest::validate: RHT128_LM5_G128 tensor '" + t.name + "' requires non-zero rht_seed");
            }
            if (t.sb_offset == 0u) {
                throw std::runtime_error(
                    "HmqManifest::validate: RHT128_LM5_G128 tensor '" + t.name + "' requires sb_offset > 0");
            }
        } else if (t.dtype == DType::AFFINE6_G64_T_INLINE) {
            if (t.rht_seed != 0u) {
                throw std::runtime_error(
                    "HmqManifest::validate: AFFINE6_G64_T_INLINE tensor '" + t.name + "' must have rht_seed == 0");
            }
        } else if (!t.is_rht_lloydmax() && t.rht_seed != 0u) {
            throw std::runtime_error(
                "HmqManifest::validate: non-RHT tensor '" + t.name + "' must have rht_seed == 0");
        }

        auto add_interval = [&](const std::string& fname,
                                uint64_t fsize,
                                bool is_hmq,
                                uint64_t off,
                                uint64_t len,
                                const char* plane) {
            if (len == 0) return;
            if ((off % kTensorAlign) != 0) {
                throw std::runtime_error(
                    "HmqManifest::validate: misaligned " + std::string(plane) + " offset " +
                    std::to_string(off) + " for '" + t.name + "' (must be " +
                    std::to_string(kTensorAlign) + "-byte aligned)");
            }
            if (is_hmq && off < sizeof(HmqFileHeader)) {
                throw std::runtime_error(
                    "HmqManifest::validate: " + std::string(plane) + " offset " +
                    std::to_string(off) + " overlaps HmqFileHeader for '" + t.name + "'");
            }
            uint64_t end = 0;
            if (__builtin_add_overflow(off, len, &end) || end > fsize) {
                throw std::runtime_error(
                    "HmqManifest::validate: " + std::string(plane) + " range [" +
                    std::to_string(off) + ", " + std::to_string(off) + "+" + std::to_string(len) +
                    ") out of bounds for " + fname + " (size=" + std::to_string(fsize) +
                    ") on tensor '" + t.name + "'");
            }
            intervals_by_file[fname].push_back({off, end, t.name + ":" + plane});
        };

        add_interval(t.file, backing_size, backing_is_hmq, t.data_offset, t.data_bytes, "data");

        if (t.sb_bytes > 0) {
            add_interval(t.file, backing_size, backing_is_hmq, t.sb_offset, t.sb_bytes, "sb");
        } else if (t.sb_offset != 0) {
            throw std::runtime_error(
                "HmqManifest::validate: non-zero sb_offset with sb_bytes == 0 for '" + t.name + "'");
        }

        if (t.delta_bytes > 0) {
            if (t.delta_file != "weights_delta.hmq") {
                throw std::runtime_error(
                    "HmqManifest::validate: unsupported delta_file '" + t.delta_file +
                    "' for '" + t.name + "'");
            }
            auto ds_it = file_sizes.find("weights_delta.hmq");
            if (ds_it == file_sizes.end()) {
                throw std::runtime_error(
                    "HmqManifest::validate: delta tensor '" + t.name +
                    "' requires weights_delta.hmq");
            }
            add_interval("weights_delta.hmq", ds_it->second, true, t.delta_offset, t.delta_bytes, "delta");
        } else if (t.delta_offset != 0 || !t.delta_file.empty()) {
            throw std::runtime_error(
                "HmqManifest::validate: unexpected delta metadata with delta_bytes == 0 for '" + t.name + "'");
        }

        // Validate splits metadata sum == shape[0]
        if (!t.splits.empty()) {
            uint64_t split_sum = 0;
            for (const auto& sp : t.splits) {
                if (sp.name.empty() || sp.dim0_size <= 0) {
                    throw std::runtime_error(
                        "HmqManifest::validate: invalid split entry in '" + t.name + "'");
                }
                if (__builtin_add_overflow(split_sum, static_cast<uint64_t>(sp.dim0_size), &split_sum)) {
                    throw std::runtime_error(
                        "HmqManifest::validate: split sum overflow in '" + t.name + "'");
                }
            }
            if (split_sum != static_cast<uint64_t>(t.shape[0])) {
                throw std::runtime_error(
                    "HmqManifest::validate: split dim0 sum (" + std::to_string(split_sum) +
                    ") != shape[0] (" + std::to_string(t.shape[0]) + ") for '" + t.name + "'");
            }
        }
    }

    // Enforce non-overlapping storage intervals within every backing file
    for (auto& [fname, ivs] : intervals_by_file) {
        std::sort(ivs.begin(), ivs.end(), [](const StorageInterval& a, const StorageInterval& b) {
            return (a.begin != b.begin) ? (a.begin < b.begin) : (a.end < b.end);
        });
        for (size_t i = 1; i < ivs.size(); ++i) {
            if (ivs[i].begin < ivs[i - 1].end) {
                throw std::runtime_error(
                    "HmqManifest::validate: overlapping storage intervals in " + fname + ": '" +
                    ivs[i - 1].label + "' [" + std::to_string(ivs[i - 1].begin) + "," +
                    std::to_string(ivs[i - 1].end) + ") overlaps '" + ivs[i].label + "' [" +
                    std::to_string(ivs[i].begin) + "," + std::to_string(ivs[i].end) + ")");
            }
        }
    }

    // Dory2 exhaustive geometry + required tensor catalog validation
    if (arch == ModelArchitecture::Dory2) {
        validate_dory2_geometry_and_catalog(*this);
    }
}

} // namespace hm
