#include "hm/model_spec.hpp"
#include "hm/quant_spec.hpp"

#include <algorithm>
#include <cstdlib>
#include <sstream>
#include <stdexcept>
#include <unordered_set>

namespace hm {
namespace {

bool starts_with(std::string_view s, std::string_view p) {
    return s.size() >= p.size() && s.substr(0, p.size()) == p;
}

bool ends_with(std::string_view s, std::string_view p) {
    return s.size() >= p.size() && s.substr(s.size() - p.size()) == p;
}

uint32_t extract_layer_idx_from_name(const std::string& name) {
    const std::string tag = ".layers.";
    const size_t p = name.find(tag);
    if (p == std::string::npos) return 0u;
    const size_t start = p + tag.size();
    return static_cast<uint32_t>(std::strtoul(name.c_str() + start, nullptr, 10));
}

struct RoleRule {
    std::string role;
    DType dst_dtype;
    uint32_t rht_seed = 0;
};

RoleRule classify_single_tensor(
    const std::string& name,
    DType src_dtype,
    QuantMode mode,
    bool head_bf16
) {
    const DType dense_dt = DType::AFFINE8_G64;

    if (src_dtype == DType::INT64) {
        return {"const", DType::INT64, 0u};
    }
    if (name == "lm_head.weight") {
        return {"head", head_bf16 ? DType::BF16 : DType::AFFINE8_G64, 0u};
    }
    if (name == "model.language_model.embed_tokens.weight") {
        return {"embed", DType::BF16, 0u};
    }
    if (starts_with(name, "model.visual.")) {
        return {"vision", DType::BF16, 0u};
    }

    const bool is_mtp = starts_with(name, "mtp.");

    // Routed experts (trunk + MTP)
    const bool is_gu = ends_with(name, ".mlp.experts.gate_up_proj");
    const bool is_dn = ends_with(name, ".mlp.experts.down_proj");
    if (is_gu || is_dn) {
        DType routed_dt = DType::AFFINE8_G64;
        uint32_t seed = 0u;
        if (mode == QuantMode::Affine6b8b) {
            routed_dt = DType::AFFINE6_G64;
        } else if (mode == QuantMode::Rht3b) {
            routed_dt = DType::RHT_LM3_G64;
            seed = rht_seed_for_layer(is_mtp ? 40u : extract_layer_idx_from_name(name));
        } else if (mode == QuantMode::Rht2b3b) {
            routed_dt = is_gu ? DType::RHT_LM2_G64 : DType::RHT_LM3_G64;
            seed = rht_seed_for_layer(is_mtp ? 40u : extract_layer_idx_from_name(name));
        }
        return {is_mtp ? "mtp_routed" : "routed", routed_dt, seed};
    }

    // Remaining non-fused dense linears -> Affine 8b g=64
    if (ends_with(name, ".self_attn.o_proj.weight") ||
        ends_with(name, ".linear_attn.out_proj.weight") ||
        ends_with(name, ".mlp.shared_expert.down_proj.weight") ||
        name == "mtp.fc_embedding.weight" ||
        name == "mtp.fc_hidden.weight") {
        return {is_mtp ? "mtp_dense" : "dense", dense_dt};
    }

    // Exact BF16 micro-linears, routers, hyper-connection projections
    if (ends_with(name, ".mlp.gate.weight") ||
        ends_with(name, ".mlp.shared_expert_gate.weight") ||
        ends_with(name, ".input_mix_weight_down.weight") ||
        ends_with(name, ".input_mix_weight_up.weight") ||
        ends_with(name, ".block_inject_weight.weight") ||
        ends_with(name, ".in_proj_a.weight") ||
        ends_with(name, ".in_proj_b.weight")) {
        return {"micro_bf16", DType::BF16};
    }

    // Norms, conv1d, A_log, dt_bias -> Exact BF16
    if (ends_with(name, "norm.weight") ||
        ends_with(name, "_norm.weight") ||
        ends_with(name, "layernorm.weight") ||
        ends_with(name, ".norm_conv.weight") ||
        ends_with(name, ".norm_key.weight") ||
        ends_with(name, ".norm_query.weight") ||
        name == "mtp.pre_fc_norm_embedding.weight" ||
        name == "mtp.pre_fc_norm_hidden.weight" ||
        ends_with(name, ".conv1d.weight") ||
        ends_with(name, ".A_log") ||
        ends_with(name, ".dt_bias")) {
        return {"norm", DType::BF16};
    }

    throw std::runtime_error("Unclassified source tensor in Qwen4-35B-A3B: " + name);
}

} // namespace

void compute_tensor_storage_bytes(
    DType dtype,
    const std::vector<int64_t>& shape,
    uint64_t& out_data_bytes,
    uint64_t& out_sb_bytes
) {
    if (shape.empty()) {
        throw std::runtime_error("Empty tensor shape");
    }
    uint64_t numel = 1;
    for (int64_t d : shape) {
        if (d <= 0) throw std::runtime_error("Non-positive tensor dimension");
        numel *= static_cast<uint64_t>(d);
    }

    if (dtype == DType::RHT_LM3_G64 || dtype == DType::RHT_LM2_G64) {
        const uint64_t K = static_cast<uint64_t>(shape.back());
        if (K % kGroupSize != 0) {
            throw std::runtime_error("RHT Lloyd-Max tensor last dim " + std::to_string(K) + " not divisible by 64");
        }
        const uint64_t rows = numel / K;
        const uint64_t groups = rows * (K / kGroupSize);
        const uint64_t grp_bytes = (dtype == DType::RHT_LM3_G64) ? kRhtLm3GroupBytes : kAffine2GroupBytes;
        out_data_bytes = groups * grp_bytes;
        out_sb_bytes = groups * sizeof(bf16_t); // 1 BF16 scale (2 B) per 64-weight group!
        return;
    }

    if (dtype == DType::RHT128_LM5_G128) {
        if (shape.size() != 2) {
            throw std::runtime_error("RHT128_LM5_G128 tensor must be 2D");
        }
        const uint64_t K = static_cast<uint64_t>(shape[1]);
        if (K % kRhtLm5GroupSize != 0) {
            throw std::runtime_error("RHT128_LM5_G128 tensor last dim " + std::to_string(K) + " not divisible by 128");
        }
        const uint64_t groups = numel / kRhtLm5GroupSize;
        out_data_bytes = groups * kRhtLm5GroupBytes;
        out_sb_bytes = groups * sizeof(uint16_t); // 1 FP16 scale (2 B) per 128-weight group
        return;
    }

    if (dtype == DType::AFFINE6_G64_T_INLINE) {
        if (shape.size() != 2) {
            throw std::runtime_error("AFFINE6_G64_T_INLINE tensor must be 2D");
        }
        const uint64_t N = static_cast<uint64_t>(shape[0]);
        const uint64_t K = static_cast<uint64_t>(shape[1]);
        if (N % kAffine6TInlineTileRows != 0) {
            throw std::runtime_error("AFFINE6_G64_T_INLINE tensor dim0 " + std::to_string(N) + " not divisible by 256");
        }
        out_data_bytes = K * (N / kAffine6TInlineTileRows) * kAffine6TInlineTileBytes;
        out_sb_bytes = 0;
        return;
    }

    if (dtype == DType::AFFINE4_G128) {
        const uint64_t K = static_cast<uint64_t>(shape.back());
        if (K != 128u) {
            throw std::runtime_error("AFFINE4_G128 tensor last dim must be 128, got " + std::to_string(K));
        }
        const uint64_t rows = numel / 128u;
        out_data_bytes = rows * kPleQ4RowBytes; // Interleaved 64 B nibbles + 4 B (scale, bias) = 68 B/row
        out_sb_bytes = 0;
        return;
    }

    if (dtype == DType::AFFINE4_G64 || dtype == DType::AFFINE6_G64 || dtype == DType::AFFINE8_G64 ||
        dtype == DType::AFFINE6_PROG_G64 || dtype == DType::AFFINE8_PROG_G64) {
        const uint64_t K = static_cast<uint64_t>(shape.back());
        if (K % kGroupSize != 0) {
            throw std::runtime_error("Quantized tensor last dim " + std::to_string(K) + " not divisible by 64");
        }
        const uint64_t rows = numel / K;
        const uint64_t groups = rows * (K / kGroupSize);
        uint64_t grp_bytes = kAffine8GroupBytes;
        if (dtype == DType::AFFINE6_G64) grp_bytes = kAffine6GroupBytes;
        else if (dtype == DType::AFFINE4_G64 || dtype == DType::AFFINE6_PROG_G64 || dtype == DType::AFFINE8_PROG_G64) {
            grp_bytes = kAffine4GroupBytes;
        }
        out_data_bytes = groups * grp_bytes;
        out_sb_bytes = groups * sizeof(AffineScaleBias);
        return;
    }

    if (dtype == DType::MXFP4_G32 || dtype == DType::MXFP4_G32_T) {
        if (shape.size() < 2) {
            throw std::runtime_error("MXFP4 tensor must be at least 2D");
        }
        const uint64_t K = static_cast<uint64_t>(shape.back());
        if (K % kMxfp4GroupSize != 0) {
            throw std::runtime_error("MXFP4 tensor last dim " + std::to_string(K) + " not divisible by 32");
        }
        if (dtype == DType::MXFP4_G32_T) {
            const uint64_t N = static_cast<uint64_t>(shape[shape.size() - 2]);
            if ((N % 2u) != 0) {
                throw std::runtime_error("MXFP4_G32_T tensor dim[-2] " + std::to_string(N) + " must be even");
            }
        }
        out_data_bytes = numel / 2u;
        out_sb_bytes = numel / kMxfp4GroupSize;
        return;
    }

    out_sb_bytes = 0;
    switch (dtype) {
        case DType::UINT8:
            out_data_bytes = numel;
            return;
        case DType::BF16:
        case DType::FP16:
            out_data_bytes = numel * 2;
            return;
        case DType::FP32:
        case DType::UINT32:
            out_data_bytes = numel * 4;
            return;
        case DType::INT64:
            out_data_bytes = numel * 8;
            return;
        default:
            throw std::runtime_error("Unhandled DType in compute_tensor_storage_bytes");
    }
}

std::vector<ConversionItem> build_qwen4_conversion_plan(
    const Qwen4Config& cfg,
    const std::unordered_map<std::string, SourceTensorMeta>& src_tensors,
    QuantMode mode,
    bool head_bf16,
    bool ple_4b,
    bool cpu_embed,
    bool no_mtp,
    bool no_vision
) {
    if (mode == QuantMode::BF16 || mode == QuantMode::Dory6b8bV6 ||
        mode == QuantMode::Affine4b || mode == QuantMode::Dory5b6b) {
        throw std::runtime_error(
            "QuantMode '" + std::string(quant_mode_name(mode)) +
            "' is not supported for Qwen4-35B-A3B (expected 6b8b, 8b, 3b, or 2b3b)"
        );
    }

    std::vector<ConversionItem> plan;
    std::unordered_set<std::string> consumed;

    auto require_src = [&](const std::string& name) -> const SourceTensorMeta& {
        auto it = src_tensors.find(name);
        if (it == src_tensors.end()) {
            throw std::runtime_error("Expected source tensor missing from checkpoint: " + name);
        }
        return it->second;
    };

    // Helper to register a Shared-X vertically fused 2D tensor along axis 0 (N)
    auto add_fused_2d = [&](const std::string& dst_name,
                            const std::string& role,
                            DType dst_dtype,
                            const std::vector<std::string>& members) {
        // Only apply if all members exist
        for (const auto& m : members) {
            if (src_tensors.find(m) == src_tensors.end()) return;
        }
        int64_t total_n = 0;
        int64_t common_k = -1;
        std::vector<HmqSplitInfo> splits;
        for (const auto& m : members) {
            const auto& meta = require_src(m);
            if (meta.shape.size() != 2) {
                throw std::runtime_error("Shared-X fusion member is not 2D: " + m);
            }
            if (common_k < 0) common_k = meta.shape[1];
            else if (meta.shape[1] != common_k) {
                throw std::runtime_error("Shared-X K mismatch in " + dst_name + " for " + m);
            }
            total_n += meta.shape[0];
            splits.push_back({m, meta.shape[0]});
            consumed.insert(m);
        }
        ConversionItem item;
        item.dst_name = dst_name;
        item.role = role;
        item.dst_file = "weights.hmq";
        item.dst_dtype = dst_dtype;
        item.dst_shape = {total_n, common_k};
        item.src_names = members;
        item.splits = std::move(splits);
        plan.push_back(std::move(item));
    };

    // 1. Register Shared-X groups for all 40 trunk layers (+ optional MTP layer 0)
    std::vector<std::pair<std::string, bool>> layer_prefixes; // (prefix, is_mtp)
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        layer_prefixes.emplace_back("model.language_model.layers." + std::to_string(l) + ".", false);
    }
    if (!no_mtp) {
        for (int m = 0; m < cfg.mtp_num_hidden_layers; ++m) {
            layer_prefixes.emplace_back("mtp.layers." + std::to_string(m) + ".", true);
        }
    }

    for (const auto& [pfx, is_mtp] : layer_prefixes) {
        const std::string dense_role = is_mtp ? "mtp_dense" : "dense";

        // Group 1: Full-attention QSA Shared-X: q + k + v + indexer.index_qk -> [9856, 2048] Affine8
        add_fused_2d(
            pfx + "self_attn.qkv_idx_proj.weight",
            dense_role,
            DType::AFFINE8_G64,
            {
                pfx + "self_attn.q_proj.weight",
                pfx + "self_attn.k_proj.weight",
                pfx + "self_attn.v_proj.weight",
                pfx + "self_attn.indexer.index_qk_proj.weight",
            }
        );

        // Group 2a: Linear-attention GDN Shared-X: in_proj_qkv + in_proj_z -> [12288, 2048] Affine8
        add_fused_2d(
            pfx + "linear_attn.in_proj_qkvz.weight",
            dense_role,
            DType::AFFINE8_G64,
            {
                pfx + "linear_attn.in_proj_qkv.weight",
                pfx + "linear_attn.in_proj_z.weight",
            }
        );

        // Group 2b: Linear-attention gate BF16 Shared-X: in_proj_a + in_proj_b -> [64, 2048] BF16
        add_fused_2d(
            pfx + "linear_attn.in_proj_ab.weight",
            "micro_bf16",
            DType::BF16,
            {
                pfx + "linear_attn.in_proj_a.weight",
                pfx + "linear_attn.in_proj_b.weight",
            }
        );

        // Group 3: Shared expert Shared-X: gate_proj + up_proj -> [1024, 2048] Affine8
        add_fused_2d(
            pfx + "mlp.shared_expert.gate_up_proj.weight",
            dense_role,
            DType::AFFINE8_G64,
            {
                pfx + "mlp.shared_expert.gate_proj.weight",
                pfx + "mlp.shared_expert.up_proj.weight",
            }
        );

        // Group 4: PLE key_proj + value_proj -> [10240, 2048] Affine8
        add_fused_2d(
            pfx + "ple.kv_proj.weight",
            "dense",
            DType::AFFINE8_G64,
            {
                pfx + "ple.key_proj.weight",
                pfx + "ple.value_proj.weight",
            }
        );

        // Group 5: Hyper-connection Shared-X (attn & mlp): input_mix_weight_down + block_inject_weight -> [260, 8192] BF16
        for (const char* hc : {"attn_hyper_connection", "mlp_hyper_connection"}) {
            add_fused_2d(
                pfx + hc + ".input_mix_down_inject.weight",
                "micro_bf16",
                DType::BF16,
                {
                    pfx + hc + ".input_mix_weight_down.weight",
                    pfx + hc + ".block_inject_weight.weight",
                }
            );
        }
    }

    // 2. Register concatenated lossless BF16 PLE table -> ple.bin (128 shards in exact order 0..127)
    {
        const std::string ple_pfx = "model.language_model.layers." + std::to_string(cfg.ple_layer_id) +
                                    ".ple.ple_embedding.ngram_embedding.";
        std::vector<std::string> shards;
        int64_t total_rows = 0;
        int64_t embed_dim = -1;
        for (int s = 0; s < cfg.split_ngram_parts; ++s) {
            std::string sname = ple_pfx + "shard_" + std::to_string(s) + ".weight";
            const auto& meta = require_src(sname);
            if (meta.shape.size() != 2 || meta.dtype != DType::BF16) {
                throw std::runtime_error("Unexpected PLE shard layout: " + sname);
            }
            if (embed_dim < 0) embed_dim = meta.shape[1];
            else if (meta.shape[1] != embed_dim) {
                throw std::runtime_error("PLE shard dim mismatch: " + sname);
            }
            total_rows += meta.shape[0];
            shards.push_back(sname);
            consumed.insert(sname);
        }
        ConversionItem ple_item;
        ple_item.dst_name = ple_pfx + "weight";
        ple_item.role = "ple";
        ple_item.dst_file = "ple.bin";
        ple_item.dst_dtype = ple_4b ? DType::AFFINE4_G128 : DType::BF16;
        ple_item.dst_shape = {total_rows, embed_dim};
        ple_item.src_names = std::move(shards);
        plan.push_back(std::move(ple_item));
    }

    // 3. Register all remaining individual source tensors in deterministic sorted order
    std::vector<std::string> remaining;
    remaining.reserve(src_tensors.size());
    for (const auto& [name, _] : src_tensors) {
        if (consumed.find(name) == consumed.end()) {
            remaining.push_back(name);
        }
    }
    std::sort(remaining.begin(), remaining.end());

    for (const auto& name : remaining) {
        if (no_mtp && starts_with(name, "mtp.")) {
            consumed.insert(name);
            continue;
        }
        if (no_vision && starts_with(name, "model.visual.")) {
            consumed.insert(name);
            continue;
        }
        const auto& meta = src_tensors.at(name);
        RoleRule rule = classify_single_tensor(name, meta.dtype, mode, head_bf16);

        ConversionItem item;
        item.dst_name = name;
        item.role = rule.role;
        item.dst_file = (cpu_embed && rule.role == "embed") ? "embed.bin" : "weights.hmq";
        item.dst_dtype = rule.dst_dtype;
        item.dst_shape = meta.shape;
        item.src_names = {name};
        item.rht_seed = rule.rht_seed;
        consumed.insert(name);
        plan.push_back(std::move(item));
    }

    // 4. Hard invariant: 100% of source tensors must be accounted for
    if (consumed.size() != src_tensors.size()) {
        throw std::runtime_error(
            "Conversion plan coverage mismatch: consumed " + std::to_string(consumed.size()) +
            " of " + std::to_string(src_tensors.size()) + " tensors"
        );
    }

    // Sort output plan deterministically by (file, dst_name)
    std::sort(plan.begin(), plan.end(), [](const ConversionItem& a, const ConversionItem& b) {
        if (a.dst_file != b.dst_file) return a.dst_file < b.dst_file;
        return a.dst_name < b.dst_name;
    });

    return plan;
}

std::vector<Dory2ConversionItem> build_dory2_conversion_plan(
    const Dory2Config& cfg,
    const std::unordered_map<std::string, SourceTensorMeta>& src_tensors,
    QuantMode mode,
    bool head_bf16,
    bool cpu_embed
) {
    if (mode != QuantMode::BF16 && mode != QuantMode::Affine8bAll &&
        mode != QuantMode::Affine6b8b && mode != QuantMode::Dory6b8bV6 &&
        mode != QuantMode::Affine4b && mode != QuantMode::Dory5b6b) {
        throw std::runtime_error(
            "QuantMode '" + std::string(quant_mode_name(mode)) +
            "' is not supported for Dory2 (expected bf16, 8b, 6b8b, 6b8b_v6, 5b6b, or 4b)"
        );
    }

    if (cfg.n_input_layers + cfg.n_recurrent_layers + cfg.n_output_layers != cfg.num_hidden_layers) {
        throw std::runtime_error("Dory2 config block layers do not sum to num_hidden_layers");
    }
    if (static_cast<int>(cfg.layer_types.size()) != cfg.num_hidden_layers) {
        throw std::runtime_error("Dory2 config layer_types size mismatch");
    }

    const int64_t D = cfg.hidden_size;                          // 3072
    const int64_t V = cfg.vocab_size;                           // 131072
    const int64_t D_ff = cfg.intermediate_size;                 // 12288
    const int64_t C = cfg.loop_conditioning_hidden_size;        // 256
    const int64_t R = cfg.loop_adapter_rank;                    // 256
    const int64_t H_q = cfg.num_attention_heads;                // 24
    const int64_t H_kv = cfg.num_key_value_heads;               // 8
    const int64_t d_attn = cfg.head_dim;                        // 128
    const int64_t H_V = cfg.linear_num_value_heads;             // 96
    const int64_t d_V = cfg.linear_value_head_dim;              // 32
    const int64_t H_K = cfg.linear_num_key_heads;               // 8
    const int64_t d_K = cfg.linear_key_head_dim;                // 64
    const int64_t M = cfg.linear_num_householder;               // 3
    const int64_t W_conv = cfg.linear_conv_kernel_dim;          // 4
    const int64_t D_V = H_V * d_V;                              // 3072
    const int64_t D_K = H_K * d_K;                              // 512
    const int64_t D_conv = M * D_V + (M + 1) * D_K;             // 11264
    const int64_t K_max = cfg.loop_conditioning_max_loops;      // 4
    const int64_t rec_slots = cfg.total_rec_lut_slots();        // 10

    auto fmt_shape = [](const std::vector<int64_t>& sh) {
        std::ostringstream oss;
        oss << "[";
        for (size_t i = 0; i < sh.size(); ++i) {
            if (i) oss << ", ";
            oss << sh[i];
        }
        oss << "]";
        return oss.str();
    };

    std::unordered_set<std::string> consumed;
    consumed.reserve(src_tensors.size());

    auto require_bf16 = [&](const std::string& name, const std::vector<int64_t>& expected_shape) {
        auto it = src_tensors.find(name);
        if (it == src_tensors.end()) {
            throw std::runtime_error("Missing required Dory2 source tensor: " + name);
        }
        const auto& meta = it->second;
        if (meta.dtype != DType::BF16) {
            throw std::runtime_error(
                "Expected BF16 dtype for Dory2 tensor " + name +
                ", got " + std::string(dtype_name(meta.dtype))
            );
        }
        if (meta.shape != expected_shape) {
            throw std::runtime_error(
                "Shape mismatch for Dory2 tensor " + name + ": expected " +
                fmt_shape(expected_shape) + ", got " + fmt_shape(meta.shape)
            );
        }
        consumed.insert(name);
    };

    // Quantization matrix per mode:
    //   bf16    : all BF16
    //   8b      : AFFINE8_G64 on MLP, GDP (vkqz, out), GQA (qkv, o), loop adapters, lm_head
    //   6b8b    : AFFINE6_G64 on MLP; AFFINE8_G64 on GDP (vkqz, out), GQA (qkv, o), loop adapters, lm_head
    //   6b8b_v6 : AFFINE6_G64 on MLP + GDP v_proj; AFFINE8_G64 on GDP (kqz, out), GQA (qkv, o), loop adapters, lm_head
    //   4b      : AFFINE4_G64 on MLP; AFFINE8_G64 on GDP (vkqz, out), GQA (qkv, o), loop adapters, lm_head
    //   5b6b    : ABI v2: Recurrent L14..37 (excl. mlp.down_proj) RHT128_LM5_G128; Input/Output/head AFFINE6_G64;
    //             all 23 mlp.down_proj AFFINE6_G64_T_INLINE; micro-tensors/norms/LUTs/embed BF16
    const bool is_bf16 = (mode == QuantMode::BF16);
    const bool is_5b6b = (mode == QuantMode::Dory5b6b);
    const DType dt_mlp = is_bf16 ? DType::BF16
                       : (mode == QuantMode::Affine8bAll) ? DType::AFFINE8_G64
                       : (mode == QuantMode::Affine4b) ? DType::AFFINE4_G64
                       : DType::AFFINE6_G64; // 6b8b & 6b8b_v6
    const DType dt_dense = is_bf16 ? DType::BF16 : DType::AFFINE8_G64;
    const DType dt_attn = is_bf16 ? DType::BF16 : DType::AFFINE8_G64;
    const DType dt_adapter = is_bf16 ? DType::BF16 : DType::AFFINE8_G64;
    const DType dt_head = (is_bf16 || head_bf16) ? DType::BF16
                        : is_5b6b ? DType::AFFINE6_G64
                        : DType::AFFINE8_G64;

    std::vector<Dory2ConversionItem> plan;
    plan.reserve(512);

    auto add_raw = [&](const std::string& dst_name,
                       const std::string& role,
                       const std::string& src_name,
                       const std::vector<int64_t>& src_shape,
                       const std::vector<int64_t>& dst_shape,
                       const std::string& dst_file = "weights.hmq") {
        require_bf16(src_name, src_shape);
        Dory2ConversionItem it;
        it.dst_name = dst_name;
        it.role = role;
        it.dst_file = dst_file;
        it.dst_dtype = DType::BF16;
        it.dst_shape = dst_shape;
        it.kind = Dory2OpKind::CopyRaw;
        it.src_names = {src_name};
        plan.push_back(std::move(it));
    };

    auto add_linear = [&](const std::string& name,
                          const std::string& role,
                          DType dst_dt,
                          int64_t N,
                          int64_t K,
                          uint32_t rht_seed = 0u,
                          int layer_idx = -1) {
        require_bf16(name, {N, K});
        Dory2ConversionItem it;
        it.dst_name = name;
        it.role = role;
        it.dst_file = "weights.hmq";
        it.dst_dtype = dst_dt;
        it.dst_shape = {N, K};
        it.kind = (dst_dt == DType::BF16) ? Dory2OpKind::CopyRaw : Dory2OpKind::QuantizeSingle;
        it.layer_idx = layer_idx;
        it.src_names = {name};
        it.rht_seed = rht_seed;
        plan.push_back(std::move(it));
    };

    auto add_fused_2d = [&](const std::string& dst_name,
                            const std::string& role,
                            DType dst_dt,
                            int64_t K,
                            const std::vector<std::pair<std::string, int64_t>>& members,
                            uint32_t rht_seed = 0u,
                            int layer_idx = -1) {
        int64_t total_n = 0;
        std::vector<std::string> srcs;
        std::vector<HmqSplitInfo> splits;
        srcs.reserve(members.size());
        splits.reserve(members.size());
        for (const auto& [mname, mn] : members) {
            require_bf16(mname, {mn, K});
            total_n += mn;
            srcs.push_back(mname);
            splits.push_back({mname, mn});
        }
        Dory2ConversionItem it;
        it.dst_name = dst_name;
        it.role = role;
        it.dst_file = "weights.hmq";
        it.dst_dtype = dst_dt;
        it.dst_shape = {total_n, K};
        it.kind = (dst_dt == DType::BF16) ? Dory2OpKind::FusedAxis0Raw : Dory2OpKind::QuantizeFusedAxis0;
        it.layer_idx = layer_idx;
        it.src_names = std::move(srcs);
        it.splits = std::move(splits);
        it.rht_seed = rht_seed;
        plan.push_back(std::move(it));
    };

    // 1. Global non-layer tensors (19 source tensors -> 8 output tensors)
    add_raw("model.embed_tokens.weight", "embed", "model.embed_tokens.weight", {V, D}, {V, D},
            cpu_embed ? "embed.bin" : "weights.hmq");
    add_linear("lm_head.weight", "head", dt_head, V, D);
    add_raw("model.norm_f.weight", "norm", "model.norm_f.weight", {D}, {D});
    add_raw("model.loop_seam.entry_norm.weight", "norm", "model.loop_seam.entry_norm.weight", {D}, {D});
    add_raw("model.state_update.proj.weight", "micro_bf16", "model.state_update.proj.weight", {D, D}, {D, D});
    add_raw("model.state_update.proj.bias", "norm", "model.state_update.proj.bias", {D}, {D});
    add_raw("model.state_update.base_alpha_raw", "norm", "model.state_update.base_alpha_raw", {D}, {D});

    // Global loop_conditioner (4 tensors) + loop_seam FiLM heads (8 tensors) -> folded into model.loop_seam.lut [10, 4, D]
    require_bf16("model.loop_conditioner.mlp.0.weight", {C, 2 * C});
    require_bf16("model.loop_conditioner.mlp.0.bias", {C});
    require_bf16("model.loop_conditioner.mlp.2.weight", {C, C});
    require_bf16("model.loop_conditioner.mlp.2.bias", {C});

    std::vector<std::string> seam_srcs = {
        "model.loop_seam.entry_gamma.weight",
        "model.loop_seam.entry_gamma.bias",
        "model.loop_seam.entry_beta.weight",
        "model.loop_seam.entry_beta.bias",
        "model.loop_seam.input_mix.weight",
        "model.loop_seam.input_mix.bias",
        "model.loop_seam.exit_gate.weight",
        "model.loop_seam.exit_gate.bias",
    };
    require_bf16(seam_srcs[0], {D, C});
    require_bf16(seam_srcs[1], {D});
    require_bf16(seam_srcs[2], {D, C});
    require_bf16(seam_srcs[3], {D});
    if (cfg.loop_input_mixing) {
        require_bf16(seam_srcs[4], {D, C});
        require_bf16(seam_srcs[5], {D});
    }
    require_bf16(seam_srcs[6], {D, C});
    require_bf16(seam_srcs[7], {D});
    {
        Dory2ConversionItem it;
        it.dst_name = "model.loop_seam.lut";
        it.role = "loop_lut";
        it.dst_file = "weights.hmq";
        it.dst_dtype = DType::BF16;
        it.dst_shape = {rec_slots, 4, D};
        it.kind = Dory2OpKind::PrecomputeSeamLut;
        it.src_names = std::move(seam_srcs);
        plan.push_back(std::move(it));
    }

    // 2. All 52 layers
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        const std::string p = "model.layers." + std::to_string(l) + ".";
        const std::string& lt = cfg.layer_types[static_cast<size_t>(l)];
        const bool is_rec = cfg.is_recurrent_layer(l);

        add_raw(p + "norm.weight", "norm", p + "norm.weight", {D}, {D});

        if (lt == "linear_attention") {
            if (mode == QuantMode::Dory6b8bV6) {
                // Cand B+: split v_proj (AFFINE6_G64) and kqz_proj (AFFINE8_G64)
                add_linear(p + "mixer.v_proj.weight", "gdp_v", DType::AFFINE6_G64, M * D_V, D, 0u, l);
                add_fused_2d(p + "mixer.kqz_proj.weight", "dense", DType::AFFINE8_G64, D, {
                    {p + "mixer.k_proj.weight", M * D_K},
                    {p + "mixer.q_proj.weight", D_K},
                    {p + "mixer.z_proj.weight", D_V},
                }, 0u, l);
                add_linear(p + "mixer.out_proj.weight", "dense", dt_dense, D, D_V, 0u, l);
            } else if (is_5b6b) {
                const DType dt_l = is_rec ? DType::RHT128_LM5_G128 : DType::AFFINE6_G64;
                const uint32_t seed_in = is_rec ? dory2_rht128_seed(l, Dory2RhtSite::MixerIn) : 0u;
                const uint32_t seed_out = is_rec ? dory2_rht128_seed(l, Dory2RhtSite::MixerOut) : 0u;
                add_fused_2d(p + "mixer.vkqz_proj.weight", "dense", dt_l, D, {
                    {p + "mixer.v_proj.weight", M * D_V},
                    {p + "mixer.k_proj.weight", M * D_K},
                    {p + "mixer.q_proj.weight", D_K},
                    {p + "mixer.z_proj.weight", D_V},
                }, seed_in, l);
                add_linear(p + "mixer.out_proj.weight", "dense", dt_l, D, D_V, seed_out, l);
            } else {
                // Canonical step-major order matching conv1d [v0,v1,v2,k0,k1,k2,q] + z
                add_fused_2d(p + "mixer.vkqz_proj.weight", "dense", dt_dense, D, {
                    {p + "mixer.v_proj.weight", M * D_V},
                    {p + "mixer.k_proj.weight", M * D_K},
                    {p + "mixer.q_proj.weight", D_K},
                    {p + "mixer.z_proj.weight", D_V},
                }, 0u, l);
                add_linear(p + "mixer.out_proj.weight", "dense", dt_dense, D, D_V, 0u, l);
            }
            // ab_proj ALWAYS BF16
            add_fused_2d(p + "mixer.ab_proj.weight", "micro_bf16", DType::BF16, D, {
                {p + "mixer.a_proj.weight", H_V},
                {p + "mixer.b_proj.weight", M * H_V},
            }, 0u, l);
            // conv1d squeezed [11264, 1, 4] -> [11264, 4] ALWAYS BF16
            add_raw(p + "mixer.conv1d.weight", "norm", p + "mixer.conv1d.weight",
                    {D_conv, 1, W_conv}, {D_conv, W_conv});
            // A_log, dt_bias, mixer.norm ALWAYS BF16
            add_raw(p + "mixer.A_log", "norm", p + "mixer.A_log", {H_V}, {H_V});
            add_raw(p + "mixer.dt_bias", "norm", p + "mixer.dt_bias", {H_V}, {H_V});
            add_raw(p + "mixer.norm.weight", "norm", p + "mixer.norm.weight", {D_V}, {D_V});
        } else if (lt == "full_attention") {
            const DType dt_l = is_5b6b ? (is_rec ? DType::RHT128_LM5_G128 : DType::AFFINE6_G64) : dt_attn;
            const uint32_t seed_in = (is_5b6b && is_rec) ? dory2_rht128_seed(l, Dory2RhtSite::MixerIn) : 0u;
            const uint32_t seed_out = (is_5b6b && is_rec) ? dory2_rht128_seed(l, Dory2RhtSite::MixerOut) : 0u;
            add_fused_2d(p + "mixer.qkv_proj.weight", "attn", dt_l, D, {
                {p + "mixer.q_proj.weight", H_q * d_attn},
                {p + "mixer.k_proj.weight", H_kv * d_attn},
                {p + "mixer.v_proj.weight", H_kv * d_attn},
            }, seed_in, l);
            add_linear(p + "mixer.o_proj.weight", "attn", dt_l, D, H_q * d_attn, seed_out, l);
        } else if (lt == "mlp") {
            if (is_5b6b) {
                const DType dt_up = is_rec ? DType::RHT128_LM5_G128 : DType::AFFINE6_G64;
                const uint32_t seed_up = is_rec ? dory2_rht128_seed(l, Dory2RhtSite::MixerIn) : 0u;
                add_linear(p + "mixer.up_proj.weight", "mlp", dt_up, D_ff, D, seed_up, l);
                add_linear(p + "mixer.down_proj.weight", "mlp", DType::AFFINE6_G64_T_INLINE, D, D_ff, 0u, l);
            } else {
                add_linear(p + "mixer.up_proj.weight", "mlp", dt_mlp, D_ff, D, 0u, l);
                add_linear(p + "mixer.down_proj.weight", "mlp", dt_mlp, D, D_ff, 0u, l);
            }
        } else {
            throw std::runtime_error("Unknown Dory2 layer_type at layer " + std::to_string(l) + ": " + lt);
        }

        // Loop conditioning on recurrent (14..37) + output (38..51) layers
        if (cfg.has_loop_conditioning(l)) {
            const bool is_output = cfg.is_output_layer(l);
            const int64_t n_slots = is_output ? K_max : rec_slots;
            const DType dt_ad = is_5b6b ? (is_rec ? DType::RHT128_LM5_G128 : DType::AFFINE6_G64) : dt_adapter;
            const uint32_t seed_dn = (is_5b6b && is_rec) ? dory2_rht128_seed(l, Dory2RhtSite::AdapterDown) : 0u;
            const uint32_t seed_up = (is_5b6b && is_rec) ? dory2_rht128_seed(l, Dory2RhtSite::AdapterUp) : 0u;

            add_linear(p + "loop_conditioning.down_proj.weight", "loop_adapter", dt_ad, R, D, seed_dn, l);
            add_linear(p + "loop_conditioning.up_proj.weight", "loop_adapter", dt_ad, D, R, seed_up, l);

            std::vector<std::string> cond_srcs = {
                p + "loop_conditioning.gamma_head.weight",
                p + "loop_conditioning.gamma_head.bias",
                p + "loop_conditioning.beta_head.weight",
                p + "loop_conditioning.beta_head.bias",
                p + "loop_conditioning.gate_head.weight",
                p + "loop_conditioning.gate_head.bias",
            };
            require_bf16(cond_srcs[0], {D, C});
            require_bf16(cond_srcs[1], {D});
            require_bf16(cond_srcs[2], {D, C});
            require_bf16(cond_srcs[3], {D});
            require_bf16(cond_srcs[4], {D, C});
            require_bf16(cond_srcs[5], {D});
            {
                Dory2ConversionItem it;
                it.dst_name = p + "loop_cond.lut";
                it.role = "loop_lut";
                it.dst_file = "weights.hmq";
                it.dst_dtype = DType::BF16;
                it.dst_shape = {n_slots, 3, D};
                it.kind = Dory2OpKind::PrecomputeLayerCondLut;
                it.layer_idx = l;
                it.is_output_block = is_output;
                it.src_names = std::move(cond_srcs);
                plan.push_back(std::move(it));
            }

            std::vector<std::string> ag_srcs = {
                p + "loop_conditioning.adapter_gate.weight",
                p + "loop_conditioning.adapter_gate.bias",
            };
            require_bf16(ag_srcs[0], {R, C});
            require_bf16(ag_srcs[1], {R});
            {
                Dory2ConversionItem it;
                it.dst_name = p + "loop_cond.agate_lut";
                it.role = "loop_lut";
                it.dst_file = "weights.hmq";
                it.dst_dtype = DType::BF16;
                it.dst_shape = {n_slots, R};
                it.kind = Dory2OpKind::PrecomputeLayerAgateLut;
                it.layer_idx = l;
                it.is_output_block = is_output;
                it.src_names = std::move(ag_srcs);
                plan.push_back(std::move(it));
            }
        }
    }

    // 3. Hard invariant: 100% of source tensors must be accounted for (no silent drops!)
    if (consumed.size() != src_tensors.size()) {
        std::vector<std::string> extras;
        for (const auto& [name, _] : src_tensors) {
            if (consumed.find(name) == consumed.end()) {
                extras.push_back(name);
            }
        }
        std::sort(extras.begin(), extras.end());
        std::ostringstream oss;
        oss << "Dory2 conversion plan coverage mismatch: consumed " << consumed.size()
            << " of " << src_tensors.size() << " source tensors. Unexpected tensors ("
            << extras.size() << "): ";
        for (size_t i = 0; i < std::min<size_t>(extras.size(), 8); ++i) {
            if (i) oss << ", ";
            oss << extras[i];
        }
        if (extras.size() > 8) oss << ", ...";
        throw std::runtime_error(oss.str());
    }

    // Sort deterministically by (dst_file, dst_name)
    std::sort(plan.begin(), plan.end(), [](const Dory2ConversionItem& a, const Dory2ConversionItem& b) {
        if (a.dst_file != b.dst_file) return a.dst_file < b.dst_file;
        return a.dst_name < b.dst_name;
    });

    return plan;
}

std::vector<NemoChonkConversionItem> build_nemochonk_conversion_plan(
    const NemoChonkConfig& cfg,
    const std::unordered_map<std::string, SourceTensorMeta>& src_tensors,
    QuantMode mode,
    bool head_bf16,
    bool cpu_embed,
    bool no_mtp,
    bool no_vision,
    size_t* out_skipped_qscale_count
) {
    if (mode != QuantMode::BF16 && mode != QuantMode::Dory5b6b) {
        throw std::runtime_error(
            "QuantMode '" + std::string(quant_mode_name(mode)) +
            "' is not supported for NemoChonk (expected 'bf16' or '5b6b')");
    }
    if (static_cast<int>(cfg.block_mixer.size()) != cfg.n_blocks ||
        static_cast<int>(cfg.block_ffn.size()) != cfg.n_blocks ||
        static_cast<int>(cfg.block_mixer_sublayer.size()) != cfg.n_blocks ||
        static_cast<int>(cfg.block_ffn_sublayer.size()) != cfg.n_blocks) {
        throw std::runtime_error(
            "NemoChonkConfig block arrays not initialized (call rebuild_blocks_from_pattern)");
    }

    const int64_t D = cfg.dim;                                 // 3072
    const int64_t V = cfg.vocab_size;                          // 262144
    const int64_t D_ff = cfg.hidden_dim;                       // 12288
    const int64_t H_q = cfg.n_heads;                           // 16
    const int64_t H_kv = cfg.n_kv_heads;                       // 1
    const int64_t d_attn = cfg.head_dim;                       // 256
    const int64_t H_idx = cfg.dsa_n_heads;                     // 4
    const int64_t d_idx = cfg.dsa_head_dim;                    // 128
    const int64_t H_qk = cfg.gdp_n_qk_heads;                   // 24
    const int64_t H_v = cfg.gdp_n_v_heads;                     // 24
    const int64_t d_qk = cfg.gdp_qk_head_dim;                  // 128
    const int64_t d_v = cfg.gdp_v_head_dim;                    // 64
    const int64_t M_hh = cfg.gdp_num_householder;              // 3
    const int64_t W_conv = cfg.gdp_conv_kernel_size;           // 4
    const int64_t D_q = H_qk * d_qk;                           // 3072
    const int64_t D_k = M_hh * H_qk * d_qk;                    // 9216
    const int64_t D_v = M_hh * H_v * d_v;                      // 4608
    const int64_t D_og = H_v * d_v;                            // 1536
    const int64_t E = cfg.moe_num_experts;                     // 512
    const int64_t D_exp = cfg.moe_expert_hidden_dim;           // 4096
    const int64_t D_lat = cfg.moe_expert_latent_dim;           // 768
    const int64_t S_wr = cfg.wide_num_residuals;               // 3
    const int64_t Dv = cfg.vision_hidden_size;                 // 2048
    const int64_t Dv_ff = cfg.vision_intermediate_size;        // 6144
    const int64_t P = cfg.vision_patch_size;                   // 14
    const int64_t M_sp = cfg.vision_spatial_merge_size;        // 2

    const bool is_5b6b = (mode == QuantMode::Dory5b6b);
    const DType dt_lm5 = is_5b6b ? DType::RHT128_LM5_G128 : DType::BF16;
    const DType dt_w2 = is_5b6b ? DType::AFFINE6_G64_T_INLINE : DType::BF16;
    const DType dt_head = (is_5b6b && !head_bf16) ? DType::AFFINE6_G64 : DType::BF16;

    auto fmt_shape = [](const std::vector<int64_t>& sh) {
        std::ostringstream oss;
        oss << "[";
        for (size_t i = 0; i < sh.size(); ++i) {
            if (i) oss << ", ";
            oss << sh[i];
        }
        oss << "]";
        return oss.str();
    };

    std::unordered_set<std::string> consumed;
    consumed.reserve(src_tensors.size());

    auto require_src = [&](const std::string& name, DType expected_dt, const std::vector<int64_t>& expected_sh) {
        auto it = src_tensors.find(name);
        if (it == src_tensors.end()) {
            throw std::runtime_error("Missing required NemoChonk source tensor: " + name);
        }
        const auto& meta = it->second;
        if (meta.dtype != expected_dt) {
            throw std::runtime_error(
                "DType mismatch for NemoChonk tensor " + name + ": expected " +
                std::string(dtype_name(expected_dt)) + ", got " + std::string(dtype_name(meta.dtype)));
        }
        if (meta.shape != expected_sh) {
            throw std::runtime_error(
                "Shape mismatch for NemoChonk tensor " + name + ": expected " +
                fmt_shape(expected_sh) + ", got " + fmt_shape(meta.shape));
        }
        if (!consumed.insert(name).second) {
            throw std::runtime_error("Duplicate consumption of NemoChonk source tensor: " + name);
        }
    };

    std::vector<NemoChonkConversionItem> plan;
    plan.reserve(1024);

    auto add_copy = [&](const std::string& dst_name,
                        const std::string& role,
                        const std::string& src_name,
                        DType dt,
                        const std::vector<int64_t>& src_sh,
                        const std::vector<int64_t>& dst_sh,
                        const std::string& dst_file = "weights.hmq",
                        int block_idx = -1) {
        require_src(src_name, dt, src_sh);
        NemoChonkConversionItem it;
        it.dst_name = dst_name;
        it.role = role;
        it.dst_file = dst_file;
        it.dst_dtype = dt;
        it.dst_shape = dst_sh;
        it.kind = NemoChonkOpKind::CopyRaw;
        it.block_idx = block_idx;
        it.src_names = {src_name};
        plan.push_back(std::move(it));
    };

    auto add_bf16_to_fp32 = [&](const std::string& dst_name,
                                const std::string& role,
                                const std::string& src_name,
                                const std::vector<int64_t>& sh,
                                int block_idx = -1) {
        require_src(src_name, DType::BF16, sh);
        NemoChonkConversionItem it;
        it.dst_name = dst_name;
        it.role = role;
        it.dst_file = "weights.hmq";
        it.dst_dtype = DType::FP32;
        it.dst_shape = sh;
        it.kind = NemoChonkOpKind::Bf16ToFp32;
        it.block_idx = block_idx;
        it.src_names = {src_name};
        plan.push_back(std::move(it));
    };

    auto add_conn_logits = [&](const std::string& dst_name,
                               const std::string& src_conn_prefix,
                               int block_idx) {
        const std::string s_r = src_conn_prefix + ".reader.read_logit";
        const std::string s_w = src_conn_prefix + ".writer.write_logit";
        const std::string s_t = src_conn_prefix + ".writer.discount.retention_logit";
        require_src(s_r, DType::BF16, {S_wr});
        require_src(s_w, DType::BF16, {S_wr});
        require_src(s_t, DType::BF16, {S_wr});
        NemoChonkConversionItem it;
        it.dst_name = dst_name;
        it.role = "conn";
        it.dst_file = "weights.hmq";
        it.dst_dtype = DType::FP32;
        it.dst_shape = {3 * S_wr};
        it.kind = NemoChonkOpKind::FusedAxis0Bf16ToFp32;
        it.block_idx = block_idx;
        it.src_names = {s_r, s_w, s_t};
        it.splits = {{s_r, S_wr}, {s_w, S_wr}, {s_t, S_wr}};
        plan.push_back(std::move(it));
    };

    auto add_linear = [&](const std::string& dst_name,
                          const std::string& role,
                          const std::string& src_name,
                          DType dst_dt,
                          int64_t N,
                          int64_t K,
                          uint32_t rht_seed,
                          int block_idx,
                          const std::string& dst_file = "weights.hmq") {
        require_src(src_name, DType::BF16, {N, K});
        NemoChonkConversionItem it;
        it.dst_name = dst_name;
        it.role = role;
        it.dst_file = dst_file;
        it.dst_dtype = dst_dt;
        it.dst_shape = {N, K};
        it.kind = (dst_dt == DType::BF16) ? NemoChonkOpKind::CopyRaw : NemoChonkOpKind::QuantizeSingle;
        it.block_idx = block_idx;
        it.src_names = {src_name};
        it.rht_seed = rht_seed;
        plan.push_back(std::move(it));
    };

    auto add_fused_2d = [&](const std::string& dst_name,
                            const std::string& role,
                            DType dst_dt,
                            int64_t K,
                            const std::vector<std::pair<std::string, int64_t>>& members,
                            uint32_t rht_seed,
                            int block_idx,
                            const std::string& dst_file = "weights.hmq") {
        int64_t total_n = 0;
        std::vector<std::string> srcs;
        std::vector<HmqSplitInfo> splits;
        srcs.reserve(members.size());
        splits.reserve(members.size());
        for (const auto& [mname, mn] : members) {
            require_src(mname, DType::BF16, {mn, K});
            total_n += mn;
            srcs.push_back(mname);
            splits.push_back({mname, mn});
        }
        NemoChonkConversionItem it;
        it.dst_name = dst_name;
        it.role = role;
        it.dst_file = dst_file;
        it.dst_dtype = dst_dt;
        it.dst_shape = {total_n, K};
        it.kind = (dst_dt == DType::BF16) ? NemoChonkOpKind::FusedAxis0Bf16 : NemoChonkOpKind::QuantizeFusedAxis0;
        it.block_idx = block_idx;
        it.src_names = std::move(srcs);
        it.splits = std::move(splits);
        it.rht_seed = rht_seed;
        plan.push_back(std::move(it));
    };

    auto add_mxfp4_experts = [&](const std::string& dst_prefix,
                                 const std::string& src_layer_prefix,
                                 const std::string& role,
                                 int block_idx) {
        // Validate all 512 experts x (w1.weight, w1.weight_scale, w2.weight, w2.weight_scale)
        for (int64_t e = 0; e < E; ++e) {
            const std::string ep = src_layer_prefix + ".experts." + std::to_string(e) + ".";
            require_src(ep + "w1.weight", DType::UINT8, {D_exp, D_lat / 2});
            require_src(ep + "w1.weight_scale", DType::UINT8, {D_exp, D_lat / kMxfp4GroupSize});
            require_src(ep + "w2.weight", DType::UINT8, {D_lat, D_exp / 2});
            require_src(ep + "w2.weight_scale", DType::UINT8, {D_lat, D_exp / kMxfp4GroupSize});
        }
        {
            NemoChonkConversionItem w1;
            w1.dst_name = dst_prefix + "experts_w1";
            w1.role = role;
            w1.dst_file = "weights.hmq";
            w1.dst_dtype = DType::MXFP4_G32;
            w1.dst_shape = {E, D_exp, D_lat};
            w1.kind = NemoChonkOpKind::StackMxfp4RowMajor;
            w1.block_idx = block_idx;
            w1.expert_src_prefix = src_layer_prefix;
            w1.expert_proj = "w1";
            plan.push_back(std::move(w1));
        }
        {
            NemoChonkConversionItem w2;
            w2.dst_name = dst_prefix + "experts_w2";
            w2.role = role;
            w2.dst_file = "weights.hmq";
            w2.dst_dtype = DType::MXFP4_G32_T;
            w2.dst_shape = {E, D_lat, D_exp};
            w2.kind = NemoChonkOpKind::StackMxfp4Transposed;
            w2.block_idx = block_idx;
            w2.expert_src_prefix = src_layer_prefix;
            w2.expert_proj = "w2";
            plan.push_back(std::move(w2));
        }
    };

    // 1. All 40 sequential fused trunk blocks
    for (int b = 0; b < cfg.n_blocks; ++b) {
        const std::string dp = "layers." + std::to_string(b) + ".";
        const std::string mp = "layers." + std::to_string(cfg.block_mixer_sublayer[static_cast<size_t>(b)]);

        add_copy(dp + "attention_norm.weight", "norm", mp + ".attention_norm.weight", DType::BF16, {D}, {D}, "weights.hmq", b);
        add_conn_logits(dp + "attn_conn.logits", mp + ".attention_connection", b);

        if (cfg.is_gdp_block(b)) {
            const uint32_t s_in = is_5b6b ? nemochonk_rht128_seed(b, NemoChonkRhtSite::MixerIn) : 0u;
            const uint32_t s_out = is_5b6b ? nemochonk_rht128_seed(b, NemoChonkRhtSite::MixerOut) : 0u;
            add_fused_2d(dp + "gdp.wqkv_gate", "dense", dt_lm5, D, {
                {mp + ".attention.wq.weight", D_q},
                {mp + ".attention.wk.weight", D_k},
                {mp + ".attention.wv.weight", D_v},
                {mp + ".attention.wo_gate.weight", D_og},
            }, s_in, b);
            add_fused_2d(dp + "gdp.w_decay_beta", "micro_bf16", DType::BF16, D, {
                {mp + ".attention.w_decay.weight", H_v},
                {mp + ".attention.w_beta.weight", M_hh * H_v},
            }, 0u, b);
            add_fused_2d(dp + "gdp.conv1d", "norm", DType::BF16, W_conv, {
                {mp + ".attention.q_conv1d.weight", D_q},
                {mp + ".attention.k_conv1d.weight", D_k},
                {mp + ".attention.v_conv1d.weight", D_v},
            }, 0u, b);
            add_bf16_to_fp32(dp + "gdp.A_log", "norm", mp + ".attention.decay.A_log", {H_v}, b);
            add_bf16_to_fp32(dp + "gdp.dt_bias", "norm", mp + ".attention.decay.dt_bias", {H_v}, b);
            add_copy(dp + "gdp.o_norm.weight", "norm", mp + ".attention.o_norm.weight", DType::BF16, {D_og}, {D_og}, "weights.hmq", b);
            add_linear(dp + "gdp.wo", "dense", mp + ".attention.wo.weight", dt_lm5, D, D_og, s_out, b);
        } else {
            const uint32_t s_in = is_5b6b ? nemochonk_rht128_seed(b, NemoChonkRhtSite::MixerIn) : 0u;
            const uint32_t s_out = is_5b6b ? nemochonk_rht128_seed(b, NemoChonkRhtSite::MixerOut) : 0u;
            const uint32_t s_idx = is_5b6b ? nemochonk_rht128_seed(b, NemoChonkRhtSite::IdxQIn) : 0u;
            add_fused_2d(dp + "dsa.qkv", "attn", dt_lm5, D, {
                {mp + ".attention.wq.weight", H_q * d_attn},
                {mp + ".attention.wk.weight", H_kv * d_attn},
                {mp + ".attention.wv.weight", H_kv * d_attn},
            }, s_in, b);
            add_linear(dp + "dsa.wo", "attn", mp + ".attention.wo.weight", dt_lm5, D, H_q * d_attn, s_out, b);
            add_copy(dp + "dsa.idx.q_input_norm.weight", "norm", mp + ".attention.indexer.q_input_norm.weight",
                     DType::BF16, {D}, {D}, "weights.hmq", b);
            add_copy(dp + "dsa.idx.q_input_norm.bias", "norm", mp + ".attention.indexer.q_input_norm.bias",
                     DType::BF16, {D}, {D}, "weights.hmq", b);
            add_linear(dp + "dsa.idx.wq_b", "attn", mp + ".attention.indexer.wq_b.weight", dt_lm5, H_idx * d_idx, D, s_idx, b);
            add_fused_2d(dp + "dsa.idx.wk_weights", "micro_bf16", DType::BF16, D, {
                {mp + ".attention.indexer.wk.weight", d_idx},
                {mp + ".attention.indexer.weights_proj.weight", H_idx},
            }, 0u, b);
            add_copy(dp + "dsa.idx.k_norm.weight", "norm", mp + ".attention.indexer.k_norm.weight",
                     DType::BF16, {d_idx}, {d_idx}, "weights.hmq", b);
            add_copy(dp + "dsa.idx.k_norm.bias", "norm", mp + ".attention.indexer.k_norm.bias",
                     DType::BF16, {d_idx}, {d_idx}, "weights.hmq", b);
        }

        if (cfg.is_dense_ffn_block(b)) {
            const std::string fp = "layers." + std::to_string(cfg.block_ffn_sublayer[static_cast<size_t>(b)]);
            const uint32_t s_ffn = is_5b6b ? nemochonk_rht128_seed(b, NemoChonkRhtSite::FfnIn) : 0u;
            add_copy(dp + "ffn_norm.weight", "norm", fp + ".ffn_norm.weight", DType::BF16, {D}, {D}, "weights.hmq", b);
            add_conn_logits(dp + "ffn_conn.logits", fp + ".ffn_connection", b);
            add_linear(dp + "dense.w1", "mlp", fp + ".ffn.ffn.w1.weight", dt_lm5, D_ff, D, s_ffn, b);
            add_linear(dp + "dense.w2", "mlp", fp + ".ffn.ffn.w2.weight", dt_w2, D, D_ff, 0u, b);
        } else if (cfg.is_moe_block(b)) {
            const uint32_t s_ffn = is_5b6b ? nemochonk_rht128_seed(b, NemoChonkRhtSite::FfnIn) : 0u;
            const uint32_t s_sc = is_5b6b ? nemochonk_rht128_seed(b, NemoChonkRhtSite::ShortcutIn) : 0u;
            const uint32_t s_up = is_5b6b ? nemochonk_rht128_seed(b, NemoChonkRhtSite::LatentUpIn) : 0u;
            add_copy(dp + "ffn_norm.weight", "norm", mp + ".ffn_norm.weight", DType::BF16, {D}, {D}, "weights.hmq", b);
            add_conn_logits(dp + "ffn_conn.logits", mp + ".ffn_connection", b);
            add_bf16_to_fp32(dp + "moe.shortcut_read_logit", "conn", mp + ".shortcut_moe_reader.read_logit", {S_wr}, b);
            add_copy(dp + "moe.shortcut_norm.weight", "norm", mp + ".shortcut_moe_pre_norm.weight", DType::BF16, {D}, {D}, "weights.hmq", b);
            add_copy(dp + "moe.gate", "micro_bf16", mp + ".gate.weight", DType::BF16, {E, D}, {E, D}, "weights.hmq", b);
            add_copy(dp + "moe.router_biases", "norm", mp + ".router_biases", DType::FP32, {E}, {E}, "weights.hmq", b);
            add_linear(dp + "moe.latent_down", "dense", mp + ".routed_expert_down_proj.weight", dt_lm5, D_lat, D, s_sc, b);
            add_copy(dp + "moe.latent_norm.weight", "norm", mp + ".routed_expert_norm.weight", DType::BF16, {D_lat}, {D_lat}, "weights.hmq", b);
            add_linear(dp + "moe.latent_up", "dense", mp + ".routed_expert_up_proj.weight", dt_lm5, D, D_lat, s_up, b);
            add_linear(dp + "moe.shared_w1", "mlp", mp + ".shared_experts.w1.weight", dt_lm5, D_exp, D, s_ffn, b);
            add_linear(dp + "moe.shared_w2", "mlp", mp + ".shared_experts.w2.weight", dt_w2, D, D_exp, 0u, b);
            add_mxfp4_experts(dp + "moe.", mp, "routed", b);
        }
    }

    // 2. Global trunk & head
    add_bf16_to_fp32("wide_residual_readout.read_logit", "conn", "wide_residual_readout.read_logit", {S_wr}, -1);
    add_copy("norm.weight", "norm", "norm.weight", DType::BF16, {D}, {D}, "weights.hmq", -1);
    add_linear("lm_head", "head", "output.weight", dt_head, V, D, 0u, -1);
    add_copy("tok_embeddings.weight", "embed", "tok_embeddings.weight", DType::BF16, {V, D}, {V, D},
             cpu_embed ? "embed.bin" : "weights.hmq", -1);

    // 3. MTP (1 layer)
    if (!no_mtp && cfg.mtp_n_layers > 0) {
        const int mb = kNemoChonkMtpBlockIdx;
        const std::string mp = "mtp_layers.0";
        const uint32_t s_lin = is_5b6b ? nemochonk_rht128_seed(mb, NemoChonkRhtSite::MtpLinearIn) : 0u;
        const uint32_t s_in = is_5b6b ? nemochonk_rht128_seed(mb, NemoChonkRhtSite::MixerIn) : 0u;
        const uint32_t s_out = is_5b6b ? nemochonk_rht128_seed(mb, NemoChonkRhtSite::MixerOut) : 0u;
        const uint32_t s_idx = is_5b6b ? nemochonk_rht128_seed(mb, NemoChonkRhtSite::IdxQIn) : 0u;
        const uint32_t s_ffn = is_5b6b ? nemochonk_rht128_seed(mb, NemoChonkRhtSite::FfnIn) : 0u;
        const uint32_t s_sc = is_5b6b ? nemochonk_rht128_seed(mb, NemoChonkRhtSite::ShortcutIn) : 0u;
        const uint32_t s_up = is_5b6b ? nemochonk_rht128_seed(mb, NemoChonkRhtSite::LatentUpIn) : 0u;

        add_copy("mtp.norm_e.weight", "norm", "mtp_norm_e.weight", DType::BF16, {D}, {D}, "weights.hmq", mb);
        add_copy("mtp.norm_h.weight", "norm", "mtp_norm_h.weight", DType::BF16, {D}, {D}, "weights.hmq", mb);
        add_copy("mtp.norm.weight", "norm", "mtp_norm.weight", DType::BF16, {D}, {D}, "weights.hmq", mb);
        add_linear("mtp.linear", "mtp_dense", "mtp_linear.weight", dt_lm5, D, 2 * D, s_lin, mb);
        add_copy("mtp.attention_norm.weight", "norm", mp + ".attention_norm.weight", DType::BF16, {D}, {D}, "weights.hmq", mb);
        add_copy("mtp.ffn_norm.weight", "norm", mp + ".ffn_norm.weight", DType::BF16, {D}, {D}, "weights.hmq", mb);
        add_copy("mtp.shortcut_norm.weight", "norm", mp + ".shortcut_moe_pre_norm.weight", DType::BF16, {D}, {D}, "weights.hmq", mb);
        add_fused_2d("mtp.dsa.qkv", "mtp_dense", dt_lm5, D, {
            {mp + ".attention.wq.weight", H_q * d_attn},
            {mp + ".attention.wk.weight", H_kv * d_attn},
            {mp + ".attention.wv.weight", H_kv * d_attn},
        }, s_in, mb);
        add_linear("mtp.dsa.wo", "mtp_dense", mp + ".attention.wo.weight", dt_lm5, D, H_q * d_attn, s_out, mb);
        add_copy("mtp.dsa.idx.q_input_norm.weight", "norm", mp + ".attention.indexer.q_input_norm.weight",
                 DType::BF16, {D}, {D}, "weights.hmq", mb);
        add_copy("mtp.dsa.idx.q_input_norm.bias", "norm", mp + ".attention.indexer.q_input_norm.bias",
                 DType::BF16, {D}, {D}, "weights.hmq", mb);
        add_linear("mtp.dsa.idx.wq_b", "mtp_dense", mp + ".attention.indexer.wq_b.weight", dt_lm5, H_idx * d_idx, D, s_idx, mb);
        add_fused_2d("mtp.dsa.idx.wk_weights", "micro_bf16", DType::BF16, D, {
            {mp + ".attention.indexer.wk.weight", d_idx},
            {mp + ".attention.indexer.weights_proj.weight", H_idx},
        }, 0u, mb);
        add_copy("mtp.dsa.idx.k_norm.weight", "norm", mp + ".attention.indexer.k_norm.weight",
                 DType::BF16, {d_idx}, {d_idx}, "weights.hmq", mb);
        add_copy("mtp.dsa.idx.k_norm.bias", "norm", mp + ".attention.indexer.k_norm.bias",
                 DType::BF16, {d_idx}, {d_idx}, "weights.hmq", mb);
        add_copy("mtp.moe.gate", "micro_bf16", mp + ".gate.weight", DType::BF16, {E, D}, {E, D}, "weights.hmq", mb);
        add_copy("mtp.moe.router_biases", "norm", mp + ".router_biases", DType::FP32, {E}, {E}, "weights.hmq", mb);
        add_linear("mtp.moe.latent_down", "mtp_dense", mp + ".routed_expert_down_proj.weight", dt_lm5, D_lat, D, s_sc, mb);
        add_copy("mtp.moe.latent_norm.weight", "norm", mp + ".routed_expert_norm.weight", DType::BF16, {D_lat}, {D_lat}, "weights.hmq", mb);
        add_linear("mtp.moe.latent_up", "mtp_dense", mp + ".routed_expert_up_proj.weight", dt_lm5, D, D_lat, s_up, mb);
        add_linear("mtp.moe.shared_w1", "mtp_dense", mp + ".shared_experts.w1.weight", dt_lm5, D_exp, D, s_ffn, mb);
        add_linear("mtp.moe.shared_w2", "mtp_dense", mp + ".shared_experts.w2.weight", dt_w2, D, D_exp, 0u, mb);
        add_mxfp4_experts("mtp.moe.", mp, "mtp_routed", mb);
    }

    // 4. Pixtral Vision Encoder -> vision.hmq (ALL lossless BF16 in both bf16 and 5b6b!)
    if (!no_vision && cfg.vision_num_hidden_layers > 0) {
        const int64_t patch_in = 3 * P * P;         // 588
        const int64_t merge_in = Dv * M_sp * M_sp;  // 8192
        add_copy("vision.patch_conv.weight", "vision", "vision_encoder.patch_conv.weight",
                 DType::BF16, {Dv, 3, P, P}, {Dv, patch_in}, "vision.hmq", -1);
        add_copy("vision.ln_pre.weight", "vision", "vision_encoder.ln_pre.weight",
                 DType::BF16, {Dv}, {Dv}, "vision.hmq", -1);
        for (int v = 0; v < cfg.vision_num_hidden_layers; ++v) {
            const std::string sv = "vision_encoder.transformer.layers." + std::to_string(v);
            const std::string dv = "vision.layers." + std::to_string(v) + ".";
            add_copy(dv + "attention_norm.weight", "vision", sv + ".attention_norm.weight",
                     DType::BF16, {Dv}, {Dv}, "vision.hmq", -1);
            add_copy(dv + "ffn_norm.weight", "vision", sv + ".ffn_norm.weight",
                     DType::BF16, {Dv}, {Dv}, "vision.hmq", -1);
            add_fused_2d(dv + "qkv", "vision", DType::BF16, Dv, {
                {sv + ".attention.wq.weight", Dv},
                {sv + ".attention.wk.weight", Dv},
                {sv + ".attention.wv.weight", Dv},
            }, 0u, -1, "vision.hmq");
            add_copy(dv + "wo", "vision", sv + ".attention.wo.weight",
                     DType::BF16, {Dv, Dv}, {Dv, Dv}, "vision.hmq", -1);
            add_fused_2d(dv + "w13", "vision", DType::BF16, Dv, {
                {sv + ".feed_forward.w1.weight", Dv_ff},
                {sv + ".feed_forward.w3.weight", Dv_ff},
            }, 0u, -1, "vision.hmq");
            add_copy(dv + "w2", "vision", sv + ".feed_forward.w2.weight",
                     DType::BF16, {Dv, Dv_ff}, {Dv, Dv_ff}, "vision.hmq", -1);
        }
        add_copy("vision.pre_mm_projector_norm.weight", "vision", "pre_mm_projector_norm.weight",
                 DType::BF16, {Dv}, {Dv}, "vision.hmq", -1);
        add_copy("vision.patch_merger.weight", "vision", "patch_merger.merging_layer.weight",
                 DType::BF16, {Dv, merge_in}, {Dv, merge_in}, "vision.hmq", -1);
        add_copy("vision.adapter.w_in", "vision", "vision_language_adapter.w_in.weight",
                 DType::BF16, {D, Dv}, {D, Dv}, "vision.hmq", -1);
        add_copy("vision.adapter.w_out", "vision", "vision_language_adapter.w_out.weight",
                 DType::BF16, {D, D}, {D, D}, "vision.hmq", -1);
    }

    // 5. Explicit accounting for skipped *.qscale_weight metadata (and omitted MTP/vision if flags set)
    size_t skipped_qscale = 0;
    std::vector<std::string> extras;
    for (const auto& [name, meta] : src_tensors) {
        if (consumed.find(name) != consumed.end()) continue;
        if (ends_with(name, ".qscale_weight") && meta.dtype == DType::FP32) {
            ++skipped_qscale;
            continue;
        }
        if (no_mtp && starts_with(name, "mtp")) {
            continue;
        }
        if (no_vision && (starts_with(name, "vision_encoder.") ||
                          starts_with(name, "patch_merger.") ||
                          starts_with(name, "pre_mm_projector_norm.") ||
                          starts_with(name, "vision_language_adapter."))) {
            continue;
        }
        extras.push_back(name);
    }
    if (!extras.empty()) {
        std::sort(extras.begin(), extras.end());
        std::ostringstream oss;
        oss << "NemoChonk conversion plan coverage mismatch: " << extras.size()
            << " unexpected source tensor(s) (first: " << extras.front() << ")";
        throw std::runtime_error(oss.str());
    }
    if (out_skipped_qscale_count) {
        *out_skipped_qscale_count = skipped_qscale;
    }

    // Sort deterministically by (dst_file, dst_name)
    std::sort(plan.begin(), plan.end(), [](const NemoChonkConversionItem& a, const NemoChonkConversionItem& b) {
        if (a.dst_file != b.dst_file) return a.dst_file < b.dst_file;
        return a.dst_name < b.dst_name;
    });

    return plan;
}

} // namespace hm
