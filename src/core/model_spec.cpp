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

    out_sb_bytes = 0;
    switch (dtype) {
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

} // namespace hm
