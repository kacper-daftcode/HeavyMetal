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

} // namespace hm
