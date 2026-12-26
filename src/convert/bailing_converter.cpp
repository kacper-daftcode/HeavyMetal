#include "hm/converter.hpp"
#include "hm/json.hpp"
#include "hm/model_spec.hpp"
#include "hm/quant_spec.hpp"
#include "hm/safetensors.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <exception>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

namespace hm {
namespace {

void pwrite_all(int fd, const void* buf, size_t nbytes, uint64_t offset) {
    const uint8_t* p = static_cast<const uint8_t*>(buf);
    size_t written = 0;
    while (written < nbytes) {
        ssize_t r = ::pwrite(fd, p + written, nbytes - written, static_cast<off_t>(offset + written));
        if (r < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error(std::string("pwrite failed: ") + std::strerror(errno));
        }
        if (r == 0) {
            throw std::runtime_error("pwrite returned 0 bytes");
        }
        written += static_cast<size_t>(r);
    }
}

int open_output_file(const std::filesystem::path& path, uint64_t total_size) {
    int fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) {
        throw std::runtime_error("Failed to create output file: " + path.string());
    }
    ::fcntl(fd, F_NOCACHE, 1);
    if (::ftruncate(fd, static_cast<off_t>(total_size)) != 0) {
        ::close(fd);
        throw std::runtime_error("ftruncate failed on: " + path.string());
    }
    return fd;
}

enum class BailingOpKind : uint8_t {
    CopyRaw,           // Copy 1 tensor directly (BF16/FP16)
    StackRawAxis0,     // Stack N raw tensors vertically along axis 0 (e.g. qkv_conv1d, lora_A, lora_B)
    Mlx4Repack2D,      // Lossless MLX U32+scales+biases -> AFFINE4_G64 (single or Shared-X vertical fuse)
    Mlx4ExpertsGateUp, // Per-expert vertical fuse [E, inter, K] gate + up -> [E, 2*inter, K] AFFINE4_G64
    Mlx4ExpertsDown,   // Lossless 3D experts [E, H, inter] MLX4 -> AFFINE4_G64
    MlaMergeGProj,     // Dequant g_proj [16, H] + lora_scale * B @ A -> exact BF16 [16, H]
    MlaAbsorbedUkT,    // Dequant kv_b_proj (+ LoRA) -> transpose W_uk to BF16 [H, kv_rank, qk_nope]
    MlaAbsorbedUv,     // Dequant kv_b_proj (+ LoRA) -> W_uv BF16 [H, v_dim, kv_rank]
};

struct BailingPlanItem {
    std::string dst_name;
    std::string role;
    DType dst_dtype = DType::BF16;
    std::vector<int64_t> dst_shape;
    BailingOpKind kind = BailingOpKind::CopyRaw;
    bool from_lora = false;
    std::vector<std::string> src_prefixes; // Prefix without .weight/.scales/.biases for MLX4, or full key for raw
    std::vector<HmqSplitInfo> splits;
};

// Interleave separate BF16 scales[n] and biases[n] into packed AffineScaleBias[n]
inline void interleave_scale_bias(
    const bf16_t* scales,
    const bf16_t* biases,
    size_t count,
    AffineScaleBias* out
) noexcept {
    for (size_t i = 0; i < count; ++i) {
        out[i].scale = scales[i];
        out[i].bias = biases[i];
    }
}

// Dequantize a 2D MLX4 tensor [N, K] (row range [r0, r0+rc)) into FP32, optionally adding lora_scale * B[r] @ A.
void dequant_mlx4_with_optional_lora_f32(
    const SafetensorsReader& model_st,
    const SafetensorsReader* lora_st,
    const std::string& prefix,
    float lora_scale,
    size_t N,
    size_t K,
    std::vector<float>& out_f32
) {
    const TensorView tv_w = model_st.get_tensor(prefix + ".weight");
    const TensorView tv_s = model_st.get_tensor(prefix + ".scales");
    const TensorView tv_b = model_st.get_tensor(prefix + ".biases");
    const size_t n_grp = K / kGroupSize;
    if (tv_w.dtype != DType::UINT32 || tv_s.dtype != DType::BF16 || tv_b.dtype != DType::BF16) {
        throw std::runtime_error("Expected MLX4 U32+BF16 tensors for: " + prefix);
    }

    out_f32.resize(N * K);
    const uint8_t* w_bytes = tv_w.data;
    const auto* scales = reinterpret_cast<const bf16_t*>(tv_s.data);
    const auto* biases = reinterpret_cast<const bf16_t*>(tv_b.data);

    for (size_t r = 0; r < N; ++r) {
        for (size_t g = 0; g < n_grp; ++g) {
            const size_t gidx = r * n_grp + g;
            AffineScaleBias sb{scales[gidx], biases[gidx]};
            dequantize_affine4_group_f32(w_bytes + gidx * kAffine4GroupBytes, sb,
                                         out_f32.data() + r * K + g * kGroupSize);
        }
    }

    if (lora_st && lora_st->metadata().count(prefix + ".lora_A") &&
        lora_st->metadata().count(prefix + ".lora_B")) {
        const TensorView tv_a = lora_st->get_tensor(prefix + ".lora_A");
        const TensorView tv_b_l = lora_st->get_tensor(prefix + ".lora_B");
        const size_t rank = static_cast<size_t>(tv_a.shape[0]);
        if (static_cast<size_t>(tv_a.shape[1]) != K ||
            static_cast<size_t>(tv_b_l.shape[0]) != N ||
            static_cast<size_t>(tv_b_l.shape[1]) != rank) {
            throw std::runtime_error("LoRA shape mismatch for: " + prefix);
        }

        auto load_f32 = [](const TensorView& tv, std::vector<float>& dst) {
            const size_t n = tv.nbytes / ((tv.dtype == DType::FP32) ? 4u : 2u);
            dst.resize(n);
            if (tv.dtype == DType::FP16) {
                const auto* p = reinterpret_cast<const uint16_t*>(tv.data);
                for (size_t i = 0; i < n; ++i) dst[i] = fp16_to_float(p[i]);
            } else if (tv.dtype == DType::BF16) {
                const auto* p = reinterpret_cast<const bf16_t*>(tv.data);
                for (size_t i = 0; i < n; ++i) dst[i] = bf16_to_float(p[i]);
            } else if (tv.dtype == DType::FP32) {
                std::memcpy(dst.data(), tv.data, n * sizeof(float));
            } else {
                throw std::runtime_error("Unsupported LoRA dtype");
            }
        };

        std::vector<float> A_f32, B_f32;
        load_f32(tv_a, A_f32);
        load_f32(tv_b_l, B_f32);

        for (size_t r = 0; r < N; ++r) {
            float* out_row = out_f32.data() + r * K;
            const float* b_row = B_f32.data() + r * rank;
            for (size_t rk = 0; rk < rank; ++rk) {
                const float br = b_row[rk] * lora_scale;
                const float* a_row = A_f32.data() + rk * K;
                for (size_t k = 0; k < K; ++k) {
                    out_row[k] += br * a_row[k];
                }
            }
        }
    }
}

std::filesystem::path find_lora_file(const std::filesystem::path& src_dir) {
    if (std::filesystem::exists(src_dir / "lora_edge0_8b.safetensors")) {
        return src_dir / "lora_edge0_8b.safetensors";
    }
    for (const auto& entry : std::filesystem::directory_iterator(src_dir)) {
        if (!entry.is_regular_file()) continue;
        const std::string fn = entry.path().filename().string();
        if (fn.rfind("lora_", 0) == 0 && fn.size() > 12 &&
            fn.substr(fn.size() - 12) == ".safetensors") {
            return entry.path();
        }
    }
    return {};
}

// Parse r & alpha from safetensors __metadata__ if available; default to r=16, alpha=32.
void parse_lora_meta_from_file(const std::filesystem::path& path, int& out_r, float& out_alpha) {
    out_r = 16;
    out_alpha = 32.0f;
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return;
    uint64_t hdr_len = 0;
    ifs.read(reinterpret_cast<char*>(&hdr_len), 8);
    if (!ifs || hdr_len == 0 || hdr_len > (16ull << 20)) return;
    std::string hdr_str(static_cast<size_t>(hdr_len), '\0');
    ifs.read(hdr_str.data(), static_cast<std::streamsize>(hdr_len));
    if (!ifs) return;
    try {
        JsonValue hdr = JsonValue::parse(hdr_str);
        const auto* meta = hdr.find("__metadata__");
        if (!meta || !meta->is_object()) return;
        const JsonValue* src_obj = meta;
        JsonValue nested;
        if (const auto* inner = meta->find("__metadata__"); inner && inner->is_string()) {
            nested = JsonValue::parse(inner->as_string());
            if (nested.is_object()) src_obj = &nested;
        }
        if (const auto* rv = src_obj->find("r")) {
            out_r = rv->is_string() ? std::stoi(rv->as_string()) : static_cast<int>(rv->as_int());
        }
        if (const auto* av = src_obj->find("alpha")) {
            out_alpha = av->is_string() ? std::stof(av->as_string()) : static_cast<float>(av->as_double());
        }
    } catch (...) {
        // Keep defaults r=16, alpha=32.0
    }
}

} // namespace

ConvertStats convert_bailing_checkpoint(const ConvertOptions& opts) {
    const auto t_start = std::chrono::steady_clock::now();
    ConvertStats stats;

    if (!std::filesystem::exists(opts.src_dir / "config.json")) {
        throw std::runtime_error("Missing config.json in source dir: " + opts.src_dir.string());
    }
    std::filesystem::create_directories(opts.dst_dir);

    BailingConfig cfg = parse_bailing_config_file(opts.src_dir / "config.json");

    SafetensorsReader model_st;
    model_st.open(opts.src_dir);
    stats.source_tensor_count = model_st.metadata().size();

    SafetensorsReader lora_st;
    bool has_lora = false;
    std::filesystem::path lora_path;
    if (opts.include_lora) {
        lora_path = find_lora_file(opts.src_dir);
        if (!lora_path.empty()) {
            lora_st.open_file(lora_path);
            has_lora = !lora_st.metadata().empty();
            if (has_lora) {
                parse_lora_meta_from_file(lora_path, cfg.lora_rank, cfg.lora_alpha);
                cfg.lora_enabled = true;
            }
        }
    }
    const float lora_scale = (cfg.lora_rank > 0) ? (cfg.lora_alpha / static_cast<float>(cfg.lora_rank)) : 1.0f;

    auto has_lora_pair = [&](const std::string& pfx) -> bool {
        return has_lora &&
               lora_st.metadata().count(pfx + ".lora_A") > 0 &&
               lora_st.metadata().count(pfx + ".lora_B") > 0;
    };

    auto get_mlx4_2d_shape = [&](const std::string& pfx) -> std::pair<int64_t, int64_t> {
        const auto& m = model_st.metadata().at(pfx + ".weight");
        if (m.dtype != DType::UINT32 || m.shape.size() != 2) {
            throw std::runtime_error("Expected 2D U32 MLX4 tensor: " + pfx + ".weight");
        }
        return {m.shape[0], m.shape[1] * 8};
    };

    std::vector<BailingPlanItem> plan;
    plan.reserve(512);

    auto add_raw = [&](const std::string& dst_name, const std::string& role,
                       const std::string& src_key, bool from_lora = false) {
        const auto& meta = (from_lora ? lora_st : model_st).metadata().at(src_key);
        BailingPlanItem it;
        it.dst_name = dst_name;
        it.role = role;
        it.dst_dtype = meta.dtype;
        it.dst_shape = meta.shape;
        it.kind = BailingOpKind::CopyRaw;
        it.from_lora = from_lora;
        it.src_prefixes = {src_key};
        plan.push_back(std::move(it));
    };

    auto add_mlx4_2d = [&](const std::string& dst_name, const std::string& role,
                           const std::vector<std::string>& prefixes) {
        int64_t total_n = 0;
        int64_t common_k = -1;
        std::vector<HmqSplitInfo> splits;
        for (const auto& pfx : prefixes) {
            auto [n, k] = get_mlx4_2d_shape(pfx);
            if (common_k < 0) common_k = k;
            else if (common_k != k) {
                throw std::runtime_error("Shared-X K mismatch in " + dst_name + " for " + pfx);
            }
            total_n += n;
            if (prefixes.size() > 1) splits.push_back({pfx + ".weight", n});
        }
        BailingPlanItem it;
        it.dst_name = dst_name;
        it.role = role;
        it.dst_dtype = DType::AFFINE4_G64;
        it.dst_shape = {total_n, common_k};
        it.kind = BailingOpKind::Mlx4Repack2D;
        it.src_prefixes = prefixes;
        it.splits = std::move(splits);
        plan.push_back(std::move(it));
    };

    auto add_fused_lora_pair = [&](const std::string& dst_base, const std::vector<std::string>& prefixes) {
        if (!has_lora) return;
        for (const auto& pfx : prefixes) {
            if (!has_lora_pair(pfx)) return;
        }
        std::vector<std::string> a_keys, b_keys;
        int64_t total_a_rows = 0, common_k = -1;
        int64_t total_b_rows = 0, common_r = -1;
        DType lora_dt = DType::FP16;
        for (const auto& pfx : prefixes) {
            const std::string ak = pfx + ".lora_A";
            const std::string bk = pfx + ".lora_B";
            const auto& ma = lora_st.metadata().at(ak);
            const auto& mb = lora_st.metadata().at(bk);
            lora_dt = ma.dtype;
            if (common_k < 0) common_k = ma.shape[1];
            else if (common_k != ma.shape[1]) throw std::runtime_error("LoRA A K mismatch for " + dst_base);
            if (common_r < 0) common_r = mb.shape[1];
            else if (common_r != mb.shape[1]) throw std::runtime_error("LoRA B rank mismatch for " + dst_base);
            total_a_rows += ma.shape[0];
            total_b_rows += mb.shape[0];
            a_keys.push_back(ak);
            b_keys.push_back(bk);
        }
        {
            BailingPlanItem it;
            it.dst_name = dst_base + ".lora_A";
            it.role = "lora";
            it.dst_dtype = lora_dt;
            it.dst_shape = {total_a_rows, common_k};
            it.kind = (a_keys.size() == 1) ? BailingOpKind::CopyRaw : BailingOpKind::StackRawAxis0;
            it.from_lora = true;
            it.src_prefixes = std::move(a_keys);
            plan.push_back(std::move(it));
        }
        {
            BailingPlanItem it;
            it.dst_name = dst_base + ".lora_B";
            it.role = "lora";
            it.dst_dtype = lora_dt;
            it.dst_shape = {total_b_rows, common_r};
            it.kind = (b_keys.size() == 1) ? BailingOpKind::CopyRaw : BailingOpKind::StackRawAxis0;
            it.from_lora = true;
            it.src_prefixes = std::move(b_keys);
            plan.push_back(std::move(it));
        }
    };

    // 1. Embeddings, final norm, lm_head
    add_mlx4_2d("model.word_embeddings.weight", "embed", {"model.word_embeddings"});
    add_raw("model.norm.weight", "norm", "model.norm.weight");
    add_mlx4_2d("lm_head.weight", "head", {"lm_head"});

    // 2. All 24 layers
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        const std::string p = "model.layers." + std::to_string(l) + ".";
        add_raw(p + "input_layernorm.weight", "norm", p + "input_layernorm.weight");
        add_raw(p + "post_attention_layernorm.weight", "norm", p + "post_attention_layernorm.weight");

        if (cfg.is_mla_layer(l)) {
            // MLA layer (layers 3, 7, 11, 15, 19, 23)
            add_mlx4_2d(p + "attention.qkv_a_proj.weight", "dense", {
                p + "attention.q_a_proj",
                p + "attention.kv_a_proj_with_mqa",
            });
            add_raw(p + "attention.q_a_layernorm.weight", "norm", p + "attention.q_a_layernorm.weight");
            add_raw(p + "attention.kv_a_layernorm.weight", "norm", p + "attention.kv_a_layernorm.weight");

            // Exact merged BF16 g_proj [16, 1536] (49 KB/layer; eliminates LoRA dispatch!)
            {
                BailingPlanItem it;
                it.dst_name = p + "attention.g_proj.weight";
                it.role = "micro_bf16";
                it.dst_dtype = DType::BF16;
                it.dst_shape = {cfg.num_attention_heads, cfg.hidden_size};
                it.kind = BailingOpKind::MlaMergeGProj;
                it.src_prefixes = {p + "attention.g_proj"};
                plan.push_back(std::move(it));
            }

            // q_b_proj [3072, 256] AFFINE4_G64 + LoRA
            add_mlx4_2d(p + "attention.q_b_proj.weight", "dense", {p + "attention.q_b_proj"});
            add_fused_lora_pair(p + "attention.q_b_proj", {p + "attention.q_b_proj"});

            // Pre-merged absorbed MLA weights (dequant(kv_b_proj) + exact Recover-LoRA!):
            //   kv_b_uk_t: [num_heads, kv_lora_rank, qk_nope_head_dim] = [16, 512, 128] BF16 (contiguous along qk_nope!)
            //   kv_b_uv  : [num_heads, v_head_dim, kv_lora_rank]       = [16, 128, 512] BF16 (contiguous along kv_lora_rank!)
            {
                BailingPlanItem uk;
                uk.dst_name = p + "attention.kv_b_uk_t.weight";
                uk.role = "mla_absorbed";
                uk.dst_dtype = DType::BF16;
                uk.dst_shape = {cfg.num_attention_heads, cfg.kv_lora_rank, cfg.qk_nope_head_dim};
                uk.kind = BailingOpKind::MlaAbsorbedUkT;
                uk.src_prefixes = {p + "attention.kv_b_proj"};
                plan.push_back(std::move(uk));

                BailingPlanItem uv;
                uv.dst_name = p + "attention.kv_b_uv.weight";
                uv.role = "mla_absorbed";
                uv.dst_dtype = DType::BF16;
                uv.dst_shape = {cfg.num_attention_heads, cfg.v_head_dim, cfg.kv_lora_rank};
                uv.kind = BailingOpKind::MlaAbsorbedUv;
                uv.src_prefixes = {p + "attention.kv_b_proj"};
                plan.push_back(std::move(uv));
            }

            // dense [1536, 2048] AFFINE4_G64 + LoRA
            add_mlx4_2d(p + "attention.dense.weight", "dense", {p + "attention.dense"});
            add_fused_lora_pair(p + "attention.dense", {p + "attention.dense"});
        } else {
            // KDA layer (18 layers)
            const std::vector<std::string> qkvfgb = {
                p + "attention.q_proj",
                p + "attention.k_proj",
                p + "attention.v_proj",
                p + "attention.f_proj",
                p + "attention.g_proj",
                p + "attention.b_proj",
            };
            add_mlx4_2d(p + "attention.qkvfgb_proj.weight", "dense", qkvfgb);
            add_fused_lora_pair(p + "attention.qkvfgb_proj", qkvfgb);

            // Fused q/k/v conv1d [6144, 4] BF16
            {
                BailingPlanItem cv;
                cv.dst_name = p + "attention.qkv_conv1d.weight";
                cv.role = "norm";
                cv.dst_dtype = DType::BF16;
                cv.dst_shape = {3 * cfg.num_attention_heads * cfg.head_dim, cfg.short_conv_kernel_size};
                cv.kind = BailingOpKind::StackRawAxis0;
                cv.src_prefixes = {
                    p + "attention.q_conv1d.weight",
                    p + "attention.k_conv1d.weight",
                    p + "attention.v_conv1d.weight",
                };
                plan.push_back(std::move(cv));
            }
            add_raw(p + "attention.A_log", "norm", p + "attention.A_log");
            add_raw(p + "attention.dt_bias", "norm", p + "attention.dt_bias");
            add_raw(p + "attention.o_norm.weight", "norm", p + "attention.o_norm.weight");

            // o_proj [1536, 2048] AFFINE4_G64 + LoRA
            add_mlx4_2d(p + "attention.o_proj.weight", "dense", {p + "attention.o_proj"});
            add_fused_lora_pair(p + "attention.o_proj", {p + "attention.o_proj"});
        }

        if (l < cfg.first_k_dense_replace) {
            // Dense SwiGLU MLP (layer 0)
            const std::vector<std::string> gu = {p + "mlp.gate_proj", p + "mlp.up_proj"};
            add_mlx4_2d(p + "mlp.gate_up_proj.weight", "dense", gu);
            add_fused_lora_pair(p + "mlp.gate_up_proj", gu);
            add_mlx4_2d(p + "mlp.down_proj.weight", "dense", {p + "mlp.down_proj"});
            add_fused_lora_pair(p + "mlp.down_proj", {p + "mlp.down_proj"});
        } else {
            // Sparse MoE + Shared Expert (layers 1..23)
            add_raw(p + "mlp.gate.weight", "micro_bf16", p + "mlp.gate.weight");
            add_raw(p + "mlp.gate.expert_bias", "norm", p + "mlp.gate.expert_bias");

            add_mlx4_2d(p + "mlp.shared_experts.gate_up_proj.weight", "dense", {
                p + "mlp.shared_experts.gate_proj",
                p + "mlp.shared_experts.up_proj",
            });
            add_mlx4_2d(p + "mlp.shared_experts.down_proj.weight", "dense", {
                p + "mlp.shared_experts.down_proj",
            });

            {
                BailingPlanItem egu;
                egu.dst_name = p + "mlp.experts.gate_up_proj";
                egu.role = "routed";
                egu.dst_dtype = DType::AFFINE4_G64;
                egu.dst_shape = {cfg.num_experts, 2 * cfg.moe_intermediate_size, cfg.hidden_size};
                egu.kind = BailingOpKind::Mlx4ExpertsGateUp;
                egu.src_prefixes = {p + "mlp.experts.gate_proj", p + "mlp.experts.up_proj"};
                plan.push_back(std::move(egu));

                BailingPlanItem edn;
                edn.dst_name = p + "mlp.experts.down_proj";
                edn.role = "routed";
                edn.dst_dtype = DType::AFFINE4_G64;
                edn.dst_shape = {cfg.num_experts, cfg.hidden_size, cfg.moe_intermediate_size};
                edn.kind = BailingOpKind::Mlx4ExpertsDown;
                edn.src_prefixes = {p + "mlp.experts.down_proj"};
                plan.push_back(std::move(edn));
            }
        }
    }

    // Sort deterministically by name
    std::sort(plan.begin(), plan.end(), [](const BailingPlanItem& a, const BailingPlanItem& b) {
        return a.dst_name < b.dst_name;
    });
    stats.output_tensor_count = plan.size();

    // Lay out aligned offsets in weights.hmq
    uint64_t cursor = align_up(sizeof(HmqFileHeader), kTensorAlign);
    HmqManifest manifest;
    manifest.format_version = kHmqFormatVersion;
    manifest.model_type = "bailing_moe_v3";
    manifest.quant_mode = QuantMode::Affine4b;
    manifest.group_size = kGroupSize;
    manifest.head_bf16 = false;
    manifest.bailing_config = cfg;
    manifest.tensors.reserve(plan.size());

    for (const auto& it : plan) {
        uint64_t data_bytes = 0, sb_bytes = 0;
        compute_tensor_storage_bytes(it.dst_dtype, it.dst_shape, data_bytes, sb_bytes);
        HmqTensorEntry e;
        e.name = it.dst_name;
        e.role = it.role;
        e.file = "weights.hmq";
        e.dtype = it.dst_dtype;
        e.shape = it.dst_shape;
        e.data_bytes = data_bytes;
        e.sb_bytes = sb_bytes;
        e.group_size = e.is_quantized() ? kGroupSize : 0;
        e.splits = it.splits;

        cursor = align_up(cursor, kTensorAlign);
        e.data_offset = cursor;
        cursor += data_bytes;
        if (sb_bytes > 0) {
            cursor = align_up(cursor, kTensorAlign);
            e.sb_offset = cursor;
            cursor += sb_bytes;
        }
        manifest.tensors.push_back(std::move(e));
    }

    const uint64_t total_weights_bytes = align_up(cursor, kPageSize);
    manifest.weights_file_bytes = total_weights_bytes;
    manifest.ple_file_bytes = 0;
    stats.weights_bytes = total_weights_bytes;
    stats.ple_bytes = 0;

    const int nthreads = (opts.num_threads > 0)
                             ? opts.num_threads
                             : std::max(1, static_cast<int>(std::thread::hardware_concurrency()));

    if (opts.verbose) {
        std::printf("[HeavyMetal] Converting Edge0 / BailingMoeV3 (native AFFINE4_G64%s) using %d threads\n",
                    has_lora ? " + Recover-LoRA r=16" : " (no LoRA)",
                    nthreads);
        std::printf("  Source tensors : %zu (+ %zu LoRA tensors)\n",
                    stats.source_tensor_count, has_lora ? lora_st.metadata().size() : 0ul);
        std::printf("  Output tensors : %zu (Shared-X + Absorbed MLA W_uk_T/W_uv)\n",
                    stats.output_tensor_count);
        std::printf("  weights.hmq    : %.2f GiB (%llu B, 16 KiB page-aligned)\n",
                    static_cast<double>(total_weights_bytes) / (1024.0 * 1024.0 * 1024.0),
                    static_cast<unsigned long long>(total_weights_bytes));
        std::fflush(stdout);
    }

    const auto t_w0 = std::chrono::steady_clock::now();
    const auto weights_path = opts.dst_dir / "weights.hmq";
    int wfd = open_output_file(weights_path, total_weights_bytes);

    std::atomic<size_t> next_item{0};
    std::atomic<bool> has_err{false};
    std::mutex err_mtx;
    std::exception_ptr first_err = nullptr;

    auto worker_fn = [&]() {
        std::vector<AffineScaleBias> sb_tmp;
        std::vector<float> f32_tmp;
        std::vector<bf16_t> bf16_tmp;

        while (true) {
            if (has_err.load(std::memory_order_acquire)) return;
            const size_t idx = next_item.fetch_add(1, std::memory_order_relaxed);
            if (idx >= plan.size()) break;

            try {
                const auto& it = plan[idx];
                const auto& e = manifest.tensors[idx];

                switch (it.kind) {
                    case BailingOpKind::CopyRaw: {
                        const auto& st = it.from_lora ? lora_st : model_st;
                        const TensorView tv = st.get_tensor(it.src_prefixes[0]);
                        if (tv.nbytes != e.data_bytes) {
                            throw std::runtime_error("Raw byte size mismatch for " + e.name);
                        }
                        pwrite_all(wfd, tv.data, tv.nbytes, e.data_offset);
                        break;
                    }
                    case BailingOpKind::StackRawAxis0: {
                        const auto& st = it.from_lora ? lora_st : model_st;
                        uint64_t dst_off = e.data_offset;
                        for (const auto& k : it.src_prefixes) {
                            const TensorView tv = st.get_tensor(k);
                            pwrite_all(wfd, tv.data, tv.nbytes, dst_off);
                            dst_off += tv.nbytes;
                        }
                        if (dst_off != e.data_offset + e.data_bytes) {
                            throw std::runtime_error("StackRawAxis0 byte count mismatch for " + e.name);
                        }
                        break;
                    }
                    case BailingOpKind::Mlx4Repack2D: {
                        uint64_t q_off = e.data_offset;
                        uint64_t sb_off = e.sb_offset;
                        for (const auto& pfx : it.src_prefixes) {
                            const TensorView tv_w = model_st.get_tensor(pfx + ".weight");
                            const TensorView tv_s = model_st.get_tensor(pfx + ".scales");
                            const TensorView tv_b = model_st.get_tensor(pfx + ".biases");
                            // MLX U32 LSB-first nibble order is byte-for-byte identical to AFFINE4_G64!
                            pwrite_all(wfd, tv_w.data, tv_w.nbytes, q_off);
                            q_off += tv_w.nbytes;

                            const size_t n_sb = tv_s.nbytes / sizeof(bf16_t);
                            sb_tmp.resize(n_sb);
                            interleave_scale_bias(
                                reinterpret_cast<const bf16_t*>(tv_s.data),
                                reinterpret_cast<const bf16_t*>(tv_b.data),
                                n_sb,
                                sb_tmp.data()
                            );
                            pwrite_all(wfd, sb_tmp.data(), n_sb * sizeof(AffineScaleBias), sb_off);
                            sb_off += n_sb * sizeof(AffineScaleBias);
                        }
                        if (q_off != e.data_offset + e.data_bytes ||
                            sb_off != e.sb_offset + e.sb_bytes) {
                            throw std::runtime_error("Mlx4Repack2D size mismatch for " + e.name);
                        }
                        break;
                    }
                    case BailingOpKind::Mlx4ExpertsGateUp: {
                        const TensorView gw = model_st.get_tensor(it.src_prefixes[0] + ".weight");
                        const TensorView gs = model_st.get_tensor(it.src_prefixes[0] + ".scales");
                        const TensorView gb = model_st.get_tensor(it.src_prefixes[0] + ".biases");
                        const TensorView uw = model_st.get_tensor(it.src_prefixes[1] + ".weight");
                        const TensorView us = model_st.get_tensor(it.src_prefixes[1] + ".scales");
                        const TensorView ub = model_st.get_tensor(it.src_prefixes[1] + ".biases");

                        const size_t E = static_cast<size_t>(e.shape[0]);
                        const size_t inter = static_cast<size_t>(e.shape[1]) / 2u;
                        const size_t K = static_cast<size_t>(e.shape[2]);
                        const size_t exp_q_bytes = inter * (K / 2u);
                        const size_t exp_sb_cnt = inter * (K / kGroupSize);
                        const size_t exp_sb_bytes = exp_sb_cnt * sizeof(AffineScaleBias);

                        sb_tmp.resize(exp_sb_cnt * 2u);
                        for (size_t ex = 0; ex < E; ++ex) {
                            const uint64_t dst_q = e.data_offset + ex * (2u * exp_q_bytes);
                            pwrite_all(wfd, gw.data + ex * exp_q_bytes, exp_q_bytes, dst_q);
                            pwrite_all(wfd, uw.data + ex * exp_q_bytes, exp_q_bytes, dst_q + exp_q_bytes);

                            interleave_scale_bias(
                                reinterpret_cast<const bf16_t*>(gs.data) + ex * exp_sb_cnt,
                                reinterpret_cast<const bf16_t*>(gb.data) + ex * exp_sb_cnt,
                                exp_sb_cnt,
                                sb_tmp.data()
                            );
                            interleave_scale_bias(
                                reinterpret_cast<const bf16_t*>(us.data) + ex * exp_sb_cnt,
                                reinterpret_cast<const bf16_t*>(ub.data) + ex * exp_sb_cnt,
                                exp_sb_cnt,
                                sb_tmp.data() + exp_sb_cnt
                            );
                            const uint64_t dst_sb = e.sb_offset + ex * (2u * exp_sb_bytes);
                            pwrite_all(wfd, sb_tmp.data(), 2u * exp_sb_bytes, dst_sb);
                        }
                        break;
                    }
                    case BailingOpKind::Mlx4ExpertsDown: {
                        const TensorView dw = model_st.get_tensor(it.src_prefixes[0] + ".weight");
                        const TensorView ds = model_st.get_tensor(it.src_prefixes[0] + ".scales");
                        const TensorView db = model_st.get_tensor(it.src_prefixes[0] + ".biases");
                        pwrite_all(wfd, dw.data, dw.nbytes, e.data_offset);
                        const size_t n_sb = ds.nbytes / sizeof(bf16_t);
                        sb_tmp.resize(n_sb);
                        interleave_scale_bias(
                            reinterpret_cast<const bf16_t*>(ds.data),
                            reinterpret_cast<const bf16_t*>(db.data),
                            n_sb,
                            sb_tmp.data()
                        );
                        pwrite_all(wfd, sb_tmp.data(), n_sb * sizeof(AffineScaleBias), e.sb_offset);
                        break;
                    }
                    case BailingOpKind::MlaMergeGProj: {
                        const size_t N = static_cast<size_t>(e.shape[0]);
                        const size_t K = static_cast<size_t>(e.shape[1]);
                        dequant_mlx4_with_optional_lora_f32(
                            model_st, has_lora ? &lora_st : nullptr,
                            it.src_prefixes[0], lora_scale, N, K, f32_tmp
                        );
                        bf16_tmp.resize(N * K);
                        for (size_t i = 0; i < N * K; ++i) bf16_tmp[i] = float_to_bf16_rne(f32_tmp[i]);
                        pwrite_all(wfd, bf16_tmp.data(), bf16_tmp.size() * sizeof(bf16_t), e.data_offset);
                        break;
                    }
                    case BailingOpKind::MlaAbsorbedUkT:
                    case BailingOpKind::MlaAbsorbedUv: {
                        const size_t H = static_cast<size_t>(cfg.num_attention_heads);
                        const size_t d_nope = static_cast<size_t>(cfg.qk_nope_head_dim);
                        const size_t d_v = static_cast<size_t>(cfg.v_head_dim);
                        const size_t kv_rank = static_cast<size_t>(cfg.kv_lora_rank);
                        const size_t full_N = H * (d_nope + d_v);
                        dequant_mlx4_with_optional_lora_f32(
                            model_st, has_lora ? &lora_st : nullptr,
                            it.src_prefixes[0], lora_scale, full_N, kv_rank, f32_tmp
                        );
                        if (it.kind == BailingOpKind::MlaAbsorbedUkT) {
                            // Transpose each head's W_uk [d_nope, kv_rank] -> [kv_rank, d_nope] BF16
                            bf16_tmp.resize(H * kv_rank * d_nope);
                            for (size_t h = 0; h < H; ++h) {
                                const size_t src_row_base = h * (d_nope + d_v);
                                for (size_t dk = 0; dk < d_nope; ++dk) {
                                    const float* src_row = f32_tmp.data() + (src_row_base + dk) * kv_rank;
                                    for (size_t r = 0; r < kv_rank; ++r) {
                                        bf16_tmp[(h * kv_rank + r) * d_nope + dk] = float_to_bf16_rne(src_row[r]);
                                    }
                                }
                            }
                        } else {
                            // Extract each head's W_uv [d_v, kv_rank] BF16
                            bf16_tmp.resize(H * d_v * kv_rank);
                            for (size_t h = 0; h < H; ++h) {
                                const size_t src_row_base = h * (d_nope + d_v) + d_nope;
                                for (size_t dv = 0; dv < d_v; ++dv) {
                                    const float* src_row = f32_tmp.data() + (src_row_base + dv) * kv_rank;
                                    bf16_t* dst_row = bf16_tmp.data() + (h * d_v + dv) * kv_rank;
                                    for (size_t r = 0; r < kv_rank; ++r) {
                                        dst_row[r] = float_to_bf16_rne(src_row[r]);
                                    }
                                }
                            }
                        }
                        pwrite_all(wfd, bf16_tmp.data(), bf16_tmp.size() * sizeof(bf16_t), e.data_offset);
                        break;
                    }
                }
            } catch (...) {
                std::lock_guard<std::mutex> lk(err_mtx);
                if (!first_err) first_err = std::current_exception();
                has_err.store(true, std::memory_order_release);
                return;
            }
        }
    };

    std::vector<std::thread> pool;
    pool.reserve(static_cast<size_t>(nthreads));
    for (int t = 0; t < nthreads; ++t) pool.emplace_back(worker_fn);
    for (auto& th : pool) th.join();

    if (first_err) {
        ::close(wfd);
        std::rethrow_exception(first_err);
    }

    HmqFileHeader hdr{};
    std::memcpy(hdr.magic, kHmqMagic, sizeof(hdr.magic));
    hdr.version = kHmqFormatVersion;
    hdr.group_size = kGroupSize;
    hdr.quant_mode = static_cast<uint32_t>(QuantMode::Affine4b);
    hdr.tensor_align = static_cast<uint32_t>(kTensorAlign);
    hdr.tensor_count = manifest.tensors.size();
    hdr.payload_bytes = total_weights_bytes;
    pwrite_all(wfd, &hdr, sizeof(hdr), 0);
    ::close(wfd);

    const auto t_w1 = std::chrono::steady_clock::now();
    stats.elapsed_weights_sec = std::chrono::duration<double>(t_w1 - t_w0).count();

    static const char* kAuxFiles[] = {
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "chat_template.jinja",
    };
    for (const char* f : kAuxFiles) {
        auto src_f = opts.src_dir / f;
        if (std::filesystem::exists(src_f)) {
            std::filesystem::copy_file(src_f, opts.dst_dir / f,
                                       std::filesystem::copy_options::overwrite_existing);
        }
    }

    manifest.save_to_file(opts.dst_dir / "manifest.json");

    const auto t_end = std::chrono::steady_clock::now();
    stats.elapsed_total_sec = std::chrono::duration<double>(t_end - t_start).count();
    if (opts.verbose) {
        std::printf("[HeavyMetal] Edge0 HMQ v1 conversion done in %.2f s (%.2f GB/s) -> %s\n",
                    stats.elapsed_total_sec,
                    static_cast<double>(total_weights_bytes) / 1e9 / std::max(1e-6, stats.elapsed_weights_sec),
                    opts.dst_dir.c_str());
    }
    return stats;
}

ConvertStats convert_checkpoint(const ConvertOptions& opts) {
    const std::string arch = detect_source_model_type_from_dir(opts.src_dir);
    if (arch == "nemochonk") {
        return convert_nemochonk_to_hmq(opts);
    }
    if (arch == "dory2") {
        return convert_dory2_to_hmq(opts);
    }
    if (arch == "bailing_moe_v3") {
        return convert_bailing_checkpoint(opts);
    }
    if (arch == "qwen4_moe") {
        return convert_qwen4_checkpoint(opts);
    }
    throw std::runtime_error("Unsupported source model architecture: " + arch);
}

} // namespace hm
