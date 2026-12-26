#include "hm/loader.hpp"
#include "hm/metal_context.hpp"
#include "hm/model_pull.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

bool check_bf16_tensor_finite(const hm::LoadedTensor& lt, size_t& non_finite_count) {
    const auto& e = *lt.entry;
    uint64_t numel = 0;
    if (!e.checked_numel(numel) || lt.data_cpu == nullptr || e.data_bytes != numel * sizeof(hm::bf16_t)) {
        return false;
    }
    const auto* ptr = reinterpret_cast<const hm::bf16_t*>(lt.data_cpu);
    non_finite_count = 0;
    for (uint64_t i = 0; i < numel; ++i) {
        if ((ptr[i].bits & 0x7F80u) == 0x7F80u) {
            ++non_finite_count;
        }
    }
    return non_finite_count == 0;
}

// Build deduplicated (start_row, row_count) windows covering row 0, every split boundary,
// and the final rows including row N-1.
std::vector<std::pair<size_t, size_t>> build_probe_row_windows(const hm::HmqTensorEntry& e) {
    uint64_t numel = 0;
    if (!e.checked_numel(numel) || e.shape.size() < 2) {
        return {};
    }
    const size_t K = static_cast<size_t>(e.shape.back());
    const size_t total_rows = static_cast<size_t>(numel / static_cast<uint64_t>(K));
    if (total_rows == 0) return {};

    constexpr size_t kWindow = 64;
    std::vector<std::pair<size_t, size_t>> raw;

    // 1. Row 0 window
    raw.emplace_back(0u, std::min(total_rows, kWindow));

    // 2. Every split boundary (straddling [boundary - 4, boundary + kWindow - 4))
    if (e.shape.size() == 2 && e.splits.size() > 1) {
        size_t boundary = 0;
        for (size_t si = 0; si + 1 < e.splits.size(); ++si) {
            boundary += static_cast<size_t>(e.splits[si].dim0_size);
            if (boundary < total_rows) {
                const size_t s = (boundary >= 4u) ? (boundary - 4u) : 0u;
                const size_t c = std::min(total_rows - s, kWindow);
                raw.emplace_back(s, c);
            }
        }
    }

    // 3. Final rows including row N - 1
    const size_t tail_start = (total_rows > kWindow) ? (total_rows - kWindow) : 0u;
    raw.emplace_back(tail_start, total_rows - tail_start);

    // Sort & merge overlapping windows
    std::sort(raw.begin(), raw.end());
    std::vector<std::pair<size_t, size_t>> merged;
    for (const auto& [s, c] : raw) {
        const size_t e_end = s + c;
        if (merged.empty() || s > merged.back().first + merged.back().second) {
            merged.emplace_back(s, c);
        } else {
            const size_t cur_end = merged.back().first + merged.back().second;
            if (e_end > cur_end) {
                merged.back().second = e_end - merged.back().first;
            }
        }
    }
    return merged;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr,
                     "Usage: %s <hmq_model_dir> [--verify-checksums] [--write-checksums] [--verify-gpu]\n",
                     argv[0]);
        return 2;
    }
    const std::string model_dir = argv[1];
    bool verify_gpu = false;
    bool verify_checksums = false;
    bool write_checksums = false;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--verify-gpu") verify_gpu = true;
        else if (a == "--verify-checksums") verify_checksums = true;
        else if (a == "--write-checksums") write_checksums = true;
        else {
            std::fprintf(stderr, "Unknown argument: %s\n", a.c_str());
            return 2;
        }
    }

    try {
        hm::MetalContext ctx;
        const auto& di = ctx.device_info();
        std::printf("[HeavyMetal] GPU: %s | Unified=%s | WorkingSet=%.2f GiB | TG-SRAM=%llu B | MaxBuf=%.2f GiB\n",
                    di.name.c_str(),
                    di.has_unified_memory ? "YES" : "NO",
                    static_cast<double>(di.recommended_working_set_bytes) / (1024.0 * 1024.0 * 1024.0),
                    static_cast<unsigned long long>(di.max_threadgroup_memory_bytes),
                    static_cast<double>(di.max_buffer_length_bytes) / (1024.0 * 1024.0 * 1024.0));

        hm::HmqModelLoader loader;
        loader.load(ctx, model_dir, true);

        const auto& m = loader.manifest();
        const hm::ModelArchitecture arch = m.architecture();
        const bool has_vision =
            ((arch == hm::ModelArchitecture::Qwen4Moe) && (m.config.vision_depth > 0)) ||
            ((arch == hm::ModelArchitecture::NemoChonk) && (m.vision_file_bytes > 0));
        std::printf("[HeavyMetal] Loaded %s (HMQ v%u, %s, group=%u, tensors=%zu) in %.2f ms | PLE GPU NoCopy=%s | CPU embed.bin=%s | Vision=%s\n",
                    m.model_type.c_str(),
                    m.format_version,
                    hm::quant_mode_name(m.quant_mode).data(),
                    m.group_size,
                    m.tensors.size(),
                    loader.last_load_ms(),
                    loader.ple_gpu_mapped() ? "YES" : "NO",
                    m.embed_file_bytes > 0 ? "YES" : "NO",
                    has_vision ? "YES" : "NO");

        if (arch == hm::ModelArchitecture::Dory2) {
            const auto& dc = m.dory2_config;
            std::printf("[HeavyMetal] Dory 2.0 Config: layers=%d (%d in + %d rec [max %d loops] + %d out) | "
                        "D=%d | FFN=%d (%s) | Vocab=%d | Ctx=%d | ABI=v%u\n",
                        dc.num_hidden_layers, dc.n_input_layers, dc.n_recurrent_layers,
                        dc.n_recurrent_loops, dc.n_output_layers,
                        dc.hidden_size, dc.intermediate_size, dc.hidden_act.c_str(),
                        dc.vocab_size, dc.max_position_embeddings, m.converter_abi_version);
            std::printf("[HeavyMetal] Dory 2.0 Mixers: GDP(Hv=%dx%d, Hk=%dx%d, Hh=%d, conv=%d) | "
                        "GQA(%dQ/%dKV x %d NoPE) | Loop(C=%d, R=%d, mix=%s)\n",
                        dc.linear_num_value_heads, dc.linear_value_head_dim,
                        dc.linear_num_key_heads, dc.linear_key_head_dim,
                        dc.linear_num_householder, dc.linear_conv_kernel_dim,
                        dc.num_attention_heads, dc.num_key_value_heads, dc.head_dim,
                        dc.loop_conditioning_hidden_size, dc.loop_adapter_rank,
                        dc.loop_input_mixing ? "true" : "false");
            if (!m.content_blake3.empty()) {
                std::printf("[HeavyMetal] Dory 2.0 Provenance content_blake3: %s\n", m.content_blake3.c_str());
            }
        } else if (arch == hm::ModelArchitecture::NemoChonk) {
            const auto& nc = m.nemochonk_config;
            std::printf("[HeavyMetal] NemoChonk Config: blocks=%d (sublayers=%d) | D=%d | FFN=%d | Vocab=%d | Ctx=%d | ABI=v%u\n",
                        nc.n_blocks, nc.n_sublayers, nc.dim, nc.hidden_dim,
                        nc.vocab_size, nc.max_position_embeddings, m.converter_abi_version);
            std::printf("[HeavyMetal] NemoChonk Mixers: GDP(Hqk=%dx%d, Hv=%dx%d, Hh=%d, conv=%d) | "
                        "DSA(%dQ/%dKV x %d, topk=%d, idx=%dx%d) | WideRes(S=%d, max_forget=%.2f)\n",
                        nc.gdp_n_qk_heads, nc.gdp_qk_head_dim,
                        nc.gdp_n_v_heads, nc.gdp_v_head_dim,
                        nc.gdp_num_householder, nc.gdp_conv_kernel_size,
                        nc.n_heads, nc.n_kv_heads, nc.head_dim,
                        nc.dsa_topk, nc.dsa_n_heads, nc.dsa_head_dim,
                        nc.wide_num_residuals, nc.wide_max_forget);
            std::printf("[HeavyMetal] NemoChonk MoE/MTP/Vision: MoE(%d exp, top-%d, lat=%d, hid=%d, scale=%.2f) | "
                        "MTP(layers=%d, depth=%d) | Vision(layers=%d, %.2f GiB, GPU=%s)\n",
                        nc.moe_num_experts, nc.moe_num_experts_per_tok, nc.moe_expert_latent_dim,
                        nc.moe_expert_hidden_dim, nc.moe_routed_scale,
                        nc.mtp_n_layers, nc.mtp_depth,
                        nc.vision_num_hidden_layers,
                        static_cast<double>(m.vision_file_bytes) / (1024.0 * 1024.0 * 1024.0),
                        loader.vision_gpu_mapped() ? "YES" : "NO");
            if (!m.content_blake3.empty()) {
                std::printf("[HeavyMetal] NemoChonk Provenance content_blake3: %s\n", m.content_blake3.c_str());
            }
            if (!m.vision_blake3.empty()) {
                std::printf("[HeavyMetal] NemoChonk Provenance vision_blake3 : %s\n", m.vision_blake3.c_str());
            }
            if (!m.calibration_digest.empty()) {
                std::printf("[HeavyMetal] NemoChonk Calibration digest     : %s\n", m.calibration_digest.c_str());
            }
        }

        // Summarize bytes by role
        std::map<std::string, std::pair<size_t, uint64_t>> by_role;
        for (const auto& t : m.tensors) {
            auto& acc = by_role[t.role];
            acc.first += 1;
            acc.second += t.data_bytes + t.sb_bytes + t.delta_bytes;
        }
        std::printf("\n  %-14s %6s %12s\n", "Role", "Count", "Size (GiB)");
        std::printf("  %-14s %6s %12s\n", "--------------", "------", "------------");
        uint64_t total_payload = 0;
        for (const auto& [role, st] : by_role) {
            total_payload += st.second;
            std::printf("  %-14s %6zu %12.3f\n",
                        role.c_str(), st.first,
                        static_cast<double>(st.second) / (1024.0 * 1024.0 * 1024.0));
        }
        std::printf("  %-14s %6zu %12.3f\n",
                    "TOTAL", m.tensors.size(),
                    static_cast<double>(total_payload) / (1024.0 * 1024.0 * 1024.0));

        if (write_checksums) {
            hm::add_checksums_to_manifest(model_dir);
            std::printf("\n[HeavyMetal] Recorded BLAKE3 checksums in %s/manifest.json\n", model_dir.c_str());
        }

        if (verify_checksums) {
            auto rep = hm::verify_hmq_checksums(model_dir);
            if (rep.ok) {
                std::printf("\n[HeavyMetal] Checksums PASSED (%zu file(s) verified)\n", rep.verified_files);
            } else {
                for (const auto& err : rep.errors) {
                    std::fprintf(stderr, "[HeavyMetal] CHECKSUM FAIL: %s\n", err.c_str());
                }
                return 1;
            }
        }

        if (verify_gpu) {
            std::printf("\n[HeavyMetal] Running zero-copy Metal 4.1 GPU vs CPU bit-exact & finiteness checks...\n");
            std::vector<std::string> probe_names;
            switch (arch) {
                case hm::ModelArchitecture::BailingMoeV3:
                    probe_names = {
                        "model.word_embeddings.weight",
                        "model.layers.0.attention.qkvfgb_proj.weight",
                        "model.layers.0.mlp.gate_up_proj.weight",
                        "model.layers.1.mlp.experts.gate_up_proj",
                        "model.layers.1.mlp.experts.down_proj",
                        "model.layers.3.attention.qkv_a_proj.weight",
                        "model.layers.3.attention.q_b_proj.weight",
                        "model.layers.23.mlp.experts.gate_up_proj",
                        "lm_head.weight",
                    };
                    break;
                case hm::ModelArchitecture::Dory2:
                    probe_names = {
                        "model.embed_tokens.weight",
                        "model.norm_f.weight",
                        "model.loop_seam.entry_norm.weight",
                        "model.loop_seam.lut",
                        "model.state_update.proj.weight",
                        "model.layers.0.mixer.ab_proj.weight",
                        "model.layers.0.mixer.conv1d.weight",
                        "model.layers.0.mixer.out_proj.weight",
                        "model.layers.1.mixer.up_proj.weight",
                        "model.layers.1.mixer.down_proj.weight",
                        "model.layers.5.mixer.qkv_proj.weight",
                        "model.layers.5.mixer.o_proj.weight",
                        "model.layers.14.loop_cond.lut",
                        "model.layers.14.loop_cond.agate_lut",
                        "model.layers.14.loop_conditioning.down_proj.weight",
                        "model.layers.14.loop_conditioning.up_proj.weight",
                        "model.layers.15.mixer.up_proj.weight",
                        "model.layers.19.mixer.qkv_proj.weight",
                        "model.layers.38.loop_cond.lut",
                        "model.layers.38.loop_cond.agate_lut",
                        "model.layers.38.mixer.down_proj.weight",
                        "model.layers.39.mixer.out_proj.weight",
                        "model.layers.42.mixer.o_proj.weight",
                        "model.layers.51.loop_cond.lut",
                        "model.layers.51.loop_cond.agate_lut",
                        "model.layers.51.loop_conditioning.up_proj.weight",
                        "lm_head.weight",
                    };
                    if (m.quant_mode == hm::QuantMode::Dory6b8bV6) {
                        probe_names.push_back("model.layers.0.mixer.v_proj.weight");
                        probe_names.push_back("model.layers.0.mixer.kqz_proj.weight");
                        probe_names.push_back("model.layers.14.mixer.v_proj.weight");
                        probe_names.push_back("model.layers.14.mixer.kqz_proj.weight");
                    } else {
                        probe_names.push_back("model.layers.0.mixer.vkqz_proj.weight");
                        probe_names.push_back("model.layers.14.mixer.vkqz_proj.weight");
                    }
                    break;
                case hm::ModelArchitecture::Qwen4Moe:
                    probe_names = {
                        "model.language_model.layers.0.mlp.experts.gate_up_proj",
                        "model.language_model.layers.0.mlp.experts.down_proj",
                        "model.language_model.layers.0.linear_attn.in_proj_qkvz.weight",
                        "model.language_model.layers.1.ple.kv_proj.weight",
                        "model.language_model.layers.3.self_attn.qkv_idx_proj.weight",
                        "model.language_model.layers.39.mlp.experts.gate_up_proj",
                        "lm_head.weight",
                    };
                    if (m.config.mtp_num_hidden_layers > 0) {
                        probe_names.push_back("mtp.layers.0.mlp.experts.gate_up_proj");
                    }
                    break;
                case hm::ModelArchitecture::NemoChonk:
                    probe_names = {
                        "tok_embeddings.weight",
                        "wide_residual_readout.read_logit",
                        "norm.weight",
                        "layers.0.attn_conn.logits",
                        "layers.0.gdp.wqkv_gate",
                        "layers.0.gdp.wo",
                        "layers.0.dense.w1",
                        "layers.0.dense.w2",
                        "layers.3.dsa.qkv",
                        "layers.3.dsa.wo",
                        "layers.3.dsa.idx.wq_b",
                        "layers.3.moe.latent_down",
                        "layers.3.moe.latent_up",
                        "layers.3.moe.shared_w1",
                        "layers.3.moe.shared_w2",
                        "layers.3.moe.experts_w1",
                        "layers.3.moe.experts_w2",
                        "layers.39.dense.w2",
                        "lm_head",
                    };
                    if (m.nemochonk_config.mtp_n_layers > 0) {
                        probe_names.push_back("mtp.linear");
                        probe_names.push_back("mtp.dsa.qkv");
                        probe_names.push_back("mtp.moe.shared_w2");
                        probe_names.push_back("mtp.moe.experts_w1");
                        probe_names.push_back("mtp.moe.experts_w2");
                    }
                    if (m.vision_file_bytes > 0) {
                        probe_names.push_back("vision.patch_conv.weight");
                        probe_names.push_back("vision.layers.0.qkv");
                        probe_names.push_back("vision.adapter.w_out");
                    }
                    break;
                case hm::ModelArchitecture::Unknown:
                    throw std::runtime_error("Unsupported architecture for GPU verification: " + m.model_type);
            }

            size_t total_err = 0;
            size_t checked_quant = 0;
            size_t checked_bf16 = 0;
            for (const auto& tn : probe_names) {
                const auto* entry = m.find(tn);
                if (!entry) {
                    std::fprintf(stderr, "  %-64s -> FAILED: mandatory probe tensor MISSING\n", tn.c_str());
                    ++total_err;
                    continue;
                }
                if (!entry->is_quantized()) {
                    const auto lt = loader.get_tensor(tn);
                    const bool needs_gpu_buf =
                        (entry->file == "weights.hmq" || entry->file == "weights_base.hmq" ||
                         entry->file == "vision.hmq");
                    if (lt.data_cpu == nullptr || entry->data_bytes == 0) {
                        std::fprintf(stderr, "  %-64s -> FAILED: empty/unmapped buffer\n", tn.c_str());
                        ++total_err;
                        continue;
                    }
                    if (needs_gpu_buf && lt.mtl_buffer_raw == nullptr) {
                        std::fprintf(stderr, "  %-64s -> FAILED: null MTLBuffer\n", tn.c_str());
                        ++total_err;
                        continue;
                    }
                    if (entry->dtype == hm::DType::BF16) {
                        size_t non_finite = 0;
                        if (!check_bf16_tensor_finite(lt, non_finite)) {
                            std::fprintf(stderr, "  %-64s [bf16       ] -> FAILED: %zu non-finite elements\n",
                                         tn.c_str(), non_finite);
                            ++total_err;
                            continue;
                        }
                        std::printf("  %-64s [%-11s] -> finite & mapped OK (%llu elems)\n",
                                    tn.c_str(), hm::dtype_name(entry->dtype).data(),
                                    static_cast<unsigned long long>(entry->numel()));
                    } else {
                        std::printf("  %-64s [%-11s] -> mapped OK (%llu B)\n",
                                    tn.c_str(), hm::dtype_name(entry->dtype).data(),
                                    static_cast<unsigned long long>(entry->data_bytes));
                    }
                    ++checked_bf16;
                    continue;
                }

                const auto windows = build_probe_row_windows(*entry);
                if (windows.empty()) {
                    std::fprintf(stderr, "  %-64s -> FAILED: invalid probe row geometry\n", tn.c_str());
                    ++total_err;
                    continue;
                }
                size_t tensor_err = 0;
                for (const auto& [start_row, row_count] : windows) {
                    tensor_err += loader.verify_tensor_gpu_vs_cpu(ctx, tn, row_count, start_row);
                }
                std::printf("  %-64s [%-11s] -> mismatches = %zu (%zu window%s, splits=%zu)\n",
                            tn.c_str(), hm::dtype_name(entry->dtype).data(),
                            tensor_err, windows.size(), windows.size() == 1 ? "" : "s",
                            entry->splits.size());
                total_err += tensor_err;
                ++checked_quant;
            }

            // Exhaustive finiteness + GPU-mapping check over ALL Dory2 precomputed loop LUTs
            size_t checked_luts = 0;
            if (arch == hm::ModelArchitecture::Dory2) {
                for (const auto& t : m.tensors) {
                    if (t.role != "loop_lut") continue;
                    const auto lt = loader.get_tensor(t.name);
                    size_t non_finite = 0;
                    if (lt.mtl_buffer_raw == nullptr || !check_bf16_tensor_finite(lt, non_finite)) {
                        std::fprintf(stderr, "  %-64s [loop_lut   ] -> FAILED: non-finite=%zu, gpu=%s\n",
                                     t.name.c_str(), non_finite, lt.mtl_buffer_raw ? "OK" : "NULL");
                        ++total_err;
                    } else {
                        ++checked_luts;
                    }
                }
                std::printf("  %-64s [bf16       ] -> %zu/%zu Dory2 loop LUTs finite & GPU-mapped OK\n",
                            "model.*.loop_*.lut", checked_luts, checked_luts);
            }

            if (total_err != 0) {
                std::fprintf(stderr, "[HeavyMetal] FAILED GPU verification: %zu error(s)\n", total_err);
                return 1;
            }
            if (checked_quant == 0 && checked_bf16 == 0) {
                std::fprintf(stderr, "[HeavyMetal] FAILED GPU verification: 0 probes executed\n");
                return 1;
            }
            std::printf("[HeavyMetal] ALL GPU verification checks PASSED (%zu quantized, %zu BF16/raw, %zu LUTs; 0 errors)!\n",
                        checked_quant, checked_bf16, checked_luts);
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[HeavyMetal] ERROR: %s\n", e.what());
        return 1;
    }
}
