#include "hm/loader.hpp"
#include "hm/metal_context.hpp"

#include <algorithm>
#include <cstdio>
#include <map>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: %s <hmq_model_dir> [--verify-gpu]\n", argv[0]);
        return 2;
    }
    const std::string model_dir = argv[1];
    bool verify_gpu = false;
    for (int i = 2; i < argc; ++i) {
        if (std::string(argv[i]) == "--verify-gpu") verify_gpu = true;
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
        std::printf("[HeavyMetal] Loaded %s (%s, group=%u, tensors=%zu) in %.2f ms | PLE GPU NoCopy=%s | CPU embed.bin=%s | Vision=%s\n",
                    m.model_type.c_str(),
                    hm::quant_mode_name(m.quant_mode).data(),
                    m.group_size,
                    m.tensors.size(),
                    loader.last_load_ms(),
                    loader.ple_gpu_mapped() ? "YES" : "NO",
                    m.embed_file_bytes > 0 ? "YES" : "NO",
                    m.config.vision_depth > 0 ? "YES" : "NO");

        // Summarize bytes by role
        std::map<std::string, std::pair<size_t, uint64_t>> by_role;
        for (const auto& t : m.tensors) {
            auto& acc = by_role[t.role];
            acc.first += 1;
            acc.second += t.data_bytes + t.sb_bytes;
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

        if (verify_gpu) {
            std::printf("\n[HeavyMetal] Running zero-copy Metal 4.1 GPU vs CPU bit-exact checks...\n");
            const std::vector<std::string> probe_names = m.is_bailing()
                ? std::vector<std::string>{
                    "model.word_embeddings.weight",
                    "model.layers.0.attention.qkvfgb_proj.weight",
                    "model.layers.0.mlp.gate_up_proj.weight",
                    "model.layers.1.mlp.experts.gate_up_proj",
                    "model.layers.1.mlp.experts.down_proj",
                    "model.layers.3.attention.qkv_a_proj.weight",
                    "model.layers.3.attention.q_b_proj.weight",
                    "model.layers.23.mlp.experts.gate_up_proj",
                    "lm_head.weight",
                }
                : std::vector<std::string>{
                    "model.language_model.layers.0.mlp.experts.gate_up_proj",
                    "model.language_model.layers.0.mlp.experts.down_proj",
                    "model.language_model.layers.0.linear_attn.in_proj_qkvz.weight",
                    "model.language_model.layers.1.ple.kv_proj.weight",
                    "model.language_model.layers.3.self_attn.qkv_idx_proj.weight",
                    "model.language_model.layers.39.mlp.experts.gate_up_proj",
                    "mtp.layers.0.mlp.experts.gate_up_proj",
                    "lm_head.weight",
                };
            size_t total_err = 0;
            for (const auto& tn : probe_names) {
                if (!m.find(tn)) continue;
                size_t err = loader.verify_tensor_gpu_vs_cpu(ctx, tn, 512);
                std::printf("  %-64s -> mismatches = %zu\n", tn.c_str(), err);
                total_err += err;
            }
            if (total_err != 0) {
                std::fprintf(stderr, "[HeavyMetal] FAILED GPU verification: %zu mismatches\n", total_err);
                return 1;
            }
            std::printf("[HeavyMetal] ALL GPU zero-copy dequant checks PASSED (0 mismatches)!\n");
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[HeavyMetal] ERROR: %s\n", e.what());
        return 1;
    }
}
