#include "hm/converter.hpp"
#include "hm/hmq_format.hpp"
#include "hm/model_pull.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>

static void print_usage(const char* argv0) {
    std::fprintf(stderr,
                 "HeavyMetal Model Converter (Qwen4-35B-A3B, Edge0/BailingMoeV3 & Dory 2.0 4B -> HMQ v1/v2)\n"
                 "Usage: %s --src <model_dir> --dst <output_dir> [options]\n"
                 "Options:\n"
                 "  --mode bf16|8b|6b8b|6b8b_v6|5b6b|4b|3b|2b3b\n"
                 "                             Quantization mode (Dory2: bf16|8b|6b8b|6b8b_v6|5b6b; Qwen4: 6b8b|8b|3b|2b3b)\n"
                 "  --calib-dir <dir>          Dory2 5b6b calibration directory (calib_manifest.json + calib_tensors.bin)\n"
                 "  --allow-rtn                Allow experimental uncalibrated RTN for Dory2 --mode 5b6b\n"
                 "  --head-bf16                Keep lm_head in exact BF16 instead of quantized\n"
                 "  --ple-4b / --ple-bf16      Compress ple.bin to 4-bit (10.1 GiB, default for 3b/2b3b)\n"
                 "  --cpu-embed / --gpu-embed  Store embed_tokens in CPU-mmap embed.bin (default for 3b/2b3b)\n"
                 "  --no-mtp / --with-mtp      Omit MTP3 draft weights (-0.65 GiB, default for 3b/2b3b)\n"
                 "  --no-vision                Omit Vision Tower (-0.83 GiB, text-only)\n"
                 "  --no-lora                  Skip Recover-LoRA adapter during Edge0/BailingMoeV3 conversion\n"
                 "  --skip-ple                 Reuse existing dst/ple.bin if byte size matches\n"
                 "  --repack-v2                Losslessly repack HMQ v1 -> progressive HMQ v2 (weights_base + weights_delta)\n"
                 "  --copy-ple                 Copy ple.bin instead of symlinking during --repack-v2\n"
                 "  --threads <N>              CPU worker threads (default: auto)\n",
                 argv0);
}

int main(int argc, char** argv) {
    hm::ConvertOptions opts;
    bool repack_v2 = false;
    bool symlink_ple = true;
    int ple_4b_override = -1;
    int cpu_embed_override = -1;
    int no_mtp_override = -1;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--src" && i + 1 < argc) {
            opts.src_dir = argv[++i];
        } else if (a == "--dst" && i + 1 < argc) {
            opts.dst_dir = argv[++i];
        } else if (a == "--mode" && i + 1 < argc) {
            std::string m = argv[i + 1];
            ++i;
            if (!hm::parse_quant_mode(m, opts.mode)) {
                std::fprintf(stderr, "Invalid --mode: %s (expected bf16, 8b, 6b8b, 6b8b_v6, 5b6b, 4b, 3b, or 2b3b)\n", m.c_str());
                return 2;
            }
        } else if (a == "--calib-dir" && i + 1 < argc) {
            opts.calib_dir = argv[++i];
        } else if (a == "--allow-rtn") {
            opts.allow_rtn = true;
        } else if (a == "--head-bf16") {
            opts.head_bf16 = true;
        } else if (a == "--ple-4b") {
            ple_4b_override = 1;
        } else if (a == "--ple-bf16") {
            ple_4b_override = 0;
        } else if (a == "--cpu-embed") {
            cpu_embed_override = 1;
        } else if (a == "--gpu-embed") {
            cpu_embed_override = 0;
        } else if (a == "--no-mtp") {
            no_mtp_override = 1;
        } else if (a == "--with-mtp") {
            no_mtp_override = 0;
        } else if (a == "--no-vision") {
            opts.no_vision = true;
        } else if (a == "--no-lora") {
            opts.include_lora = false;
        } else if (a == "--skip-ple") {
            opts.skip_ple = true;
        } else if (a == "--repack-v2") {
            repack_v2 = true;
        } else if (a == "--copy-ple") {
            symlink_ple = false;
        } else if (a == "--threads" && i + 1 < argc) {
            opts.num_threads = std::atoi(argv[++i]);
        } else if (a == "-h" || a == "--help") {
            print_usage(argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", a.c_str());
            print_usage(argv[0]);
            return 2;
        }
    }

    const bool is_low_ram = (opts.mode == hm::QuantMode::Rht3b || opts.mode == hm::QuantMode::Rht2b3b);
    opts.ple_4b = (ple_4b_override >= 0) ? (ple_4b_override == 1) : is_low_ram;
    opts.cpu_embed = (cpu_embed_override >= 0) ? (cpu_embed_override == 1) : is_low_ram;
    opts.no_mtp = (no_mtp_override >= 0) ? (no_mtp_override == 1) : is_low_ram;

    if (opts.src_dir.empty() || opts.dst_dir.empty()) {
        print_usage(argv[0]);
        return 2;
    }

    try {
        if (repack_v2) {
            hm::RepackV2Options ropts;
            ropts.src_hmq_dir = opts.src_dir;
            ropts.dst_hmq_dir = opts.dst_dir;
            ropts.num_threads = opts.num_threads;
            ropts.symlink_ple = symlink_ple;
            ropts.verbose = opts.verbose;
            hm::repack_hmq_v1_to_v2(ropts);
        } else {
            const auto cfg_path = opts.src_dir / "config.json";
            if (!std::filesystem::exists(cfg_path)) {
                throw std::runtime_error("Missing config.json in source dir: " + opts.src_dir.string());
            }
            const std::string arch = hm::detect_source_model_type(cfg_path);
            if (arch == "dory2") {
                hm::convert_dory2_to_hmq(opts);
            } else if (arch == "bailing_moe_v3") {
                hm::convert_bailing_checkpoint(opts);
            } else if (arch == "qwen4_moe") {
                hm::convert_qwen4_checkpoint(opts);
            } else {
                throw std::runtime_error("Unsupported source model architecture: " + arch);
            }
        }
        hm::add_checksums_to_manifest(opts.dst_dir);
        if (opts.verbose) {
            std::printf("[HeavyMetal] Recorded BLAKE3 checksums in %s/manifest.json\n",
                        opts.dst_dir.c_str());
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[HeavyMetal] ERROR: %s\n", e.what());
        return 1;
    }
}
