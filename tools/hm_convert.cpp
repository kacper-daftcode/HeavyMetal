#include "hm/converter.hpp"

#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>

static void print_usage(const char* argv0) {
    std::fprintf(stderr,
                 "HeavyMetal Model Converter (Qwen4-35B-A3B BF16 & Edge0/BailingMoeV3 MLX-4b -> HMQ v1/v2)\n"
                 "Usage: %s --src <model_dir> --dst <output_dir> [options]\n"
                 "Options:\n"
                 "  --mode 6b8b|8b|4b  Quantization mode (Qwen4 default: 6b8b; Edge0 auto: 4b)\n"
                 "  --head-bf16        Keep lm_head in exact BF16 instead of Affine 8b (Qwen4)\n"
                 "  --no-lora          Skip Recover-LoRA adapter during Edge0/BailingMoeV3 conversion\n"
                 "  --skip-ple         Reuse existing dst/ple.bin if byte size matches\n"
                 "  --repack-v2        Losslessly repack HMQ v1 -> progressive HMQ v2 (weights_base + weights_delta)\n"
                 "  --copy-ple         Copy ple.bin instead of symlinking during --repack-v2\n"
                 "  --threads <N>      CPU worker threads (default: auto)\n",
                 argv0);
}

int main(int argc, char** argv) {
    hm::ConvertOptions opts;
    bool repack_v2 = false;
    bool symlink_ple = true;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--src" && i + 1 < argc) {
            opts.src_dir = argv[++i];
        } else if (a == "--dst" && i + 1 < argc) {
            opts.dst_dir = argv[++i];
        } else if (a == "--mode" && i + 1 < argc) {
            std::string m = argv[i + 1];
            ++i;
            if (m == "6b8b") opts.mode = hm::QuantMode::Affine6b8b;
            else if (m == "8b") opts.mode = hm::QuantMode::Affine8bAll;
            else if (m == "4b") opts.mode = hm::QuantMode::Affine4b;
            else {
                std::fprintf(stderr, "Invalid --mode: %s (expected 6b8b, 8b, or 4b)\n", m.c_str());
                return 2;
            }
        } else if (a == "--head-bf16") {
            opts.head_bf16 = true;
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
            hm::convert_checkpoint(opts);
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[HeavyMetal] ERROR: %s\n", e.what());
        return 1;
    }
}
