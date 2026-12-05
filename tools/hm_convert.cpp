#include "hm/converter.hpp"

#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>

static void print_usage(const char* argv0) {
    std::fprintf(stderr,
                 "HeavyMetal Model Converter (Qwen4-35B-A3B BF16 safetensors -> HMQ v1)\n"
                 "Usage: %s --src <model_dir> --dst <output_dir> [options]\n"
                 "Options:\n"
                 "  --mode 6b8b|8b     Quantization mode (default: 6b8b)\n"
                 "  --head-bf16        Keep lm_head in exact BF16 instead of Affine 8b\n"
                 "  --skip-ple         Reuse existing dst/ple.bin if byte size matches\n"
                 "  --threads <N>      CPU worker threads (default: auto)\n",
                 argv0);
}

int main(int argc, char** argv) {
    hm::ConvertOptions opts;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--src" && i + 1 < argc) {
            opts.src_dir = argv[++i];
        } else if (a == "--dst" && i + 1 < argc) {
            opts.dst_dir = argv[++i];
        } else if (a == "--mode" && i + 1 < argc) {
            std::string m = argv[++i];
            if (m == "6b8b") opts.mode = hm::QuantMode::Affine6b8b;
            else if (m == "8b") opts.mode = hm::QuantMode::Affine8bAll;
            else {
                std::fprintf(stderr, "Invalid --mode: %s (expected 6b8b or 8b)\n", m.c_str());
                return 2;
            }
        } else if (a == "--head-bf16") {
            opts.head_bf16 = true;
        } else if (a == "--skip-ple") {
            opts.skip_ple = true;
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
        hm::convert_qwen4_checkpoint(opts);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[HeavyMetal] ERROR: %s\n", e.what());
        return 1;
    }
}
