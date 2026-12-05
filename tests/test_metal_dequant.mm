#include "hm/metal_context.hpp"
#include "hm/quant_spec.hpp"

#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

static void run_case(const hm::MetalContext& ctx, hm::DType dt, size_t num_groups) {
    const size_t N = num_groups * hm::kGroupSize;
    std::mt19937 rng(dt == hm::DType::AFFINE6_G64 ? 1337u : 7331u);
    std::normal_distribution<float> dist(0.0f, 0.12f);

    std::vector<hm::bf16_t> src(N);
    for (size_t i = 0; i < N; ++i) {
        src[i] = hm::float_to_bf16_rne(dist(rng));
    }
    // Inject edge cases into first 3 groups: all-zero, constant negative, high dynamic range
    for (size_t i = 0; i < 64; ++i) src[i] = hm::bf16_t(0);
    for (size_t i = 0; i < 64; ++i) src[64 + i] = hm::float_to_bf16_rne(-7.5f);
    src[128] = hm::float_to_bf16_rne(-12.0f);
    src[129] = hm::float_to_bf16_rne(15.25f);

    const size_t grp_bytes = (dt == hm::DType::AFFINE6_G64) ? hm::kAffine6GroupBytes : hm::kAffine8GroupBytes;
    std::vector<uint8_t> q(num_groups * grp_bytes);
    std::vector<hm::AffineScaleBias> sb(num_groups);
    std::vector<hm::bf16_t> cpu_out(N);
    std::vector<hm::bf16_t> gpu_out(N);

    for (size_t g = 0; g < num_groups; ++g) {
        if (dt == hm::DType::AFFINE6_G64) {
            hm::quantize_affine6_group(src.data() + g * 64, q.data() + g * grp_bytes, &sb[g]);
            hm::dequantize_affine6_group(q.data() + g * grp_bytes, sb[g], cpu_out.data() + g * 64);
        } else {
            hm::quantize_affine8_group(src.data() + g * 64, q.data() + g * grp_bytes, &sb[g]);
            hm::dequantize_affine8_group(q.data() + g * grp_bytes, sb[g], cpu_out.data() + g * 64);
        }
    }

    ctx.dequantize_to_bf16(
        dt,
        q.data(), q.size(),
        sb.data(), sb.size() * sizeof(hm::AffineScaleBias),
        static_cast<uint32_t>(num_groups),
        gpu_out.data()
    );

    size_t mismatches = 0;
    for (size_t i = 0; i < N; ++i) {
        if (cpu_out[i].bits != gpu_out[i].bits) {
            if (mismatches < 5) {
                std::fprintf(stderr, "Mismatch [%s] idx=%zu cpu=0x%04x (%.6f) gpu=0x%04x (%.6f)\n",
                             hm::dtype_name(dt).data(), i,
                             cpu_out[i].bits, hm::bf16_to_float(cpu_out[i]),
                             gpu_out[i].bits, hm::bf16_to_float(gpu_out[i]));
            }
            ++mismatches;
        }
    }
    if (mismatches != 0) {
        std::fprintf(stderr, "[test_metal_dequant] FAILED %s: %zu mismatches out of %zu\n",
                     hm::dtype_name(dt).data(), mismatches, N);
        std::exit(1);
    }
    std::printf("[test_metal_dequant] %s (%zu groups = %zu weights): 0 bit mismatches!\n",
                hm::dtype_name(dt).data(), num_groups, N);
}

int main() {
    try {
        hm::MetalContext ctx;
        const auto& di = ctx.device_info();
        std::printf("[test_metal_dequant] Device: %s (Unified=%s, WorkingSet=%.2f GiB, TG-SRAM=%llu B)\n",
                    di.name.c_str(),
                    di.has_unified_memory ? "YES" : "NO",
                    static_cast<double>(di.recommended_working_set_bytes) / (1024.0 * 1024.0 * 1024.0),
                    static_cast<unsigned long long>(di.max_threadgroup_memory_bytes));
        run_case(ctx, hm::DType::AFFINE6_G64, 4096);
        run_case(ctx, hm::DType::AFFINE8_G64, 4096);
        std::printf("[test_metal_dequant] ALL PASSED\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[test_metal_dequant] EXCEPTION: %s\n", e.what());
        return 1;
    }
}
