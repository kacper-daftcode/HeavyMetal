#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "hm/kernels.hpp"
#include "hm/loader.hpp"
#include "hm/metal_context.hpp"
#include "hm/quant_spec.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

// Host-side argument structs matching Metal kernel constant structs bit-for-bit
struct DenseArgs { uint32_t M, N, K, out_is_f32; };
struct MoeRouterArgs { uint32_t M, hidden, num_experts, has_shared_gate; };
struct MoeSortArgs { uint32_t M, num_experts, top_k, nax_thresh, hidden, inter, _p0, _p1; };
struct MoeExpertArgs { uint32_t hidden, inter, num_experts, nax_thresh; };
struct MoeGatherArgs { uint32_t M, hidden, top_k, add_shared; };
struct RmsNormArgs { uint32_t M, total_dim, group_size; float eps; uint32_t add_one; };
struct Bf16GemmArgs { uint32_t M, N, K, out_is_f32; };
struct HcArgs { uint32_t M, hidden, hc_count, hc_lowrank; };
struct GdnConvArgs { uint32_t M, conv_dim, src_stride, kernel_sz; };
struct GdnStepArgs { uint32_t M, num_k_heads, num_v_heads, head_dim, conv_dim, ab_stride; float eps; uint32_t _pad; };
struct GdnNormGateArgs { uint32_t M, num_v_heads, head_dim, z_stride, z_offset; float eps; uint32_t use_silu, _pad; };

static double cosine_sim(const std::vector<float>& a, const std::vector<float>& b, float& max_abs) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    max_abs = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += double(a[i]) * double(b[i]);
        na += double(a[i]) * double(a[i]);
        nb += double(b[i]) * double(b[i]);
        max_abs = std::max(max_abs, std::fabs(a[i] - b[i]));
    }
    if (na == 0.0 && nb == 0.0) return 1.0;
    return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-30);
}

static inline float cpu_silu(float x) { return x / (1.0f + std::exp(-x)); }
static inline float cpu_sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }
static inline float cpu_softplus(float x) { return (x > 20.0f) ? x : std::log(1.0f + std::exp(x)); }

#define CHECK_COS(label, ref, got, min_cos)                                                    \
    do {                                                                                       \
        float _max_err = 0.0f;                                                                 \
        double _cos = cosine_sim((ref), (got), _max_err);                                      \
        std::printf("  %-44s cos=%.7f  max_err=%.5f\n", (label), _cos, _max_err);             \
        if (_cos < (min_cos) || std::isnan(_cos)) {                                            \
            std::fprintf(stderr, "FAILED %s: cos=%.7f < %.7f\n", (label), _cos, (min_cos));    \
            std::exit(1);                                                                      \
        }                                                                                      \
    } while (0)

static id<MTLBuffer> make_buf(id<MTLDevice> dev, const void* data, size_t nbytes) {
    if (data) return [dev newBufferWithBytes:data length:nbytes options:MTLResourceStorageModeShared];
    return [dev newBufferWithLength:std::max<size_t>(nbytes, 16) options:MTLResourceStorageModeShared];
}

// ============================================================================
// Test 1: Engine 2 (Affine 8b GEMV M=1,4 + NAX bf16xuint8 M=8,16 + NAX i8 M=64,130)
// ============================================================================
static void test_engine2_dense(const hm::MetalContext& ctx) {
    std::printf("[M1 Test 1] Engine 2 — Affine 8b Dense (GEMV + NAX bf16xu8 + NAX i8xi8)\n");
    id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx.mtl_device_raw();
    id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)ctx.mtl_queue_raw();

    const uint32_t N = 512, K = 512;
    std::mt19937 rng(101);
    std::normal_distribution<float> nd(0.0f, 0.25f);

    std::vector<hm::bf16_t> W_bf(N * K);
    for (auto& v : W_bf) v = hm::float_to_bf16_rne(nd(rng));

    std::vector<uint8_t> W_q(N * K);
    std::vector<hm::AffineScaleBias> W_sb(N * (K / 64));
    hm::quantize_rows_affine8(W_bf.data(), N, K, W_q.data(), W_sb.data());

    // Exact dequantized reference weights
    std::vector<float> W_ref(N * K);
    for (size_t g = 0; g < N * (K / 64); ++g) {
        hm::bf16_t tmp[64];
        hm::dequantize_affine8_group(W_q.data() + g * 64, W_sb[g], tmp);
        for (int i = 0; i < 64; ++i) W_ref[g * 64 + i] = hm::bf16_to_float(tmp[i]);
    }

    id<MTLBuffer> bWq = make_buf(dev, W_q.data(), W_q.size());
    id<MTLBuffer> bWsb = make_buf(dev, W_sb.data(), W_sb.size() * sizeof(hm::AffineScaleBias));

    auto run_m = [&](uint32_t M, const char* kname, double min_cos) {
        std::vector<hm::bf16_t> X_bf(M * K);
        for (auto& v : X_bf) v = hm::float_to_bf16_rne(nd(rng));

        std::vector<float> ref(M * N, 0.0f);
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t n = 0; n < N; ++n) {
                float acc = 0.0f;
                for (uint32_t k = 0; k < K; ++k) {
                    acc += hm::bf16_to_float(X_bf[m * K + k]) * W_ref[n * K + k];
                }
                ref[m * N + n] = acc;
            }
        }

        id<MTLBuffer> bX = make_buf(dev, X_bf.data(), X_bf.size() * 2);
        id<MTLBuffer> bYbf = make_buf(dev, nullptr, M * N * 2);
        id<MTLBuffer> bYf = make_buf(dev, nullptr, M * N * 4);
        id<MTLBuffer> bXi8 = make_buf(dev, nullptr, M * K);
        id<MTLBuffer> bSa = make_buf(dev, nullptr, M * (K / 64) * 4);
        id<MTLBuffer> bSuma = make_buf(dev, nullptr, M * (K / 64) * 4);
        DenseArgs args{M, N, K, 1u};

        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        if (std::string(kname).find("nax_i8") != std::string::npos) {
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)ctx.mtl_pipeline_raw("hm_quantize_act_i8_g64")];
            [enc setBuffer:bX offset:0 atIndex:0];
            [enc setBuffer:bXi8 offset:0 atIndex:1];
            [enc setBuffer:bSa offset:0 atIndex:2];
            [enc setBuffer:bSuma offset:0 atIndex:3];
            [enc setBytes:&args length:sizeof(args) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(K / 64, M, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)ctx.mtl_pipeline_raw(kname)];
            [enc setBuffer:bXi8 offset:0 atIndex:0];
            [enc setBuffer:bSa offset:0 atIndex:1];
            [enc setBuffer:bSuma offset:0 atIndex:2];
            [enc setBuffer:bWq offset:0 atIndex:3];
            [enc setBuffer:bWsb offset:0 atIndex:4];
            [enc setBuffer:bYbf offset:0 atIndex:5];
            [enc setBuffer:bYf offset:0 atIndex:6];
            [enc setBytes:&args length:sizeof(args) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake((N + 63) / 64, (M + 63) / 64, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>)ctx.mtl_pipeline_raw(kname);
            [enc setComputePipelineState:pso];
            [enc setBuffer:bX offset:0 atIndex:0];
            [enc setBuffer:bWq offset:0 atIndex:1];
            [enc setBuffer:bWsb offset:0 atIndex:2];
            [enc setBuffer:bYbf offset:0 atIndex:3];
            [enc setBuffer:bYf offset:0 atIndex:4];
            [enc setBytes:&args length:sizeof(args) atIndex:5];

            if (std::string(kname).find("gemv") != std::string::npos) {
                [enc dispatchThreadgroups:MTLSizeMake((N + 7) / 8, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else if (std::string(kname).find("m16") != std::string::npos) {
                [enc dispatchThreadgroups:MTLSizeMake((N + 63) / 64, (M + 15) / 16, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                [enc dispatchThreadgroups:MTLSizeMake((N + 63) / 64, (M + 63) / 64, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if ([cb status] != MTLCommandBufferStatusCompleted) {
            std::fprintf(stderr, "Command buffer failed for %s\n", kname);
            std::exit(1);
        }

        std::vector<float> got(M * N);
        std::memcpy(got.data(), [bYf contents], M * N * 4);
        char lbl[96];
        std::snprintf(lbl, sizeof(lbl), "%s (M=%u)", kname, M);
        CHECK_COS(lbl, ref, got, min_cos);
    };

    run_m(1, "hm_affine8_gemv_m1", 0.99999);
    run_m(4, "hm_affine8_gemv_m4", 0.99999);
    run_m(8, "hm_affine8_gemv_m8", 0.99999);
    run_m(8, "hm_affine8_nax_bf16_m16", 0.99999);
    run_m(16, "hm_affine8_nax_bf16_m16", 0.99999);
    run_m(64, "hm_affine8_nax_bf16_m64", 0.99999);
    run_m(64, "hm_affine8_nax_i8_m64", 0.9999);
    run_m(130, "hm_affine8_nax_i8_m64", 0.9999); // non-multiple of 64 tail check!

    // Also test full-K dynamic_extent prefill paths (lossless BF16 ~60 TFLOPS & per-row INT8 ~110 TOPS)
    {
        const uint32_t M = 130;
        std::vector<hm::bf16_t> X_bf(M * K);
        for (auto& v : X_bf) v = hm::float_to_bf16_rne(nd(rng));
        std::vector<float> ref(M * N, 0.0f);
        for (uint32_t m = 0; m < M; ++m)
            for (uint32_t n = 0; n < N; ++n) {
                float acc = 0.0f;
                for (uint32_t k = 0; k < K; ++k) acc += hm::bf16_to_float(X_bf[m * K + k]) * W_ref[n * K + k];
                ref[m * N + n] = acc;
            }
        id<MTLBuffer> bX = make_buf(dev, X_bf.data(), X_bf.size() * 2);
        id<MTLBuffer> bWbf = make_buf(dev, nullptr, N * K * 2);
        id<MTLBuffer> bXi8 = make_buf(dev, nullptr, M * K);
        id<MTLBuffer> bWi8 = make_buf(dev, nullptr, N * K);
        id<MTLBuffer> bSa = make_buf(dev, nullptr, M * 4);
        id<MTLBuffer> bSw = make_buf(dev, nullptr, N * 4);
        id<MTLBuffer> bYbf = make_buf(dev, nullptr, M * N * 2);
        id<MTLBuffer> bYf = make_buf(dev, nullptr, M * N * 4);
        DenseArgs args{M, N, K, 1u};
        uint32_t ng = N * (K / 64);

        // Path 4A: dequant -> hm_nax_bf16_dynamic
        {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)ctx.mtl_pipeline_raw("hm_dequant_affine8_g64")];
            [enc setBuffer:bWq offset:0 atIndex:0];
            [enc setBuffer:bWsb offset:0 atIndex:1];
            [enc setBuffer:bWbf offset:0 atIndex:2];
            [enc setBytes:&ng length:sizeof(ng) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(((ng + 255) / 256) * 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)ctx.mtl_pipeline_raw("hm_nax_bf16_dynamic")];
            [enc setBuffer:bX offset:0 atIndex:0];
            [enc setBuffer:bWbf offset:0 atIndex:1];
            [enc setBuffer:bYbf offset:0 atIndex:2];
            [enc setBuffer:bYf offset:0 atIndex:3];
            [enc setBytes:&args length:sizeof(args) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((N + 63) / 64, (M + 63) / 64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            std::vector<float> got(M * N);
            std::memcpy(got.data(), [bYf contents], M * N * 4);
            CHECK_COS("hm_nax_bf16_dynamic (M=130, full-K)", ref, got, 0.99999);
        }
        // Path 4B: per-row int8 -> hm_nax_i8_dynamic (122 TOPS!)
        {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)ctx.mtl_pipeline_raw("hm_quantize_rows_sym_i8")];
            [enc setBuffer:bX offset:0 atIndex:0];
            [enc setBuffer:bXi8 offset:0 atIndex:1];
            [enc setBuffer:bSa offset:0 atIndex:2];
            [enc setBytes:&args length:sizeof(args) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)ctx.mtl_pipeline_raw("hm_dequant_affine8_to_row_i8")];
            [enc setBuffer:bWq offset:0 atIndex:0];
            [enc setBuffer:bWsb offset:0 atIndex:1];
            [enc setBuffer:bWi8 offset:0 atIndex:2];
            [enc setBuffer:bSw offset:0 atIndex:3];
            [enc setBytes:&args length:sizeof(args) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)ctx.mtl_pipeline_raw("hm_nax_i8_dynamic")];
            [enc setBuffer:bXi8 offset:0 atIndex:0];
            [enc setBuffer:bWi8 offset:0 atIndex:1];
            [enc setBuffer:bSa offset:0 atIndex:2];
            [enc setBuffer:bSw offset:0 atIndex:3];
            [enc setBuffer:bYbf offset:0 atIndex:4];
            [enc setBuffer:bYf offset:0 atIndex:5];
            [enc setBytes:&args length:sizeof(args) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((N + 63) / 64, (M + 63) / 64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            std::vector<float> got(M * N);
            std::memcpy(got.data(), [bYf contents], M * N * 4);
            CHECK_COS("hm_nax_i8_dynamic (M=130, 122-TOPS)", ref, got, 0.9997);
        }
    }

    // Verify bit-exact parity of hm_dequant_affine8_g64_fast vs hm_dequant_affine8_g64 (0 bit diffs!)
    {
        auto check_deq_fast = [&](uint32_t n_rows, uint32_t k_cols, uint32_t ng_override, const char* label) {
            std::vector<hm::bf16_t> w_src(size_t(n_rows) * k_cols);
            for (auto& v : w_src) v = hm::float_to_bf16_rne(nd(rng));
            std::vector<uint8_t> wq(size_t(n_rows) * k_cols);
            std::vector<hm::AffineScaleBias> wsb(size_t(n_rows) * (k_cols / 64u));
            hm::quantize_rows_affine8(w_src.data(), n_rows, k_cols, wq.data(), wsb.data());

            const uint32_t ng = (ng_override > 0u) ? ng_override : uint32_t(wsb.size());
            id<MTLBuffer> bQ = make_buf(dev, wq.data(), wq.size());
            id<MTLBuffer> bSB = make_buf(dev, wsb.data(), wsb.size() * sizeof(hm::AffineScaleBias));
            id<MTLBuffer> bRef = make_buf(dev, nullptr, size_t(ng) * 64u * 2u);
            id<MTLBuffer> bFast = make_buf(dev, nullptr, size_t(ng) * 64u * 2u);
            std::memset([bRef contents], 0xAA, size_t(ng) * 64u * 2u);
            std::memset([bFast contents], 0x55, size_t(ng) * 64u * 2u);

            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)ctx.mtl_pipeline_raw("hm_dequant_affine8_g64")];
            [enc setBuffer:bQ offset:0 atIndex:0];
            [enc setBuffer:bSB offset:0 atIndex:1];
            [enc setBuffer:bRef offset:0 atIndex:2];
            [enc setBytes:&ng length:sizeof(ng) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(((NSUInteger(ng) + 255u) / 256u) * 256u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)ctx.mtl_pipeline_raw("hm_dequant_affine8_g64_fast")];
            [enc setBuffer:bQ offset:0 atIndex:0];
            [enc setBuffer:bSB offset:0 atIndex:1];
            [enc setBuffer:bFast offset:0 atIndex:2];
            [enc setBytes:&ng length:sizeof(ng) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(((NSUInteger(ng) * 4u + 255u) / 256u) * 256u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if ([cb status] != MTLCommandBufferStatusCompleted) {
                std::fprintf(stderr, "Command buffer failed for %s\n", label);
                std::exit(1);
            }

            const auto* p_ref = static_cast<const uint16_t*>([bRef contents]);
            const auto* p_fast = static_cast<const uint16_t*>([bFast contents]);
            const size_t n_elems = size_t(ng) * 64u;
            size_t bit_diffs = 0;
            for (size_t i = 0; i < n_elems; ++i) {
                if (p_ref[i] != p_fast[i]) ++bit_diffs;
            }
            std::printf("  %-44s bit_diffs=%zu / %zu\n", label, bit_diffs, n_elems);
            if (bit_diffs != 0) {
                std::fprintf(stderr, "FAILED %s: expected 0 bit diffs, got %zu\n", label, bit_diffs);
                std::exit(1);
            }
        };

        check_deq_fast(512, 512, 0, "hm_dequant_affine8_g64_fast (ng=4096)");
        check_deq_fast(257, 256, 1027, "hm_dequant_affine8_g64_fast (ng=1027 tail)");
    }

    // Odd-N tail + 0-bit-diff parity check across M=1, M=4, M=8 for AFFINE8 & AFFINE4 GEMV (NR=2)
    {
        hm::KernelDispatcher kd(ctx);
        const uint32_t N_odd = 515u, K_odd = 512u;
        std::vector<hm::bf16_t> w_bf(size_t(N_odd) * K_odd);
        for (auto& v : w_bf) v = hm::float_to_bf16_rne(nd(rng));
        std::vector<uint8_t> wq(size_t(N_odd) * K_odd);
        std::vector<hm::AffineScaleBias> wsb(size_t(N_odd) * (K_odd / 64u));
        hm::quantize_rows_affine8(w_bf.data(), N_odd, K_odd, wq.data(), wsb.data());

        std::vector<float> w_ref(size_t(N_odd) * K_odd);
        for (size_t g = 0; g < wsb.size(); ++g) {
            hm::bf16_t tmp[64];
            hm::dequantize_affine8_group(wq.data() + g * 64u, wsb[g], tmp);
            for (int i = 0; i < 64; ++i) w_ref[g * 64u + size_t(i)] = hm::bf16_to_float(tmp[i]);
        }

        const uint64_t sb_off = (uint64_t(wq.size()) + 63ull) & ~63ull;
        const size_t sb_bytes = wsb.size() * sizeof(hm::AffineScaleBias);
        id<MTLBuffer> bWpack = make_buf(dev, nullptr, size_t(sb_off) + sb_bytes);
        std::memcpy([bWpack contents], wq.data(), wq.size());
        std::memcpy(static_cast<uint8_t*>([bWpack contents]) + sb_off, wsb.data(), sb_bytes);

        hm::HmqTensorEntry e_a8;
        e_a8.name = "test.a8_odd";
        e_a8.dtype = hm::DType::AFFINE8_G64;
        e_a8.shape = {int64_t(N_odd), int64_t(K_odd)};
        hm::LoadedTensor lt_a8{&e_a8, nullptr, nullptr, (__bridge void*)bWpack, 0ull, sb_off};

        // Re-quantize to AFFINE4_G64 on GPU
        id<MTLBuffer> bWq4 = make_buf(dev, nullptr, size_t(N_odd) * (K_odd / 2u));
        id<MTLBuffer> bWsb4 = make_buf(dev, nullptr, sb_bytes);
        hm::QuantizedAffine4Matrix w_a4{
            (__bridge void*)bWq4, (__bridge void*)bWsb4, 0ull, 0ull, N_odd, K_odd
        };
        {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            kd.encode_requant_affine8_to_affine4((__bridge void*)enc, lt_a8, w_a4);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }

        // Exact CPU dequant of AFFINE4_G64 weights
        std::vector<float> w4_ref(size_t(N_odd) * K_odd);
        const auto* q4p = static_cast<const uint8_t*>([bWq4 contents]);
        const auto* sb4p = static_cast<const hm::AffineScaleBias*>([bWsb4 contents]);
        for (uint32_t r = 0; r < N_odd; ++r) {
            for (uint32_t g = 0; g < K_odd / 64u; ++g) {
                const size_t gi = size_t(r) * (K_odd / 64u) + g;
                const float sc = hm::bf16_to_float(sb4p[gi].scale);
                const float bi = hm::bf16_to_float(sb4p[gi].bias);
                for (uint32_t c = 0; c < 64u; ++c) {
                    const uint8_t byte = q4p[gi * 32u + (c >> 1u)];
                    const uint32_t nib = (c & 1u) ? (byte >> 4u) : (byte & 0xFu);
                    w4_ref[size_t(r) * K_odd + g * 64u + c] = float(nib) * sc + bi;
                }
            }
        }

        std::vector<hm::bf16_t> x0(K_odd);
        for (auto& v : x0) v = hm::float_to_bf16_rne(nd(rng));
        std::vector<float> ref_a8(N_odd, 0.0f), ref_a4(N_odd, 0.0f);
        for (uint32_t r = 0; r < N_odd; ++r) {
            float acc8 = 0.0f, acc4 = 0.0f;
            for (uint32_t k = 0; k < K_odd; ++k) {
                const float xv = hm::bf16_to_float(x0[k]);
                acc8 += xv * w_ref[size_t(r) * K_odd + k];
                acc4 += xv * w4_ref[size_t(r) * K_odd + k];
            }
            ref_a8[r] = acc8;
            ref_a4[r] = acc4;
        }

        auto run_gemv_parity = [&](bool is_a4) {
            std::vector<uint32_t> y1_bits(N_odd);
            for (uint32_t M : {1u, 4u, 8u}) {
                std::vector<hm::bf16_t> x_rep(size_t(M) * K_odd);
                for (uint32_t m = 0; m < M; ++m) {
                    std::memcpy(x_rep.data() + size_t(m) * K_odd, x0.data(), K_odd * 2u);
                }
                id<MTLBuffer> bX = make_buf(dev, x_rep.data(), x_rep.size() * 2u);
                id<MTLBuffer> bYf = make_buf(dev, nullptr, size_t(M) * N_odd * 4u);
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                if (is_a4) {
                    kd.encode_affine4_linear((__bridge void*)enc, (__bridge void*)bX, 0, w_a4, nullptr, 0, (__bridge void*)bYf, 0, M, true);
                } else {
                    kd.encode_affine8_linear((__bridge void*)enc, (__bridge void*)bX, 0, lt_a8, nullptr, 0, (__bridge void*)bYf, 0, M, true);
                }
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];

                std::vector<float> got_row0(N_odd);
                std::memcpy(got_row0.data(), [bYf contents], N_odd * 4u);
                char lbl[96];
                std::snprintf(lbl, sizeof(lbl), "%s N=515 odd-tail (M=%u)",
                              is_a4 ? "hm_affine4_gemv" : "hm_affine8_gemv", M);
                CHECK_COS(lbl, is_a4 ? ref_a4 : ref_a8, got_row0, 0.99999);

                const auto* got_bits = static_cast<const uint32_t*>([bYf contents]);
                if (M == 1u) {
                    std::memcpy(y1_bits.data(), got_bits, N_odd * 4u);
                } else {
                    size_t diffs = 0;
                    for (uint32_t m = 0; m < M; ++m) {
                        for (uint32_t r = 0; r < N_odd; ++r) {
                            if (got_bits[size_t(m) * N_odd + r] != y1_bits[r]) ++diffs;
                        }
                    }
                    std::snprintf(lbl, sizeof(lbl), "%s M=1 vs M=%u parity",
                                  is_a4 ? "hm_affine4_gemv" : "hm_affine8_gemv", M);
                    std::printf("  %-44s bit_diffs=%zu / %u\n", lbl, diffs, M * N_odd);
                    if (diffs != 0) {
                        std::fprintf(stderr, "FAILED %s: expected 0 bit diffs, got %zu\n", lbl, diffs);
                        std::exit(1);
                    }
                }
            }
        };
        run_gemv_parity(false);
        run_gemv_parity(true);
    }
}

// ============================================================================
// Test 2: Engine 1 (Full 5-stage Deduplicated Fused MoE: Affine 6b & 8b, GEMV + NAX hybrid!)
// ============================================================================
static void test_engine1_moe(const hm::MetalContext& ctx, bool is_6b, uint32_t M, uint32_t nax_thresh) {
    id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx.mtl_device_raw();
    id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)ctx.mtl_queue_raw();

    const uint32_t E = 32; // compact 32-expert problem (fits fast CPU ref; GPU handles up to 256)
    const uint32_t H = 512, I = 128, TOPK = 8;
    std::mt19937 rng(is_6b ? (202 + M) : (303 + M));
    std::normal_distribution<float> nd(0.0f, 0.15f);

    std::vector<hm::bf16_t> X_bf(M * H);
    std::vector<hm::bf16_t> W_gate_bf(E * H);
    std::vector<hm::bf16_t> W_sg_bf(H);
    std::vector<hm::bf16_t> Sh_out_bf(M * H);
    std::vector<hm::bf16_t> W_gu_bf(E * 2 * I * H);
    std::vector<hm::bf16_t> W_dn_bf(E * H * I);

    for (auto& v : X_bf) v = hm::float_to_bf16_rne(nd(rng));
    for (auto& v : W_gate_bf) v = hm::float_to_bf16_rne(nd(rng));
    for (auto& v : W_sg_bf) v = hm::float_to_bf16_rne(nd(rng));
    for (auto& v : Sh_out_bf) v = hm::float_to_bf16_rne(nd(rng));
    for (auto& v : W_gu_bf) v = hm::float_to_bf16_rne(nd(rng));
    for (auto& v : W_dn_bf) v = hm::float_to_bf16_rne(nd(rng));

    // Quantize gate_up and down
    const size_t grp_bytes = is_6b ? hm::kAffine6GroupBytes : hm::kAffine8GroupBytes;
    const size_t gu_groups = size_t(E) * 2 * I * (H / 64);
    const size_t dn_groups = size_t(E) * H * (I / 64);
    std::vector<uint8_t> W_gu_q(gu_groups * grp_bytes);
    std::vector<hm::AffineScaleBias> W_gu_sb(gu_groups);
    std::vector<uint8_t> W_dn_q(dn_groups * grp_bytes);
    std::vector<hm::AffineScaleBias> W_dn_sb(dn_groups);

    if (is_6b) {
        hm::quantize_rows_affine6(W_gu_bf.data(), E * 2 * I, H, W_gu_q.data(), W_gu_sb.data());
        hm::quantize_rows_affine6(W_dn_bf.data(), E * H, I, W_dn_q.data(), W_dn_sb.data());
    } else {
        hm::quantize_rows_affine8(W_gu_bf.data(), E * 2 * I, H, W_gu_q.data(), W_gu_sb.data());
        hm::quantize_rows_affine8(W_dn_bf.data(), E * H, I, W_dn_q.data(), W_dn_sb.data());
    }

    // Dequantize on CPU to build exact FP32 reference
    auto deq_all = [&](const std::vector<uint8_t>& wq, const std::vector<hm::AffineScaleBias>& sb, size_t ng) {
        std::vector<float> out(ng * 64);
        for (size_t g = 0; g < ng; ++g) {
            hm::bf16_t tmp[64];
            if (is_6b) hm::dequantize_affine6_group(wq.data() + g * grp_bytes, sb[g], tmp);
            else hm::dequantize_affine8_group(wq.data() + g * grp_bytes, sb[g], tmp);
            for (int i = 0; i < 64; ++i) out[g * 64 + i] = hm::bf16_to_float(tmp[i]);
        }
        return out;
    };
    auto W_gu_ref = deq_all(W_gu_q, W_gu_sb, gu_groups);
    auto W_dn_ref = deq_all(W_dn_q, W_dn_sb, dn_groups);

    // Exact CPU reference for full Qwen4MoeTextSparseMoeBlock
    std::vector<float> ref_out(M * H, 0.0f);
    for (uint32_t m = 0; m < M; ++m) {
        // Router logits
        std::vector<float> logits(E, 0.0f);
        float max_l = -1e30f;
        for (uint32_t e = 0; e < E; ++e) {
            float acc = 0.0f;
            for (uint32_t k = 0; k < H; ++k) acc += hm::bf16_to_float(X_bf[m * H + k]) * hm::bf16_to_float(W_gate_bf[e * H + k]);
            logits[e] = acc;
            max_l = std::max(max_l, acc);
        }
        float sum_e = 0.0f;
        std::vector<float> probs(E);
        for (uint32_t e = 0; e < E; ++e) { probs[e] = std::exp(logits[e] - max_l); sum_e += probs[e]; }
        for (uint32_t e = 0; e < E; ++e) probs[e] /= sum_e;

        std::vector<uint32_t> order(E);
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return probs[a] > probs[b]; });
        float wsum = 0.0f;
        for (uint32_t k = 0; k < TOPK; ++k) wsum += probs[order[k]];

        float sg_dot = 0.0f;
        for (uint32_t k = 0; k < H; ++k) sg_dot += hm::bf16_to_float(X_bf[m * H + k]) * hm::bf16_to_float(W_sg_bf[k]);
        float sg = cpu_sigmoid(sg_dot);

        for (uint32_t k = 0; k < TOPK; ++k) {
            uint32_t e = order[k];
            float rw = hm::bf16_to_float(hm::float_to_bf16_rne(probs[e] / wsum));
            std::vector<float> mid(I);
            for (uint32_t r = 0; r < I; ++r) {
                float gv = 0.0f, uv = 0.0f;
                const float* wg = W_gu_ref.data() + (size_t(e) * 2 * I + r) * H;
                const float* wu = W_gu_ref.data() + (size_t(e) * 2 * I + I + r) * H;
                for (uint32_t c = 0; c < H; ++c) {
                    float xv = hm::bf16_to_float(X_bf[m * H + c]);
                    gv += xv * wg[c];
                    uv += xv * wu[c];
                }
                mid[r] = cpu_silu(gv) * uv;
            }
            for (uint32_t d = 0; d < H; ++d) {
                float acc = 0.0f;
                const float* wd = W_dn_ref.data() + (size_t(e) * H + d) * I;
                for (uint32_t r = 0; r < I; ++r) acc += mid[r] * wd[r];
                ref_out[m * H + d] += acc * rw;
            }
        }
        for (uint32_t d = 0; d < H; ++d) {
            ref_out[m * H + d] += sg * hm::bf16_to_float(Sh_out_bf[m * H + d]);
        }
    }

    // Run full 5-stage GPU Engine 1 pipeline in ONE single command buffer!
    id<MTLBuffer> bX = make_buf(dev, X_bf.data(), X_bf.size() * 2);
    id<MTLBuffer> bWgate = make_buf(dev, W_gate_bf.data(), W_gate_bf.size() * 2);
    id<MTLBuffer> bWsg = make_buf(dev, W_sg_bf.data(), W_sg_bf.size() * 2);
    id<MTLBuffer> bShOut = make_buf(dev, Sh_out_bf.data(), Sh_out_bf.size() * 2);
    id<MTLBuffer> bWguQ = make_buf(dev, W_gu_q.data(), W_gu_q.size());
    id<MTLBuffer> bWguSB = make_buf(dev, W_gu_sb.data(), W_gu_sb.size() * 4);
    id<MTLBuffer> bWdnQ = make_buf(dev, W_dn_q.data(), W_dn_q.size());
    id<MTLBuffer> bWdnSB = make_buf(dev, W_dn_sb.data(), W_dn_sb.size() * 4);

    id<MTLBuffer> bRouterLogits = make_buf(dev, nullptr, M * E * 4);
    id<MTLBuffer> bTopkIds = make_buf(dev, nullptr, M * TOPK * 2);
    id<MTLBuffer> bTopkW = make_buf(dev, nullptr, M * TOPK * 4);
    id<MTLBuffer> bSgOut = make_buf(dev, nullptr, M * 4);
    id<MTLBuffer> bOffsets = make_buf(dev, nullptr, 257 * 4);
    id<MTLBuffer> bSortedSlot = make_buf(dev, nullptr, M * TOPK * 4);
    id<MTLBuffer> bSortedW = make_buf(dev, nullptr, M * TOPK * 4);
    id<MTLBuffer> bActGemv = make_buf(dev, nullptr, 256 * 4);
    id<MTLBuffer> bActNax = make_buf(dev, nullptr, 256 * 4);
    id<MTLBuffer> bIndirect = make_buf(dev, nullptr, 12 * 4);
    id<MTLBuffer> bMid = make_buf(dev, nullptr, M * TOPK * I * 2);
    id<MTLBuffer> bSlotOut = make_buf(dev, nullptr, M * TOPK * H * 2);
    id<MTLBuffer> bY = make_buf(dev, nullptr, M * H * 2);

    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

    // Stage 1: Multi-TG parallel Router logits + shared_gate
    {
        MoeRouterArgs ra{M, H, E, 1u};
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)ctx.mtl_pipeline_raw("hm_moe_router_logits")];
        [enc setBuffer:bX offset:0 atIndex:0];
        [enc setBuffer:bWgate offset:0 atIndex:1];
        [enc setBuffer:bWsg offset:0 atIndex:2];
        [enc setBuffer:bRouterLogits offset:0 atIndex:3];
        [enc setBuffer:bSgOut offset:0 atIndex:4];
        [enc setBytes:&ra length:sizeof(ra) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((E + 15) / 16, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    // Stage 2: Fused Softmax + Top-8 + Dedup counting sort + indirect dispatch builder
    {
        MoeSortArgs sa{M, E, TOPK, nax_thresh, H, I, 0u, 0u};
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)ctx.mtl_pipeline_raw("hm_moe_topk8_dedup_sort")];
        [enc setBuffer:bRouterLogits offset:0 atIndex:0];
        [enc setBuffer:bTopkIds offset:0 atIndex:1];
        [enc setBuffer:bTopkW offset:0 atIndex:2];
        [enc setBuffer:bOffsets offset:0 atIndex:3];
        [enc setBuffer:bSortedSlot offset:0 atIndex:4];
        [enc setBuffer:bSortedW offset:0 atIndex:5];
        [enc setBuffer:bActGemv offset:0 atIndex:6];
        [enc setBuffer:bActNax offset:0 atIndex:7];
        [enc setBuffer:bIndirect offset:0 atIndex:8];
        [enc setBytes:&sa length:sizeof(sa) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    // Stage 3: Fused gate+up+SiLU via ZERO-IDLE indirect dispatch!
    MoeExpertArgs ea{H, I, E, nax_thresh};
    {
        const char* k_gemv = is_6b ? "hm_moe_gate_up_silu_affine6_gemv" : "hm_moe_gate_up_silu_affine8_gemv";
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)ctx.mtl_pipeline_raw(k_gemv)];
        [enc setBuffer:bX offset:0 atIndex:0];
        [enc setBuffer:bWguQ offset:0 atIndex:1];
        [enc setBuffer:bWguSB offset:0 atIndex:2];
        [enc setBuffer:bOffsets offset:0 atIndex:3];
        [enc setBuffer:bSortedSlot offset:0 atIndex:4];
        [enc setBuffer:bActGemv offset:0 atIndex:5];
        [enc setBuffer:bMid offset:0 atIndex:6];
        [enc setBytes:&ea length:sizeof(ea) atIndex:7];
        [enc dispatchThreadgroupsWithIndirectBuffer:bIndirect indirectBufferOffset:0
                              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        const char* k_nax = is_6b ? "hm_moe_gate_up_silu_affine6_nax_i8" : "hm_moe_gate_up_silu_affine8_nax_i8";
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)ctx.mtl_pipeline_raw(k_nax)];
        [enc setBuffer:bActNax offset:0 atIndex:5];
        [enc dispatchThreadgroupsWithIndirectBuffer:bIndirect indirectBufferOffset:6 * 4
                              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    // Stage 4: Expert down_proj * routing_weight via ZERO-IDLE indirect dispatch!
    {
        const char* k_gemv = is_6b ? "hm_moe_down_affine6_gemv" : "hm_moe_down_affine8_gemv";
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)ctx.mtl_pipeline_raw(k_gemv)];
        [enc setBuffer:bMid offset:0 atIndex:0];
        [enc setBuffer:bWdnQ offset:0 atIndex:1];
        [enc setBuffer:bWdnSB offset:0 atIndex:2];
        [enc setBuffer:bOffsets offset:0 atIndex:3];
        [enc setBuffer:bSortedSlot offset:0 atIndex:4];
        [enc setBuffer:bSortedW offset:0 atIndex:5];
        [enc setBuffer:bActGemv offset:0 atIndex:6];
        [enc setBuffer:bSlotOut offset:0 atIndex:7];
        [enc setBytes:&ea length:sizeof(ea) atIndex:8];
        [enc dispatchThreadgroupsWithIndirectBuffer:bIndirect indirectBufferOffset:3 * 4
                              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        const char* k_nax = is_6b ? "hm_moe_down_affine6_nax_i8" : "hm_moe_down_affine8_nax_i8";
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)ctx.mtl_pipeline_raw(k_nax)];
        [enc setBuffer:bActNax offset:0 atIndex:6];
        [enc dispatchThreadgroupsWithIndirectBuffer:bIndirect indirectBufferOffset:9 * 4
                              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    // Stage 5: Vectorized uint4 deterministic gather + shared_gate * shared_out
    {
        MoeGatherArgs ga{M, H, TOPK, 1u};
        const uint32_t g_vecs = (H + 7u) >> 3u;
        const uint32_t g_tg = std::min<uint32_t>(64u, std::max<uint32_t>(1u, g_vecs));
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)ctx.mtl_pipeline_raw("hm_moe_gather_add_shared")];
        [enc setBuffer:bSlotOut offset:0 atIndex:0];
        [enc setBuffer:bShOut offset:0 atIndex:1];
        [enc setBuffer:bSgOut offset:0 atIndex:2];
        [enc setBuffer:bY offset:0 atIndex:3];
        [enc setBytes:&ga length:sizeof(ga) atIndex:4];
        [enc dispatchThreads:MTLSizeMake(g_vecs, M, 1) threadsPerThreadgroup:MTLSizeMake(g_tg, 1, 1)];
    }

    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if ([cb status] != MTLCommandBufferStatusCompleted) {
        std::fprintf(stderr, "MoE pipeline command buffer failed!\n");
        std::exit(1);
    }

    std::vector<float> got(M * H);
    const auto* yp = static_cast<const hm::bf16_t*>([bY contents]);
    for (size_t i = 0; i < got.size(); ++i) got[i] = hm::bf16_to_float(yp[i]);

    char lbl[96];
    std::snprintf(lbl, sizeof(lbl), "MoE %s (M=%u, nax_th=%u)", is_6b ? "affine6" : "affine8", M, nax_thresh);
    CHECK_COS(lbl, ref_out, got, 0.9998);
}

// Verify real Qwen4 K=512 half-simdgroup moe_down fast path + 0-ULP cnt==1 vs cnt==4 parity!
static void test_engine1_moe_k512_parity(const hm::MetalContext& ctx, bool is_6b) {
    id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx.mtl_device_raw();
    id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)ctx.mtl_queue_raw();

    const uint32_t E = 16, H = 512, I = 512, TOPK = 8, nax_thresh = 8;
    std::mt19937 rng(is_6b ? 51206 : 51208);
    std::normal_distribution<float> nd(0.0f, 0.12f);

    std::vector<hm::bf16_t> x0_bf(H), sh0_bf(H), W_gate_bf(E * H), W_sg_bf(H);
    std::vector<hm::bf16_t> W_gu_bf(size_t(E) * 2 * I * H), W_dn_bf(size_t(E) * H * I);
    for (auto& v : x0_bf) v = hm::float_to_bf16_rne(nd(rng));
    for (auto& v : sh0_bf) v = hm::float_to_bf16_rne(nd(rng));
    for (auto& v : W_gate_bf) v = hm::float_to_bf16_rne(nd(rng));
    for (auto& v : W_sg_bf) v = hm::float_to_bf16_rne(nd(rng));
    for (auto& v : W_gu_bf) v = hm::float_to_bf16_rne(nd(rng));
    for (auto& v : W_dn_bf) v = hm::float_to_bf16_rne(nd(rng));

    const size_t grp_bytes = is_6b ? hm::kAffine6GroupBytes : hm::kAffine8GroupBytes;
    const size_t gu_groups = size_t(E) * 2 * I * (H / 64);
    const size_t dn_groups = size_t(E) * H * (I / 64);
    std::vector<uint8_t> W_gu_q(gu_groups * grp_bytes), W_dn_q(dn_groups * grp_bytes);
    std::vector<hm::AffineScaleBias> W_gu_sb(gu_groups), W_dn_sb(dn_groups);
    if (is_6b) {
        hm::quantize_rows_affine6(W_gu_bf.data(), E * 2 * I, H, W_gu_q.data(), W_gu_sb.data());
        hm::quantize_rows_affine6(W_dn_bf.data(), E * H, I, W_dn_q.data(), W_dn_sb.data());
    } else {
        hm::quantize_rows_affine8(W_gu_bf.data(), E * 2 * I, H, W_gu_q.data(), W_gu_sb.data());
        hm::quantize_rows_affine8(W_dn_bf.data(), E * H, I, W_dn_q.data(), W_dn_sb.data());
    }

    auto deq_all = [&](const std::vector<uint8_t>& wq, const std::vector<hm::AffineScaleBias>& sb, size_t ng) {
        std::vector<float> out(ng * 64);
        for (size_t g = 0; g < ng; ++g) {
            hm::bf16_t tmp[64];
            if (is_6b) hm::dequantize_affine6_group(wq.data() + g * grp_bytes, sb[g], tmp);
            else hm::dequantize_affine8_group(wq.data() + g * grp_bytes, sb[g], tmp);
            for (int i = 0; i < 64; ++i) out[g * 64 + i] = hm::bf16_to_float(tmp[i]);
        }
        return out;
    };
    auto W_gu_ref = deq_all(W_gu_q, W_gu_sb, gu_groups);
    auto W_dn_ref = deq_all(W_dn_q, W_dn_sb, dn_groups);

    // Exact CPU reference for single token x0
    std::vector<float> ref_out(H, 0.0f);
    {
        std::vector<float> logits(E, 0.0f);
        float max_l = -1e30f;
        for (uint32_t e = 0; e < E; ++e) {
            float acc = 0.0f;
            for (uint32_t k = 0; k < H; ++k) acc += hm::bf16_to_float(x0_bf[k]) * hm::bf16_to_float(W_gate_bf[e * H + k]);
            logits[e] = acc;
            max_l = std::max(max_l, acc);
        }
        float sum_e = 0.0f;
        std::vector<float> probs(E);
        for (uint32_t e = 0; e < E; ++e) { probs[e] = std::exp(logits[e] - max_l); sum_e += probs[e]; }
        for (uint32_t e = 0; e < E; ++e) probs[e] /= sum_e;
        std::vector<uint32_t> order(E);
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return probs[a] > probs[b]; });
        float wsum = 0.0f;
        for (uint32_t k = 0; k < TOPK; ++k) wsum += probs[order[k]];
        float sg_dot = 0.0f;
        for (uint32_t k = 0; k < H; ++k) sg_dot += hm::bf16_to_float(x0_bf[k]) * hm::bf16_to_float(W_sg_bf[k]);
        float sg = cpu_sigmoid(sg_dot);
        for (uint32_t k = 0; k < TOPK; ++k) {
            uint32_t e = order[k];
            float rw = hm::bf16_to_float(hm::float_to_bf16_rne(probs[e] / wsum));
            std::vector<float> mid(I);
            for (uint32_t r = 0; r < I; ++r) {
                float gv = 0.0f, uv = 0.0f;
                const float* wg = W_gu_ref.data() + (size_t(e) * 2 * I + r) * H;
                const float* wu = W_gu_ref.data() + (size_t(e) * 2 * I + I + r) * H;
                for (uint32_t c = 0; c < H; ++c) {
                    float xv = hm::bf16_to_float(x0_bf[c]);
                    gv += xv * wg[c];
                    uv += xv * wu[c];
                }
                mid[r] = cpu_silu(gv) * uv;
            }
            for (uint32_t d = 0; d < H; ++d) {
                float acc = 0.0f;
                const float* wd = W_dn_ref.data() + (size_t(e) * H + d) * I;
                for (uint32_t r = 0; r < I; ++r) acc += mid[r] * wd[r];
                ref_out[d] += acc * rw;
            }
        }
        for (uint32_t d = 0; d < H; ++d) ref_out[d] += sg * hm::bf16_to_float(sh0_bf[d]);
    }

    id<MTLBuffer> bWgate = make_buf(dev, W_gate_bf.data(), W_gate_bf.size() * 2);
    id<MTLBuffer> bWsg = make_buf(dev, W_sg_bf.data(), W_sg_bf.size() * 2);
    id<MTLBuffer> bWguQ = make_buf(dev, W_gu_q.data(), W_gu_q.size());
    id<MTLBuffer> bWguSB = make_buf(dev, W_gu_sb.data(), W_gu_sb.size() * 4);
    id<MTLBuffer> bWdnQ = make_buf(dev, W_dn_q.data(), W_dn_q.size());
    id<MTLBuffer> bWdnSB = make_buf(dev, W_dn_sb.data(), W_dn_sb.size() * 4);

    auto run_gpu = [&](uint32_t M) {
        std::vector<hm::bf16_t> X_bf(size_t(M) * H), Sh_bf(size_t(M) * H);
        for (uint32_t m = 0; m < M; ++m) {
            std::memcpy(X_bf.data() + size_t(m) * H, x0_bf.data(), H * 2);
            std::memcpy(Sh_bf.data() + size_t(m) * H, sh0_bf.data(), H * 2);
        }
        id<MTLBuffer> bX = make_buf(dev, X_bf.data(), X_bf.size() * 2);
        id<MTLBuffer> bShOut = make_buf(dev, Sh_bf.data(), Sh_bf.size() * 2);
        id<MTLBuffer> bRouterLogits = make_buf(dev, nullptr, M * E * 4);
        id<MTLBuffer> bTopkIds = make_buf(dev, nullptr, M * TOPK * 2);
        id<MTLBuffer> bTopkW = make_buf(dev, nullptr, M * TOPK * 4);
        id<MTLBuffer> bSgOut = make_buf(dev, nullptr, M * 4);
        id<MTLBuffer> bOffsets = make_buf(dev, nullptr, 257 * 4);
        id<MTLBuffer> bSortedSlot = make_buf(dev, nullptr, M * TOPK * 4);
        id<MTLBuffer> bSortedW = make_buf(dev, nullptr, M * TOPK * 4);
        id<MTLBuffer> bActGemv = make_buf(dev, nullptr, 256 * 4);
        id<MTLBuffer> bActNax = make_buf(dev, nullptr, 256 * 4);
        id<MTLBuffer> bIndirect = make_buf(dev, nullptr, 12 * 4);
        id<MTLBuffer> bMid = make_buf(dev, nullptr, M * TOPK * I * 2);
        id<MTLBuffer> bSlotOut = make_buf(dev, nullptr, M * TOPK * H * 2);
        id<MTLBuffer> bY = make_buf(dev, nullptr, M * H * 2);

        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        MoeRouterArgs ra{M, H, E, 1u};
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)ctx.mtl_pipeline_raw("hm_moe_router_logits")];
        [enc setBuffer:bX offset:0 atIndex:0];
        [enc setBuffer:bWgate offset:0 atIndex:1];
        [enc setBuffer:bWsg offset:0 atIndex:2];
        [enc setBuffer:bRouterLogits offset:0 atIndex:3];
        [enc setBuffer:bSgOut offset:0 atIndex:4];
        [enc setBytes:&ra length:sizeof(ra) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((E + 15) / 16, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        MoeSortArgs sa{M, E, TOPK, nax_thresh, H, I, 0u, 0u};
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)ctx.mtl_pipeline_raw("hm_moe_topk8_dedup_sort")];
        [enc setBuffer:bRouterLogits offset:0 atIndex:0];
        [enc setBuffer:bTopkIds offset:0 atIndex:1];
        [enc setBuffer:bTopkW offset:0 atIndex:2];
        [enc setBuffer:bOffsets offset:0 atIndex:3];
        [enc setBuffer:bSortedSlot offset:0 atIndex:4];
        [enc setBuffer:bSortedW offset:0 atIndex:5];
        [enc setBuffer:bActGemv offset:0 atIndex:6];
        [enc setBuffer:bActNax offset:0 atIndex:7];
        [enc setBuffer:bIndirect offset:0 atIndex:8];
        [enc setBytes:&sa length:sizeof(sa) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        MoeExpertArgs ea{H, I, E, nax_thresh};
        const char* k_gu = is_6b ? "hm_moe_gate_up_silu_affine6_gemv" : "hm_moe_gate_up_silu_affine8_gemv";
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)ctx.mtl_pipeline_raw(k_gu)];
        [enc setBuffer:bX offset:0 atIndex:0];
        [enc setBuffer:bWguQ offset:0 atIndex:1];
        [enc setBuffer:bWguSB offset:0 atIndex:2];
        [enc setBuffer:bOffsets offset:0 atIndex:3];
        [enc setBuffer:bSortedSlot offset:0 atIndex:4];
        [enc setBuffer:bActGemv offset:0 atIndex:5];
        [enc setBuffer:bMid offset:0 atIndex:6];
        [enc setBytes:&ea length:sizeof(ea) atIndex:7];
        [enc dispatchThreadgroupsWithIndirectBuffer:bIndirect indirectBufferOffset:0
                              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        const char* k_dn = is_6b ? "hm_moe_down_affine6_gemv" : "hm_moe_down_affine8_gemv";
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)ctx.mtl_pipeline_raw(k_dn)];
        [enc setBuffer:bMid offset:0 atIndex:0];
        [enc setBuffer:bWdnQ offset:0 atIndex:1];
        [enc setBuffer:bWdnSB offset:0 atIndex:2];
        [enc setBuffer:bOffsets offset:0 atIndex:3];
        [enc setBuffer:bSortedSlot offset:0 atIndex:4];
        [enc setBuffer:bSortedW offset:0 atIndex:5];
        [enc setBuffer:bActGemv offset:0 atIndex:6];
        [enc setBuffer:bSlotOut offset:0 atIndex:7];
        [enc setBytes:&ea length:sizeof(ea) atIndex:8];
        [enc dispatchThreadgroupsWithIndirectBuffer:bIndirect indirectBufferOffset:3 * 4
                              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        MoeGatherArgs ga{M, H, TOPK, 1u};
        const uint32_t g_vecs = (H + 7u) >> 3u;
        const uint32_t g_tg = std::min<uint32_t>(64u, std::max<uint32_t>(1u, g_vecs));
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)ctx.mtl_pipeline_raw("hm_moe_gather_add_shared")];
        [enc setBuffer:bSlotOut offset:0 atIndex:0];
        [enc setBuffer:bShOut offset:0 atIndex:1];
        [enc setBuffer:bSgOut offset:0 atIndex:2];
        [enc setBuffer:bY offset:0 atIndex:3];
        [enc setBytes:&ga length:sizeof(ga) atIndex:4];
        [enc dispatchThreads:MTLSizeMake(g_vecs, M, 1) threadsPerThreadgroup:MTLSizeMake(g_tg, 1, 1)];

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if ([cb status] != MTLCommandBufferStatusCompleted) {
            std::fprintf(stderr, "MoE K=512 parity command buffer failed (M=%u)!\n", M);
            std::exit(1);
        }
        std::vector<uint16_t> bits(size_t(M) * H);
        std::memcpy(bits.data(), [bY contents], bits.size() * 2);
        return bits;
    };

    auto y_m1 = run_gpu(1);
    auto y_m4 = run_gpu(4);

    std::vector<float> got_m1(H);
    for (uint32_t d = 0; d < H; ++d) got_m1[d] = hm::bf16_to_float(hm::bf16_t(y_m1[d]));
    char lbl[96];
    std::snprintf(lbl, sizeof(lbl), "MoE %s K=512 half-SG (M=1)", is_6b ? "affine6" : "affine8");
    CHECK_COS(lbl, ref_out, got_m1, 0.9998);

    size_t bit_diffs = 0;
    for (uint32_t m = 0; m < 4u; ++m) {
        for (uint32_t d = 0; d < H; ++d) {
            if (y_m4[size_t(m) * H + d] != y_m1[d]) ++bit_diffs;
        }
    }
    std::snprintf(lbl, sizeof(lbl), "MoE %s K=512 cnt==1 vs cnt==4 parity", is_6b ? "affine6" : "affine8");
    std::printf("  %-44s bit_diffs=%zu / %u\n", lbl, bit_diffs, 4u * H);
    if (bit_diffs != 0) {
        std::fprintf(stderr, "FAILED %s: expected 0 bit diffs, got %zu\n", lbl, bit_diffs);
        std::exit(1);
    }
}

// ============================================================================
// Test 3: Engine 3 — 4-Stream Hyper-Connection + GDN Linear Attention (M=1, M=4)
// ============================================================================
static void test_engine3_hc_and_gdn(const hm::MetalContext& ctx) {
    std::printf("[M1 Test 3] Engine 3 — 4-Stream Hyper-Connection + GDN Linear Attention\n");
    id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx.mtl_device_raw();
    id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)ctx.mtl_queue_raw();
    std::mt19937 rng(404);
    std::normal_distribution<float> nd(0.0f, 0.2f);

    // 3A. Full 4-stream Hyper-Connection (Qwen4MoeTextGatedResidual) at exact Qwen4 dims!
    {
        const uint32_t M = 4, H = 2048, HC = 4, LR = 256, H_ALL = H * HC;
        std::vector<hm::bf16_t> h_in(M * H_ALL), w_norm(H_ALL), w_di((LR + HC) * H_ALL), w_up(H_ALL * LR), blk_out(M * H);
        for (auto& v : h_in) v = hm::float_to_bf16_rne(nd(rng));
        for (auto& v : w_norm) v = hm::float_to_bf16_rne(nd(rng) * 0.1f);
        for (auto& v : w_di) v = hm::float_to_bf16_rne(nd(rng) * 0.05f);
        for (auto& v : w_up) v = hm::float_to_bf16_rne(nd(rng) * 0.1f);
        for (auto& v : blk_out) v = hm::float_to_bf16_rne(nd(rng));

        // Exact CPU ref
        std::vector<float> h_norm_ref(M * H_ALL), mixed_ref(M * H), h_after_ref(M * H_ALL);
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t s = 0; s < HC; ++s) {
                float sq = 0.0f;
                for (uint32_t d = 0; d < H; ++d) {
                    float x = hm::bf16_to_float(h_in[m * H_ALL + s * H + d]);
                    sq += x * x;
                }
                float inv = 1.0f / std::sqrt(sq / float(H) + 1e-6f);
                for (uint32_t d = 0; d < H; ++d) {
                    float x = hm::bf16_to_float(h_in[m * H_ALL + s * H + d]);
                    float w = 1.0f + hm::bf16_to_float(w_norm[s * H + d]);
                    h_norm_ref[m * H_ALL + s * H + d] = hm::bf16_to_float(hm::float_to_bf16_rne(x * inv * w));
                }
            }
            std::vector<float> down_act(LR);
            for (uint32_t r = 0; r < LR; ++r) {
                float acc = 0.0f;
                for (uint32_t k = 0; k < H_ALL; ++k) acc += h_norm_ref[m * H_ALL + k] * hm::bf16_to_float(w_di[r * H_ALL + k]);
                down_act[r] = cpu_silu(acc / float(HC));
            }
            float inj[4];
            for (uint32_t s = 0; s < HC; ++s) {
                float acc = 0.0f;
                for (uint32_t k = 0; k < H_ALL; ++k) acc += h_norm_ref[m * H_ALL + k] * hm::bf16_to_float(w_di[(LR + s) * H_ALL + k]);
                inj[s] = 2.0f * cpu_sigmoid(acc / float(HC));
            }
            std::vector<float> up_w(H_ALL);
            for (uint32_t r = 0; r < H_ALL; ++r) {
                float acc = 0.0f;
                for (uint32_t k = 0; k < LR; ++k) acc += down_act[k] * hm::bf16_to_float(w_up[r * LR + k]);
                up_w[r] = cpu_sigmoid(acc);
            }
            for (uint32_t d = 0; d < H; ++d) {
                float acc = 0.0f;
                for (uint32_t s = 0; s < HC; ++s) {
                    acc += up_w[s * H + d] * h_norm_ref[m * H_ALL + s * H + d];
                    h_after_ref[m * H_ALL + s * H + d] = hm::bf16_to_float(h_in[m * H_ALL + s * H + d]) +
                                                         hm::bf16_to_float(blk_out[m * H + d]) * inj[s];
                }
                mixed_ref[m * H + d] = acc / float(HC);
            }
        }

        // GPU execution
        id<MTLBuffer> bH = make_buf(dev, h_in.data(), h_in.size() * 2);
        id<MTLBuffer> bHnorm = make_buf(dev, nullptr, M * H_ALL * 2);
        id<MTLBuffer> bWnorm = make_buf(dev, w_norm.data(), w_norm.size() * 2);
        id<MTLBuffer> bWdi = make_buf(dev, w_di.data(), w_di.size() * 2);
        id<MTLBuffer> bWup = make_buf(dev, w_up.data(), w_up.size() * 2);
        id<MTLBuffer> bDI = make_buf(dev, nullptr, M * (LR + HC) * 2);
        id<MTLBuffer> bDownAct = make_buf(dev, nullptr, M * LR * 2);
        id<MTLBuffer> bInjW = make_buf(dev, nullptr, M * HC * 4);
        id<MTLBuffer> bUp = make_buf(dev, nullptr, M * H_ALL * 2);
        id<MTLBuffer> bMixed = make_buf(dev, nullptr, M * H * 2);
        id<MTLBuffer> bBlkOut = make_buf(dev, blk_out.data(), blk_out.size() * 2);
        id<MTLBuffer> bDummy = make_buf(dev, nullptr, 64);

        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        RmsNormArgs rna{M, H_ALL, H, 1e-6f, 1u};
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)ctx.mtl_pipeline_raw("hm_rmsnorm_bf16")];
        [enc setBuffer:bH offset:0 atIndex:0];
        [enc setBuffer:bWnorm offset:0 atIndex:1];
        [enc setBuffer:bHnorm offset:0 atIndex:2];
        [enc setBytes:&rna length:sizeof(rna) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(HC, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        Bf16GemmArgs ga1{M, LR + HC, H_ALL, 0u};
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)ctx.mtl_pipeline_raw("hm_bf16_gemv_m4")];
        [enc setBuffer:bHnorm offset:0 atIndex:0];
        [enc setBuffer:bWdi offset:0 atIndex:1];
        [enc setBuffer:bDI offset:0 atIndex:2];
        [enc setBuffer:bDummy offset:0 atIndex:3];
        [enc setBytes:&ga1 length:sizeof(ga1) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((LR + HC + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        HcArgs hca{M, H, HC, LR};
        uint32_t has_inj = 1u;
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)ctx.mtl_pipeline_raw("hm_hc_post_down_inject")];
        [enc setBuffer:bDI offset:0 atIndex:0];
        [enc setBuffer:bDownAct offset:0 atIndex:1];
        [enc setBuffer:bInjW offset:0 atIndex:2];
        [enc setBytes:&hca length:sizeof(hca) atIndex:3];
        [enc setBytes:&has_inj length:sizeof(has_inj) atIndex:4];
        [enc dispatchThreads:MTLSizeMake(LR + HC, M, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

        Bf16GemmArgs ga2{M, H_ALL, LR, 0u};
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)ctx.mtl_pipeline_raw("hm_bf16_gemv_m4")];
        [enc setBuffer:bDownAct offset:0 atIndex:0];
        [enc setBuffer:bWup offset:0 atIndex:1];
        [enc setBuffer:bUp offset:0 atIndex:2];
        [enc setBuffer:bDummy offset:0 atIndex:3];
        [enc setBytes:&ga2 length:sizeof(ga2) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((H_ALL + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)ctx.mtl_pipeline_raw("hm_hc_mix_streams")];
        [enc setBuffer:bUp offset:0 atIndex:0];
        [enc setBuffer:bHnorm offset:0 atIndex:1];
        [enc setBuffer:bMixed offset:0 atIndex:2];
        [enc setBytes:&hca length:sizeof(hca) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(H, M, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)ctx.mtl_pipeline_raw("hm_hc_inject_residual")];
        [enc setBuffer:bH offset:0 atIndex:0];
        [enc setBuffer:bBlkOut offset:0 atIndex:1];
        [enc setBuffer:bInjW offset:0 atIndex:2];
        [enc setBytes:&hca length:sizeof(hca) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(H, M, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        std::vector<float> mixed_got(M * H), h_after_got(M * H_ALL);
        const auto* mp = static_cast<const hm::bf16_t*>([bMixed contents]);
        const auto* hp = static_cast<const hm::bf16_t*>([bH contents]);
        for (size_t i = 0; i < mixed_got.size(); ++i) mixed_got[i] = hm::bf16_to_float(mp[i]);
        for (size_t i = 0; i < h_after_got.size(); ++i) h_after_got[i] = hm::bf16_to_float(hp[i]);
        CHECK_COS("4-stream HC mixed_input (M=4)", mixed_ref, mixed_got, 0.9999);
        CHECK_COS("4-stream HC inject_residual (M=4)", h_after_ref, h_after_got, 0.9999);
    }

    // 3B. Full Gated DeltaNet (conv1d + SiLU + recurrent delta M=4 + RMSNormGated sigmoid) at exact Qwen4 dims!
    {
        const uint32_t M = 4, CONV_DIM = 8192, Z_DIM = 4096, QKVZ_DIM = 12288;
        const uint32_t NK = 16, NV = 32, HD = 128;

        std::vector<hm::bf16_t> qkvz(M * QKVZ_DIM), conv_w(CONV_DIM * 4), conv_st(CONV_DIM * 3);
        std::vector<hm::bf16_t> ab(M * 64), A_log(NV), dt_bias(NV), norm_w(HD);
        std::vector<float> S_init(NV * HD * HD);

        for (auto& v : qkvz) v = hm::float_to_bf16_rne(nd(rng));
        for (auto& v : conv_w) v = hm::float_to_bf16_rne(nd(rng));
        for (auto& v : conv_st) v = hm::float_to_bf16_rne(nd(rng));
        for (auto& v : ab) v = hm::float_to_bf16_rne(nd(rng));
        for (auto& v : A_log) v = hm::float_to_bf16_rne(-1.0f + nd(rng));
        for (auto& v : dt_bias) v = hm::float_to_bf16_rne(0.5f + nd(rng));
        for (auto& v : norm_w) v = hm::float_to_bf16_rne(1.0f + nd(rng) * 0.2f);
        for (auto& v : S_init) v = nd(rng) * 0.1f;

        // Exact CPU reference
        std::vector<float> qkv_conv_ref(M * CONV_DIM);
        auto conv_st_ref = conv_st;
        for (uint32_t c = 0; c < CONV_DIM; ++c) {
            float s0 = hm::bf16_to_float(conv_st_ref[c * 3 + 0]);
            float s1 = hm::bf16_to_float(conv_st_ref[c * 3 + 1]);
            float s2 = hm::bf16_to_float(conv_st_ref[c * 3 + 2]);
            float w0 = hm::bf16_to_float(conv_w[c * 4 + 0]);
            float w1 = hm::bf16_to_float(conv_w[c * 4 + 1]);
            float w2 = hm::bf16_to_float(conv_w[c * 4 + 2]);
            float w3 = hm::bf16_to_float(conv_w[c * 4 + 3]);
            for (uint32_t t = 0; t < M; ++t) {
                float x = hm::bf16_to_float(qkvz[t * QKVZ_DIM + c]);
                float y = cpu_silu(w0 * s0 + w1 * s1 + w2 * s2 + w3 * x);
                qkv_conv_ref[t * CONV_DIM + c] = hm::bf16_to_float(hm::float_to_bf16_rne(y));
                s0 = s1; s1 = s2; s2 = x;
            }
        }

        std::vector<float> S_ref = S_init;
        std::vector<float> gdn_out_ref(M * Z_DIM);
        for (uint32_t hv = 0; hv < NV; ++hv) {
            uint32_t hk = hv / 2;
            float neg_exp_A = -std::exp(hm::bf16_to_float(A_log[hv]));
            float dtb = hm::bf16_to_float(dt_bias[hv]);
            float* sh = S_ref.data() + hv * HD * HD;

            for (uint32_t t = 0; t < M; ++t) {
                float qv[HD], kv[HD], vv[HD];
                float qsq = 0.0f, ksq = 0.0f;
                for (uint32_t i = 0; i < HD; ++i) {
                    qv[i] = qkv_conv_ref[t * CONV_DIM + hk * HD + i];
                    kv[i] = qkv_conv_ref[t * CONV_DIM + NK * HD + hk * HD + i];
                    vv[i] = qkv_conv_ref[t * CONV_DIM + 2 * NK * HD + hv * HD + i];
                    qsq += qv[i] * qv[i];
                    ksq += kv[i] * kv[i];
                }
                float qinv = 1.0f / std::sqrt(qsq + 1e-6f) / std::sqrt(float(HD));
                float kinv = 1.0f / std::sqrt(ksq + 1e-6f);
                for (uint32_t i = 0; i < HD; ++i) { qv[i] *= qinv; kv[i] *= kinv; }

                float g = neg_exp_A * cpu_softplus(hm::bf16_to_float(ab[t * 64 + hv]) + dtb);
                float decay = std::exp(g);
                float beta = cpu_sigmoid(hm::bf16_to_float(ab[t * 64 + NV + hv]));

                float kv_mem[HD]{};
                for (uint32_t k = 0; k < HD; ++k) {
                    for (uint32_t v = 0; v < HD; ++v) {
                        sh[k * HD + v] *= decay;
                        kv_mem[v] += sh[k * HD + v] * kv[k];
                    }
                }
                float delta[HD];
                for (uint32_t v = 0; v < HD; ++v) delta[v] = (vv[v] - kv_mem[v]) * beta;

                float core[HD]{};
                for (uint32_t k = 0; k < HD; ++k) {
                    for (uint32_t v = 0; v < HD; ++v) {
                        sh[k * HD + v] += kv[k] * delta[v];
                        core[v] += sh[k * HD + v] * qv[k];
                    }
                }
                // RMSNormGated (sigmoid)
                float csq = 0.0f;
                for (uint32_t v = 0; v < HD; ++v) {
                    core[v] = hm::bf16_to_float(hm::float_to_bf16_rne(core[v]));
                    csq += core[v] * core[v];
                }
                float inv_rms = 1.0f / std::sqrt(csq / float(HD) + 1e-6f);
                for (uint32_t v = 0; v < HD; ++v) {
                    float n_bf = hm::bf16_to_float(hm::float_to_bf16_rne(core[v] * inv_rms));
                    float wn = hm::bf16_to_float(hm::float_to_bf16_rne(hm::bf16_to_float(norm_w[v]) * n_bf));
                    float zv = hm::bf16_to_float(qkvz[t * QKVZ_DIM + CONV_DIM + hv * HD + v]);
                    gdn_out_ref[t * Z_DIM + hv * HD + v] = hm::bf16_to_float(hm::float_to_bf16_rne(wn * cpu_sigmoid(zv)));
                }
            }
        }

        // GPU execution
        id<MTLBuffer> bQkvz = make_buf(dev, qkvz.data(), qkvz.size() * 2);
        id<MTLBuffer> bCw = make_buf(dev, conv_w.data(), conv_w.size() * 2);
        id<MTLBuffer> bCst = make_buf(dev, conv_st.data(), conv_st.size() * 2);
        id<MTLBuffer> bQkvConv = make_buf(dev, nullptr, M * CONV_DIM * 2);
        id<MTLBuffer> bAB = make_buf(dev, ab.data(), ab.size() * 2);
        id<MTLBuffer> bAlog = make_buf(dev, A_log.data(), A_log.size() * 2);
        id<MTLBuffer> bDtb = make_buf(dev, dt_bias.data(), dt_bias.size() * 2);
        id<MTLBuffer> bS = make_buf(dev, S_init.data(), S_init.size() * 4);
        id<MTLBuffer> bCore = make_buf(dev, nullptr, M * Z_DIM * 2);
        id<MTLBuffer> bNw = make_buf(dev, norm_w.data(), norm_w.size() * 2);
        id<MTLBuffer> bOut = make_buf(dev, nullptr, M * Z_DIM * 2);

        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        GdnConvArgs ca{M, CONV_DIM, QKVZ_DIM, 4u};
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)ctx.mtl_pipeline_raw("hm_gdn_conv1d_silu")];
        [enc setBuffer:bQkvz offset:0 atIndex:0];
        [enc setBuffer:bCw offset:0 atIndex:1];
        [enc setBuffer:bCst offset:0 atIndex:2];
        [enc setBuffer:bQkvConv offset:0 atIndex:3];
        [enc setBytes:&ca length:sizeof(ca) atIndex:4];
        [enc dispatchThreads:MTLSizeMake(CONV_DIM, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        GdnStepArgs sa{M, NK, NV, HD, CONV_DIM, 64u, 1e-6f, 0u};
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)ctx.mtl_pipeline_raw("hm_gdn_delta_recurrent")];
        [enc setBuffer:bQkvConv offset:0 atIndex:0];
        [enc setBuffer:bAB offset:0 atIndex:1];
        [enc setBuffer:bAlog offset:0 atIndex:2];
        [enc setBuffer:bDtb offset:0 atIndex:3];
        [enc setBuffer:bS offset:0 atIndex:4];
        [enc setBuffer:bCore offset:0 atIndex:5];
        [enc setBytes:&sa length:sizeof(sa) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(4, NV, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        GdnNormGateArgs nga{M, NV, HD, QKVZ_DIM, CONV_DIM, 1e-6f, 0u, 0u};
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)ctx.mtl_pipeline_raw("hm_gdn_rmsnorm_gated")];
        [enc setBuffer:bCore offset:0 atIndex:0];
        [enc setBuffer:bQkvz offset:0 atIndex:1];
        [enc setBuffer:bNw offset:0 atIndex:2];
        [enc setBuffer:bOut offset:0 atIndex:3];
        [enc setBytes:&nga length:sizeof(nga) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(NV, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        std::vector<float> out_got(M * Z_DIM), S_got(S_init.size());
        const auto* op = static_cast<const hm::bf16_t*>([bOut contents]);
        for (size_t i = 0; i < out_got.size(); ++i) out_got[i] = hm::bf16_to_float(op[i]);
        std::memcpy(S_got.data(), [bS contents], S_got.size() * 4);

        CHECK_COS("GDN conv+delta+RMSNormGated(sig) (M=4)", gdn_out_ref, out_got, 0.99999);
        CHECK_COS("GDN final recurrent state S (32x128x128)", S_ref, S_got, 0.999999);
    }
}

// ============================================================================
// Test 3C: Engine 3 — Fused Hyper-Connection Projections (M=1,4,16,64; inject=true/false)
// ============================================================================
static void test_engine3_hc_fused(const hm::MetalContext& ctx) {
    std::printf("[M1 Test 3C] Engine 3 — Fused 4-Stream HC (down_inject_fused + up_mix_fused)\n");
    id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx.mtl_device_raw();
    id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)ctx.mtl_queue_raw();
    hm::KernelDispatcher kd(ctx);

    constexpr uint32_t H = 2048, HC = 4, LR = 256, H_ALL = H * HC;
    std::mt19937 rng(505);
    std::normal_distribution<float> nd(0.0f, 0.2f);

    // Pre-generate shared weight matrices at exact Qwen4 dimensions
    std::vector<hm::bf16_t> w_di_full((LR + HC) * H_ALL);
    std::vector<hm::bf16_t> w_up(H_ALL * LR);
    for (auto& v : w_di_full) v = hm::float_to_bf16_rne(nd(rng) * 0.05f);
    for (auto& v : w_up) v = hm::float_to_bf16_rne(nd(rng) * 0.1f);

    std::vector<float> w_di_f(w_di_full.size()), w_up_f(w_up.size());
    for (size_t i = 0; i < w_di_full.size(); ++i) w_di_f[i] = hm::bf16_to_float(w_di_full[i]);
    for (size_t i = 0; i < w_up.size(); ++i) w_up_f[i] = hm::bf16_to_float(w_up[i]);

    id<MTLBuffer> bWdi = make_buf(dev, w_di_full.data(), w_di_full.size() * 2);
    id<MTLBuffer> bWup = make_buf(dev, w_up.data(), w_up.size() * 2);

    hm::HmqTensorEntry e_up;
    e_up.name = "test.hc_up";
    e_up.dtype = hm::DType::BF16;
    e_up.shape = {int64_t(H_ALL), int64_t(LR)};
    hm::LoadedTensor lt_up;
    lt_up.entry = &e_up;
    lt_up.mtl_buffer_raw = (__bridge void*)bWup;
    lt_up.data_offset = 0;

    const uint32_t test_ms[] = {1u, 4u, 8u, 16u, 64u};
    for (uint32_t M : test_ms) {
        std::vector<hm::bf16_t> h_norm(size_t(M) * H_ALL);
        std::vector<float> h_norm_f(size_t(M) * H_ALL);
        for (size_t i = 0; i < h_norm.size(); ++i) {
            h_norm[i] = hm::float_to_bf16_rne(nd(rng));
            h_norm_f[i] = hm::bf16_to_float(h_norm[i]);
        }
        id<MTLBuffer> bHnorm = make_buf(dev, h_norm.data(), h_norm.size() * 2);

        for (bool has_inject : {true, false}) {
            const uint32_t N_di = LR + (has_inject ? HC : 0u);
            hm::HmqTensorEntry e_di;
            e_di.name = "test.hc_di";
            e_di.dtype = hm::DType::BF16;
            e_di.shape = {int64_t(N_di), int64_t(H_ALL)};
            hm::LoadedTensor lt_di;
            lt_di.entry = &e_di;
            lt_di.mtl_buffer_raw = (__bridge void*)bWdi;
            lt_di.data_offset = 0;

            // Exact CPU reference
            std::vector<float> down_act_ref(size_t(M) * LR);
            std::vector<float> inj_ref(size_t(M) * HC, 0.0f);
            std::vector<float> mixed_ref(size_t(M) * H, 0.0f);
            const float inv_hc = 1.0f / float(HC);

            for (uint32_t m = 0; m < M; ++m) {
                const float* hn_m = h_norm_f.data() + size_t(m) * H_ALL;
                for (uint32_t r = 0; r < LR; ++r) {
                    const float* w_r = w_di_f.data() + size_t(r) * H_ALL;
                    float acc = 0.0f;
                    for (uint32_t k = 0; k < H_ALL; ++k) acc += hn_m[k] * w_r[k];
                    down_act_ref[size_t(m) * LR + r] =
                        hm::bf16_to_float(hm::float_to_bf16_rne(cpu_silu(acc * inv_hc)));
                }
                if (has_inject) {
                    for (uint32_t s = 0; s < HC; ++s) {
                        const float* w_r = w_di_f.data() + size_t(LR + s) * H_ALL;
                        float acc = 0.0f;
                        for (uint32_t k = 0; k < H_ALL; ++k) acc += hn_m[k] * w_r[k];
                        inj_ref[size_t(m) * HC + s] = 2.0f * cpu_sigmoid(acc * inv_hc);
                    }
                }
                const float* da_m = down_act_ref.data() + size_t(m) * LR;
                for (uint32_t d = 0; d < H; ++d) {
                    float mix = 0.0f;
                    for (uint32_t s = 0; s < HC; ++s) {
                        const float* wu_r = w_up_f.data() + size_t(s * H + d) * LR;
                        float logit = 0.0f;
                        for (uint32_t k = 0; k < LR; ++k) logit += da_m[k] * wu_r[k];
                        mix += cpu_sigmoid(logit) * hn_m[s * H + d];
                    }
                    mixed_ref[size_t(m) * H + d] =
                        hm::bf16_to_float(hm::float_to_bf16_rne(mix * inv_hc));
                }
            }

            id<MTLBuffer> bDownAct = make_buf(dev, nullptr, size_t(M) * LR * 2);
            id<MTLBuffer> bInjW = has_inject ? make_buf(dev, nullptr, size_t(M) * HC * 4) : nil;
            id<MTLBuffer> bMixed = make_buf(dev, nullptr, size_t(M) * H * 2);

            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            kd.encode_hc_down_inject_fused(
                (__bridge void*)enc,
                (__bridge void*)bHnorm, 0,
                lt_di,
                (__bridge void*)bDownAct, 0,
                has_inject ? (__bridge void*)bInjW : nullptr, 0,
                M, has_inject, H, HC, LR
            );
            kd.encode_hc_up_mix_fused(
                (__bridge void*)enc,
                (__bridge void*)bDownAct, 0,
                lt_up,
                (__bridge void*)bHnorm, 0,
                (__bridge void*)bMixed, 0,
                M, H, HC, LR
            );
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if ([cb status] != MTLCommandBufferStatusCompleted) {
                std::fprintf(stderr, "Fused HC command buffer failed (M=%u, inj=%d)\n", M, int(has_inject));
                std::exit(1);
            }

            std::vector<float> da_got(size_t(M) * LR), mixed_got(size_t(M) * H);
            const auto* dap = static_cast<const hm::bf16_t*>([bDownAct contents]);
            const auto* mp = static_cast<const hm::bf16_t*>([bMixed contents]);
            for (size_t i = 0; i < da_got.size(); ++i) da_got[i] = hm::bf16_to_float(dap[i]);
            for (size_t i = 0; i < mixed_got.size(); ++i) mixed_got[i] = hm::bf16_to_float(mp[i]);

            char lbl[96];
            std::snprintf(lbl, sizeof(lbl), "HC down_act fused (M=%u, inj=%d)", M, int(has_inject));
            CHECK_COS(lbl, down_act_ref, da_got, 0.99999);
            if (has_inject) {
                std::vector<float> inj_got(size_t(M) * HC);
                std::memcpy(inj_got.data(), [bInjW contents], inj_got.size() * 4);
                std::snprintf(lbl, sizeof(lbl), "HC inject_w fused (M=%u, inj=1)", M);
                CHECK_COS(lbl, inj_ref, inj_got, 0.99999);
            }
            std::snprintf(lbl, sizeof(lbl), "HC up_mix fused (M=%u, inj=%d)", M, int(has_inject));
            CHECK_COS(lbl, mixed_ref, mixed_got, 0.99999);
        }
    }

    // 0-bit-diff parity check across M=1, M=4, M=8 (repeated token -> identical down_act, inject_w, mixed_out!)
    {
        std::vector<hm::bf16_t> hn0(H_ALL);
        for (auto& v : hn0) v = hm::float_to_bf16_rne(nd(rng));

        hm::HmqTensorEntry e_di;
        e_di.name = "test.hc_di_parity";
        e_di.dtype = hm::DType::BF16;
        e_di.shape = {int64_t(LR + HC), int64_t(H_ALL)};
        hm::LoadedTensor lt_di{&e_di, nullptr, nullptr, (__bridge void*)bWdi, 0, 0};

        std::vector<uint16_t> da1(LR), mix1(H);
        std::vector<uint32_t> inj1(HC);
        for (uint32_t M : {1u, 4u, 8u}) {
            std::vector<hm::bf16_t> hn_rep(size_t(M) * H_ALL);
            for (uint32_t m = 0; m < M; ++m) {
                std::memcpy(hn_rep.data() + size_t(m) * H_ALL, hn0.data(), H_ALL * 2u);
            }
            id<MTLBuffer> bHnorm = make_buf(dev, hn_rep.data(), hn_rep.size() * 2u);
            id<MTLBuffer> bDownAct = make_buf(dev, nullptr, size_t(M) * LR * 2u);
            id<MTLBuffer> bInjW = make_buf(dev, nullptr, size_t(M) * HC * 4u);
            id<MTLBuffer> bMixed = make_buf(dev, nullptr, size_t(M) * H * 2u);

            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            kd.encode_hc_down_inject_fused((__bridge void*)enc, (__bridge void*)bHnorm, 0, lt_di,
                                           (__bridge void*)bDownAct, 0, (__bridge void*)bInjW, 0,
                                           M, true, H, HC, LR);
            kd.encode_hc_up_mix_fused((__bridge void*)enc, (__bridge void*)bDownAct, 0, lt_up,
                                      (__bridge void*)bHnorm, 0, (__bridge void*)bMixed, 0,
                                      M, H, HC, LR);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];

            const auto* dap = static_cast<const uint16_t*>([bDownAct contents]);
            const auto* iwp = static_cast<const uint32_t*>([bInjW contents]);
            const auto* mp  = static_cast<const uint16_t*>([bMixed contents]);
            if (M == 1u) {
                std::memcpy(da1.data(), dap, LR * 2u);
                std::memcpy(inj1.data(), iwp, HC * 4u);
                std::memcpy(mix1.data(), mp, H * 2u);
            } else {
                size_t diffs = 0;
                for (uint32_t m = 0; m < M; ++m) {
                    for (uint32_t i = 0; i < LR; ++i) if (dap[size_t(m) * LR + i] != da1[i]) ++diffs;
                    for (uint32_t i = 0; i < HC; ++i) if (iwp[size_t(m) * HC + i] != inj1[i]) ++diffs;
                    for (uint32_t i = 0; i < H; ++i)  if (mp[size_t(m) * H + i] != mix1[i]) ++diffs;
                }
                char lbl[96];
                std::snprintf(lbl, sizeof(lbl), "HC fused M=1 vs M=%u bit-exact parity", M);
                std::printf("  %-44s bit_diffs=%zu\n", lbl, diffs);
                if (diffs != 0) {
                    std::fprintf(stderr, "FAILED %s: expected 0 bit diffs, got %zu\n", lbl, diffs);
                    std::exit(1);
                }
            }
        }
    }

    // Affine8 split-K HC down_inject & 4-stream MLP up_mix verification (M=1, 4, 8, 12)
    {
        hm::HmqTensorEntry e_di;
        e_di.name = "test.hc_di_a8";
        e_di.dtype = hm::DType::BF16;
        e_di.shape = {int64_t(LR + HC), int64_t(H_ALL)};
        hm::LoadedTensor lt_di{&e_di, nullptr, nullptr, (__bridge void*)bWdi, 0, 0};

        id<MTLBuffer> bDiQ = make_buf(dev, nullptr, size_t(LR + HC) * H_ALL);
        id<MTLBuffer> bDiSb = make_buf(dev, nullptr, size_t(LR + HC) * (H_ALL / 64u) * 4u);
        id<MTLBuffer> bUpQ = make_buf(dev, nullptr, size_t(H_ALL) * LR);
        id<MTLBuffer> bUpSb = make_buf(dev, nullptr, size_t(H_ALL) * (LR / 64u) * 4u);
        hm::QuantizedAffine8Matrix di_a8{(__bridge void*)bDiQ, (__bridge void*)bDiSb, 0, 0, LR + HC, H_ALL};
        hm::QuantizedAffine8Matrix up_a8{(__bridge void*)bUpQ, (__bridge void*)bUpSb, 0, 0, H_ALL, LR};

        {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            kd.encode_quantize_bf16_to_affine8((__bridge void*)enc, lt_di, di_a8);
            kd.encode_quantize_bf16_to_affine8((__bridge void*)enc, lt_up, up_a8);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }

        for (uint32_t M : {1u, 4u, 8u, 12u}) {
            std::vector<hm::bf16_t> hn(size_t(M) * H_ALL);
            for (auto& v : hn) v = hm::float_to_bf16_rne(nd(rng));
            id<MTLBuffer> bHnorm = make_buf(dev, hn.data(), hn.size() * 2u);
            id<MTLBuffer> bDaRef = make_buf(dev, nullptr, size_t(M) * LR * 2u);
            id<MTLBuffer> bIwRef = make_buf(dev, nullptr, size_t(M) * HC * 4u);
            id<MTLBuffer> bMxRef = make_buf(dev, nullptr, size_t(M) * H * 2u);
            id<MTLBuffer> bDaA8  = make_buf(dev, nullptr, size_t(M) * LR * 2u);
            id<MTLBuffer> bIwA8  = make_buf(dev, nullptr, size_t(M) * HC * 4u);
            id<MTLBuffer> bMxA8  = make_buf(dev, nullptr, size_t(M) * H * 2u);

            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            kd.encode_hc_down_inject_fused((__bridge void*)enc, (__bridge void*)bHnorm, 0, lt_di,
                                           (__bridge void*)bDaRef, 0, (__bridge void*)bIwRef, 0,
                                           M, true, H, HC, LR);
            kd.encode_hc_up_mix_fused((__bridge void*)enc, (__bridge void*)bDaRef, 0, lt_up,
                                      (__bridge void*)bHnorm, 0, (__bridge void*)bMxRef, 0,
                                      M, H, HC, LR);
            kd.encode_hc_down_inject_fused_a8((__bridge void*)enc, (__bridge void*)bHnorm, 0, di_a8,
                                              (__bridge void*)bDaA8, 0, (__bridge void*)bIwA8, 0,
                                              M, true, H, HC, LR);
            kd.encode_hc_up_mix_fused_a8((__bridge void*)enc, (__bridge void*)bDaA8, 0, up_a8,
                                         (__bridge void*)bHnorm, 0, (__bridge void*)bMxA8, 0,
                                         M, H, HC, LR);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if ([cb status] != MTLCommandBufferStatusCompleted) {
                std::fprintf(stderr, "HC A8 split-K command buffer failed (M=%u)\n", M);
                std::exit(1);
            }

            std::vector<float> da_r(size_t(M) * LR), da_a(size_t(M) * LR);
            std::vector<float> iw_r(size_t(M) * HC), iw_a(size_t(M) * HC);
            std::vector<float> mx_r(size_t(M) * H),  mx_a(size_t(M) * H);
            const auto* pr = static_cast<const hm::bf16_t*>([bDaRef contents]);
            const auto* pa = static_cast<const hm::bf16_t*>([bDaA8 contents]);
            for (size_t i = 0; i < da_r.size(); ++i) { da_r[i] = hm::bf16_to_float(pr[i]); da_a[i] = hm::bf16_to_float(pa[i]); }
            std::memcpy(iw_r.data(), [bIwRef contents], iw_r.size() * 4u);
            std::memcpy(iw_a.data(), [bIwA8 contents], iw_a.size() * 4u);
            const auto* mr = static_cast<const hm::bf16_t*>([bMxRef contents]);
            const auto* ma = static_cast<const hm::bf16_t*>([bMxA8 contents]);
            for (size_t i = 0; i < mx_r.size(); ++i) { mx_r[i] = hm::bf16_to_float(mr[i]); mx_a[i] = hm::bf16_to_float(ma[i]); }

            char lbl[96];
            std::snprintf(lbl, sizeof(lbl), "HC A8 split-K down_act vs BF16 (M=%u)", M);
            CHECK_COS(lbl, da_r, da_a, 0.9999);
            std::snprintf(lbl, sizeof(lbl), "HC A8 split-K inject_w vs BF16 (M=%u)", M);
            CHECK_COS(lbl, iw_r, iw_a, 0.9999);
            std::snprintf(lbl, sizeof(lbl), "HC A8 4-stream up_mix vs BF16 (M=%u)", M);
            CHECK_COS(lbl, mx_r, mx_a, 0.9999);
        }
    }

    // Non-multiple-of-256 k_vec tail & scalar K fallback verification (M=1, 4, 8)
    {
        struct HcEdge { uint32_t h, hc, lr; const char* tag; };
        const HcEdge edges[] = {
            {300u, 4u, 64u, "kvec150_tail"}, // K=1200 -> k_vec=150 (loop + tail), up K=64 (k_vec=8 < 32)
            {35u,  4u, 36u, "scalar_K140"},  // K=140 (K&7 != 0 scalar), up K=36 (scalar)
        };
        for (const auto& ed : edges) {
            const uint32_t eh = ed.h, ehc = ed.hc, elr = ed.lr, ek = eh * ehc, en = elr + ehc;
            std::vector<hm::bf16_t> wdi_e(size_t(en) * ek), wup_e(size_t(ek) * elr);
            for (auto& v : wdi_e) v = hm::float_to_bf16_rne(nd(rng) * 0.1f);
            for (auto& v : wup_e) v = hm::float_to_bf16_rne(nd(rng) * 0.1f);
            id<MTLBuffer> bWdiE = make_buf(dev, wdi_e.data(), wdi_e.size() * 2u);
            id<MTLBuffer> bWupE = make_buf(dev, wup_e.data(), wup_e.size() * 2u);

            hm::HmqTensorEntry ed_di, ed_up;
            ed_di.name = "test.hc_di_edge"; ed_di.dtype = hm::DType::BF16; ed_di.shape = {int64_t(en), int64_t(ek)};
            ed_up.name = "test.hc_up_edge"; ed_up.dtype = hm::DType::BF16; ed_up.shape = {int64_t(ek), int64_t(elr)};
            hm::LoadedTensor lt_di_e{&ed_di, nullptr, nullptr, (__bridge void*)bWdiE, 0, 0};
            hm::LoadedTensor lt_up_e{&ed_up, nullptr, nullptr, (__bridge void*)bWupE, 0, 0};

            for (uint32_t M : {1u, 4u, 8u}) {
                std::vector<hm::bf16_t> hn_e(size_t(M) * ek);
                for (auto& v : hn_e) v = hm::float_to_bf16_rne(nd(rng));
                std::vector<float> da_ref(size_t(M) * elr), mix_ref(size_t(M) * eh);
                const float inv_hc = 1.0f / float(ehc);
                for (uint32_t m = 0; m < M; ++m) {
                    for (uint32_t r = 0; r < elr; ++r) {
                        float acc = 0.0f;
                        for (uint32_t k = 0; k < ek; ++k) acc += hm::bf16_to_float(hn_e[size_t(m) * ek + k]) * hm::bf16_to_float(wdi_e[size_t(r) * ek + k]);
                        da_ref[size_t(m) * elr + r] = hm::bf16_to_float(hm::float_to_bf16_rne(cpu_silu(acc * inv_hc)));
                    }
                    for (uint32_t d = 0; d < eh; ++d) {
                        float mix = 0.0f;
                        for (uint32_t s = 0; s < ehc; ++s) {
                            float logit = 0.0f;
                            for (uint32_t k = 0; k < elr; ++k) logit += da_ref[size_t(m) * elr + k] * hm::bf16_to_float(wup_e[size_t(s * eh + d) * elr + k]);
                            mix += cpu_sigmoid(logit) * hm::bf16_to_float(hn_e[size_t(m) * ek + s * eh + d]);
                        }
                        mix_ref[size_t(m) * eh + d] = hm::bf16_to_float(hm::float_to_bf16_rne(mix * inv_hc));
                    }
                }
                id<MTLBuffer> bHnE = make_buf(dev, hn_e.data(), hn_e.size() * 2u);
                id<MTLBuffer> bDaE = make_buf(dev, nullptr, size_t(M) * elr * 2u);
                id<MTLBuffer> bIwE = make_buf(dev, nullptr, size_t(M) * ehc * 4u);
                id<MTLBuffer> bMxE = make_buf(dev, nullptr, size_t(M) * eh * 2u);

                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                kd.encode_hc_down_inject_fused((__bridge void*)enc, (__bridge void*)bHnE, 0, lt_di_e,
                                               (__bridge void*)bDaE, 0, (__bridge void*)bIwE, 0,
                                               M, true, eh, ehc, elr);
                kd.encode_hc_up_mix_fused((__bridge void*)enc, (__bridge void*)bDaE, 0, lt_up_e,
                                          (__bridge void*)bHnE, 0, (__bridge void*)bMxE, 0,
                                          M, eh, ehc, elr);
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];

                std::vector<float> mix_got(size_t(M) * eh);
                const auto* mp = static_cast<const hm::bf16_t*>([bMxE contents]);
                for (size_t i = 0; i < mix_got.size(); ++i) mix_got[i] = hm::bf16_to_float(mp[i]);
                char lbl[96];
                std::snprintf(lbl, sizeof(lbl), "HC edge [%s] up_mix (M=%u)", ed.tag, M);
                CHECK_COS(lbl, mix_ref, mix_got, 0.9999);
            }
        }
    }
}

// ============================================================================
// Test 3D: Engine 3 — Chunked WY-Transform GDN Prefill vs Sequential (M=32,64,130,512)
// ============================================================================
static void test_engine3_gdn_wy_prefill(const hm::MetalContext& ctx) {
    std::printf("[M1 Test 3D] Engine 3 — Chunked WY-Transform GDN Prefill vs Sequential\n");
    id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx.mtl_device_raw();
    id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)ctx.mtl_queue_raw();
    hm::KernelDispatcher kd(ctx);

    constexpr uint32_t CONV_DIM = 8192, Z_DIM = 4096, QKVZ_DIM = 12288;
    constexpr uint32_t NK = 16, NV = 32, HD = 128;
    std::mt19937 rng(606);
    std::normal_distribution<float> nd(0.0f, 0.2f);

    const uint32_t test_ms[] = {32u, 64u, 130u, 512u};
    for (uint32_t M : test_ms) {
        std::vector<hm::bf16_t> qkv_conv(size_t(M) * CONV_DIM), ab(size_t(M) * 64u);
        std::vector<hm::bf16_t> A_log(NV), dt_bias(NV);
        std::vector<float> S_init(size_t(NV) * HD * HD);

        for (auto& v : qkv_conv) v = hm::float_to_bf16_rne(nd(rng));
        for (auto& v : ab) v = hm::float_to_bf16_rne(nd(rng) * 1.5f);
        for (uint32_t hv = 0; hv < NV; ++hv) {
            // Span a realistic range of decay rates across heads
            A_log[hv] = hm::float_to_bf16_rne(-2.5f + 0.1f * float(hv) + nd(rng) * 0.2f);
            dt_bias[hv] = hm::float_to_bf16_rne(0.2f + nd(rng));
        }
        for (auto& v : S_init) v = nd(rng) * 0.1f;

        id<MTLBuffer> bQkv = make_buf(dev, qkv_conv.data(), qkv_conv.size() * 2);
        id<MTLBuffer> bAB = make_buf(dev, ab.data(), ab.size() * 2);
        id<MTLBuffer> bAlog = make_buf(dev, A_log.data(), A_log.size() * 2);
        id<MTLBuffer> bDtb = make_buf(dev, dt_bias.data(), dt_bias.size() * 2);
        id<MTLBuffer> bS_seq = make_buf(dev, S_init.data(), S_init.size() * 4);
        id<MTLBuffer> bS_wy = make_buf(dev, S_init.data(), S_init.size() * 4);
        id<MTLBuffer> bCore_seq = make_buf(dev, nullptr, size_t(M) * Z_DIM * 2);
        id<MTLBuffer> bCore_wy = make_buf(dev, nullptr, size_t(M) * Z_DIM * 2);

        hm::HmqTensorEntry e_alog, e_dtb;
        e_alog.name = "test.A_log"; e_alog.dtype = hm::DType::BF16; e_alog.shape = {NV};
        e_dtb.name = "test.dt_bias"; e_dtb.dtype = hm::DType::BF16; e_dtb.shape = {NV};
        hm::LoadedTensor lt_alog{&e_alog, nullptr, nullptr, (__bridge void*)bAlog, 0, 0};
        hm::LoadedTensor lt_dtb{&e_dtb, nullptr, nullptr, (__bridge void*)bDtb, 0, 0};

        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        // 1) Sequential GPU reference (hm_gdn_delta_recurrent)
        GdnStepArgs sa{M, NK, NV, HD, CONV_DIM, 64u, 1e-6f, 0u};
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)ctx.mtl_pipeline_raw("hm_gdn_delta_recurrent")];
        [enc setBuffer:bQkv offset:0 atIndex:0];
        [enc setBuffer:bAB offset:0 atIndex:1];
        [enc setBuffer:bAlog offset:0 atIndex:2];
        [enc setBuffer:bDtb offset:0 atIndex:3];
        [enc setBuffer:bS_seq offset:0 atIndex:4];
        [enc setBuffer:bCore_seq offset:0 atIndex:5];
        [enc setBytes:&sa length:sizeof(sa) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(4, NV, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        // 2) Chunked WY-Transform prefill (hm_gdn_delta_wy_prefill via KernelDispatcher)
        kd.encode_gdn_delta_wy_prefill(
            (__bridge void*)enc,
            (__bridge void*)bQkv, 0,
            (__bridge void*)bAB, 0,
            lt_alog, lt_dtb,
            (__bridge void*)bS_wy, 0,
            (__bridge void*)bCore_wy, 0,
            M, 1e-6f, NK, NV, HD, CONV_DIM, 64u
        );

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if ([cb status] != MTLCommandBufferStatusCompleted) {
            std::fprintf(stderr, "GDN WY prefill command buffer failed (M=%u)\n", M);
            std::exit(1);
        }

        std::vector<float> core_seq(size_t(M) * Z_DIM), core_wy(size_t(M) * Z_DIM);
        std::vector<float> S_seq(S_init.size()), S_wy(S_init.size());
        const auto* p_seq = static_cast<const hm::bf16_t*>([bCore_seq contents]);
        const auto* p_wy = static_cast<const hm::bf16_t*>([bCore_wy contents]);
        for (size_t i = 0; i < core_seq.size(); ++i) {
            core_seq[i] = hm::bf16_to_float(p_seq[i]);
            core_wy[i] = hm::bf16_to_float(p_wy[i]);
        }
        std::memcpy(S_seq.data(), [bS_seq contents], S_seq.size() * 4);
        std::memcpy(S_wy.data(), [bS_wy contents], S_wy.size() * 4);

        char lbl[96];
        std::snprintf(lbl, sizeof(lbl), "GDN WY vs seq core_out (M=%u)", M);
        CHECK_COS(lbl, core_seq, core_wy, 0.99999);
        std::snprintf(lbl, sizeof(lbl), "GDN WY vs seq final S (M=%u)", M);
        CHECK_COS(lbl, S_seq, S_wy, 0.99999);

        // Also cross-check against exact CPU FP32 recurrence for M = 32 and M = 130 (tail chunk)
        if (M == 32u || M == 130u) {
            std::vector<float> S_cpu = S_init;
            std::vector<float> core_cpu(size_t(M) * Z_DIM);
            for (uint32_t hv = 0; hv < NV; ++hv) {
                const uint32_t hk = hv / 2u;
                const float neg_exp_A = -std::exp(hm::bf16_to_float(A_log[hv]));
                const float dtb = hm::bf16_to_float(dt_bias[hv]);
                float* sh = S_cpu.data() + size_t(hv) * HD * HD;
                for (uint32_t t = 0; t < M; ++t) {
                    float qv[HD], kv[HD], vv[HD];
                    float qsq = 0.0f, ksq = 0.0f;
                    for (uint32_t i = 0; i < HD; ++i) {
                        qv[i] = hm::bf16_to_float(qkv_conv[size_t(t) * CONV_DIM + hk * HD + i]);
                        kv[i] = hm::bf16_to_float(qkv_conv[size_t(t) * CONV_DIM + NK * HD + hk * HD + i]);
                        vv[i] = hm::bf16_to_float(qkv_conv[size_t(t) * CONV_DIM + 2u * NK * HD + hv * HD + i]);
                        qsq += qv[i] * qv[i];
                        ksq += kv[i] * kv[i];
                    }
                    const float qinv = 1.0f / std::sqrt(qsq + 1e-6f) / std::sqrt(float(HD));
                    const float kinv = 1.0f / std::sqrt(ksq + 1e-6f);
                    for (uint32_t i = 0; i < HD; ++i) { qv[i] *= qinv; kv[i] *= kinv; }
                    const float g = neg_exp_A * cpu_softplus(hm::bf16_to_float(ab[size_t(t) * 64u + hv]) + dtb);
                    const float decay = std::exp(g);
                    const float beta = cpu_sigmoid(hm::bf16_to_float(ab[size_t(t) * 64u + NV + hv]));

                    float kv_mem[HD]{};
                    for (uint32_t k = 0; k < HD; ++k) {
                        for (uint32_t v = 0; v < HD; ++v) {
                            sh[k * HD + v] *= decay;
                            kv_mem[v] += sh[k * HD + v] * kv[k];
                        }
                    }
                    float delta[HD];
                    for (uint32_t v = 0; v < HD; ++v) delta[v] = (vv[v] - kv_mem[v]) * beta;

                    float core[HD]{};
                    for (uint32_t k = 0; k < HD; ++k) {
                        for (uint32_t v = 0; v < HD; ++v) {
                            sh[k * HD + v] += kv[k] * delta[v];
                            core[v] += sh[k * HD + v] * qv[k];
                        }
                    }
                    for (uint32_t v = 0; v < HD; ++v) {
                        core_cpu[size_t(t) * Z_DIM + hv * HD + v] =
                            hm::bf16_to_float(hm::float_to_bf16_rne(core[v]));
                    }
                }
            }
            std::snprintf(lbl, sizeof(lbl), "GDN WY vs CPU ref core_out (M=%u)", M);
            CHECK_COS(lbl, core_cpu, core_wy, 0.99999);
            std::snprintf(lbl, sizeof(lbl), "GDN WY vs CPU ref final S (M=%u)", M);
            CHECK_COS(lbl, S_cpu, S_wy, 0.99999);
        }
    }

    // End-to-end encode_gdn_core auto-dispatch check at M = 64 (conv1d + WY + RMSNormGated)
    {
        const uint32_t M = 64u;
        std::vector<hm::bf16_t> qkvz(size_t(M) * QKVZ_DIM), conv_w(CONV_DIM * 4u), conv_st(CONV_DIM * 3u);
        std::vector<hm::bf16_t> ab(size_t(M) * 64u), A_log(NV), dt_bias(NV), norm_w(HD);
        std::vector<float> S_init(size_t(NV) * HD * HD);
        for (auto& v : qkvz) v = hm::float_to_bf16_rne(nd(rng));
        for (auto& v : conv_w) v = hm::float_to_bf16_rne(nd(rng));
        for (auto& v : conv_st) v = hm::float_to_bf16_rne(nd(rng));
        for (auto& v : ab) v = hm::float_to_bf16_rne(nd(rng));
        for (auto& v : A_log) v = hm::float_to_bf16_rne(-1.0f + nd(rng));
        for (auto& v : dt_bias) v = hm::float_to_bf16_rne(0.5f + nd(rng));
        for (auto& v : norm_w) v = hm::float_to_bf16_rne(1.0f + nd(rng) * 0.2f);
        for (auto& v : S_init) v = nd(rng) * 0.1f;

        id<MTLBuffer> bQkvz = make_buf(dev, qkvz.data(), qkvz.size() * 2);
        id<MTLBuffer> bCw = make_buf(dev, conv_w.data(), conv_w.size() * 2);
        id<MTLBuffer> bCst_seq = make_buf(dev, conv_st.data(), conv_st.size() * 2);
        id<MTLBuffer> bCst_wy = make_buf(dev, conv_st.data(), conv_st.size() * 2);
        id<MTLBuffer> bQkvC_seq = make_buf(dev, nullptr, size_t(M) * CONV_DIM * 2);
        id<MTLBuffer> bQkvC_wy = make_buf(dev, nullptr, size_t(M) * CONV_DIM * 2);
        id<MTLBuffer> bAB = make_buf(dev, ab.data(), ab.size() * 2);
        id<MTLBuffer> bAlog = make_buf(dev, A_log.data(), A_log.size() * 2);
        id<MTLBuffer> bDtb = make_buf(dev, dt_bias.data(), dt_bias.size() * 2);
        id<MTLBuffer> bS_seq = make_buf(dev, S_init.data(), S_init.size() * 4);
        id<MTLBuffer> bS_wy = make_buf(dev, S_init.data(), S_init.size() * 4);
        id<MTLBuffer> bCore_seq = make_buf(dev, nullptr, size_t(M) * Z_DIM * 2);
        id<MTLBuffer> bCore_wy = make_buf(dev, nullptr, size_t(M) * Z_DIM * 2);
        id<MTLBuffer> bNw = make_buf(dev, norm_w.data(), norm_w.size() * 2);
        id<MTLBuffer> bOut_seq = make_buf(dev, nullptr, size_t(M) * Z_DIM * 2);
        id<MTLBuffer> bOut_wy = make_buf(dev, nullptr, size_t(M) * Z_DIM * 2);

        hm::HmqTensorEntry e_cw, e_alog, e_dtb, e_nw;
        e_cw.dtype = hm::DType::BF16; e_alog.dtype = hm::DType::BF16;
        e_dtb.dtype = hm::DType::BF16; e_nw.dtype = hm::DType::BF16;
        hm::LoadedTensor lt_cw{&e_cw, nullptr, nullptr, (__bridge void*)bCw, 0, 0};
        hm::LoadedTensor lt_alog{&e_alog, nullptr, nullptr, (__bridge void*)bAlog, 0, 0};
        hm::LoadedTensor lt_dtb{&e_dtb, nullptr, nullptr, (__bridge void*)bDtb, 0, 0};
        hm::LoadedTensor lt_nw{&e_nw, nullptr, nullptr, (__bridge void*)bNw, 0, 0};

        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        // Reference sequential path
        GdnConvArgs ca{M, CONV_DIM, QKVZ_DIM, 4u};
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)ctx.mtl_pipeline_raw("hm_gdn_conv1d_silu")];
        [enc setBuffer:bQkvz offset:0 atIndex:0];
        [enc setBuffer:bCw offset:0 atIndex:1];
        [enc setBuffer:bCst_seq offset:0 atIndex:2];
        [enc setBuffer:bQkvC_seq offset:0 atIndex:3];
        [enc setBytes:&ca length:sizeof(ca) atIndex:4];
        [enc dispatchThreads:MTLSizeMake(CONV_DIM, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        GdnStepArgs sa{M, NK, NV, HD, CONV_DIM, 64u, 1e-6f, 0u};
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)ctx.mtl_pipeline_raw("hm_gdn_delta_recurrent")];
        [enc setBuffer:bQkvC_seq offset:0 atIndex:0];
        [enc setBuffer:bAB offset:0 atIndex:1];
        [enc setBuffer:bAlog offset:0 atIndex:2];
        [enc setBuffer:bDtb offset:0 atIndex:3];
        [enc setBuffer:bS_seq offset:0 atIndex:4];
        [enc setBuffer:bCore_seq offset:0 atIndex:5];
        [enc setBytes:&sa length:sizeof(sa) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(4, NV, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        GdnNormGateArgs nga{M, NV, HD, QKVZ_DIM, CONV_DIM, 1e-6f, 0u, 0u};
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)ctx.mtl_pipeline_raw("hm_gdn_rmsnorm_gated")];
        [enc setBuffer:bCore_seq offset:0 atIndex:0];
        [enc setBuffer:bQkvz offset:0 atIndex:1];
        [enc setBuffer:bNw offset:0 atIndex:2];
        [enc setBuffer:bOut_seq offset:0 atIndex:3];
        [enc setBytes:&nga length:sizeof(nga) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(NV, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        // Dispatcher auto-WY path (M = 64 >= 32)
        kd.encode_gdn_core(
            (__bridge void*)enc,
            (__bridge void*)bQkvz, 0,
            (__bridge void*)bAB, 0,
            lt_cw, lt_alog, lt_dtb, lt_nw,
            (__bridge void*)bCst_wy, 0,
            (__bridge void*)bS_wy, 0,
            (__bridge void*)bQkvC_wy, 0,
            (__bridge void*)bCore_wy, 0,
            (__bridge void*)bOut_wy, 0,
            M, 1e-6f
        );

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if ([cb status] != MTLCommandBufferStatusCompleted) {
            std::fprintf(stderr, "encode_gdn_core M=64 command buffer failed!\n");
            std::exit(1);
        }

        std::vector<float> y_seq(size_t(M) * Z_DIM), y_wy(size_t(M) * Z_DIM);
        std::vector<float> S_seq(S_init.size()), S_wy(S_init.size());
        const auto* ys = static_cast<const hm::bf16_t*>([bOut_seq contents]);
        const auto* yw = static_cast<const hm::bf16_t*>([bOut_wy contents]);
        for (size_t i = 0; i < y_seq.size(); ++i) {
            y_seq[i] = hm::bf16_to_float(ys[i]);
            y_wy[i] = hm::bf16_to_float(yw[i]);
        }
        std::memcpy(S_seq.data(), [bS_seq contents], S_seq.size() * 4);
        std::memcpy(S_wy.data(), [bS_wy contents], S_wy.size() * 4);
        CHECK_COS("encode_gdn_core auto-WY y_out (M=64)", y_seq, y_wy, 0.99999);
        CHECK_COS("encode_gdn_core auto-WY final S (M=64)", S_seq, S_wy, 0.99999);

        // Confirm encode_gdn_core actually executed WY (0-bit diff vs direct encode_gdn_delta_wy_prefill!)
        id<MTLBuffer> bS_wy2 = make_buf(dev, S_init.data(), S_init.size() * 4);
        id<MTLBuffer> bCore_wy2 = make_buf(dev, nullptr, size_t(M) * Z_DIM * 2);
        {
            id<MTLCommandBuffer> cb2 = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc2 = [cb2 computeCommandEncoder];
            kd.encode_gdn_delta_wy_prefill(
                (__bridge void*)enc2,
                (__bridge void*)bQkvC_wy, 0,
                (__bridge void*)bAB, 0,
                lt_alog, lt_dtb,
                (__bridge void*)bS_wy2, 0,
                (__bridge void*)bCore_wy2, 0,
                M, 1e-6f);
            [enc2 endEncoding];
            [cb2 commit];
            [cb2 waitUntilCompleted];
        }
        size_t wy_bit_diffs = 0;
        const auto* c1 = static_cast<const uint16_t*>([bCore_wy contents]);
        const auto* c2 = static_cast<const uint16_t*>([bCore_wy2 contents]);
        for (size_t i = 0; i < size_t(M) * Z_DIM; ++i) {
            if (c1[i] != c2[i]) ++wy_bit_diffs;
        }
        std::printf("  %-44s bit_diffs=%zu\n", "encode_gdn_core == explicit WY (M=64)", wy_bit_diffs);
        if (wy_bit_diffs != 0) {
            std::fprintf(stderr, "FAILED: encode_gdn_core M=64 did NOT execute hm_gdn_delta_wy_prefill (%zu diffs)!\n",
                         wy_bit_diffs);
            std::exit(1);
        }
    }

    // Extreme Real-Qwen4 Stress Test (M = 64, 130, 512):
    // Catches fast-decay G_cum cancellation (A_log up to +5.47, dt_bias up to +5.78, mixed extreme/mild g
    // within a 32-token chunk), ultra-slow-decay correlated-key drift over 16 chunks (A_log down to -5.34,
    // dt_bias down to -10.5), extreme q/k/v outlier channels up to +/-50.0, and decay=0/1 & beta=0/1 edges!
    {
        std::printf("[M1 Test 3D-Stress] Extreme Real-Qwen4 WY-GDN Precision Stress (4 Head Regimes)\n");
        std::mt19937 srng(9001);
        std::normal_distribution<float> snd(0.0f, 1.0f);

        // Head-specific correlated key directions for Regime 1 (hk = 4..7)
        std::vector<float> corr_dir(size_t(NK) * HD, 0.0f);
        for (uint32_t hk = 0; hk < NK; ++hk) {
            for (uint32_t d = 0; d < HD; ++d) {
                corr_dir[size_t(hk) * HD + d] = snd(srng) * 0.5f + ((d % 19u == hk % 19u) ? 25.0f : 0.0f);
            }
        }

        const uint32_t stress_ms[] = {64u, 130u, 512u};
        for (uint32_t M : stress_ms) {
            std::vector<hm::bf16_t> qkv_conv(size_t(M) * CONV_DIM), ab(size_t(M) * 64u);
            std::vector<hm::bf16_t> A_log(NV), dt_bias(NV);
            std::vector<float> S_init(size_t(NV) * HD * HD);

            // Configure the 4 real-Qwen4 head regimes across hv = 0..31
            for (uint32_t hv = 0; hv < NV; ++hv) {
                float al = 0.0f, db = 0.0f;
                if (hv < 8u) {
                    // Regime 0: Extreme fast-decay Qwen4 heads (exp(A_log) up to ~237, dt_bias up to 5.7)
                    al = std::min(5.47f, 2.0f + 0.5f * float(hv));
                    db = 1.5f + 0.6f * float(hv);
                } else if (hv < 16u) {
                    // Regime 1: Ultra-slow decay + correlated keys (tests 16-chunk FP32 accumulation)
                    al = -5.34f + 0.5f * float(hv - 8u);
                    db = -10.5f + 1.2f * float(hv - 8u);
                } else if (hv < 24u) {
                    // Regime 2: Extreme outlier q/k/v channels up to +/-50.0 + large S_init
                    al = -1.5f + 0.5f * float(hv - 16u);
                    db = -1.0f + 0.5f * float(hv - 16u);
                } else if (hv < 26u) {
                    // Regime 3a: Saturated decay=0 / decay=1 alternation within chunks
                    al = 4.0f;
                    db = 5.0f;
                } else if (hv == 26u) {
                    // Regime 3b: beta ~= 0 (pure decay & inter-chunk S_init read)
                    al = -3.0f;
                    db = -2.0f;
                } else if (hv == 27u) {
                    // Regime 3c: beta == 1 (exact overwrite)
                    al = 0.5f;
                    db = 0.5f;
                } else {
                    // Regime 3d: Heavy-tailed Qwen4 mix (high A_log/dt_bias + +/-50 outliers)
                    al = 3.0f + 0.6f * float(hv - 28u);
                    db = 2.0f + 1.0f * float(hv - 28u);
                }
                A_log[hv] = hm::float_to_bf16_rne(al);
                dt_bias[hv] = hm::float_to_bf16_rne(db);

                const float s_scale = (hv >= 16u && hv < 24u) ? 2.5f : 0.4f;
                for (uint32_t i = 0; i < HD * HD; ++i) {
                    S_init[size_t(hv) * HD * HD + i] = snd(srng) * s_scale;
                }
            }

            // Populate Q, K, V and (a, b) per token
            for (uint32_t t = 0; t < M; ++t) {
                const uint32_t pos = t & 31u;
                for (uint32_t hk = 0; hk < NK; ++hk) {
                    for (uint32_t d = 0; d < HD; ++d) {
                        float qv = snd(srng) * 0.25f;
                        float kv = snd(srng) * 0.25f;
                        if (hk >= 4u && hk < 8u) {
                            // Regime 1: strongly correlated keys across all 16 chunks
                            kv = 0.85f * corr_dir[size_t(hk) * HD + d] + 0.15f * snd(srng);
                            qv = 0.5f * corr_dir[size_t(hk) * HD + d] + 0.5f * snd(srng);
                        } else if (hk >= 8u && hk < 12u) {
                            // Regime 2: +/-50.0 outlier channels mixed with 0.05 baseline
                            qv = ((d % 17u == (t + hk) % 17u) ? ((d & 1u) ? 50.0f : -50.0f) : snd(srng) * 0.05f);
                            kv = ((d % 13u == (t + hk) % 13u) ? ((d & 1u) ? -50.0f : 50.0f) : snd(srng) * 0.05f);
                        } else if (hk >= 14u) {
                            // Regime 3d: heavy-tailed outliers up to +/-50.0
                            if (d % 23u == (t % 23u)) { qv = 48.0f; kv = -48.0f; }
                        }
                        qkv_conv[size_t(t) * CONV_DIM + size_t(hk) * HD + d] = hm::float_to_bf16_rne(qv);
                        qkv_conv[size_t(t) * CONV_DIM + size_t(NK + hk) * HD + d] = hm::float_to_bf16_rne(kv);
                    }
                }
                for (uint32_t hv = 0; hv < NV; ++hv) {
                    for (uint32_t d = 0; d < HD; ++d) {
                        float vv = snd(srng) * 0.5f;
                        if ((hv >= 16u && hv < 24u) || hv >= 28u) {
                            if (d % 19u == ((t + hv) % 19u)) vv = (d & 1u) ? 50.0f : -50.0f;
                        }
                        qkv_conv[size_t(t) * CONV_DIM + size_t(2u * NK + hv) * HD + d] = hm::float_to_bf16_rne(vv);
                    }

                    const float db = hm::bf16_to_float(dt_bias[hv]);
                    float a_val = snd(srng) * 1.5f;
                    float b_val = snd(srng) * 1.5f;
                    if (hv < 8u) {
                        // Regime 0: extreme g (< -1000) in early chunk tokens, mild g in later tokens!
                        a_val = (pos < 8u) ? (6.0f + std::fabs(snd(srng)) * 2.0f)
                                           : (-(db + 4.5f) + snd(srng) * 1.5f);
                        b_val = 0.5f + snd(srng) * 1.5f;
                    } else if (hv < 16u) {
                        // Regime 1: slow decay + high beta (~0.95..0.99)
                        a_val = snd(srng) * 1.0f;
                        b_val = 3.0f + snd(srng) * 1.0f;
                    } else if (hv >= 24u && hv < 26u) {
                        // Regime 3a: alternating exact decay=0 (g << -104) and exact decay=1 (g ~= 0)
                        a_val = ((pos & 4u) == 0u) ? 10.0f : -25.0f;
                    } else if (hv == 26u) {
                        b_val = -20.0f; // beta ~= 0
                    } else if (hv == 27u) {
                        b_val = 20.0f;  // beta == 1
                    } else if (hv >= 28u) {
                        a_val = (pos % 7u == 0u) ? 8.0f : (-(db + 3.0f) + snd(srng) * 2.0f);
                    }
                    ab[size_t(t) * 64u + hv] = hm::float_to_bf16_rne(a_val);
                    ab[size_t(t) * 64u + NV + hv] = hm::float_to_bf16_rne(b_val);
                }
            }

            id<MTLBuffer> bQkv = make_buf(dev, qkv_conv.data(), qkv_conv.size() * 2);
            id<MTLBuffer> bAB = make_buf(dev, ab.data(), ab.size() * 2);
            id<MTLBuffer> bAlog = make_buf(dev, A_log.data(), A_log.size() * 2);
            id<MTLBuffer> bDtb = make_buf(dev, dt_bias.data(), dt_bias.size() * 2);
            id<MTLBuffer> bS_seq = make_buf(dev, S_init.data(), S_init.size() * 4);
            id<MTLBuffer> bS_wy = make_buf(dev, S_init.data(), S_init.size() * 4);
            id<MTLBuffer> bCore_seq = make_buf(dev, nullptr, size_t(M) * Z_DIM * 2);
            id<MTLBuffer> bCore_wy = make_buf(dev, nullptr, size_t(M) * Z_DIM * 2);

            hm::HmqTensorEntry e_alog, e_dtb;
            e_alog.name = "stress.A_log"; e_alog.dtype = hm::DType::BF16; e_alog.shape = {NV};
            e_dtb.name = "stress.dt_bias"; e_dtb.dtype = hm::DType::BF16; e_dtb.shape = {NV};
            hm::LoadedTensor lt_alog{&e_alog, nullptr, nullptr, (__bridge void*)bAlog, 0, 0};
            hm::LoadedTensor lt_dtb{&e_dtb, nullptr, nullptr, (__bridge void*)bDtb, 0, 0};

            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            GdnStepArgs sa{M, NK, NV, HD, CONV_DIM, 64u, 1e-6f, 0u};
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)ctx.mtl_pipeline_raw("hm_gdn_delta_recurrent")];
            [enc setBuffer:bQkv offset:0 atIndex:0];
            [enc setBuffer:bAB offset:0 atIndex:1];
            [enc setBuffer:bAlog offset:0 atIndex:2];
            [enc setBuffer:bDtb offset:0 atIndex:3];
            [enc setBuffer:bS_seq offset:0 atIndex:4];
            [enc setBuffer:bCore_seq offset:0 atIndex:5];
            [enc setBytes:&sa length:sizeof(sa) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(4, NV, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            kd.encode_gdn_delta_wy_prefill(
                (__bridge void*)enc,
                (__bridge void*)bQkv, 0,
                (__bridge void*)bAB, 0,
                lt_alog, lt_dtb,
                (__bridge void*)bS_wy, 0,
                (__bridge void*)bCore_wy, 0,
                M, 1e-6f, NK, NV, HD, CONV_DIM, 64u
            );

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if ([cb status] != MTLCommandBufferStatusCompleted) {
                std::fprintf(stderr, "GDN WY stress command buffer failed (M=%u)\n", M);
                std::exit(1);
            }

            std::vector<float> core_seq(size_t(M) * Z_DIM), core_wy(size_t(M) * Z_DIM);
            std::vector<float> S_seq(S_init.size()), S_wy(S_init.size());
            const auto* p_seq = static_cast<const hm::bf16_t*>([bCore_seq contents]);
            const auto* p_wy = static_cast<const hm::bf16_t*>([bCore_wy contents]);
            for (size_t i = 0; i < core_seq.size(); ++i) {
                core_seq[i] = hm::bf16_to_float(p_seq[i]);
                core_wy[i] = hm::bf16_to_float(p_wy[i]);
                if (!std::isfinite(core_wy[i])) {
                    std::fprintf(stderr, "FAILED GDN WY stress (M=%u): non-finite core_wy[%zu]=%f\n", M, i, core_wy[i]);
                    std::exit(1);
                }
            }
            std::memcpy(S_seq.data(), [bS_seq contents], S_seq.size() * 4);
            std::memcpy(S_wy.data(), [bS_wy contents], S_wy.size() * 4);
            for (size_t i = 0; i < S_wy.size(); ++i) {
                if (!std::isfinite(S_wy[i])) {
                    std::fprintf(stderr, "FAILED GDN WY stress (M=%u): non-finite S_wy[%zu]=%f\n", M, i, S_wy[i]);
                    std::exit(1);
                }
            }

            char lbl[128];
            std::snprintf(lbl, sizeof(lbl), "GDN WY Stress ALL core_out (M=%u)", M);
            CHECK_COS(lbl, core_seq, core_wy, 0.99999);
            std::snprintf(lbl, sizeof(lbl), "GDN WY Stress ALL final S (M=%u)", M);
            CHECK_COS(lbl, S_seq, S_wy, 0.99999);

            // Per-regime checks so extreme fast-decay or slow-decay heads cannot hide behind global cosine
            const char* regime_names[4] = {"FastDecay", "SlowCorr", "Outlier50", "EdgeMix"};
            for (uint32_t rg = 0; rg < 4u; ++rg) {
                const uint32_t h0 = rg * 8u, h1 = h0 + 8u;
                std::vector<float> r_cseq, r_cwy, r_sseq, r_swy;
                r_cseq.reserve(size_t(M) * 8u * HD);
                r_cwy.reserve(size_t(M) * 8u * HD);
                for (uint32_t t = 0; t < M; ++t) {
                    for (uint32_t hv = h0; hv < h1; ++hv) {
                        const size_t off = size_t(t) * Z_DIM + size_t(hv) * HD;
                        r_cseq.insert(r_cseq.end(), core_seq.begin() + off, core_seq.begin() + off + HD);
                        r_cwy.insert(r_cwy.end(), core_wy.begin() + off, core_wy.begin() + off + HD);
                    }
                }
                const size_t s_off0 = size_t(h0) * HD * HD;
                const size_t s_off1 = size_t(h1) * HD * HD;
                r_sseq.assign(S_seq.begin() + s_off0, S_seq.begin() + s_off1);
                r_swy.assign(S_wy.begin() + s_off0, S_wy.begin() + s_off1);

                std::snprintf(lbl, sizeof(lbl), "GDN WY Stress [%s] core (M=%u)", regime_names[rg], M);
                CHECK_COS(lbl, r_cseq, r_cwy, 0.99999);
                std::snprintf(lbl, sizeof(lbl), "GDN WY Stress [%s] S (M=%u)", regime_names[rg], M);
                CHECK_COS(lbl, r_sseq, r_swy, 0.99999);
            }
        }
    }
}

// ============================================================================
// Real-Model Apple M5 Max Cold-DRAM Benchmarks on Qwen4-35B-A3B-HeavyMetal-6b8b!
// ============================================================================
static void run_m5max_benchmarks(const hm::MetalContext& ctx, const std::string& model_dir) {
    std::printf("\n====================================================================\n");
    std::printf("  HeavyMetal M1 Real-Model Silicon Benchmark on Apple M5 Max\n");
    std::printf("====================================================================\n");

    hm::HmqModelLoader loader;
    loader.load(ctx, model_dir, false);
    id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx.mtl_device_raw();
    id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)ctx.mtl_queue_raw();

    // 1. Engine 2 Cold-DRAM Affine 8b across 30 real GDN in_proj_qkvz [12288, 2048] tensors (~802 MB!)
    std::vector<hm::LoadedTensor> qkvz_layers;
    for (int l = 0; l < 40; ++l) {
        std::string name = "model.language_model.layers." + std::to_string(l) + ".linear_attn.in_proj_qkvz.weight";
        if (loader.manifest().find(name)) qkvz_layers.push_back(loader.get_tensor(name));
    }
    const size_t bytes_per_qkvz = qkvz_layers[0].entry->data_bytes + qkvz_layers[0].entry->sb_bytes;
    const size_t total_qkvz_bytes = bytes_per_qkvz * qkvz_layers.size();

    auto bench_dense = [&](uint32_t M, const char* kname, int iters) {
        const uint32_t N = 12288, K = 2048;
        id<MTLBuffer> bX = make_buf(dev, nullptr, size_t(M) * K * 2);
        id<MTLBuffer> bYbf = make_buf(dev, nullptr, size_t(M) * N * 2);
        id<MTLBuffer> bYf = make_buf(dev, nullptr, 64);
        id<MTLBuffer> bXi8 = make_buf(dev, nullptr, size_t(M) * K);
        id<MTLBuffer> bSa = make_buf(dev, nullptr, size_t(M) * (K / 64) * 4);
        id<MTLBuffer> bSuma = make_buf(dev, nullptr, size_t(M) * (K / 64) * 4);
        std::memset([bX contents], 0x3C, size_t(M) * K * 2);
        DenseArgs args{M, N, K, 0u};
        id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>)ctx.mtl_pipeline_raw(kname);
        id<MTLComputePipelineState> pQuant = (__bridge id<MTLComputePipelineState>)ctx.mtl_pipeline_raw("hm_quantize_act_i8_g64");
        const bool is_i8 = (std::string(kname).find("nax_i8") != std::string::npos);

        auto run_pass = [&]() {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (is_i8) {
                [enc setComputePipelineState:pQuant];
                [enc setBuffer:bX offset:0 atIndex:0];
                [enc setBuffer:bXi8 offset:0 atIndex:1];
                [enc setBuffer:bSa offset:0 atIndex:2];
                [enc setBuffer:bSuma offset:0 atIndex:3];
                [enc setBytes:&args length:sizeof(args) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(K / 64, M, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            }
            [enc setComputePipelineState:pso];
            for (const auto& lt : qkvz_layers) {
                id<MTLBuffer> wb = (__bridge id<MTLBuffer>)lt.mtl_buffer_raw;
                if (is_i8) {
                    [enc setBuffer:bXi8 offset:0 atIndex:0];
                    [enc setBuffer:bSa offset:0 atIndex:1];
                    [enc setBuffer:bSuma offset:0 atIndex:2];
                    [enc setBuffer:wb offset:lt.data_offset atIndex:3];
                    [enc setBuffer:wb offset:lt.sb_offset atIndex:4];
                    [enc setBuffer:bYbf offset:0 atIndex:5];
                    [enc setBuffer:bYf offset:0 atIndex:6];
                    [enc setBytes:&args length:sizeof(args) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(N / 64, (M + 63) / 64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    [enc setBuffer:bX offset:0 atIndex:0];
                    [enc setBuffer:wb offset:lt.data_offset atIndex:1];
                    [enc setBuffer:wb offset:lt.sb_offset atIndex:2];
                    [enc setBuffer:bYbf offset:0 atIndex:3];
                    [enc setBuffer:bYf offset:0 atIndex:4];
                    [enc setBytes:&args length:sizeof(args) atIndex:5];
                    if (std::string(kname).find("gemv") != std::string::npos)
                        [enc dispatchThreadgroups:MTLSizeMake((N + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    else if (std::string(kname).find("m16") != std::string::npos)
                        [enc dispatchThreadgroups:MTLSizeMake(N / 64, (M + 15) / 16, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    else
                        [enc dispatchThreadgroups:MTLSizeMake(N / 64, (M + 63) / 64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        };

        // 4 warmup passes to ensure all mmap pages are resident and GPU clocks are at peak DVFS
        for (int it = 0; it < 4; ++it) run_pass();

        const auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < iters; ++it) run_pass();
        const auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
        double gbps = (double(total_qkvz_bytes) / 1e9) / (ms / 1e3);
        double tops = (2.0 * double(M) * N * K * qkvz_layers.size() / 1e12) / (ms / 1e3);
        std::printf("  [Engine 2] 30L in_proj_qkvz %-24s M=%-4u : %6.2f ms | %6.1f GB/s | %5.1f TOPS\n",
                    kname, M, ms, gbps, tops);
    };

    bench_dense(1, "hm_affine8_gemv_m1", 10);
    bench_dense(4, "hm_affine8_gemv_m4", 10);
    {
        hm::KernelDispatcher kd(ctx);
        const uint32_t M = 8u, N = 12288u, K = 2048u;
        id<MTLBuffer> bX = make_buf(dev, nullptr, size_t(M) * K * 2);
        id<MTLBuffer> bYbf = make_buf(dev, nullptr, size_t(M) * N * 2);
        std::memset([bX contents], 0x3C, size_t(M) * K * 2);
        auto run_m8 = [&]() {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            for (const auto& lt : qkvz_layers) {
                kd.encode_affine8_linear(
                    (__bridge void*)enc,
                    (__bridge void*)bX, 0,
                    lt,
                    (__bridge void*)bYbf, 0,
                    nullptr, 0,
                    M, false
                );
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        };
        for (int it = 0; it < 4; ++it) run_m8();
        const int iters = 10;
        const auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < iters; ++it) run_m8();
        const auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
        double gbps = (double(total_qkvz_bytes) / 1e9) / (ms / 1e3);
        double tops = (2.0 * double(M) * N * K * qkvz_layers.size() / 1e12) / (ms / 1e3);
        std::printf("  [Engine 2] 30L in_proj_qkvz %-24s M=%-4u : %6.2f ms | %6.1f GB/s | %5.1f TOPS\n",
                    "hm_affine8_gemv_m8", M, ms, gbps, tops);
    }
    bench_dense(8, "hm_affine8_nax_bf16_m16", 6);
    bench_dense(16, "hm_affine8_nax_bf16_m16", 6);
    bench_dense(32, "hm_affine8_nax_bf16_m16", 6);

    // Benchmark full-K dynamic_extent prefill paths (lossless BF16 ~60 TFLOPS & INT8 ~110 TOPS!)
    {
        const uint32_t M = 2048, N = 12288, K = 2048;
        const uint32_t ng = N * (K / 64);
        DenseArgs args{M, N, K, 0u};
        id<MTLBuffer> bX = make_buf(dev, nullptr, size_t(M) * K * 2);
        id<MTLBuffer> bWbf = make_buf(dev, nullptr, size_t(N) * K * 2);
        id<MTLBuffer> bXi8 = make_buf(dev, nullptr, size_t(M) * K);
        id<MTLBuffer> bWi8 = make_buf(dev, nullptr, size_t(N) * K);
        id<MTLBuffer> bSa = make_buf(dev, nullptr, size_t(M) * 4);
        id<MTLBuffer> bSw = make_buf(dev, nullptr, size_t(N) * 4);
        id<MTLBuffer> bYbf = make_buf(dev, nullptr, size_t(M) * N * 2);
        id<MTLBuffer> bYf = make_buf(dev, nullptr, 64);
        std::memset([bX contents], 0x3C, size_t(M) * K * 2);

        // 4A: Lossless dequant -> hm_nax_bf16_dynamic
        auto run_bf16_dyn = [&]() {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            id<MTLComputePipelineState> pDeq = (__bridge id<MTLComputePipelineState>)ctx.mtl_pipeline_raw("hm_dequant_affine8_g64");
            id<MTLComputePipelineState> pMat = (__bridge id<MTLComputePipelineState>)ctx.mtl_pipeline_raw("hm_nax_bf16_dynamic");
            for (const auto& lt : qkvz_layers) {
                id<MTLBuffer> wb = (__bridge id<MTLBuffer>)lt.mtl_buffer_raw;
                [enc setComputePipelineState:pDeq];
                [enc setBuffer:wb offset:lt.data_offset atIndex:0];
                [enc setBuffer:wb offset:lt.sb_offset atIndex:1];
                [enc setBuffer:bWbf offset:0 atIndex:2];
                [enc setBytes:&ng length:sizeof(ng) atIndex:3];
                [enc dispatchThreads:MTLSizeMake(((ng + 255) / 256) * 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setComputePipelineState:pMat];
                [enc setBuffer:bX offset:0 atIndex:0];
                [enc setBuffer:bWbf offset:0 atIndex:1];
                [enc setBuffer:bYbf offset:0 atIndex:2];
                [enc setBuffer:bYf offset:0 atIndex:3];
                [enc setBytes:&args length:sizeof(args) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(N / 64, M / 64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        };
        run_bf16_dyn();
        auto t0 = std::chrono::steady_clock::now();
        run_bf16_dyn(); run_bf16_dyn();
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / 2.0;
        double tflops = (2.0 * double(M) * N * K * qkvz_layers.size() / 1e12) / (ms / 1e3);
        std::printf("  [Engine 2] 30L in_proj_qkvz %-24s M=%-4u : %6.2f ms | lossless | %5.1f TFLOPS\n",
                    "deq+hm_nax_bf16_dynamic", M, ms, tflops);

        // 4B: Per-row int8 -> hm_nax_i8_dynamic (122-TOPS peak!)
        auto run_i8_dyn = [&]() {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            id<MTLComputePipelineState> pQx = (__bridge id<MTLComputePipelineState>)ctx.mtl_pipeline_raw("hm_quantize_rows_sym_i8");
            id<MTLComputePipelineState> pQw = (__bridge id<MTLComputePipelineState>)ctx.mtl_pipeline_raw("hm_dequant_affine8_to_row_i8");
            id<MTLComputePipelineState> pMat = (__bridge id<MTLComputePipelineState>)ctx.mtl_pipeline_raw("hm_nax_i8_dynamic");
            [enc setComputePipelineState:pQx];
            [enc setBuffer:bX offset:0 atIndex:0];
            [enc setBuffer:bXi8 offset:0 atIndex:1];
            [enc setBuffer:bSa offset:0 atIndex:2];
            [enc setBytes:&args length:sizeof(args) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            for (const auto& lt : qkvz_layers) {
                id<MTLBuffer> wb = (__bridge id<MTLBuffer>)lt.mtl_buffer_raw;
                [enc setComputePipelineState:pQw];
                [enc setBuffer:wb offset:lt.data_offset atIndex:0];
                [enc setBuffer:wb offset:lt.sb_offset atIndex:1];
                [enc setBuffer:bWi8 offset:0 atIndex:2];
                [enc setBuffer:bSw offset:0 atIndex:3];
                [enc setBytes:&args length:sizeof(args) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:pMat];
                [enc setBuffer:bXi8 offset:0 atIndex:0];
                [enc setBuffer:bWi8 offset:0 atIndex:1];
                [enc setBuffer:bSa offset:0 atIndex:2];
                [enc setBuffer:bSw offset:0 atIndex:3];
                [enc setBuffer:bYbf offset:0 atIndex:4];
                [enc setBuffer:bYf offset:0 atIndex:5];
                [enc setBytes:&args length:sizeof(args) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(N / 64, M / 64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        };
        run_i8_dyn();
        t0 = std::chrono::steady_clock::now();
        run_i8_dyn(); run_i8_dyn();
        t1 = std::chrono::steady_clock::now();
        ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / 2.0;
        double tops = (2.0 * double(M) * N * K * qkvz_layers.size() / 1e12) / (ms / 1e3);
        std::printf("  [Engine 2] 30L in_proj_qkvz %-24s M=%-4u : %6.2f ms | int8x8   | %5.1f TOPS\n",
                    "row_i8+hm_nax_i8_dynamic", M, ms, tops);
    }

    // 2. Engine 1 Real-Model 40-Layer Affine 6b MoE (M=1, M=4 MTP3, M=16 C=4, M=32 C=8)
    struct MoeLayerTensors {
        hm::LoadedTensor gate, sg, gu, dn;
    };
    std::vector<MoeLayerTensors> moe_layers;
    for (int l = 0; l < 40; ++l) {
        std::string p = "model.language_model.layers." + std::to_string(l) + ".mlp.";
        moe_layers.push_back({
            loader.get_tensor(p + "gate.weight"),
            loader.get_tensor(p + "shared_expert_gate.weight"),
            loader.get_tensor(p + "experts.gate_up_proj"),
            loader.get_tensor(p + "experts.down_proj"),
        });
    }

    auto bench_moe = [&](uint32_t M, uint32_t nax_thresh, int iters) {
        const uint32_t H = 2048, I = 512, E = 256, TOPK = 8;
        std::mt19937 rng(777 + M);
        std::normal_distribution<float> nd(0.0f, 0.5f);
        std::vector<hm::bf16_t> x_init(size_t(M) * H);
        for (auto& v : x_init) v = hm::float_to_bf16_rne(nd(rng));

        id<MTLBuffer> bX = make_buf(dev, x_init.data(), x_init.size() * 2);
        id<MTLBuffer> bShOut = make_buf(dev, x_init.data(), x_init.size() * 2);
        id<MTLBuffer> bRouterLogits = make_buf(dev, nullptr, size_t(M) * E * 4);
        id<MTLBuffer> bTopkIds = make_buf(dev, nullptr, size_t(M) * TOPK * 2);
        id<MTLBuffer> bTopkW = make_buf(dev, nullptr, size_t(M) * TOPK * 4);
        id<MTLBuffer> bSgOut = make_buf(dev, nullptr, size_t(M) * 4);
        id<MTLBuffer> bOffsets = make_buf(dev, nullptr, 257 * 4);
        id<MTLBuffer> bSortedSlot = make_buf(dev, nullptr, size_t(M) * TOPK * 4);
        id<MTLBuffer> bSortedW = make_buf(dev, nullptr, size_t(M) * TOPK * 4);
        id<MTLBuffer> bActGemv = make_buf(dev, nullptr, 256 * 4);
        id<MTLBuffer> bActNax = make_buf(dev, nullptr, 256 * 4);
        id<MTLBuffer> bIndirect = make_buf(dev, nullptr, 12 * 4);
        id<MTLBuffer> bMid = make_buf(dev, nullptr, size_t(M) * TOPK * I * 2);
        id<MTLBuffer> bSlotOut = make_buf(dev, nullptr, size_t(M) * TOPK * H * 2);
        id<MTLBuffer> bY = make_buf(dev, nullptr, size_t(M) * H * 2);

        id<MTLComputePipelineState> pRouter = (__bridge id<MTLComputePipelineState>)ctx.mtl_pipeline_raw("hm_moe_router_logits");
        id<MTLComputePipelineState> pSort = (__bridge id<MTLComputePipelineState>)ctx.mtl_pipeline_raw("hm_moe_topk8_dedup_sort");
        id<MTLComputePipelineState> pGuGemv = (__bridge id<MTLComputePipelineState>)ctx.mtl_pipeline_raw("hm_moe_gate_up_silu_affine6_gemv");
        id<MTLComputePipelineState> pGuNax = (__bridge id<MTLComputePipelineState>)ctx.mtl_pipeline_raw("hm_moe_gate_up_silu_affine6_nax_i8");
        id<MTLComputePipelineState> pDnGemv = (__bridge id<MTLComputePipelineState>)ctx.mtl_pipeline_raw("hm_moe_down_affine6_gemv");
        id<MTLComputePipelineState> pDnNax = (__bridge id<MTLComputePipelineState>)ctx.mtl_pipeline_raw("hm_moe_down_affine6_nax_i8");
        id<MTLComputePipelineState> pGather = (__bridge id<MTLComputePipelineState>)ctx.mtl_pipeline_raw("hm_moe_gather_add_shared");

        MoeRouterArgs ra{M, H, E, 1u};
        MoeSortArgs sa{M, E, TOPK, nax_thresh, H, I, 0u, 0u};
        MoeExpertArgs ea{H, I, E, nax_thresh};
        MoeGatherArgs ga{M, H, TOPK, 1u};

        auto run_once = [&](size_t& out_unique_experts) {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            for (const auto& ml : moe_layers) {
                id<MTLBuffer> wb = (__bridge id<MTLBuffer>)ml.gu.mtl_buffer_raw;
                [enc setComputePipelineState:pRouter];
                [enc setBuffer:bX offset:0 atIndex:0];
                [enc setBuffer:wb offset:ml.gate.data_offset atIndex:1];
                [enc setBuffer:wb offset:ml.sg.data_offset atIndex:2];
                [enc setBuffer:bRouterLogits offset:0 atIndex:3];
                [enc setBuffer:bSgOut offset:0 atIndex:4];
                [enc setBytes:&ra length:sizeof(ra) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(E / 16, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:pSort];
                [enc setBuffer:bRouterLogits offset:0 atIndex:0];
                [enc setBuffer:bTopkIds offset:0 atIndex:1];
                [enc setBuffer:bTopkW offset:0 atIndex:2];
                [enc setBuffer:bOffsets offset:0 atIndex:3];
                [enc setBuffer:bSortedSlot offset:0 atIndex:4];
                [enc setBuffer:bSortedW offset:0 atIndex:5];
                [enc setBuffer:bActGemv offset:0 atIndex:6];
                [enc setBuffer:bActNax offset:0 atIndex:7];
                [enc setBuffer:bIndirect offset:0 atIndex:8];
                [enc setBytes:&sa length:sizeof(sa) atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setComputePipelineState:pGuGemv];
                [enc setBuffer:bX offset:0 atIndex:0];
                [enc setBuffer:wb offset:ml.gu.data_offset atIndex:1];
                [enc setBuffer:wb offset:ml.gu.sb_offset atIndex:2];
                [enc setBuffer:bOffsets offset:0 atIndex:3];
                [enc setBuffer:bSortedSlot offset:0 atIndex:4];
                [enc setBuffer:bActGemv offset:0 atIndex:5];
                [enc setBuffer:bMid offset:0 atIndex:6];
                [enc setBytes:&ea length:sizeof(ea) atIndex:7];
                [enc dispatchThreadgroupsWithIndirectBuffer:bIndirect indirectBufferOffset:0
                                      threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                if (M >= nax_thresh) {
                    [enc setComputePipelineState:pGuNax];
                    [enc setBuffer:bActNax offset:0 atIndex:5];
                    [enc dispatchThreadgroupsWithIndirectBuffer:bIndirect indirectBufferOffset:6 * 4
                                          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }

                [enc setComputePipelineState:pDnGemv];
                [enc setBuffer:bMid offset:0 atIndex:0];
                [enc setBuffer:wb offset:ml.dn.data_offset atIndex:1];
                [enc setBuffer:wb offset:ml.dn.sb_offset atIndex:2];
                [enc setBuffer:bOffsets offset:0 atIndex:3];
                [enc setBuffer:bSortedSlot offset:0 atIndex:4];
                [enc setBuffer:bSortedW offset:0 atIndex:5];
                [enc setBuffer:bActGemv offset:0 atIndex:6];
                [enc setBuffer:bSlotOut offset:0 atIndex:7];
                [enc setBytes:&ea length:sizeof(ea) atIndex:8];
                [enc dispatchThreadgroupsWithIndirectBuffer:bIndirect indirectBufferOffset:3 * 4
                                      threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                if (M >= nax_thresh) {
                    [enc setComputePipelineState:pDnNax];
                    [enc setBuffer:bActNax offset:0 atIndex:6];
                    [enc dispatchThreadgroupsWithIndirectBuffer:bIndirect indirectBufferOffset:9 * 4
                                          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }

                const uint32_t g_vecs = (H + 7u) >> 3u;
                const uint32_t g_tg = std::min<uint32_t>(64u, std::max<uint32_t>(1u, g_vecs));
                [enc setComputePipelineState:pGather];
                [enc setBuffer:bSlotOut offset:0 atIndex:0];
                [enc setBuffer:bShOut offset:0 atIndex:1];
                [enc setBuffer:bSgOut offset:0 atIndex:2];
                [enc setBuffer:bY offset:0 atIndex:3];
                [enc setBytes:&ga length:sizeof(ga) atIndex:4];
                [enc dispatchThreads:MTLSizeMake(g_vecs, M, 1) threadsPerThreadgroup:MTLSizeMake(g_tg, 1, 1)];
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            const uint32_t* offs = static_cast<const uint32_t*>([bOffsets contents]);
            out_unique_experts = 0;
            for (uint32_t e = 0; e < 256; ++e) if (offs[e + 1] > offs[e]) ++out_unique_experts;
        };

        size_t sample_uniq = 0;
        for (int w = 0; w < 3; ++w) run_once(sample_uniq); // warmup + fault pages into RAM
        const auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < iters; ++it) run_once(sample_uniq);
        const auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;

        const double bytes_per_expert = double(1024 * 2048 + 2048 * 512) * (52.0 / 64.0);
        double est_bytes = double(sample_uniq) * bytes_per_expert * 40.0;
        double eff_gbps = (est_bytes / 1e9) / (ms / 1e3);
        std::printf("  [Engine 1] 40L MoE Affine6 (M=%-3u, ~%3zu uniq exp/L) : %6.2f ms | ~%5.1f GB/s\n",
                    M, sample_uniq, ms, eff_gbps);
    };

    bench_moe(1, 999, 6);
    bench_moe(4, 999, 6);
    bench_moe(16, 8, 4);
    bench_moe(32, 8, 4);

    // 3. Engine 3 Real-Model 30-Layer GDN (conv1d + delta + rmsnorm_gated) at M=1, M=4, and M=512 (seq vs WY)
    auto bench_gdn = [&](uint32_t M, bool use_wy, int iters) -> double {
        const uint32_t CONV_DIM = 8192, QKVZ_DIM = 12288, Z_DIM = 4096, NV = 32, NK = 16, HD = 128;
        id<MTLBuffer> bQkvz = make_buf(dev, nullptr, size_t(M) * QKVZ_DIM * 2);
        id<MTLBuffer> bQkvC = make_buf(dev, nullptr, size_t(M) * CONV_DIM * 2);
        id<MTLBuffer> bAB = make_buf(dev, nullptr, size_t(M) * 64 * 2);
        id<MTLBuffer> bCore = make_buf(dev, nullptr, size_t(M) * Z_DIM * 2);
        id<MTLBuffer> bOut = make_buf(dev, nullptr, size_t(M) * Z_DIM * 2);
        // Fill with valid non-zero BF16 (~0.008) so math paths execute realistic non-denormal ops
        std::memset([bQkvz contents], 0x3C, size_t(M) * QKVZ_DIM * 2);
        std::memset([bAB contents], 0x3C, size_t(M) * 64 * 2);
        // 30 distinct layer states (60 MiB FP32 + 1.4 MiB conv states) so every layer hits cold DRAM!
        id<MTLBuffer> bS30 = make_buf(dev, nullptr, 30ull * NV * HD * HD * 4);
        id<MTLBuffer> bCst30 = make_buf(dev, nullptr, 30ull * CONV_DIM * 3 * 2);
        std::memset([bS30 contents], 0, 30ull * NV * HD * HD * 4);
        std::memset([bCst30 contents], 0, 30ull * CONV_DIM * 3 * 2);

        struct GdnW { hm::LoadedTensor cw, alog, dtb, nw; };
        std::vector<GdnW> gw;
        for (int l = 0; l < 40; ++l) {
            std::string p = "model.language_model.layers." + std::to_string(l) + ".linear_attn.";
            if (!loader.manifest().find(p + "A_log")) continue;
            gw.push_back({
                loader.get_tensor(p + "conv1d.weight"),
                loader.get_tensor(p + "A_log"),
                loader.get_tensor(p + "dt_bias"),
                loader.get_tensor(p + "norm.weight"),
            });
        }

        id<MTLComputePipelineState> pConv = (__bridge id<MTLComputePipelineState>)ctx.mtl_pipeline_raw("hm_gdn_conv1d_silu");
        id<MTLComputePipelineState> pDelta = (__bridge id<MTLComputePipelineState>)ctx.mtl_pipeline_raw(
            use_wy ? "hm_gdn_delta_wy_prefill" : "hm_gdn_delta_recurrent");
        id<MTLComputePipelineState> pNorm = (__bridge id<MTLComputePipelineState>)ctx.mtl_pipeline_raw("hm_gdn_rmsnorm_gated");

        GdnConvArgs ca{M, CONV_DIM, QKVZ_DIM, 4u};
        GdnStepArgs sa{M, NK, NV, HD, CONV_DIM, 64u, 1e-6f, 0u};
        GdnNormGateArgs nga{M, NV, HD, QKVZ_DIM, CONV_DIM, 1e-6f, 0u, 0u};

        auto run_once = [&]() {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            for (size_t i = 0; i < gw.size(); ++i) {
                id<MTLBuffer> wb = (__bridge id<MTLBuffer>)gw[i].cw.mtl_buffer_raw;
                [enc setComputePipelineState:pConv];
                [enc setBuffer:bQkvz offset:0 atIndex:0];
                [enc setBuffer:wb offset:gw[i].cw.data_offset atIndex:1];
                [enc setBuffer:bCst30 offset:i * CONV_DIM * 3 * 2 atIndex:2];
                [enc setBuffer:bQkvC offset:0 atIndex:3];
                [enc setBytes:&ca length:sizeof(ca) atIndex:4];
                [enc dispatchThreads:MTLSizeMake(CONV_DIM, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:pDelta];
                [enc setBuffer:bQkvC offset:0 atIndex:0];
                [enc setBuffer:bAB offset:0 atIndex:1];
                [enc setBuffer:wb offset:gw[i].alog.data_offset atIndex:2];
                [enc setBuffer:wb offset:gw[i].dtb.data_offset atIndex:3];
                [enc setBuffer:bS30 offset:i * NV * HD * HD * 4 atIndex:4];
                [enc setBuffer:bCore offset:0 atIndex:5];
                [enc setBytes:&sa length:sizeof(sa) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(4, NV, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:pNorm];
                [enc setBuffer:bCore offset:0 atIndex:0];
                [enc setBuffer:bQkvz offset:0 atIndex:1];
                [enc setBuffer:wb offset:gw[i].nw.data_offset atIndex:2];
                [enc setBuffer:bOut offset:0 atIndex:3];
                [enc setBytes:&nga length:sizeof(nga) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(NV, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        };

        run_once();
        const auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < iters; ++it) run_once();
        const auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
        // 30 layers * 2 MiB state * 2 (R+W) = 120 MiB
        double gbps = (30.0 * 2.0 * 2.0 * 1024.0 * 1024.0 / 1e9) / (ms / 1e3);
        const char* mode = use_wy ? "WY-NAX" : "seq   ";
        std::printf("  [Engine 3] 30L GDN (conv+delta+norm) %-6s M=%-3u   : %6.2f ms | %5.1f GB/s state R+W\n",
                    mode, M, ms, gbps);
        return ms;
    };

    bench_gdn(1, false, 10);
    bench_gdn(4, false, 10);
    const double gdn_seq_512_ms = bench_gdn(512, false, 3);
    const double gdn_wy_512_ms = bench_gdn(512, true, 5);
    std::printf("  [Engine 3] 30L GDN M=512 prefill WY speedup         : %.2fx (%.2f ms -> %.2f ms)\n",
                gdn_seq_512_ms / std::max(gdn_wy_512_ms, 1e-6), gdn_seq_512_ms, gdn_wy_512_ms);

    // 4. Engine 3 Real-Model 81L Lossless BF16 Hyper-Connection (down_inject + up_mix) at M=1, 4, 8
    {
        struct HcBlockTensors {
            hm::LoadedTensor di;
            hm::LoadedTensor up;
            bool has_inject;
        };
        std::vector<HcBlockTensors> hc_blocks;
        hc_blocks.reserve(81);
        for (int l = 0; l < 40; ++l) {
            const std::string p = "model.language_model.layers." + std::to_string(l) + ".";
            const std::string a_di = p + "attn_hyper_connection.input_mix_down_inject.weight";
            const std::string a_up = p + "attn_hyper_connection.input_mix_weight_up.weight";
            if (loader.manifest().find(a_di) && loader.manifest().find(a_up)) {
                hc_blocks.push_back({loader.get_tensor(a_di), loader.get_tensor(a_up), true});
            }
            const std::string m_di = p + "mlp_hyper_connection.input_mix_down_inject.weight";
            const std::string m_up = p + "mlp_hyper_connection.input_mix_weight_up.weight";
            if (loader.manifest().find(m_di) && loader.manifest().find(m_up)) {
                hc_blocks.push_back({loader.get_tensor(m_di), loader.get_tensor(m_up), true});
            }
        }
        const std::string f_di = "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight";
        const std::string f_up = "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight";
        if (loader.manifest().find(f_di) && loader.manifest().find(f_up)) {
            hc_blocks.push_back({loader.get_tensor(f_di), loader.get_tensor(f_up), false});
        }

        if (!hc_blocks.empty()) {
            hm::KernelDispatcher kd(ctx);
            size_t total_di_bytes = 0, total_up_bytes = 0;
            for (const auto& b : hc_blocks) {
                total_di_bytes += b.di.entry->data_bytes;
                total_up_bytes += b.up.entry->data_bytes;
            }
            const size_t total_hc_bytes = total_di_bytes + total_up_bytes;
            const uint32_t H = 2048u, HC = 4u, LR = 256u, H_ALL = H * HC;

            auto bench_hc = [&](uint32_t M, int iters) {
                id<MTLBuffer> bHnorm = make_buf(dev, nullptr, size_t(M) * H_ALL * 2u);
                id<MTLBuffer> bDownAct = make_buf(dev, nullptr, size_t(M) * LR * 2u);
                id<MTLBuffer> bInjW = make_buf(dev, nullptr, size_t(M) * HC * 4u);
                id<MTLBuffer> bMixed = make_buf(dev, nullptr, size_t(M) * H * 2u);
                std::memset([bHnorm contents], 0x3C, size_t(M) * H_ALL * 2u);
                std::memset([bDownAct contents], 0x3C, size_t(M) * LR * 2u);

                auto run_phase = [&](int phase) {
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    for (const auto& blk : hc_blocks) {
                        if (phase == 0 || phase == 2) {
                            kd.encode_hc_down_inject_fused(
                                (__bridge void*)enc,
                                (__bridge void*)bHnorm, 0,
                                blk.di,
                                (__bridge void*)bDownAct, 0,
                                blk.has_inject ? (__bridge void*)bInjW : nullptr, 0,
                                M, blk.has_inject, H, HC, LR
                            );
                        }
                        if (phase == 1 || phase == 2) {
                            kd.encode_hc_up_mix_fused(
                                (__bridge void*)enc,
                                (__bridge void*)bDownAct, 0,
                                blk.up,
                                (__bridge void*)bHnorm, 0,
                                (__bridge void*)bMixed, 0,
                                M, H, HC, LR
                            );
                        }
                    }
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                };

                auto time_phase = [&](int phase) -> double {
                    for (int w = 0; w < 4; ++w) run_phase(phase);
                    const auto t0 = std::chrono::steady_clock::now();
                    for (int it = 0; it < iters; ++it) run_phase(phase);
                    const auto t1 = std::chrono::steady_clock::now();
                    return std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
                };

                const double ms_di = time_phase(0);
                const double ms_up = time_phase(1);
                const double ms_all = time_phase(2);
                const double gbps_di = (double(total_di_bytes) / 1e9) / (ms_di / 1e3);
                const double gbps_up = (double(total_up_bytes) / 1e9) / (ms_up / 1e3);
                const double gbps_all = (double(total_hc_bytes) / 1e9) / (ms_all / 1e3);
                std::printf("  [Engine 3] %zuL BF16 HC down_inject            M=%-3u   : %6.2f ms | %6.1f GB/s (%.0f MB)\n",
                            hc_blocks.size(), M, ms_di, gbps_di, double(total_di_bytes) / 1e6);
                std::printf("  [Engine 3] %zuL BF16 HC up_mix                 M=%-3u   : %6.2f ms | %6.1f GB/s (%.0f MB)\n",
                            hc_blocks.size(), M, ms_up, gbps_up, double(total_up_bytes) / 1e6);
                std::printf("  [Engine 3] %zuL BF16 HC down_inject+up_mix     M=%-3u   : %6.2f ms | %6.1f GB/s (%.0f MB)\n",
                            hc_blocks.size(), M, ms_all, gbps_all, double(total_hc_bytes) / 1e6);
            };

            bench_hc(1u, 10);
            bench_hc(4u, 10);
            bench_hc(8u, 10);
            bench_hc(16u, 10);
        }
    }
}

// ============================================================================
// Test 4: HMQ v2 Progressive Dense & MoE Kernels (Full 0-ULP + Lite 4-bit + top_k)
// ============================================================================
static void test_progressive_v2_kernels(const hm::MetalContext& ctx) {
    std::printf("[M1 Test 4] HMQ v2 Progressive Dense & MoE (Full 0-ULP + Lite Base-Only + top_k=8,6,4)\n");
    id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx.mtl_device_raw();
    id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)ctx.mtl_queue_raw();
    hm::KernelDispatcher kd(ctx);
    std::mt19937 rng(2026);
    std::normal_distribution<float> nd(0.0f, 0.25f);

    // ---- 4A. Progressive AFFINE8_PROG_G64 Dense (M=1,4,8,16,64 + fast_i8 + indexed + requant) ----
    {
        const uint32_t N = 512, K = 512;
        const size_t n_grp = size_t(N) * size_t(K / 64u);
        std::vector<hm::bf16_t> W_bf(size_t(N) * K);
        for (auto& v : W_bf) v = hm::float_to_bf16_rne(nd(rng));

        std::vector<uint8_t> W_v1_q(size_t(N) * K);
        std::vector<hm::AffineScaleBias> W_sb(n_grp);
        hm::quantize_rows_affine8(W_bf.data(), N, K, W_v1_q.data(), W_sb.data());

        std::vector<uint8_t> W_base(n_grp * 32u), W_delta(n_grp * 32u);
        for (size_t g = 0; g < n_grp; ++g) {
            hm::repack_affine8_v1_to_prog_group(
                W_v1_q.data() + g * 64u, W_base.data() + g * 32u, W_delta.data() + g * 32u);
        }

        // Exact CPU 4-bit Lite weight reference
        std::vector<float> W_lite_ref(size_t(N) * K);
        for (size_t g = 0; g < n_grp; ++g) {
            hm::bf16_t tmp[64];
            hm::dequantize_affine8_prog_lite(W_base.data() + g * 32u, W_sb[g], tmp);
            for (int i = 0; i < 64; ++i) W_lite_ref[g * 64u + i] = hm::bf16_to_float(tmp[i]);
        }

        // Pack v1 into single buffer [data | sb], v2 into [base | sb] + separate [delta]
        const uint64_t v1_sb_off = hm::align_up(W_v1_q.size(), 128u);
        id<MTLBuffer> bWv1 = make_buf(dev, nullptr, v1_sb_off + W_sb.size() * 4u);
        std::memcpy([bWv1 contents], W_v1_q.data(), W_v1_q.size());
        std::memcpy(static_cast<uint8_t*>([bWv1 contents]) + v1_sb_off, W_sb.data(), W_sb.size() * 4u);

        const uint64_t v2_sb_off = hm::align_up(W_base.size(), 128u);
        id<MTLBuffer> bWv2Base = make_buf(dev, nullptr, v2_sb_off + W_sb.size() * 4u);
        std::memcpy([bWv2Base contents], W_base.data(), W_base.size());
        std::memcpy(static_cast<uint8_t*>([bWv2Base contents]) + v2_sb_off, W_sb.data(), W_sb.size() * 4u);
        id<MTLBuffer> bWv2Delta = make_buf(dev, W_delta.data(), W_delta.size());

        hm::HmqTensorEntry e_v1{}, e_v2{};
        e_v1.name = "test_a8_v1";   e_v1.dtype = hm::DType::AFFINE8_G64;      e_v1.shape = {N, K};
        e_v2.name = "test_a8_prog"; e_v2.dtype = hm::DType::AFFINE8_PROG_G64; e_v2.shape = {N, K};

        hm::LoadedTensor t_v1{};
        t_v1.entry = &e_v1; t_v1.mtl_buffer_raw = (__bridge void*)bWv1;
        t_v1.data_offset = 0; t_v1.sb_offset = v1_sb_off;

        hm::LoadedTensor t_v2_full{};
        t_v2_full.entry = &e_v2; t_v2_full.mtl_buffer_raw = (__bridge void*)bWv2Base;
        t_v2_full.data_offset = 0; t_v2_full.sb_offset = v2_sb_off;
        t_v2_full.delta_mtl_buffer_raw = (__bridge void*)bWv2Delta; t_v2_full.delta_offset = 0;

        // Intentionally NULL delta_mtl_buffer_raw for Lite to prove ZERO W_delta accesses!
        hm::LoadedTensor t_v2_lite = t_v2_full;
        t_v2_lite.delta_mtl_buffer_raw = nullptr;

        id<MTLBuffer> bPfWbf = make_buf(dev, nullptr, size_t(N) * K * 2u);
        id<MTLBuffer> bPfXi8 = make_buf(dev, nullptr, 64u * K);
        id<MTLBuffer> bPfSa  = make_buf(dev, nullptr, 64u * (K / 64u) * 4u);
        id<MTLBuffer> bPfSum = make_buf(dev, nullptr, 64u * (K / 64u) * 4u);
        hm::PrefillScratchBuffers pf_sc{
            (__bridge void*)bPfWbf, (__bridge void*)bPfXi8, nullptr,
            (__bridge void*)bPfSa, nullptr, (__bridge void*)bPfSum
        };

        for (uint32_t M : {1u, 4u, 8u, 16u, 64u}) {
            std::vector<hm::bf16_t> X(size_t(M) * K);
            for (auto& v : X) v = hm::float_to_bf16_rne(nd(rng));
            id<MTLBuffer> bX = make_buf(dev, X.data(), X.size() * 2u);
            id<MTLBuffer> bYv1 = make_buf(dev, nullptr, size_t(M) * N * 4u);
            id<MTLBuffer> bYv2Full = make_buf(dev, nullptr, size_t(M) * N * 4u);
            id<MTLBuffer> bYv2Lite = make_buf(dev, nullptr, size_t(M) * N * 4u);

            auto run_lin = [&](const hm::LoadedTensor& w, id<MTLBuffer> bY,
                               bool fast_i8, hm::ModelProfile prof) {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                kd.encode_affine8_linear((__bridge void*)enc, (__bridge void*)bX, 0, w,
                                         nullptr, 0, (__bridge void*)bY, 0,
                                         M, /*out_is_f32=*/true, &pf_sc, fast_i8, prof);
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if ([cb status] != MTLCommandBufferStatusCompleted) {
                    std::fprintf(stderr, "FAILED prog dense CB (M=%u)!\n", M);
                    std::exit(1);
                }
            };

            run_lin(t_v1, bYv1, false, hm::ModelProfile::Full);
            run_lin(t_v2_full, bYv2Full, false, hm::ModelProfile::Full);
            run_lin(t_v2_lite, bYv2Lite, false, hm::ModelProfile::Lite);

            const auto* p_v1 = static_cast<const float*>([bYv1 contents]);
            const auto* p_f  = static_cast<const float*>([bYv2Full contents]);
            const auto* p_l  = static_cast<const float*>([bYv2Lite contents]);
            std::vector<float> v1_vec(p_v1, p_v1 + size_t(M) * N);
            std::vector<float> f_vec(p_f, p_f + size_t(M) * N);
            std::vector<float> l_vec(p_l, p_l + size_t(M) * N);

            size_t bit_diffs = 0;
            for (size_t i = 0; i < v1_vec.size(); ++i) {
                if (std::memcmp(&v1_vec[i], &f_vec[i], 4) != 0) ++bit_diffs;
            }
            char lbl[96];
            std::snprintf(lbl, sizeof(lbl), "Prog8 Full vs v1 (M=%u, BF16)", M);
            CHECK_COS(lbl, v1_vec, f_vec, 0.999999);
            if (M <= 8u && bit_diffs != 0) {
                std::fprintf(stderr, "FAILED %s: expected 0 bit diffs for M<=8, got %zu!\n", lbl, bit_diffs);
                std::exit(1);
            }

            // Lite vs exact CPU centered 4-bit reference
            std::vector<float> lite_ref(size_t(M) * N, 0.0f);
            for (uint32_t m = 0; m < M; ++m) {
                for (uint32_t n = 0; n < N; ++n) {
                    float acc = 0.0f;
                    for (uint32_t k = 0; k < K; ++k) {
                        acc += hm::bf16_to_float(X[size_t(m) * K + k]) * W_lite_ref[size_t(n) * K + k];
                    }
                    lite_ref[size_t(m) * N + n] = acc;
                }
            }
            std::snprintf(lbl, sizeof(lbl), "Prog8 Lite 4b Base-Only (M=%u)", M);
            CHECK_COS(lbl, lite_ref, l_vec, 0.9999);

            if (M == 64u) {
                run_lin(t_v1, bYv1, true, hm::ModelProfile::Full);
                run_lin(t_v2_full, bYv2Full, true, hm::ModelProfile::Full);
                std::vector<float> v1_i8(static_cast<const float*>([bYv1 contents]),
                                         static_cast<const float*>([bYv1 contents]) + size_t(M) * N);
                std::vector<float> v2_i8(static_cast<const float*>([bYv2Full contents]),
                                         static_cast<const float*>([bYv2Full contents]) + size_t(M) * N);
                CHECK_COS("Prog8 Full vs v1 (M=64, fast_i8)", v1_i8, v2_i8, 0.999999);
            }
        }

        // Indexed GEMV (Full 0-ULP + Lite 4b) & Requant to A4 (indexed + identity)
        {
            const uint32_t M = 4u, U = 37u;
            std::vector<hm::bf16_t> X(size_t(M) * K);
            for (auto& v : X) v = hm::float_to_bf16_rne(nd(rng));
            std::vector<int32_t> rids(U);
            for (uint32_t u = 0; u < U; ++u) rids[u] = static_cast<int32_t>((u * 13u + 5u) % N);

            id<MTLBuffer> bX = make_buf(dev, X.data(), X.size() * 2u);
            id<MTLBuffer> bIds = make_buf(dev, rids.data(), rids.size() * 4u);
            id<MTLBuffer> bYv1 = make_buf(dev, nullptr, size_t(M) * U * 4u);
            id<MTLBuffer> bYv2F = make_buf(dev, nullptr, size_t(M) * U * 4u);
            id<MTLBuffer> bYv2L = make_buf(dev, nullptr, size_t(M) * U * 4u);

            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            kd.encode_affine8_indexed_gemv_f32((__bridge void*)enc, (__bridge void*)bX, 0, t_v1,
                                               (__bridge void*)bIds, 0, (__bridge void*)bYv1, 0, M, U, U, 0, hm::ModelProfile::Full);
            kd.encode_affine8_indexed_gemv_f32((__bridge void*)enc, (__bridge void*)bX, 0, t_v2_full,
                                               (__bridge void*)bIds, 0, (__bridge void*)bYv2F, 0, M, U, U, 0, hm::ModelProfile::Full);
            kd.encode_affine8_indexed_gemv_f32((__bridge void*)enc, (__bridge void*)bX, 0, t_v2_lite,
                                               (__bridge void*)bIds, 0, (__bridge void*)bYv2L, 0, M, U, U, 0, hm::ModelProfile::Lite);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];

            const auto* pv1 = static_cast<const float*>([bYv1 contents]);
            const auto* pf  = static_cast<const float*>([bYv2F contents]);
            const auto* pl  = static_cast<const float*>([bYv2L contents]);
            size_t diffs = 0;
            for (size_t i = 0; i < size_t(M) * U; ++i) {
                if (std::memcmp(&pv1[i], &pf[i], 4) != 0) ++diffs;
            }
            std::printf("  %-44s bit_diffs=%zu / %u\n", "Prog8 Full indexed GEMV vs v1 (M=4, U=37)", diffs, M * U);
            if (diffs != 0) { std::fprintf(stderr, "FAILED Prog8 Full indexed GEMV parity!\n"); std::exit(1); }

            std::vector<float> ref_l(size_t(M) * U, 0.0f);
            for (uint32_t m = 0; m < M; ++m) {
                for (uint32_t u = 0; u < U; ++u) {
                    float acc = 0.0f;
                    for (uint32_t k = 0; k < K; ++k) {
                        acc += hm::bf16_to_float(X[size_t(m) * K + k]) * W_lite_ref[size_t(rids[u]) * K + k];
                    }
                    ref_l[size_t(m) * U + u] = acc;
                }
            }
            std::vector<float> got_l(pl, pl + size_t(M) * U);
            CHECK_COS("Prog8 Lite indexed GEMV 4b (M=4, U=37)", ref_l, got_l, 0.9999);

            // Requant indexed parity (v1 vs v2 prog -> 0 bit diffs in Q4 + SB!)
            id<MTLBuffer> bQ4v1 = make_buf(dev, nullptr, size_t(U) * (K / 2u));
            id<MTLBuffer> bSBv1 = make_buf(dev, nullptr, size_t(U) * (K / 64u) * 4u);
            id<MTLBuffer> bQ4v2 = make_buf(dev, nullptr, size_t(U) * (K / 2u));
            id<MTLBuffer> bSBv2 = make_buf(dev, nullptr, size_t(U) * (K / 64u) * 4u);
            hm::QuantizedAffine4Matrix m1{(__bridge void*)bQ4v1, (__bridge void*)bSBv1, 0, 0, U, K};
            hm::QuantizedAffine4Matrix m2{(__bridge void*)bQ4v2, (__bridge void*)bSBv2, 0, 0, U, K};
            id<MTLCommandBuffer> cb2 = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc2 = [cb2 computeCommandEncoder];
            kd.encode_requant_affine8_to_affine4_indexed((__bridge void*)enc2, t_v1, (__bridge void*)bIds, 0, m1);
            kd.encode_requant_affine8_to_affine4_indexed((__bridge void*)enc2, t_v2_full, (__bridge void*)bIds, 0, m2);
            [enc2 endEncoding];
            [cb2 commit];
            [cb2 waitUntilCompleted];
            if (std::memcmp([bQ4v1 contents], [bQ4v2 contents], size_t(U) * (K / 2u)) != 0 ||
                std::memcmp([bSBv1 contents], [bSBv2 contents], size_t(U) * (K / 64u) * 4u) != 0) {
                std::fprintf(stderr, "FAILED Prog8 indexed requant-to-A4 bit parity!\n");
                std::exit(1);
            }
            std::printf("  %-44s 0 bit diffs (EXACT)\n", "Prog8 indexed requant->A4 vs v1");
        }
    }

    // ---- 4B. Progressive AFFINE6_PROG_G64 MoE (Full 0-ULP vs v1 + Lite 4-bit Base-Only + top_k=8,6,4) ----
    {
        const uint32_t E = 32, H = 256, I = 128;
        std::vector<hm::bf16_t> W_gate_bf(size_t(E) * H), W_sg_bf(H);
        std::vector<hm::bf16_t> W_gu_bf(size_t(E) * 2u * I * H), W_dn_bf(size_t(E) * H * I);
        for (auto& v : W_gate_bf) v = hm::float_to_bf16_rne(nd(rng));
        for (auto& v : W_sg_bf) v = hm::float_to_bf16_rne(nd(rng));
        for (auto& v : W_gu_bf) v = hm::float_to_bf16_rne(nd(rng));
        for (auto& v : W_dn_bf) v = hm::float_to_bf16_rne(nd(rng));

        const size_t gu_rows = size_t(E) * 2u * I;
        const size_t dn_rows = size_t(E) * H;
        const size_t gu_grp = gu_rows * (H / 64u);
        const size_t dn_grp = dn_rows * (I / 64u);

        std::vector<uint8_t> gu_v1_q(gu_grp * 48u), dn_v1_q(dn_grp * 48u);
        std::vector<hm::AffineScaleBias> gu_sb(gu_grp), dn_sb(dn_grp);
        hm::quantize_rows_affine6(W_gu_bf.data(), gu_rows, H, gu_v1_q.data(), gu_sb.data());
        hm::quantize_rows_affine6(W_dn_bf.data(), dn_rows, I, dn_v1_q.data(), dn_sb.data());

        std::vector<uint8_t> gu_base(gu_grp * 32u), gu_delta(gu_grp * 16u);
        std::vector<uint8_t> dn_base(dn_grp * 32u), dn_delta(dn_grp * 16u);
        for (size_t g = 0; g < gu_grp; ++g) {
            hm::repack_affine6_v1_to_prog_group(gu_v1_q.data() + g * 48u, gu_base.data() + g * 32u, gu_delta.data() + g * 16u);
        }
        for (size_t g = 0; g < dn_grp; ++g) {
            hm::repack_affine6_v1_to_prog_group(dn_v1_q.data() + g * 48u, dn_base.data() + g * 32u, dn_delta.data() + g * 16u);
        }

        // Exact CPU 4-bit Lite MoE weight tables for reference
        std::vector<float> gu_lite_ref(gu_rows * H), dn_lite_ref(dn_rows * I);
        for (size_t g = 0; g < gu_grp; ++g) {
            hm::bf16_t tmp[64];
            hm::dequantize_affine6_prog_lite(gu_base.data() + g * 32u, gu_sb[g], tmp);
            for (int i = 0; i < 64; ++i) gu_lite_ref[g * 64u + i] = hm::bf16_to_float(tmp[i]);
        }
        for (size_t g = 0; g < dn_grp; ++g) {
            hm::bf16_t tmp[64];
            hm::dequantize_affine6_prog_lite(dn_base.data() + g * 32u, dn_sb[g], tmp);
            for (int i = 0; i < 64; ++i) dn_lite_ref[g * 64u + i] = hm::bf16_to_float(tmp[i]);
        }

        id<MTLBuffer> bWgate = make_buf(dev, W_gate_bf.data(), W_gate_bf.size() * 2u);
        id<MTLBuffer> bWsg   = make_buf(dev, W_sg_bf.data(), W_sg_bf.size() * 2u);

        auto pack_buf = [&](const std::vector<uint8_t>& qd, const std::vector<hm::AffineScaleBias>& sb, uint64_t& sb_off) {
            sb_off = hm::align_up(qd.size(), 128u);
            id<MTLBuffer> b = make_buf(dev, nullptr, sb_off + sb.size() * 4u);
            std::memcpy([b contents], qd.data(), qd.size());
            std::memcpy(static_cast<uint8_t*>([b contents]) + sb_off, sb.data(), sb.size() * 4u);
            return b;
        };
        uint64_t gu_v1_sbo = 0, dn_v1_sbo = 0, gu_v2_sbo = 0, dn_v2_sbo = 0;
        id<MTLBuffer> bGuV1 = pack_buf(gu_v1_q, gu_sb, gu_v1_sbo);
        id<MTLBuffer> bDnV1 = pack_buf(dn_v1_q, dn_sb, dn_v1_sbo);
        id<MTLBuffer> bGuV2B = pack_buf(gu_base, gu_sb, gu_v2_sbo);
        id<MTLBuffer> bDnV2B = pack_buf(dn_base, dn_sb, dn_v2_sbo);
        id<MTLBuffer> bGuV2D = make_buf(dev, gu_delta.data(), gu_delta.size());
        id<MTLBuffer> bDnV2D = make_buf(dev, dn_delta.data(), dn_delta.size());

        hm::HmqTensorEntry eg{}, esg{}, e_gu_v1{}, e_dn_v1{}, e_gu_v2{}, e_dn_v2{};
        eg.dtype = hm::DType::BF16; eg.shape = {E, H};
        esg.dtype = hm::DType::BF16; esg.shape = {1, H};
        e_gu_v1.dtype = hm::DType::AFFINE6_G64;      e_gu_v1.shape = {E, 2 * I, H};
        e_dn_v1.dtype = hm::DType::AFFINE6_G64;      e_dn_v1.shape = {E, H, I};
        e_gu_v2.dtype = hm::DType::AFFINE6_PROG_G64; e_gu_v2.shape = {E, 2 * I, H};
        e_dn_v2.dtype = hm::DType::AFFINE6_PROG_G64; e_dn_v2.shape = {E, H, I};

        auto make_lt = [](const hm::HmqTensorEntry* e, id<MTLBuffer> b, uint64_t sb_off, id<MTLBuffer> bd = nil) {
            hm::LoadedTensor t{};
            t.entry = e;
            t.mtl_buffer_raw = (__bridge void*)b;
            t.data_offset = 0;
            t.sb_offset = sb_off;
            t.delta_mtl_buffer_raw = bd ? (__bridge void*)bd : nullptr;
            t.delta_offset = 0;
            return t;
        };
        hm::LoadedTensor t_gate    = make_lt(&eg, bWgate, 0);
        hm::LoadedTensor t_sg      = make_lt(&esg, bWsg, 0);
        hm::LoadedTensor t_gu_v1   = make_lt(&e_gu_v1, bGuV1, gu_v1_sbo);
        hm::LoadedTensor t_dn_v1   = make_lt(&e_dn_v1, bDnV1, dn_v1_sbo);
        hm::LoadedTensor t_gu_v2_f = make_lt(&e_gu_v2, bGuV2B, gu_v2_sbo, bGuV2D);
        hm::LoadedTensor t_dn_v2_f = make_lt(&e_dn_v2, bDnV2B, dn_v2_sbo, bDnV2D);
        // NULL delta buffer for Lite proves ZERO W_delta reads!
        hm::LoadedTensor t_gu_v2_l = make_lt(&e_gu_v2, bGuV2B, gu_v2_sbo, nil);
        hm::LoadedTensor t_dn_v2_l = make_lt(&e_dn_v2, bDnV2B, dn_v2_sbo, nil);

        auto run_moe = [&](uint32_t M, uint32_t topk,
                           const std::vector<hm::bf16_t>& X,
                           const std::vector<hm::bf16_t>& Sh,
                           const hm::LoadedTensor& gu,
                           const hm::LoadedTensor& dn,
                           hm::ModelProfile prof) -> std::vector<float> {
            id<MTLBuffer> bX = make_buf(dev, X.data(), X.size() * 2u);
            id<MTLBuffer> bSh = make_buf(dev, Sh.data(), Sh.size() * 2u);
            id<MTLBuffer> bLogits = make_buf(dev, nullptr, M * E * 4u);
            id<MTLBuffer> bTopkIds = make_buf(dev, nullptr, M * 8u * 2u);
            id<MTLBuffer> bTopkW = make_buf(dev, nullptr, M * 8u * 4u);
            id<MTLBuffer> bSgOut = make_buf(dev, nullptr, M * 4u);
            id<MTLBuffer> bOffsets = make_buf(dev, nullptr, 257u * 4u);
            id<MTLBuffer> bSortedSlot = make_buf(dev, nullptr, M * 8u * 4u);
            id<MTLBuffer> bSortedW = make_buf(dev, nullptr, M * 8u * 4u);
            id<MTLBuffer> bActGemv = make_buf(dev, nullptr, 256u * 4u);
            id<MTLBuffer> bActNax = make_buf(dev, nullptr, 256u * 4u);
            id<MTLBuffer> bIndirect = make_buf(dev, nullptr, 12u * 4u);
            id<MTLBuffer> bMid = make_buf(dev, nullptr, M * 8u * I * 2u);
            id<MTLBuffer> bSlotOut = make_buf(dev, nullptr, M * 8u * H * 2u);
            id<MTLBuffer> bY = make_buf(dev, nullptr, M * H * 2u);
            hm::MoeScratchBuffers sc{
                (__bridge void*)bLogits, (__bridge void*)bTopkIds, (__bridge void*)bTopkW,
                (__bridge void*)bSgOut, (__bridge void*)bOffsets, (__bridge void*)bSortedSlot,
                (__bridge void*)bSortedW, (__bridge void*)bActGemv, (__bridge void*)bActNax,
                (__bridge void*)bIndirect, (__bridge void*)bMid, (__bridge void*)bSlotOut
            };
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            kd.encode_moe_block((__bridge void*)enc, (__bridge void*)bX, 0,
                                t_gate, t_sg, gu, dn,
                                (__bridge void*)bSh, 0, (__bridge void*)bY, 0,
                                sc, M, H, I, E, /*nax_thresh=*/8u, topk, prof);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if ([cb status] != MTLCommandBufferStatusCompleted) {
                std::fprintf(stderr, "FAILED prog MoE CB (M=%u, topk=%u)!\n", M, topk);
                std::exit(1);
            }
            const auto* yp = static_cast<const hm::bf16_t*>([bY contents]);
            std::vector<float> out(size_t(M) * H);
            for (size_t i = 0; i < out.size(); ++i) out[i] = hm::bf16_to_float(yp[i]);
            return out;
        };

        auto cpu_moe_lite_ref = [&](uint32_t M, uint32_t topk,
                                    const std::vector<hm::bf16_t>& X,
                                    const std::vector<hm::bf16_t>& Sh) {
            std::vector<float> ref(size_t(M) * H, 0.0f);
            for (uint32_t m = 0; m < M; ++m) {
                std::vector<float> logits(E);
                float max_l = -1e30f;
                for (uint32_t e = 0; e < E; ++e) {
                    float acc = 0.0f;
                    for (uint32_t k = 0; k < H; ++k) {
                        acc += hm::bf16_to_float(X[size_t(m) * H + k]) * hm::bf16_to_float(W_gate_bf[size_t(e) * H + k]);
                    }
                    logits[e] = acc;
                    max_l = std::max(max_l, acc);
                }
                float sum_e = 0.0f;
                std::vector<float> probs(E);
                for (uint32_t e = 0; e < E; ++e) { probs[e] = std::exp(logits[e] - max_l); sum_e += probs[e]; }
                for (uint32_t e = 0; e < E; ++e) probs[e] /= sum_e;
                std::vector<uint32_t> order(E);
                std::iota(order.begin(), order.end(), 0u);
                std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return probs[a] > probs[b]; });
                float wsum = 0.0f;
                for (uint32_t r = 0; r < topk; ++r) wsum += probs[order[r]];
                float sg_dot = 0.0f;
                for (uint32_t k = 0; k < H; ++k) {
                    sg_dot += hm::bf16_to_float(X[size_t(m) * H + k]) * hm::bf16_to_float(W_sg_bf[k]);
                }
                const float sg = cpu_sigmoid(sg_dot);
                for (uint32_t r = 0; r < topk; ++r) {
                    const uint32_t e = order[r];
                    const float rw = probs[e] / wsum;
                    std::vector<float> mid(I);
                    for (uint32_t j = 0; j < I; ++j) {
                        float gv = 0.0f, uv = 0.0f;
                        const float* wg = gu_lite_ref.data() + (size_t(e) * 2u * I + j) * H;
                        const float* wu = gu_lite_ref.data() + (size_t(e) * 2u * I + I + j) * H;
                        for (uint32_t k = 0; k < H; ++k) {
                            const float xv = hm::bf16_to_float(X[size_t(m) * H + k]);
                            gv += xv * wg[k];
                            uv += xv * wu[k];
                        }
                        mid[j] = cpu_silu(gv) * uv;
                    }
                    for (uint32_t d = 0; d < H; ++d) {
                        float acc = 0.0f;
                        const float* wd = dn_lite_ref.data() + (size_t(e) * H + d) * I;
                        for (uint32_t j = 0; j < I; ++j) acc += mid[j] * wd[j];
                        ref[size_t(m) * H + d] += acc * rw;
                    }
                }
                for (uint32_t d = 0; d < H; ++d) {
                    ref[size_t(m) * H + d] += sg * hm::bf16_to_float(Sh[size_t(m) * H + d]);
                }
            }
            return ref;
        };

        for (uint32_t M : {1u, 4u, 48u}) {
            std::vector<hm::bf16_t> X(size_t(M) * H), Sh(size_t(M) * H);
            for (auto& v : X) v = hm::float_to_bf16_rne(nd(rng));
            for (auto& v : Sh) v = hm::float_to_bf16_rne(nd(rng));

            auto y_v1 = run_moe(M, 8u, X, Sh, t_gu_v1, t_dn_v1, hm::ModelProfile::Full);
            auto y_v2f = run_moe(M, 8u, X, Sh, t_gu_v2_f, t_dn_v2_f, hm::ModelProfile::Full);
            char lbl[96];
            std::snprintf(lbl, sizeof(lbl), "Prog6 MoE Full vs v1 (M=%u, top_k=8)", M);
            CHECK_COS(lbl, y_v1, y_v2f, 0.99999);
            if (M <= 4u) {
                size_t bd = 0;
                for (size_t i = 0; i < y_v1.size(); ++i) if (y_v1[i] != y_v2f[i]) ++bd;
                if (bd != 0) {
                    std::fprintf(stderr, "FAILED %s: expected 0 bit diffs at M=%u, got %zu!\n", lbl, M, bd);
                    std::exit(1);
                }
            }

            for (uint32_t tk : {8u, 6u, 4u}) {
                auto y_v2l = run_moe(M, tk, X, Sh, t_gu_v2_l, t_dn_v2_l, hm::ModelProfile::Lite);
                auto ref_l = cpu_moe_lite_ref(M, tk, X, Sh);
                std::snprintf(lbl, sizeof(lbl), "Prog6 MoE Lite 4b (M=%u, top_k=%u)", M, tk);
                CHECK_COS(lbl, ref_l, y_v2l, (M >= 8u) ? 0.9985 : 0.9995);
            }
        }
    }
}

static void test_rht_lloydmax_moe_kernels(hm::MetalContext& ctx) {
    std::printf("[M1 Test 6] RHT-64 + Lloyd-Max 3-bit / 2b3b Low-RAM MoE Kernels (GEMV + NAX i8)\n");
    id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx.mtl_device_raw();
    id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)ctx.mtl_queue_raw();
    hm::KernelDispatcher kd(ctx);

    std::mt19937 rng(314159);
    std::normal_distribution<float> nd(0.0f, 0.35f);

    // 6A. Verify hm_rht64_bf16 (out-of-place & in-place) against exact CPU rht_sign + fwht64_inplace
    {
        const uint32_t M = 17, K = 512;
        const uint32_t seed = hm::rht_seed_for_layer(19);
        std::vector<hm::bf16_t> src(size_t(M) * K);
        for (auto& v : src) v = hm::float_to_bf16_rne(nd(rng));

        std::vector<float> ref(size_t(M) * K);
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t k0 = 0; k0 < K; k0 += 64u) {
                float blk[64];
                for (uint32_t i = 0; i < 64u; ++i) {
                    blk[i] = hm::bf16_to_float(src[size_t(m) * K + k0 + i]) * hm::rht_sign(seed, k0 + i);
                }
                hm::fwht64_inplace(blk);
                for (uint32_t i = 0; i < 64u; ++i) {
                    ref[size_t(m) * K + k0 + i] = hm::bf16_to_float(hm::float_to_bf16_rne(blk[i]));
                }
            }
        }

        id<MTLBuffer> bSrc = make_buf(dev, src.data(), src.size() * 2u);
        id<MTLBuffer> bDst = make_buf(dev, nullptr, src.size() * 2u);
        id<MTLBuffer> bInplace = make_buf(dev, src.data(), src.size() * 2u);
        struct Rht64Args { uint32_t num_rows, K, seed, _pad; } a{M, K, seed, 0u};

        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>)ctx.mtl_pipeline_raw("hm_rht64_bf16");
        [enc setComputePipelineState:pso];
        [enc setBuffer:bSrc offset:0 atIndex:0];
        [enc setBuffer:bDst offset:0 atIndex:1];
        [enc setBytes:&a length:sizeof(a) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(K >> 6u, M, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

        [enc setBuffer:bInplace offset:0 atIndex:0];
        [enc setBuffer:bInplace offset:0 atIndex:1];
        [enc setBytes:&a length:sizeof(a) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(K >> 6u, M, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        const auto* dp = static_cast<const hm::bf16_t*>([bDst contents]);
        const auto* ip = static_cast<const hm::bf16_t*>([bInplace contents]);
        std::vector<float> got_oop(ref.size()), got_inp(ref.size());
        for (size_t i = 0; i < ref.size(); ++i) {
            got_oop[i] = hm::bf16_to_float(dp[i]);
            got_inp[i] = hm::bf16_to_float(ip[i]);
        }
        CHECK_COS("hm_rht64_bf16 out-of-place vs CPU", ref, got_oop, 0.99999);
        CHECK_COS("hm_rht64_bf16 in-place vs CPU", ref, got_inp, 0.99999);
    }

    // 6B. End-to-end 5-stage MoE parity for BOTH 3b (LM3+LM3) and 2b3b (LM2 gate_up + LM3 down)
    //     across M=1 (GEMV cnt=1), M=4 (GEMV cnt>1), M=16 (GEMV + NAX BM=16), M=48 (GEMV + NAX BM=64)!
    for (bool mixed_2b3b : {false, true}) {
        const uint32_t E = 32, H = 512, I = 128;
        const uint32_t seed = hm::rht_seed_for_layer(mixed_2b3b ? 11u : 5u);
        const hm::DType gu_dt = mixed_2b3b ? hm::DType::RHT_LM2_G64 : hm::DType::RHT_LM3_G64;
        const hm::DType dn_dt = hm::DType::RHT_LM3_G64;
        const size_t gu_grp_b = mixed_2b3b ? hm::kAffine2GroupBytes : hm::kRhtLm3GroupBytes;
        const size_t dn_grp_b = hm::kRhtLm3GroupBytes;

        std::vector<hm::bf16_t> W_gate_bf(size_t(E) * H), W_sg_bf(H);
        std::vector<hm::bf16_t> W_gu_bf(size_t(E) * 2u * I * H);
        std::vector<hm::bf16_t> W_dn_bf(size_t(E) * H * I);
        for (auto& v : W_gate_bf) v = hm::float_to_bf16_rne(nd(rng) * 0.25f);
        for (auto& v : W_sg_bf) v = hm::float_to_bf16_rne(nd(rng) * 0.25f);
        for (auto& v : W_gu_bf) v = hm::float_to_bf16_rne(nd(rng) * 0.25f);
        for (auto& v : W_dn_bf) v = hm::float_to_bf16_rne(nd(rng) * 0.25f);

        const size_t gu_rows = size_t(E) * 2u * I;
        const size_t dn_rows = size_t(E) * H;
        const size_t gu_n_grp = H / 64u;
        const size_t dn_n_grp = I / 64u;

        std::vector<uint8_t> gu_q(gu_rows * gu_n_grp * gu_grp_b);
        std::vector<hm::bf16_t> gu_sc(gu_rows * gu_n_grp);
        std::vector<uint8_t> dn_q(dn_rows * dn_n_grp * dn_grp_b);
        std::vector<hm::bf16_t> dn_sc(dn_rows * dn_n_grp);

        if (mixed_2b3b) {
            hm::quantize_rows_rht_lm2(W_gu_bf.data(), gu_rows, H, seed, gu_q.data(), gu_sc.data());
        } else {
            hm::quantize_rows_rht_lm3(W_gu_bf.data(), gu_rows, H, seed, gu_q.data(), gu_sc.data());
        }
        hm::quantize_rows_rht_lm3(W_dn_bf.data(), dn_rows, I, seed, dn_q.data(), dn_sc.data());

        // Dequantized rotated-domain float weights for exact CPU reference
        std::vector<float> gu_rot_ref(gu_rows * H);
        for (size_t r = 0; r < gu_rows; ++r) {
            for (size_t g = 0; g < gu_n_grp; ++g) {
                const size_t gi = r * gu_n_grp + g;
                if (mixed_2b3b) {
                    hm::dequantize_rht_lm2_group_rot(gu_q.data() + gi * gu_grp_b, gu_sc[gi], gu_rot_ref.data() + r * H + g * 64u);
                } else {
                    hm::dequantize_rht_lm3_group_rot(gu_q.data() + gi * gu_grp_b, gu_sc[gi], gu_rot_ref.data() + r * H + g * 64u);
                }
            }
        }
        std::vector<float> dn_rot_ref(dn_rows * I);
        for (size_t r = 0; r < dn_rows; ++r) {
            for (size_t g = 0; g < dn_n_grp; ++g) {
                const size_t gi = r * dn_n_grp + g;
                hm::dequantize_rht_lm3_group_rot(dn_q.data() + gi * dn_grp_b, dn_sc[gi], dn_rot_ref.data() + r * I + g * 64u);
            }
        }

        auto pack_buf = [&](const std::vector<uint8_t>& qbytes, const std::vector<hm::bf16_t>& sc, uint64_t& sb_off_out) {
            const uint64_t sbo = (qbytes.size() + 63ull) & ~63ull;
            sb_off_out = sbo;
            std::vector<uint8_t> combined(sbo + sc.size() * sizeof(hm::bf16_t), 0);
            std::memcpy(combined.data(), qbytes.data(), qbytes.size());
            std::memcpy(combined.data() + sbo, sc.data(), sc.size() * sizeof(hm::bf16_t));
            return make_buf(dev, combined.data(), combined.size());
        };
        uint64_t gu_sbo = 0, dn_sbo = 0;
        id<MTLBuffer> bGu = pack_buf(gu_q, gu_sc, gu_sbo);
        id<MTLBuffer> bDn = pack_buf(dn_q, dn_sc, dn_sbo);
        id<MTLBuffer> bGate = make_buf(dev, W_gate_bf.data(), W_gate_bf.size() * 2u);
        id<MTLBuffer> bSg = make_buf(dev, W_sg_bf.data(), W_sg_bf.size() * 2u);

        hm::HmqTensorEntry e_gate, e_sg, e_gu, e_dn;
        e_gate.dtype = hm::DType::BF16; e_gate.shape = {E, H};
        e_sg.dtype = hm::DType::BF16; e_sg.shape = {1, H};
        e_gu.dtype = gu_dt; e_gu.shape = {E, 2u * I, H}; e_gu.rht_seed = seed;
        e_dn.dtype = dn_dt; e_dn.shape = {E, H, I}; e_dn.rht_seed = seed;

        auto make_lt = [](const hm::HmqTensorEntry* e, id<MTLBuffer> b, uint64_t sbo) {
            hm::LoadedTensor t;
            t.entry = e;
            t.mtl_buffer_raw = (__bridge void*)b;
            t.data_offset = 0;
            t.sb_offset = sbo;
            return t;
        };
        hm::LoadedTensor t_gate = make_lt(&e_gate, bGate, 0);
        hm::LoadedTensor t_sg = make_lt(&e_sg, bSg, 0);
        hm::LoadedTensor t_gu = make_lt(&e_gu, bGu, gu_sbo);
        hm::LoadedTensor t_dn = make_lt(&e_dn, bDn, dn_sbo);

        auto cpu_rht_vec = [&](const std::vector<float>& in, uint32_t dim) {
            std::vector<float> out(dim);
            for (uint32_t k0 = 0; k0 < dim; k0 += 64u) {
                float blk[64];
                for (uint32_t i = 0; i < 64u; ++i) blk[i] = in[k0 + i] * hm::rht_sign(seed, k0 + i);
                hm::fwht64_inplace(blk);
                for (uint32_t i = 0; i < 64u; ++i) out[k0 + i] = hm::bf16_to_float(hm::float_to_bf16_rne(blk[i]));
            }
            return out;
        };

        for (uint32_t M : {1u, 4u, 16u, 48u}) {
            std::vector<hm::bf16_t> X(size_t(M) * H), Sh(size_t(M) * H);
            for (auto& v : X) v = hm::float_to_bf16_rne(nd(rng));
            for (auto& v : Sh) v = hm::float_to_bf16_rne(nd(rng));

            // Exact CPU reference
            std::vector<float> ref(size_t(M) * H, 0.0f);
            for (uint32_t m = 0; m < M; ++m) {
                std::vector<float> xv(H);
                for (uint32_t k = 0; k < H; ++k) xv[k] = hm::bf16_to_float(X[size_t(m) * H + k]);
                std::vector<float> xrot = cpu_rht_vec(xv, H);

                std::vector<float> logits(E);
                float max_l = -1e30f;
                for (uint32_t e = 0; e < E; ++e) {
                    float acc = 0.0f;
                    for (uint32_t k = 0; k < H; ++k) acc += xv[k] * hm::bf16_to_float(W_gate_bf[size_t(e) * H + k]);
                    logits[e] = acc;
                    max_l = std::max(max_l, acc);
                }
                float sum_e = 0.0f;
                std::vector<float> probs(E);
                for (uint32_t e = 0; e < E; ++e) { probs[e] = std::exp(logits[e] - max_l); sum_e += probs[e]; }
                for (uint32_t e = 0; e < E; ++e) probs[e] /= sum_e;
                std::vector<uint32_t> order(E);
                std::iota(order.begin(), order.end(), 0u);
                std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return probs[a] > probs[b]; });
                float wsum = 0.0f;
                for (uint32_t r = 0; r < 8u; ++r) wsum += probs[order[r]];
                float sg_dot = 0.0f;
                for (uint32_t k = 0; k < H; ++k) sg_dot += xv[k] * hm::bf16_to_float(W_sg_bf[k]);
                const float sg = cpu_sigmoid(sg_dot);

                for (uint32_t r = 0; r < 8u; ++r) {
                    const uint32_t e = order[r];
                    const float rw = probs[e] / wsum;
                    std::vector<float> mid(I);
                    for (uint32_t j = 0; j < I; ++j) {
                        float gv = 0.0f, uv = 0.0f;
                        const float* wg = gu_rot_ref.data() + (size_t(e) * 2u * I + j) * H;
                        const float* wu = gu_rot_ref.data() + (size_t(e) * 2u * I + I + j) * H;
                        for (uint32_t k = 0; k < H; ++k) { gv += xrot[k] * wg[k]; uv += xrot[k] * wu[k]; }
                        mid[j] = hm::bf16_to_float(hm::float_to_bf16_rne(cpu_silu(gv) * uv));
                    }
                    std::vector<float> mrot = cpu_rht_vec(mid, I);
                    for (uint32_t d = 0; d < H; ++d) {
                        float acc = 0.0f;
                        const float* wd = dn_rot_ref.data() + (size_t(e) * H + d) * I;
                        for (uint32_t j = 0; j < I; ++j) acc += mrot[j] * wd[j];
                        ref[size_t(m) * H + d] += acc * rw;
                    }
                }
                for (uint32_t d = 0; d < H; ++d) {
                    ref[size_t(m) * H + d] += sg * hm::bf16_to_float(Sh[size_t(m) * H + d]);
                }
            }

            id<MTLBuffer> bX = make_buf(dev, X.data(), X.size() * 2u);
            id<MTLBuffer> bSh = make_buf(dev, Sh.data(), Sh.size() * 2u);
            id<MTLBuffer> bLogits = make_buf(dev, nullptr, M * E * 4u);
            id<MTLBuffer> bTopkIds = make_buf(dev, nullptr, M * 8u * 2u);
            id<MTLBuffer> bTopkW = make_buf(dev, nullptr, M * 8u * 4u);
            id<MTLBuffer> bSgOut = make_buf(dev, nullptr, M * 4u);
            id<MTLBuffer> bOffsets = make_buf(dev, nullptr, 257u * 4u);
            id<MTLBuffer> bSortedSlot = make_buf(dev, nullptr, M * 8u * 4u);
            id<MTLBuffer> bSortedW = make_buf(dev, nullptr, M * 8u * 4u);
            id<MTLBuffer> bActGemv = make_buf(dev, nullptr, 256u * 4u);
            id<MTLBuffer> bActNax = make_buf(dev, nullptr, 256u * 4u);
            id<MTLBuffer> bIndirect = make_buf(dev, nullptr, 12u * 4u);
            id<MTLBuffer> bMid = make_buf(dev, nullptr, M * 8u * I * 2u);
            id<MTLBuffer> bSlotOut = make_buf(dev, nullptr, M * 8u * H * 2u);
            id<MTLBuffer> bY = make_buf(dev, nullptr, M * H * 2u);
            hm::MoeScratchBuffers sc{
                (__bridge void*)bLogits, (__bridge void*)bTopkIds, (__bridge void*)bTopkW,
                (__bridge void*)bSgOut, (__bridge void*)bOffsets, (__bridge void*)bSortedSlot,
                (__bridge void*)bSortedW, (__bridge void*)bActGemv, (__bridge void*)bActNax,
                (__bridge void*)bIndirect, (__bridge void*)bMid, (__bridge void*)bSlotOut
            };

            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            kd.encode_moe_block((__bridge void*)enc, (__bridge void*)bX, 0,
                                t_gate, t_sg, t_gu, t_dn,
                                (__bridge void*)bSh, 0, (__bridge void*)bY, 0,
                                sc, M, H, I, E, /*nax_thresh=*/4u, 8u, hm::ModelProfile::Full);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if ([cb status] != MTLCommandBufferStatusCompleted) {
                std::fprintf(stderr, "FAILED RHT MoE CB (mixed=%d, M=%u)!\n", mixed_2b3b ? 1 : 0, M);
                std::exit(1);
            }
            const auto* yp = static_cast<const hm::bf16_t*>([bY contents]);
            std::vector<float> got(size_t(M) * H);
            for (size_t i = 0; i < got.size(); ++i) got[i] = hm::bf16_to_float(yp[i]);

            char lbl[96];
            std::snprintf(lbl, sizeof(lbl), "RHT-LM MoE %s (M=%u, nax_thresh=4)",
                          mixed_2b3b ? "2b3b" : "3b", M);
            CHECK_COS(lbl, ref, got, (M >= 4u) ? 0.9985 : 0.9999);
        }
    }
}

int main(int argc, char** argv) {
    bool do_bench = false;
    std::string model_dir;
    if (const char* env_dir = std::getenv("HM_TEST_QWEN4_DIR"); env_dir && env_dir[0] != '\0') {
        model_dir = env_dir;
    }
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--bench") do_bench = true;
        else if (a == "--model" && i + 1 < argc) model_dir = argv[++i];
    }

    try {
        hm::MetalContext ctx;
        test_engine2_dense(ctx);

        std::printf("[M1 Test 2] Engine 1 — Full 5-Stage Deduplicated Fused MoE (Affine 6b & 8b)\n");
        test_engine1_moe(ctx, true, 1, 8);
        test_engine1_moe(ctx, true, 4, 8);
        test_engine1_moe(ctx, true, 48, 8);  // Mixed GEMV (cold experts) + NAX i8 (hot experts)!
        test_engine1_moe(ctx, false, 4, 8);
        test_engine1_moe(ctx, false, 48, 8);
        test_engine1_moe_k512_parity(ctx, true);
        test_engine1_moe_k512_parity(ctx, false);

        test_engine3_hc_and_gdn(ctx);
        test_engine3_hc_fused(ctx);
        test_engine3_gdn_wy_prefill(ctx);
        test_progressive_v2_kernels(ctx);
        test_rht_lloydmax_moe_kernels(ctx);
        std::printf("[test_m1_kernels] ALL ACCURACY TESTS PASSED!\n");

        if (do_bench) {
            run_m5max_benchmarks(ctx, model_dir);
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[test_m1_kernels] EXCEPTION: %s\n", e.what());
        return 1;
    }
}
