#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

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
                [enc dispatchThreadgroups:MTLSizeMake((N + 3) / 4, 1, 1)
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
    // Stage 5: Deterministic gather + shared_gate * shared_out
    {
        MoeGatherArgs ga{M, H, TOPK, 1u};
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)ctx.mtl_pipeline_raw("hm_moe_gather_add_shared")];
        [enc setBuffer:bSlotOut offset:0 atIndex:0];
        [enc setBuffer:bShOut offset:0 atIndex:1];
        [enc setBuffer:bSgOut offset:0 atIndex:2];
        [enc setBuffer:bY offset:0 atIndex:3];
        [enc setBytes:&ga length:sizeof(ga) atIndex:4];
        [enc dispatchThreads:MTLSizeMake(H, M, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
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
                        [enc dispatchThreadgroups:MTLSizeMake(N / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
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

                [enc setComputePipelineState:pGather];
                [enc setBuffer:bSlotOut offset:0 atIndex:0];
                [enc setBuffer:bShOut offset:0 atIndex:1];
                [enc setBuffer:bSgOut offset:0 atIndex:2];
                [enc setBuffer:bY offset:0 atIndex:3];
                [enc setBytes:&ga length:sizeof(ga) atIndex:4];
                [enc dispatchThreads:MTLSizeMake(H, M, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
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

    // 3. Engine 3 Real-Model 30-Layer GDN (conv1d + delta_recurrent + rmsnorm_gated) at M=1 and M=4
    auto bench_gdn = [&](uint32_t M, int iters) {
        const uint32_t CONV_DIM = 8192, QKVZ_DIM = 12288, Z_DIM = 4096, NV = 32, NK = 16, HD = 128;
        id<MTLBuffer> bQkvz = make_buf(dev, nullptr, size_t(M) * QKVZ_DIM * 2);
        id<MTLBuffer> bQkvC = make_buf(dev, nullptr, size_t(M) * CONV_DIM * 2);
        id<MTLBuffer> bAB = make_buf(dev, nullptr, size_t(M) * 64 * 2);
        id<MTLBuffer> bCore = make_buf(dev, nullptr, size_t(M) * Z_DIM * 2);
        id<MTLBuffer> bOut = make_buf(dev, nullptr, size_t(M) * Z_DIM * 2);
        // 30 distinct layer states (60 MiB FP32 + 1.4 MiB conv states) so every layer hits cold DRAM!
        id<MTLBuffer> bS30 = make_buf(dev, nullptr, 30ull * NV * HD * HD * 4);
        id<MTLBuffer> bCst30 = make_buf(dev, nullptr, 30ull * CONV_DIM * 3 * 2);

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
        id<MTLComputePipelineState> pDelta = (__bridge id<MTLComputePipelineState>)ctx.mtl_pipeline_raw("hm_gdn_delta_recurrent");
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
        std::printf("  [Engine 3] 30L GDN (conv+delta+norm) M=%-3u          : %6.2f ms | %5.1f GB/s state R+W\n",
                    M, ms, gbps);
    };

    bench_gdn(1, 10);
    bench_gdn(4, 10);
}

int main(int argc, char** argv) {
    bool do_bench = false;
    std::string model_dir = "/Users/kacper/dev/models/Qwen4-35B-A3B-HeavyMetal-6b8b";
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

        test_engine3_hc_and_gdn(ctx);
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
