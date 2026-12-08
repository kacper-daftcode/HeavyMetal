#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "hm/loader.hpp"
#include "hm/metal_context.hpp"
#include "hm/vision.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

struct VitLayerNormArgs { uint32_t S, D; float eps; uint32_t _pad; };
struct VitLinearArgs { uint32_t M, N, K, act_type, has_bias, has_residual, _p0, _p1; };
struct VitPosEmbedArgs { uint32_t S, D, _p0, _p1; };
struct VitQkvRopeArgs { uint32_t S, num_heads, head_dim, _pad; };
struct VitAttnArgs { uint32_t total_S, num_heads, head_dim, num_segments; float scale; uint32_t _p0, _p1, _p2; };
struct VitMergeArgs { uint32_t num_merged, D, merge_unit, _pad; };

double cosine_sim(const std::vector<float>& a, const std::vector<float>& b, float& max_abs) {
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

std::vector<float> bf16_vec_to_f32(const std::vector<hm::bf16_t>& v) {
    std::vector<float> out(v.size());
    for (size_t i = 0; i < v.size(); ++i) out[i] = hm::bf16_to_float(v[i]);
    return out;
}

float cpu_gelu_tanh(float x) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    return 0.5f * x * (1.0f + std::tanh(kSqrt2OverPi * (x + 0.044715f * x * x * x)));
}

float cpu_gelu_exact(float x) {
    return 0.5f * x * (1.0f + std::erff(x * 0.7071067811865475f));
}

#define CHECK_TRUE(cond, msg)                                                           \
    do {                                                                                \
        if (!(cond)) {                                                                  \
            std::fprintf(stderr, "FAILED [%s:%d]: %s\n", __FILE__, __LINE__, (msg));    \
            std::exit(1);                                                               \
        }                                                                               \
    } while (0)

#define CHECK_COS(label, ref, got, min_cos)                                                     \
    do {                                                                                        \
        float _max_err = 0.0f;                                                                  \
        double _cos = cosine_sim((ref), (got), _max_err);                                       \
        std::printf("  %-46s cos=%.7f  max_err=%.5f\n", (label), _cos, _max_err);               \
        if (_cos < (min_cos) || std::isnan(_cos)) {                                             \
            std::fprintf(stderr, "FAILED %s: cos=%.7f < %.7f\n", (label), _cos, (min_cos));     \
            std::exit(1);                                                                       \
        }                                                                                       \
    } while (0)

id<MTLBuffer> make_buf(id<MTLDevice> dev, const void* data, size_t nbytes) {
    if (data) return [dev newBufferWithBytes:data length:nbytes options:MTLResourceStorageModeShared];
    return [dev newBufferWithLength:std::max<size_t>(nbytes, 16) options:MTLResourceStorageModeShared];
}

// Deterministic synthetic RGB gradient + geometric pattern (reproducible in Python)
std::vector<uint8_t> make_synthetic_rgb(int32_t width, int32_t height) {
    std::vector<uint8_t> rgb(static_cast<size_t>(width) * height * 3ull);
    for (int32_t y = 0; y < height; ++y) {
        for (int32_t x = 0; x < width; ++x) {
            const size_t idx = (static_cast<size_t>(y) * width + x) * 3ull;
            const uint8_t r = static_cast<uint8_t>((x * 255) / std::max(width - 1, 1));
            const uint8_t g = static_cast<uint8_t>((y * 255) / std::max(height - 1, 1));
            const uint8_t b = static_cast<uint8_t>(((x * 7 + y * 13) % 256));
            rgb[idx + 0] = r;
            rgb[idx + 1] = g;
            rgb[idx + 2] = b;
        }
    }
    return rgb;
}

// ============================================================================
// Test 1: Smart Resize, ImageIO PNG Decode Round-Trip & Bicubic Resize
// ============================================================================
void test_image_io_and_resize() {
    std::printf("[Vision Test 1] ImageIO PNG Decode, Smart Resize & Bicubic\n");

    auto [h1, w1] = hm::smart_resize(448, 448);
    CHECK_TRUE(h1 == 448 && w1 == 448, "smart_resize(448, 448) != (448, 448)");

    auto [h2, w2] = hm::smart_resize(1024, 1024);
    CHECK_TRUE(h2 == 1024 && w2 == 1024, "smart_resize(1024, 1024) != (1024, 1024)");

    // 224*224 = 50176 < min_pixels(65536) -> scales up to 256x256
    auto [h3, w3] = hm::smart_resize(224, 224);
    CHECK_TRUE(h3 == 256 && w3 == 256, "smart_resize(224, 224) != (256, 256)");

    auto [h4, w4] = hm::smart_resize(500, 300);
    CHECK_TRUE(h4 == 512 && w4 == 288, "smart_resize(500, 300) != (512, 288)");

    auto [h5, w5] = hm::smart_resize(6000, 4000);
    CHECK_TRUE((h5 % 32 == 0) && (w5 % 32 == 0) && int64_t(h5) * w5 <= 16777216,
               "smart_resize(6000, 4000) bounds");

    // Bit-exact PNG encode -> decode round-trip via native ImageIO/CoreGraphics
    const int32_t W = 128, H = 96;
    auto orig_rgb = make_synthetic_rgb(W, H);
    auto png_bytes = hm::encode_image_png(orig_rgb.data(), W, H);
    CHECK_TRUE(png_bytes.size() > 64, "PNG output unexpectedly small");

    hm::DecodedImage dec = hm::decode_image_bytes(png_bytes.data(), png_bytes.size());
    CHECK_TRUE(dec.width == W && dec.height == H, "Decoded PNG dimensions mismatch");
    size_t diff_px = 0;
    for (size_t i = 0; i < orig_rgb.size(); ++i) {
        if (dec.rgb[i] != orig_rgb[i]) ++diff_px;
    }
    std::printf("  PNG round-trip (%dx%d, %zu B): pixel_diffs=%zu\n", W, H, png_bytes.size(), diff_px);
    CHECK_TRUE(diff_px == 0, "PNG round-trip not bit-exact");

    // Bicubic resize sanity
    hm::DecodedImage resized = hm::resize_rgb_bicubic(orig_rgb.data(), W, H, 64, 64);
    CHECK_TRUE(resized.width == 64 && resized.height == 64 && resized.rgb.size() == 64 * 64 * 3,
               "Bicubic resize output shape mismatch");
    std::printf("  smart_resize & ImageIO PASS\n");
}

// ============================================================================
// Test 2: 3D MRoPE Position IDs (Exact Match to Qwen4MoeModel.get_rope_index)
// ============================================================================
void test_mrope_positions() {
    std::printf("[Vision Test 2] 3D MRoPE compute_mrope_positions\n");

    // Case A: Single image (1, 4, 4) -> 4 merged tokens surrounded by text + vision_start/end
    // Verified directly against Qwen4MoeModel.get_rope_index:
    //   t: [0, 1, 2, 3, 4, 4, 4, 4, 6, 7, 8]
    //   h: [0, 1, 2, 3, 4, 4, 5, 5, 6, 7, 8]
    //   w: [0, 1, 2, 3, 4, 5, 4, 5, 6, 7, 8]
    //   delta: -2
    std::vector<int32_t> unexpanded = {10, 20, 30, 248053, 248056, 248054, 40, 50};
    std::vector<hm::GridTHW> grids_a = {{1, 4, 4}};
    auto expanded = hm::expand_image_pad_tokens(unexpanded, grids_a);
    CHECK_TRUE(expanded.size() == 11, "expand_image_pad_tokens length mismatch");

    auto pos_a = hm::compute_mrope_positions(expanded, grids_a);
    const std::vector<int32_t> exp_t_a = {0, 1, 2, 3, 4, 4, 4, 4, 6, 7, 8};
    const std::vector<int32_t> exp_h_a = {0, 1, 2, 3, 4, 4, 5, 5, 6, 7, 8};
    const std::vector<int32_t> exp_w_a = {0, 1, 2, 3, 4, 5, 4, 5, 6, 7, 8};
    CHECK_TRUE(pos_a.pos_t == exp_t_a, "Case A pos_t mismatch");
    CHECK_TRUE(pos_a.pos_h == exp_h_a, "Case A pos_h mismatch");
    CHECK_TRUE(pos_a.pos_w == exp_w_a, "Case A pos_w mismatch");
    CHECK_TRUE(pos_a.rope_delta == -2, "Case A rope_delta != -2");

    // Case B: Multi-image non-square: (1, 6, 4) -> 6 tokens, (1, 4, 8) -> 8 tokens
    // Verified directly against Qwen4MoeModel.get_rope_index:
    //   delta: -7
    std::vector<int32_t> ids_b = {1, 248053};
    ids_b.insert(ids_b.end(), 6, 248056);
    ids_b.push_back(248054);
    ids_b.push_back(2);
    ids_b.push_back(248053);
    ids_b.insert(ids_b.end(), 8, 248056);
    ids_b.push_back(248054);
    ids_b.push_back(3);
    std::vector<hm::GridTHW> grids_b = {{1, 6, 4}, {1, 4, 8}};
    auto pos_b = hm::compute_mrope_positions(ids_b, grids_b);

    const std::vector<int32_t> exp_t_b = {0, 1, 2, 2, 2, 2, 2, 2, 5, 6, 7, 8, 8, 8, 8, 8, 8, 8, 8, 12, 13};
    const std::vector<int32_t> exp_h_b = {0, 1, 2, 2, 3, 3, 4, 4, 5, 6, 7, 8, 8, 8, 8, 9, 9, 9, 9, 12, 13};
    const std::vector<int32_t> exp_w_b = {0, 1, 2, 3, 2, 3, 2, 3, 5, 6, 7, 8, 9, 10, 11, 8, 9, 10, 11, 12, 13};
    CHECK_TRUE(pos_b.pos_t == exp_t_b, "Case B pos_t mismatch");
    CHECK_TRUE(pos_b.pos_h == exp_h_b, "Case B pos_h mismatch");
    CHECK_TRUE(pos_b.pos_w == exp_w_b, "Case B pos_w mismatch");
    CHECK_TRUE(pos_b.rope_delta == -7, "Case B rope_delta != -7");

    std::printf("  Single-image & multi-image non-square 3D MRoPE PASS (exact match)\n");
}

// ============================================================================
// Test 3: Individual Engine 5 Metal 4.1 Kernels (Edge Shapes: 49, 196, 4304, etc.)
// ============================================================================
void test_engine5_kernels(const hm::MetalContext& ctx) {
    std::printf("[Vision Test 3] Engine 5 Metal 4.1 Kernels (Edge Shapes + Multi-Seg NAX Attn)\n");
    id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx.mtl_device_raw();
    id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)ctx.mtl_queue_raw();
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 0.35f);

    // 3a. NAX Linear + Bias + GELU (tanh & exact) + Residual on tricky ViT edge shapes:
    //     (M=196, N=4304, K=1152, gelu_tanh), (M=196, N=1152, K=4304, residual), (M=49, N=2048, K=4608, gelu_exact)
    auto test_linear = [&](uint32_t M, uint32_t N, uint32_t K, uint32_t act, bool has_res, const char* label) {
        std::vector<hm::bf16_t> X(size_t(M) * K), W(size_t(N) * K), B(N), Res(size_t(M) * N);
        for (auto& v : X) v = hm::float_to_bf16_rne(nd(rng));
        for (auto& v : W) v = hm::float_to_bf16_rne(nd(rng) * 0.1f);
        for (auto& v : B) v = hm::float_to_bf16_rne(nd(rng) * 0.1f);
        for (auto& v : Res) v = hm::float_to_bf16_rne(nd(rng));

        // Sample 128 output rows/cols across edges (including last row M-1 & last col N-1) for fast exact CPU check
        id<MTLBuffer> bX = make_buf(dev, X.data(), X.size() * 2);
        id<MTLBuffer> bW = make_buf(dev, W.data(), W.size() * 2);
        id<MTLBuffer> bB = make_buf(dev, B.data(), B.size() * 2);
        id<MTLBuffer> bR = make_buf(dev, Res.data(), Res.size() * 2);
        id<MTLBuffer> bY = make_buf(dev, nullptr, size_t(M) * N * 2);

        VitLinearArgs args{M, N, K, act, 1u, has_res ? 1u : 0u, 0u, 0u};
        id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>)ctx.mtl_pipeline_raw("hm_vit_bf16_linear_bias_nax");
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:bX offset:0 atIndex:0];
        [enc setBuffer:bW offset:0 atIndex:1];
        [enc setBuffer:bB offset:0 atIndex:2];
        [enc setBuffer:bR offset:0 atIndex:3];
        [enc setBuffer:bY offset:0 atIndex:4];
        [enc setBytes:&args length:sizeof(args) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (M + 63u) / 64u, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        CHECK_TRUE([cb status] == MTLCommandBufferStatusCompleted, "linear kernel failed");

        const auto* y_ptr = static_cast<const hm::bf16_t*>([bY contents]);
        std::vector<uint32_t> check_rows = {0, 1, M / 2, M - 2, M - 1};
        std::vector<uint32_t> check_cols = {0, 1, 63, 64, N / 2, N - 17, N - 2, N - 1};
        std::vector<float> ref, got;
        for (uint32_t m : check_rows) {
            if (m >= M) continue;
            for (uint32_t n : check_cols) {
                if (n >= N) continue;
                float acc = 0.0f;
                for (uint32_t k = 0; k < K; ++k) {
                    acc += hm::bf16_to_float(X[size_t(m) * K + k]) * hm::bf16_to_float(W[size_t(n) * K + k]);
                }
                acc += hm::bf16_to_float(B[n]);
                if (act == 1u) acc = cpu_gelu_tanh(acc);
                else if (act == 2u) acc = cpu_gelu_exact(acc);
                if (has_res) acc = hm::bf16_to_float(Res[size_t(m) * N + n]) + hm::bf16_to_float(hm::float_to_bf16_rne(acc));
                ref.push_back(acc);
                got.push_back(hm::bf16_to_float(y_ptr[size_t(m) * N + n]));
            }
        }
        CHECK_COS(label, ref, got, 0.9999);
    };

    test_linear(196, 4304, 1152, 1u, false, "NAX linear M=196 N=4304 K=1152 gelu_tanh");
    test_linear(196, 1152, 4304, 0u, true,  "NAX linear M=196 N=1152 K=4304 + residual");
    test_linear(49,  2048, 4608, 2u, false, "NAX linear M=49  N=2048 K=4608 gelu_exact");

    // 3b. LayerNorm BF16 (D=1152, eps=1e-6) + PosEmbed + QKV-RoPE + SpatialMerge
    {
        const uint32_t S = 64, D = 1152;
        std::vector<hm::bf16_t> X(S * D), W(D), B(D);
        for (auto& v : X) v = hm::float_to_bf16_rne(nd(rng) * 3.0f + 1.5f);
        for (auto& v : W) v = hm::float_to_bf16_rne(nd(rng) + 1.0f);
        for (auto& v : B) v = hm::float_to_bf16_rne(nd(rng) * 0.2f);

        id<MTLBuffer> bX = make_buf(dev, X.data(), X.size() * 2);
        id<MTLBuffer> bW = make_buf(dev, W.data(), W.size() * 2);
        id<MTLBuffer> bB = make_buf(dev, B.data(), B.size() * 2);
        id<MTLBuffer> bY = make_buf(dev, nullptr, X.size() * 2);
        VitLayerNormArgs la{S, D, 1e-6f, 0u};

        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)ctx.mtl_pipeline_raw("hm_vit_layernorm_bf16")];
        [enc setBuffer:bX offset:0 atIndex:0];
        [enc setBuffer:bW offset:0 atIndex:1];
        [enc setBuffer:bB offset:0 atIndex:2];
        [enc setBuffer:bY offset:0 atIndex:3];
        [enc setBytes:&la length:sizeof(la) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(S, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        CHECK_TRUE([cb status] == MTLCommandBufferStatusCompleted, "layernorm_bf16 failed");

        std::vector<float> ref(S * D);
        for (uint32_t s = 0; s < S; ++s) {
            float mean = 0.0f;
            for (uint32_t d = 0; d < D; ++d) mean += hm::bf16_to_float(X[s * D + d]);
            mean /= float(D);
            float var = 0.0f;
            for (uint32_t d = 0; d < D; ++d) {
                float diff = hm::bf16_to_float(X[s * D + d]) - mean;
                var += diff * diff;
            }
            float inv = 1.0f / std::sqrt(var / float(D) + 1e-6f);
            for (uint32_t d = 0; d < D; ++d) {
                ref[s * D + d] = (hm::bf16_to_float(X[s * D + d]) - mean) * inv * hm::bf16_to_float(W[d]) + hm::bf16_to_float(B[d]);
            }
        }
        std::vector<hm::bf16_t> got_bf(S * D);
        std::memcpy(got_bf.data(), [bY contents], S * D * 2);
        CHECK_COS("LayerNorm BF16 S=64 D=1152 eps=1e-6", ref, bf16_vec_to_f32(got_bf), 0.99999);
    }

    // 3c. NAX FlashAttention on multi-segment ragged cu_seqlens = [0, 17, 17+196=213]
    //     Tests both <BQ (17) and non-multiple-of-64 (196 = 3*64 + 4) in one dispatch!
    {
        const uint32_t H = 16, HD = 72;
        const std::vector<uint32_t> cu = {0u, 17u, 213u};
        const uint32_t total_S = cu.back();
        const float scale = 1.0f / std::sqrt(float(HD));

        std::vector<hm::bf16_t> Q(size_t(H) * total_S * HD);
        std::vector<hm::bf16_t> K(size_t(H) * total_S * HD);
        std::vector<hm::bf16_t> V(size_t(H) * total_S * HD);
        for (auto& v : Q) v = hm::float_to_bf16_rne(nd(rng));
        for (auto& v : K) v = hm::float_to_bf16_rne(nd(rng));
        for (auto& v : V) v = hm::float_to_bf16_rne(nd(rng));

        id<MTLBuffer> bQ = make_buf(dev, Q.data(), Q.size() * 2);
        id<MTLBuffer> bK = make_buf(dev, K.data(), K.size() * 2);
        id<MTLBuffer> bV = make_buf(dev, V.data(), V.size() * 2);
        id<MTLBuffer> bCu = make_buf(dev, cu.data(), cu.size() * 4);
        id<MTLBuffer> bOut = make_buf(dev, nullptr, size_t(total_S) * H * HD * 2);

        VitAttnArgs aa{total_S, H, HD, 2u, scale, 0u, 0u, 0u};
        id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>)ctx.mtl_pipeline_raw("hm_vit_full_attn");
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:bQ offset:0 atIndex:0];
        [enc setBuffer:bK offset:0 atIndex:1];
        [enc setBuffer:bV offset:0 atIndex:2];
        [enc setBuffer:bCu offset:0 atIndex:3];
        [enc setBuffer:bOut offset:0 atIndex:4];
        [enc setBytes:&aa length:sizeof(aa) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((196u + 31u) / 32u, H, 2u)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        CHECK_TRUE([cb status] == MTLCommandBufferStatusCompleted, "full_attn kernel failed");

        // Exact CPU FP32 reference for all heads & both segments
        std::vector<float> ref(size_t(total_S) * H * HD, 0.0f);
        for (uint32_t seg = 0; seg < 2; ++seg) {
            const uint32_t s0 = cu[seg], s1 = cu[seg + 1], slen = s1 - s0;
            for (uint32_t h = 0; h < H; ++h) {
                for (uint32_t qi = 0; qi < slen; ++qi) {
                    std::vector<float> scores(slen);
                    float mx = -1e30f;
                    for (uint32_t ki = 0; ki < slen; ++ki) {
                        float dot = 0.0f;
                        for (uint32_t d = 0; d < HD; ++d) {
                            dot += hm::bf16_to_float(Q[(size_t(h) * total_S + s0 + qi) * HD + d]) *
                                   hm::bf16_to_float(K[(size_t(h) * total_S + s0 + ki) * HD + d]);
                        }
                        scores[ki] = dot * scale;
                        mx = std::max(mx, scores[ki]);
                    }
                    float sum_e = 0.0f;
                    for (uint32_t ki = 0; ki < slen; ++ki) {
                        scores[ki] = std::exp(scores[ki] - mx);
                        sum_e += scores[ki];
                    }
                    for (uint32_t d = 0; d < HD; ++d) {
                        float acc = 0.0f;
                        for (uint32_t ki = 0; ki < slen; ++ki) {
                            acc += (scores[ki] / sum_e) *
                                   hm::bf16_to_float(V[(size_t(h) * total_S + s0 + ki) * HD + d]);
                        }
                        ref[size_t(s0 + qi) * (H * HD) + h * HD + d] = acc;
                    }
                }
            }
        }
        const auto* out_ptr = static_cast<const hm::bf16_t*>([bOut contents]);
        std::vector<float> got(ref.size());
        for (size_t i = 0; i < got.size(); ++i) got[i] = hm::bf16_to_float(out_ptr[i]);
        CHECK_COS("NAX FlashAttn ragged cu=[0,17,213] D=72", ref, got, 0.9999);
    }
}

void write_bin(const std::filesystem::path& p, const void* data, size_t nbytes) {
    std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
    CHECK_TRUE(bool(ofs), ("Cannot write " + p.string()).c_str());
    ofs.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(nbytes));
    CHECK_TRUE(bool(ofs), ("Write failed on " + p.string()).c_str());
}

std::vector<float> read_f32_bin(const std::filesystem::path& p) {
    std::ifstream ifs(p, std::ios::binary | std::ios::ate);
    CHECK_TRUE(bool(ifs), ("Cannot open ref " + p.string()).c_str());
    const size_t sz = static_cast<size_t>(ifs.tellg());
    ifs.seekg(0, std::ios::beg);
    std::vector<float> out(sz / sizeof(float));
    ifs.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(sz));
    return out;
}

} // namespace

int main(int argc, char** argv) {
    std::filesystem::path metallib_path;
    std::filesystem::path model_dir;
    if (const char* env_dir = std::getenv("HM_TEST_QWEN4_DIR"); env_dir && env_dir[0] != '\0') {
        model_dir = env_dir;
    }
    std::filesystem::path dump_dir;
    std::filesystem::path ref_448_path;

#ifdef HM_DEFAULT_METALLIB_PATH
    if (std::filesystem::exists(HM_DEFAULT_METALLIB_PATH)) {
        metallib_path = HM_DEFAULT_METALLIB_PATH;
    }
#endif

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--metallib" && i + 1 < argc) metallib_path = argv[++i];
        else if (arg == "--model" && i + 1 < argc) model_dir = argv[++i];
        else if (arg == "--dump-dir" && i + 1 < argc) dump_dir = argv[++i];
        else if (arg == "--ref-448" && i + 1 < argc) ref_448_path = argv[++i];
    }

    @autoreleasepool {
        hm::MetalContext ctx(metallib_path);
        std::printf("HeavyMetal Vision Tower Suite — Device: %s (Unified=%d)\n",
                    ctx.device_info().name.c_str(),
                    ctx.device_info().has_unified_memory ? 1 : 0);

        test_image_io_and_resize();
        test_mrope_positions();
        test_engine5_kernels(ctx);

        // ====================================================================
        // Test 4: Real 27-Layer Qwen4MoeVision + Cache + Multi-Image + Bench
        // ====================================================================
        if (model_dir.empty() || !std::filesystem::exists(model_dir / "manifest.json")) {
            std::printf("[Vision Test 4] [SKIP] Set HM_TEST_QWEN4_DIR or pass --model <hmq_dir> to run real 27L ViT check.\n");
            std::printf("\nALL VISION TOWER TESTS PASSED!\n");
            return 0;
        }
        std::printf("[Vision Test 4] Real 27-Layer BF16 Qwen4MoeVision (%s)\n", model_dir.c_str());
        hm::HmqModelLoader loader;
        loader.load(ctx, model_dir, /*load_ple=*/false);
        std::printf("  Loaded HMQ weights.hmq (zero-copy mmap) in %.2f ms\n", loader.last_load_ms());

        const std::filesystem::path tmp_cache_dir =
            std::filesystem::temp_directory_path() / ("hm_vis_cache_" + std::to_string(::getpid()));
        std::filesystem::remove_all(tmp_cache_dir);

        hm::VisionEncoderConfig vcfg;
        vcfg.cache.enabled = true;
        vcfg.cache.disk_cache_dir = tmp_cache_dir;

        hm::VisionEncoder encoder(ctx, loader, vcfg);

        // 4a. Encode deterministic 448x448 PNG image (grid = 1x28x28 -> 784 patches -> 196 merged tokens)
        auto rgb_448 = make_synthetic_rgb(448, 448);
        auto png_448 = hm::encode_image_png(rgb_448.data(), 448, 448);

        hm::VisionEncodingResult r1 = encoder.encode_image(png_448);
        CHECK_TRUE(!r1.cache_hit, "First encode_image should be a cache miss");
        CHECK_TRUE(r1.grid.t == 1 && r1.grid.h == 28 && r1.grid.w == 28, "448x448 grid mismatch");
        CHECK_TRUE(r1.num_tokens == 196 && r1.out_hidden_size == 2048, "448x448 output shape mismatch");
        CHECK_TRUE(r1.embeddings.size() == 196ull * 2048ull, "448x448 embedding count mismatch");

        // Verify no NaN/Inf in real 27-layer output
        size_t non_finite = 0;
        double sum_sq = 0.0;
        for (auto b : r1.embeddings) {
            float f = hm::bf16_to_float(b);
            if (!std::isfinite(f)) ++non_finite;
            sum_sq += double(f) * double(f);
        }
        CHECK_TRUE(non_finite == 0, "Non-finite values in 27L vision output!");
        std::printf("  448x448 (1st call, cold): tokens=%d  rms=%.5f  hash=%.16s...  time=%.2f ms\n",
                    r1.num_tokens,
                    std::sqrt(sum_sq / double(r1.embeddings.size())),
                    r1.content_hash.c_str(),
                    r1.encode_ms);

        // 4b. Verify L1 Image Embedding Cache Hit (~0 ms, bit-exact)
        hm::VisionEncodingResult r2 = encoder.encode_image(png_448);
        CHECK_TRUE(r2.cache_hit, "Second encode_image should be L1 cache hit");
        CHECK_TRUE(r2.embeddings == r1.embeddings, "L1 cached embeddings not bit-exact");
        std::printf("  448x448 (2nd call, L1 cache HIT): time=%.4f ms  bit_exact=YES\n", r2.encode_ms);
        CHECK_TRUE(r2.encode_ms < 2.0, "L1 cache hit unexpectedly slow");

        // 4c. Verify L2 Disk Cache Hit (fresh VisionEncoder pointing to same disk_cache_dir)
        {
            hm::VisionEncoder encoder2(ctx, loader, vcfg);
            hm::VisionEncodingResult r3 = encoder2.encode_image(png_448);
            CHECK_TRUE(r3.cache_hit, "Fresh encoder should hit L2 disk cache");
            CHECK_TRUE(encoder2.cache_stats().l2_hits == 1, "Expected l2_hits == 1");
            CHECK_TRUE(r3.embeddings == r1.embeddings, "L2 disk cached embeddings not bit-exact");
            std::printf("  448x448 (fresh encoder, L2 disk HIT): time=%.3f ms  bit_exact=YES\n", r3.encode_ms);
        }
        std::filesystem::remove_all(tmp_cache_dir);

        // Optional dump for external PyTorch parity script
        if (!dump_dir.empty()) {
            std::filesystem::create_directories(dump_dir);
            auto prep_448 = hm::preprocess_image_rgb(rgb_448.data(), 448, 448, vcfg.preprocess);
            write_bin(dump_dir / "patches_448.bf16", prep_448.patches.data(),
                      prep_448.patches.size() * sizeof(hm::bf16_t));
            write_bin(dump_dir / "out_448.bf16", r1.embeddings.data(),
                      r1.embeddings.size() * sizeof(hm::bf16_t));
            std::printf("  Dumped patches_448.bf16 & out_448.bf16 to %s\n", dump_dir.c_str());
        }

        if (!ref_448_path.empty()) {
            auto ref = read_f32_bin(ref_448_path);
            auto got = bf16_vec_to_f32(r1.embeddings);
            CHECK_TRUE(ref.size() == got.size(), "Reference size mismatch");
            CHECK_COS("PyTorch 27L Qwen4MoeVision 448x448 parity", ref, got, 0.999);
        }

        // 4d. Multi-image packed batch verification (cu_seqlens segment isolation)
        {
            auto rgb_a = make_synthetic_rgb(448, 448);
            auto rgb_b = make_synthetic_rgb(384, 256);
            auto prep_a = hm::preprocess_image_rgb(rgb_a.data(), 448, 448, vcfg.preprocess);
            auto prep_b = hm::preprocess_image_rgb(rgb_b.data(), 384, 256, vcfg.preprocess);

            auto solo_a = encoder.encode_patches(prep_a.patches.data(), {prep_a.grid});
            auto solo_b = encoder.encode_patches(prep_b.patches.data(), {prep_b.grid});

            std::vector<hm::bf16_t> packed;
            packed.reserve(prep_a.patches.size() + prep_b.patches.size());
            packed.insert(packed.end(), prep_a.patches.begin(), prep_a.patches.end());
            packed.insert(packed.end(), prep_b.patches.begin(), prep_b.patches.end());
            auto batch_out = encoder.encode_patches(packed.data(), {prep_a.grid, prep_b.grid});

            CHECK_TRUE(batch_out.size() == solo_a.size() + solo_b.size(), "Packed batch size mismatch");
            std::vector<hm::bf16_t> batch_a(batch_out.begin(), batch_out.begin() + solo_a.size());
            std::vector<hm::bf16_t> batch_b(batch_out.begin() + solo_a.size(), batch_out.end());
            CHECK_COS("Packed batch img0 vs solo (cu_seqlens)", bf16_vec_to_f32(solo_a), bf16_vec_to_f32(batch_a), 0.99999);
            CHECK_COS("Packed batch img1 vs solo (cu_seqlens)", bf16_vec_to_f32(solo_b), bf16_vec_to_f32(batch_b), 0.99999);
        }

        // ====================================================================
        // Test 5: Benchmark 27-Layer ViT Latency on Apple M5 Max (448 & 1024)
        // ====================================================================
        std::printf("[Vision Test 5] Benchmark 27-Layer Qwen4MoeVision on %s\n",
                    ctx.device_info().name.c_str());

        auto bench_size = [&](int32_t W, int32_t H, int warmup, int iters) {
            auto rgb = make_synthetic_rgb(W, H);
            auto prep = hm::preprocess_image_rgb(rgb.data(), W, H, vcfg.preprocess);
            for (int i = 0; i < warmup; ++i) {
                (void)encoder.encode_patches(prep.patches.data(), {prep.grid});
            }
            std::vector<double> gpu_times, wall_times;
            for (int i = 0; i < iters; ++i) {
                double gpu_ms = 0.0;
                auto t0 = std::chrono::steady_clock::now();
                auto out = encoder.encode_patches(prep.patches.data(), {prep.grid}, &gpu_ms);
                auto t1 = std::chrono::steady_clock::now();
                CHECK_TRUE(!out.empty(), "Empty bench output");
                gpu_times.push_back(gpu_ms);
                wall_times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
            }
            std::sort(gpu_times.begin(), gpu_times.end());
            std::sort(wall_times.begin(), wall_times.end());
            double med_gpu = gpu_times[gpu_times.size() / 2];
            double min_gpu = gpu_times.front();
            double med_wall = wall_times[wall_times.size() / 2];
            std::printf("  %4dx%-4d (S=%4lld patches -> %4lld tokens): GPU median=%.2f ms (min=%.2f ms), wall=%.2f ms\n",
                        W, H,
                        static_cast<long long>(prep.grid.num_patches()),
                        static_cast<long long>(prep.grid.num_merged_tokens()),
                        med_gpu, min_gpu, med_wall);
        };

        bench_size(448, 448, 2, 7);
        bench_size(1024, 1024, 2, 5);

        std::printf("\nALL VISION TOWER TESTS PASSED!\n");
    }
    return 0;
}
