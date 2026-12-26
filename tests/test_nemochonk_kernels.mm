#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "hm/nemochonk_kernels.hpp"
#include "hm/quant_spec.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

using namespace hm;

// ============================================================================
// Global Test Harness & Utility Helpers
// ============================================================================

struct TestReport {
    int passed = 0;
    int failed = 0;

    void check(bool cond, const std::string& name, const std::string& detail = "") {
        if (cond) {
            ++passed;
            std::printf("  [PASS] %-56s %s\n", name.c_str(), detail.c_str());
        } else {
            ++failed;
            std::printf("  [FAIL] %-56s %s\n", name.c_str(), detail.c_str());
        }
        std::fflush(stdout);
    }
};

struct ErrStats {
    double max_abs = 0.0;
    double rmse = 0.0;
    double cosine = 1.0;
    double sqnr_db = 999.0;
    size_t bit_mismatches = 0;
};

static ErrStats compare_bf16_vs_f32(const bf16_t* got, const float* ref, size_t n) {
    ErrStats st{};
    double sum_sq_err = 0.0;
    double sum_sq_ref = 0.0;
    double dot = 0.0, ng = 0.0, nr = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double g = static_cast<double>(bf16_to_float(got[i]));
        const double r = static_cast<double>(ref[i]);
        const double d = std::abs(g - r);
        if (d > st.max_abs) st.max_abs = d;
        sum_sq_err += d * d;
        sum_sq_ref += r * r;
        dot += g * r;
        ng += g * g;
        nr += r * r;
        if (got[i] != float_to_bf16_rne(ref[i])) ++st.bit_mismatches;
    }
    st.rmse = (n > 0) ? std::sqrt(sum_sq_err / static_cast<double>(n)) : 0.0;
    st.cosine = (ng > 0.0 && nr > 0.0) ? (dot / std::sqrt(ng * nr)) : 1.0;
    st.sqnr_db = (sum_sq_err > 0.0 && sum_sq_ref > 0.0)
                     ? (10.0 * std::log10(sum_sq_ref / sum_sq_err))
                     : 999.0;
    return st;
}

static ErrStats compare_f32(const float* got, const float* ref, size_t n) {
    ErrStats st{};
    double sum_sq_err = 0.0;
    double sum_sq_ref = 0.0;
    double dot = 0.0, ng = 0.0, nr = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double g = static_cast<double>(got[i]);
        const double r = static_cast<double>(ref[i]);
        const double d = std::abs(g - r);
        if (d > st.max_abs) st.max_abs = d;
        sum_sq_err += d * d;
        sum_sq_ref += r * r;
        dot += g * r;
        ng += g * g;
        nr += r * r;
        if (std::bit_cast<uint32_t>(got[i]) != std::bit_cast<uint32_t>(ref[i])) ++st.bit_mismatches;
    }
    st.rmse = (n > 0) ? std::sqrt(sum_sq_err / static_cast<double>(n)) : 0.0;
    st.cosine = (ng > 0.0 && nr > 0.0) ? (dot / std::sqrt(ng * nr)) : 1.0;
    st.sqnr_db = (sum_sq_err > 0.0 && sum_sq_ref > 0.0)
                     ? (10.0 * std::log10(sum_sq_ref / sum_sq_err))
                     : 999.0;
    return st;
}

static size_t count_bf16_bit_diffs(const bf16_t* a, const bf16_t* b, size_t n) {
    size_t diff = 0;
    for (size_t i = 0; i < n; ++i) {
        if (a[i] != b[i]) ++diff;
    }
    return diff;
}

static std::string fmt_err(const ErrStats& s) {
    char buf[160];
    std::snprintf(buf, sizeof(buf), "max_abs=%.3e rmse=%.3e cos=%.7f", s.max_abs, s.rmse, s.cosine);
    return std::string(buf);
}

static id<MTLBuffer> make_buf(id<MTLDevice> dev, size_t bytes) {
    const size_t sz = std::max<size_t>(bytes, 256u);
    id<MTLBuffer> b = [dev newBufferWithLength:sz options:MTLResourceStorageModeShared];
    if (!b) throw std::runtime_error("MTLBuffer allocation failed (" + std::to_string(sz) + " B)");
    std::memset(b.contents, 0, sz);
    return b;
}

template <typename T>
static id<MTLBuffer> upload_vec(id<MTLDevice> dev, const std::vector<T>& v) {
    const size_t bytes = v.size() * sizeof(T);
    id<MTLBuffer> b = make_buf(dev, bytes);
    if (bytes > 0) std::memcpy(b.contents, v.data(), bytes);
    return b;
}

template <typename Fn>
static void run_sync(id<MTLCommandQueue> queue, Fn&& fn) {
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        fn(enc);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            NSString* err = cb.error ? cb.error.localizedDescription : @"unknown Metal error";
            throw std::runtime_error(std::string("Command buffer failed: ") + [err UTF8String]);
        }
    }
}

template <typename Fn>
static double bench_gpu_us(id<MTLCommandQueue> queue, int warmup, int iters, int dispatches_per_cb, Fn&& fn) {
    for (int w = 0; w < warmup; ++w) {
        run_sync(queue, [&](id<MTLComputeCommandEncoder> enc) {
            for (int d = 0; d < dispatches_per_cb; ++d) {
                fn(enc);
                if (d + 1 < dispatches_per_cb) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
        });
    }
    std::vector<double> samples;
    samples.reserve(static_cast<size_t>(iters));
    for (int it = 0; it < iters; ++it) {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            for (int d = 0; d < dispatches_per_cb; ++d) {
                fn(enc);
                if (d + 1 < dispatches_per_cb) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
            [enc endEncoding];
            const auto t0 = std::chrono::steady_clock::now();
            [cb commit];
            [cb waitUntilCompleted];
            const auto t1 = std::chrono::steady_clock::now();
            double us = 0.0;
            if (cb.GPUEndTime > cb.GPUStartTime) {
                us = (cb.GPUEndTime - cb.GPUStartTime) * 1e6 / static_cast<double>(dispatches_per_cb);
            } else {
                us = std::chrono::duration<double, std::micro>(t1 - t0).count() / static_cast<double>(dispatches_per_cb);
            }
            samples.push_back(us);
        }
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

static std::vector<bf16_t> rand_bf16(std::mt19937& rng, size_t n, float lo = -1.0f, float hi = 1.0f) {
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<bf16_t> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = float_to_bf16_rne(dist(rng));
    return out;
}

static std::vector<float> rand_f32(std::mt19937& rng, size_t n, float lo = -1.0f, float hi = 1.0f) {
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = dist(rng);
    return out;
}

static inline float cpu_sigmoid(float x) noexcept {
    return 1.0f / (1.0f + std::exp(-x));
}

static inline float cpu_silu(float x) noexcept {
    return x / (1.0f + std::exp(-x));
}

static inline float cpu_softplus(float x) noexcept {
    return (x > 20.0f) ? x : std::log1p(std::exp(x));
}

static inline float cpu_gelu_tanh(float x) noexcept {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    const float u = kSqrt2OverPi * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + std::tanh(u));
}

static inline float cpu_clamped_relu2_mlp(float x_bf16, float clamp_scale = 16.0f) noexcept {
    const float c = clamp_scale * std::tanh(x_bf16 / clamp_scale);
    const float r = (c > 0.0f) ? (c * c) : 0.0f;
    return bf16_to_float(float_to_bf16_rne(r));
}

static inline float cpu_clamped_relu2_moe(float x_bf16, float clamp_scale = 16.0f) noexcept {
    const float c = bf16_to_float(float_to_bf16_rne(clamp_scale * std::tanh(x_bf16 / clamp_scale)));
    return (c > 0.0f) ? bf16_to_float(float_to_bf16_rne(c * c)) : 0.0f;
}

// Mock LoadedTensor holder for standalone tests
struct MockTensor {
    HmqTensorEntry entry;
    LoadedTensor tensor;
    id<MTLBuffer> buf = nil;
};

static MockTensor make_mock_bf16(id<MTLDevice> dev, const std::vector<bf16_t>& w, int64_t N, int64_t K) {
    MockTensor mt{};
    mt.entry.name = "mock_bf16";
    mt.entry.dtype = DType::BF16;
    mt.entry.shape = {N, K};
    mt.buf = upload_vec(dev, w);
    mt.tensor.entry = &mt.entry;
    mt.tensor.mtl_buffer_raw = (__bridge void*)mt.buf;
    mt.tensor.data_offset = 0;
    mt.tensor.sb_offset = 0;
    return mt;
}

static MockTensor make_mock_quant(id<MTLDevice> dev, DType dt, int64_t N, int64_t K,
                                  const void* q_ptr, size_t q_bytes,
                                  const void* sb_ptr, size_t sb_bytes, uint32_t rht_seed = 0) {
    MockTensor mt{};
    mt.entry.name = "mock_quant";
    mt.entry.dtype = dt;
    mt.entry.shape = {N, K};
    mt.entry.rht_seed = rht_seed;
    const size_t sb_off = align_up(q_bytes, 256u);
    mt.buf = make_buf(dev, sb_off + sb_bytes);
    uint8_t* dst = static_cast<uint8_t*>(mt.buf.contents);
    if (q_bytes > 0) std::memcpy(dst, q_ptr, q_bytes);
    if (sb_bytes > 0) std::memcpy(dst + sb_off, sb_ptr, sb_bytes);
    mt.tensor.entry = &mt.entry;
    mt.tensor.mtl_buffer_raw = (__bridge void*)mt.buf;
    mt.tensor.data_offset = 0;
    mt.tensor.sb_offset = sb_off;
    return mt;
}

// Quantize FP32 matrix [N, K] into native OCP MXFP4_G32 (E2M1 nibbles + E8M0 power-of-2 scales)
static void quantize_mxfp4_g32_rowmajor(
    const float* src, size_t N, size_t K,
    std::vector<uint8_t>& out_q, std::vector<uint8_t>& out_s
) {
    const size_t half_k = K >> 1u;
    const size_t k_groups = K / kMxfp4GroupSize;
    out_q.assign(N * half_k, 0u);
    out_s.assign(N * k_groups, 0u);
    for (size_t n = 0; n < N; ++n) {
        const float* row = src + n * K;
        for (size_t g = 0; g < k_groups; ++g) {
            float amax = 0.0f;
            for (size_t i = 0; i < 32u; ++i) {
                amax = std::max(amax, std::abs(row[g * 32u + i]));
            }
            uint8_t e8m0 = 127u;
            if (amax <= 1e-30f) {
                e8m0 = 1u; // tiny scale, all 0 nibbles
            } else {
                // scale = 2^e >= amax / 6.0f
                int exp_i = static_cast<int>(std::ceil(std::log2(amax / 6.0f)));
                exp_i = std::clamp(exp_i, -126, 127);
                e8m0 = static_cast<uint8_t>(exp_i + 127);
            }
            out_s[n * k_groups + g] = e8m0;
            const float sc = e8m0_to_float(e8m0);
            const float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            uint8_t* qg = out_q.data() + n * half_k + g * 16u;
            for (size_t b = 0; b < 16u; ++b) {
                auto quant_nib = [&](float x) -> uint8_t {
                    const float ax = std::abs(x * inv_sc);
                    const uint8_t sign = (x < 0.0f) ? 8u : 0u;
                    uint8_t best = 0u;
                    float best_d = 1e30f;
                    for (uint8_t c = 0u; c < 8u; ++c) {
                        const float d = std::abs(ax - kMxfp4E2m1Table[c]);
                        if (d < best_d) { best_d = d; best = c; }
                    }
                    return static_cast<uint8_t>(sign | best);
                };
                const uint8_t q0 = quant_nib(row[g * 32u + 2u * b]);
                const uint8_t q1 = quant_nib(row[g * 32u + 2u * b + 1u]);
                qg[b] = static_cast<uint8_t>((q0 & 0x0Fu) | ((q1 & 0x0Fu) << 4u));
            }
        }
    }
}

// ============================================================================
// Exact CPU Reference for Trellis-KV 4-bit L=12 128-state Viterbi (D = 256)
// ============================================================================

static constexpr uint32_t kCpuTkvSignMask[8] = {
    0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,
    0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u,
};

static void cpu_tkv_fwht256_fwd(float v[256]) {
    for (uint32_t i = 0; i < 256u; ++i) {
        if (((kCpuTkvSignMask[i >> 5u] >> (i & 31u)) & 1u) != 0u) v[i] = -v[i];
    }
    for (int len = 1; len < 256; len <<= 1) {
        for (int i = 0; i < 256; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                const float a = v[i + j], b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    for (int i = 0; i < 256; ++i) v[i] *= 0.0625f;
}

static void cpu_tkv_fwht256_inv(float v[256]) {
    for (int len = 1; len < 256; len <<= 1) {
        for (int i = 0; i < 256; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                const float a = v[i + j], b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    for (uint32_t i = 0; i < 256u; ++i) {
        v[i] *= 0.0625f;
        if (((kCpuTkvSignMask[i >> 5u] >> (i & 31u)) & 1u) != 0u) v[i] = -v[i];
    }
}

static void cpu_tkv_encode_vec256(const bf16_t src[256], const std::vector<uint16_t>& lut_fp16, uint32_t dst33[33]) {
    float x[256];
    for (int i = 0; i < 256; ++i) x[i] = bf16_to_float(src[i]);
    cpu_tkv_fwht256_fwd(x);

    float sum_sq = 0.0f;
    for (int i = 0; i < 256; ++i) sum_sq += x[i] * x[i];
    if (sum_sq == 0.0f) {
        std::memset(dst33, 0, 33u * sizeof(uint32_t));
        return;
    }
    const float rms_f = std::min(std::sqrt(sum_sq * (1.0f / 256.0f) + 1e-8f), 65504.0f);
    const uint16_t scale_h = float_to_fp16_rne(rms_f);
    const float sc = fp16_to_float(scale_h);
    const float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    if (scale_h == 0u) {
        std::memset(dst33, 0, 33u * sizeof(uint32_t));
        return;
    }

    float lut[2048];
    for (int i = 0; i < 2048; ++i) lut[i] = fp16_to_float(lut_fp16[static_cast<size_t>(i)]);

    // Exact continuous 256-step 128-state Viterbi matching trellis_kv.metal & engine8_nemochonk.metal!
    // Transition: prev_state = (p << 3) | (sn >> 4), lut_idx = (p << 7) | sn = (prev_state << 4) | (sn & 0xF)
    float dp[128], ndp[128];
    std::vector<uint8_t> bp(256u * 128u, 0u);
    for (int s = 0; s < 128; ++s) dp[s] = 0.0f;

    for (int k = 0; k < 256; ++k) {
        const float target = x[k] * inv_sc;
        for (int sn = 0; sn < 128; ++sn) {
            float best_c = std::numeric_limits<float>::infinity();
            int best_p = 0;
            for (int p = 0; p < 16; ++p) {
                const int ps = (p << 3) | (sn >> 4);
                const float diff = lut[(p << 7) | sn] - target;
                const float c = dp[ps] + diff * diff;
                if (c < best_c) { best_c = c; best_p = p; }
            }
            ndp[sn] = best_c;
            bp[static_cast<size_t>(k) * 128u + static_cast<size_t>(sn)] = static_cast<uint8_t>(best_p);
        }
        std::memcpy(dp, ndp, sizeof(dp));
    }

    int s = 0;
    float best_v = dp[0];
    for (int i = 1; i < 128; ++i) {
        if (dp[i] < best_v) { best_v = dp[i]; s = i; }
    }
    uint8_t syms[256];
    for (int k = 255; k >= 0; --k) {
        syms[k] = static_cast<uint8_t>(s & 0xF);
        const int p = static_cast<int>(bp[static_cast<size_t>(k) * 128u + static_cast<size_t>(s)]);
        s = (p << 3) | (s >> 4);
    }
    dst33[0] = static_cast<uint32_t>(scale_h) | (static_cast<uint32_t>(s & 0x7F) << 16u);
    for (int w = 0; w < 32; ++w) {
        uint32_t packed = 0u;
        for (int j = 0; j < 8; ++j) {
            packed |= (static_cast<uint32_t>(syms[w * 8 + j]) << (j * 4));
        }
        dst33[1 + w] = packed;
    }
}

static void cpu_tkv_decode_vec256_rot(const uint32_t src33[33], const std::vector<uint16_t>& lut_fp16, float out_rot[256]) {
    const uint32_t hdr = src33[0];
    const float sc = fp16_to_float(static_cast<uint16_t>(hdr & 0xFFFFu));
    uint32_t state = (hdr >> 16u) & 0x7Fu;
    for (int w = 0; w < 32; ++w) {
        uint32_t packed = src33[1 + w];
        for (int j = 0; j < 8; ++j) {
            const uint32_t u = (packed >> (j * 4)) & 0xFu;
            const uint32_t idx = (state << 4u) | u;
            out_rot[w * 8 + j] = fp16_to_float(lut_fp16[idx]) * sc;
            state = idx & 0x7Fu;
        }
    }
}

// Exact OCP FP8 E4M3FN + UE8M0 helpers matching engine8_nemochonk.metal
static float cpu_fp8_e4m3fn_decode(uint8_t b) {
    const uint32_t s = b & 0x80u;
    const uint32_t e = (b >> 3u) & 0x0Fu;
    const uint32_t m = b & 0x07u;
    if (e == 15u && m == 7u) return std::numeric_limits<float>::quiet_NaN();
    const float v = (e == 0u) ? (static_cast<float>(m) / 512.0f)
                              : std::ldexp(1.0f + static_cast<float>(m) * 0.125f, static_cast<int>(e) - 7);
    return s ? -v : v;
}

static uint8_t cpu_fp8_e4m3fn_encode(float x) {
    x = std::clamp(x, -448.0f, 448.0f);
    const uint32_t u = std::bit_cast<uint32_t>(x);
    const uint32_t sign = (u >> 24u) & 0x80u;
    const uint32_t abs_u = u & 0x7FFFFFFFu;
    if (abs_u == 0u) return static_cast<uint8_t>(sign);
    const int exp_f = static_cast<int>((abs_u >> 23u) & 0xFFu) - 127;
    const uint32_t frac = abs_u & 0x007FFFFFu;
    if (exp_f < -9) {
        if (exp_f == -10 && frac > 0u) return static_cast<uint8_t>(sign | 1u);
        return static_cast<uint8_t>(sign);
    }
    if (exp_f < -6) {
        const uint32_t full = 0x00800000u | frac;
        const uint32_t shift = static_cast<uint32_t>(-6 - exp_f + 20);
        const uint32_t half_b = 1u << (shift - 1u);
        const uint32_t rem = full & ((1u << shift) - 1u);
        uint32_t m = full >> shift;
        if (rem > half_b || (rem == half_b && (m & 1u) != 0u)) ++m;
        return static_cast<uint8_t>(sign | m);
    }
    uint32_t e8 = static_cast<uint32_t>(exp_f + 7);
    uint32_t m = frac >> 20u;
    const uint32_t rem = frac & 0x000FFFFFu;
    if (rem > 0x00080000u || (rem == 0x00080000u && (m & 1u) != 0u)) {
        ++m;
        if (m == 8u) { m = 0u; ++e8; }
    }
    if (e8 >= 15u && m >= 7u) { e8 = 15u; m = 6u; }
    return static_cast<uint8_t>(sign | (e8 << 3u) | m);
}

static float cpu_ue8m0_ceil_scale(float amax, float amax_floor = 1e-4f) {
    const float a = std::max(amax, amax_floor);
    const float sc = a * (1.0f / 448.0f);
    const uint32_t bits = std::bit_cast<uint32_t>(sc);
    const uint32_t rounded = (bits + 0x007FFFFFu) & 0x7F800000u;
    return std::bit_cast<float>(rounded);
}

// ============================================================================
// SUITE 1: Embedding, Wide-Residual, Norms & RHT-128
// ============================================================================

static void test_suite1_wide_norms_rht(
    id<MTLDevice> dev, id<MTLCommandQueue> queue, const NemoChonkKernelDispatcher& kd,
    std::mt19937& rng, TestReport& rep
) {
    std::printf("\n=== Suite 1: Embedding, Wide-Residual, Norms & RHT-128 ===\n");

    // 1.1 Embed BF16
    {
        const uint32_t M = 4, D = 3072, V = 512;
        auto emb_w = rand_bf16(rng, size_t(V) * D);
        std::vector<int32_t> toks = {0, 17, 511, 203};
        id<MTLBuffer> b_tok = upload_vec(dev, toks);
        id<MTLBuffer> b_w   = upload_vec(dev, emb_w);
        id<MTLBuffer> b_out = make_buf(dev, size_t(M) * D * 2u);
        run_sync(queue, [&](id<MTLComputeCommandEncoder> enc) {
            kd.encode_embed(enc, NcBufferSlice::from(b_tok), NcBufferSlice::from(b_w),
                            NcBufferSlice::from(b_out), M, D, V);
        });
        std::vector<bf16_t> ref(size_t(M) * D);
        for (uint32_t m = 0; m < M; ++m) {
            std::memcpy(ref.data() + size_t(m) * D, emb_w.data() + size_t(toks[m]) * D, D * 2u);
        }
        const size_t diffs = count_bf16_bit_diffs(static_cast<const bf16_t*>(b_out.contents), ref.data(), ref.size());
        rep.check(diffs == 0, "nc_embed_bf16 (M=4, D=3072)", "bit_diffs=" + std::to_string(diffs));
    }

    // 1.2 Wide-Residual Init
    {
        const uint32_t M = 4, D = 3072, S = 3;
        auto x = rand_bf16(rng, size_t(M) * D);
        id<MTLBuffer> b_x = upload_vec(dev, x);
        id<MTLBuffer> b_st = make_buf(dev, size_t(M) * S * D * 2u);
        run_sync(queue, [&](id<MTLComputeCommandEncoder> enc) {
            kd.encode_wide_init(enc, NcBufferSlice::from(b_x), NcBufferSlice::from(b_st), M, D, S);
        });
        std::vector<bf16_t> ref(size_t(M) * S * D);
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t s = 0; s < S; ++s) {
                std::memcpy(ref.data() + (size_t(m) * S + s) * D, x.data() + size_t(m) * D, D * 2u);
            }
        }
        const size_t diffs = count_bf16_bit_diffs(static_cast<const bf16_t*>(b_st.contents), ref.data(), ref.size());
        rep.check(diffs == 0, "nc_wide_init (M=4, D=3072, S=3)", "bit_diffs=" + std::to_string(diffs));
    }

    // 1.3 Fused Wide-Residual Write (+extra_update) + 2 Reads + RMSNorm + Fused RHT-128 (D=3072 & D=512)
    for (uint32_t D : {3072u, 512u}) {
        const uint32_t M = 3;
        auto streams = rand_bf16(rng, size_t(M) * 3u * D, -1.5f, 1.5f);
        auto upd1 = rand_bf16(rng, size_t(M) * D, -0.5f, 0.5f);
        auto upd2 = rand_bf16(rng, size_t(M) * D, -0.5f, 0.5f);
        auto w_logit = rand_f32(rng, 3, -1.0f, 1.0f);
        auto r_logit = rand_f32(rng, 3, -1.0f, 1.0f);
        auto rd1_logit = rand_f32(rng, 3, -1.0f, 1.0f);
        auto rd2_logit = rand_f32(rng, 3, -1.0f, 1.0f);
        auto nw1 = rand_bf16(rng, D, 0.5f, 1.5f);
        auto nw2 = rand_bf16(rng, D, 0.5f, 1.5f);
        const uint32_t seed1 = nemochonk_rht128_seed(5, NemoChonkRhtSite::FfnIn);
        const uint32_t seed2 = nemochonk_rht128_seed(5, NemoChonkRhtSite::ShortcutIn);

        id<MTLBuffer> b_st = upload_vec(dev, streams);
        id<MTLBuffer> b_u1 = upload_vec(dev, upd1);
        id<MTLBuffer> b_u2 = upload_vec(dev, upd2);
        id<MTLBuffer> b_wl = upload_vec(dev, w_logit);
        id<MTLBuffer> b_rl = upload_vec(dev, r_logit);
        id<MTLBuffer> b_rd1 = upload_vec(dev, rd1_logit);
        id<MTLBuffer> b_rd2 = upload_vec(dev, rd2_logit);
        id<MTLBuffer> b_nw1 = upload_vec(dev, nw1);
        id<MTLBuffer> b_nw2 = upload_vec(dev, nw2);
        id<MTLBuffer> b_o1 = make_buf(dev, size_t(M) * D * 2u);
        id<MTLBuffer> b_o1r = make_buf(dev, size_t(M) * D * 2u);
        id<MTLBuffer> b_o2 = make_buf(dev, size_t(M) * D * 2u);
        id<MTLBuffer> b_o2r = make_buf(dev, size_t(M) * D * 2u);
        id<MTLBuffer> b_o1r_standalone = make_buf(dev, size_t(M) * D * 2u);
        id<MTLBuffer> b_o2r_standalone = make_buf(dev, size_t(M) * D * 2u);

        NcWideFusedDesc wd{};
        wd.streams = NcBufferSlice::from(b_st);
        wd.update_in = NcBufferSlice::from(b_u1);
        wd.extra_update = NcBufferSlice::from(b_u2);
        wd.write_logit = NcBufferSlice::from(b_wl);
        wd.retention_logit = NcBufferSlice::from(b_rl);
        wd.read_logit1 = NcBufferSlice::from(b_rd1);
        wd.norm_w1 = NcBufferSlice::from(b_nw1);
        wd.out1 = NcBufferSlice::from(b_o1);
        wd.out1_rht = NcBufferSlice::from(b_o1r);
        wd.read_logit2 = NcBufferSlice::from(b_rd2);
        wd.norm_w2 = NcBufferSlice::from(b_nw2);
        wd.out2 = NcBufferSlice::from(b_o2);
        wd.out2_rht = NcBufferSlice::from(b_o2r);
        wd.M = M;
        wd.hidden = D;
        wd.max_forget = kNcMaxForget;
        wd.eps = kNcRmsNormEps;
        wd.rht_seed1 = seed1;
        wd.rht_seed2 = seed2;
        wd.has_write = true;
        wd.has_read2 = true;

        run_sync(queue, [&](id<MTLComputeCommandEncoder> enc) {
            kd.encode_wide_write_read_rmsnorm(enc, wd);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            kd.encode_rht128(enc, NcBufferSlice::from(b_o1), NcBufferSlice::from(b_o1r_standalone), M, D, seed1);
            kd.encode_rht128(enc, NcBufferSlice::from(b_o2), NcBufferSlice::from(b_o2r_standalone), M, D, seed2);
        });

        // CPU exact reference matching wide_residual.py
        std::vector<float> ref_st(size_t(M) * 3u * D);
        std::vector<float> ref_o1(size_t(M) * D), ref_o2(size_t(M) * D);
        std::vector<float> ref_o1r(size_t(M) * D);
        float wf[3], rf[3], r1f[3], r2f[3];
        for (int s = 0; s < 3; ++s) {
            wf[s]  = bf16_to_float(float_to_bf16_rne(2.0f * cpu_sigmoid(w_logit[static_cast<size_t>(s)])));
            rf[s]  = bf16_to_float(float_to_bf16_rne(1.0f - kNcMaxForget * cpu_sigmoid(-r_logit[static_cast<size_t>(s)])));
            r1f[s] = bf16_to_float(float_to_bf16_rne(cpu_sigmoid(rd1_logit[static_cast<size_t>(s)])));
            r2f[s] = bf16_to_float(float_to_bf16_rne(cpu_sigmoid(rd2_logit[static_cast<size_t>(s)])));
        }
        for (uint32_t m = 0; m < M; ++m) {
            std::vector<float> r1(D), r2(D);
            double sq1 = 0.0, sq2 = 0.0;
            for (uint32_t d = 0; d < D; ++d) {
                const float u = bf16_to_float(float_to_bf16_rne(
                    bf16_to_float(upd1[size_t(m) * D + d]) + bf16_to_float(upd2[size_t(m) * D + d])));
                float st_new[3];
                for (int s = 0; s < 3; ++s) {
                    const float cur = bf16_to_float(streams[(size_t(m) * 3u + size_t(s)) * D + d]);
                    st_new[s] = bf16_to_float(float_to_bf16_rne(cur * rf[s] + u * wf[s]));
                    ref_st[(size_t(m) * 3u + size_t(s)) * D + d] = st_new[s];
                }
                r1[d] = bf16_to_float(float_to_bf16_rne(st_new[0] * r1f[0] + st_new[1] * r1f[1] + st_new[2] * r1f[2]));
                r2[d] = bf16_to_float(float_to_bf16_rne(st_new[0] * r2f[0] + st_new[1] * r2f[1] + st_new[2] * r2f[2]));
                sq1 += double(r1[d]) * double(r1[d]);
                sq2 += double(r2[d]) * double(r2[d]);
            }
            const float inv1 = static_cast<float>(1.0 / std::sqrt(sq1 / D + kNcRmsNormEps));
            const float inv2 = static_cast<float>(1.0 / std::sqrt(sq2 / D + kNcRmsNormEps));
            for (uint32_t d = 0; d < D; ++d) {
                ref_o1[size_t(m) * D + d] = bf16_to_float(float_to_bf16_rne(r1[d] * inv1 * bf16_to_float(nw1[d])));
                ref_o2[size_t(m) * D + d] = bf16_to_float(float_to_bf16_rne(r2[d] * inv2 * bf16_to_float(nw2[d])));
            }
            for (uint32_t blk = 0; blk < D; blk += 128u) {
                float v[128];
                for (uint32_t i = 0; i < 128u; ++i) {
                    v[i] = ref_o1[size_t(m) * D + blk + i] * rht_sign(seed1, blk + i);
                }
                fwht128_inplace(v);
                for (uint32_t i = 0; i < 128u; ++i) ref_o1r[size_t(m) * D + blk + i] = v[i];
            }
        }

        const auto e_st = compare_bf16_vs_f32(static_cast<const bf16_t*>(b_st.contents), ref_st.data(), ref_st.size());
        const auto e_o1 = compare_bf16_vs_f32(static_cast<const bf16_t*>(b_o1.contents), ref_o1.data(), ref_o1.size());
        const auto e_o2 = compare_bf16_vs_f32(static_cast<const bf16_t*>(b_o2.contents), ref_o2.data(), ref_o2.size());
        const auto e_r1 = compare_bf16_vs_f32(static_cast<const bf16_t*>(b_o1r.contents), ref_o1r.data(), ref_o1r.size());
        const size_t r1_ulp = count_bf16_bit_diffs(static_cast<const bf16_t*>(b_o1r.contents),
                                                   static_cast<const bf16_t*>(b_o1r_standalone.contents), ref_o1.size());
        const size_t r2_ulp = count_bf16_bit_diffs(static_cast<const bf16_t*>(b_o2r.contents),
                                                   static_cast<const bf16_t*>(b_o2r_standalone.contents), ref_o2.size());
        rep.check(e_st.max_abs <= 1e-2 && e_o1.max_abs <= 2e-2 && e_o2.max_abs <= 2e-2 &&
                  e_r1.max_abs <= 2e-2 && r1_ulp == 0 && r2_ulp == 0,
                  "nc_wide_write_read_rmsnorm+RHT (D=" + std::to_string(D) + ")",
                  fmt_err(e_o1) + " rht_0ulp=" + std::to_string(r1_ulp + r2_ulp));
    }

    // 1.4 Final Wide Readout + RMSNorm + RHT-128
    {
        const uint32_t M = 3, D = 3072;
        auto streams = rand_bf16(rng, size_t(M) * 3u * D, -1.0f, 1.0f);
        auto rl = rand_f32(rng, 3, -1.0f, 1.0f);
        auto nw = rand_bf16(rng, D, 0.5f, 1.5f);
        const uint32_t seed = nemochonk_rht128_seed(0, NemoChonkRhtSite::MixerIn);
        id<MTLBuffer> b_st = upload_vec(dev, streams);
        id<MTLBuffer> b_rl = upload_vec(dev, rl);
        id<MTLBuffer> b_nw = upload_vec(dev, nw);
        id<MTLBuffer> b_y = make_buf(dev, size_t(M) * D * 2u);
        id<MTLBuffer> b_yr = make_buf(dev, size_t(M) * D * 2u);
        id<MTLBuffer> b_yr_ref = make_buf(dev, size_t(M) * D * 2u);
        run_sync(queue, [&](id<MTLComputeCommandEncoder> enc) {
            kd.encode_wide_readout_rmsnorm(enc, NcBufferSlice::from(b_st), NcBufferSlice::from(b_rl),
                                           NcBufferSlice::from(b_nw), NcBufferSlice::from(b_y),
                                           NcBufferSlice::from(b_yr), M, D, kNcRmsNormEps, seed, true);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            kd.encode_rht128(enc, NcBufferSlice::from(b_y), NcBufferSlice::from(b_yr_ref), M, D, seed);
        });
        std::vector<float> ref(size_t(M) * D);
        float rf[3];
        for (int s = 0; s < 3; ++s) rf[s] = bf16_to_float(float_to_bf16_rne(cpu_sigmoid(rl[static_cast<size_t>(s)])));
        for (uint32_t m = 0; m < M; ++m) {
            std::vector<float> rd(D);
            double sq = 0.0;
            for (uint32_t d = 0; d < D; ++d) {
                float v = 0.0f;
                for (int s = 0; s < 3; ++s) v += bf16_to_float(streams[(size_t(m) * 3u + size_t(s)) * D + d]) * rf[s];
                rd[d] = bf16_to_float(float_to_bf16_rne(v));
                sq += double(rd[d]) * double(rd[d]);
            }
            const float inv = static_cast<float>(1.0 / std::sqrt(sq / D + kNcRmsNormEps));
            for (uint32_t d = 0; d < D; ++d) ref[size_t(m) * D + d] = rd[d] * inv * bf16_to_float(nw[d]);
        }
        const auto ey = compare_bf16_vs_f32(static_cast<const bf16_t*>(b_y.contents), ref.data(), ref.size());
        const size_t rdiff = count_bf16_bit_diffs(static_cast<const bf16_t*>(b_yr.contents),
                                                  static_cast<const bf16_t*>(b_yr_ref.contents), ref.size());
        rep.check(ey.max_abs <= 2e-2 && rdiff == 0, "nc_wide_readout_rmsnorm+RHT (D=3072)",
                  fmt_err(ey) + " rht_0ulp=" + std::to_string(rdiff));
    }

    // 1.5 Standalone RMSNorm (D=768, 2048, 3072) + RHT-128
    for (uint32_t D : {768u, 2048u, 3072u}) {
        const uint32_t M = 4;
        auto x = rand_bf16(rng, size_t(M) * D, -2.0f, 2.0f);
        auto w = rand_bf16(rng, D, 0.5f, 1.5f);
        const uint32_t seed = nemochonk_rht128_seed(7, NemoChonkRhtSite::LatentUpIn);
        id<MTLBuffer> b_x = upload_vec(dev, x);
        id<MTLBuffer> b_w = upload_vec(dev, w);
        id<MTLBuffer> b_y = make_buf(dev, size_t(M) * D * 2u);
        id<MTLBuffer> b_yr = make_buf(dev, size_t(M) * D * 2u);
        id<MTLBuffer> b_yr_ref = make_buf(dev, size_t(M) * D * 2u);
        run_sync(queue, [&](id<MTLComputeCommandEncoder> enc) {
            kd.encode_rmsnorm(enc, NcBufferSlice::from(b_x), NcBufferSlice::from(b_w),
                              NcBufferSlice::from(b_y), NcBufferSlice::from(b_yr), M, D, kNcRmsNormEps, seed, true);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            kd.encode_rht128(enc, NcBufferSlice::from(b_y), NcBufferSlice::from(b_yr_ref), M, D, seed);
        });
        std::vector<float> ref(size_t(M) * D);
        for (uint32_t m = 0; m < M; ++m) {
            double sq = 0.0;
            for (uint32_t d = 0; d < D; ++d) {
                const double v = bf16_to_float(x[size_t(m) * D + d]);
                sq += v * v;
            }
            const float inv = static_cast<float>(1.0 / std::sqrt(sq / D + kNcRmsNormEps));
            for (uint32_t d = 0; d < D; ++d) {
                ref[size_t(m) * D + d] = bf16_to_float(x[size_t(m) * D + d]) * inv * bf16_to_float(w[d]);
            }
        }
        const auto ey = compare_bf16_vs_f32(static_cast<const bf16_t*>(b_y.contents), ref.data(), ref.size());
        const size_t rdiff = count_bf16_bit_diffs(static_cast<const bf16_t*>(b_yr.contents),
                                                  static_cast<const bf16_t*>(b_yr_ref.contents), ref.size());
        rep.check(ey.max_abs <= 2e-2 && rdiff == 0, "nc_rmsnorm+RHT (D=" + std::to_string(D) + ")",
                  fmt_err(ey) + " rht_0ulp=" + std::to_string(rdiff));
    }

    // 1.6 LayerNorm (eps=1e-6, D=128 & D=3072) + RHT-128
    for (uint32_t D : {128u, 3072u}) {
        const uint32_t M = 4;
        auto x = rand_bf16(rng, size_t(M) * D, -3.0f, 4.0f);
        auto w = rand_bf16(rng, D, 0.5f, 1.5f);
        auto b = rand_bf16(rng, D, -0.5f, 0.5f);
        const uint32_t seed = nemochonk_rht128_seed(9, NemoChonkRhtSite::IdxQIn);
        id<MTLBuffer> bx = upload_vec(dev, x);
        id<MTLBuffer> bw = upload_vec(dev, w);
        id<MTLBuffer> bb = upload_vec(dev, b);
        id<MTLBuffer> by = make_buf(dev, size_t(M) * D * 2u);
        id<MTLBuffer> byr = make_buf(dev, size_t(M) * D * 2u);
        id<MTLBuffer> byr_ref = make_buf(dev, size_t(M) * D * 2u);
        run_sync(queue, [&](id<MTLComputeCommandEncoder> enc) {
            kd.encode_layernorm(enc, NcBufferSlice::from(bx), NcBufferSlice::from(bw), NcBufferSlice::from(bb),
                                NcBufferSlice::from(by), NcBufferSlice::from(byr), M, D, kNcIdxNormEps, seed, true);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            kd.encode_rht128(enc, NcBufferSlice::from(by), NcBufferSlice::from(byr_ref), M, D, seed);
        });
        std::vector<float> ref(size_t(M) * D);
        for (uint32_t m = 0; m < M; ++m) {
            double mean = 0.0;
            for (uint32_t d = 0; d < D; ++d) mean += bf16_to_float(x[size_t(m) * D + d]);
            mean /= D;
            double var = 0.0;
            for (uint32_t d = 0; d < D; ++d) {
                const double diff = bf16_to_float(x[size_t(m) * D + d]) - mean;
                var += diff * diff;
            }
            var /= D;
            const double inv = 1.0 / std::sqrt(var + kNcIdxNormEps);
            for (uint32_t d = 0; d < D; ++d) {
                ref[size_t(m) * D + d] = static_cast<float>(
                    (bf16_to_float(x[size_t(m) * D + d]) - mean) * inv * bf16_to_float(w[d]) + bf16_to_float(b[d]));
            }
        }
        const auto ey = compare_bf16_vs_f32(static_cast<const bf16_t*>(by.contents), ref.data(), ref.size());
        const size_t rdiff = count_bf16_bit_diffs(static_cast<const bf16_t*>(byr.contents),
                                                  static_cast<const bf16_t*>(byr_ref.contents), ref.size());
        rep.check(ey.max_abs <= 2e-2 && rdiff == 0, "nc_layernorm+RHT (D=" + std::to_string(D) + ", eps=1e-6)",
                  fmt_err(ey) + " rht_0ulp=" + std::to_string(rdiff));
    }

    // 1.7 nc_add_bf16
    {
        const uint32_t M = 4, D = 3072;
        auto a = rand_bf16(rng, size_t(M) * D, -2.0f, 2.0f);
        auto b = rand_bf16(rng, size_t(M) * D, -2.0f, 2.0f);
        id<MTLBuffer> ba = upload_vec(dev, a), bb = upload_vec(dev, b), bd = make_buf(dev, size_t(M) * D * 2u);
        run_sync(queue, [&](id<MTLComputeCommandEncoder> enc) {
            kd.encode_add_bf16(enc, NcBufferSlice::from(ba), NcBufferSlice::from(bb), NcBufferSlice::from(bd), M, D);
        });
        std::vector<bf16_t> ref(size_t(M) * D);
        for (size_t i = 0; i < ref.size(); ++i) ref[i] = float_to_bf16_rne(bf16_to_float(a[i]) + bf16_to_float(b[i]));
        const size_t diffs = count_bf16_bit_diffs(static_cast<const bf16_t*>(bd.contents), ref.data(), ref.size());
        rep.check(diffs == 0, "nc_add_bf16 (M=4, D=3072)", "bit_diffs=" + std::to_string(diffs));
    }
}

// ============================================================================
// SUITE 2: Dense Trunk Linears, ClampedReLU2 MLP, Sparse A6 Inline & Argmax
// ============================================================================

static std::vector<float> cpu_matmul_bf16_f32(const bf16_t* X, const float* W, uint32_t M, uint32_t N, uint32_t K) {
    std::vector<float> Y(size_t(M) * N, 0.0f);
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t n = 0; n < N; ++n) {
            double acc = 0.0;
            const bf16_t* xr = X + size_t(m) * K;
            const float* wr = W + size_t(n) * K;
            for (uint32_t k = 0; k < K; ++k) acc += double(bf16_to_float(xr[k])) * double(wr[k]);
            Y[size_t(m) * N + n] = static_cast<float>(acc);
        }
    }
    return Y;
}

static void test_suite2_dense_linears_and_argmax(
    id<MTLDevice> dev, id<MTLCommandQueue> queue, const NemoChonkKernelDispatcher& kd,
    std::mt19937& rng, TestReport& rep
) {
    std::printf("\n=== Suite 2: Dense Linears, ClampedReLU2 MLP, Sparse A6 Inline & Argmax ===\n");

    // 2.1 BF16 linears (M=1 regular & SK, M=4, M=37 NAX m32, M=64 NAX m64, including non-mult-of-8 K=588!)
    struct Bf16Case { uint32_t M, N, K; const char* tag; };
    for (auto c : {Bf16Case{1, 256, 588, "M=1,K=588"}, Bf16Case{1, 96, 1536, "M=1,SK"},
                   Bf16Case{1, 640, 1024, "M=1,NR2"}, Bf16Case{4, 256, 588, "M=4,K=588"},
                   Bf16Case{37, 256, 588, "M=37,NAX32,K=588"}, Bf16Case{64, 256, 768, "M=64,NAX64"}}) {
        auto x = rand_bf16(rng, size_t(c.M) * c.K, -0.5f, 0.5f);
        auto w = rand_bf16(rng, size_t(c.N) * c.K, -0.5f, 0.5f);
        std::vector<float> wf(w.size());
        for (size_t i = 0; i < w.size(); ++i) wf[i] = bf16_to_float(w[i]);
        auto ref = cpu_matmul_bf16_f32(x.data(), wf.data(), c.M, c.N, c.K);

        auto mw = make_mock_bf16(dev, w, c.N, c.K);
        id<MTLBuffer> bx = upload_vec(dev, x);
        id<MTLBuffer> by = make_buf(dev, size_t(c.M) * c.N * 2u);
        NcLinearDesc ld{};
        ld.x = NcBufferSlice::from(bx); ld.weight = &mw.tensor; ld.y = NcBufferSlice::from(by); ld.M = c.M;
        run_sync(queue, [&](id<MTLComputeCommandEncoder> enc) { kd.encode_linear(enc, ld); });
        const auto e = compare_bf16_vs_f32(static_cast<const bf16_t*>(by.contents), ref.data(), ref.size());
        rep.check(e.cosine > 0.9999 && e.max_abs < 0.08, std::string("nc_linear_bf16 (") + c.tag + ")", fmt_err(e));
    }

    // 2.2 RHT128_LM5_G128 (M=1 SK/NR1/NR2, M=4, M=37 NAX32, M=64 NAX64) + end-to-end RHT parity
    struct Lm5Case { uint32_t M, N, K; const char* tag; };
    for (auto c : {Lm5Case{1, 256, 1024, "M=1,SK"}, Lm5Case{1, 1024, 1024, "M=1,NR1"},
                   Lm5Case{1, 4352, 512, "M=1,NR2"}, Lm5Case{4, 512, 1024, "M=4"},
                   Lm5Case{37, 256, 512, "M=37,NAX32"}, Lm5Case{64, 256, 512, "M=64,NAX64"}}) {
        const uint32_t seed = nemochonk_rht128_seed(3, NemoChonkRhtSite::MixerIn);
        auto x = rand_bf16(rng, size_t(c.M) * c.K, -0.5f, 0.5f);
        auto w = rand_bf16(rng, size_t(c.N) * c.K, -0.3f, 0.3f);
        const size_t n_grp = c.K / kRhtLm5GroupSize;
        std::vector<uint8_t> wq(size_t(c.N) * n_grp * kRhtLm5GroupBytes);
        std::vector<uint16_t> ws(size_t(c.N) * n_grp);
        quantize_rows_rht128_lm5(w.data(), c.N, c.K, seed, wq.data(), ws.data());

        // Dequantize rotated weights for exact GPU-vs-CPU parity
        std::vector<float> w_rot(size_t(c.N) * c.K);
        for (uint32_t n = 0; n < c.N; ++n) {
            for (size_t g = 0; g < n_grp; ++g) {
                dequantize_rht128_lm5_group_rot(
                    wq.data() + (size_t(n) * n_grp + g) * kRhtLm5GroupBytes,
                    ws[size_t(n) * n_grp + g],
                    w_rot.data() + size_t(n) * c.K + g * 128u);
            }
        }
        auto mw = make_mock_quant(dev, DType::RHT128_LM5_G128, c.N, c.K,
                                  wq.data(), wq.size(), ws.data(), ws.size() * 2u, seed);
        id<MTLBuffer> bx = upload_vec(dev, x);
        id<MTLBuffer> bx_rht = make_buf(dev, size_t(c.M) * c.K * 2u);
        id<MTLBuffer> by = make_buf(dev, size_t(c.M) * c.N * 2u);
        NcLinearDesc ld{};
        ld.x = NcBufferSlice::from(bx_rht); ld.weight = &mw.tensor; ld.y = NcBufferSlice::from(by); ld.M = c.M;
        run_sync(queue, [&](id<MTLComputeCommandEncoder> enc) {
            kd.encode_rht128(enc, NcBufferSlice::from(bx), NcBufferSlice::from(bx_rht), c.M, c.K, seed);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            kd.encode_linear(enc, ld);
        });
        auto ref = cpu_matmul_bf16_f32(static_cast<const bf16_t*>(bx_rht.contents), w_rot.data(), c.M, c.N, c.K);
        const auto e = compare_bf16_vs_f32(static_cast<const bf16_t*>(by.contents), ref.data(), ref.size());
        rep.check(e.cosine > 0.9999 && e.max_abs < 0.08, std::string("nc_linear_lm5 (") + c.tag + ")", fmt_err(e));
    }

    // 2.3 AFFINE6_G64 (M=1, M=1 SK, M=4, M=37 NAX32, M=64 NAX64) + Fused lm_head Argmax + Standalone Argmax
    for (auto c : {Lm5Case{1, 256, 1024, "M=1,SK"}, Lm5Case{1, 1024, 1024, "M=1"},
                   Lm5Case{4, 512, 1024, "M=4"}, Lm5Case{37, 256, 512, "M=37,NAX32"},
                   Lm5Case{64, 256, 512, "M=64,NAX64"}}) {
        auto x = rand_bf16(rng, size_t(c.M) * c.K, -0.5f, 0.5f);
        auto w = rand_bf16(rng, size_t(c.N) * c.K, -0.3f, 0.3f);
        const size_t ng = c.K / kGroupSize;
        std::vector<uint8_t> wq(size_t(c.N) * ng * kAffine6GroupBytes);
        std::vector<AffineScaleBias> wsb(size_t(c.N) * ng);
        quantize_rows_affine6(w.data(), c.N, c.K, wq.data(), wsb.data());
        std::vector<float> wd(size_t(c.N) * c.K);
        for (uint32_t n = 0; n < c.N; ++n) {
            for (size_t g = 0; g < ng; ++g) {
                bf16_t tmp[64];
                dequantize_affine6_group(wq.data() + (size_t(n) * ng + g) * kAffine6GroupBytes, wsb[size_t(n) * ng + g], tmp);
                for (int i = 0; i < 64; ++i) wd[size_t(n) * c.K + g * 64u + size_t(i)] = bf16_to_float(tmp[i]);
            }
        }
        auto mw = make_mock_quant(dev, DType::AFFINE6_G64, c.N, c.K,
                                  wq.data(), wq.size(), wsb.data(), wsb.size() * sizeof(AffineScaleBias));
        id<MTLBuffer> bx = upload_vec(dev, x);
        id<MTLBuffer> by = make_buf(dev, size_t(c.M) * c.N * 4u);
        NcLinearDesc ld{};
        ld.x = NcBufferSlice::from(bx); ld.weight = &mw.tensor; ld.y = NcBufferSlice::from(by);
        ld.M = c.M; ld.out_is_f32 = true;
        run_sync(queue, [&](id<MTLComputeCommandEncoder> enc) { kd.encode_linear(enc, ld); });
        auto ref = cpu_matmul_bf16_f32(x.data(), wd.data(), c.M, c.N, c.K);
        const auto e = compare_f32(static_cast<const float*>(by.contents), ref.data(), ref.size());
        rep.check(e.cosine > 0.99999 && e.max_abs < 0.03, std::string("nc_linear_a6 f32 (") + c.tag + ")", fmt_err(e));
    }

    // Fused lm_head_a6_argmax_m1 vs FP32 lm_head + CPU argmax
    {
        const uint32_t N = 16384, K = 1024;
        auto x = rand_bf16(rng, K, -0.5f, 0.5f);
        auto w = rand_bf16(rng, size_t(N) * K, -0.3f, 0.3f);
        const size_t ng = K / kGroupSize;
        std::vector<uint8_t> wq(size_t(N) * ng * kAffine6GroupBytes);
        std::vector<AffineScaleBias> wsb(size_t(N) * ng);
        quantize_rows_affine6(w.data(), N, K, wq.data(), wsb.data());
        auto mw = make_mock_quant(dev, DType::AFFINE6_G64, N, K,
                                  wq.data(), wq.size(), wsb.data(), wsb.size() * sizeof(AffineScaleBias));
        id<MTLBuffer> bx = upload_vec(dev, x);
        id<MTLBuffer> blogits = make_buf(dev, size_t(N) * 4u);
        id<MTLBuffer> bpart = make_buf(dev, size_t((N + 63u) / 64u) * 8u);
        id<MTLBuffer> bid = make_buf(dev, 16u);
        id<MTLBuffer> bval = make_buf(dev, 16u);
        NcLinearDesc ld{};
        ld.x = NcBufferSlice::from(bx); ld.weight = &mw.tensor; ld.y = NcBufferSlice::from(blogits);
        ld.M = 1; ld.out_is_f32 = true;
        run_sync(queue, [&](id<MTLComputeCommandEncoder> enc) {
            kd.encode_linear(enc, ld);
            kd.encode_lm_head_a6_argmax_m1(enc, NcBufferSlice::from(bx), mw.tensor,
                                           NcBufferSlice::from(bpart), NcBufferSlice::from(bid), NcBufferSlice::from(bval));
        });
        const float* lg = static_cast<const float*>(blogits.contents);
        int best_i = 0; float best_v = lg[0];
        for (uint32_t i = 1; i < N; ++i) {
            if (lg[i] > best_v) { best_v = lg[i]; best_i = static_cast<int>(i); }
        }
        const int got_i = static_cast<const int*>(bid.contents)[0];
        const float got_v = static_cast<const float*>(bval.contents)[0];
        char det[128];
        std::snprintf(det, sizeof(det), "id=%d(ref=%d) val=%.4f(ref=%.4f)", got_i, best_i, got_v, best_v);
        rep.check(got_i == best_i && std::abs(got_v - best_v) < 1e-4f, "nc_lm_head_a6_argmax_m1 (V=16384)", det);
    }

    // Standalone argmax (2-stage AND 1-stage with deliberate ties -> lowest ID MUST win!)
    {
        for (uint32_t mode = 0; mode < 2; ++mode) {
            const uint32_t M = (mode == 0) ? 4u : 10u;
            const uint32_t V = (mode == 0) ? 32768u : 5003u;
            auto lg = rand_f32(rng, size_t(M) * V, -5.0f, 5.0f);
            // Plant exact ties across threadgroups
            std::vector<int> exp_id(M);
            for (uint32_t m = 0; m < M; ++m) {
                const uint32_t p1 = 137u + m * 19u;
                const uint32_t p2 = V - 101u - m * 7u;
                lg[size_t(m) * V + p1] = 12.5f;
                lg[size_t(m) * V + p2] = 12.5f;
                exp_id[m] = static_cast<int>(p1);
            }
            id<MTLBuffer> blg = upload_vec(dev, lg);
            id<MTLBuffer> bpart = make_buf(dev, nc_argmax_partials_bytes(M));
            id<MTLBuffer> bids = make_buf(dev, size_t(M) * 4u);
            id<MTLBuffer> bvals = make_buf(dev, size_t(M) * 4u);
            run_sync(queue, [&](id<MTLComputeCommandEncoder> enc) {
                kd.encode_argmax_f32(enc, NcBufferSlice::from(blg), NcBufferSlice::from(bids),
                                     NcBufferSlice::from(bvals),
                                     (mode == 0) ? NcBufferSlice::from(bpart) : NcBufferSlice{}, M, V);
            });
            bool ok = true;
            const int* got = static_cast<const int*>(bids.contents);
            const float* gv = static_cast<const float*>(bvals.contents);
            for (uint32_t m = 0; m < M; ++m) {
                if (got[m] != exp_id[m] || gv[m] != 12.5f) ok = false;
            }
            rep.check(ok, mode == 0 ? "nc_argmax_f32 2-stage (ties, lowest-ID)" : "nc_argmax_f32 1-stage (ties, lowest-ID)");
        }
    }

    // 2.4 AFFINE8_G64 & AFFINE4_G64
    {
        const uint32_t N = 256, K = 512;
        auto w = rand_bf16(rng, size_t(N) * K, -0.3f, 0.3f);
        const size_t ng = K / kGroupSize;
        std::vector<uint8_t> wq8(size_t(N) * ng * kAffine8GroupBytes);
        std::vector<AffineScaleBias> sb8(size_t(N) * ng);
        quantize_rows_affine8(w.data(), N, K, wq8.data(), sb8.data());
        std::vector<float> wd8(size_t(N) * K);
        for (uint32_t n = 0; n < N; ++n) for (size_t g = 0; g < ng; ++g) {
            bf16_t tmp[64];
            dequantize_affine8_group(wq8.data() + (size_t(n) * ng + g) * kAffine8GroupBytes, sb8[size_t(n) * ng + g], tmp);
            for (int i = 0; i < 64; ++i) wd8[size_t(n) * K + g * 64u + size_t(i)] = bf16_to_float(tmp[i]);
        }
        auto mw8 = make_mock_quant(dev, DType::AFFINE8_G64, N, K, wq8.data(), wq8.size(), sb8.data(), sb8.size() * 4u);
        for (uint32_t M : {1u, 4u, 37u}) {
            auto x = rand_bf16(rng, size_t(M) * K, -0.5f, 0.5f);
            id<MTLBuffer> bx = upload_vec(dev, x), by = make_buf(dev, size_t(M) * N * 2u);
            NcLinearDesc ld{}; ld.x = NcBufferSlice::from(bx); ld.weight = &mw8.tensor; ld.y = NcBufferSlice::from(by); ld.M = M;
            run_sync(queue, [&](id<MTLComputeCommandEncoder> enc) { kd.encode_linear(enc, ld); });
            auto ref = cpu_matmul_bf16_f32(x.data(), wd8.data(), M, N, K);
            const auto e = compare_bf16_vs_f32(static_cast<const bf16_t*>(by.contents), ref.data(), ref.size());
            rep.check(e.cosine > 0.9999 && e.max_abs < 0.05, "nc_linear_a8 (M=" + std::to_string(M) + ")", fmt_err(e));
        }

        std::vector<uint8_t> wq4(size_t(N) * ng * kAffine4GroupBytes);
        std::vector<AffineScaleBias> sb4(size_t(N) * ng);
        quantize_rows_affine4(w.data(), N, K, wq4.data(), sb4.data());
        std::vector<float> wd4(size_t(N) * K);
        for (uint32_t n = 0; n < N; ++n) for (size_t g = 0; g < ng; ++g) {
            dequantize_affine4_group_f32(wq4.data() + (size_t(n) * ng + g) * kAffine4GroupBytes, sb4[size_t(n) * ng + g],
                                         wd4.data() + size_t(n) * K + g * 64u);
        }
        auto mw4 = make_mock_quant(dev, DType::AFFINE4_G64, N, K, wq4.data(), wq4.size(), sb4.data(), sb4.size() * 4u);
        for (uint32_t M : {1u, 37u}) {
            auto x = rand_bf16(rng, size_t(M) * K, -0.5f, 0.5f);
            id<MTLBuffer> bx = upload_vec(dev, x), by = make_buf(dev, size_t(M) * N * 2u);
            NcLinearDesc ld{}; ld.x = NcBufferSlice::from(bx); ld.weight = &mw4.tensor; ld.y = NcBufferSlice::from(by); ld.M = M;
            run_sync(queue, [&](id<MTLComputeCommandEncoder> enc) { kd.encode_linear(enc, ld); });
            auto ref = cpu_matmul_bf16_f32(x.data(), wd4.data(), M, N, K);
            const auto e = compare_bf16_vs_f32(static_cast<const bf16_t*>(by.contents), ref.data(), ref.size());
            rep.check(e.cosine > 0.9999 && e.max_abs < 0.05, "nc_linear_a4 (M=" + std::to_string(M) + ")", fmt_err(e));
        }
    }

    // 2.5 ClampedReLU2 MLP + Compaction + Sparse & Dense AFFINE6_G64_T_INLINE (N=512, K=4096)
    {
        const uint32_t N = 512, K = 4096;
        const size_t n_tiles = N / 256u;
        auto w_rowmajor = rand_bf16(rng, size_t(N) * K, -0.2f, 0.2f);
        std::vector<uint8_t> wt_inline(size_t(K) * n_tiles * kAffine6TInlineTileBytes);
        std::vector<float> wd(size_t(N) * K);
        for (uint32_t k = 0; k < K; ++k) {
            for (size_t t = 0; t < n_tiles; ++t) {
                bf16_t col256[256];
                for (uint32_t r = 0; r < 256u; ++r) col256[r] = w_rowmajor[(t * 256u + r) * K + k];
                uint8_t* tile_ptr = wt_inline.data() + (size_t(k) * n_tiles + t) * kAffine6TInlineTileBytes;
                quantize_affine6_t_inline_tile(col256, tile_ptr);
                bf16_t deq[256];
                dequantize_affine6_t_inline_tile(tile_ptr, deq);
                for (uint32_t r = 0; r < 256u; ++r) wd[(t * 256u + r) * K + k] = bf16_to_float(deq[r]);
            }
        }
        auto mwt = make_mock_quant(dev, DType::AFFINE6_G64_T_INLINE, N, K, wt_inline.data(), wt_inline.size(), nullptr, 0);

        // Test sparse M=1, M=4 (~75% zeros) AND nnz==0 edge case!
        for (uint32_t M : {1u, 4u}) {
            auto pre = rand_bf16(rng, size_t(M) * K, -2.5f, 0.8f); // ~75% negative -> 0 after ReLU!
            pre[0] = float_to_bf16_rne(100.0f); // check clamping saturation -> 16^2 = 256
            id<MTLBuffer> bpre = upload_vec(dev, pre);
            id<MTLBuffer> bdense = make_buf(dev, size_t(M) * K * 2u);
            id<MTLBuffer> bidx = make_buf(dev, size_t(K) * 4u);
            id<MTLBuffer> bval = make_buf(dev, size_t(K) * 16u);
            id<MTLBuffer> bnnz = make_buf(dev, 16u);
            id<MTLBuffer> bpart = make_buf(dev, 8u * 4u * size_t(N) * 4u);
            id<MTLBuffer> by_sp = make_buf(dev, size_t(M) * N * 2u);
            id<MTLBuffer> by_dn = make_buf(dev, size_t(M) * N * 2u);

            NcSparseA6InlineDesc sd{};
            sd.active_idx = NcBufferSlice::from(bidx);
            sd.active_val = NcBufferSlice::from(bval);
            sd.nnz_buf = NcBufferSlice::from(bnnz);
            sd.weight = &mwt.tensor;
            sd.partials_f32 = NcBufferSlice::from(bpart);
            sd.y = NcBufferSlice::from(by_sp);
            sd.M = M;
            sd.num_splits = 8;

            NcLinearDesc ld{};
            ld.x = NcBufferSlice::from(bdense); ld.weight = &mwt.tensor; ld.y = NcBufferSlice::from(by_dn); ld.M = M;

            run_sync(queue, [&](id<MTLComputeCommandEncoder> enc) {
                kd.encode_clamped_relu2_mlp_compact(enc, NcBufferSlice::from(bpre), NcBufferSlice::from(bdense),
                                                    NcBufferSlice::from(bidx), NcBufferSlice::from(bval),
                                                    NcBufferSlice::from(bnnz), M, K, true, kNcClampScale);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                kd.encode_linear_a6_inline_sparse(enc, sd);
                kd.encode_linear(enc, ld);
            });

            std::vector<bf16_t> act_ref(size_t(M) * K);
            for (size_t i = 0; i < act_ref.size(); ++i) {
                act_ref[i] = float_to_bf16_rne(cpu_clamped_relu2_mlp(bf16_to_float(pre[i]), kNcClampScale));
            }
            const auto y_ref = cpu_matmul_bf16_f32(act_ref.data(), wd.data(), M, N, K);
            const auto e_sp = compare_bf16_vs_f32(static_cast<const bf16_t*>(by_sp.contents), y_ref.data(), y_ref.size());
            const auto e_dn = compare_bf16_vs_f32(static_cast<const bf16_t*>(by_dn.contents), y_ref.data(), y_ref.size());
            const uint32_t nnz = static_cast<const uint32_t*>(bnnz.contents)[0];
            char det[160];
            std::snprintf(det, sizeof(det), "nnz=%u/%u sparse(%s) dense_max=%.2e",
                          nnz, K, fmt_err(e_sp).c_str(), e_dn.max_abs);
            rep.check(e_sp.cosine > 0.9999 && e_dn.cosine > 0.9999 && e_sp.max_abs < 0.2,
                      "AFFINE6_G64_T_INLINE sparse+dense (M=" + std::to_string(M) + ")", det);
        }

        // nnz == 0 safety test
        {
            std::vector<bf16_t> all_neg(K, float_to_bf16_rne(-1.0f));
            id<MTLBuffer> bpre = upload_vec(dev, all_neg);
            id<MTLBuffer> bidx = make_buf(dev, size_t(K) * 4u);
            id<MTLBuffer> bval = make_buf(dev, size_t(K) * 4u);
            id<MTLBuffer> bnnz = make_buf(dev, 16u);
            id<MTLBuffer> by = make_buf(dev, size_t(N) * 2u);
            std::memset(by.contents, 0x7F, size_t(N) * 2u); // poison output
            NcSparseA6InlineDesc sd{};
            sd.active_idx = NcBufferSlice::from(bidx); sd.active_val = NcBufferSlice::from(bval);
            sd.nnz_buf = NcBufferSlice::from(bnnz); sd.weight = &mwt.tensor; sd.y = NcBufferSlice::from(by); sd.M = 1;
            run_sync(queue, [&](id<MTLComputeCommandEncoder> enc) {
                kd.encode_clamped_relu2_mlp_compact(enc, NcBufferSlice::from(bpre), NcBufferSlice{},
                                                    NcBufferSlice::from(bidx), NcBufferSlice::from(bval),
                                                    NcBufferSlice::from(bnnz), 1, K, false, kNcClampScale);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                kd.encode_linear_a6_inline_sparse(enc, sd);
            });
            const uint32_t nnz = static_cast<const uint32_t*>(bnnz.contents)[0];
            bool all_zero = (nnz == 0u);
            for (uint32_t i = 0; i < N; ++i) if (bf16_to_float(static_cast<const bf16_t*>(by.contents)[i]) != 0.0f) all_zero = false;
            rep.check(all_zero, "AFFINE6_G64_T_INLINE sparse nnz==0 safety", "nnz=" + std::to_string(nnz));
        }

        // Dense NAX M=37 (m32) and M=64 (m64)
        for (uint32_t M : {37u, 64u}) {
            auto x = rand_bf16(rng, size_t(M) * K, -0.5f, 0.5f);
            id<MTLBuffer> bx = upload_vec(dev, x), by = make_buf(dev, size_t(M) * N * 2u);
            NcLinearDesc ld{}; ld.x = NcBufferSlice::from(bx); ld.weight = &mwt.tensor; ld.y = NcBufferSlice::from(by); ld.M = M;
            run_sync(queue, [&](id<MTLComputeCommandEncoder> enc) { kd.encode_linear(enc, ld); });
            auto ref = cpu_matmul_bf16_f32(x.data(), wd.data(), M, N, K);
            const auto e = compare_bf16_vs_f32(static_cast<const bf16_t*>(by.contents), ref.data(), ref.size());
            rep.check(e.cosine > 0.9999 && e.max_abs < 0.08,
                      "AFFINE6_G64_T_INLINE NAX (M=" + std::to_string(M) + ")", fmt_err(e));
        }
    }
}

// ============================================================================
// SUITE 3: Native OCP MXFP4_G32 + 87%-Sparse MXFP4_G32_T Shortcut Latent MoE
// ============================================================================

static void test_suite3_mxfp4_moe(
    id<MTLDevice> dev, id<MTLCommandQueue> queue, const NemoChonkKernelDispatcher& kd,
    std::mt19937& rng, TestReport& rep
) {
    std::printf("\n=== Suite 3: Native OCP MXFP4_G32 + MXFP4_G32_T Shortcut Latent MoE ===\n");

    // 3.1 Router Top-K (M=1, 4, 32) + exact tie-break (lowest ID wins) + score-space bias + routed_scale=3.16
    {
        const uint32_t M = 8, E = kNcMoeNumExperts, top_k = kNcMoeTopK, D = kNcHiddenSize;
        auto sc_in = rand_bf16(rng, size_t(M) * D, -0.4f, 0.4f);
        auto gate_w = rand_bf16(rng, size_t(E) * D, -0.2f, 0.2f);
        auto rbias = rand_f32(rng, E, -0.1f, 0.1f);
        auto mgate = make_mock_bf16(dev, gate_w, E, D);
        id<MTLBuffer> b_in = upload_vec(dev, sc_in);
        id<MTLBuffer> b_rb = upload_vec(dev, rbias);
        id<MTLBuffer> b_lg = make_buf(dev, size_t(M) * E * 4u);
        id<MTLBuffer> b_ids = make_buf(dev, size_t(M) * top_k * 4u);
        id<MTLBuffer> b_wts = make_buf(dev, size_t(M) * top_k * 4u);
        id<MTLBuffer> b_nnz = make_buf(dev, size_t(M) * top_k * 4u);
        std::memset(b_nnz.contents, 0x55, size_t(M) * top_k * 4u); // verify router zeroes nnz!

        run_sync(queue, [&](id<MTLComputeCommandEncoder> enc) {
            kd.encode_moe_router_topk(enc, NcBufferSlice::from(b_in), mgate.tensor,
                                      NcBufferSlice::from(b_rb), NcBufferSlice::from(b_lg),
                                      NcBufferSlice::from(b_ids), NcBufferSlice::from(b_wts),
                                      NcBufferSlice::from(b_nnz), M, E, top_k, kNcMoeRoutedScale, false);
        });

        const float* lg = static_cast<const float*>(b_lg.contents);
        const int32_t* ids = static_cast<const int32_t*>(b_ids.contents);
        const float* wts = static_cast<const float*>(b_wts.contents);
        const uint32_t* nnz = static_cast<const uint32_t*>(b_nnz.contents);
        bool ok = true;
        double max_wt_err = 0.0;
        for (uint32_t m = 0; m < M; ++m) {
            std::vector<std::pair<float, int32_t>> scored(E);
            std::vector<float> sig(E);
            for (uint32_t e = 0; e < E; ++e) {
                sig[e] = cpu_sigmoid(lg[size_t(m) * E + e]);
                scored[e] = {sig[e] + rbias[e], static_cast<int32_t>(e)};
            }
            std::stable_sort(scored.begin(), scored.end(), [](auto a, auto b) {
                if (a.first != b.first) return a.first > b.first;
                return a.second < b.second;
            });
            double denom = 0.0;
            for (uint32_t k = 0; k < top_k; ++k) denom += sig[static_cast<size_t>(scored[k].second)];
            for (uint32_t k = 0; k < top_k; ++k) {
                if (ids[m * top_k + k] != scored[k].second) ok = false;
                if (nnz[m * top_k + k] != 0u) ok = false;
                const double ref_w = double(sig[static_cast<size_t>(scored[k].second)]) / denom * kNcMoeRoutedScale;
                max_wt_err = std::max(max_wt_err, std::abs(double(wts[m * top_k + k]) - ref_w));
            }
        }
        char det[96];
        std::snprintf(det, sizeof(det), "max_wt_err=%.3e nnz_zeroed=%s", max_wt_err, ok ? "yes" : "NO");
        rep.check(ok && max_wt_err < 1e-5, "nc_moe_router_topk (M=8, E=512, top10, scale=3.16)", det);

        // Deterministic lowest-ID tie-break test
        std::vector<float> tie_lg(E, 0.0f); // all sigmoid = 0.5
        std::vector<float> tie_rb(E, 0.0f);
        tie_rb[5] = 0.25f; tie_rb[12] = 0.25f; tie_rb[99] = 0.25f; tie_rb[200] = 0.25f;
        tie_rb[250] = 0.25f; tie_rb[300] = 0.25f; tie_rb[310] = 0.25f; tie_rb[320] = 0.25f;
        tie_rb[400] = 0.25f; tie_rb[450] = 0.25f; tie_rb[460] = 0.25f; tie_rb[500] = 0.25f;
        id<MTLBuffer> btlg = upload_vec(dev, tie_lg), btrb = upload_vec(dev, tie_rb);
        run_sync(queue, [&](id<MTLComputeCommandEncoder> enc) {
            kd.encode_moe_router_topk_from_logits(enc, NcBufferSlice::from(btlg), NcBufferSlice::from(btrb),
                                                  NcBufferSlice::from(b_ids), NcBufferSlice::from(b_wts),
                                                  NcBufferSlice{}, 1, E, top_k, kNcMoeRoutedScale, false);
        });
        const int32_t expected_ties[10] = {5, 12, 99, 200, 250, 300, 310, 320, 400, 450};
        bool tie_ok = true;
        for (int k = 0; k < 10; ++k) if (ids[k] != expected_ties[k]) tie_ok = false;
        rep.check(tie_ok, "nc_moe_router_topk exact lowest-ID tie-break");
    }

    // 3.2 Native OCP MXFP4_G32 w1 + moe.py clamped_relu2 + MXFP4_G32_T w2 (Decode 2-stage, Decode 0-scratch, Prefill Grouped NAX!)
    {
        const uint32_t E = 24, top_k = 10, K_lat = kNcMoeLatentDim, N_exp = kNcMoeExpertHidden;
        const size_t w1q_e_bytes = size_t(N_exp) * (K_lat / 2u);
        const size_t w1s_e_bytes = size_t(N_exp) * (K_lat / 32u);
        const size_t w2q_e_bytes = size_t(N_exp) * (K_lat / 2u); // [K=4096, N/2=384]
        const size_t w2s_e_bytes = size_t(N_exp / 32u) * K_lat;  // [K/32=128, N=768]

        std::vector<uint8_t> all_w1q(E * w1q_e_bytes), all_w1s(E * w1s_e_bytes);
        std::vector<uint8_t> all_w2q(E * w2q_e_bytes), all_w2s(E * w2s_e_bytes);
        std::vector<std::vector<float>> ref_w1(E), ref_w2(E);

        for (uint32_t e = 0; e < E; ++e) {
            // Bias W1 slightly negative so ~87% of ClampedReLU2(16.0) activations are exact zero (matching Mistral 5 Nano!)
            auto w1f = rand_f32(rng, size_t(N_exp) * K_lat, -0.106f, 0.094f);
            auto w2f = rand_f32(rng, size_t(K_lat) * N_exp, -0.08f, 0.08f);
            std::vector<uint8_t> q1, s1, q2_rm, s2_rm;
            quantize_mxfp4_g32_rowmajor(w1f.data(), N_exp, K_lat, q1, s1);
            quantize_mxfp4_g32_rowmajor(w2f.data(), K_lat, N_exp, q2_rm, s2_rm);
            std::memcpy(all_w1q.data() + e * w1q_e_bytes, q1.data(), w1q_e_bytes);
            std::memcpy(all_w1s.data() + e * w1s_e_bytes, s1.data(), w1s_e_bytes);
            transpose_mxfp4_g32_to_t(q2_rm.data(), s2_rm.data(), K_lat, N_exp,
                                     all_w2q.data() + e * w2q_e_bytes, all_w2s.data() + e * w2s_e_bytes);
            ref_w1[e].resize(size_t(N_exp) * K_lat);
            ref_w2[e].resize(size_t(K_lat) * N_exp);
            dequantize_mxfp4_g32_matrix(q1.data(), s1.data(), N_exp, K_lat, ref_w1[e].data());
            dequantize_mxfp4_g32_t_matrix(all_w2q.data() + e * w2q_e_bytes, all_w2s.data() + e * w2s_e_bytes,
                                          K_lat, N_exp, ref_w2[e].data());
        }

        id<MTLBuffer> bw1q = upload_vec(dev, all_w1q), bw1s = upload_vec(dev, all_w1s);
        id<MTLBuffer> bw2q = upload_vec(dev, all_w2q), bw2s = upload_vec(dev, all_w2s);

        auto run_moe_case = [&](uint32_t M, bool force_nax, bool use_partials, const std::string& label, bool force_all_zero = false) {
            std::vector<bf16_t> xin(size_t(M) * K_lat);
            if (force_all_zero) {
                std::fill(xin.begin(), xin.end(), float_to_bf16_rne(0.0f));
            } else {
                // Positive bias on x combined with negative bias on w1 yields ~87% exact zeros!
                xin = rand_bf16(rng, size_t(M) * K_lat, -0.3f, 0.7f);
            }
            std::vector<int32_t> tids(size_t(M) * top_k);
            std::vector<float> twts(size_t(M) * top_k);
            for (uint32_t m = 0; m < M; ++m) {
                std::vector<int32_t> perm(E);
                std::iota(perm.begin(), perm.end(), 0);
                std::shuffle(perm.begin(), perm.end(), rng);
                float sumw = 0.0f;
                for (uint32_t k = 0; k < top_k; ++k) {
                    tids[m * top_k + k] = perm[k];
                    twts[m * top_k + k] = 0.1f + 0.05f * float(k);
                    sumw += twts[m * top_k + k];
                }
                for (uint32_t k = 0; k < top_k; ++k) twts[m * top_k + k] = twts[m * top_k + k] / sumw * kNcMoeRoutedScale;
            }

            // CPU exact reference
            std::vector<float> y_ref(size_t(M) * K_lat, 0.0f);
            size_t total_act = 0, total_zeros = 0;
            for (uint32_t m = 0; m < M; ++m) {
                for (uint32_t s = 0; s < top_k; ++s) {
                    const uint32_t eid = static_cast<uint32_t>(tids[m * top_k + s]);
                    const float rw = twts[m * top_k + s];
                    std::vector<float> h(N_exp);
                    for (uint32_t r = 0; r < N_exp; ++r) {
                        double dot = 0.0;
                        const float* wr = ref_w1[eid].data() + size_t(r) * K_lat;
                        const bf16_t* xr = xin.data() + size_t(m) * K_lat;
                        for (uint32_t c = 0; c < K_lat; ++c) dot += double(bf16_to_float(xr[c])) * double(wr[c]);
                        const float pre_bf = bf16_to_float(float_to_bf16_rne(static_cast<float>(dot)));
                        h[r] = cpu_clamped_relu2_moe(pre_bf, kNcClampScale);
                        ++total_act;
                        if (h[r] == 0.0f) ++total_zeros;
                    }
                    for (uint32_t n = 0; n < K_lat; ++n) {
                        double acc = 0.0;
                        const float* w2r = ref_w2[eid].data() + size_t(n) * N_exp;
                        for (uint32_t r = 0; r < N_exp; ++r) {
                            if (h[r] != 0.0f) acc += double(h[r]) * double(w2r[r]);
                        }
                        y_ref[size_t(m) * K_lat + n] += static_cast<float>(acc * double(rw));
                    }
                }
            }

            id<MTLBuffer> bx = upload_vec(dev, xin);
            id<MTLBuffer> btids = upload_vec(dev, tids);
            id<MTLBuffer> btwts = upload_vec(dev, twts);
            id<MTLBuffer> by = make_buf(dev, size_t(M) * K_lat * 2u);
            id<MTLBuffer> bnz_idx = make_buf(dev, size_t(M) * top_k * N_exp * 4u);
            id<MTLBuffer> bnz_val = make_buf(dev, size_t(M) * top_k * N_exp * 4u);
            id<MTLBuffer> bnnz = make_buf(dev, size_t(M) * top_k * 4u);
            id<MTLBuffer> bpart = make_buf(dev, size_t(M) * top_k * K_lat * 4u);

            const uint32_t max_tiles = nc_moe_max_tiles(M, top_k, E);
            id<MTLBuffer> bstok = make_buf(dev, size_t(M) * top_k * 4u);
            id<MTLBuffer> bswts = make_buf(dev, size_t(M) * top_k * 4u);
            id<MTLBuffer> binv  = make_buf(dev, size_t(M) * top_k * 4u);
            id<MTLBuffer> bmeta = make_buf(dev, size_t(max_tiles) * 16u);
            id<MTLBuffer> btt   = make_buf(dev, 16u);
            id<MTLBuffer> bhs   = make_buf(dev, size_t(M) * top_k * N_exp * 2u);
            id<MTLBuffer> bys   = make_buf(dev, size_t(M) * top_k * K_lat * 4u);

            NcMxfp4MoeDesc md{};
            md.latent_in = NcBufferSlice::from(bx);
            md.w1_q = NcBufferSlice::from(bw1q); md.w1_s = NcBufferSlice::from(bw1s);
            md.w2_q = NcBufferSlice::from(bw2q); md.w2_s = NcBufferSlice::from(bw2s);
            md.topk_ids = NcBufferSlice::from(btids); md.topk_weights = NcBufferSlice::from(btwts);
            md.latent_out = NcBufferSlice::from(by);
            md.nz_idx = NcBufferSlice::from(bnz_idx); md.nz_val = NcBufferSlice::from(bnz_val);
            md.nnz_buf = NcBufferSlice::from(bnnz);
            if (use_partials) md.decode_partials = NcBufferSlice::from(bpart);
            md.sorted_tok_ids = NcBufferSlice::from(bstok); md.sorted_weights = NcBufferSlice::from(bswts);
            md.inv_slot_map = NcBufferSlice::from(binv); md.tile_meta = NcBufferSlice::from(bmeta);
            md.total_tiles = NcBufferSlice::from(btt); md.h_sorted = NcBufferSlice::from(bhs);
            md.y_sorted = NcBufferSlice::from(bys);
            md.M = M; md.num_experts = E; md.top_k = top_k; md.latent_dim = K_lat; md.expert_hidden = N_exp;
            md.force_grouped_nax = force_nax;

            run_sync(queue, [&](id<MTLComputeCommandEncoder> enc) { kd.encode_mxfp4_moe(enc, md); });
            const auto e = compare_bf16_vs_f32(static_cast<const bf16_t*>(by.contents), y_ref.data(), y_ref.size());
            const double zero_pct = 100.0 * double(total_zeros) / double(total_act);
            char det[160];
            std::snprintf(det, sizeof(det), "zeros=%.1f%% %s", zero_pct, fmt_err(e).c_str());
            const bool pass = force_all_zero ? (e.max_abs == 0.0) : (e.cosine > 0.9999 && e.max_abs < 0.15);
            rep.check(pass, label, det);
        };

        run_moe_case(1,  false, true,  "MXFP4 MoE decode M=1 (60-TG 2-stage sparse)");
        run_moe_case(1,  false, false, "MXFP4 MoE decode M=1 (0-scratch sparse)");
        run_moe_case(1,  false, true,  "MXFP4 MoE decode M=1 (nnz==0 safety)", true);
        run_moe_case(4,  false, true,  "MXFP4 MoE decode M=4 (2-stage sparse)");
        run_moe_case(4,  false, false, "MXFP4 MoE decode M=4 (0-scratch sparse)");
        run_moe_case(8,  true,  false, "MXFP4 MoE prefill M=8 (grouped NAX)");
        run_moe_case(37, true,  false, "MXFP4 MoE prefill M=37 (grouped NAX)");

        // Standalone dense MXFP4_G32 & MXFP4_G32_T via encode_linear (M=32)
        {
            const uint32_t M = 32;
            auto x1 = rand_bf16(rng, size_t(M) * K_lat, -0.5f, 0.5f);
            auto x2 = rand_bf16(rng, size_t(M) * N_exp, -0.2f, 0.2f);
            auto mw1 = make_mock_quant(dev, DType::MXFP4_G32, N_exp, K_lat,
                                       all_w1q.data(), w1q_e_bytes, all_w1s.data(), w1s_e_bytes);
            auto mw2 = make_mock_quant(dev, DType::MXFP4_G32_T, K_lat, N_exp,
                                       all_w2q.data(), w2q_e_bytes, all_w2s.data(), w2s_e_bytes);
            id<MTLBuffer> bx1 = upload_vec(dev, x1), by1 = make_buf(dev, size_t(M) * N_exp * 2u);
            id<MTLBuffer> bx2 = upload_vec(dev, x2), by2 = make_buf(dev, size_t(M) * K_lat * 2u);
            NcLinearDesc l1{}, l2{};
            l1.x = NcBufferSlice::from(bx1); l1.weight = &mw1.tensor; l1.y = NcBufferSlice::from(by1); l1.M = M;
            l2.x = NcBufferSlice::from(bx2); l2.weight = &mw2.tensor; l2.y = NcBufferSlice::from(by2); l2.M = M;
            run_sync(queue, [&](id<MTLComputeCommandEncoder> enc) {
                kd.encode_linear(enc, l1);
                kd.encode_linear(enc, l2);
            });
            auto r1 = cpu_matmul_bf16_f32(x1.data(), ref_w1[0].data(), M, N_exp, K_lat);
            auto r2 = cpu_matmul_bf16_f32(x2.data(), ref_w2[0].data(), M, K_lat, N_exp);
            const auto e1 = compare_bf16_vs_f32(static_cast<const bf16_t*>(by1.contents), r1.data(), r1.size());
            const auto e2 = compare_bf16_vs_f32(static_cast<const bf16_t*>(by2.contents), r2.data(), r2.size());
            rep.check(e1.cosine > 0.9999 && e1.max_abs < 0.05, "nc_mxfp4_linear_nax standalone (M=32)", fmt_err(e1));
            rep.check(e2.cosine > 0.9999 && e2.max_abs < 0.05, "nc_mxfp4_t_linear_nax standalone (M=32)", fmt_err(e2));
        }
    }
}

// ============================================================================
// SUITE 4: Head-Major H=3 Householder GDP (Conv1d, Decode, Verify Ring, Seq, WY-NAX, GatedRMSNorm)
// ============================================================================

struct CpuGdpOut {
    std::vector<bf16_t> conv_act;
    std::vector<bf16_t> conv_state;
    std::vector<bf16_t> o_pre;
    std::vector<bf16_t> y_out;
    std::vector<float>  s_out;
    std::vector<std::vector<float>> s_snapshots;
};

static CpuGdpOut cpu_gdp_reference(
    const std::vector<bf16_t>& wqkv_gate, // [T, 18432]
    const std::vector<bf16_t>& decay_beta,// [T, 96]
    const std::vector<bf16_t>& conv_w,    // [16896, 4]
    const std::vector<float>&  a_log,     // [24]
    const std::vector<float>&  dt_bias,   // [24]
    const std::vector<bf16_t>& o_norm_w,  // [1536]
    const std::vector<bf16_t>& conv_in,   // [16896, 3]
    const std::vector<float>&  s_in,      // [24, 64, 128]
    uint32_t T
) {
    CpuGdpOut res{};
    res.conv_act.resize(size_t(T) * kNcGdpConvDim);
    res.conv_state = conv_in;
    res.o_pre.resize(size_t(T) * kNcGdpOutDim);
    res.y_out.resize(size_t(T) * kNcGdpOutDim);
    res.s_out = s_in;
    res.s_snapshots.resize(T);

    // 1. Causal depthwise conv1d (k=4) + SiLU in FP32 -> BF16
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t c = 0; c < kNcGdpConvDim; ++c) {
            const float x0 = bf16_to_float(res.conv_state[size_t(c) * 3u + 0u]);
            const float x1 = bf16_to_float(res.conv_state[size_t(c) * 3u + 1u]);
            const float x2 = bf16_to_float(res.conv_state[size_t(c) * 3u + 2u]);
            const bf16_t x3_b = wqkv_gate[size_t(t) * kNcGdpWqkvGateDim + c];
            const float x3 = bf16_to_float(x3_b);
            const float w0 = bf16_to_float(conv_w[size_t(c) * 4u + 0u]);
            const float w1 = bf16_to_float(conv_w[size_t(c) * 4u + 1u]);
            const float w2 = bf16_to_float(conv_w[size_t(c) * 4u + 2u]);
            const float w3 = bf16_to_float(conv_w[size_t(c) * 4u + 3u]);
            const float sum = x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3;
            res.conv_act[size_t(t) * kNcGdpConvDim + c] = float_to_bf16_rne(cpu_silu(sum));
            res.conv_state[size_t(c) * 3u + 0u] = res.conv_state[size_t(c) * 3u + 1u];
            res.conv_state[size_t(c) * 3u + 1u] = res.conv_state[size_t(c) * 3u + 2u];
            res.conv_state[size_t(c) * 3u + 2u] = x3_b;
        }
    }

    // 2. Exact HEAD-MAJOR H=3 Householder GDP recurrence in FP64/FP32
    constexpr double kInvSqrt128 = 0.08838834764831845;
    std::vector<double> S(kNcGdpStateElems);
    for (size_t i = 0; i < kNcGdpStateElems; ++i) S[i] = double(s_in[i]);

    for (uint32_t t = 0; t < T; ++t) {
        const bf16_t* act = res.conv_act.data() + size_t(t) * kNcGdpConvDim;
        const bf16_t* db  = decay_beta.data() + size_t(t) * kNcGdpDecayBetaDim;
        for (uint32_t h = 0; h < kNcGdpNumHeads; ++h) {
            // Decay
            const double log_d = -std::exp(double(a_log[h])) *
                                 double(cpu_softplus(bf16_to_float(db[h]) + dt_bias[h]));
            const double dec = std::exp(log_d);
            double* Sh = S.data() + size_t(h) * 64u * 128u;
            for (size_t i = 0; i < 64u * 128u; ++i) Sh[i] *= dec;

            // 3 Householder updates (HEAD-MAJOR: k[h, hs, 128], v[h, hs, 64], beta[h, hs])
            for (uint32_t hs = 0; hs < 3u; ++hs) {
                double k[128];
                double kn2 = 0.0;
                const bf16_t* kp = act + 3072u + size_t(h * 3u + hs) * 128u;
                for (int d = 0; d < 128; ++d) { k[d] = bf16_to_float(kp[d]); kn2 += k[d] * k[d]; }
                const double inv_k = 1.0 / std::sqrt(kn2 + kNcGdpL2Eps);
                for (int d = 0; d < 128; ++d) k[d] *= inv_k;

                const bf16_t* vp = act + 12288u + size_t(h * 3u + hs) * 64u;
                const double beta = cpu_sigmoid(bf16_to_float(db[24u + h * 3u + hs]));
                for (int v = 0; v < 64; ++v) {
                    double Sk = 0.0;
                    double* row = Sh + size_t(v) * 128u;
                    for (int d = 0; d < 128; ++d) Sk += row[d] * k[d];
                    const double delta = beta * (double(bf16_to_float(vp[v])) - Sk);
                    for (int d = 0; d < 128; ++d) row[d] += delta * k[d];
                }
            }

            // Query readout
            double q[128];
            double qn2 = 0.0;
            const bf16_t* qp = act + size_t(h) * 128u;
            for (int d = 0; d < 128; ++d) { q[d] = bf16_to_float(qp[d]); qn2 += q[d] * q[d]; }
            const double inv_q = kInvSqrt128 / std::sqrt(qn2 + kNcGdpL2Eps);
            for (int d = 0; d < 128; ++d) q[d] *= inv_q;

            for (int v = 0; v < 64; ++v) {
                double out = 0.0;
                const double* row = Sh + size_t(v) * 128u;
                for (int d = 0; d < 128; ++d) out += row[d] * q[d];
                res.o_pre[size_t(t) * kNcGdpOutDim + size_t(h) * 64u + size_t(v)] = float_to_bf16_rne(static_cast<float>(out));
            }
        }
        res.s_snapshots[t].resize(kNcGdpStateElems);
        for (size_t i = 0; i < kNcGdpStateElems; ++i) res.s_snapshots[t][i] = static_cast<float>(S[i]);

        // 3. RMSNormGated(norm_before_gate=False, activation="silu", group_size=64, eps=1e-5)
        for (uint32_t g = 0; g < 24u; ++g) {
            double xf[64];
            double sq = 0.0;
            for (uint32_t i = 0; i < 64u; ++i) {
                const uint32_t col = g * 64u + i;
                const float o_val = bf16_to_float(res.o_pre[size_t(t) * kNcGdpOutDim + col]);
                const float gt = bf16_to_float(wqkv_gate[size_t(t) * kNcGdpWqkvGateDim + kNcGdpGateColOffset + col]);
                xf[i] = double(o_val) * double(cpu_silu(gt));
                sq += xf[i] * xf[i];
            }
            const double inv = 1.0 / std::sqrt(sq / 64.0 + kNcRmsNormEps);
            for (uint32_t i = 0; i < 64u; ++i) {
                const uint32_t col = g * 64u + i;
                res.y_out[size_t(t) * kNcGdpOutDim + col] =
                    float_to_bf16_rne(static_cast<float>(xf[i] * inv * bf16_to_float(o_norm_w[col])));
            }
        }
    }
    for (size_t i = 0; i < kNcGdpStateElems; ++i) res.s_out[i] = static_cast<float>(S[i]);
    return res;
}

static void test_suite4_gdp(
    id<MTLDevice> dev, id<MTLCommandQueue> queue, const NemoChonkKernelDispatcher& kd,
    std::mt19937& rng, TestReport& rep
) {
    std::printf("\n=== Suite 4: Head-Major H=3 Householder GDP ===\n");

    const uint32_t T_pre = 37;
    auto wqkv = rand_bf16(rng, size_t(T_pre) * kNcGdpWqkvGateDim, -0.6f, 0.6f);
    auto db   = rand_bf16(rng, size_t(T_pre) * kNcGdpDecayBetaDim, -1.5f, 1.5f);
    auto cw   = rand_bf16(rng, size_t(kNcGdpConvDim) * 4u, -0.4f, 0.4f);
    auto alog = rand_f32(rng, kNcGdpNumHeads, -2.5f, -0.5f);
    auto dtb  = rand_f32(rng, kNcGdpNumHeads, -1.0f, 1.0f);
    auto onw  = rand_bf16(rng, kNcGdpOutDim, 0.5f, 1.5f);
    auto cin  = rand_bf16(rng, kNcGdpConvStateElems, -0.5f, 0.5f);
    auto sin0 = rand_f32(rng, kNcGdpStateElems, -0.2f, 0.2f);

    const auto cpu_pre = cpu_gdp_reference(wqkv, db, cw, alog, dtb, onw, cin, sin0, T_pre);

    id<MTLBuffer> b_wqkv = upload_vec(dev, wqkv);
    id<MTLBuffer> b_db   = upload_vec(dev, db);
    id<MTLBuffer> b_cw   = upload_vec(dev, cw);
    id<MTLBuffer> b_alog = upload_vec(dev, alog);
    id<MTLBuffer> b_dtb  = upload_vec(dev, dtb);
    id<MTLBuffer> b_onw  = upload_vec(dev, onw);
    id<MTLBuffer> b_cact = make_buf(dev, size_t(T_pre) * kNcGdpConvDim * 2u);
    id<MTLBuffer> b_o    = make_buf(dev, size_t(T_pre) * kNcGdpOutDim * 2u);
    id<MTLBuffer> b_y    = make_buf(dev, size_t(T_pre) * kNcGdpOutDim * 2u);
    id<MTLBuffer> b_yr   = make_buf(dev, size_t(T_pre) * kNcGdpOutDim * 2u);
    id<MTLBuffer> b_yr_ref = make_buf(dev, size_t(T_pre) * kNcGdpOutDim * 2u);
    id<MTLBuffer> b_wy   = make_buf(dev, nc_gdp_wy_scratch_bytes(T_pre));
    const uint32_t out_seed = nemochonk_rht128_seed(1, NemoChonkRhtSite::MixerOut);

    // 4.1 Prefill Sequential (M=37, nonzero S_in) + Gated RMSNorm + 0-ULP fused RHT-128
    {
        id<MTLBuffer> b_cin = upload_vec(dev, cin);
        id<MTLBuffer> b_sin = upload_vec(dev, sin0);
        NcGdpDesc gd{};
        gd.wqkv_gate = NcBufferSlice::from(b_wqkv); gd.decay_beta = NcBufferSlice::from(b_db);
        gd.conv_w = NcBufferSlice::from(b_cw); gd.a_log = NcBufferSlice::from(b_alog);
        gd.dt_bias = NcBufferSlice::from(b_dtb); gd.o_norm_w = NcBufferSlice::from(b_onw);
        gd.conv_in = NcBufferSlice::from(b_cin); gd.conv_out = NcBufferSlice::from(b_cin);
        gd.s_in = NcBufferSlice::from(b_sin); gd.s_out = NcBufferSlice::from(b_sin);
        gd.conv_act_scratch = NcBufferSlice::from(b_cact); gd.o_scratch = NcBufferSlice::from(b_o);
        gd.out_y = NcBufferSlice::from(b_y); gd.out_rht = NcBufferSlice::from(b_yr);
        gd.M_per_slot = T_pre; gd.num_slots = 1; gd.use_wy_prefill = false; gd.force_prefill_path = true;
        gd.out_rht_seed = out_seed; gd.write_plain_out = true;

        run_sync(queue, [&](id<MTLComputeCommandEncoder> enc) {
            kd.encode_gdp(enc, gd);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            kd.encode_rht128(enc, NcBufferSlice::from(b_y), NcBufferSlice::from(b_yr_ref), T_pre, kNcGdpOutDim, out_seed);
        });

        std::vector<float> ref_y(cpu_pre.y_out.size()), ref_cs(cpu_pre.conv_state.size());
        for (size_t i = 0; i < ref_y.size(); ++i) ref_y[i] = bf16_to_float(cpu_pre.y_out[i]);
        for (size_t i = 0; i < ref_cs.size(); ++i) ref_cs[i] = bf16_to_float(cpu_pre.conv_state[i]);
        const auto ey = compare_bf16_vs_f32(static_cast<const bf16_t*>(b_y.contents), ref_y.data(), ref_y.size());
        const auto es = compare_f32(static_cast<const float*>(b_sin.contents), cpu_pre.s_out.data(), cpu_pre.s_out.size());
        const size_t cs_diff = count_bf16_bit_diffs(static_cast<const bf16_t*>(b_cin.contents), cpu_pre.conv_state.data(), cpu_pre.conv_state.size());
        const size_t r_diff = count_bf16_bit_diffs(static_cast<const bf16_t*>(b_yr.contents), static_cast<const bf16_t*>(b_yr_ref.contents), ref_y.size());
        char det[160];
        std::snprintf(det, sizeof(det), "Y(%s) S_max=%.2e cs_diff=%zu rht_0ulp=%zu", fmt_err(ey).c_str(), es.max_abs, cs_diff, r_diff);
        rep.check(ey.cosine > 0.9999 && es.max_abs < 1e-4 && cs_diff == 0 && r_diff == 0,
                  "GDP prefill_seq + gated_rmsnorm + RHT (M=37)", det);
    }

    // 4.2 Prefill Chunked WY-NAX (M=37, nonzero S_in) vs exact CPU FP64 sequential reference!
    {
        id<MTLBuffer> b_cin = upload_vec(dev, cin);
        id<MTLBuffer> b_sin = upload_vec(dev, sin0);
        NcGdpDesc gd{};
        gd.wqkv_gate = NcBufferSlice::from(b_wqkv); gd.decay_beta = NcBufferSlice::from(b_db);
        gd.conv_w = NcBufferSlice::from(b_cw); gd.a_log = NcBufferSlice::from(b_alog);
        gd.dt_bias = NcBufferSlice::from(b_dtb); gd.o_norm_w = NcBufferSlice::from(b_onw);
        gd.conv_in = NcBufferSlice::from(b_cin); gd.conv_out = NcBufferSlice::from(b_cin);
        gd.s_in = NcBufferSlice::from(b_sin); gd.s_out = NcBufferSlice::from(b_sin);
        gd.conv_act_scratch = NcBufferSlice::from(b_cact); gd.o_scratch = NcBufferSlice::from(b_o);
        gd.wy_scratch = NcBufferSlice::from(b_wy);
        gd.out_y = NcBufferSlice::from(b_y);
        gd.M_per_slot = T_pre; gd.num_slots = 1; gd.use_wy_prefill = true; gd.force_prefill_path = true;

        run_sync(queue, [&](id<MTLComputeCommandEncoder> enc) { kd.encode_gdp(enc, gd); });

        std::vector<float> ref_y(cpu_pre.y_out.size());
        for (size_t i = 0; i < ref_y.size(); ++i) ref_y[i] = bf16_to_float(cpu_pre.y_out[i]);
        const auto ey = compare_bf16_vs_f32(static_cast<const bf16_t*>(b_y.contents), ref_y.data(), ref_y.size());
        const auto es = compare_f32(static_cast<const float*>(b_sin.contents), cpu_pre.s_out.data(), cpu_pre.s_out.size());
        char det[160];
        std::snprintf(det, sizeof(det), "Y(%s) S(max=%.2e,cos=%.7f)", fmt_err(ey).c_str(), es.max_abs, es.cosine);
        rep.check(ey.cosine > 0.999 && es.cosine > 0.9999 && es.max_abs < 5e-3,
                  "GDP prefill_wy_nax (M=37, nonzero S_in)", det);
    }

    // 4.3 Incremental Decode (M=1 x 4) + Speculative Verify Ring (ring_size=8, cur_ring=6 wraparound, M_per_slot=4, num_slots=2)
    {
        const uint32_t M_ver = 4, num_slots = 2, ring_size = 8;
        auto wqkv_s1 = rand_bf16(rng, size_t(M_ver) * kNcGdpWqkvGateDim, -0.6f, 0.6f);
        auto db_s1   = rand_bf16(rng, size_t(M_ver) * kNcGdpDecayBetaDim, -1.5f, 1.5f);
        auto cin_s1  = rand_bf16(rng, kNcGdpConvStateElems, -0.5f, 0.5f);
        auto sin_s1  = rand_f32(rng, kNcGdpStateElems, -0.2f, 0.2f);
        const auto ref0 = cpu_gdp_reference(wqkv, db, cw, alog, dtb, onw, cin, sin0, M_ver);
        const auto ref1 = cpu_gdp_reference(wqkv_s1, db_s1, cw, alog, dtb, onw, cin_s1, sin_s1, M_ver);

        // Pack 2 slots into ring buffers [2 slots, 8 rings, state]
        std::vector<bf16_t> wqkv_both(size_t(num_slots * M_ver) * kNcGdpWqkvGateDim);
        std::vector<bf16_t> db_both(size_t(num_slots * M_ver) * kNcGdpDecayBetaDim);
        std::memcpy(wqkv_both.data(), wqkv.data(), size_t(M_ver) * kNcGdpWqkvGateDim * 2u);
        std::memcpy(wqkv_both.data() + size_t(M_ver) * kNcGdpWqkvGateDim, wqkv_s1.data(), size_t(M_ver) * kNcGdpWqkvGateDim * 2u);
        std::memcpy(db_both.data(), db.data(), size_t(M_ver) * kNcGdpDecayBetaDim * 2u);
        std::memcpy(db_both.data() + size_t(M_ver) * kNcGdpDecayBetaDim, db_s1.data(), size_t(M_ver) * kNcGdpDecayBetaDim * 2u);

        std::vector<int32_t> slot_ids = {1, 0};      // physical slot indirection!
        std::vector<uint32_t> cur_rings = {6u, 5u};  // tests wraparound (6->7,0,1,2 and 5->6,7,0,1)!
        std::vector<bf16_t> c_ring(size_t(num_slots) * ring_size * kNcGdpConvStateElems, bf16_t(0));
        std::vector<float>  s_ring(size_t(num_slots) * ring_size * kNcGdpStateElems, 0.0f);
        // Place slot 0 (phys 1, ring 6) and slot 1 (phys 0, ring 5)
        std::memcpy(c_ring.data() + (size_t(1) * ring_size + 6u) * kNcGdpConvStateElems, cin.data(), kNcGdpConvStateBytes);
        std::memcpy(s_ring.data() + (size_t(1) * ring_size + 6u) * kNcGdpStateElems, sin0.data(), kNcGdpStateBytes);
        std::memcpy(c_ring.data() + (size_t(0) * ring_size + 5u) * kNcGdpConvStateElems, cin_s1.data(), kNcGdpConvStateBytes);
        std::memcpy(s_ring.data() + (size_t(0) * ring_size + 5u) * kNcGdpStateElems, sin_s1.data(), kNcGdpStateBytes);

        id<MTLBuffer> bw2 = upload_vec(dev, wqkv_both), bdb2 = upload_vec(dev, db_both);
        id<MTLBuffer> bcr = upload_vec(dev, c_ring), bsr = upload_vec(dev, s_ring);
        id<MTLBuffer> bsids = upload_vec(dev, slot_ids), bcur = upload_vec(dev, cur_rings);
        id<MTLBuffer> by2 = make_buf(dev, size_t(num_slots * M_ver) * kNcGdpOutDim * 2u);

        NcGdpDesc gd{};
        gd.wqkv_gate = NcBufferSlice::from(bw2); gd.decay_beta = NcBufferSlice::from(bdb2);
        gd.conv_w = NcBufferSlice::from(b_cw); gd.a_log = NcBufferSlice::from(b_alog);
        gd.dt_bias = NcBufferSlice::from(b_dtb); gd.o_norm_w = NcBufferSlice::from(b_onw);
        gd.conv_in = NcBufferSlice::from(bcr); gd.conv_out = NcBufferSlice::from(bcr);
        gd.s_in = NcBufferSlice::from(bsr); gd.s_out = NcBufferSlice::from(bsr);
        gd.conv_act_scratch = NcBufferSlice::from(b_cact); gd.o_scratch = NcBufferSlice::from(b_o);
        gd.out_y = NcBufferSlice::from(by2);
        gd.slot_ids = NcBufferSlice::from(bsids); gd.cur_rings = NcBufferSlice::from(bcur);
        gd.M_per_slot = M_ver; gd.num_slots = num_slots; gd.ring_size = ring_size;

        run_sync(queue, [&](id<MTLComputeCommandEncoder> enc) { kd.encode_gdp(enc, gd); });

        double max_snap_err = 0.0;
        const float* s_got = static_cast<const float*>(bsr.contents);
        for (uint32_t m = 0; m < M_ver; ++m) {
            const uint32_t r0 = (6u + 1u + m) % ring_size;
            const uint32_t r1 = (5u + 1u + m) % ring_size;
            const auto e0 = compare_f32(s_got + (size_t(1) * ring_size + r0) * kNcGdpStateElems, ref0.s_snapshots[m].data(), kNcGdpStateElems);
            const auto e1 = compare_f32(s_got + (size_t(0) * ring_size + r1) * kNcGdpStateElems, ref1.s_snapshots[m].data(), kNcGdpStateElems);
            max_snap_err = std::max({max_snap_err, e0.max_abs, e1.max_abs});
        }
        std::vector<float> ref_y2(size_t(num_slots * M_ver) * kNcGdpOutDim);
        for (size_t i = 0; i < size_t(M_ver) * kNcGdpOutDim; ++i) {
            ref_y2[i] = bf16_to_float(ref0.y_out[i]);
            ref_y2[size_t(M_ver) * kNcGdpOutDim + i] = bf16_to_float(ref1.y_out[i]);
        }
        const auto ey = compare_bf16_vs_f32(static_cast<const bf16_t*>(by2.contents), ref_y2.data(), ref_y2.size());
        char det[140];
        std::snprintf(det, sizeof(det), "Y(%s) max_ring_S_err=%.2e", fmt_err(ey).c_str(), max_snap_err);
        rep.check(ey.cosine > 0.9999 && max_snap_err < 1e-4,
                  "GDP multi-slot verify ring (slots=2, M=4, ring=8)", det);
    }

    // 4.4 Full Prefill (16) + 4x Incremental Decode (M=1) vs Single 20-token Prefill parity!
    {
        const uint32_t T0 = 16, T_inc = 4, T_tot = T0 + T_inc;
        const auto ref20 = cpu_gdp_reference(wqkv, db, cw, alog, dtb, onw, cin, sin0, T_tot);

        id<MTLBuffer> b_cin = upload_vec(dev, cin);
        id<MTLBuffer> b_sin = upload_vec(dev, sin0);
        id<MTLBuffer> b_ytot = make_buf(dev, size_t(T_tot) * kNcGdpOutDim * 2u);

        NcGdpDesc gp{};
        gp.wqkv_gate = NcBufferSlice::from(b_wqkv); gp.decay_beta = NcBufferSlice::from(b_db);
        gp.conv_w = NcBufferSlice::from(b_cw); gp.a_log = NcBufferSlice::from(b_alog);
        gp.dt_bias = NcBufferSlice::from(b_dtb); gp.o_norm_w = NcBufferSlice::from(b_onw);
        gp.conv_in = NcBufferSlice::from(b_cin); gp.conv_out = NcBufferSlice::from(b_cin);
        gp.s_in = NcBufferSlice::from(b_sin); gp.s_out = NcBufferSlice::from(b_sin);
        gp.conv_act_scratch = NcBufferSlice::from(b_cact); gp.o_scratch = NcBufferSlice::from(b_o);
        gp.wy_scratch = NcBufferSlice::from(b_wy); gp.out_y = NcBufferSlice::from(b_ytot);
        gp.M_per_slot = T0; gp.num_slots = 1; gp.use_wy_prefill = true; gp.force_prefill_path = true;

        run_sync(queue, [&](id<MTLComputeCommandEncoder> enc) {
            kd.encode_gdp(enc, gp);
            for (uint32_t step = 0; step < T_inc; ++step) {
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                NcGdpDesc gs = gp;
                gs.wqkv_gate = NcBufferSlice::from(b_wqkv, size_t(T0 + step) * kNcGdpWqkvGateDim * 2u);
                gs.decay_beta = NcBufferSlice::from(b_db, size_t(T0 + step) * kNcGdpDecayBetaDim * 2u);
                gs.out_y = NcBufferSlice::from(b_ytot, size_t(T0 + step) * kNcGdpOutDim * 2u);
                gs.M_per_slot = 1; gs.force_prefill_path = false;
                kd.encode_gdp(enc, gs);
            }
        });
        std::vector<float> ref_y(size_t(T_tot) * kNcGdpOutDim);
        for (size_t i = 0; i < ref_y.size(); ++i) ref_y[i] = bf16_to_float(ref20.y_out[i]);
        const auto ey = compare_bf16_vs_f32(static_cast<const bf16_t*>(b_ytot.contents), ref_y.data(), ref_y.size());
        const auto es = compare_f32(static_cast<const float*>(b_sin.contents), ref20.s_out.data(), kNcGdpStateElems);
        char det[140];
        std::snprintf(det, sizeof(det), "Y(%s) S_max=%.2e", fmt_err(ey).c_str(), es.max_abs);
        rep.check(ey.cosine > 0.999 && es.max_abs < 5e-3, "GDP prefill(16) + 4x decode(1) continuity", det);
    }
}

// ============================================================================
// SUITE 5: DSA Lightning Indexer + Sparse-MQA (BF16, Q8_0_G64, TrellisKv4b)
// ============================================================================

static void test_suite5_dsa_and_indexer(
    id<MTLDevice> dev, id<MTLCommandQueue> queue, const NemoChonkKernelDispatcher& kd,
    std::mt19937& rng, TestReport& rep
) {
    std::printf("\n=== Suite 5: DSA Lightning Indexer + Sparse-MQA (BF16 / Q8_0 / TrellisKv4b) ===\n");

    // 5.1 Indexer K Write + Score + Exact Radix Top-K (BOTH Q8_0 and FP8_UE8M0, BOTH 1-TG and Multi-TG!)
    for (NcIdxFormat fmt : {NcIdxFormat::Q8_0, NcIdxFormat::FP8_UE8M0}) {
        const std::string fname = (fmt == NcIdxFormat::Q8_0) ? "Q8_0" : "FP8_UE8M0";
        for (int tg_mode = 0; tg_mode < 2; ++tg_mode) {
            const bool multi = (tg_mode == 1);
            const uint32_t kv_len = multi ? 24576u : 4096u;
            const uint32_t topk   = multi ? 2048u  : 256u;
            const uint32_t M_q    = 2u;
            const uint32_t max_pages = (kv_len + kNcKvPageTokens - 1u) / kNcKvPageTokens;

            auto k_raw = rand_bf16(rng, size_t(kv_len) * kNcIdxHeadDim, -1.5f, 1.5f);
            auto kn_w = rand_bf16(rng, kNcIdxHeadDim, 0.5f, 1.5f);
            auto kn_b = rand_bf16(rng, kNcIdxHeadDim, -0.3f, 0.3f);
            auto q_idx = rand_bf16(rng, size_t(M_q) * kNcIdxNumHeads * kNcIdxHeadDim, -1.0f, 1.0f);
            auto w_idx = rand_bf16(rng, size_t(M_q) * kNcIdxNumHeads, 0.2f, 1.5f);

            // Permuted physical page table to verify paged addressing!
            std::vector<int32_t> pt(max_pages);
            std::iota(pt.begin(), pt.end(), 0);
            std::shuffle(pt.begin(), pt.end(), rng);

            std::vector<int32_t> write_pos(kv_len);
            std::iota(write_pos.begin(), write_pos.end(), 0);
            std::vector<int32_t> query_pos = {static_cast<int32_t>(kv_len / 2u - 17u), static_cast<int32_t>(kv_len - 1u)};

            id<MTLBuffer> b_kpool = make_buf(dev, size_t(max_pages) * nc_idx_page_bytes(2));
            id<MTLBuffer> b_pt    = upload_vec(dev, pt);
            id<MTLBuffer> b_wpos  = upload_vec(dev, write_pos);
            id<MTLBuffer> b_qpos  = upload_vec(dev, query_pos);
            id<MTLBuffer> b_kraw  = upload_vec(dev, k_raw);
            id<MTLBuffer> b_knw   = upload_vec(dev, kn_w);
            id<MTLBuffer> b_knb   = upload_vec(dev, kn_b);
            id<MTLBuffer> b_q     = upload_vec(dev, q_idx);
            id<MTLBuffer> b_w     = upload_vec(dev, w_idx);
            id<MTLBuffer> b_sc    = make_buf(dev, size_t(M_q) * kv_len * 4u);
            id<MTLBuffer> b_topk  = make_buf(dev, size_t(M_q) * topk * 4u);
            id<MTLBuffer> b_st    = make_buf(dev, size_t(M_q) * 32u);
            id<MTLBuffer> b_hist  = make_buf(dev, size_t(M_q) * 2048u * 4u);

            NcIndexerDesc iw{};
            iw.idx_k_pool = NcBufferSlice::from(b_kpool); iw.page_table = NcBufferSlice::from(b_pt);
            iw.pos_table = NcBufferSlice::from(b_wpos); iw.kv_plane_idx = 1; iw.num_kv_planes = 2;
            iw.max_pages = max_pages; iw.idx_format = fmt;

            NcIndexerDesc is = iw;
            is.pos_table = NcBufferSlice::from(b_qpos);

            run_sync(queue, [&](id<MTLComputeCommandEncoder> enc) {
                kd.encode_indexer_k_write(enc, iw, NcBufferSlice::from(b_kraw),
                                          NcBufferSlice::from(b_knw), NcBufferSlice::from(b_knb), kv_len);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                kd.encode_indexer_score_topk(enc, is, NcBufferSlice::from(b_q), NcBufferSlice::from(b_w),
                                             NcBufferSlice::from(b_sc), NcBufferSlice::from(b_topk),
                                             NcBufferSlice::from(b_st), NcBufferSlice::from(b_hist),
                                             M_q, kv_len, topk, kNcIdxNumHeads * kNcIdxHeadDim,
                                             kNcIdxNumHeads, kNcIdxWeightsScale, multi);
            });

            // Exact CPU verification of scores + exact Top-K threshold/set!
            std::vector<float> k_deq(size_t(kv_len) * kNcIdxHeadDim);
            for (uint32_t t = 0; t < kv_len; ++t) {
                double mean = 0.0;
                for (uint32_t d = 0; d < 128u; ++d) mean += bf16_to_float(k_raw[size_t(t) * 128u + d]);
                mean /= 128.0;
                double var = 0.0;
                for (uint32_t d = 0; d < 128u; ++d) {
                    const double diff = bf16_to_float(k_raw[size_t(t) * 128u + d]) - mean;
                    var += diff * diff;
                }
                const float inv = static_cast<float>(1.0 / std::sqrt(var / 128.0 + kNcIdxNormEps));
                float kn[128];
                float amax = 0.0f;
                for (uint32_t d = 0; d < 128u; ++d) {
                    const float raw_kn = (bf16_to_float(k_raw[size_t(t) * 128u + d]) - static_cast<float>(mean)) * inv *
                                         bf16_to_float(kn_w[d]) + bf16_to_float(kn_b[d]);
                    kn[d] = bf16_to_float(float_to_bf16_rne(raw_kn));
                    amax = std::max(amax, std::abs(kn[d]));
                }
                if (fmt == NcIdxFormat::Q8_0) {
                    const float sc = amax * (1.0f / 127.0f);
                    const float inv_s = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
                    for (uint32_t d = 0; d < 128u; ++d) {
                        const int q = std::clamp(static_cast<int>(std::rint(kn[d] * inv_s)), -127, 127);
                        k_deq[size_t(t) * 128u + d] = static_cast<float>(q) * sc;
                    }
                } else {
                    const float sc = cpu_ue8m0_ceil_scale(amax, 1e-10f);
                    const float inv_s = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
                    for (uint32_t d = 0; d < 128u; ++d) {
                        k_deq[size_t(t) * 128u + d] = cpu_fp8_e4m3fn_decode(cpu_fp8_e4m3fn_encode(kn[d] * inv_s)) * sc;
                    }
                }
            }

            const float* gpu_sc = static_cast<const float*>(b_sc.contents);
            const int32_t* gpu_tk = static_cast<const int32_t*>(b_topk.contents);
            double max_sc_err = 0.0;
            bool topk_ok = true;
            for (uint32_t m = 0; m < M_q; ++m) {
                const uint32_t valid_len = static_cast<uint32_t>(query_pos[m] + 1);
                // Prepare exact Q_idx (with official FP8 UE8M0 quantization when fmt == FP8_UE8M0!)
                float q_deq[4][128];
                for (uint32_t h = 0; h < 4u; ++h) {
                    float qam = 0.0f;
                    for (uint32_t d = 0; d < 128u; ++d) {
                        q_deq[h][d] = bf16_to_float(q_idx[(size_t(m) * 4u + h) * 128u + d]);
                        qam = std::max(qam, std::abs(q_deq[h][d]));
                    }
                    if (fmt == NcIdxFormat::FP8_UE8M0) {
                        const float qsc = cpu_ue8m0_ceil_scale(qam, 1e-10f);
                        const float qinv = (qsc > 0.0f) ? (1.0f / qsc) : 0.0f;
                        for (uint32_t d = 0; d < 128u; ++d) {
                            q_deq[h][d] = cpu_fp8_e4m3fn_decode(cpu_fp8_e4m3fn_encode(q_deq[h][d] * qinv)) * qsc;
                        }
                    }
                }
                std::vector<float> cpu_sc(kv_len, -std::numeric_limits<float>::infinity());
                for (uint32_t t = 0; t < valid_len; ++t) {
                    float s_tot = 0.0f;
                    for (uint32_t h = 0; h < 4u; ++h) {
                        float dot = 0.0f;
                        for (uint32_t d = 0; d < 128u; ++d) {
                            dot += q_deq[h][d] * k_deq[size_t(t) * 128u + d];
                        }
                        if (dot > 0.0f) {
                            s_tot += bf16_to_float(w_idx[size_t(m) * 4u + h]) * kNcIdxWeightsScale * dot;
                        }
                    }
                    cpu_sc[t] = s_tot;
                    max_sc_err = std::max(max_sc_err, std::abs(double(gpu_sc[size_t(m) * kv_len + t]) - double(s_tot)));
                }
                // Check exact radix Top-K against GPU scores array
                std::vector<float> sorted_sc(gpu_sc + size_t(m) * kv_len, gpu_sc + size_t(m) * kv_len + valid_len);
                std::nth_element(sorted_sc.begin(), sorted_sc.begin() + topk - 1, sorted_sc.end(), std::greater<float>());
                const float kth = sorted_sc[topk - 1];
                std::unordered_set<int32_t> seen;
                size_t gt_expected = 0, gt_got = 0;
                for (uint32_t t = 0; t < valid_len; ++t) if (gpu_sc[size_t(m) * kv_len + t] > kth) ++gt_expected;
                for (uint32_t k = 0; k < topk; ++k) {
                    const int32_t idx = gpu_tk[size_t(m) * topk + k];
                    if (idx < 0 || idx >= static_cast<int32_t>(valid_len) || !seen.insert(idx).second) topk_ok = false;
                    else {
                        const float sc = gpu_sc[size_t(m) * kv_len + static_cast<size_t>(idx)];
                        if (sc < kth) topk_ok = false;
                        if (sc > kth) ++gt_got;
                    }
                }
                if (gt_got != gt_expected) topk_ok = false;
            }
            char det[128];
            std::snprintf(det, sizeof(det), "score_max=%.2e topk=%u/%u exact=%s",
                          max_sc_err, topk, kv_len, topk_ok ? "YES" : "NO");
            rep.check(max_sc_err < 1e-2 && topk_ok,
                      "Indexer (" + fname + ", " + (multi ? "multi-TG 24K->2K" : "1-TG 4K->256") + ")", det);
        }
    }

    // 5.2 Exact Trellis-KV 4-bit L=12 Viterbi Encoder bit-exactness check (small M=4 & large M=32)
    auto trellis_lut = nc_build_trellis_lut_fp16();
    id<MTLBuffer> b_tlut = upload_vec(dev, trellis_lut);
    for (uint32_t M_w : {4u, 32u}) {
        auto k_in = rand_bf16(rng, size_t(M_w) * kNcDsaHeadDim, -1.5f, 1.5f);
        auto v_in = rand_bf16(rng, size_t(M_w) * kNcDsaHeadDim, -1.5f, 1.5f);
        std::vector<int32_t> pt = {2, 0, 1};
        std::vector<int32_t> pos(M_w);
        std::iota(pos.begin(), pos.end(), 0);
        id<MTLBuffer> b_pool = make_buf(dev, 3u * nc_kv_page_bytes(1, NcKvFormat::TrellisKv4b));
        id<MTLBuffer> b_pt = upload_vec(dev, pt), b_pos = upload_vec(dev, pos);
        id<MTLBuffer> b_k = upload_vec(dev, k_in), b_v = upload_vec(dev, v_in);
        NcDsaKvPoolDesc kv{};
        kv.kv_pool = NcBufferSlice::from(b_pool); kv.page_table = NcBufferSlice::from(b_pt);
        kv.trellis_lut = NcBufferSlice::from(b_tlut); kv.kv_plane_idx = 0; kv.num_kv_planes = 1;
        kv.max_pages = 3; kv.kv_format = NcKvFormat::TrellisKv4b;

        run_sync(queue, [&](id<MTLComputeCommandEncoder> enc) {
            kd.encode_dsa_kv_write(enc, kv, NcBufferSlice::from(b_k), NcBufferSlice::from(b_v),
                                   NcBufferSlice::from(b_pos), NcBufferSlice{}, M_w);
        });

        const uint32_t* pool_u32 = static_cast<const uint32_t*>(b_pool.contents);
        size_t word_diffs = 0;
        for (uint32_t m = 0; m < M_w; ++m) {
            const uint32_t pg = static_cast<uint32_t>(pt[m / kNcKvPageTokens]);
            const uint32_t off = m % kNcKvPageTokens;
            const uint32_t* gpu_k = pool_u32 + (size_t(pg) * (kNcKvTkvPlaneBytes / 4u)) + size_t(off) * 33u;
            const uint32_t* gpu_v = pool_u32 + (size_t(pg) * (kNcKvTkvPlaneBytes / 4u)) + (64u + size_t(off)) * 33u;
            uint32_t cpu_k[33], cpu_v[33];
            cpu_tkv_encode_vec256(k_in.data() + size_t(m) * 256u, trellis_lut, cpu_k);
            cpu_tkv_encode_vec256(v_in.data() + size_t(m) * 256u, trellis_lut, cpu_v);
            for (int w = 0; w < 33; ++w) {
                if (gpu_k[w] != cpu_k[w]) ++word_diffs;
                if (gpu_v[w] != cpu_v[w]) ++word_diffs;
            }
        }
        rep.check(word_diffs == 0,
                  "Trellis-KV 4b L=12 Viterbi encode BIT-EXACT (M=" + std::to_string(M_w) + ")",
                  "word_diffs=" + std::to_string(word_diffs));
    }

    // 5.3 DSA Sparse-MQA Attention across ALL 3 KV Formats (BF16, Q8_0_G64, TrellisKv4b):
    //     Dense (splits=1 & 8), Sparse (topk=256 out of 1024, splits=1 & 8), Fused RHT-128, and NAX Flash Prefill!
    {
        const uint32_t kv_len = 1024u, topk = 256u;
        const uint32_t max_pages = (kv_len + kNcKvPageTokens - 1u) / kNcKvPageTokens;
        auto k_all = rand_bf16(rng, size_t(kv_len) * 256u, -1.0f, 1.0f);
        auto v_all = rand_bf16(rng, size_t(kv_len) * 256u, -1.0f, 1.0f);
        auto q_dec = rand_bf16(rng, size_t(2u) * kNcDsaOutDim, -1.0f, 1.0f);
        std::vector<int32_t> pt(max_pages);
        std::iota(pt.begin(), pt.end(), 0);
        std::shuffle(pt.begin(), pt.end(), rng);
        std::vector<int32_t> wpos(kv_len);
        std::iota(wpos.begin(), wpos.end(), 0);
        std::vector<int32_t> qpos = {600, static_cast<int32_t>(kv_len - 1u)};
        std::vector<int32_t> tk_ids(size_t(2u) * topk);
        for (uint32_t m = 0; m < 2u; ++m) {
            std::vector<int32_t> pool_i(static_cast<size_t>(qpos[m] + 1));
            std::iota(pool_i.begin(), pool_i.end(), 0);
            std::shuffle(pool_i.begin(), pool_i.end(), rng);
            for (uint32_t k = 0; k < topk; ++k) tk_ids[m * topk + k] = pool_i[k];
        }

        // Exact CPU BF16 attention helper (dense or sparse)
        auto cpu_attn = [&](const std::vector<float>& k_f32, const std::vector<float>& v_f32,
                            const std::vector<bf16_t>& q_bf, const std::vector<int32_t>& pos_v,
                            bool sparse, const std::vector<int32_t>& tk) {
            const uint32_t Mq = static_cast<uint32_t>(pos_v.size());
            std::vector<float> out(size_t(Mq) * kNcDsaOutDim, 0.0f);
            for (uint32_t m = 0; m < Mq; ++m) {
                const uint32_t cnt = sparse ? topk : static_cast<uint32_t>(pos_v[m] + 1);
                for (uint32_t h = 0; h < kNcDsaNumQHeads; ++h) {
                    const bf16_t* qp = q_bf.data() + size_t(m) * kNcDsaOutDim + size_t(h) * 256u;
                    std::vector<double> scores(cnt);
                    double max_s = -1e300;
                    for (uint32_t i = 0; i < cnt; ++i) {
                        const uint32_t t = sparse ? static_cast<uint32_t>(tk[m * topk + i]) : i;
                        double dot = 0.0;
                        for (uint32_t d = 0; d < 256u; ++d) dot += double(bf16_to_float(qp[d])) * double(k_f32[size_t(t) * 256u + d]);
                        scores[i] = dot * double(kNcDsaAttnScale);
                        if (scores[i] > max_s) max_s = scores[i];
                    }
                    double sum_e = 0.0;
                    for (uint32_t i = 0; i < cnt; ++i) { scores[i] = std::exp(scores[i] - max_s); sum_e += scores[i]; }
                    for (uint32_t d = 0; d < 256u; ++d) {
                        double acc = 0.0;
                        for (uint32_t i = 0; i < cnt; ++i) {
                            const uint32_t t = sparse ? static_cast<uint32_t>(tk[m * topk + i]) : i;
                            acc += scores[i] * double(v_f32[size_t(t) * 256u + d]);
                        }
                        out[size_t(m) * kNcDsaOutDim + size_t(h) * 256u + d] = static_cast<float>(acc / sum_e);
                    }
                }
            }
            return out;
        };

        std::vector<float> k_bf_f32(k_all.size()), v_bf_f32(v_all.size());
        for (size_t i = 0; i < k_all.size(); ++i) {
            k_bf_f32[i] = bf16_to_float(k_all[i]);
            v_bf_f32[i] = bf16_to_float(v_all[i]);
        }
        const auto ref_dense_bf16  = cpu_attn(k_bf_f32, v_bf_f32, q_dec, qpos, false, tk_ids);
        const auto ref_sparse_bf16 = cpu_attn(k_bf_f32, v_bf_f32, q_dec, qpos, true,  tk_ids);

        id<MTLBuffer> b_pt   = upload_vec(dev, pt);
        id<MTLBuffer> b_wpos = upload_vec(dev, wpos);
        id<MTLBuffer> b_qpos = upload_vec(dev, qpos);
        id<MTLBuffer> b_tk   = upload_vec(dev, tk_ids);
        id<MTLBuffer> b_k    = upload_vec(dev, k_all);
        id<MTLBuffer> b_v    = upload_vec(dev, v_all);
        id<MTLBuffer> b_q    = upload_vec(dev, q_dec);
        id<MTLBuffer> b_po   = make_buf(dev, nc_dsa_splitkv_partial_o_bytes(2, 16));
        id<MTLBuffer> b_pml  = make_buf(dev, nc_dsa_splitkv_partial_ml_bytes(2, 16));
        id<MTLBuffer> b_out  = make_buf(dev, size_t(2u) * kNcDsaOutDim * 2u);
        id<MTLBuffer> b_out_rht = make_buf(dev, size_t(2u) * kNcDsaOutDim * 2u);
        id<MTLBuffer> b_out_rht_ref = make_buf(dev, size_t(2u) * kNcDsaOutDim * 2u);

        for (NcKvFormat fmt : {NcKvFormat::BF16, NcKvFormat::Q8_0_G64, NcKvFormat::TrellisKv4b}) {
            const std::string fname = (fmt == NcKvFormat::BF16) ? "BF16"
                                    : (fmt == NcKvFormat::Q8_0_G64) ? "Q8_0" : "TrellisKv4b";
            id<MTLBuffer> b_kvpool = make_buf(dev, size_t(max_pages) * nc_kv_page_bytes(2, fmt));
            NcDsaKvPoolDesc kv{};
            kv.kv_pool = NcBufferSlice::from(b_kvpool); kv.page_table = NcBufferSlice::from(b_pt);
            kv.trellis_lut = NcBufferSlice::from(b_tlut); kv.kv_plane_idx = 1; kv.num_kv_planes = 2;
            kv.max_pages = max_pages; kv.kv_format = fmt;

            run_sync(queue, [&](id<MTLComputeCommandEncoder> enc) {
                kd.encode_dsa_kv_write(enc, kv, NcBufferSlice::from(b_k), NcBufferSlice::from(b_v),
                                       NcBufferSlice::from(b_wpos), NcBufferSlice{}, kv_len);
            });

            // Build exact format-dequantized CPU KV for exact parity check!
            std::vector<float> k_fmt(size_t(kv_len) * 256u), v_fmt(size_t(kv_len) * 256u);
            if (fmt == NcKvFormat::BF16) {
                k_fmt = k_bf_f32; v_fmt = v_bf_f32;
            } else if (fmt == NcKvFormat::Q8_0_G64) {
                for (uint32_t t = 0; t < kv_len; ++t) {
                    for (int g = 0; g < 4; ++g) {
                        auto deq64 = [&](const bf16_t* src, float* dst) {
                            float am = 0.0f;
                            for (int i = 0; i < 64; ++i) am = std::max(am, std::abs(bf16_to_float(src[i])));
                            const uint16_t sh = float_to_fp16_rne(am > 0.0f ? am / 127.0f : 1.0f);
                            const float sc = fp16_to_float(sh);
                            const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
                            for (int i = 0; i < 64; ++i) {
                                const int q = std::clamp(static_cast<int>(std::rint(bf16_to_float(src[i]) * inv)), -127, 127);
                                dst[i] = static_cast<float>(q) * sc;
                            }
                        };
                        deq64(k_all.data() + size_t(t) * 256u + g * 64, k_fmt.data() + size_t(t) * 256u + g * 64);
                        deq64(v_all.data() + size_t(t) * 256u + g * 64, v_fmt.data() + size_t(t) * 256u + g * 64);
                    }
                }
            } else {
                for (uint32_t t = 0; t < kv_len; ++t) {
                    uint32_t pk[33], pv[33];
                    cpu_tkv_encode_vec256(k_all.data() + size_t(t) * 256u, trellis_lut, pk);
                    cpu_tkv_encode_vec256(v_all.data() + size_t(t) * 256u, trellis_lut, pv);
                    cpu_tkv_decode_vec256_rot(pk, trellis_lut, k_fmt.data() + size_t(t) * 256u);
                    cpu_tkv_decode_vec256_rot(pv, trellis_lut, v_fmt.data() + size_t(t) * 256u);
                    cpu_tkv_fwht256_inv(k_fmt.data() + size_t(t) * 256u);
                    cpu_tkv_fwht256_inv(v_fmt.data() + size_t(t) * 256u);
                }
            }
            const auto ref_dense_exact  = cpu_attn(k_fmt, v_fmt, q_dec, qpos, false, tk_ids);
            const auto ref_sparse_exact = cpu_attn(k_fmt, v_fmt, q_dec, qpos, true,  tk_ids);

            // Test Dense(splits=1), Sparse(splits=1), Sparse(splits=8) + Fused RHT-128!
            for (bool sparse : {false, true}) {
                for (uint32_t sp : {1u, 8u}) {
                    if (!sparse && sp == 8u) continue;
                    NcDsaAttnDesc ad{};
                    ad.kv = kv; ad.q_in = NcBufferSlice::from(b_q); ad.attn_out = NcBufferSlice::from(b_out);
                    ad.pos_table = NcBufferSlice::from(b_qpos); ad.topk_indices = NcBufferSlice::from(b_tk);
                    ad.partial_o = NcBufferSlice::from(b_po); ad.partial_ml = NcBufferSlice::from(b_pml);
                    ad.M = 2; ad.kv_len = kv_len; ad.topk = topk; ad.topk_stride = topk;
                    ad.num_splits = sp; ad.use_sparse = sparse; ad.force_splitkv = true;

                    const uint32_t rseed = nemochonk_rht128_seed(3, NemoChonkRhtSite::MixerOut);
                    NcDsaAttnDesc ad_rht = ad;
                    ad_rht.attn_out = NcBufferSlice::from(b_out_rht);
                    ad_rht.out_rht_seed = rseed;

                    run_sync(queue, [&](id<MTLComputeCommandEncoder> enc) {
                        kd.encode_dsa_attn(enc, ad);
                        kd.encode_dsa_attn(enc, ad_rht);
                        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        kd.encode_rht128(enc, NcBufferSlice::from(b_out), NcBufferSlice::from(b_out_rht_ref), 2, kNcDsaOutDim, rseed);
                    });
                    const auto& exact_ref = sparse ? ref_sparse_exact : ref_dense_exact;
                    const auto& bf16_ref  = sparse ? ref_sparse_bf16  : ref_dense_bf16;
                    const auto e_ex = compare_bf16_vs_f32(static_cast<const bf16_t*>(b_out.contents), exact_ref.data(), exact_ref.size());
                    const auto e_bf = compare_bf16_vs_f32(static_cast<const bf16_t*>(b_out.contents), bf16_ref.data(), bf16_ref.size());
                    const auto e_rht = compare_bf16_vs_f32(static_cast<const bf16_t*>(b_out_rht.contents),
                        [&]() {
                            std::vector<float> tmp(exact_ref.size());
                            const bf16_t* p = static_cast<const bf16_t*>(b_out_rht_ref.contents);
                            for (size_t i = 0; i < tmp.size(); ++i) tmp[i] = bf16_to_float(p[i]);
                            return tmp;
                        }().data(), exact_ref.size());
                    char det[180];
                    std::snprintf(det, sizeof(det), "exact(%s) vs_bf16(cos=%.5f,sqnr=%.1fdB) rht_max=%.2e",
                                  fmt_err(e_ex).c_str(), e_bf.cosine, e_bf.sqnr_db, e_rht.max_abs);
                    const bool ok = (e_ex.cosine > 0.9999 && e_ex.max_abs < 0.02 && e_rht.max_abs < 0.015);
                    rep.check(ok, "DSA " + fname + (sparse ? " sparse" : " dense") + " (sp=" + std::to_string(sp) + ")+RHT", det);
                }
            }

            // Test NAX Flash Prefill (BF16 & Q8_0, M=37, past_len=64)!
            if (fmt != NcKvFormat::TrellisKv4b) {
                const uint32_t M_pf = 37, past_len = 64;
                auto q_pf = rand_bf16(rng, size_t(M_pf) * kNcDsaOutDim, -1.0f, 1.0f);
                std::vector<int32_t> ppos(M_pf);
                for (uint32_t m = 0; m < M_pf; ++m) ppos[m] = static_cast<int32_t>(past_len + m);
                id<MTLBuffer> b_qpf = upload_vec(dev, q_pf);
                id<MTLBuffer> b_opf = make_buf(dev, size_t(M_pf) * kNcDsaOutDim * 2u);
                NcDsaAttnDesc af{};
                af.kv = kv; af.q_in = NcBufferSlice::from(b_qpf); af.attn_out = NcBufferSlice::from(b_opf);
                af.M = M_pf; af.past_len = past_len; af.kv_len = past_len + M_pf;
                af.use_sparse = false; af.force_splitkv = false;
                run_sync(queue, [&](id<MTLComputeCommandEncoder> enc) { kd.encode_dsa_attn(enc, af); });
                const auto ref_pf = cpu_attn(k_fmt, v_fmt, q_pf, ppos, false, {});
                const auto epf = compare_bf16_vs_f32(static_cast<const bf16_t*>(b_opf.contents), ref_pf.data(), ref_pf.size());
                rep.check(epf.cosine > 0.9999 && epf.max_abs < 0.02,
                          "DSA NAX Flash Prefill " + fname + " (M=37, past=64)", fmt_err(epf));
            }
        }
    }

    // 5.4 P0-1 Regression: Pre-poison TG-SRAM with NaN & -INFINITY and test:
    //     (a) Dense partial tails seq_len = 1, 2, 3, 5 (cnt < 4 -> uninitialized sm.rms_v[tl] bug!)
    //     (b) Sparse padded -1 & out-of-range topk_indices (including all--1 blocks)
    //     (c) Unmapped phys_page = -1 & page_idx >= max_pages page table entries (softmax pollution bug!)
    //     across BF16, Q8_0_G64, AND TrellisKv4b verifying 0 NaNs/Infs & exact CPU reference parity!
    {
        NSString* poison_src =
            @"#include <metal_stdlib>\n"
            @"using namespace metal;\n"
            @"kernel void nc_test_poison_tgsram(\n"
            @"    device uint* sink [[buffer(0)]],\n"
            @"    constant uint& pattern [[buffer(1)]],\n"
            @"    uint tid [[thread_index_in_threadgroup]],\n"
            @"    uint tgid [[threadgroup_position_in_grid]]\n"
            @") {\n"
            @"    threadgroup uint smem[4096];\n"
            @"    for (uint i = tid; i < 4096u; i += 256u) smem[i] = pattern;\n"
            @"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            @"    if (tid == 0u) sink[tgid] = smem[tgid & 4095u];\n"
            @"}\n";
        NSError* err = nil;
        id<MTLLibrary> poison_lib = [dev newLibraryWithSource:poison_src options:nil error:&err];
        if (!poison_lib) {
            throw std::runtime_error(std::string("Failed to compile TG-SRAM poison shader: ") +
                                     (err ? [[err localizedDescription] UTF8String] : "unknown"));
        }
        id<MTLFunction> poison_fn = [poison_lib newFunctionWithName:@"nc_test_poison_tgsram"];
        id<MTLComputePipelineState> poison_pso = [dev newComputePipelineStateWithFunction:poison_fn error:&err];
        if (!poison_pso) {
            throw std::runtime_error(std::string("Failed to build TG-SRAM poison PSO: ") +
                                     (err ? [[err localizedDescription] UTF8String] : "unknown"));
        }

        const uint32_t poison_tgs = 256u;
        id<MTLBuffer> b_sink = make_buf(dev, size_t(poison_tgs) * sizeof(uint32_t));
        const uint32_t kv_cap = 128u; // 2 logical pages (page 0: 0..63, page 1: 64..127)
        auto k_src = rand_bf16(rng, size_t(kv_cap) * 256u, -1.0f, 1.0f);
        auto v_src = rand_bf16(rng, size_t(kv_cap) * 256u, -1.0f, 1.0f);
        auto q_one = rand_bf16(rng, size_t(kNcDsaOutDim), -1.0f, 1.0f);
        id<MTLBuffer> b_ksrc = upload_vec(dev, k_src);
        id<MTLBuffer> b_vsrc = upload_vec(dev, v_src);
        id<MTLBuffer> b_qone = upload_vec(dev, q_one);
        id<MTLBuffer> b_po   = make_buf(dev, nc_dsa_splitkv_partial_o_bytes(1, 4));
        id<MTLBuffer> b_pml  = make_buf(dev, nc_dsa_splitkv_partial_ml_bytes(1, 4));
        id<MTLBuffer> b_out  = make_buf(dev, size_t(kNcDsaOutDim) * sizeof(bf16_t));

        std::vector<int32_t> pt_full = {1, 0};
        std::vector<int32_t> pt_hole = {1, -1}; // logical page 1 unmapped (-1)!
        std::vector<int32_t> wpos(kv_cap);
        std::iota(wpos.begin(), wpos.end(), 0);
        id<MTLBuffer> b_pt_full = upload_vec(dev, pt_full);
        id<MTLBuffer> b_pt_hole = upload_vec(dev, pt_hole);
        id<MTLBuffer> b_wpos    = upload_vec(dev, wpos);

        auto encode_poison = [&](id<MTLComputeCommandEncoder> enc, uint32_t pat) {
            [enc setComputePipelineState:poison_pso];
            [enc setBuffer:b_sink offset:0 atIndex:0];
            [enc setBytes:&pat length:sizeof(pat) atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake(poison_tgs, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        };

        auto count_non_finite = [](const bf16_t* p, size_t n) -> size_t {
            size_t bad = 0;
            for (size_t i = 0; i < n; ++i) {
                if (!std::isfinite(bf16_to_float(p[i]))) ++bad;
            }
            return bad;
        };

        auto cpu_masked_attn = [&](const std::vector<float>& kf, const std::vector<float>& vf,
                                   const std::vector<int32_t>& valid_positions) -> std::vector<float> {
            std::vector<float> out(kNcDsaOutDim, 0.0f);
            if (valid_positions.empty()) return out;
            for (uint32_t h = 0; h < kNcDsaNumQHeads; ++h) {
                const bf16_t* qp = q_one.data() + size_t(h) * 256u;
                std::vector<double> sc(valid_positions.size());
                double mx = -1e300;
                for (size_t i = 0; i < valid_positions.size(); ++i) {
                    const uint32_t t = static_cast<uint32_t>(valid_positions[i]);
                    double dot = 0.0;
                    for (uint32_t d = 0; d < 256u; ++d) {
                        dot += double(bf16_to_float(qp[d])) * double(kf[size_t(t) * 256u + d]);
                    }
                    sc[i] = dot * double(kNcDsaAttnScale);
                    if (sc[i] > mx) mx = sc[i];
                }
                double sum_e = 0.0;
                for (size_t i = 0; i < valid_positions.size(); ++i) {
                    sc[i] = std::exp(sc[i] - mx);
                    sum_e += sc[i];
                }
                for (uint32_t d = 0; d < 256u; ++d) {
                    double acc = 0.0;
                    for (size_t i = 0; i < valid_positions.size(); ++i) {
                        const uint32_t t = static_cast<uint32_t>(valid_positions[i]);
                        acc += sc[i] * double(vf[size_t(t) * 256u + d]);
                    }
                    out[size_t(h) * 256u + d] = static_cast<float>(acc / sum_e);
                }
            }
            return out;
        };

        const std::array<std::pair<const char*, uint32_t>, 2> poisons = {{
            {"NaN", 0x7FC00000u},
            {"-Inf", 0xFF800000u},
        }};

        for (NcKvFormat fmt : {NcKvFormat::BF16, NcKvFormat::Q8_0_G64, NcKvFormat::TrellisKv4b}) {
            const std::string fname = (fmt == NcKvFormat::BF16) ? "BF16"
                                    : (fmt == NcKvFormat::Q8_0_G64) ? "Q8_0" : "TrellisKv4b";
            id<MTLBuffer> b_kvpool = make_buf(dev, 2u * nc_kv_page_bytes(1, fmt));
            NcDsaKvPoolDesc kv{};
            kv.kv_pool = NcBufferSlice::from(b_kvpool); kv.page_table = NcBufferSlice::from(b_pt_full);
            kv.trellis_lut = NcBufferSlice::from(b_tlut); kv.kv_plane_idx = 0; kv.num_kv_planes = 1;
            kv.max_pages = 2; kv.kv_format = fmt;

            run_sync(queue, [&](id<MTLComputeCommandEncoder> enc) {
                kd.encode_dsa_kv_write(enc, kv, NcBufferSlice::from(b_ksrc), NcBufferSlice::from(b_vsrc),
                                       NcBufferSlice::from(b_wpos), NcBufferSlice{}, kv_cap);
            });

            std::vector<float> kf(size_t(kv_cap) * 256u), vf(size_t(kv_cap) * 256u);
            if (fmt == NcKvFormat::BF16) {
                for (size_t i = 0; i < kf.size(); ++i) {
                    kf[i] = bf16_to_float(k_src[i]);
                    vf[i] = bf16_to_float(v_src[i]);
                }
            } else if (fmt == NcKvFormat::Q8_0_G64) {
                for (uint32_t t = 0; t < kv_cap; ++t) {
                    for (int g = 0; g < 4; ++g) {
                        auto deq64 = [&](const bf16_t* src, float* dst) {
                            float am = 0.0f;
                            for (int i = 0; i < 64; ++i) am = std::max(am, std::abs(bf16_to_float(src[i])));
                            const uint16_t sh = float_to_fp16_rne(am > 0.0f ? am / 127.0f : 1.0f);
                            const float sc = fp16_to_float(sh);
                            const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
                            for (int i = 0; i < 64; ++i) {
                                const int q = std::clamp(static_cast<int>(std::rint(bf16_to_float(src[i]) * inv)), -127, 127);
                                dst[i] = static_cast<float>(q) * sc;
                            }
                        };
                        deq64(k_src.data() + size_t(t) * 256u + g * 64, kf.data() + size_t(t) * 256u + g * 64);
                        deq64(v_src.data() + size_t(t) * 256u + g * 64, vf.data() + size_t(t) * 256u + g * 64);
                    }
                }
            } else {
                for (uint32_t t = 0; t < kv_cap; ++t) {
                    uint32_t pk[33], pv[33];
                    cpu_tkv_encode_vec256(k_src.data() + size_t(t) * 256u, trellis_lut, pk);
                    cpu_tkv_encode_vec256(v_src.data() + size_t(t) * 256u, trellis_lut, pv);
                    cpu_tkv_decode_vec256_rot(pk, trellis_lut, kf.data() + size_t(t) * 256u);
                    cpu_tkv_decode_vec256_rot(pv, trellis_lut, vf.data() + size_t(t) * 256u);
                    cpu_tkv_fwht256_inv(kf.data() + size_t(t) * 256u);
                    cpu_tkv_fwht256_inv(vf.data() + size_t(t) * 256u);
                }
            }

            // (a) Dense partial tails seq_len = 1, 2, 3, 5 with TG-SRAM poisoned by NaN & -Inf!
            {
                size_t total_bad = 0;
                double worst_abs = 0.0;
                double worst_cos = 1.0;
                for (const auto& [pname, pat] : poisons) {
                    (void)pname;
                    for (uint32_t slen : {1u, 2u, 3u, 5u}) {
                        for (uint32_t sp : {1u, 2u}) {
                            std::vector<int32_t> qpos = {static_cast<int32_t>(slen - 1u)};
                            id<MTLBuffer> b_qpos = upload_vec(dev, qpos);
                            std::fill_n(static_cast<uint16_t*>(b_out.contents), kNcDsaOutDim, uint16_t(0x7FC0u));

                            NcDsaAttnDesc ad{};
                            ad.kv = kv; ad.q_in = NcBufferSlice::from(b_qone); ad.attn_out = NcBufferSlice::from(b_out);
                            ad.pos_table = NcBufferSlice::from(b_qpos);
                            ad.partial_o = NcBufferSlice::from(b_po); ad.partial_ml = NcBufferSlice::from(b_pml);
                            ad.M = 1; ad.kv_len = slen; ad.num_splits = sp;
                            ad.use_sparse = false; ad.force_splitkv = true;

                            run_sync(queue, [&](id<MTLComputeCommandEncoder> enc) {
                                encode_poison(enc, pat);
                                kd.encode_dsa_attn(enc, ad);
                            });

                            const auto* got = static_cast<const bf16_t*>(b_out.contents);
                            total_bad += count_non_finite(got, kNcDsaOutDim);
                            std::vector<int32_t> vpos(slen);
                            std::iota(vpos.begin(), vpos.end(), 0);
                            const auto ref = cpu_masked_attn(kf, vf, vpos);
                            const auto e = compare_bf16_vs_f32(got, ref.data(), ref.size());
                            worst_abs = std::max(worst_abs, e.max_abs);
                            worst_cos = std::min(worst_cos, e.cosine);
                        }
                    }
                }
                char det[140];
                std::snprintf(det, sizeof(det), "non_finite=%zu worst_max=%.2e worst_cos=%.7f",
                              total_bad, worst_abs, worst_cos);
                rep.check(total_bad == 0 && std::isfinite(worst_abs) && worst_abs < 0.025 && worst_cos > 0.9998,
                          "P0-1 " + fname + " TG-SRAM NaN/-Inf poison seq={1,2,3,5}", det);
            }

            // (b) Sparse padded -1 & out-of-range topk_indices + (c) Unmapped phys_page=-1 & page_idx>=max_pages
            {
                size_t total_bad = 0;
                double worst_abs = 0.0;
                double worst_cos = 1.0;

                // Case 1: Sparse topk with padded -1, >q_pos, >=kv_len, and full {-1,-1,-1,-1} block
                const std::vector<int32_t> tk_padded = {
                    3, -1, 17, 105, -1, -1, -1, -1, 41, 200, -1, 5
                };
                const std::vector<int32_t> ref_padded = {3, 17, 41, 5};
                id<MTLBuffer> b_tk_pad = upload_vec(dev, tk_padded);
                id<MTLBuffer> b_qp_100 = upload_vec(dev, std::vector<int32_t>{100});

                // Case 2: Unmapped phys_page = -1 on logical page 1 (positions 64..127 must be masked -INF, NOT score=0!)
                const std::vector<int32_t> tk_hole = {2, 65, 19, 80, 99, 7, 120, -1};
                const std::vector<int32_t> ref_hole = {2, 19, 7};
                id<MTLBuffer> b_tk_hole = upload_vec(dev, tk_hole);
                id<MTLBuffer> b_qp_127  = upload_vec(dev, std::vector<int32_t>{127});

                // Case 3: Dense with unmapped page 1 (phys_page = -1) -> only 0..63 should contribute!
                std::vector<int32_t> ref_dense_p0(64);
                std::iota(ref_dense_p0.begin(), ref_dense_p0.end(), 0);

                // Case 4: All indices unmapped / -1 -> exact 0.0f output, 0 NaNs!
                const std::vector<int32_t> tk_all_inv = {-1, 64, 70, -1, 100, -1, 127, -1};
                id<MTLBuffer> b_tk_all_inv = upload_vec(dev, tk_all_inv);

                for (const auto& [pname, pat] : poisons) {
                    (void)pname;
                    auto run_case = [&](id<MTLBuffer> pt_b, uint32_t max_pg, id<MTLBuffer> qpos_b,
                                        bool sparse, id<MTLBuffer> tk_b, uint32_t topk_n,
                                        uint32_t sp, const std::vector<int32_t>& ref_ids) {
                        std::fill_n(static_cast<uint16_t*>(b_out.contents), kNcDsaOutDim, uint16_t(0x7FC0u));
                        NcDsaAttnDesc ad{};
                        ad.kv = kv;
                        ad.kv.page_table = NcBufferSlice::from(pt_b);
                        ad.kv.max_pages = max_pg;
                        ad.q_in = NcBufferSlice::from(b_qone);
                        ad.attn_out = NcBufferSlice::from(b_out);
                        ad.pos_table = NcBufferSlice::from(qpos_b);
                        ad.topk_indices = sparse ? NcBufferSlice::from(tk_b) : NcBufferSlice{};
                        ad.partial_o = NcBufferSlice::from(b_po);
                        ad.partial_ml = NcBufferSlice::from(b_pml);
                        ad.M = 1; ad.kv_len = kv_cap; ad.topk = topk_n; ad.topk_stride = topk_n;
                        ad.num_splits = sp; ad.use_sparse = sparse; ad.force_splitkv = true;

                        run_sync(queue, [&](id<MTLComputeCommandEncoder> enc) {
                            encode_poison(enc, pat);
                            kd.encode_dsa_attn(enc, ad);
                        });

                        const auto* got = static_cast<const bf16_t*>(b_out.contents);
                        total_bad += count_non_finite(got, kNcDsaOutDim);
                        const auto ref = cpu_masked_attn(kf, vf, ref_ids);
                        const auto e = compare_bf16_vs_f32(got, ref.data(), ref.size());
                        worst_abs = std::max(worst_abs, e.max_abs);
                        if (!ref_ids.empty()) worst_cos = std::min(worst_cos, e.cosine);
                    };

                    for (uint32_t sp : {1u, 2u}) {
                        run_case(b_pt_full, 2u, b_qp_100, true,  b_tk_pad,     12u, sp, ref_padded);
                        run_case(b_pt_hole, 2u, b_qp_127, true,  b_tk_hole,     8u, sp, ref_hole);
                        run_case(b_pt_full, 1u, b_qp_127, true,  b_tk_hole,     8u, sp, ref_hole); // page_idx >= max_pages!
                        run_case(b_pt_hole, 2u, b_qp_127, false, nil,           0u, sp, ref_dense_p0);
                        run_case(b_pt_hole, 2u, b_qp_127, true,  b_tk_all_inv,  8u, sp, {});
                    }
                }
                char det[140];
                std::snprintf(det, sizeof(det), "non_finite=%zu worst_max=%.2e worst_cos=%.7f",
                              total_bad, worst_abs, worst_cos);
                rep.check(total_bad == 0 && std::isfinite(worst_abs) && worst_abs < 0.025 && worst_cos > 0.9998,
                          "P0-1 " + fname + " padded -1 topk + phys_page=-1 / max_pages", det);
            }

            // (d) New P2-1: Negative pos_table[m] = -1 across BF16, Q8_0_G64, TrellisKv4b
            //     (dense & sparse, splits=1 & splits=2, with NaN-poisoned TG-SRAM -> exact 0.0f, 0 NaNs!)
            {
                id<MTLBuffer> b_qp_neg = upload_vec(dev, std::vector<int32_t>{-1});
                id<MTLBuffer> b_tk_any = upload_vec(dev, std::vector<int32_t>{0, 1, 2, 3, 4, 5, 6, 7});
                size_t total_bad = 0;
                double worst_abs = 0.0;
                for (const auto& [pname, pat] : poisons) {
                    (void)pname;
                    for (bool sparse : {false, true}) {
                        for (uint32_t sp : {1u, 2u}) {
                            std::fill_n(static_cast<uint16_t*>(b_out.contents), kNcDsaOutDim, uint16_t(0x7FC0u));
                            NcDsaAttnDesc ad{};
                            ad.kv = kv;
                            ad.kv.page_table = NcBufferSlice::from(b_pt_full);
                            ad.kv.max_pages = 2u;
                            ad.q_in = NcBufferSlice::from(b_qone);
                            ad.attn_out = NcBufferSlice::from(b_out);
                            ad.pos_table = NcBufferSlice::from(b_qp_neg);
                            ad.topk_indices = sparse ? NcBufferSlice::from(b_tk_any) : NcBufferSlice{};
                            ad.partial_o = NcBufferSlice::from(b_po);
                            ad.partial_ml = NcBufferSlice::from(b_pml);
                            ad.M = 1; ad.kv_len = kv_cap; ad.topk = 8u; ad.topk_stride = 8u;
                            ad.num_splits = sp; ad.use_sparse = sparse; ad.force_splitkv = true;

                            run_sync(queue, [&](id<MTLComputeCommandEncoder> enc) {
                                encode_poison(enc, pat);
                                kd.encode_dsa_attn(enc, ad);
                            });

                            const auto* got = static_cast<const bf16_t*>(b_out.contents);
                            total_bad += count_non_finite(got, kNcDsaOutDim);
                            for (uint32_t i = 0; i < kNcDsaOutDim; ++i) {
                                worst_abs = std::max(worst_abs, double(std::abs(bf16_to_float(got[i]))));
                            }
                        }
                    }
                }
                char det[120];
                std::snprintf(det, sizeof(det), "non_finite=%zu worst_abs=%.2e", total_bad, worst_abs);
                rep.check(total_bad == 0 && worst_abs == 0.0,
                          "P2-1 " + fname + " negative pos_table[m]=-1 -> exact 0.0f", det);
            }
        }

        // 5.5 New P2-1 Regression: nc_indexer_score_pages with max_kv_len > max_pages * 64
        //     (page_idx >= max_pages bounds guard) AND negative pos_table[m] = -1 across
        //     nc_indexer_score_pages, nc_indexer_topk_1tg, and multi-TG nc_indexer_topk_*!
        {
            const uint32_t max_pg = 1u;          // only 1 page (64 tokens) in page_table!
            const uint32_t max_kv_len = 192u;    // 3 logical pages -> pages 1 & 2 exceed max_pages!
            const uint32_t M_q = 2u;             // row 0: q_pos=180 (spans OOB pages 1&2), row 1: q_pos=-1!
            const uint32_t topk = 16u;

            auto k_raw = rand_bf16(rng, 64u * kNcIdxHeadDim, -1.0f, 1.0f);
            auto kn_w  = rand_bf16(rng, kNcIdxHeadDim, 0.5f, 1.5f);
            auto kn_b  = rand_bf16(rng, kNcIdxHeadDim, -0.2f, 0.2f);
            auto q_idx = rand_bf16(rng, size_t(M_q) * kNcIdxNumHeads * kNcIdxHeadDim, -1.0f, 1.0f);
            auto w_idx = rand_bf16(rng, size_t(M_q) * kNcIdxNumHeads, 0.2f, 1.2f);

            std::vector<int32_t> pt_1 = {0};
            std::vector<int32_t> wpos64(64u);
            std::iota(wpos64.begin(), wpos64.end(), 0);
            std::vector<int32_t> qpos_oob = {180, -1};

            id<MTLBuffer> b_kpool = make_buf(dev, size_t(1u) * kNcIdxPageBytes);
            id<MTLBuffer> b_pt1   = upload_vec(dev, pt_1);
            id<MTLBuffer> b_wp64  = upload_vec(dev, wpos64);
            id<MTLBuffer> b_qp2   = upload_vec(dev, qpos_oob);
            id<MTLBuffer> b_kraw  = upload_vec(dev, k_raw);
            id<MTLBuffer> b_knw   = upload_vec(dev, kn_w);
            id<MTLBuffer> b_knb   = upload_vec(dev, kn_b);
            id<MTLBuffer> b_q2    = upload_vec(dev, q_idx);
            id<MTLBuffer> b_w2    = upload_vec(dev, w_idx);
            id<MTLBuffer> b_sc    = make_buf(dev, size_t(M_q) * max_kv_len * sizeof(float));
            id<MTLBuffer> b_tk1   = make_buf(dev, size_t(M_q) * topk * sizeof(int32_t));
            id<MTLBuffer> b_tk2   = make_buf(dev, size_t(M_q) * topk * sizeof(int32_t));
            id<MTLBuffer> b_st    = make_buf(dev, size_t(M_q) * 32u);
            id<MTLBuffer> b_hist  = make_buf(dev, size_t(M_q) * 2048u * sizeof(uint32_t));

            // Pre-fill scores with +1234.0f and topk with +777 so unwritten elements fail immediately
            std::fill_n(static_cast<float*>(b_sc.contents), size_t(M_q) * max_kv_len, 1234.0f);
            std::fill_n(static_cast<int32_t*>(b_tk1.contents), size_t(M_q) * topk, 777);
            std::fill_n(static_cast<int32_t*>(b_tk2.contents), size_t(M_q) * topk, 777);

            NcIndexerDesc iw{};
            iw.idx_k_pool = NcBufferSlice::from(b_kpool);
            iw.page_table = NcBufferSlice::from(b_pt1);
            iw.pos_table  = NcBufferSlice::from(b_wp64);
            iw.kv_plane_idx = 0; iw.num_kv_planes = 1; iw.max_pages = max_pg;
            iw.idx_format = NcIdxFormat::FP8_UE8M0;

            NcIndexerDesc is = iw;
            is.pos_table = NcBufferSlice::from(b_qp2);

            run_sync(queue, [&](id<MTLComputeCommandEncoder> enc) {
                kd.encode_indexer_k_write(enc, iw, NcBufferSlice::from(b_kraw),
                                          NcBufferSlice::from(b_knw), NcBufferSlice::from(b_knb), 64u);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                // 1-TG topk path
                kd.encode_indexer_score_topk(enc, is, NcBufferSlice::from(b_q2), NcBufferSlice::from(b_w2),
                                             NcBufferSlice::from(b_sc), NcBufferSlice::from(b_tk1),
                                             NcBufferSlice::from(b_st), NcBufferSlice::from(b_hist),
                                             M_q, max_kv_len, topk, kNcIdxNumHeads * kNcIdxHeadDim,
                                             kNcIdxNumHeads, kNcIdxWeightsScale, /*force_multi_tg=*/false);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                // Multi-TG topk path (tests nc_indexer_topk_init + hist + scan + collect with q_pos=-1!)
                kd.encode_indexer_score_topk(enc, is, NcBufferSlice::from(b_q2), NcBufferSlice::from(b_w2),
                                             NcBufferSlice::from(b_sc), NcBufferSlice::from(b_tk2),
                                             NcBufferSlice::from(b_st), NcBufferSlice::from(b_hist),
                                             M_q, max_kv_len, topk, kNcIdxNumHeads * kNcIdxHeadDim,
                                             kNcIdxNumHeads, kNcIdxWeightsScale, /*force_multi_tg=*/true);
            });

            const float* sc = static_cast<const float*>(b_sc.contents);
            const int32_t* tk1 = static_cast<const int32_t*>(b_tk1.contents);
            const int32_t* tk2 = static_cast<const int32_t*>(b_tk2.contents);

            bool p0_finite = true;
            for (uint32_t t = 0; t < 64u; ++t) {
                if (!std::isfinite(sc[t])) p0_finite = false;
            }
            bool oob_pages_neginf = true;
            for (uint32_t t = 64u; t < max_kv_len; ++t) {
                if (!(sc[t] == -std::numeric_limits<float>::infinity())) oob_pages_neginf = false;
            }
            bool neg_pos_all_neginf = true;
            for (uint32_t t = 0; t < max_kv_len; ++t) {
                if (!(sc[max_kv_len + t] == -std::numeric_limits<float>::infinity())) neg_pos_all_neginf = false;
            }
            bool tk1_neg_ok = true, tk2_neg_ok = true;
            for (uint32_t k = 0; k < topk; ++k) {
                if (tk1[topk + k] != -1) tk1_neg_ok = false;
                if (tk2[topk + k] != -1) tk2_neg_ok = false;
            }
            char det[160];
            std::snprintf(det, sizeof(det), "p0_fin=%d oob_neginf=%d neg_sc=%d tk1_neg=%d tk2_neg=%d",
                          int(p0_finite), int(oob_pages_neginf), int(neg_pos_all_neginf),
                          int(tk1_neg_ok), int(tk2_neg_ok));
            rep.check(p0_finite && oob_pages_neginf && neg_pos_all_neginf && tk1_neg_ok && tk2_neg_ok,
                      "P2-1 Indexer score (max_kv_len>max_pages*64) + 1TG/MultiTG topk (pos=-1)", det);
        }
    }
}

// ============================================================================
// SUITE 6: MTP & Pixtral 30L Vision Kernels
// ============================================================================

static void test_suite6_mtp_and_pixtral(
    id<MTLDevice> dev, id<MTLCommandQueue> queue, const NemoChonkKernelDispatcher& kd,
    std::mt19937& rng, TestReport& rep
) {
    std::printf("\n=== Suite 6: MTP & Pixtral 30L Vision ===\n");

    // 6.1 MTP Concat-RMSNorm + 0-ULP Fused RHT-128
    {
        const uint32_t M = 4, D = kNcHiddenSize;
        auto e_in = rand_bf16(rng, size_t(M) * D, -2.0f, 2.0f);
        auto h_in = rand_bf16(rng, size_t(M) * D, -2.0f, 2.0f);
        auto we = rand_bf16(rng, D, 0.5f, 1.5f), wh = rand_bf16(rng, D, 0.5f, 1.5f);
        const uint32_t seed = nemochonk_rht128_seed(kNemoChonkMtpBlockIdx, NemoChonkRhtSite::MtpLinearIn);
        id<MTLBuffer> be = upload_vec(dev, e_in), bh = upload_vec(dev, h_in);
        id<MTLBuffer> bwe = upload_vec(dev, we), bwh = upload_vec(dev, wh);
        id<MTLBuffer> bcat = make_buf(dev, size_t(M) * 2u * D * 2u);
        id<MTLBuffer> brht = make_buf(dev, size_t(M) * 2u * D * 2u);
        id<MTLBuffer> brht_ref = make_buf(dev, size_t(M) * 2u * D * 2u);
        run_sync(queue, [&](id<MTLComputeCommandEncoder> enc) {
            kd.encode_mtp_concat_norm(enc, NcBufferSlice::from(be), NcBufferSlice::from(bh),
                                      NcBufferSlice::from(bwe), NcBufferSlice::from(bwh),
                                      NcBufferSlice::from(bcat), NcBufferSlice::from(brht),
                                      M, D, kNcRmsNormEps, seed, true);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            kd.encode_rht128(enc, NcBufferSlice::from(bcat), NcBufferSlice::from(brht_ref), M, 2u * D, seed);
        });
        std::vector<float> ref(size_t(M) * 2u * D);
        for (uint32_t m = 0; m < M; ++m) {
            auto do_half = [&](const std::vector<bf16_t>& src, const std::vector<bf16_t>& w, size_t off) {
                double sq = 0.0;
                for (uint32_t d = 0; d < D; ++d) { const double v = bf16_to_float(src[size_t(m) * D + d]); sq += v * v; }
                const float inv = static_cast<float>(1.0 / std::sqrt(sq / D + kNcRmsNormEps));
                for (uint32_t d = 0; d < D; ++d) ref[off + d] = bf16_to_float(src[size_t(m) * D + d]) * inv * bf16_to_float(w[d]);
            };
            do_half(e_in, we, size_t(m) * 2u * D);
            do_half(h_in, wh, size_t(m) * 2u * D + D);
        }
        const auto ec = compare_bf16_vs_f32(static_cast<const bf16_t*>(bcat.contents), ref.data(), ref.size());
        const size_t rd = count_bf16_bit_diffs(static_cast<const bf16_t*>(brht.contents),
                                               static_cast<const bf16_t*>(brht_ref.contents), ref.size());
        rep.check(ec.max_abs < 0.02 && rd == 0, "nc_mtp_concat_norm+RHT (M=4, 6144)",
                  fmt_err(ec) + " rht_0ulp=" + std::to_string(rd));
    }

    // 6.2 Pixtral patch_im2col (112x112 -> [64, 588])
    {
        const uint32_t H = 112, W = 112, ps = 14, gh = H / ps, gw = W / ps;
        auto img = rand_bf16(rng, 3u * H * W, -1.0f, 1.0f);
        id<MTLBuffer> bimg = upload_vec(dev, img), bpat = make_buf(dev, size_t(gh * gw) * 588u * 2u);
        run_sync(queue, [&](id<MTLComputeCommandEncoder> enc) {
            kd.encode_pixtral_patch_im2col(enc, NcBufferSlice::from(bimg), NcBufferSlice::from(bpat), H, W, ps);
        });
        std::vector<bf16_t> ref(size_t(gh * gw) * 588u);
        for (uint32_t pr = 0; pr < gh; ++pr) for (uint32_t pc = 0; pc < gw; ++pc) {
            for (uint32_t ch = 0; ch < 3u; ++ch) for (uint32_t py = 0; py < ps; ++py) for (uint32_t px = 0; px < ps; ++px) {
                ref[size_t(pr * gw + pc) * 588u + ch * 196u + py * ps + px] = img[(ch * H + pr * ps + py) * W + pc * ps + px];
            }
        }
        const size_t diff = count_bf16_bit_diffs(static_cast<const bf16_t*>(bpat.contents), ref.data(), ref.size());
        rep.check(diff == 0, "nc_pixtral_patch_im2col (112x112 -> [64,588])", "bit_diffs=" + std::to_string(diff));
    }

    // 6.3 Pixtral 2D Interleaved-Complex RoPE (theta=10000) + Fused QKV stride=6144!
    {
        const uint32_t gh = 8, gw = 12, S = gh * gw, H = 16, hd = 128, Dv = H * hd;
        auto qkv = rand_bf16(rng, size_t(S) * 3u * Dv, -1.0f, 1.0f);
        id<MTLBuffer> bqkv = upload_vec(dev, qkv);
        id<MTLBuffer> bqo = make_buf(dev, size_t(H) * S * hd * 2u);
        id<MTLBuffer> bko = make_buf(dev, size_t(H) * S * hd * 2u);
        id<MTLBuffer> bvo = make_buf(dev, size_t(H) * S * hd * 2u);
        run_sync(queue, [&](id<MTLComputeCommandEncoder> enc) {
            kd.encode_pixtral_rope2d(enc,
                NcBufferSlice::from(bqkv, 0),
                NcBufferSlice::from(bqkv, size_t(Dv) * 2u),
                NcBufferSlice::from(bqkv, size_t(2u * Dv) * 2u),
                NcBufferSlice{}, NcBufferSlice{},
                NcBufferSlice::from(bqo), NcBufferSlice::from(bko), NcBufferSlice::from(bvo),
                S, gh, gw, H, hd, kNcVisRopeTheta, 3u * Dv);
        });
        std::vector<float> rq(size_t(H) * S * hd), rk(size_t(H) * S * hd), rv(size_t(H) * S * hd);
        for (uint32_t s = 0; s < S; ++s) {
            const double row = double(s / gw), col = double(s % gw);
            for (uint32_t h = 0; h < H; ++h) {
                for (uint32_t p = 0; p < hd / 2u; ++p) {
                    const double angle = (p < hd / 4u)
                        ? (row * std::pow(double(kNcVisRopeTheta), -double(4u * p) / double(hd)))
                        : (col * std::pow(double(kNcVisRopeTheta), -double(4u * (p - hd / 4u) + 2u) / double(hd)));
                    const double c = std::cos(angle), sn = std::sin(angle);
                    const size_t io = size_t(s) * (3u * Dv) + size_t(h) * hd + size_t(p) * 2u;
                    const size_t oo = (size_t(h) * S + s) * hd + size_t(p) * 2u;
                    const double q0 = bf16_to_float(qkv[io]), q1 = bf16_to_float(qkv[io + 1]);
                    const double k0 = bf16_to_float(qkv[io + Dv]), k1 = bf16_to_float(qkv[io + Dv + 1]);
                    rq[oo] = static_cast<float>(q0 * c - q1 * sn);
                    rq[oo + 1] = static_cast<float>(q0 * sn + q1 * c);
                    rk[oo] = static_cast<float>(k0 * c - k1 * sn);
                    rk[oo + 1] = static_cast<float>(k0 * sn + k1 * c);
                    rv[oo] = bf16_to_float(qkv[io + 2u * Dv]);
                    rv[oo + 1] = bf16_to_float(qkv[io + 2u * Dv + 1]);
                }
            }
        }
        const auto eq = compare_bf16_vs_f32(static_cast<const bf16_t*>(bqo.contents), rq.data(), rq.size());
        const auto ek = compare_bf16_vs_f32(static_cast<const bf16_t*>(bko.contents), rk.data(), rk.size());
        const auto ev = compare_bf16_vs_f32(static_cast<const bf16_t*>(bvo.contents), rv.data(), rv.size());
        rep.check(eq.max_abs < 0.015 && ek.max_abs < 0.015 && ev.max_abs == 0.0,
                  "nc_pixtral_rope2d (fused QKV stride=6144)", fmt_err(eq));
    }

    // 6.4 Pixtral Bidirectional MHA (multi-segment cu_seqlens={0, 48, 112}, 16 heads, d=128)
    {
        const std::vector<uint32_t> cu = {0u, 48u, 112u};
        const uint32_t total_S = 112, H = 16, hd = 128;
        auto q = rand_bf16(rng, size_t(H) * total_S * hd, -0.8f, 0.8f);
        auto k = rand_bf16(rng, size_t(H) * total_S * hd, -0.8f, 0.8f);
        auto v = rand_bf16(rng, size_t(H) * total_S * hd, -0.8f, 0.8f);
        id<MTLBuffer> bq = upload_vec(dev, q), bk = upload_vec(dev, k), bv = upload_vec(dev, v);
        id<MTLBuffer> bcu = upload_vec(dev, cu), bo = make_buf(dev, size_t(total_S) * H * hd * 2u);
        run_sync(queue, [&](id<MTLComputeCommandEncoder> enc) {
            kd.encode_pixtral_attn(enc, NcBufferSlice::from(bq), NcBufferSlice::from(bk), NcBufferSlice::from(bv),
                                   NcBufferSlice::from(bcu), NcBufferSlice::from(bo), total_S, 64u, 2u, H, hd, kNcVisAttnScale);
        });
        std::vector<float> ref(size_t(total_S) * H * hd, 0.0f);
        for (size_t seg = 0; seg < 2; ++seg) {
            const uint32_t s0 = cu[seg], s1 = cu[seg + 1], slen = s1 - s0;
            for (uint32_t h = 0; h < H; ++h) {
                for (uint32_t qi = 0; qi < slen; ++qi) {
                    std::vector<double> sc(slen);
                    double mx = -1e300;
                    for (uint32_t ki = 0; ki < slen; ++ki) {
                        double dot = 0.0;
                        for (uint32_t d = 0; d < hd; ++d) {
                            dot += double(bf16_to_float(q[(size_t(h) * total_S + s0 + qi) * hd + d])) *
                                   double(bf16_to_float(k[(size_t(h) * total_S + s0 + ki) * hd + d]));
                        }
                        sc[ki] = dot * double(kNcVisAttnScale);
                        if (sc[ki] > mx) mx = sc[ki];
                    }
                    double se = 0.0;
                    for (uint32_t ki = 0; ki < slen; ++ki) { sc[ki] = std::exp(sc[ki] - mx); se += sc[ki]; }
                    for (uint32_t d = 0; d < hd; ++d) {
                        double acc = 0.0;
                        for (uint32_t ki = 0; ki < slen; ++ki) {
                            acc += sc[ki] * double(bf16_to_float(v[(size_t(h) * total_S + s0 + ki) * hd + d]));
                        }
                        ref[size_t(s0 + qi) * (H * hd) + size_t(h) * hd + d] = static_cast<float>(acc / se);
                    }
                }
            }
        }
        const auto ea = compare_bf16_vs_f32(static_cast<const bf16_t*>(bo.contents), ref.data(), ref.size());
        rep.check(ea.cosine > 0.9999 && ea.max_abs < 0.015, "nc_pixtral_attn (cu_seqlens={0,48,112})", fmt_err(ea));
    }

    // 6.5 Pixtral SwiGLU (fused W13 stride=12288), PatchMerger Gather (channel-major F.unfold [D,2,2]), GELU-tanh
    {
        const uint32_t S = 32, dim = kNcVisIntermSize;
        auto w13 = rand_bf16(rng, size_t(S) * 2u * dim, -2.0f, 2.0f);
        id<MTLBuffer> bw13 = upload_vec(dev, w13), bo = make_buf(dev, size_t(S) * dim * 2u);
        run_sync(queue, [&](id<MTLComputeCommandEncoder> enc) {
            kd.encode_pixtral_swiglu(enc, NcBufferSlice::from(bw13, 0),
                                     NcBufferSlice::from(bw13, size_t(dim) * 2u),
                                     NcBufferSlice::from(bo), S, dim, 2u * dim);
        });
        std::vector<float> ref(size_t(S) * dim);
        for (uint32_t s = 0; s < S; ++s) for (uint32_t d = 0; d < dim; ++d) {
            ref[size_t(s) * dim + d] = cpu_silu(bf16_to_float(w13[size_t(s) * 2u * dim + d])) *
                                       bf16_to_float(w13[size_t(s) * 2u * dim + dim + d]);
        }
        const auto e = compare_bf16_vs_f32(static_cast<const bf16_t*>(bo.contents), ref.data(), ref.size());
        rep.check(e.max_abs < 0.03 && e.cosine > 0.99999, "nc_pixtral_swiglu (fused W13 stride=12288)", fmt_err(e));
    }
    {
        const uint32_t gh = 8, gw = 12, D = kNcVisHiddenSize;
        auto feats = rand_bf16(rng, size_t(gh * gw) * D, -1.0f, 1.0f);
        id<MTLBuffer> bf = upload_vec(dev, feats), bm = make_buf(dev, size_t((gh / 2) * (gw / 2)) * D * 4u * 2u);
        run_sync(queue, [&](id<MTLComputeCommandEncoder> enc) {
            kd.encode_pixtral_patch_merger_gather(enc, NcBufferSlice::from(bf), NcBufferSlice::from(bm), gh, gw, D, 2u);
        });
        std::vector<bf16_t> ref(size_t((gh / 2) * (gw / 2)) * D * 4u);
        const uint32_t mgw = gw / 2u;
        for (uint32_t mr = 0; mr < gh / 2u; ++mr) for (uint32_t mc = 0; mc < mgw; ++mc) {
            const size_t mi = size_t(mr) * mgw + mc;
            for (uint32_t d = 0; d < D; ++d) {
                for (uint32_t dr = 0; dr < 2u; ++dr) for (uint32_t dc = 0; dc < 2u; ++dc) {
                    const size_t tok = size_t(mr * 2u + dr) * gw + (mc * 2u + dc);
                    ref[(mi * D + d) * 4u + dr * 2u + dc] = feats[tok * D + d];
                }
            }
        }
        const size_t diff = count_bf16_bit_diffs(static_cast<const bf16_t*>(bm.contents), ref.data(), ref.size());
        rep.check(diff == 0, "nc_pixtral_patch_merger_gather (channel-major [D,4])", "bit_diffs=" + std::to_string(diff));
    }
    {
        const uint32_t S = 64, D = kNcHiddenSize;
        auto x = rand_bf16(rng, size_t(S) * D, -4.0f, 4.0f);
        id<MTLBuffer> bx = upload_vec(dev, x), by = make_buf(dev, size_t(S) * D * 2u);
        run_sync(queue, [&](id<MTLComputeCommandEncoder> enc) {
            kd.encode_pixtral_gelu_tanh(enc, NcBufferSlice::from(bx), NcBufferSlice::from(by), S, D);
        });
        std::vector<float> ref(size_t(S) * D);
        for (size_t i = 0; i < ref.size(); ++i) ref[i] = cpu_gelu_tanh(bf16_to_float(x[i]));
        const auto e = compare_bf16_vs_f32(static_cast<const bf16_t*>(by.contents), ref.data(), ref.size());
        rep.check(e.max_abs < 0.03 && e.cosine > 0.99999, "nc_pixtral_gelu_tanh (S=64, D=3072)", fmt_err(e));
    }
}

// ============================================================================
// SECTION 7: M5 Max Microbenchmarks (Real Mistral 5 Nano Production Shapes!)
// ============================================================================

static void run_m5max_microbenchmarks(
    id<MTLDevice> dev, id<MTLCommandQueue> queue, const NemoChonkKernelDispatcher& kd, std::mt19937& rng
) {
    std::printf("\n=== Section 7: Apple M5 Max Microbenchmarks (Mistral 5 Nano Shapes) ===\n");
    std::printf("  %-52s %10s %12s\n", "Kernel / Shape", "Median us", "Eff BW GB/s");
    std::printf("  %s\n", std::string(78, '-').c_str());

    auto print_row = [](const std::string& name, double us, double bytes) {
        const double gbps = (bytes > 0.0 && us > 0.0) ? (bytes / (us * 1e-6) / 1e9) : 0.0;
        std::printf("  %-52s %10.2f %12.1f\n", name.c_str(), us, gbps);
        std::fflush(stdout);
    };

    // 7.1 MXFP4_G32 w1 + 87%-Sparse MXFP4_G32_T w2 (512 experts pool, 10 active, 768 <-> 4096)
    {
        const uint32_t E = 64; // 64 experts = 216 MiB (overflows M5 Max L2 completely -> realistic DRAM!)
        const uint32_t top_k = 10, K = 768, N = 4096;
        const size_t w1q_b = size_t(E) * N * (K / 2u), w1s_b = size_t(E) * N * (K / 32u);
        const size_t w2q_b = size_t(E) * N * (K / 2u), w2s_b = size_t(E) * (N / 32u) * K;
        id<MTLBuffer> bw1q = make_buf(dev, w1q_b), bw1s = make_buf(dev, w1s_b);
        id<MTLBuffer> bw2q = make_buf(dev, w2q_b), bw2s = make_buf(dev, w2s_b);
        // Fill scales with valid E8M0=123 (2^-4) and nibbles with pseudo-random bytes
        std::memset(bw1s.contents, 123, w1s_b);
        std::memset(bw2s.contents, 123, w2s_b);
        // Populate W1 nibbles so ~13.15% neurons are > 0 (exact 86.85% sparsity!)
        uint8_t* p1 = static_cast<uint8_t*>(bw1q.contents);
        uint8_t* p2 = static_cast<uint8_t*>(bw2q.contents);
        for (size_t i = 0; i < w1q_b; ++i) p1[i] = static_cast<uint8_t>((i * 73u + 19u) & 0xFFu);
        for (size_t i = 0; i < w2q_b; ++i) p2[i] = static_cast<uint8_t>((i * 41u + 7u) & 0xFFu);

        // Pre-fill active_idx/val with exact 539 active neurons (~86.85% zeros!)
        const uint32_t target_nnz = 539u;
        for (uint32_t M : {1u, 4u}) {
            auto x = rand_bf16(rng, size_t(M) * K, -0.5f, 0.5f);
            std::vector<int32_t> tids(size_t(M) * top_k);
            std::vector<float> twts(size_t(M) * top_k, 0.316f);
            for (size_t i = 0; i < tids.size(); ++i) tids[i] = static_cast<int32_t>((i * 7u + 3u) % E);

            // Calibrate exact ~13.15% positive rows in W1 by setting rows 0..538 positive nibbles (0x22) and rest negative (0xAA)
            for (uint32_t e = 0; e < E; ++e) {
                uint8_t* er = p1 + size_t(e) * N * (K / 2u);
                std::memset(er, 0x22, size_t(target_nnz) * (K / 2u));
                std::memset(er + size_t(target_nnz) * (K / 2u), 0xAA, size_t(N - target_nnz) * (K / 2u));
            }
            std::fill(x.begin(), x.end(), float_to_bf16_rne(0.25f));

            id<MTLBuffer> bx = upload_vec(dev, x), btids = upload_vec(dev, tids), btwts = upload_vec(dev, twts);
            id<MTLBuffer> by = make_buf(dev, size_t(M) * K * 2u);
            id<MTLBuffer> bidx = make_buf(dev, size_t(M) * top_k * N * 4u);
            id<MTLBuffer> bval = make_buf(dev, size_t(M) * top_k * N * 4u);
            id<MTLBuffer> bnnz = make_buf(dev, size_t(M) * top_k * 4u);
            id<MTLBuffer> bpart = make_buf(dev, size_t(M) * top_k * K * 4u);

            NcMxfp4MoeDesc md{};
            md.latent_in = NcBufferSlice::from(bx);
            md.w1_q = NcBufferSlice::from(bw1q); md.w1_s = NcBufferSlice::from(bw1s);
            md.w2_q = NcBufferSlice::from(bw2q); md.w2_s = NcBufferSlice::from(bw2s);
            md.topk_ids = NcBufferSlice::from(btids); md.topk_weights = NcBufferSlice::from(btwts);
            md.latent_out = NcBufferSlice::from(by);
            md.nz_idx = NcBufferSlice::from(bidx); md.nz_val = NcBufferSlice::from(bval);
            md.nnz_buf = NcBufferSlice::from(bnnz);
            md.M = M; md.num_experts = E; md.top_k = top_k; md.latent_dim = K; md.expert_hidden = N;

            // Use tiny dummy router logits [M, 512] to zero nnz_buf on GPU inside batched CB (zero CPU sync!)
            std::vector<float> dummy_lg(size_t(M) * E, -10.0f);
            for (uint32_t m = 0; m < M; ++m) {
                for (uint32_t k = 0; k < top_k; ++k) {
                    dummy_lg[size_t(m) * E + static_cast<size_t>(tids[m * top_k + k])] = 10.0f - 0.1f * float(k);
                }
            }
            id<MTLBuffer> b_dlg = upload_vec(dev, dummy_lg);
            id<MTLBuffer> b_drb = make_buf(dev, size_t(E) * 4u);

            const double w1_bytes = double(M * top_k) * double(N * (K / 2u) + N * (K / 32u));
            const double w2_sp_bytes = double(M * top_k) * double(target_nnz * (K / 2u) + (N / 32u) * K);

            // 2-stage 60-TG sparse (batched 4 dispatches/CB with GPU-side nnz zeroing -> true boosted clock!)
            md.decode_partials = NcBufferSlice::from(bpart);
            double us_2s = bench_gpu_us(queue, 12, 30, 4, [&](id<MTLComputeCommandEncoder> enc) {
                kd.encode_moe_router_topk_from_logits(enc, NcBufferSlice::from(b_dlg), NcBufferSlice::from(b_drb),
                                                      NcBufferSlice::from(btids), NcBufferSlice::from(btwts),
                                                      NcBufferSlice::from(bnnz), M, E, top_k, kNcMoeRoutedScale);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                kd.encode_mxfp4_moe(enc, md);
            });
            print_row("MXFP4 MoE router+w1+sp_w2 (M=" + std::to_string(M) + ", 86.8%sp, 2-stg)", us_2s, w1_bytes + w2_sp_bytes);

            // 0-scratch single-kernel sparse
            md.decode_partials = NcBufferSlice{};
            double us_0s = bench_gpu_us(queue, 12, 30, 4, [&](id<MTLComputeCommandEncoder> enc) {
                kd.encode_moe_router_topk_from_logits(enc, NcBufferSlice::from(b_dlg), NcBufferSlice::from(b_drb),
                                                      NcBufferSlice::from(btids), NcBufferSlice::from(btwts),
                                                      NcBufferSlice::from(bnnz), M, E, top_k, kNcMoeRoutedScale);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                kd.encode_mxfp4_moe(enc, md);
            });
            print_row("MXFP4 MoE router+w1+sp_w2 (M=" + std::to_string(M) + ", 86.8%sp, 0-scr)", us_0s, w1_bytes + w2_sp_bytes);
        }
    }

    // 7.2 RHT128_LM5_G128 wqkv_gate [18432, 3072] (M=1 & M=4)
    {
        const uint32_t N = kNcGdpWqkvGateDim, K = kNcHiddenSize;
        const size_t ng = K / kRhtLm5GroupSize;
        const size_t qb = size_t(N) * ng * kRhtLm5GroupBytes;
        const size_t sb = size_t(N) * ng * 2u;
        MockTensor mw{};
        mw.entry.dtype = DType::RHT128_LM5_G128; mw.entry.shape = {N, K};
        const size_t sb_off = align_up(qb, 256u);
        mw.buf = make_buf(dev, sb_off + sb);
        mw.tensor.entry = &mw.entry; mw.tensor.mtl_buffer_raw = (__bridge void*)mw.buf;
        mw.tensor.data_offset = 0; mw.tensor.sb_offset = sb_off;
        for (uint32_t M : {1u, 4u}) {
            id<MTLBuffer> bx = make_buf(dev, size_t(M) * K * 2u);
            id<MTLBuffer> by = make_buf(dev, size_t(M) * N * 2u);
            NcLinearDesc ld{}; ld.x = NcBufferSlice::from(bx); ld.weight = &mw.tensor; ld.y = NcBufferSlice::from(by); ld.M = M;
            double us = bench_gpu_us(queue, 10, 30, 4, [&](id<MTLComputeCommandEncoder> enc) { kd.encode_linear(enc, ld); });
            print_row("RHT128_LM5_G128 wqkv_gate [18432,3072] (M=" + std::to_string(M) + ")", us, double(qb + sb));
        }
    }

    // 7.3 AFFINE6_G64_T_INLINE DenseFFN w2 [3072, 12288] (72.1% sparsity -> 3428 active!)
    {
        const uint32_t N = kNcHiddenSize, K = kNcDenseHiddenDim, nnz = 3428u;
        const size_t total_b = size_t(K) * (N / 256u) * kAffine6TInlineTileBytes;
        MockTensor mw{};
        mw.entry.dtype = DType::AFFINE6_G64_T_INLINE; mw.entry.shape = {N, K};
        mw.buf = make_buf(dev, total_b);
        mw.tensor.entry = &mw.entry; mw.tensor.mtl_buffer_raw = (__bridge void*)mw.buf;
        std::vector<uint32_t> aidx(nnz);
        for (uint32_t i = 0; i < nnz; ++i) aidx[i] = (i * 3u) % K;
        std::vector<float> aval(nnz, 1.0f);
        std::vector<uint32_t> nnzv = {nnz};
        id<MTLBuffer> bidx = upload_vec(dev, aidx), bval = upload_vec(dev, aval), bnnz = upload_vec(dev, nnzv);
        id<MTLBuffer> by = make_buf(dev, size_t(N) * 2u);
        NcSparseA6InlineDesc sd{};
        sd.active_idx = NcBufferSlice::from(bidx); sd.active_val = NcBufferSlice::from(bval);
        sd.nnz_buf = NcBufferSlice::from(bnnz); sd.weight = &mw.tensor; sd.y = NcBufferSlice::from(by); sd.M = 1;
        double us = bench_gpu_us(queue, 10, 30, 4, [&](id<MTLComputeCommandEncoder> enc) { kd.encode_linear_a6_inline_sparse(enc, sd); });
        const double sp_bytes = double(nnz) * double(N / 256u) * double(kAffine6TInlineTileBytes);
        print_row("AFFINE6_G64_T_INLINE DenseFFN w2 (M=1, 72.1%sp)", us, sp_bytes);
    }

    // 7.4 AFFINE6_G64 lm_head [262144, 3072] (M=1): FP32 logits AND Fused Argmax!
    {
        const uint32_t N = kNcVocabSize, K = kNcHiddenSize;
        const size_t ng = K / kGroupSize;
        const size_t qb = size_t(N) * ng * kAffine6GroupBytes;
        const size_t sb = size_t(N) * ng * sizeof(AffineScaleBias);
        MockTensor mw{};
        mw.entry.dtype = DType::AFFINE6_G64; mw.entry.shape = {N, K};
        const size_t sb_off = align_up(qb, 256u);
        mw.buf = make_buf(dev, sb_off + sb);
        mw.tensor.entry = &mw.entry; mw.tensor.mtl_buffer_raw = (__bridge void*)mw.buf;
        mw.tensor.data_offset = 0; mw.tensor.sb_offset = sb_off;

        id<MTLBuffer> bx = make_buf(dev, size_t(K) * 2u);
        id<MTLBuffer> blog = make_buf(dev, size_t(N) * 4u);
        id<MTLBuffer> bpart = make_buf(dev, size_t((N + 63u) / 64u) * 8u);
        id<MTLBuffer> bid = make_buf(dev, 16u), bval = make_buf(dev, 16u);
        NcLinearDesc ld{}; ld.x = NcBufferSlice::from(bx); ld.weight = &mw.tensor; ld.y = NcBufferSlice::from(blog);
        ld.M = 1; ld.out_is_f32 = true;
        double us_lg = bench_gpu_us(queue, 5, 15, 1, [&](id<MTLComputeCommandEncoder> enc) { kd.encode_linear(enc, ld); });
        print_row("AFFINE6_G64 lm_head [262144,3072] -> FP32 (M=1)", us_lg, double(qb + sb + N * 4u));

        double us_am = bench_gpu_us(queue, 5, 15, 1, [&](id<MTLComputeCommandEncoder> enc) {
            kd.encode_lm_head_a6_argmax_m1(enc, NcBufferSlice::from(bx), mw.tensor,
                                           NcBufferSlice::from(bpart), NcBufferSlice::from(bid), NcBufferSlice::from(bval));
        });
        print_row("AFFINE6_G64 lm_head [262144,3072] FUSED ARGMAX", us_am, double(qb + sb));
    }

    // 7.5 GDP Full Decode (conv1d_silu + decode_step + gated_rmsnorm, M=1)
    {
        id<MTLBuffer> bwq = make_buf(dev, kNcGdpWqkvGateDim * 2u);
        id<MTLBuffer> bdb = make_buf(dev, kNcGdpDecayBetaDim * 2u);
        id<MTLBuffer> bcw = make_buf(dev, kNcGdpConvDim * 4u * 2u);
        id<MTLBuffer> bal = make_buf(dev, kNcGdpNumHeads * 4u);
        id<MTLBuffer> bdt = make_buf(dev, kNcGdpNumHeads * 4u);
        id<MTLBuffer> bon = make_buf(dev, kNcGdpOutDim * 2u);
        id<MTLBuffer> bcs = make_buf(dev, kNcGdpConvStateBytes);
        id<MTLBuffer> bst = make_buf(dev, kNcGdpStateBytes);
        id<MTLBuffer> bca = make_buf(dev, kNcGdpConvDim * 2u);
        id<MTLBuffer> bos = make_buf(dev, kNcGdpOutDim * 2u);
        id<MTLBuffer> by  = make_buf(dev, kNcGdpOutDim * 2u);
        NcGdpDesc gd{};
        gd.wqkv_gate = NcBufferSlice::from(bwq); gd.decay_beta = NcBufferSlice::from(bdb);
        gd.conv_w = NcBufferSlice::from(bcw); gd.a_log = NcBufferSlice::from(bal);
        gd.dt_bias = NcBufferSlice::from(bdt); gd.o_norm_w = NcBufferSlice::from(bon);
        gd.conv_in = NcBufferSlice::from(bcs); gd.conv_out = NcBufferSlice::from(bcs);
        gd.s_in = NcBufferSlice::from(bst); gd.s_out = NcBufferSlice::from(bst);
        gd.conv_act_scratch = NcBufferSlice::from(bca); gd.o_scratch = NcBufferSlice::from(bos);
        gd.out_y = NcBufferSlice::from(by); gd.M_per_slot = 1; gd.num_slots = 1;

        double us_step = bench_gpu_us(queue, 10, 30, 8, [&](id<MTLComputeCommandEncoder> enc) { kd.encode_gdp_decode_step(enc, gd); });
        print_row("GDP decode_step only (24h, 64x128 FP32, M=1)", us_step, double(2u * kNcGdpStateBytes));

        double us_full = bench_gpu_us(queue, 10, 30, 4, [&](id<MTLComputeCommandEncoder> enc) { kd.encode_gdp(enc, gd); });
        print_row("GDP full decode (conv1d+step+gated_norm, M=1)", us_full, double(2u * kNcGdpStateBytes + 2u * kNcGdpConvStateBytes + kNcGdpConvDim * 8u));
    }

    // 7.6 DSA Decode at 1K (dense), 32K (indexer + sparse top-2048), 262K (indexer + sparse top-2048) in Q8_0 & TrellisKv4b!
    {
        auto tlut = nc_build_trellis_lut_fp16();
        id<MTLBuffer> b_tlut = upload_vec(dev, tlut);
        id<MTLBuffer> b_q = make_buf(dev, kNcDsaOutDim * 2u);
        id<MTLBuffer> b_qi = make_buf(dev, kNcIdxNumHeads * kNcIdxHeadDim * 2u);
        id<MTLBuffer> b_wi = make_buf(dev, kNcIdxNumHeads * 2u);
        id<MTLBuffer> b_out = make_buf(dev, kNcDsaOutDim * 2u);
        id<MTLBuffer> b_po = make_buf(dev, nc_dsa_splitkv_partial_o_bytes(1, 32));
        id<MTLBuffer> b_pml = make_buf(dev, nc_dsa_splitkv_partial_ml_bytes(1, 32));
        id<MTLBuffer> b_tk = make_buf(dev, kNcDsaTopK * 4u);
        for (uint32_t k = 0; k < kNcDsaTopK; ++k) static_cast<int32_t*>(b_tk.contents)[k] = static_cast<int32_t>(k * 11u);
        id<MTLBuffer> b_st = make_buf(dev, 64u);
        id<MTLBuffer> b_hist = make_buf(dev, 2048u * 4u);

        for (uint32_t ctx_len : {1024u, 32768u, 262144u}) {
            const uint32_t np = (ctx_len + kNcKvPageTokens - 1u) / kNcKvPageTokens;
            std::vector<int32_t> pt(np);
            std::iota(pt.begin(), pt.end(), 0);
            std::vector<int32_t> pos = {static_cast<int32_t>(ctx_len - 1u)};
            id<MTLBuffer> b_pt = upload_vec(dev, pt), b_pos = upload_vec(dev, pos);
            const bool sparse = (ctx_len > kNcDsaTopK);
            const std::string clbl = (ctx_len == 1024u) ? "1K" : ((ctx_len == 32768u) ? "32K" : "262K");

            if (sparse) {
                id<MTLBuffer> b_ik = make_buf(dev, size_t(np) * kNcIdxPageBytes);
                id<MTLBuffer> b_sc = make_buf(dev, size_t(ctx_len) * 4u);
                NcIndexerDesc ix{};
                ix.idx_k_pool = NcBufferSlice::from(b_ik); ix.page_table = NcBufferSlice::from(b_pt);
                ix.pos_table = NcBufferSlice::from(b_pos); ix.kv_plane_idx = 0; ix.num_kv_planes = 1;
                ix.max_pages = np; ix.idx_format = NcIdxFormat::Q8_0;
                double us_ix = bench_gpu_us(queue, 5, 20, 2, [&](id<MTLComputeCommandEncoder> enc) {
                    kd.encode_indexer_score_topk(enc, ix, NcBufferSlice::from(b_qi), NcBufferSlice::from(b_wi),
                                                 NcBufferSlice::from(b_sc), NcBufferSlice::from(b_tk),
                                                 NcBufferSlice::from(b_st), NcBufferSlice::from(b_hist),
                                                 1, ctx_len, kNcDsaTopK);
                });
                print_row("DSA Indexer score+radix top2048 (" + clbl + ", Q8_0)", us_ix, double(ctx_len) * 132.0);
            }

            for (NcKvFormat fmt : {NcKvFormat::Q8_0_G64, NcKvFormat::TrellisKv4b}) {
                const std::string fn = (fmt == NcKvFormat::Q8_0_G64) ? "Q8_0" : "Trellis4b";
                id<MTLBuffer> b_kv = make_buf(dev, size_t(np) * nc_kv_page_bytes(1, fmt));
                NcDsaAttnDesc ad{};
                ad.kv.kv_pool = NcBufferSlice::from(b_kv); ad.kv.page_table = NcBufferSlice::from(b_pt);
                ad.kv.trellis_lut = NcBufferSlice::from(b_tlut); ad.kv.kv_plane_idx = 0; ad.kv.num_kv_planes = 1;
                ad.kv.max_pages = np; ad.kv.kv_format = fmt;
                ad.q_in = NcBufferSlice::from(b_q); ad.attn_out = NcBufferSlice::from(b_out);
                ad.pos_table = NcBufferSlice::from(b_pos); ad.topk_indices = NcBufferSlice::from(b_tk);
                ad.partial_o = NcBufferSlice::from(b_po); ad.partial_ml = NcBufferSlice::from(b_pml);
                ad.M = 1; ad.kv_len = ctx_len; ad.topk = kNcDsaTopK; ad.topk_stride = kNcDsaTopK;
                ad.use_sparse = sparse; ad.force_splitkv = true;

                const double vec_bytes = (fmt == NcKvFormat::Q8_0_G64) ? 528.0 : 264.0;
                const double read_toks = sparse ? double(kNcDsaTopK) : double(ctx_len);
                double us_a = bench_gpu_us(queue, 8, 25, 4, [&](id<MTLComputeCommandEncoder> enc) {
                    kd.encode_dsa_attn(enc, ad);
                });
                print_row("DSA MQA " + fn + " (" + clbl + (sparse ? " sparse 2K)" : " dense)"), us_a, read_toks * vec_bytes);
            }
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        try {
            const std::filesystem::path metallib_path = (argc > 1) ? std::filesystem::path(argv[1]) : std::filesystem::path{};
            MetalContext ctx(metallib_path);
            const auto& info = ctx.device_info();
            std::printf("HeavyMetal Engine 8 (NemoChonk-Nano-95B-A7B) Metal 4.1 Kernel Suite\n");
            std::printf("Device: %s | macOS %s | Metal 4: %s | Metallib: %s\n",
                        info.name.c_str(), info.macos_version.c_str(),
                        info.supports_metal4 ? "YES" : "NO", info.metallib_source.c_str());

            NemoChonkKernelDispatcher kd(ctx);
            id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx.mtl_device_raw();
            id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)ctx.mtl_queue_raw();

            std::mt19937 rng(0x4E432026u);
            TestReport rep{};

            test_suite1_wide_norms_rht(dev, queue, kd, rng, rep);
            test_suite2_dense_linears_and_argmax(dev, queue, kd, rng, rep);
            test_suite3_mxfp4_moe(dev, queue, kd, rng, rep);
            test_suite4_gdp(dev, queue, kd, rng, rep);
            test_suite5_dsa_and_indexer(dev, queue, kd, rng, rep);
            test_suite6_mtp_and_pixtral(dev, queue, kd, rng, rep);

            std::printf("\n============================================================\n");
            std::printf("TOTAL: %d PASSED, %d FAILED\n", rep.passed, rep.failed);
            std::printf("============================================================\n");
            std::fflush(stdout);

            if (rep.failed == 0) {
                run_m5max_microbenchmarks(dev, queue, kd, rng);
            }
            return (rep.failed == 0) ? 0 : 1;
        } catch (const std::exception& ex) {
            std::fprintf(stderr, "FATAL EXCEPTION: %s\n", ex.what());
            return 2;
        }
    }
}
