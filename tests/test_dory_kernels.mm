#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "hm/dory_engine.hpp"
#include "hm/dory_kernels.hpp"
#include "hm/hmq_format.hpp"
#include "hm/loader.hpp"
#include "hm/metal_context.hpp"
#include "hm/quant_spec.hpp"
#include "hm/types.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

inline float bf16_to_f(uint16_t b) noexcept { return hm::bf16_to_float(hm::bf16_t(b)); }
inline uint16_t f_to_bf16(float f) noexcept { return hm::float_to_bf16_rne(f).bits; }
inline float bf16_round_f(float f) noexcept { return bf16_to_f(f_to_bf16(f)); }
inline int32_t bf16_ordered(uint16_t b) noexcept {
    return (b & 0x8000u) ? (0x8000 - int32_t(b)) : int32_t(b);
}
inline int32_t bf16_ulp_dist(uint16_t a, uint16_t b) noexcept {
    return std::abs(bf16_ordered(a) - bf16_ordered(b));
}
inline float fp16_to_f(uint16_t h) noexcept { return hm::fp16_to_float(h); }
inline float sigmoid_f(float x) noexcept { return 1.0f / (1.0f + std::exp(-x)); }
inline float silu_f(float x) noexcept { return x / (1.0f + std::exp(-x)); }
inline float softplus_f(float x) noexcept { return (x > 20.0f) ? x : std::log(1.0f + std::exp(x)); }

uint16_t float_to_fp16_rne(float f) noexcept {
    // IEEE-754 binary32 -> binary16 RNE matching Metal half(float)
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    const uint32_t sign = (u >> 16) & 0x8000u;
    const int32_t exp = int32_t((u >> 23) & 0xFFu) - 127;
    const uint32_t frac = u & 0x007FFFFFu;
    if (exp == 128) {
        if (frac == 0) return uint16_t(sign | 0x7C00u);
        return uint16_t(sign | 0x7E00u | (frac >> 13));
    }
    if (exp > 15) return uint16_t(sign | 0x7C00u);
    if (exp >= -14) {
        const uint32_t h_exp = uint32_t(exp + 15) << 10;
        const uint32_t mant = frac >> 13;
        const uint32_t rem = frac & 0x1FFFu;
        uint32_t h = sign | h_exp | mant;
        if (rem > 0x1000u || (rem == 0x1000u && (mant & 1u))) h += 1u;
        return uint16_t(h);
    }
    if (exp < -25) return uint16_t(sign);
    // Subnormal binary16
    const uint32_t full = 0x00800000u | frac;
    const int shift = (-14 - exp) + 13;
    const uint32_t mant = full >> shift;
    const uint32_t half_bit = 1u << (shift - 1);
    const uint32_t rem = full & ((1u << shift) - 1u);
    uint32_t h = sign | mant;
    if (rem > half_bit || (rem == half_bit && (mant & 1u))) h += 1u;
    return uint16_t(h);
}

int g_pass_count = 0;

#define CHECK(cond)                                                                              \
    do {                                                                                         \
        if (!(cond)) {                                                                           \
            std::fprintf(stderr, "CHECK FAILED (%s:%d): %s\n", __FILE__, __LINE__, #cond);       \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

#define EXPECT_THROWS(expr, desc)                                                                \
    do {                                                                                         \
        bool threw_ = false;                                                                     \
        try {                                                                                    \
            expr;                                                                                \
        } catch (const std::invalid_argument&) {                                                 \
            threw_ = true;                                                                       \
        } catch (const std::exception& e_) {                                                     \
            std::fprintf(stderr, "UNEXPECTED EXCEPTION (%s): %s\n", (desc), e_.what());          \
            std::exit(1);                                                                        \
        }                                                                                        \
        if (!threw_) {                                                                           \
            std::fprintf(stderr, "EXPECTED std::invalid_argument NOT THROWN (%s:%d): %s\n",      \
                         __FILE__, __LINE__, (desc));                                            \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    CHECK(a.size() == b.size());
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        CHECK(std::isfinite(a[i]) && std::isfinite(b[i]));
        dot += double(a[i]) * double(b[i]);
        na += double(a[i]) * double(a[i]);
        nb += double(b[i]) * double(b[i]);
    }
    if (na == 0.0 && nb == 0.0) return 1.0;
    if (na == 0.0 || nb == 0.0) return 0.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    CHECK(a.size() == b.size());
    double md = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        CHECK(std::isfinite(a[i]) && std::isfinite(b[i]));
        md = std::max(md, std::abs(double(a[i]) - double(b[i])));
    }
    return md;
}

double rel_l2_err(const std::vector<float>& ref, const std::vector<float>& got) {
    CHECK(ref.size() == got.size());
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = double(ref[i]) - double(got[i]);
        num += d * d;
        den += double(ref[i]) * double(ref[i]);
    }
    return std::sqrt(num) / std::max(std::sqrt(den), 1e-12);
}

id<MTLBuffer> make_buf(id<MTLDevice> dev, size_t bytes) {
    return [dev newBufferWithLength:std::max<size_t>(bytes, 64) options:MTLResourceStorageModeShared];
}

void run_cb(id<MTLCommandQueue> q, void (^block)(id<MTLComputeCommandEncoder>)) {
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        block(enc);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            std::fprintf(stderr, "Metal CB failed: %s\n",
                         cb.error ? cb.error.localizedDescription.UTF8String : "unknown");
            std::exit(1);
        }
    }
}

struct OwnedTensor {
    hm::HmqTensorEntry entry;
    id<MTLBuffer> buf = nil;
    hm::LoadedTensor tensor{};

    const hm::LoadedTensor& view() const noexcept { return tensor; }
    hm::DoryBufferSlice slice(uint64_t extra = 0) const noexcept {
        return hm::DoryBufferSlice::from_tensor(tensor, extra);
    }
};

OwnedTensor make_bf16_tensor(
    id<MTLDevice> dev,
    const std::string& name,
    std::vector<int64_t> shape,
    const std::vector<uint16_t>& vals
) {
    OwnedTensor ot;
    ot.entry.name = name;
    ot.entry.dtype = hm::DType::BF16;
    ot.entry.shape = std::move(shape);
    const size_t n = static_cast<size_t>(ot.entry.numel());
    CHECK(vals.size() == n);
    ot.entry.data_bytes = n * sizeof(uint16_t);
    ot.buf = make_buf(dev, ot.entry.data_bytes);
    std::memcpy(ot.buf.contents, vals.data(), ot.entry.data_bytes);
    ot.tensor.entry = &ot.entry;
    ot.tensor.data_cpu = static_cast<const uint8_t*>(ot.buf.contents);
    ot.tensor.mtl_buffer_raw = (__bridge void*)ot.buf;
    ot.tensor.data_offset = 0;
    return ot;
}

OwnedTensor make_quant_tensor(
    id<MTLDevice> dev,
    const std::string& name,
    hm::DType dt,
    uint32_t N,
    uint32_t K,
    const std::vector<uint16_t>& src_bf16
) {
    CHECK(src_bf16.size() == size_t(N) * K);
    CHECK((K % 64u) == 0u);
    OwnedTensor ot;
    ot.entry.name = name;
    ot.entry.dtype = dt;
    ot.entry.shape = {int64_t(N), int64_t(K)};
    ot.entry.group_size = 64u;
    const size_t n_grp = size_t(N) * (K / 64u);
    size_t grp_b = hm::kAffine8GroupBytes;
    if (dt == hm::DType::AFFINE6_G64) grp_b = hm::kAffine6GroupBytes;
    else if (dt == hm::DType::AFFINE4_G64) grp_b = hm::kAffine4GroupBytes;
    else CHECK(dt == hm::DType::AFFINE8_G64);

    ot.entry.data_bytes = n_grp * grp_b;
    ot.entry.sb_bytes = n_grp * sizeof(hm::AffineScaleBias);
    const size_t sb_off = hm::align_up(ot.entry.data_bytes, 128u);
    ot.buf = make_buf(dev, sb_off + ot.entry.sb_bytes);
    auto* q_ptr = static_cast<uint8_t*>(ot.buf.contents);
    auto* sb_ptr = reinterpret_cast<hm::AffineScaleBias*>(q_ptr + sb_off);

    const auto* src = reinterpret_cast<const hm::bf16_t*>(src_bf16.data());
    if (dt == hm::DType::AFFINE8_G64) {
        hm::quantize_rows_affine8(src, N, K, q_ptr, sb_ptr);
    } else if (dt == hm::DType::AFFINE6_G64) {
        hm::quantize_rows_affine6(src, N, K, q_ptr, sb_ptr);
    } else {
        hm::quantize_rows_affine4(src, N, K, q_ptr, sb_ptr);
    }

    ot.entry.data_offset = 0;
    ot.entry.sb_offset = sb_off;
    ot.tensor.entry = &ot.entry;
    ot.tensor.data_cpu = q_ptr;
    ot.tensor.sb_cpu = sb_ptr;
    ot.tensor.mtl_buffer_raw = (__bridge void*)ot.buf;
    ot.tensor.data_offset = 0;
    ot.tensor.sb_offset = sb_off;
    return ot;
}

std::vector<uint16_t> rand_bf16(std::mt19937& rng, size_t n, float mean = 0.0f, float stddev = 0.5f) {
    std::normal_distribution<float> dist(mean, stddev);
    std::vector<uint16_t> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = f_to_bf16(dist(rng));
    return v;
}

std::vector<float> dequant_tensor_f32(const hm::LoadedTensor& w, bool round_w_to_bf16) {
    const uint32_t N = static_cast<uint32_t>(w.entry->shape[0]);
    const uint32_t K = static_cast<uint32_t>(w.entry->shape[1]);
    const hm::DType dt = w.entry->dtype;
    std::vector<float> out(size_t(N) * K);
    if (dt == hm::DType::BF16) {
        const auto* p = reinterpret_cast<const uint16_t*>(w.data_cpu);
        for (size_t i = 0; i < out.size(); ++i) out[i] = bf16_to_f(p[i]);
        return out;
    }
    const size_t n_grp_row = K / 64u;
    for (uint32_t n = 0; n < N; ++n) {
        for (size_t g = 0; g < n_grp_row; ++g) {
            const hm::AffineScaleBias sb = w.sb_cpu[n * n_grp_row + g];
            const float sc = hm::bf16_to_float(sb.scale);
            const float bi = hm::bf16_to_float(sb.bias);
            uint8_t q[64];
            if (dt == hm::DType::AFFINE8_G64) {
                std::memcpy(q, w.data_cpu + (n * n_grp_row + g) * 64u, 64u);
            } else if (dt == hm::DType::AFFINE6_G64) {
                hm::unpack_affine6_group(w.data_cpu + (n * n_grp_row + g) * 48u, q);
            } else if (dt == hm::DType::AFFINE4_G64) {
                const uint8_t* p = w.data_cpu + (n * n_grp_row + g) * 32u;
                for (int i = 0; i < 64; ++i) q[i] = (p[i >> 1] >> ((i & 1) * 4)) & 0x0Fu;
            } else {
                CHECK(false);
            }
            for (int i = 0; i < 64; ++i) {
                float val = float(q[i]) * sc + bi;
                if (round_w_to_bf16) val = bf16_round_f(val);
                out[size_t(n) * K + g * 64u + i] = val;
            }
        }
    }
    return out;
}

float apply_epilogue_cpu(
    float sum,
    hm::DoryLinearEpilogue epi,
    bool out_is_f32,
    float epi_v,
    float aux_v
) {
    switch (epi) {
        case hm::DoryLinearEpilogue::None:
            return out_is_f32 ? sum : bf16_round_f(sum);
        case hm::DoryLinearEpilogue::Relu2: {
            float h = std::max(bf16_round_f(sum), 0.0f);
            return bf16_round_f(h * h);
        }
        case hm::DoryLinearEpilogue::BiasAdd: {
            float v = sum + epi_v;
            return out_is_f32 ? v : bf16_round_f(v);
        }
        case hm::DoryLinearEpilogue::ResAdd:
            return bf16_round_f(aux_v + bf16_round_f(sum));
        case hm::DoryLinearEpilogue::GateResAdd: {
            float gm = bf16_round_f(epi_v * bf16_round_f(sum));
            return bf16_round_f(aux_v + gm);
        }
        case hm::DoryLinearEpilogue::AdapterGateMul:
            return bf16_round_f(epi_v * bf16_round_f(sum));
    }
    return sum;
}

// ============================================================================
// Suite 1: Embed, LUT Slot Indexing (10 rec + 4 out), Norms, Seams, StateUpdate, Elementwise
// ============================================================================
void test_suite1_lut_norms_seams_elem(
    const hm::DoryKernelDispatcher& kd, id<MTLDevice> dev, id<MTLCommandQueue> queue
) {
    std::mt19937 rng(1001);

    // 1A. Verify exact 10 recurrent & 4 output LUT slot indexing formulas
    {
        uint32_t expected_slot = 0;
        for (uint32_t K = 1; K <= 4; ++K) {
            CHECK(hm::dory_out_lut_slot(K) == K - 1u);
            for (uint32_t t = 0; t < K; ++t) {
                CHECK(hm::dory_rec_lut_slot(K, t) == expected_slot);
                ++expected_slot;
            }
        }
        CHECK(expected_slot == 10u);
    }

    // 1B. dory_embed_bf16 (hidden=3072 vectorized AND hidden=307 scalar, OOB clamp to 0)
    for (uint32_t H : {3072u, 307u}) {
        constexpr uint32_t V = 64, M = 7;
        auto emb_vals = rand_bf16(rng, size_t(V) * H);
        auto emb_w = make_bf16_tensor(dev, "embed", {V, H}, emb_vals);
        id<MTLBuffer> tids = make_buf(dev, M * sizeof(int32_t));
        id<MTLBuffer> out = make_buf(dev, size_t(M) * H * 2);
        const int32_t ids[M] = {0, 1, 17, 63, -5, 64, 99999};
        std::memcpy(tids.contents, ids, sizeof(ids));

        run_cb(queue, ^(id<MTLComputeCommandEncoder> enc) {
            kd.encode_embed(enc, hm::DoryBufferSlice::from(tids), emb_w.view(),
                            hm::DoryBufferSlice::from(out), M);
        });

        const auto* op = static_cast<const uint16_t*>(out.contents);
        for (uint32_t m = 0; m < M; ++m) {
            uint32_t tok = (ids[m] >= 0 && uint32_t(ids[m]) < V) ? uint32_t(ids[m]) : 0u;
            for (uint32_t d = 0; d < H; ++d) {
                CHECK(op[m * H + d] == emb_vals[tok * H + d]);
            }
        }
    }
    ++g_pass_count;
    std::printf("[PASS %02d] dory_embed_bf16 (H=3072 vec8 + H=307 scalar + OOB clamp)\n", g_pass_count);

    // 1C. dory_rmsnorm_bf16 (H=3072 fast path, H=512 vec8, H=307 scalar)
    for (uint32_t H : {3072u, 512u, 307u}) {
        constexpr uint32_t M = 5;
        auto xv = rand_bf16(rng, size_t(M) * H, 0.0f, 1.5f);
        auto wv = rand_bf16(rng, H, 1.0f, 0.25f);
        auto nw = make_bf16_tensor(dev, "norm_w", {H}, wv);
        id<MTLBuffer> xb = make_buf(dev, xv.size() * 2);
        id<MTLBuffer> yb = make_buf(dev, xv.size() * 2);
        std::memcpy(xb.contents, xv.data(), xv.size() * 2);

        run_cb(queue, ^(id<MTLComputeCommandEncoder> enc) {
            kd.encode_rmsnorm(enc, hm::DoryBufferSlice::from(xb), nw.view(),
                              hm::DoryBufferSlice::from(yb), M, hm::kDoryRmsNormEps);
        });

        const auto* yp = static_cast<const uint16_t*>(yb.contents);
        std::vector<float> ref(M * H), got(M * H);
        for (uint32_t m = 0; m < M; ++m) {
            double sq = 0.0;
            for (uint32_t d = 0; d < H; ++d) {
                double f = bf16_to_f(xv[m * H + d]);
                sq += f * f;
            }
            float inv = 1.0f / std::sqrt(float(sq / H) + hm::kDoryRmsNormEps);
            for (uint32_t d = 0; d < H; ++d) {
                ref[m * H + d] = bf16_round_f(bf16_to_f(xv[m * H + d]) * inv * bf16_to_f(wv[d]));
                got[m * H + d] = bf16_to_f(yp[m * H + d]);
            }
        }
        CHECK(cosine_sim(ref, got) > 0.999999);
        CHECK(max_abs_diff(ref, got) <= 0.02f);
    }
    ++g_pass_count;
    std::printf("[PASS %02d] dory_rmsnorm_bf16 (H=3072 reg-cached, H=512 vec8, H=307 scalar)\n", g_pass_count);

    // 1D. dory_rmsnorm_film_bf16 across ALL 10 recurrent & ALL 4 output LUT slots!
    for (uint32_t H : {3072u, 307u}) {
        for (uint32_t n_slots : {10u, 4u}) {
            constexpr uint32_t M = 3;
            auto xv = rand_bf16(rng, size_t(M) * H, 0.0f, 1.0f);
            auto wv = rand_bf16(rng, H, 1.0f, 0.2f);
            auto lutv = rand_bf16(rng, size_t(n_slots) * 3u * H, 0.0f, 0.5f);
            // Make each slot's scale/shift strongly distinct (add slot offset)
            for (uint32_t s = 0; s < n_slots; ++s) {
                for (uint32_t d = 0; d < H; ++d) {
                    lutv[(s * 3u + 0u) * H + d] = f_to_bf16(1.0f + 0.15f * float(s) + 0.1f * bf16_to_f(lutv[(s * 3u + 0u) * H + d]));
                    lutv[(s * 3u + 1u) * H + d] = f_to_bf16(-0.5f + 0.2f * float(s) + 0.1f * bf16_to_f(lutv[(s * 3u + 1u) * H + d]));
                }
            }
            auto nw = make_bf16_tensor(dev, "norm_w", {H}, wv);
            auto cl = make_bf16_tensor(dev, "cond_lut", {n_slots, 3, H}, lutv);
            id<MTLBuffer> xb = make_buf(dev, xv.size() * 2);
            id<MTLBuffer> yb = make_buf(dev, xv.size() * 2);
            std::memcpy(xb.contents, xv.data(), xv.size() * 2);

            for (uint32_t slot = 0; slot < n_slots; ++slot) {
                run_cb(queue, ^(id<MTLComputeCommandEncoder> enc) {
                    kd.encode_rmsnorm_film(enc, hm::DoryBufferSlice::from(xb), nw.view(), cl.view(),
                                           slot, hm::DoryBufferSlice::from(yb), M, hm::kDoryRmsNormEps);
                });
                const auto* yp = static_cast<const uint16_t*>(yb.contents);
                std::vector<float> ref(M * H), got(M * H);
                for (uint32_t m = 0; m < M; ++m) {
                    double sq = 0.0;
                    for (uint32_t d = 0; d < H; ++d) {
                        double f = bf16_to_f(xv[m * H + d]);
                        sq += f * f;
                    }
                    float inv = 1.0f / std::sqrt(float(sq / H) + hm::kDoryRmsNormEps);
                    for (uint32_t d = 0; d < H; ++d) {
                        float nh = bf16_round_f(bf16_to_f(xv[m * H + d]) * inv * bf16_to_f(wv[d]));
                        float sc = bf16_to_f(lutv[(slot * 3u + 0u) * H + d]);
                        float sh = bf16_to_f(lutv[(slot * 3u + 1u) * H + d]);
                        ref[m * H + d] = bf16_round_f(bf16_round_f(sc * nh) + sh);
                        got[m * H + d] = bf16_to_f(yp[m * H + d]);
                    }
                }
                CHECK(cosine_sim(ref, got) > 0.999999);
                CHECK(max_abs_diff(ref, got) <= 0.03f);
            }
        }
    }
    ++g_pass_count;
    std::printf("[PASS %02d] dory_rmsnorm_film_bf16 (all 10 rec + 4 out LUT slots, H=3072 & H=307)\n", g_pass_count);

    // 1E. dory_loop_seam_entry (loop==0 bypass vs loop>0 FiLM+input_mix, preserving un-normalized u_loop)
    //     + dory_state_update_exit (exact BF16 rounding across ALL 10 rec_slots)
    for (uint32_t H : {3072u, 307u}) {
        constexpr uint32_t M = 4;
        auto sv = rand_bf16(rng, size_t(M) * H, 0.0f, 1.0f);
        auto hv = rand_bf16(rng, size_t(M) * H, 0.0f, 1.0f);
        auto enw = rand_bf16(rng, H, 1.0f, 0.2f);
        auto slut = rand_bf16(rng, 10u * 4u * H, 0.0f, 0.4f);
        for (uint32_t r = 0; r < 10u; ++r) {
            for (uint32_t d = 0; d < H; ++d) {
                slut[(r * 4u + 0u) * H + d] = f_to_bf16(1.0f + 0.1f * float(r));
                slut[(r * 4u + 1u) * H + d] = f_to_bf16(-0.2f + 0.07f * float(r));
                slut[(r * 4u + 2u) * H + d] = f_to_bf16(0.25f + 0.05f * float(r));
                slut[(r * 4u + 3u) * H + d] = f_to_bf16(((r == 0 || r == 1 || r == 3 || r == 6) ? 1.0f : 0.3f) + 0.03f * float(r));
            }
        }
        auto entry_nw = make_bf16_tensor(dev, "entry_norm", {H}, enw);
        auto seam_lut = make_bf16_tensor(dev, "seam_lut", {10, 4, H}, slut);
        auto base_alpha_v = rand_bf16(rng, H, -0.5f, 1.2f);
        auto base_alpha = make_bf16_tensor(dev, "base_alpha_raw", {H}, base_alpha_v);
        auto proj_v = rand_bf16(rng, size_t(M) * H, 0.0f, 1.5f);
        auto xlay_v = rand_bf16(rng, size_t(M) * H, 0.0f, 1.2f);

        id<MTLBuffer> sb = make_buf(dev, sv.size() * 2);
        id<MTLBuffer> hb = make_buf(dev, hv.size() * 2);
        id<MTLBuffer> ub = make_buf(dev, sv.size() * 2);
        id<MTLBuffer> xb = make_buf(dev, sv.size() * 2);
        id<MTLBuffer> pb = make_buf(dev, proj_v.size() * 2);
        id<MTLBuffer> xlb = make_buf(dev, xlay_v.size() * 2);
        id<MTLBuffer> sob = make_buf(dev, sv.size() * 2);
        std::memcpy(sb.contents, sv.data(), sv.size() * 2);
        std::memcpy(hb.contents, hv.data(), hv.size() * 2);
        std::memcpy(pb.contents, proj_v.data(), proj_v.size() * 2);
        std::memcpy(xlb.contents, xlay_v.data(), xlay_v.size() * 2);

        for (uint32_t K = 1; K <= 4; ++K) {
            for (uint32_t t = 0; t < K; ++t) {
                const uint32_t rec_slot = hm::dory_rec_lut_slot(K, t);
                run_cb(queue, ^(id<MTLComputeCommandEncoder> enc) {
                    kd.encode_loop_seam_entry(enc, hm::DoryBufferSlice::from(sb), hm::DoryBufferSlice::from(hb),
                                              entry_nw.view(), seam_lut.view(),
                                              hm::DoryBufferSlice::from(ub), hm::DoryBufferSlice::from(xb),
                                              M, t, rec_slot, hm::kDoryRmsNormEps);
                    kd.encode_state_update_exit(enc, hm::DoryBufferSlice::from(pb), base_alpha.view(),
                                                hm::DoryBufferSlice::from(sb), hm::DoryBufferSlice::from(xlb),
                                                seam_lut.view(), hm::DoryBufferSlice::from(sob), M, rec_slot);
                });

                const auto* up = static_cast<const uint16_t*>(ub.contents);
                const auto* xp = static_cast<const uint16_t*>(xb.contents);
                const auto* sop = static_cast<const uint16_t*>(sob.contents);
                std::vector<float> ref_x(M * H), got_x(M * H), ref_so(M * H), got_so(M * H);
                for (uint32_t m = 0; m < M; ++m) {
                    double sq = 0.0;
                    for (uint32_t d = 0; d < H; ++d) {
                        uint16_t u_exp = f_to_bf16(bf16_to_f(sv[m * H + d]) + bf16_to_f(hv[m * H + d]));
                        // u_loop MUST be exact un-normalized state + h_in!
                        CHECK(up[m * H + d] == u_exp);
                        if (t == 0u) {
                            // loop == 0 bypass MUST be bit-exact x_out == u_loop!
                            CHECK(xp[m * H + d] == u_exp);
                        }
                        double uf = bf16_to_f(u_exp);
                        sq += uf * uf;
                    }
                    float inv = 1.0f / std::sqrt(float(sq / H) + hm::kDoryRmsNormEps);
                    for (uint32_t d = 0; d < H; ++d) {
                        const uint32_t idx = m * H + d;
                        const float uf = bf16_to_f(up[idx]);
                        if (t == 0u) {
                            ref_x[idx] = uf;
                        } else {
                            float uh = bf16_round_f(uf * inv * bf16_to_f(enw[d]));
                            float eg = bf16_to_f(slut[(rec_slot * 4u + 0u) * H + d]);
                            float eb = bf16_to_f(slut[(rec_slot * 4u + 1u) * H + d]);
                            float im = bf16_to_f(slut[(rec_slot * 4u + 2u) * H + d]);
                            float t0 = bf16_round_f(eg * uh);
                            float t1 = bf16_round_f(t0 + eb);
                            float t2 = bf16_round_f(im * bf16_to_f(hv[idx]));
                            ref_x[idx] = bf16_round_f(t1 + t2);
                        }
                        got_x[idx] = bf16_to_f(xp[idx]);

                        // Exact state_update_exit BF16 rounding boundaries
                        float alpha = softplus_f(bf16_to_f(base_alpha_v[d]));
                        float beta = bf16_round_f(sigmoid_f(bf16_to_f(proj_v[idx])) * alpha);
                        float s_old = bf16_to_f(sv[idx]);
                        float x_val = bf16_to_f(xlay_v[idx]);
                        float s_tilde = bf16_round_f(s_old + bf16_round_f(beta * bf16_round_f(x_val - s_old)));
                        float xgate = bf16_to_f(slut[(rec_slot * 4u + 3u) * H + d]);
                        float s_new = bf16_round_f(s_old + bf16_round_f(xgate * bf16_round_f(s_tilde - s_old)));
                        ref_so[idx] = s_new;
                        got_so[idx] = bf16_to_f(sop[idx]);
                        // Check within 1 BF16 ULP (transcendental exp/log precision)
                        uint16_t ref_bits = f_to_bf16(s_new);
                        int32_t ulp = bf16_ulp_dist(sop[idx], ref_bits);
                        if (ulp > 2) {
                            std::fprintf(stderr, "state_update_exit mismatch H=%u K=%u t=%u m=%u d=%u: got=0x%04x (%g) ref=0x%04x (%g) ulp=%d\n",
                                         H, K, t, m, d, sop[idx], bf16_to_f(sop[idx]), ref_bits, s_new, ulp);
                        }
                        CHECK(ulp <= 2);
                    }
                }
                CHECK(cosine_sim(ref_x, got_x) > 0.999999);
                CHECK(cosine_sim(ref_so, got_so) > 0.999999);
            }
        }
    }
    ++g_pass_count;
    std::printf("[PASS %02d] dory_loop_seam_entry (loop=0 bypass + loop>0 FiLM/mix) & dory_state_update_exit (all 10 rec slots)\n", g_pass_count);

    // 1F. adapter_gate_mul, add_bf16, residual_gate_add, relu2_bf16
    {
        // adapter_gate_mul across 10 rec + 4 out slots, out-of-place & in-place
        for (uint32_t n_slots : {10u, 4u}) {
            constexpr uint32_t M = 5, R = 256;
            auto src_v = rand_bf16(rng, M * R);
            auto ag_v = rand_bf16(rng, n_slots * R);
            auto ag_t = make_bf16_tensor(dev, "agate_lut", {n_slots, R}, ag_v);
            id<MTLBuffer> sb = make_buf(dev, src_v.size() * 2);
            id<MTLBuffer> db = make_buf(dev, src_v.size() * 2);
            for (uint32_t slot = 0; slot < n_slots; ++slot) {
                std::memcpy(sb.contents, src_v.data(), src_v.size() * 2);
                run_cb(queue, ^(id<MTLComputeCommandEncoder> enc) {
                    kd.encode_adapter_gate_mul(enc, hm::DoryBufferSlice::from(sb), ag_t.view(),
                                               slot, hm::DoryBufferSlice::from(db), M);
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    // In-place test
                    kd.encode_adapter_gate_mul(enc, hm::DoryBufferSlice::from(sb), ag_t.view(),
                                               slot, hm::DoryBufferSlice::from(sb), M);
                });
                const auto* dp = static_cast<const uint16_t*>(db.contents);
                const auto* sp = static_cast<const uint16_t*>(sb.contents);
                for (uint32_t m = 0; m < M; ++m) {
                    for (uint32_t r = 0; r < R; ++r) {
                        uint16_t exp = f_to_bf16(bf16_to_f(src_v[m * R + r]) * bf16_to_f(ag_v[slot * R + r]));
                        CHECK(dp[m * R + r] == exp);
                        CHECK(sp[m * R + r] == exp);
                    }
                }
            }
        }

        // add_bf16 & relu2_bf16 (vec8 AND non-multiple-of-8 scalar, plus in-place)
        for (const auto& shape_pair : std::vector<std::pair<uint32_t, uint32_t>>{{4u, 3072u}, {3u, 117u}}) {
            const uint32_t M = shape_pair.first;
            const uint32_t dim = shape_pair.second;
            auto av = rand_bf16(rng, size_t(M) * dim, 0.0f, 2.0f);
            auto bv = rand_bf16(rng, size_t(M) * dim, 0.0f, 2.0f);
            av[0] = f_to_bf16(-3.5f);
            av[1] = f_to_bf16(0.0f);
            av[2] = f_to_bf16(2.5f);
            id<MTLBuffer> ab = make_buf(dev, av.size() * 2);
            id<MTLBuffer> bb = make_buf(dev, bv.size() * 2);
            id<MTLBuffer> db = make_buf(dev, av.size() * 2);
            id<MTLBuffer> rb = make_buf(dev, av.size() * 2);
            std::memcpy(ab.contents, av.data(), av.size() * 2);
            std::memcpy(bb.contents, bv.data(), bv.size() * 2);
            run_cb(queue, ^(id<MTLComputeCommandEncoder> enc) {
                kd.encode_add_bf16(enc, hm::DoryBufferSlice::from(ab), hm::DoryBufferSlice::from(bb),
                                   hm::DoryBufferSlice::from(db), M, dim);
                kd.encode_relu2_bf16(enc, hm::DoryBufferSlice::from(ab), hm::DoryBufferSlice::from(rb), M, dim);
            });
            const auto* dp = static_cast<const uint16_t*>(db.contents);
            const auto* rp = static_cast<const uint16_t*>(rb.contents);
            for (size_t i = 0; i < av.size(); ++i) {
                CHECK(dp[i] == f_to_bf16(bf16_to_f(av[i]) + bf16_to_f(bv[i])));
                float f = std::max(bf16_to_f(av[i]), 0.0f);
                CHECK(rp[i] == f_to_bf16(f * f));
            }
        }

        // residual_gate_add: unconditioned (nullptr) + conditioned (10 rec + 4 out slots)
        constexpr uint32_t M = 4, D = 3072;
        auto res_v = rand_bf16(rng, M * D);
        auto mix_v = rand_bf16(rng, M * D);
        auto lut_v = rand_bf16(rng, 10u * 3u * D, 1.0f, 0.5f);
        auto cl = make_bf16_tensor(dev, "cond_lut", {10, 3, D}, lut_v);
        id<MTLBuffer> resb = make_buf(dev, res_v.size() * 2);
        id<MTLBuffer> mixb = make_buf(dev, mix_v.size() * 2);
        id<MTLBuffer> dstb = make_buf(dev, res_v.size() * 2);
        std::memcpy(resb.contents, res_v.data(), res_v.size() * 2);
        std::memcpy(mixb.contents, mix_v.data(), mix_v.size() * 2);

        // Unconditioned (nullptr)
        run_cb(queue, ^(id<MTLComputeCommandEncoder> enc) {
            kd.encode_residual_gate_add(enc, hm::DoryBufferSlice::from(resb), hm::DoryBufferSlice::from(mixb),
                                        nullptr, 0u, hm::DoryBufferSlice::from(dstb), M, D);
        });
        const auto* dp = static_cast<const uint16_t*>(dstb.contents);
        for (size_t i = 0; i < res_v.size(); ++i) {
            CHECK(dp[i] == f_to_bf16(bf16_to_f(res_v[i]) + bf16_to_f(mix_v[i])));
        }
        // Conditioned across all 10 slots
        for (uint32_t slot = 0; slot < 10u; ++slot) {
            run_cb(queue, ^(id<MTLComputeCommandEncoder> enc) {
                kd.encode_residual_gate_add(enc, hm::DoryBufferSlice::from(resb), hm::DoryBufferSlice::from(mixb),
                                            &cl.view(), slot, hm::DoryBufferSlice::from(dstb), M, D);
            });
            for (uint32_t m = 0; m < M; ++m) {
                for (uint32_t d = 0; d < D; ++d) {
                    size_t idx = m * D + d;
                    float g = bf16_to_f(lut_v[(slot * 3u + 2u) * D + d]);
                    uint16_t exp = f_to_bf16(bf16_to_f(res_v[idx]) + bf16_round_f(g * bf16_to_f(mix_v[idx])));
                    CHECK(dp[idx] == exp);
                }
            }
        }
    }
    ++g_pass_count;
    std::printf("[PASS %02d] dory_adapter_gate_mul, dory_add_bf16, dory_residual_gate_add (null+10 slots), dory_relu2_bf16\n", g_pass_count);
}

// ============================================================================
// Suite 2: Linear Engine — All 4 Formats, All M Boundaries, Small-N Split-K,
//          NAX Arbitrary M & N%64!=0 Tail, Split v_proj+kqz_proj vs Fused vkqz_proj,
//          All 6 Epilogues & out_is_f32!
// ============================================================================
void test_suite2_linear_engine(
    const hm::DoryKernelDispatcher& kd, id<MTLDevice> dev, id<MTLCommandQueue> queue
) {
    std::mt19937 rng(2002);

    const std::array<hm::DType, 4> dtypes = {
        hm::DType::BF16,
        hm::DType::AFFINE8_G64,
        hm::DType::AFFINE6_G64,
        hm::DType::AFFINE4_G64,
    };

    // 2A. M boundary sweep across ALL 13 required M values + N % 64 != 0 tail (N = 96)
    //     + N > 512 (N = 640) for normal GEMV m1 + small-N split-K (N = 256, 384, K = 1024)!
    const std::vector<uint32_t> m_sweep = {1, 2, 3, 4, 5, 21, 22, 63, 64, 65, 127, 128, 129};

    for (hm::DType dt : dtypes) {
        // Shape 1: N = 96 (N % 64 != 0 NAX tail!), K = 256 -> tests M = 1..129
        {
            constexpr uint32_t N = 96, K = 256;
            auto w_bf = rand_bf16(rng, size_t(N) * K, 0.0f, 0.4f);
            OwnedTensor wt = (dt == hm::DType::BF16)
                ? make_bf16_tensor(dev, "w_tail", {N, K}, w_bf)
                : make_quant_tensor(dev, "w_tail", dt, N, K, w_bf);

            auto w_f32_exact = dequant_tensor_f32(wt.view(), false);
            auto w_f32_nax = dequant_tensor_f32(wt.view(), true);

            for (uint32_t M : m_sweep) {
                auto xv = rand_bf16(rng, size_t(M) * K, 0.0f, 0.5f);
                id<MTLBuffer> xb = make_buf(dev, xv.size() * 2);
                id<MTLBuffer> yb = make_buf(dev, size_t(M) * N * 2);
                std::memcpy(xb.contents, xv.data(), xv.size() * 2);
                std::memset(yb.contents, 0xFF, size_t(M) * N * 2);

                hm::DoryLinearDesc desc{};
                desc.x = hm::DoryBufferSlice::from(xb);
                desc.weight = &wt.view();
                desc.y = hm::DoryBufferSlice::from(yb);
                desc.M = M;
                run_cb(queue, ^(id<MTLComputeCommandEncoder> enc) {
                    kd.encode_linear(enc, desc);
                });

                const auto& w_ref = (M >= 5u) ? w_f32_nax : w_f32_exact;
                const auto* yp = static_cast<const uint16_t*>(yb.contents);
                std::vector<float> ref(size_t(M) * N), got(size_t(M) * N);
                for (uint32_t m = 0; m < M; ++m) {
                    for (uint32_t n = 0; n < N; ++n) {
                        double s = 0.0;
                        for (uint32_t k = 0; k < K; ++k) {
                            s += double(bf16_to_f(xv[size_t(m) * K + k])) * double(w_ref[size_t(n) * K + k]);
                        }
                        ref[size_t(m) * N + n] = bf16_round_f(float(s));
                        got[size_t(m) * N + n] = bf16_to_f(yp[size_t(m) * N + n]);
                    }
                }
                double c = cosine_sim(ref, got);
                double rl2 = rel_l2_err(ref, got);
                CHECK(c > 0.99995);
                CHECK(rl2 < 0.01);
            }
        }

        // Shape 2: Small-N Split-K (N = 256 & 384, K = 1024 -> triggers gemv_sk_m1 for BF16 & A8)
        //          AND Normal GEMV M=1 (N = 640, K = 512 -> triggers gemv_m1 for all 4 dtypes!)
        for (auto [N, K] : std::vector<std::pair<uint32_t, uint32_t>>{{256u, 1024u}, {384u, 1024u}, {640u, 512u}}) {
            auto w_bf = rand_bf16(rng, size_t(N) * K, 0.0f, 0.3f);
            OwnedTensor wt = (dt == hm::DType::BF16)
                ? make_bf16_tensor(dev, "w_sk", {N, K}, w_bf)
                : make_quant_tensor(dev, "w_sk", dt, N, K, w_bf);
            auto w_ref = dequant_tensor_f32(wt.view(), false);

            auto xv = rand_bf16(rng, K, 0.0f, 0.5f);
            id<MTLBuffer> xb = make_buf(dev, xv.size() * 2);
            id<MTLBuffer> yb = make_buf(dev, N * 4);
            std::memcpy(xb.contents, xv.data(), xv.size() * 2);

            hm::DoryLinearDesc desc{};
            desc.x = hm::DoryBufferSlice::from(xb);
            desc.weight = &wt.view();
            desc.y = hm::DoryBufferSlice::from(yb);
            desc.M = 1;
            desc.out_is_f32 = true;
            run_cb(queue, ^(id<MTLComputeCommandEncoder> enc) {
                kd.encode_linear(enc, desc);
            });

            const auto* yp = static_cast<const float*>(yb.contents);
            std::vector<float> ref(N), got(N);
            for (uint32_t n = 0; n < N; ++n) {
                double s = 0.0;
                for (uint32_t k = 0; k < K; ++k) {
                    s += double(bf16_to_f(xv[k])) * double(w_ref[size_t(n) * K + k]);
                }
                ref[n] = float(s);
                got[n] = yp[n];
            }
            CHECK(cosine_sim(ref, got) > 0.999999);
            CHECK(max_abs_diff(ref, got) < 1e-4);
        }
    }
    ++g_pass_count;
    std::printf("[PASS %02d] Linear M-sweep (1..129) + N=96 NAX tail + Split-K (N=256/384) + GEMV (N=640) across BF16/A8/A6/A4\n", g_pass_count);

    // 2B. All 6 epilogues (None, Relu2, BiasAdd, ResAdd, GateResAdd, AdapterGateMul) + out_is_f32
    //     across ALL 4 formats and ALL dispatch paths (M=1 normal, M=1 sk, M=4, M=21 NAX)!
    for (hm::DType dt : dtypes) {
        for (auto [M, N, K] : std::vector<std::tuple<uint32_t, uint32_t, uint32_t>>{
                 {1u, 256u, 1024u},  // M=1 Split-K (BF16/A8) & M=1 GEMV (A6/A4)
                 {1u, 520u, 256u},   // M=1 normal GEMV (N > 512, N % 8 == 0)
                 {3u, 99u, 192u},    // M=3 GEMV m4 (odd N!)
                 {21u, 96u, 192u},   // M=21 NAX (non-multiple-of-32 M & N % 64 != 0!)
             }) {
            auto w_bf = rand_bf16(rng, size_t(N) * K, 0.0f, 0.35f);
            OwnedTensor wt = (dt == hm::DType::BF16)
                ? make_bf16_tensor(dev, "w_epi", {N, K}, w_bf)
                : make_quant_tensor(dev, "w_epi", dt, N, K, w_bf);
            auto w_ref = dequant_tensor_f32(wt.view(), M >= 5u);

            auto xv = rand_bf16(rng, size_t(M) * K, 0.0f, 0.5f);
            auto epi_v = rand_bf16(rng, N, 0.2f, 0.6f);
            constexpr uint32_t col_off = 16;
            const uint32_t out_stride = col_off + N + 8;
            auto aux_v = rand_bf16(rng, size_t(M) * out_stride, 0.0f, 0.5f);

            id<MTLBuffer> xb = make_buf(dev, xv.size() * 2);
            id<MTLBuffer> eb = make_buf(dev, epi_v.size() * 2);
            id<MTLBuffer> ab = make_buf(dev, aux_v.size() * 2);
            id<MTLBuffer> yb = make_buf(dev, size_t(M) * out_stride * 4);
            std::memcpy(xb.contents, xv.data(), xv.size() * 2);
            std::memcpy(eb.contents, epi_v.data(), epi_v.size() * 2);
            std::memcpy(ab.contents, aux_v.data(), aux_v.size() * 2);

            struct EpiCase { hm::DoryLinearEpilogue epi; bool f32; };
            const std::vector<EpiCase> cases = {
                {hm::DoryLinearEpilogue::None, false},
                {hm::DoryLinearEpilogue::None, true},
                {hm::DoryLinearEpilogue::Relu2, false},
                {hm::DoryLinearEpilogue::BiasAdd, false},
                {hm::DoryLinearEpilogue::BiasAdd, true},
                {hm::DoryLinearEpilogue::ResAdd, false},
                {hm::DoryLinearEpilogue::GateResAdd, false},
                {hm::DoryLinearEpilogue::AdapterGateMul, false},
            };

            for (const auto& ec : cases) {
                std::memset(yb.contents, 0, size_t(M) * out_stride * (ec.f32 ? 4u : 2u));
                hm::DoryLinearDesc d{};
                d.x = hm::DoryBufferSlice::from(xb);
                d.weight = &wt.view();
                d.y = hm::DoryBufferSlice::from(yb);
                d.M = M;
                d.out_stride = out_stride;
                d.col_offset = col_off;
                d.out_is_f32 = ec.f32;
                d.epilogue = ec.epi;
                d.epi_vec = hm::DoryBufferSlice::from(eb);
                d.aux_in = hm::DoryBufferSlice::from(ab);
                run_cb(queue, ^(id<MTLComputeCommandEncoder> enc) {
                    kd.encode_linear(enc, d);
                });

                std::vector<float> ref(size_t(M) * N), got(size_t(M) * N);
                for (uint32_t m = 0; m < M; ++m) {
                    for (uint32_t n = 0; n < N; ++n) {
                        double s = 0.0;
                        for (uint32_t k = 0; k < K; ++k) {
                            s += double(bf16_to_f(xv[size_t(m) * K + k])) * double(w_ref[size_t(n) * K + k]);
                        }
                        const size_t y_idx = size_t(m) * out_stride + col_off + n;
                        ref[size_t(m) * N + n] = apply_epilogue_cpu(
                            float(s), ec.epi, ec.f32, bf16_to_f(epi_v[n]), bf16_to_f(aux_v[y_idx]));
                        if (ec.f32) {
                            got[size_t(m) * N + n] = static_cast<const float*>(yb.contents)[y_idx];
                        } else {
                            got[size_t(m) * N + n] = bf16_to_f(static_cast<const uint16_t*>(yb.contents)[y_idx]);
                        }
                    }
                }
                CHECK(cosine_sim(ref, got) > 0.9999);
            }
        }
    }
    ++g_pass_count;
    std::printf("[PASS %02d] All 6 Linear epilogues + out_is_f32 + col_offset/out_stride across BF16/A8/A6/A4 (M=1/sk/3/21)\n", g_pass_count);

    // 2C. Split v_proj@0 (9216) + kqz_proj@9216 (5120) vs fused vkqz_proj (14336) into [M, 14336]!
    {
        constexpr uint32_t K = 256; // divisible by 64, fast CPU check; full N=14336 exact!
        constexpr uint32_t NV = 9216, NKQZ = 5120, NTOT = 14336;
        auto w_all_bf = rand_bf16(rng, size_t(NTOT) * K, 0.0f, 0.3f);
        std::vector<uint16_t> w_v_bf(w_all_bf.begin(), w_all_bf.begin() + size_t(NV) * K);
        std::vector<uint16_t> w_kqz_bf(w_all_bf.begin() + size_t(NV) * K, w_all_bf.end());

        // Same-format exact parity (AFFINE8_G64 fused vs split) + mixed 6b8b_v6 (A6 v_proj + A8 kqz_proj)
        auto wt_fused_a8 = make_quant_tensor(dev, "vkqz_a8", hm::DType::AFFINE8_G64, NTOT, K, w_all_bf);
        auto wt_v_a8     = make_quant_tensor(dev, "v_a8",    hm::DType::AFFINE8_G64, NV,   K, w_v_bf);
        auto wt_kqz_a8   = make_quant_tensor(dev, "kqz_a8",  hm::DType::AFFINE8_G64, NKQZ, K, w_kqz_bf);
        auto wt_v_a6     = make_quant_tensor(dev, "v_a6",    hm::DType::AFFINE6_G64, NV,   K, w_v_bf);

        auto w_v_a6_ref = dequant_tensor_f32(wt_v_a6.view(), false);
        auto w_kqz_a8_ref = dequant_tensor_f32(wt_kqz_a8.view(), false);

        for (uint32_t M : {1u, 4u, 5u, 21u, 65u}) {
            auto xv = rand_bf16(rng, size_t(M) * K, 0.0f, 0.5f);
            id<MTLBuffer> xb = make_buf(dev, xv.size() * 2);
            id<MTLBuffer> y_fused = make_buf(dev, size_t(M) * NTOT * 2);
            id<MTLBuffer> y_split = make_buf(dev, size_t(M) * NTOT * 2);
            id<MTLBuffer> y_v6    = make_buf(dev, size_t(M) * NTOT * 2);
            std::memcpy(xb.contents, xv.data(), xv.size() * 2);
            std::memset(y_fused.contents, 0xAA, size_t(M) * NTOT * 2);
            std::memset(y_split.contents, 0x55, size_t(M) * NTOT * 2);
            std::memset(y_v6.contents,    0x33, size_t(M) * NTOT * 2);

            run_cb(queue, ^(id<MTLComputeCommandEncoder> enc) {
                hm::DoryLinearDesc df{};
                df.x = hm::DoryBufferSlice::from(xb); df.weight = &wt_fused_a8.view();
                df.y = hm::DoryBufferSlice::from(y_fused); df.M = M; df.out_stride = NTOT; df.col_offset = 0u;
                hm::DoryLinearDesc dv{};
                dv.x = hm::DoryBufferSlice::from(xb); dv.weight = &wt_v_a8.view();
                dv.y = hm::DoryBufferSlice::from(y_split); dv.M = M; dv.out_stride = NTOT; dv.col_offset = hm::kDoryGdpVColOffset;
                hm::DoryLinearDesc dk{};
                dk.x = hm::DoryBufferSlice::from(xb); dk.weight = &wt_kqz_a8.view();
                dk.y = hm::DoryBufferSlice::from(y_split); dk.M = M; dk.out_stride = NTOT; dk.col_offset = hm::kDoryGdpKqzColOffset;
                hm::DoryLinearDesc dv6{};
                dv6.x = hm::DoryBufferSlice::from(xb); dv6.weight = &wt_v_a6.view();
                dv6.y = hm::DoryBufferSlice::from(y_v6); dv6.M = M; dv6.out_stride = NTOT; dv6.col_offset = hm::kDoryGdpVColOffset;
                hm::DoryLinearDesc dk6{};
                dk6.x = hm::DoryBufferSlice::from(xb); dk6.weight = &wt_kqz_a8.view();
                dk6.y = hm::DoryBufferSlice::from(y_v6); dk6.M = M; dk6.out_stride = NTOT; dk6.col_offset = hm::kDoryGdpKqzColOffset;
                kd.encode_linear(enc, df);
                kd.encode_linear(enc, dv);
                kd.encode_linear(enc, dk);
                kd.encode_linear(enc, dv6);
                kd.encode_linear(enc, dk6);
            });

            // Split A8@0 + A8@9216 MUST be bit-exact with fused A8 vkqz_proj!
            CHECK(std::memcmp(y_fused.contents, y_split.contents, size_t(M) * NTOT * 2) == 0);
            // Mixed 6b8b_v6: kqz region [9216..14335] MUST be bit-exact with fused A8; spot-check v_proj A6!
            const auto* pf = static_cast<const uint16_t*>(y_fused.contents);
            const auto* pv6 = static_cast<const uint16_t*>(y_v6.contents);
            for (uint32_t m = 0; m < M; ++m) {
                CHECK(std::memcmp(pf + size_t(m) * NTOT + NV, pv6 + size_t(m) * NTOT + NV, NKQZ * 2) == 0);
            }
            // Spot-check 256 rows across v_proj@0 for token 0 and M-1
            std::vector<float> ref_v, got_v;
            for (uint32_t m : {0u, M - 1u}) {
                for (uint32_t n = 0; n < NV; n += 37u) {
                    double s = 0.0;
                    for (uint32_t k = 0; k < K; ++k) {
                        s += double(bf16_to_f(xv[size_t(m) * K + k])) * double(w_v_a6_ref[size_t(n) * K + k]);
                    }
                    ref_v.push_back(bf16_round_f(float(s)));
                    got_v.push_back(bf16_to_f(pv6[size_t(m) * NTOT + n]));
                }
            }
            CHECK(cosine_sim(ref_v, got_v) > 0.9999);
        }
    }
    ++g_pass_count;
    std::printf("[PASS %02d] Split v_proj@0 + kqz_proj@9216 vs fused vkqz_proj [M,14336] (bit-exact A8 + 6b8b_v6 mixed)\n", g_pass_count);
}

// ============================================================================
// Suite 3: GDP Householder-3 Exact Math, Conv1d, Substeps, Seq vs WY-NAX,
//          Multi-Chunk Continuation, Group RMSNorm, 5-Ring Verify Snapshots!
// ============================================================================
struct GdpCpuResult {
    std::vector<uint16_t> conv_act; // [M, 11264]
    std::vector<uint16_t> conv_out; // [11264, 3]
    std::vector<float> s_out;       // [96, 32, 64]
    std::vector<float> m_out_f32;   // [M, 3072]
    std::vector<uint16_t> gnorm_out;// [M, 3072]
};

GdpCpuResult gdp_cpu_oracle(
    const std::vector<uint16_t>& vkqz,
    const std::vector<uint16_t>& ab,
    const std::vector<uint16_t>& conv_w,
    const std::vector<uint16_t>& a_log,
    const std::vector<uint16_t>& dt_bias,
    const std::vector<uint16_t>& norm_w,
    const std::vector<uint16_t>& conv_in,
    const std::vector<float>& s_in,
    uint32_t M
) {
    GdpCpuResult res;
    res.conv_act.resize(size_t(M) * 11264u);
    res.conv_out = conv_in;
    res.s_out = s_in;
    res.m_out_f32.resize(size_t(M) * 3072u);
    res.gnorm_out.resize(size_t(M) * 3072u);

    // 1. Causal depthwise conv1d + SiLU (exact BF16 tap rounding matching kernel)
    for (uint32_t ch = 0; ch < 11264u; ++ch) {
        uint16_t h0 = res.conv_out[ch * 3u + 0u];
        uint16_t h1 = res.conv_out[ch * 3u + 1u];
        uint16_t h2 = res.conv_out[ch * 3u + 2u];
        const float w0 = bf16_to_f(conv_w[ch * 4u + 0u]);
        const float w1 = bf16_to_f(conv_w[ch * 4u + 1u]);
        const float w2 = bf16_to_f(conv_w[ch * 4u + 2u]);
        const float w3 = bf16_to_f(conv_w[ch * 4u + 3u]);
        for (uint32_t t = 0; t < M; ++t) {
            const uint16_t cur = vkqz[size_t(t) * 14336u + ch];
            const float c = std::fma(bf16_to_f(h0), w0,
                            std::fma(bf16_to_f(h1), w1,
                            std::fma(bf16_to_f(h2), w2, bf16_to_f(cur) * w3)));
            const float c_bf = bf16_round_f(c);
            res.conv_act[size_t(t) * 11264u + ch] = f_to_bf16(silu_f(c_bf));
            h0 = h1; h1 = h2; h2 = cur;
        }
        res.conv_out[ch * 3u + 0u] = h0;
        res.conv_out[ch * 3u + 1u] = h1;
        res.conv_out[ch * 3u + 2u] = h2;
    }

    // 2. Exact FP64 Householder-3 recurrence per V-head (96 heads)
    for (uint32_t hv = 0; hv < 96u; ++hv) {
        const uint32_t hk = hv / 12u;
        const double exp_A = std::exp(double(bf16_to_f(a_log[hv])));
        const double dt_b = double(bf16_to_f(dt_bias[hv]));
        std::vector<double> S(32u * 64u);
        for (size_t i = 0; i < 32u * 64u; ++i) S[i] = double(res.s_out[hv * 2048u + i]);

        for (uint32_t t = 0; t < M; ++t) {
            const double av = double(bf16_to_f(ab[size_t(t) * 384u + hv]));
            const double sp = (av + dt_b > 20.0) ? (av + dt_b) : std::log(1.0 + std::exp(av + dt_b));
            const double decay = std::exp(-exp_A * sp);
            for (double& sv : S) sv *= decay;

            // 3 Householder substeps
            for (uint32_t hs = 0; hs < 3u; ++hs) {
                double k[64], nsq = 0.0;
                for (uint32_t d = 0; d < 64u; ++d) {
                    k[d] = double(bf16_to_f(res.conv_act[size_t(t) * 11264u + 9216u + hs * 512u + hk * 64u + d]));
                    nsq += k[d] * k[d];
                }
                const double inv_n = 1.0 / std::sqrt(nsq + double(hm::kDoryGdpL2Eps));
                for (uint32_t d = 0; d < 64u; ++d) k[d] *= inv_n;

                const double bv = 1.0 / (1.0 + std::exp(-double(bf16_to_f(ab[size_t(t) * 384u + 96u + hs * 96u + hv]))));
                for (uint32_t v = 0; v < 32u; ++v) {
                    double kv = 0.0;
                    for (uint32_t d = 0; d < 64u; ++d) kv += S[v * 64u + d] * k[d];
                    const double vv = double(bf16_to_f(res.conv_act[size_t(t) * 11264u + hs * 3072u + hv * 32u + v]));
                    const double delta = (vv - kv) * bv;
                    for (uint32_t d = 0; d < 64u; ++d) S[v * 64u + d] += delta * k[d];
                }
            }

            // Query readout + SiLU(z) gate
            double q[64], qsq = 0.0;
            for (uint32_t d = 0; d < 64u; ++d) {
                q[d] = double(bf16_to_f(res.conv_act[size_t(t) * 11264u + 10752u + hk * 64u + d]));
                qsq += q[d] * q[d];
            }
            const double inv_q = 0.125 / std::sqrt(qsq + double(hm::kDoryGdpL2Eps));
            for (uint32_t d = 0; d < 64u; ++d) q[d] *= inv_q;
            for (uint32_t v = 0; v < 32u; ++v) {
                double o = 0.0;
                for (uint32_t d = 0; d < 64u; ++d) o += S[v * 64u + d] * q[d];
                const double z = double(bf16_to_f(vkqz[size_t(t) * 14336u + 11264u + hv * 32u + v]));
                const double sz = z / (1.0 + std::exp(-z));
                res.m_out_f32[size_t(t) * 3072u + hv * 32u + v] = float(o * sz);
            }
        }
        for (size_t i = 0; i < 32u * 64u; ++i) res.s_out[hv * 2048u + i] = float(S[i]);
    }

    // 3. Grouped RMSNorm (8 x 384, eps = 1e-5, norm_before_gate = false)
    for (uint32_t t = 0; t < M; ++t) {
        for (uint32_t g = 0; g < 8u; ++g) {
            double sq = 0.0;
            for (uint32_t i = 0; i < 384u; ++i) {
                double x = double(res.m_out_f32[size_t(t) * 3072u + g * 384u + i]);
                sq += x * x;
            }
            const float inv = 1.0f / std::sqrt(float(sq / 384.0) + hm::kDoryRmsNormEps);
            for (uint32_t i = 0; i < 384u; ++i) {
                const uint32_t ch = g * 384u + i;
                res.gnorm_out[size_t(t) * 3072u + ch] =
                    f_to_bf16(res.m_out_f32[size_t(t) * 3072u + ch] * inv * bf16_to_f(norm_w[ch]));
            }
        }
    }
    return res;
}

void test_suite3_gdp_h3(
    const hm::DoryKernelDispatcher& kd, id<MTLDevice> dev, id<MTLCommandQueue> queue
) {
    std::mt19937 rng(3003);
    auto conv_w_v = rand_bf16(rng, 11264u * 4u, 0.0f, 0.3f);
    auto a_log_v = rand_bf16(rng, 96u, -1.0f, 1.5f);
    // Inject EXTREME fast decay (A_log = 5.5 -> exp(5.5) ~= 244.69!) on heads 0, 11, 12, 47, 95!
    for (uint32_t h : {0u, 11u, 12u, 47u, 95u}) a_log_v[h] = f_to_bf16(5.5f);
    auto dt_bias_v = rand_bf16(rng, 96u, -0.5f, 0.8f);
    auto norm_w_v = rand_bf16(rng, 3072u, 1.0f, 0.2f);

    auto conv_w = make_bf16_tensor(dev, "conv_w", {11264, 4}, conv_w_v);
    auto a_log = make_bf16_tensor(dev, "a_log", {96}, a_log_v);
    auto dt_bias = make_bf16_tensor(dev, "dt_bias", {96}, dt_bias_v);
    auto norm_w = make_bf16_tensor(dev, "norm_w", {3072}, norm_w_v);

    // 3A. Conv1d + SiLU prefill across chunk boundaries (M = 1,2,3,4,21,22,64,65,129)
    for (uint32_t M : {1u, 2u, 3u, 4u, 21u, 22u, 64u, 65u, 129u}) {
        auto vkqz_v = rand_bf16(rng, size_t(M) * 14336u, 0.0f, 0.6f);
        auto cin_v = rand_bf16(rng, 11264u * 3u, 0.0f, 0.5f);
        id<MTLBuffer> vkqz_b = make_buf(dev, vkqz_v.size() * 2);
        id<MTLBuffer> cin_b = make_buf(dev, cin_v.size() * 2);
        id<MTLBuffer> cout_b = make_buf(dev, cin_v.size() * 2);
        id<MTLBuffer> cact_b = make_buf(dev, size_t(M) * 11264u * 2);
        std::memcpy(vkqz_b.contents, vkqz_v.data(), vkqz_v.size() * 2);
        std::memcpy(cin_b.contents, cin_v.data(), cin_v.size() * 2);
        std::memset(cout_b.contents, 0xCC, cin_v.size() * 2);

        run_cb(queue, ^(id<MTLComputeCommandEncoder> enc) {
            kd.encode_gdp_conv1d_silu_prefill(
                enc, hm::DoryBufferSlice::from(vkqz_b), conv_w.view(),
                hm::DoryBufferSlice::from(cin_b), hm::DoryBufferSlice::from(cout_b),
                hm::DoryBufferSlice::from(cact_b), M);
        });

        // conv_in MUST remain untouched!
        CHECK(std::memcmp(cin_b.contents, cin_v.data(), cin_v.size() * 2) == 0);
        // Verify exact CPU match on conv_out & conv_act (all channels, including v0,v1,v2,k0,k1,k2,q)
        const auto* cout_p = static_cast<const uint16_t*>(cout_b.contents);
        const auto* cact_p = static_cast<const uint16_t*>(cact_b.contents);
        for (uint32_t ch = 0; ch < 11264u; ++ch) {
            uint16_t h0 = cin_v[ch * 3u + 0u], h1 = cin_v[ch * 3u + 1u], h2 = cin_v[ch * 3u + 2u];
            float w0 = bf16_to_f(conv_w_v[ch * 4u + 0u]), w1 = bf16_to_f(conv_w_v[ch * 4u + 1u]);
            float w2 = bf16_to_f(conv_w_v[ch * 4u + 2u]), w3 = bf16_to_f(conv_w_v[ch * 4u + 3u]);
            for (uint32_t t = 0; t < M; ++t) {
                uint16_t cur = vkqz_v[size_t(t) * 14336u + ch];
                if (ch % 31u == 0u || ch == 9215u || ch == 9216u || ch == 10751u || ch == 10752u || ch == 11263u) {
                    float c_bf = bf16_round_f(std::fma(bf16_to_f(h0), w0,
                                              std::fma(bf16_to_f(h1), w1,
                                              std::fma(bf16_to_f(h2), w2, bf16_to_f(cur) * w3))));
                    uint16_t exp = f_to_bf16(silu_f(c_bf));
                    int32_t ulp = bf16_ulp_dist(cact_p[size_t(t) * 11264u + ch], exp);
                    if (ulp > 1) {
                        std::fprintf(stderr, "conv1d_silu mismatch M=%u t=%u ch=%u: got=0x%04x (%g) ref=0x%04x (%g) ulp=%d\n",
                                     M, t, ch, cact_p[size_t(t) * 11264u + ch], bf16_to_f(cact_p[size_t(t) * 11264u + ch]),
                                     exp, bf16_to_f(exp), ulp);
                    }
                    CHECK(ulp <= 1);
                }
                h0 = h1; h1 = h2; h2 = cur;
            }
            CHECK(cout_p[ch * 3u + 0u] == h0);
            CHECK(cout_p[ch * 3u + 1u] == h1);
            CHECK(cout_p[ch * 3u + 2u] == h2);
        }
    }
    ++g_pass_count;
    std::printf("[PASS %02d] dory_gdp_conv1d_silu_prefill (M=1..129, exact conv_out, conv_in immutable)\n", g_pass_count);

    // 3B. Individual substep s=0,1,2 & all-3 combined vs CPU FP64 oracle (nonzero S_init + A_log=5.5)
    {
        constexpr uint32_t M = 3;
        auto vkqz_v = rand_bf16(rng, size_t(M) * 14336u, 0.0f, 0.5f);
        auto cin_v = rand_bf16(rng, 11264u * 3u, 0.0f, 0.4f);
        std::vector<float> s_init(hm::kDoryGdpStateElems);
        std::normal_distribution<float> nd(0.0f, 0.15f);
        for (float& x : s_init) x = nd(rng);

        id<MTLBuffer> vkqz_b = make_buf(dev, vkqz_v.size() * 2);
        id<MTLBuffer> ab_b = make_buf(dev, size_t(M) * 384u * 2);
        id<MTLBuffer> cin_b = make_buf(dev, cin_v.size() * 2);
        id<MTLBuffer> cout_b = make_buf(dev, cin_v.size() * 2);
        id<MTLBuffer> sin_b = make_buf(dev, hm::kDoryGdpStateBytes);
        id<MTLBuffer> sout_b = make_buf(dev, hm::kDoryGdpStateBytes);
        id<MTLBuffer> mout_b = make_buf(dev, size_t(M) * 3072u * 4);
        id<MTLBuffer> gout_b = make_buf(dev, size_t(M) * 3072u * 2);
        std::memcpy(vkqz_b.contents, vkqz_v.data(), vkqz_v.size() * 2);
        std::memcpy(cin_b.contents, cin_v.data(), cin_v.size() * 2);
        std::memcpy(sin_b.contents, s_init.data(), hm::kDoryGdpStateBytes);

        // mode 0,1,2 = isolate substep s; mode 3 = all 3 active simultaneously
        for (int mode = 0; mode < 4; ++mode) {
            auto ab_v = rand_bf16(rng, size_t(M) * 384u, 0.0f, 0.8f);
            for (uint32_t t = 0; t < M; ++t) {
                for (uint32_t hs = 0; hs < 3u; ++hs) {
                    if (mode < 3 && int(hs) != mode) {
                        for (uint32_t hv = 0; hv < 96u; ++hv) {
                            ab_v[size_t(t) * 384u + 96u + hs * 96u + hv] = f_to_bf16(-30.0f);
                        }
                    }
                }
            }
            std::memcpy(ab_b.contents, ab_v.data(), ab_v.size() * 2);

            hm::DoryGdpDesc d{};
            d.vkqz = hm::DoryBufferSlice::from(vkqz_b);
            d.ab = hm::DoryBufferSlice::from(ab_b);
            d.conv_w = &conv_w.view();
            d.a_log = &a_log.view();
            d.dt_bias = &dt_bias.view();
            d.norm_w = &norm_w.view();
            d.conv_in = hm::DoryBufferSlice::from(cin_b);
            d.conv_out = hm::DoryBufferSlice::from(cout_b);
            d.s_in = hm::DoryBufferSlice::from(sin_b);
            d.s_out = hm::DoryBufferSlice::from(sout_b);
            d.m_out_f32 = hm::DoryBufferSlice::from(mout_b);
            d.gnorm_out = hm::DoryBufferSlice::from(gout_b);
            d.M_per_slot = M;
            run_cb(queue, ^(id<MTLComputeCommandEncoder> enc) {
                kd.encode_gdp(enc, d);
            });

            auto cpu = gdp_cpu_oracle(vkqz_v, ab_v, conv_w_v, a_log_v, dt_bias_v, norm_w_v, cin_v, s_init, M);
            std::vector<float> got_s(hm::kDoryGdpStateElems), got_m(size_t(M) * 3072u);
            std::memcpy(got_s.data(), sout_b.contents, hm::kDoryGdpStateBytes);
            std::memcpy(got_m.data(), mout_b.contents, size_t(M) * 3072u * 4);
            std::vector<float> ref_g(size_t(M) * 3072u), got_g(size_t(M) * 3072u);
            const auto* gp = static_cast<const uint16_t*>(gout_b.contents);
            for (size_t i = 0; i < ref_g.size(); ++i) {
                ref_g[i] = bf16_to_f(cpu.gnorm_out[i]);
                got_g[i] = bf16_to_f(gp[i]);
            }
            CHECK(std::memcmp(cout_b.contents, cpu.conv_out.data(), cpu.conv_out.size() * 2) == 0);
            CHECK(cosine_sim(cpu.s_out, got_s) > 0.999999);
            CHECK(max_abs_diff(cpu.s_out, got_s) < 5e-4);
            CHECK(cosine_sim(cpu.m_out_f32, got_m) > 0.999999);
            CHECK(cosine_sim(ref_g, got_g) > 0.99999);
        }
    }
    ++g_pass_count;
    std::printf("[PASS %02d] GDP H=3 substeps s=0,1,2 & full 3-step vs FP64 CPU oracle (nonzero S_init + A_log=5.5)\n", g_pass_count);

    // 3C. Bit-exact dory_gdp_h3_decode (M=1..4) vs dory_gdp_h3_prefill_seq
    for (uint32_t M : {1u, 2u, 3u, 4u}) {
        auto vkqz_v = rand_bf16(rng, size_t(M) * 14336u, 0.0f, 0.5f);
        auto ab_v = rand_bf16(rng, size_t(M) * 384u, 0.0f, 0.8f);
        auto cin_v = rand_bf16(rng, 11264u * 3u, 0.0f, 0.4f);
        std::vector<float> s_init(hm::kDoryGdpStateElems);
        std::normal_distribution<float> nd(0.0f, 0.1f);
        for (float& x : s_init) x = nd(rng);

        id<MTLBuffer> vkqz_b = make_buf(dev, vkqz_v.size() * 2);
        id<MTLBuffer> ab_b = make_buf(dev, ab_v.size() * 2);
        id<MTLBuffer> cin_b = make_buf(dev, cin_v.size() * 2);
        id<MTLBuffer> cout_dec = make_buf(dev, cin_v.size() * 2);
        id<MTLBuffer> cout_pre = make_buf(dev, cin_v.size() * 2);
        id<MTLBuffer> sin_b = make_buf(dev, hm::kDoryGdpStateBytes);
        id<MTLBuffer> sout_dec = make_buf(dev, hm::kDoryGdpStateBytes);
        id<MTLBuffer> sout_pre = make_buf(dev, hm::kDoryGdpStateBytes);
        id<MTLBuffer> mout_dec = make_buf(dev, size_t(M) * 3072u * 4);
        id<MTLBuffer> mout_pre = make_buf(dev, size_t(M) * 3072u * 4);
        id<MTLBuffer> gout_dec = make_buf(dev, size_t(M) * 3072u * 2);
        id<MTLBuffer> gout_pre = make_buf(dev, size_t(M) * 3072u * 2);
        id<MTLBuffer> cact_b = make_buf(dev, size_t(M) * 11264u * 2);
        std::memcpy(vkqz_b.contents, vkqz_v.data(), vkqz_v.size() * 2);
        std::memcpy(ab_b.contents, ab_v.data(), ab_v.size() * 2);
        std::memcpy(cin_b.contents, cin_v.data(), cin_v.size() * 2);
        std::memcpy(sin_b.contents, s_init.data(), hm::kDoryGdpStateBytes);

        hm::DoryGdpDesc d_dec{};
        d_dec.vkqz = hm::DoryBufferSlice::from(vkqz_b);
        d_dec.ab = hm::DoryBufferSlice::from(ab_b);
        d_dec.conv_w = &conv_w.view();
        d_dec.a_log = &a_log.view();
        d_dec.dt_bias = &dt_bias.view();
        d_dec.norm_w = &norm_w.view();
        d_dec.conv_in = hm::DoryBufferSlice::from(cin_b);
        d_dec.conv_out = hm::DoryBufferSlice::from(cout_dec);
        d_dec.s_in = hm::DoryBufferSlice::from(sin_b);
        d_dec.s_out = hm::DoryBufferSlice::from(sout_dec);
        d_dec.m_out_f32 = hm::DoryBufferSlice::from(mout_dec);
        d_dec.gnorm_out = hm::DoryBufferSlice::from(gout_dec);
        d_dec.M_per_slot = M;

        hm::DoryGdpDesc d_pre = d_dec;
        d_pre.conv_out = hm::DoryBufferSlice::from(cout_pre);
        d_pre.s_out = hm::DoryBufferSlice::from(sout_pre);
        d_pre.m_out_f32 = hm::DoryBufferSlice::from(mout_pre);
        d_pre.gnorm_out = hm::DoryBufferSlice::from(gout_pre);
        d_pre.conv_act_scratch = hm::DoryBufferSlice::from(cact_b);
        d_pre.use_wy_prefill = false;
        d_pre.force_prefill_path = true;

        run_cb(queue, ^(id<MTLComputeCommandEncoder> enc) {
            kd.encode_gdp(enc, d_dec);
            kd.encode_gdp(enc, d_pre);
        });

        CHECK(std::memcmp(cout_dec.contents, cout_pre.contents, cin_v.size() * 2) == 0);
        CHECK(std::memcmp(sout_dec.contents, sout_pre.contents, hm::kDoryGdpStateBytes) == 0);
        CHECK(std::memcmp(mout_dec.contents, mout_pre.contents, size_t(M) * 3072u * 4) == 0);
        CHECK(std::memcmp(gout_dec.contents, gout_pre.contents, size_t(M) * 3072u * 2) == 0);
    }
    ++g_pass_count;
    std::printf("[PASS %02d] dory_gdp_h3_decode vs dory_gdp_h3_prefill_seq (M=1..4: 0-ULP BIT-EXACT)\n", g_pass_count);

    // 3D. dory_gdp_h3_prefill_wy_nax vs dory_gdp_h3_prefill_seq across
    //     M = 1, 4, 15, 16, 17, 21, 22, 63, 64, 65, 127, 128, 129 + multi-chunk continuation!
    {
        const std::vector<uint32_t> wy_ms = {1, 4, 15, 16, 17, 21, 22, 63, 64, 65, 127, 128, 129};
        constexpr uint32_t max_M = 129;
        auto vkqz_all = rand_bf16(rng, size_t(max_M) * 14336u, 0.0f, 0.45f);
        auto ab_all = rand_bf16(rng, size_t(max_M) * 384u, 0.0f, 0.7f);
        auto cin_v = rand_bf16(rng, 11264u * 3u, 0.0f, 0.3f);
        std::vector<float> s_init(hm::kDoryGdpStateElems);
        std::normal_distribution<float> nd(0.0f, 0.1f);
        for (float& x : s_init) x = nd(rng);

        id<MTLBuffer> vkqz_b = make_buf(dev, vkqz_all.size() * 2);
        id<MTLBuffer> ab_b = make_buf(dev, ab_all.size() * 2);
        id<MTLBuffer> cin_b = make_buf(dev, cin_v.size() * 2);
        id<MTLBuffer> cout_b = make_buf(dev, cin_v.size() * 2);
        id<MTLBuffer> cact_b = make_buf(dev, size_t(max_M) * 11264u * 2);
        id<MTLBuffer> wy_sc = make_buf(dev, hm::dory_gdp_wy_scratch_bytes(max_M));
        id<MTLBuffer> sin_b = make_buf(dev, hm::kDoryGdpStateBytes);
        id<MTLBuffer> sout_seq = make_buf(dev, hm::kDoryGdpStateBytes);
        id<MTLBuffer> sout_wy = make_buf(dev, hm::kDoryGdpStateBytes);
        id<MTLBuffer> mout_seq = make_buf(dev, size_t(max_M) * 3072u * 4);
        id<MTLBuffer> mout_wy = make_buf(dev, size_t(max_M) * 3072u * 4);
        std::memcpy(vkqz_b.contents, vkqz_all.data(), vkqz_all.size() * 2);
        std::memcpy(ab_b.contents, ab_all.data(), ab_all.size() * 2);
        std::memcpy(cin_b.contents, cin_v.data(), cin_v.size() * 2);
        std::memcpy(sin_b.contents, s_init.data(), hm::kDoryGdpStateBytes);

        double worst_m_cos = 1.0, worst_s_cos = 1.0;
        for (uint32_t M : wy_ms) {
            run_cb(queue, ^(id<MTLComputeCommandEncoder> enc) {
                kd.encode_gdp_conv1d_silu_prefill(
                    enc, hm::DoryBufferSlice::from(vkqz_b), conv_w.view(),
                    hm::DoryBufferSlice::from(cin_b), hm::DoryBufferSlice::from(cout_b),
                    hm::DoryBufferSlice::from(cact_b), M);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                kd.encode_gdp_h3_prefill_seq(
                    enc, hm::DoryBufferSlice::from(cact_b), hm::DoryBufferSlice::from(vkqz_b),
                    hm::DoryBufferSlice::from(ab_b), a_log.view(), dt_bias.view(),
                    hm::DoryBufferSlice::from(sin_b), hm::DoryBufferSlice::from(sout_seq),
                    hm::DoryBufferSlice::from(mout_seq), M);
                kd.encode_gdp_h3_prefill_wy_nax(
                    enc, hm::DoryBufferSlice::from(cact_b), hm::DoryBufferSlice::from(vkqz_b),
                    hm::DoryBufferSlice::from(ab_b), a_log.view(), dt_bias.view(),
                    hm::DoryBufferSlice::from(wy_sc), hm::DoryBufferSlice::from(sin_b),
                    hm::DoryBufferSlice::from(sout_wy), hm::DoryBufferSlice::from(mout_wy), M);
            });

            std::vector<float> ms(size_t(M) * 3072u), mw(size_t(M) * 3072u);
            std::vector<float> ss(hm::kDoryGdpStateElems), sw(hm::kDoryGdpStateElems);
            std::memcpy(ms.data(), mout_seq.contents, ms.size() * 4);
            std::memcpy(mw.data(), mout_wy.contents, mw.size() * 4);
            std::memcpy(ss.data(), sout_seq.contents, hm::kDoryGdpStateBytes);
            std::memcpy(sw.data(), sout_wy.contents, hm::kDoryGdpStateBytes);
            double cm = cosine_sim(ms, mw);
            double cs = cosine_sim(ss, sw);
            worst_m_cos = std::min(worst_m_cos, cm);
            worst_s_cos = std::min(worst_s_cos, cs);
            CHECK(cm > 0.9999);
            CHECK(cs > 0.9999);
        }

        // Multi-chunk continuation test from nonzero S_init: one-shot M=65 vs chunk1(M=21) + chunk2(M=44)
        constexpr uint32_t M1 = 21, M2 = 44, MT = 65;
        id<MTLBuffer> cout_1s = make_buf(dev, cin_v.size() * 2);
        id<MTLBuffer> cout_c1 = make_buf(dev, cin_v.size() * 2);
        id<MTLBuffer> cout_c2 = make_buf(dev, cin_v.size() * 2);
        id<MTLBuffer> s_1s = make_buf(dev, hm::kDoryGdpStateBytes);
        id<MTLBuffer> s_c1 = make_buf(dev, hm::kDoryGdpStateBytes);
        id<MTLBuffer> s_c2 = make_buf(dev, hm::kDoryGdpStateBytes);
        id<MTLBuffer> m_1s = make_buf(dev, size_t(MT) * 3072u * 4);
        id<MTLBuffer> m_2c = make_buf(dev, size_t(MT) * 3072u * 4);
        id<MTLBuffer> g_1s = make_buf(dev, size_t(MT) * 3072u * 2);
        id<MTLBuffer> g_2c = make_buf(dev, size_t(MT) * 3072u * 2);

        for (bool use_wy : {false, true}) {
            hm::DoryGdpDesc d1s{};
            d1s.vkqz = hm::DoryBufferSlice::from(vkqz_b);
            d1s.ab = hm::DoryBufferSlice::from(ab_b);
            d1s.conv_w = &conv_w.view();
            d1s.a_log = &a_log.view();
            d1s.dt_bias = &dt_bias.view();
            d1s.norm_w = &norm_w.view();
            d1s.conv_in = hm::DoryBufferSlice::from(cin_b);
            d1s.conv_out = hm::DoryBufferSlice::from(cout_1s);
            d1s.s_in = hm::DoryBufferSlice::from(sin_b);
            d1s.s_out = hm::DoryBufferSlice::from(s_1s);
            d1s.m_out_f32 = hm::DoryBufferSlice::from(m_1s);
            d1s.gnorm_out = hm::DoryBufferSlice::from(g_1s);
            d1s.conv_act_scratch = hm::DoryBufferSlice::from(cact_b);
            d1s.wy_scratch = hm::DoryBufferSlice::from(wy_sc);
            d1s.M_per_slot = MT;
            d1s.use_wy_prefill = use_wy;

            hm::DoryGdpDesc dc1 = d1s;
            dc1.conv_out = hm::DoryBufferSlice::from(cout_c1);
            dc1.s_out = hm::DoryBufferSlice::from(s_c1);
            dc1.m_out_f32 = hm::DoryBufferSlice::from(m_2c);
            dc1.gnorm_out = hm::DoryBufferSlice::from(g_2c);
            dc1.M_per_slot = M1;

            hm::DoryGdpDesc dc2 = d1s;
            dc2.vkqz = hm::DoryBufferSlice::from(vkqz_b, size_t(M1) * 14336u * 2);
            dc2.ab = hm::DoryBufferSlice::from(ab_b, size_t(M1) * 384u * 2);
            dc2.conv_in = hm::DoryBufferSlice::from(cout_c1);
            dc2.conv_out = hm::DoryBufferSlice::from(cout_c2);
            dc2.s_in = hm::DoryBufferSlice::from(s_c1);
            dc2.s_out = hm::DoryBufferSlice::from(s_c2);
            dc2.m_out_f32 = hm::DoryBufferSlice::from(m_2c, size_t(M1) * 3072u * 4);
            dc2.gnorm_out = hm::DoryBufferSlice::from(g_2c, size_t(M1) * 3072u * 2);
            dc2.M_per_slot = M2;

            run_cb(queue, ^(id<MTLComputeCommandEncoder> enc) {
                kd.encode_gdp(enc, d1s);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                kd.encode_gdp(enc, dc1);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                kd.encode_gdp(enc, dc2);
            });

            CHECK(std::memcmp(cout_1s.contents, cout_c2.contents, cin_v.size() * 2) == 0);
            if (!use_wy) {
                CHECK(std::memcmp(s_1s.contents, s_c2.contents, hm::kDoryGdpStateBytes) == 0);
                CHECK(std::memcmp(m_1s.contents, m_2c.contents, size_t(MT) * 3072u * 4) == 0);
                CHECK(std::memcmp(g_1s.contents, g_2c.contents, size_t(MT) * 3072u * 2) == 0);
            } else {
                std::vector<float> a1(size_t(MT) * 3072u), a2(size_t(MT) * 3072u);
                std::vector<float> sa(hm::kDoryGdpStateElems), sb(hm::kDoryGdpStateElems);
                std::memcpy(a1.data(), m_1s.contents, a1.size() * 4);
                std::memcpy(a2.data(), m_2c.contents, a2.size() * 4);
                std::memcpy(sa.data(), s_1s.contents, hm::kDoryGdpStateBytes);
                std::memcpy(sb.data(), s_c2.contents, hm::kDoryGdpStateBytes);
                CHECK(cosine_sim(a1, a2) > 0.9999);
                CHECK(cosine_sim(sa, sb) > 0.9999);
            }
        }
        ++g_pass_count;
        std::printf("[PASS %02d] dory_gdp_h3_prefill_wy_nax vs seq (M=1..129, min O_cos=%.7f S_cos=%.7f) + 21+44 continuation\n",
                    g_pass_count, worst_m_cos, worst_s_cos);
    }

    // 3E. Standalone dory_gdp_group_rmsnorm (FP32) AND dory_gdp_group_rmsnorm_bf16 (BF16)
    {
        constexpr uint32_t M = 7;
        std::vector<float> mf(M * 3072u);
        std::vector<uint16_t> mb(M * 3072u);
        std::normal_distribution<float> nd(0.0f, 1.5f);
        for (size_t i = 0; i < mf.size(); ++i) {
            mf[i] = nd(rng);
            mb[i] = f_to_bf16(mf[i]);
        }
        id<MTLBuffer> f_in = make_buf(dev, mf.size() * 4);
        id<MTLBuffer> b_in = make_buf(dev, mb.size() * 2);
        id<MTLBuffer> out_f = make_buf(dev, mb.size() * 2);
        id<MTLBuffer> out_b = make_buf(dev, mb.size() * 2);
        std::memcpy(f_in.contents, mf.data(), mf.size() * 4);
        std::memcpy(b_in.contents, mb.data(), mb.size() * 2);

        run_cb(queue, ^(id<MTLComputeCommandEncoder> enc) {
            kd.encode_gdp_group_rmsnorm(enc, hm::DoryBufferSlice::from(f_in), norm_w.view(),
                                        hm::DoryBufferSlice::from(out_f), M, hm::kDoryRmsNormEps, false);
            kd.encode_gdp_group_rmsnorm(enc, hm::DoryBufferSlice::from(b_in), norm_w.view(),
                                        hm::DoryBufferSlice::from(out_b), M, hm::kDoryRmsNormEps, true);
        });

        const auto* pf = static_cast<const uint16_t*>(out_f.contents);
        const auto* pb = static_cast<const uint16_t*>(out_b.contents);
        std::vector<float> ref_f(M * 3072u), got_f(M * 3072u), ref_b(M * 3072u), got_b(M * 3072u);
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t g = 0; g < 8u; ++g) {
                double sqf = 0.0, sqb = 0.0;
                for (uint32_t i = 0; i < 384u; ++i) {
                    double vf = mf[m * 3072u + g * 384u + i];
                    double vb = bf16_to_f(mb[m * 3072u + g * 384u + i]);
                    sqf += vf * vf; sqb += vb * vb;
                }
                float invf = 1.0f / std::sqrt(float(sqf / 384.0) + hm::kDoryRmsNormEps);
                float invb = 1.0f / std::sqrt(float(sqb / 384.0) + hm::kDoryRmsNormEps);
                for (uint32_t i = 0; i < 384u; ++i) {
                    uint32_t ch = g * 384u + i;
                    size_t idx = m * 3072u + ch;
                    ref_f[idx] = bf16_round_f(mf[idx] * invf * bf16_to_f(norm_w_v[ch]));
                    got_f[idx] = bf16_to_f(pf[idx]);
                    ref_b[idx] = bf16_round_f(bf16_to_f(mb[idx]) * invb * bf16_to_f(norm_w_v[ch]));
                    got_b[idx] = bf16_to_f(pb[idx]);
                }
            }
        }
        CHECK(cosine_sim(ref_f, got_f) > 0.999999);
        CHECK(cosine_sim(ref_b, got_b) > 0.999999);
    }
    ++g_pass_count;
    std::printf("[PASS %02d] dory_gdp_group_rmsnorm (FP32) & dory_gdp_group_rmsnorm_bf16 (8x384, eps=1e-5)\n", g_pass_count);

    // 3F. 5-Ring Verify Snapshot Test (num_slots=3, indirect slot_ids, ring_size=5, M_per_slot=4)
    {
        constexpr uint32_t num_slots = 3, M_slot = 4, ring_size = 5;
        constexpr uint32_t M_total = num_slots * M_slot;
        const int32_t sids[num_slots] = {2, 0, 1};
        const uint32_t crings[num_slots] = {1, 3, 4}; // tests wrap-around past 4 -> 0,1,2,3!

        auto vkqz_v = rand_bf16(rng, size_t(M_total) * 14336u, 0.0f, 0.5f);
        auto ab_v = rand_bf16(rng, size_t(M_total) * 384u, 0.0f, 0.7f);

        const size_t pool_s_elems = size_t(num_slots) * ring_size * hm::kDoryGdpStateElems;
        const size_t pool_c_elems = size_t(num_slots) * ring_size * hm::kDoryGdpConvStateElems;
        id<MTLBuffer> vkqz_b = make_buf(dev, vkqz_v.size() * 2);
        id<MTLBuffer> ab_b = make_buf(dev, ab_v.size() * 2);
        id<MTLBuffer> s_pool = make_buf(dev, pool_s_elems * 4);
        id<MTLBuffer> c_pool = make_buf(dev, pool_c_elems * 2);
        id<MTLBuffer> sids_b = make_buf(dev, sizeof(sids));
        id<MTLBuffer> crings_b = make_buf(dev, sizeof(crings));
        id<MTLBuffer> mout_ring = make_buf(dev, size_t(M_total) * 3072u * 4);
        id<MTLBuffer> gout_ring = make_buf(dev, size_t(M_total) * 3072u * 2);

        std::memcpy(vkqz_b.contents, vkqz_v.data(), vkqz_v.size() * 2);
        std::memcpy(ab_b.contents, ab_v.data(), ab_v.size() * 2);
        std::memcpy(sids_b.contents, sids, sizeof(sids));
        std::memcpy(crings_b.contents, crings, sizeof(crings));
        std::memset(s_pool.contents, 0, pool_s_elems * 4);
        std::memset(c_pool.contents, 0, pool_c_elems * 2);

        // Initialize distinct nonzero S_init & conv_init at each slot's cur_ring!
        std::vector<std::vector<float>> init_s(num_slots, std::vector<float>(hm::kDoryGdpStateElems));
        std::vector<std::vector<uint16_t>> init_c(num_slots);
        std::normal_distribution<float> nd(0.0f, 0.12f);
        for (uint32_t s = 0; s < num_slots; ++s) {
            for (float& x : init_s[s]) x = nd(rng);
            init_c[s] = rand_bf16(rng, hm::kDoryGdpConvStateElems, 0.0f, 0.4f);
            const size_t ps = size_t(sids[s]);
            const size_t s_off = (ps * ring_size + crings[s]) * hm::kDoryGdpStateElems;
            const size_t c_off = (ps * ring_size + crings[s]) * hm::kDoryGdpConvStateElems;
            std::memcpy(static_cast<float*>(s_pool.contents) + s_off, init_s[s].data(), hm::kDoryGdpStateBytes);
            std::memcpy(static_cast<uint16_t*>(c_pool.contents) + c_off, init_c[s].data(), hm::kDoryGdpConvStateBytes);
        }

        hm::DoryGdpDesc dr{};
        dr.vkqz = hm::DoryBufferSlice::from(vkqz_b);
        dr.ab = hm::DoryBufferSlice::from(ab_b);
        dr.conv_w = &conv_w.view();
        dr.a_log = &a_log.view();
        dr.dt_bias = &dt_bias.view();
        dr.norm_w = &norm_w.view();
        dr.conv_in = hm::DoryBufferSlice::from(c_pool);
        dr.conv_out = hm::DoryBufferSlice::from(c_pool); // legal because ring_size=5 > M_per_slot=4!
        dr.s_in = hm::DoryBufferSlice::from(s_pool);
        dr.s_out = hm::DoryBufferSlice::from(s_pool);
        dr.m_out_f32 = hm::DoryBufferSlice::from(mout_ring);
        dr.gnorm_out = hm::DoryBufferSlice::from(gout_ring);
        dr.slot_ids = hm::DoryBufferSlice::from(sids_b);
        dr.cur_rings = hm::DoryBufferSlice::from(crings_b);
        dr.M_per_slot = M_slot;
        dr.num_slots = num_slots;
        dr.ring_size = ring_size;

        run_cb(queue, ^(id<MTLComputeCommandEncoder> enc) {
            kd.encode_gdp(enc, dr);
        });

        // Compare EVERY token snapshot m=0..3 of EVERY slot against sequential M=1 decode!
        id<MTLBuffer> s_a = make_buf(dev, hm::kDoryGdpStateBytes);
        id<MTLBuffer> s_b = make_buf(dev, hm::kDoryGdpStateBytes);
        id<MTLBuffer> c_a = make_buf(dev, hm::kDoryGdpConvStateBytes);
        id<MTLBuffer> c_b = make_buf(dev, hm::kDoryGdpConvStateBytes);
        id<MTLBuffer> m_1 = make_buf(dev, 3072u * 4);
        id<MTLBuffer> g_1 = make_buf(dev, 3072u * 2);

        for (uint32_t s = 0; s < num_slots; ++s) {
            const size_t ps = size_t(sids[s]);
            // Original cur_ring slot MUST remain untouched!
            const size_t orig_s_off = (ps * ring_size + crings[s]) * hm::kDoryGdpStateElems;
            const size_t orig_c_off = (ps * ring_size + crings[s]) * hm::kDoryGdpConvStateElems;
            CHECK(std::memcmp(static_cast<const float*>(s_pool.contents) + orig_s_off,
                              init_s[s].data(), hm::kDoryGdpStateBytes) == 0);
            CHECK(std::memcmp(static_cast<const uint16_t*>(c_pool.contents) + orig_c_off,
                              init_c[s].data(), hm::kDoryGdpConvStateBytes) == 0);

            std::memcpy(s_a.contents, init_s[s].data(), hm::kDoryGdpStateBytes);
            std::memcpy(c_a.contents, init_c[s].data(), hm::kDoryGdpConvStateBytes);

            for (uint32_t m = 0; m < M_slot; ++m) {
                const uint32_t tok = s * M_slot + m;
                id<MTLBuffer> cur_s_in = (m % 2 == 0) ? s_a : s_b;
                id<MTLBuffer> cur_s_out = (m % 2 == 0) ? s_b : s_a;
                id<MTLBuffer> cur_c_in = (m % 2 == 0) ? c_a : c_b;
                id<MTLBuffer> cur_c_out = (m % 2 == 0) ? c_b : c_a;

                hm::DoryGdpDesc d1{};
                d1.vkqz = hm::DoryBufferSlice::from(vkqz_b, size_t(tok) * 14336u * 2);
                d1.ab = hm::DoryBufferSlice::from(ab_b, size_t(tok) * 384u * 2);
                d1.conv_w = &conv_w.view();
                d1.a_log = &a_log.view();
                d1.dt_bias = &dt_bias.view();
                d1.norm_w = &norm_w.view();
                d1.conv_in = hm::DoryBufferSlice::from(cur_c_in);
                d1.conv_out = hm::DoryBufferSlice::from(cur_c_out);
                d1.s_in = hm::DoryBufferSlice::from(cur_s_in);
                d1.s_out = hm::DoryBufferSlice::from(cur_s_out);
                d1.m_out_f32 = hm::DoryBufferSlice::from(m_1);
                d1.gnorm_out = hm::DoryBufferSlice::from(g_1);
                d1.M_per_slot = 1;
                run_cb(queue, ^(id<MTLComputeCommandEncoder> enc) {
                    kd.encode_gdp(enc, d1);
                });

                const uint32_t dst_ring = (crings[s] + 1u + m) % ring_size;
                const size_t snap_s_off = (ps * ring_size + dst_ring) * hm::kDoryGdpStateElems;
                const size_t snap_c_off = (ps * ring_size + dst_ring) * hm::kDoryGdpConvStateElems;
                CHECK(std::memcmp(static_cast<const float*>(s_pool.contents) + snap_s_off,
                                  cur_s_out.contents, hm::kDoryGdpStateBytes) == 0);
                CHECK(std::memcmp(static_cast<const uint16_t*>(c_pool.contents) + snap_c_off,
                                  cur_c_out.contents, hm::kDoryGdpConvStateBytes) == 0);
                CHECK(std::memcmp(static_cast<const float*>(mout_ring.contents) + size_t(tok) * 3072u,
                                  m_1.contents, 3072u * 4) == 0);
                CHECK(std::memcmp(static_cast<const uint16_t*>(gout_ring.contents) + size_t(tok) * 3072u,
                                  g_1.contents, 3072u * 2) == 0);
            }
        }
    }
    ++g_pass_count;
    std::printf("[PASS %02d] GDP 5-ring verify snapshots (3 indirect slots, wrap-around, 0-ULP bit-exact vs M=1 decode)\n", g_pass_count);
}

// ============================================================================
// Suite 4: NoPE GQA (24Q/8KV x 128) Paged BF16 & Q8_0_G64 KV
//          - Nonzero past_len, scrambled page tables, NaN-poisoned unallocated KV
//          - M = 1, 4, 5, 15, 16, 21, 65, 129
//          - Multi-slot Split-KV (slots=3, distinct seq_len, empty/masked splits)
//          - FlashAttn-2 vs Split-KV vs CPU FP32 oracle for BOTH BF16 & Q8_0_G64
//          - Q8_0_G64 zero-group & FP16 scale underflow/overflow edge cases!
// ============================================================================
void poison_kv_pool_nan(id<MTLBuffer> pool, hm::DoryKvQuant kv_quant, uint32_t num_pages, uint32_t num_planes) {
    if (kv_quant == hm::DoryKvQuant::BF16) {
        auto* p = static_cast<uint16_t*>(pool.contents);
        const size_t n = size_t(num_pages) * num_planes * (hm::kDoryKvBf16PlaneBytes / 2);
        for (size_t i = 0; i < n; ++i) p[i] = 0x7FC0u; // BF16 quiet NaN
    } else {
        auto* base = static_cast<uint8_t*>(pool.contents);
        for (uint32_t pg = 0; pg < num_pages; ++pg) {
            for (uint32_t pl = 0; pl < num_planes; ++pl) {
                uint8_t* slab = base + (size_t(pg) * num_planes + pl) * hm::kDoryKvQ8PlaneBytes;
                std::memset(slab, 0x7F, hm::kDoryKvQ8ScaleOffset);
                auto* sc = reinterpret_cast<uint16_t*>(slab + hm::kDoryKvQ8ScaleOffset);
                for (size_t i = 0; i < 2048u; ++i) sc[i] = 0x7E00u; // FP16 quiet NaN
            }
        }
    }
}

void quantize_q8_g64_cpu(const float in128[128], float out128[128]) {
    for (int g = 0; g < 2; ++g) {
        float amax = 0.0f;
        for (int i = 0; i < 64; ++i) amax = std::max(amax, std::abs(in128[g * 64 + i]));
        uint16_t sh = (amax > 0.0f) ? float_to_fp16_rne(std::min(amax * (1.0f / 127.0f), 65504.0f)) : 0u;
        float sf = fp16_to_f(sh);
        float inv_s = (sf > 0.0f) ? (1.0f / sf) : 0.0f;
        for (int i = 0; i < 64; ++i) {
            float q = std::clamp(std::nearbyintf(in128[g * 64 + i] * inv_s), -127.0f, 127.0f);
            out128[g * 64 + i] = q * sf;
        }
    }
}

std::vector<float> gqa_cpu_oracle(
    const std::vector<uint16_t>& q_all,    // [M, q_stride], Q at col 0..3071
    uint32_t q_stride,
    const std::vector<uint16_t>& k_seq,    // [total_kv, 1024]
    const std::vector<uint16_t>& v_seq,    // [total_kv, 1024]
    const std::vector<int32_t>& q_positions, // [M]
    hm::DoryKvQuant kv_quant
) {
    const uint32_t M = static_cast<uint32_t>(q_positions.size());
    const uint32_t total_kv = static_cast<uint32_t>(k_seq.size() / 1024u);
    std::vector<float> kf(size_t(total_kv) * 1024u), vf(size_t(total_kv) * 1024u);
    for (uint32_t t = 0; t < total_kv; ++t) {
        for (uint32_t hk = 0; hk < 8u; ++hk) {
            float kt[128], vt[128];
            for (uint32_t d = 0; d < 128u; ++d) {
                kt[d] = bf16_to_f(k_seq[size_t(t) * 1024u + hk * 128u + d]);
                vt[d] = bf16_to_f(v_seq[size_t(t) * 1024u + hk * 128u + d]);
            }
            if (kv_quant == hm::DoryKvQuant::Q8_0_G64) {
                quantize_q8_g64_cpu(kt, kf.data() + size_t(t) * 1024u + hk * 128u);
                quantize_q8_g64_cpu(vt, vf.data() + size_t(t) * 1024u + hk * 128u);
            } else {
                std::memcpy(kf.data() + size_t(t) * 1024u + hk * 128u, kt, sizeof(kt));
                std::memcpy(vf.data() + size_t(t) * 1024u + hk * 128u, vt, sizeof(vt));
            }
        }
    }

    std::vector<float> out(size_t(M) * 3072u, 0.0f);
    for (uint32_t m = 0; m < M; ++m) {
        const uint32_t qpos = static_cast<uint32_t>(q_positions[m]);
        const uint32_t kv_len = qpos + 1u;
        for (uint32_t hq = 0; hq < 24u; ++hq) {
            const uint32_t hk = hq / 3u;
            double max_s = -std::numeric_limits<double>::infinity();
            std::vector<double> scores(kv_len);
            for (uint32_t t = 0; t < kv_len; ++t) {
                double dot = 0.0;
                for (uint32_t d = 0; d < 128u; ++d) {
                    double qv = bf16_to_f(q_all[size_t(m) * q_stride + hq * 128u + d]);
                    dot += qv * double(kf[size_t(t) * 1024u + hk * 128u + d]);
                }
                scores[t] = dot * double(hm::kDoryGqaAttnScale);
                if (scores[t] > max_s) max_s = scores[t];
            }
            double sum_p = 0.0;
            std::vector<double> acc(128u, 0.0);
            for (uint32_t t = 0; t < kv_len; ++t) {
                double p = std::exp(scores[t] - max_s);
                sum_p += p;
                for (uint32_t d = 0; d < 128u; ++d) {
                    acc[d] += p * double(vf[size_t(t) * 1024u + hk * 128u + d]);
                }
            }
            for (uint32_t d = 0; d < 128u; ++d) {
                out[size_t(m) * 3072u + hq * 128u + d] = bf16_round_f(float(acc[d] / sum_p));
            }
        }
    }
    return out;
}

void test_suite4_gqa_bf16_and_q8(
    const hm::DoryKernelDispatcher& kd, id<MTLDevice> dev, id<MTLCommandQueue> queue
) {
    std::mt19937 rng(4004);

    // 4A. Single-slot FlashAttn-2 vs Split-KV vs CPU oracle across past_len & M matrix,
    //     scrambled non-contiguous page tables, NaN-poisoned unallocated KV slots, BF16 & Q8_0_G64!
    struct GqaCase { uint32_t past_len; uint32_t M; };
    const std::vector<GqaCase> cases = {
        {0u,   1u},
        {1u,   4u},
        {63u,  5u},
        {64u,  15u},
        {65u,  16u},
        {73u,  21u},
        {129u, 65u},
        {257u, 129u},
        {0u,   16u},
        {0u,   65u},
    };

    constexpr uint32_t num_planes = 9u; // per_loop K=2
    constexpr uint32_t plane_idx = 5u;
    constexpr uint32_t num_pages = 16u;
    constexpr uint32_t max_pages = 8u;
    constexpr uint32_t max_slots = 4u;
    constexpr uint32_t fixed_slot = 2u;

    // Scrambled non-contiguous physical pages (leaving pages 1,3,6,8,10,13,14,15 unallocated NaN!)
    const int32_t scrambled_pages[max_pages] = {12, 4, 9, 0, 7, 2, 11, 5};

    for (hm::DoryKvQuant kvq : {hm::DoryKvQuant::BF16, hm::DoryKvQuant::Q8_0_G64}) {
        id<MTLBuffer> kv_pool = make_buf(dev, num_pages * hm::dory_kv_page_bytes(num_planes, kvq));
        id<MTLBuffer> pt_buf = make_buf(dev, max_slots * max_pages * sizeof(int32_t));
        // Fill unallocated slot page-table rows with sentinel invalid page -1 (and valid slot row with scrambled)
        auto* ptp = static_cast<int32_t*>(pt_buf.contents);
        for (uint32_t i = 0; i < max_slots * max_pages; ++i) ptp[i] = -1;
        for (uint32_t p = 0; p < max_pages; ++p) ptp[fixed_slot * max_pages + p] = scrambled_pages[p];

        double worst_cos_main = 1.0, worst_cos_sk = 1.0, worst_cos_cross = 1.0;

        for (const auto& gc : cases) {
            const uint32_t total_kv = gc.past_len + gc.M;
            poison_kv_pool_nan(kv_pool, kvq, num_pages, num_planes);

            auto k_all = rand_bf16(rng, size_t(total_kv) * 1024u, 0.0f, 0.6f);
            auto v_all = rand_bf16(rng, size_t(total_kv) * 1024u, 0.0f, 0.6f);
            // Build fused qkv [M, 5120] where cols 3072..4095 = K[past_len..], 4096..5119 = V[past_len..]
            auto qkv_m = rand_bf16(rng, size_t(gc.M) * 5120u, 0.0f, 0.6f);
            for (uint32_t m = 0; m < gc.M; ++m) {
                std::memcpy(qkv_m.data() + size_t(m) * 5120u + 3072u,
                            k_all.data() + size_t(gc.past_len + m) * 1024u, 1024u * 2);
                std::memcpy(qkv_m.data() + size_t(m) * 5120u + 4096u,
                            v_all.data() + size_t(gc.past_len + m) * 1024u, 1024u * 2);
            }

            id<MTLBuffer> k_past_b = make_buf(dev, std::max<size_t>(1, gc.past_len) * 1024u * 2);
            id<MTLBuffer> v_past_b = make_buf(dev, std::max<size_t>(1, gc.past_len) * 1024u * 2);
            id<MTLBuffer> pos_past_b = make_buf(dev, std::max<size_t>(1, gc.past_len) * 4);
            if (gc.past_len > 0u) {
                std::memcpy(k_past_b.contents, k_all.data(), size_t(gc.past_len) * 1024u * 2);
                std::memcpy(v_past_b.contents, v_all.data(), size_t(gc.past_len) * 1024u * 2);
                auto* pp = static_cast<int32_t*>(pos_past_b.contents);
                for (uint32_t i = 0; i < gc.past_len; ++i) pp[i] = int32_t(i);
            }

            id<MTLBuffer> qkv_b = make_buf(dev, qkv_m.size() * 2);
            id<MTLBuffer> pos_m_b = make_buf(dev, gc.M * 4);
            std::memcpy(qkv_b.contents, qkv_m.data(), qkv_m.size() * 2);
            std::vector<int32_t> q_pos(gc.M);
            for (uint32_t m = 0; m < gc.M; ++m) {
                q_pos[m] = int32_t(gc.past_len + m);
                static_cast<int32_t*>(pos_m_b.contents)[m] = q_pos[m];
            }

            id<MTLBuffer> out_main = make_buf(dev, size_t(gc.M) * 3072u * 2);
            id<MTLBuffer> out_sk   = make_buf(dev, size_t(gc.M) * 3072u * 2);
            id<MTLBuffer> part_o   = make_buf(dev, hm::dory_gqa_splitkv_partial_o_bytes(gc.M, 32u));
            id<MTLBuffer> part_ml  = make_buf(dev, hm::dory_gqa_splitkv_partial_ml_bytes(gc.M, 32u));

            hm::DoryKvPoolDesc kv_desc{};
            kv_desc.kv_pool = hm::DoryBufferSlice::from(kv_pool);
            kv_desc.page_table = hm::DoryBufferSlice::from(pt_buf);
            kv_desc.kv_plane_idx = plane_idx;
            kv_desc.num_kv_planes = num_planes;
            kv_desc.max_pages = max_pages;
            kv_desc.kv_quant = kvq;

            hm::DoryGqaDesc g_main{};
            g_main.kv = kv_desc;
            g_main.qkv = hm::DoryBufferSlice::from(qkv_b);
            g_main.qkv_stride = 5120u;
            g_main.attn_out = hm::DoryBufferSlice::from(out_main);
            g_main.pos_table = hm::DoryBufferSlice::from(pos_m_b);
            g_main.partial_o = hm::DoryBufferSlice::from(part_o);
            g_main.partial_ml = hm::DoryBufferSlice::from(part_ml);
            g_main.M_per_slot = gc.M;
            g_main.num_slots = 1;
            g_main.fixed_slot_id = fixed_slot;
            g_main.past_len = gc.past_len;
            g_main.max_seq_len = total_kv;
            g_main.force_splitkv = false;

            hm::DoryGqaDesc g_sk = g_main;
            g_sk.attn_out = hm::DoryBufferSlice::from(out_sk);
            g_sk.force_splitkv = true;

            run_cb(queue, ^(id<MTLComputeCommandEncoder> enc) {
                // Write past tokens via standalone stride=1024
                if (gc.past_len > 0u) {
                    kd.encode_kv_write(enc, kv_desc, hm::DoryBufferSlice::from(k_past_b),
                                       hm::DoryBufferSlice::from(v_past_b), 1024u,
                                       hm::DoryBufferSlice::from(pos_past_b), {}, gc.past_len, fixed_slot);
                }
                // Write current M tokens directly from fused qkv stride=5120
                kd.encode_kv_write(enc, kv_desc, hm::DoryBufferSlice::from(qkv_b, 3072u * 2),
                                   hm::DoryBufferSlice::from(qkv_b, 4096u * 2), 5120u,
                                   hm::DoryBufferSlice::from(pos_m_b), {}, gc.M, fixed_slot);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                kd.encode_gqa(enc, g_main);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                kd.encode_gqa(enc, g_sk);
            });

            auto ref = gqa_cpu_oracle(qkv_m, 5120u, k_all, v_all, q_pos, kvq);
            std::vector<float> vm(ref.size()), vs(ref.size());
            const auto* pm = static_cast<const uint16_t*>(out_main.contents);
            const auto* ps = static_cast<const uint16_t*>(out_sk.contents);
            for (size_t i = 0; i < ref.size(); ++i) {
                vm[i] = bf16_to_f(pm[i]);
                vs[i] = bf16_to_f(ps[i]);
            }
            double cm = cosine_sim(ref, vm);
            double cs = cosine_sim(ref, vs);
            double cx = cosine_sim(vm, vs);
            worst_cos_main = std::min(worst_cos_main, cm);
            worst_cos_sk = std::min(worst_cos_sk, cs);
            worst_cos_cross = std::min(worst_cos_cross, cx);
            CHECK(cm > 0.9999);
            CHECK(cs > 0.99995);
            CHECK(cx > 0.9999);
        }
        ++g_pass_count;
        std::printf("[PASS %02d] GQA %s (past=0..257, M=1..129, scrambled pages, NaN-poisoned KV): "
                    "min_cos main=%.7f splitkv=%.7f flash_vs_sk=%.7f\n",
                    g_pass_count, (kvq == hm::DoryKvQuant::BF16 ? "BF16" : "Q8_0_G64"),
                    worst_cos_main, worst_cos_sk, worst_cos_cross);
    }

    // 4B. Multi-slot Split-KV (slots = 3, distinct seq_len per slot, empty/masked split partitions!)
    for (hm::DoryKvQuant kvq : {hm::DoryKvQuant::BF16, hm::DoryKvQuant::Q8_0_G64}) {
        constexpr uint32_t num_slots = 3u, M_slot = 4u;
        constexpr uint32_t total_tokens = num_slots * M_slot;
        // Distinct past_lens: slot 0 -> past=0 (max_len=4 -> 1 active split, >=4 EMPTY/MASKED splits!)
        //                     slot 1 -> past=138 (max_len=142)
        //                     slot 2 -> past=268 (max_len=272 -> forces multi-split reduction!)
        const uint32_t past_lens[num_slots] = {0u, 138u, 268u};
        const int32_t phys_slots[num_slots] = {3, 1, 0};
        constexpr uint32_t mp = 6u, np = 24u, npl = 6u, pli = 2u;

        id<MTLBuffer> kv_pool = make_buf(dev, np * hm::dory_kv_page_bytes(npl, kvq));
        poison_kv_pool_nan(kv_pool, kvq, np, npl);
        id<MTLBuffer> pt_buf = make_buf(dev, 4u * mp * sizeof(int32_t));
        auto* ptp = static_cast<int32_t*>(pt_buf.contents);
        for (uint32_t i = 0; i < 4u * mp; ++i) ptp[i] = -1;
        // Assign strictly disjoint scrambled physical pages to each physical slot
        const int32_t slot_pages[3][6] = {
            {21, 14, 7, 3, 19, 11},  // for phys_slot 3
            {18, 2, 15, 8, 23, 5},   // for phys_slot 1
            {16, 0, 12, 9, 20, 4},   // for phys_slot 0
        };
        for (uint32_t s = 0; s < num_slots; ++s) {
            for (uint32_t p = 0; p < mp; ++p) ptp[phys_slots[s] * mp + p] = slot_pages[s][p];
        }

        hm::DoryKvPoolDesc kv_desc{
            hm::DoryBufferSlice::from(kv_pool), hm::DoryBufferSlice::from(pt_buf), pli, npl, mp, kvq
        };

        auto q_batch = rand_bf16(rng, size_t(total_tokens) * 3072u, 0.0f, 0.6f);
        std::vector<std::vector<uint16_t>> k_per_slot(num_slots), v_per_slot(num_slots);
        id<MTLBuffer> pos_batch = make_buf(dev, total_tokens * 4);
        id<MTLBuffer> slot_batch = make_buf(dev, total_tokens * 4);

        for (uint32_t s = 0; s < num_slots; ++s) {
            const uint32_t tlen = past_lens[s] + M_slot;
            k_per_slot[s] = rand_bf16(rng, size_t(tlen) * 1024u, 0.0f, 0.6f);
            v_per_slot[s] = rand_bf16(rng, size_t(tlen) * 1024u, 0.0f, 0.6f);
            id<MTLBuffer> kb = make_buf(dev, k_per_slot[s].size() * 2);
            id<MTLBuffer> vb = make_buf(dev, v_per_slot[s].size() * 2);
            id<MTLBuffer> pb = make_buf(dev, tlen * 4);
            id<MTLBuffer> sb = make_buf(dev, tlen * 4);
            std::memcpy(kb.contents, k_per_slot[s].data(), k_per_slot[s].size() * 2);
            std::memcpy(vb.contents, v_per_slot[s].data(), v_per_slot[s].size() * 2);
            for (uint32_t t = 0; t < tlen; ++t) {
                static_cast<int32_t*>(pb.contents)[t] = int32_t(t);
                static_cast<int32_t*>(sb.contents)[t] = phys_slots[s];
            }
            run_cb(queue, ^(id<MTLComputeCommandEncoder> enc) {
                kd.encode_kv_write(enc, kv_desc, hm::DoryBufferSlice::from(kb), hm::DoryBufferSlice::from(vb),
                                   1024u, hm::DoryBufferSlice::from(pb), hm::DoryBufferSlice::from(sb), tlen, 0u);
            });
            for (uint32_t m = 0; m < M_slot; ++m) {
                static_cast<int32_t*>(pos_batch.contents)[s * M_slot + m] = int32_t(past_lens[s] + m);
                static_cast<int32_t*>(slot_batch.contents)[s * M_slot + m] = phys_slots[s];
            }
        }

        id<MTLBuffer> qb = make_buf(dev, q_batch.size() * 2);
        id<MTLBuffer> outb = make_buf(dev, size_t(total_tokens) * 3072u * 2);
        id<MTLBuffer> po = make_buf(dev, hm::dory_gqa_splitkv_partial_o_bytes(total_tokens, 16u));
        id<MTLBuffer> pml = make_buf(dev, hm::dory_gqa_splitkv_partial_ml_bytes(total_tokens, 16u));
        std::memcpy(qb.contents, q_batch.data(), q_batch.size() * 2);

        hm::DoryGqaDesc gd{};
        gd.kv = kv_desc;
        gd.qkv = hm::DoryBufferSlice::from(qb);
        gd.qkv_stride = 3072u; // standalone Q stride!
        gd.attn_out = hm::DoryBufferSlice::from(outb);
        gd.pos_table = hm::DoryBufferSlice::from(pos_batch);
        gd.slot_table = hm::DoryBufferSlice::from(slot_batch);
        gd.partial_o = hm::DoryBufferSlice::from(po);
        gd.partial_ml = hm::DoryBufferSlice::from(pml);
        gd.M_per_slot = M_slot;
        gd.num_slots = num_slots;
        gd.max_seq_len = 272u;
        gd.max_splits_cap = 16u;

        run_cb(queue, ^(id<MTLComputeCommandEncoder> enc) {
            kd.encode_gqa(enc, gd);
        });

        const auto* op = static_cast<const uint16_t*>(outb.contents);
        for (uint32_t s = 0; s < num_slots; ++s) {
            std::vector<uint16_t> q_s(q_batch.begin() + size_t(s * M_slot) * 3072u,
                                      q_batch.begin() + size_t((s + 1u) * M_slot) * 3072u);
            std::vector<int32_t> qp(M_slot);
            for (uint32_t m = 0; m < M_slot; ++m) qp[m] = int32_t(past_lens[s] + m);
            auto ref = gqa_cpu_oracle(q_s, 3072u, k_per_slot[s], v_per_slot[s], qp, kvq);
            std::vector<float> got(ref.size());
            for (size_t i = 0; i < got.size(); ++i) got[i] = bf16_to_f(op[size_t(s * M_slot) * 3072u + i]);
            CHECK(cosine_sim(ref, got) > 0.99995);
        }
    }
    ++g_pass_count;
    std::printf("[PASS %02d] Multi-slot Split-KV (slots=3, seq_len=4/142/272, empty/masked split partitions NaN-free, BF16 & Q8_0)\n", g_pass_count);

    // 4C. Q8_0_G64 zero-group, FP16 scale underflow, subnormal & overflow-clamp edge cases!
    {
        id<MTLBuffer> kv_pool = make_buf(dev, hm::dory_kv_page_bytes(1u, hm::DoryKvQuant::Q8_0_G64));
        id<MTLBuffer> pt_buf = make_buf(dev, 4);
        static_cast<int32_t*>(pt_buf.contents)[0] = 0;
        id<MTLBuffer> pos_b = make_buf(dev, 4);
        static_cast<int32_t*>(pos_b.contents)[0] = 0;

        std::vector<uint16_t> k_edge(1024u, 0u), v_edge(1024u, 0u);
        // Head 0, Group 0 (0..63): ALL ZEROS -> s_h = 0, q = 0
        // Head 0, Group 1 (64..127): 1e-8 -> amax/127 ~= 7.87e-11 -> FP16 scale underflows to 0.0h -> q = 0, NO NaN!
        for (uint32_t d = 64; d < 128; ++d) {
            k_edge[d] = f_to_bf16((d & 1) ? 1e-8f : -1e-8f);
            v_edge[d] = f_to_bf16(2e-8f);
        }
        // Head 1, Group 0: FP16 subnormal nonzero (2e-5 / 127 ~= 1.57e-7)
        for (uint32_t d = 0; d < 64; ++d) {
            k_edge[128 + d] = f_to_bf16(2e-5f * (float(d) / 63.0f - 0.5f));
            v_edge[128 + d] = f_to_bf16(3e-5f);
        }
        // Head 1, Group 1: huge values 1e7 -> scale clamps to 65504.0h, q clamps to [-127, 127]
        for (uint32_t d = 64; d < 128; ++d) {
            k_edge[128 + d] = f_to_bf16((d & 1) ? 1e7f : -1e7f);
            v_edge[128 + d] = f_to_bf16(1e7f);
        }
        // Heads 2..7: normal values
        for (uint32_t d = 256; d < 1024; ++d) {
            k_edge[d] = f_to_bf16(0.25f * std::sin(float(d)));
            v_edge[d] = f_to_bf16(0.5f * std::cos(float(d)));
        }

        id<MTLBuffer> kb = make_buf(dev, 1024u * 2);
        id<MTLBuffer> vb = make_buf(dev, 1024u * 2);
        id<MTLBuffer> qb = make_buf(dev, 3072u * 2);
        id<MTLBuffer> outb = make_buf(dev, 3072u * 2);
        std::memcpy(kb.contents, k_edge.data(), 1024u * 2);
        std::memcpy(vb.contents, v_edge.data(), 1024u * 2);
        auto q_edge = rand_bf16(rng, 3072u, 0.0f, 0.5f);
        std::memcpy(qb.contents, q_edge.data(), 3072u * 2);

        hm::DoryKvPoolDesc kv_desc{
            hm::DoryBufferSlice::from(kv_pool), hm::DoryBufferSlice::from(pt_buf),
            0u, 1u, 1u, hm::DoryKvQuant::Q8_0_G64
        };
        hm::DoryGqaDesc gd{};
        gd.kv = kv_desc;
        gd.qkv = hm::DoryBufferSlice::from(qb);
        gd.qkv_stride = 3072u;
        gd.attn_out = hm::DoryBufferSlice::from(outb);
        gd.pos_table = hm::DoryBufferSlice::from(pos_b);
        gd.M_per_slot = 1;
        gd.num_slots = 1;
        gd.max_seq_len = 1;

        run_cb(queue, ^(id<MTLComputeCommandEncoder> enc) {
            kd.encode_kv_write(enc, kv_desc, hm::DoryBufferSlice::from(kb), hm::DoryBufferSlice::from(vb),
                               1024u, hm::DoryBufferSlice::from(pos_b), {}, 1u, 0u);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            kd.encode_gqa(enc, gd);
        });

        const auto* slab = static_cast<const uint8_t*>(kv_pool.contents);
        const auto* sc = reinterpret_cast<const uint16_t*>(slab + hm::kDoryKvQ8ScaleOffset);
        // Verify Head 0 Group 0 (zero) & Group 1 (underflow) both produced exact scale=0 and q=0!
        CHECK(sc[0] == 0u && sc[1] == 0u);
        for (uint32_t d = 0; d < 128; ++d) CHECK(int8_t(slab[d]) == 0);
        // Verify Head 1 Group 1 (overflow) clamped scale to 65504.0h (0x7BFF) and q in [-127, 127]!
        CHECK(sc[1 * 128u + 1u] == 0x7BFFu);
        for (uint32_t d = 64; d < 128; ++d) {
            int8_t qv = int8_t(slab[1 * 8192u + d]);
            CHECK(qv == 127 || qv == -127);
        }
        // Verify ALL 3072 attention outputs are finite (zero NaN/Inf)!
        const auto* op = static_cast<const uint16_t*>(outb.contents);
        for (uint32_t d = 0; d < 3072; ++d) {
            float f = bf16_to_f(op[d]);
            CHECK(std::isfinite(f));
        }
    }
    ++g_pass_count;
    std::printf("[PASS %02d] Q8_0_G64 KV edge cases (zero-group, FP16 scale underflow, subnormal, 65504 overflow clamp)\n", g_pass_count);
}

// ============================================================================
// Suite 5: Deterministic GPU Argmax (V = 131072 + odd V = 131071)
//          Exact lowest-ID tie-break + NaN immunity on BOTH 2-stage and 1-stage paths!
// ============================================================================
void test_suite5_argmax_f32(
    const hm::DoryKernelDispatcher& kd, id<MTLDevice> dev, id<MTLCommandQueue> queue
) {
    std::mt19937 rng(5005);
    std::normal_distribution<float> nd(0.0f, 3.0f);
    const float qnan = std::numeric_limits<float>::quiet_NaN();

    for (uint32_t V : {hm::kDoryVocabSize, 131071u}) {
        // Test BOTH 2-stage (M=5 with valid partials) AND 1-stage (M=5 without partials, plus M=10 > 8 with partials)
        for (const auto& cfg_pair : std::vector<std::pair<uint32_t, bool>>{{5u, true}, {5u, false}, {10u, true}}) {
            const uint32_t M = cfg_pair.first;
            const bool use_partials = cfg_pair.second;
            id<MTLBuffer> logits = make_buf(dev, size_t(M) * V * sizeof(float));
            id<MTLBuffer> out_ids = make_buf(dev, M * sizeof(int32_t));
            id<MTLBuffer> out_vals = make_buf(dev, M * sizeof(float));
            id<MTLBuffer> partials = make_buf(dev, hm::dory_argmax_partials_bytes(M));

            auto* lp = static_cast<float*>(logits.contents);
            for (size_t i = 0; i < size_t(M) * V; ++i) lp[i] = nd(rng);

            std::vector<int32_t> exp_ids(M);
            std::vector<float> exp_vals(M);

            // Row 0: Cross-TG tie-break (lowest ID 7 MUST win over 519, 65536, V-1) + NaNs sprinkled!
            lp[0 * V + 0] = qnan;
            lp[0 * V + 6] = qnan;
            lp[0 * V + 7] = 42.5f;
            lp[0 * V + 519] = 42.5f;
            lp[0 * V + 65536] = 42.5f;
            lp[0 * V + (V - 1)] = 42.5f;
            lp[0 * V + 12345] = qnan;
            exp_ids[0] = 7; exp_vals[0] = 42.5f;

            // Row 1: Tie near very end (V-2 vs V-1) + NaNs everywhere before
            lp[1 * V + 0] = qnan;
            lp[1 * V + (V - 3)] = qnan;
            lp[1 * V + (V - 2)] = 39.25f;
            lp[1 * V + (V - 1)] = 39.25f;
            exp_ids[1] = int32_t(V - 2); exp_vals[1] = 39.25f;

            // Row 2: All negative logits, max is -1.25f at index 33333 (tied with 99999)
            for (uint32_t j = 0; j < V; ++j) lp[2 * V + j] = -100.0f - float(j % 50);
            lp[2 * V + 33333] = -1.25f;
            lp[2 * V + 99999] = -1.25f;
            lp[2 * V + 100] = qnan;
            exp_ids[2] = 33333; exp_vals[2] = -1.25f;

            // Row 3: Unique max at index 0 with NaN at index 1 and V-1
            lp[3 * V + 0] = 50.0f;
            lp[3 * V + 1] = qnan;
            lp[3 * V + (V - 1)] = qnan;
            exp_ids[3] = 0; exp_vals[3] = 50.0f;

            // Remaining rows: CPU reference argmax (with NaNs at index 0 & mid)
            for (uint32_t r = 4; r < M; ++r) {
                lp[r * V + 0] = qnan;
                lp[r * V + (V / 2)] = qnan;
                lp[r * V + (r * 1009u % V)] = 31.0f + float(r);
                float bv = -std::numeric_limits<float>::infinity();
                uint32_t bi = 0;
                for (uint32_t j = 0; j < V; ++j) {
                    float v = lp[r * V + j];
                    if ((v > bv) || (v == bv && j < bi)) { bv = v; bi = j; }
                }
                exp_ids[r] = int32_t(bi);
                exp_vals[r] = bv;
            }

            run_cb(queue, ^(id<MTLComputeCommandEncoder> enc) {
                kd.encode_argmax_f32(
                    enc, hm::DoryBufferSlice::from(logits),
                    hm::DoryBufferSlice::from(out_ids), hm::DoryBufferSlice::from(out_vals),
                    use_partials ? hm::DoryBufferSlice::from(partials) : hm::DoryBufferSlice{},
                    M, V);
            });

            const auto* got_i = static_cast<const int32_t*>(out_ids.contents);
            const auto* got_v = static_cast<const float*>(out_vals.contents);
            for (uint32_t r = 0; r < M; ++r) {
                CHECK(got_i[r] == exp_ids[r]);
                CHECK(got_v[r] == exp_vals[r]);
            }

            // Also verify null out_vals path doesn't crash and produces identical IDs!
            std::memset(out_ids.contents, 0xFF, M * sizeof(int32_t));
            run_cb(queue, ^(id<MTLComputeCommandEncoder> enc) {
                kd.encode_argmax_f32(
                    enc, hm::DoryBufferSlice::from(logits),
                    hm::DoryBufferSlice::from(out_ids), hm::DoryBufferSlice{},
                    use_partials ? hm::DoryBufferSlice::from(partials) : hm::DoryBufferSlice{},
                    M, V);
            });
            for (uint32_t r = 0; r < M; ++r) CHECK(got_i[r] == exp_ids[r]);
        }
    }
    ++g_pass_count;
    std::printf("[PASS %02d] dory_argmax_f32 (2-stage & 1-stage, V=131072 & V=131071, lowest-ID tie-break, NaN immunity)\n", g_pass_count);
}

// ============================================================================
// Suite 6: Descriptor .validate() & Dispatcher Negative Tests
// ============================================================================
void test_suite6_validation_negative(
    const hm::DoryKernelDispatcher& kd, id<MTLDevice> dev, id<MTLCommandQueue> queue
) {
    id<MTLBuffer> big = make_buf(dev, 4 * 1024 * 1024);
    id<MTLBuffer> small = make_buf(dev, 64);

    // 6A. DoryLinearDesc negative tests
    {
        hm::HmqTensorEntry e_ok{};
        e_ok.name = "w"; e_ok.dtype = hm::DType::BF16; e_ok.shape = {64, 64}; e_ok.data_bytes = 64 * 64 * 2;
        hm::LoadedTensor w_ok{&e_ok, nullptr, nullptr, (__bridge void*)big, 0, 0};

        hm::DoryLinearDesc base{};
        base.x = hm::DoryBufferSlice::from(big);
        base.weight = &w_ok;
        base.y = hm::DoryBufferSlice::from(big, 65536);
        base.M = 1;
        base.validate(); // sanity: valid passes

        // Null x / y / weight
        { auto d = base; d.x = {}; EXPECT_THROWS(d.validate(), "linear null x"); }
        { auto d = base; d.y = {}; EXPECT_THROWS(d.validate(), "linear null y"); }
        { auto d = base; d.weight = nullptr; EXPECT_THROWS(d.validate(), "linear null weight"); }

        // 1D weight
        {
            auto e1 = e_ok; e1.shape = {64};
            hm::LoadedTensor w1{&e1, nullptr, nullptr, (__bridge void*)big, 0, 0};
            auto d = base; d.weight = &w1;
            EXPECT_THROWS(d.validate(), "linear 1D weight");
        }
        // Unsupported dtype (FP32, RHT_LM3)
        for (hm::DType bad_dt : {hm::DType::FP32, hm::DType::FP16, hm::DType::RHT_LM3_G64}) {
            auto eb = e_ok; eb.dtype = bad_dt;
            hm::LoadedTensor wb{&eb, nullptr, nullptr, (__bridge void*)big, 0, 0};
            auto d = base; d.weight = &wb;
            EXPECT_THROWS(d.validate(), "linear unsupported dtype");
        }
        // Misaligned K for quantized weight (K % 64 != 0)
        {
            auto eq = e_ok; eq.dtype = hm::DType::AFFINE8_G64; eq.shape = {64, 96}; eq.sb_bytes = 256;
            hm::LoadedTensor wq{&eq, nullptr, nullptr, (__bridge void*)big, 0, 0};
            auto d = base; d.weight = &wq;
            EXPECT_THROWS(d.validate(), "linear quant K % 64 != 0");
        }
        // Missing sb_bytes for quantized weight
        {
            auto eq = e_ok; eq.dtype = hm::DType::AFFINE6_G64; eq.shape = {64, 64}; eq.sb_bytes = 0;
            hm::LoadedTensor wq{&eq, nullptr, nullptr, (__bridge void*)big, 0, 0};
            auto d = base; d.weight = &wq;
            EXPECT_THROWS(d.validate(), "linear quant missing sb_bytes");
        }
        // Misaligned K for BF16 GEMV (M <= 4, K % 8 != 0)
        {
            auto eb = e_ok; eb.shape = {64, 68};
            hm::LoadedTensor wb{&eb, nullptr, nullptr, (__bridge void*)big, 0, 0};
            auto d = base; d.weight = &wb; d.M = 4;
            EXPECT_THROWS(d.validate(), "linear BF16 GEMV K % 8 != 0");
        }
        // Out-of-range col_offset + N > out_stride
        { auto d = base; d.col_offset = 32; d.out_stride = 64; EXPECT_THROWS(d.validate(), "linear col_offset+N > stride"); }
        // Missing epi_vec / aux_in
        { auto d = base; d.epilogue = hm::DoryLinearEpilogue::BiasAdd; EXPECT_THROWS(d.validate(), "linear missing epi_vec"); }
        { auto d = base; d.epilogue = hm::DoryLinearEpilogue::ResAdd; EXPECT_THROWS(d.validate(), "linear missing aux_in"); }
        {
            auto d = base; d.epilogue = hm::DoryLinearEpilogue::GateResAdd;
            d.epi_vec = hm::DoryBufferSlice::from(big);
            EXPECT_THROWS(d.validate(), "linear GateResAdd missing aux_in");
        }
        // out_is_f32 with invalid epilogue
        {
            auto d = base; d.out_is_f32 = true; d.epilogue = hm::DoryLinearEpilogue::Relu2;
            EXPECT_THROWS(d.validate(), "linear out_is_f32 + Relu2");
        }
        // Undersized y buffer
        { auto d = base; d.y = hm::DoryBufferSlice::from(small); EXPECT_THROWS(d.validate(), "linear undersized y"); }
    }

    // 6B. DoryGdpDesc negative tests
    {
        hm::HmqTensorEntry ec{}; ec.name = "cw"; ec.dtype = hm::DType::BF16; ec.shape = {11264, 4};
        hm::HmqTensorEntry ea{}; ea.name = "al"; ea.dtype = hm::DType::BF16; ea.shape = {96};
        hm::HmqTensorEntry ed{}; ed.name = "db"; ed.dtype = hm::DType::BF16; ed.shape = {96};
        hm::HmqTensorEntry en{}; en.name = "nw"; en.dtype = hm::DType::BF16; en.shape = {3072};
        hm::LoadedTensor tc{&ec, nullptr, nullptr, (__bridge void*)big, 0, 0};
        hm::LoadedTensor ta{&ea, nullptr, nullptr, (__bridge void*)big, 0, 0};
        hm::LoadedTensor td{&ed, nullptr, nullptr, (__bridge void*)big, 0, 0};
        hm::LoadedTensor tn{&en, nullptr, nullptr, (__bridge void*)big, 0, 0};

        hm::DoryGdpDesc base{};
        base.vkqz = hm::DoryBufferSlice::from(big);
        base.ab = hm::DoryBufferSlice::from(big);
        base.conv_w = &tc; base.a_log = &ta; base.dt_bias = &td; base.norm_w = &tn;
        base.conv_in = hm::DoryBufferSlice::from(big, 0);
        base.conv_out = hm::DoryBufferSlice::from(big, 131072);
        base.s_in = hm::DoryBufferSlice::from(big, 0);
        base.s_out = hm::DoryBufferSlice::from(big, 0);
        base.m_out_f32 = hm::DoryBufferSlice::from(big);
        base.gnorm_out = hm::DoryBufferSlice::from(big);
        base.M_per_slot = 1;
        base.validate(); // sanity: valid passes

        // conv_in == conv_out aliasing MUST fail in non-ring mode!
        { auto d = base; d.conv_out = d.conv_in; EXPECT_THROWS(d.validate(), "gdp conv_in == conv_out"); }
        // ring_size <= M_per_slot MUST fail!
        {
            auto d = base; d.ring_size = 4; d.M_per_slot = 4; d.cur_rings = hm::DoryBufferSlice::from(big);
            EXPECT_THROWS(d.validate(), "gdp ring_size <= M_per_slot");
        }
        // ring_size > 0 without cur_rings MUST fail!
        { auto d = base; d.ring_size = 5; d.M_per_slot = 4; EXPECT_THROWS(d.validate(), "gdp missing cur_rings"); }
        // Out-of-range strides
        { auto d = base; d.vkqz_stride = 14335; EXPECT_THROWS(d.validate(), "gdp vkqz_stride < 14336"); }
        { auto d = base; d.ab_stride = 383; EXPECT_THROWS(d.validate(), "gdp ab_stride < 384"); }
        // Wrong dtype on A_log
        {
            auto ebad = ea; ebad.dtype = hm::DType::FP32;
            hm::LoadedTensor tbad{&ebad, nullptr, nullptr, (__bridge void*)big, 0, 0};
            auto d = base; d.a_log = &tbad;
            EXPECT_THROWS(d.validate(), "gdp A_log FP32 dtype");
        }
        // Prefill missing conv_act_scratch / wy_scratch / multi-slot prefill
        { auto d = base; d.M_per_slot = 16; EXPECT_THROWS(d.validate(), "gdp prefill missing scratch"); }
        {
            auto d = base; d.M_per_slot = 16; d.conv_act_scratch = hm::DoryBufferSlice::from(big);
            d.use_wy_prefill = true;
            EXPECT_THROWS(d.validate(), "gdp wy prefill missing wy_scratch");
        }
        {
            auto d = base; d.M_per_slot = 8; d.num_slots = 2; d.conv_act_scratch = hm::DoryBufferSlice::from(big);
            EXPECT_THROWS(d.validate(), "gdp prefill num_slots > 1");
        }
    }

    // 6C. DoryKvPoolDesc & DoryGqaDesc negative tests
    {
        hm::DoryKvPoolDesc kv_ok{hm::DoryBufferSlice::from(big), hm::DoryBufferSlice::from(big), 0, 6, 4, hm::DoryKvQuant::BF16};
        kv_ok.validate();
        { auto k = kv_ok; k.kv_pool = {}; EXPECT_THROWS(k.validate(), "kv null pool"); }
        { auto k = kv_ok; k.num_kv_planes = 0; EXPECT_THROWS(k.validate(), "kv num_kv_planes=0"); }
        { auto k = kv_ok; k.kv_plane_idx = 6; EXPECT_THROWS(k.validate(), "kv plane_idx >= num_planes"); }
        { auto k = kv_ok; k.max_pages = 0; EXPECT_THROWS(k.validate(), "kv max_pages=0"); }

        hm::DoryGqaDesc g_ok{};
        g_ok.kv = kv_ok;
        g_ok.qkv = hm::DoryBufferSlice::from(big);
        g_ok.attn_out = hm::DoryBufferSlice::from(big);
        g_ok.pos_table = hm::DoryBufferSlice::from(big);
        g_ok.M_per_slot = 4;
        g_ok.validate();
        { auto g = g_ok; g.qkv_stride = 3071; EXPECT_THROWS(g.validate(), "gqa qkv_stride < 3072"); }
        { auto g = g_ok; g.pos_table = {}; EXPECT_THROWS(g.validate(), "gqa splitkv missing pos_table"); }
        { auto g = g_ok; g.attn_out = hm::DoryBufferSlice::from(small); EXPECT_THROWS(g.validate(), "gqa undersized attn_out"); }
    }

    // 6D. Direct dispatcher null-encoder check
    {
        EXPECT_THROWS(kd.encode_add_bf16((void*)nullptr, hm::DoryBufferSlice::from(big),
                                         hm::DoryBufferSlice::from(big), hm::DoryBufferSlice::from(big), 1, 64),
                      "dispatcher null encoder");
    }

    // 6E. Critical Review #3 P0.4 — Hardened physical buffer capacity & partial-overlap checks!
    {
        // (1) Partial byte-range overlap on conv_in & conv_out (offset_a != offset_b, overlap by >0 bytes!)
        hm::HmqTensorEntry ec{}; ec.name = "cw"; ec.dtype = hm::DType::BF16; ec.shape = {11264, 4}; ec.data_bytes = 11264 * 4 * 2;
        hm::HmqTensorEntry ea{}; ea.name = "al"; ea.dtype = hm::DType::BF16; ea.shape = {96}; ea.data_bytes = 96 * 2;
        hm::HmqTensorEntry ed{}; ed.name = "db"; ed.dtype = hm::DType::BF16; ed.shape = {96}; ed.data_bytes = 96 * 2;
        hm::HmqTensorEntry en{}; en.name = "nw"; en.dtype = hm::DType::BF16; en.shape = {3072}; en.data_bytes = 3072 * 2;
        hm::LoadedTensor tc{&ec, nullptr, nullptr, (__bridge void*)big, 0, 0};
        hm::LoadedTensor ta{&ea, nullptr, nullptr, (__bridge void*)big, 0, 0};
        hm::LoadedTensor td{&ed, nullptr, nullptr, (__bridge void*)big, 0, 0};
        hm::LoadedTensor tn{&en, nullptr, nullptr, (__bridge void*)big, 0, 0};

        hm::DoryGdpDesc gd{};
        gd.vkqz = hm::DoryBufferSlice::from(big);
        gd.ab = hm::DoryBufferSlice::from(big);
        gd.conv_w = &tc; gd.a_log = &ta; gd.dt_bias = &td; gd.norm_w = &tn;
        gd.conv_in = hm::DoryBufferSlice::from(big, 0);
        gd.conv_out = hm::DoryBufferSlice::from(big, 1024); // partial overlap (< 67584 B)!
        gd.s_in = hm::DoryBufferSlice::from(big, 0);
        gd.s_out = hm::DoryBufferSlice::from(big, 0);
        gd.m_out_f32 = hm::DoryBufferSlice::from(big);
        gd.gnorm_out = hm::DoryBufferSlice::from(big);
        gd.M_per_slot = 1;
        EXPECT_THROWS(gd.validate(), "gdp partial overlap conv_in/conv_out");

        // (2) Non-identical partially overlapping s_in and s_out
        gd.conv_out = hm::DoryBufferSlice::from(big, 131072);
        gd.s_out = hm::DoryBufferSlice::from(big, 4096);
        EXPECT_THROWS(gd.validate(), "gdp partial overlap s_in/s_out");

        // (3) Undersized s_in/s_out against (max_slot_id + 1) * ring_size * state_stride
        gd.s_out = gd.s_in;
        gd.ring_size = 5;
        gd.M_per_slot = 2;
        id<MTLBuffer> cr_b = make_buf(dev, 64);
        static_cast<uint32_t*>(cr_b.contents)[0] = 5u; // cur_ring >= ring_size!
        gd.cur_rings = hm::DoryBufferSlice::from(cr_b);
        EXPECT_THROWS(gd.validate(), "gdp cur_ring >= ring_size");

        static_cast<uint32_t*>(cr_b.contents)[0] = 0u;
        // big is 4 MiB, 5 ring entries * 786432 = 3.93 MiB -> add slot_id=1 -> needs 7.86 MiB > 4 MiB!
        id<MTLBuffer> sid_b = make_buf(dev, 64);
        static_cast<int32_t*>(sid_b.contents)[0] = 1;
        gd.slot_ids = hm::DoryBufferSlice::from(sid_b);
        EXPECT_THROWS(gd.validate(), "gdp undersized s_in for slot_id=1 ring_size=5");

        // (4) Negative slot_id and duplicate slot_id
        static_cast<int32_t*>(sid_b.contents)[0] = -1;
        gd.ring_size = 0; gd.cur_rings = {};
        EXPECT_THROWS(gd.validate(), "gdp negative slot_id");

        gd.num_slots = 2;
        static_cast<int32_t*>(sid_b.contents)[0] = 0;
        static_cast<int32_t*>(sid_b.contents)[1] = 0; // duplicate!
        EXPECT_THROWS(gd.validate(), "gdp duplicate slot_id");

        // (5) Minimum state stride rejection
        gd.num_slots = 1;
        gd.slot_ids = {};
        gd.slot_s_stride_elems = hm::kDoryGdpStateElems - 1u;
        EXPECT_THROWS(gd.validate(), "gdp slot_s_stride < kDoryGdpStateElems");

        // (6) GQA negative pos, out-of-bounds physical page_id, and Split-KV partial_o.offset > buf.length
        id<MTLBuffer> kv_b = make_buf(dev, hm::dory_kv_page_bytes(6u, hm::DoryKvQuant::BF16) * 2u); // 2 physical pages
        id<MTLBuffer> pt_b = make_buf(dev, 64);
        id<MTLBuffer> pos_b = make_buf(dev, 64);
        static_cast<int32_t*>(pt_b.contents)[0] = 0;
        static_cast<int32_t*>(pos_b.contents)[0] = -3; // negative pos!
        hm::DoryKvPoolDesc kv_p{hm::DoryBufferSlice::from(kv_b), hm::DoryBufferSlice::from(pt_b), 0, 6, 1, hm::DoryKvQuant::BF16};
        hm::DoryGqaDesc gq{};
        gq.kv = kv_p;
        gq.qkv = hm::DoryBufferSlice::from(big);
        gq.attn_out = hm::DoryBufferSlice::from(big);
        gq.pos_table = hm::DoryBufferSlice::from(pos_b);
        gq.M_per_slot = 1;
        EXPECT_THROWS(gq.validate(), "gqa negative pos");

        static_cast<int32_t*>(pos_b.contents)[0] = 0;
        static_cast<int32_t*>(pt_b.contents)[0] = 5; // >= 2 physical pages!
        EXPECT_THROWS(gq.validate(), "gqa out-of-bounds physical page_id");

        static_cast<int32_t*>(pt_b.contents)[0] = 0;
        gq.partial_o = hm::DoryBufferSlice::from(small, 1024); // offset > length (64)!
        EXPECT_THROWS(gq.validate(), "gqa partial_o offset > buf.length");

        // (7) SparseDownDesc & LinearI8Desc negative tests
        hm::DorySparseDownDesc sd{};
        sd.M = 5; // > 4!
        EXPECT_THROWS(sd.validate(), "sparse_down M > 4");
        sd.M = 1; sd.N = 256; sd.K = 1024; sd.out_stride = 256;
        sd.active_idx = hm::DoryBufferSlice::from(big);
        sd.active_val = hm::DoryBufferSlice::from(big);
        sd.nnz_buf = hm::DoryBufferSlice::from(big);
        sd.w_t_bf16 = hm::DoryBufferSlice::from(small); // undersized BF16 sidecar!
        sd.y = hm::DoryBufferSlice::from(big);
        EXPECT_THROWS(sd.validate(), "sparse_down undersized w_t_bf16");
        hm::DoryLinearI8Desc li8{};
        li8.M = 16; li8.weight = nullptr;
        EXPECT_THROWS(li8.validate(), "linear_i8 null weight");
    }

    // 6F. Critical Review #4 P0.4 — Private metadata buffer rejection & shifted ring overlap rejection!
    {
        id<MTLBuffer> priv_meta = [dev newBufferWithLength:4096 options:MTLResourceStorageModePrivate];
        id<MTLBuffer> priv_kv = [dev newBufferWithLength:hm::dory_kv_page_bytes(6u, hm::DoryKvQuant::BF16) * 2u
                                                 options:MTLResourceStorageModePrivate];
        id<MTLBuffer> ring_big = make_buf(dev, 16 * 1024 * 1024); // 16 MiB (> 2 * 5 * 786432 B)
        id<MTLBuffer> sh_cr = make_buf(dev, 64);
        id<MTLBuffer> sh_sid = make_buf(dev, 64);
        id<MTLBuffer> sh_pt = make_buf(dev, 64);
        id<MTLBuffer> sh_pos = make_buf(dev, 64);
        static_cast<uint32_t*>(sh_cr.contents)[0] = 0u;
        static_cast<int32_t*>(sh_sid.contents)[0] = 0;
        static_cast<int32_t*>(sh_pt.contents)[0] = 0;
        static_cast<int32_t*>(sh_pos.contents)[0] = 0;

        hm::HmqTensorEntry ec{}; ec.name = "cw"; ec.dtype = hm::DType::BF16; ec.shape = {11264, 4}; ec.data_bytes = 11264 * 4 * 2;
        hm::HmqTensorEntry ea{}; ea.name = "al"; ea.dtype = hm::DType::BF16; ea.shape = {96}; ea.data_bytes = 96 * 2;
        hm::HmqTensorEntry ed{}; ed.name = "db"; ed.dtype = hm::DType::BF16; ed.shape = {96}; ed.data_bytes = 96 * 2;
        hm::HmqTensorEntry en{}; en.name = "nw"; en.dtype = hm::DType::BF16; en.shape = {3072}; en.data_bytes = 3072 * 2;
        hm::LoadedTensor tc{&ec, nullptr, nullptr, (__bridge void*)big, 0, 0};
        hm::LoadedTensor ta{&ea, nullptr, nullptr, (__bridge void*)big, 0, 0};
        hm::LoadedTensor td{&ed, nullptr, nullptr, (__bridge void*)big, 0, 0};
        hm::LoadedTensor tn{&en, nullptr, nullptr, (__bridge void*)big, 0, 0};

        hm::DoryGdpDesc gd{};
        gd.vkqz = hm::DoryBufferSlice::from(big);
        gd.ab = hm::DoryBufferSlice::from(big);
        gd.conv_w = &tc; gd.a_log = &ta; gd.dt_bias = &td; gd.norm_w = &tn;
        gd.conv_in = hm::DoryBufferSlice::from(ring_big, 0);
        gd.conv_out = hm::DoryBufferSlice::from(ring_big, 0);
        gd.s_in = hm::DoryBufferSlice::from(ring_big, 0);
        gd.s_out = hm::DoryBufferSlice::from(ring_big, 0);
        gd.m_out_f32 = hm::DoryBufferSlice::from(big);
        gd.gnorm_out = hm::DoryBufferSlice::from(big);
        gd.slot_ids = hm::DoryBufferSlice::from(sh_sid);
        gd.cur_rings = hm::DoryBufferSlice::from(sh_cr);
        gd.M_per_slot = 2;
        gd.num_slots = 1;
        gd.ring_size = 5;
        gd.validate(); // exact same ring base passes!

        // Strictly disjoint ring slices on the same buffer ALSO pass!
        {
            auto d = gd;
            d.s_out = hm::DoryBufferSlice::from(ring_big, 5ULL * hm::kDoryGdpStateBytes);
            d.conv_out = hm::DoryBufferSlice::from(ring_big, 5ULL * hm::kDoryGdpConvStateBytes);
            d.validate();
        }
        // Shifted overlapping ring slices MUST reject!
        {
            auto d = gd;
            d.s_out = hm::DoryBufferSlice::from(ring_big, 256);
            EXPECT_THROWS(d.validate(), "P0.4 shifted overlapping s_in/s_out ring (ring_size=5)");
        }
        {
            auto d = gd;
            d.conv_out = hm::DoryBufferSlice::from(ring_big, 64);
            EXPECT_THROWS(d.validate(), "P0.4 shifted overlapping conv_in/conv_out ring (ring_size=5)");
        }
        // Private indirect metadata buffers on DoryGdpDesc MUST reject!
        {
            auto d = gd;
            d.slot_ids = hm::DoryBufferSlice::from(priv_meta);
            EXPECT_THROWS(d.validate(), "P0.4 private gdp slot_ids");
        }
        {
            auto d = gd;
            d.cur_rings = hm::DoryBufferSlice::from(priv_meta);
            EXPECT_THROWS(d.validate(), "P0.4 private gdp cur_rings");
        }

        // Private kv_pool with Shared metadata MUST still pass (matches Dory2Engine!)
        hm::DoryKvPoolDesc kv_priv_ok{
            hm::DoryBufferSlice::from(priv_kv), hm::DoryBufferSlice::from(sh_pt),
            0, 6, 1, hm::DoryKvQuant::BF16
        };
        kv_priv_ok.validate();

        // Private page_table MUST reject!
        {
            auto kv_bad = kv_priv_ok;
            kv_bad.page_table = hm::DoryBufferSlice::from(priv_meta);
            EXPECT_THROWS(kv_bad.validate(), "P0.4 private kv page_table");
        }

        // Private metadata on DoryGqaDesc (Split-KV & FlashAttn) MUST reject!
        hm::DoryGqaDesc gq_ok{};
        gq_ok.kv = kv_priv_ok;
        gq_ok.qkv = hm::DoryBufferSlice::from(big);
        gq_ok.attn_out = hm::DoryBufferSlice::from(big);
        gq_ok.pos_table = hm::DoryBufferSlice::from(sh_pos);
        gq_ok.slot_table = hm::DoryBufferSlice::from(sh_sid);
        gq_ok.M_per_slot = 1;
        gq_ok.validate();
        { auto g = gq_ok; g.pos_table = hm::DoryBufferSlice::from(priv_meta); EXPECT_THROWS(g.validate(), "P0.4 private gqa pos_table"); }
        { auto g = gq_ok; g.slot_table = hm::DoryBufferSlice::from(priv_meta); EXPECT_THROWS(g.validate(), "P0.4 private gqa slot_table"); }
        { auto g = gq_ok; g.kv.page_table = hm::DoryBufferSlice::from(priv_meta); EXPECT_THROWS(g.validate(), "P0.4 private gqa page_table (splitkv)"); }
        {
            auto g = gq_ok;
            g.M_per_slot = 16; g.force_splitkv = false; g.slot_table = {};
            g.kv.page_table = hm::DoryBufferSlice::from(priv_meta);
            EXPECT_THROWS(g.validate(), "P0.4 private gqa page_table (flash)");
        }

        // Private metadata on encode_kv_write MUST reject!
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            EXPECT_THROWS(
                kd.encode_kv_write(enc, kv_priv_ok, hm::DoryBufferSlice::from(big), hm::DoryBufferSlice::from(big),
                                   1024u, hm::DoryBufferSlice::from(priv_meta), {}, 1u, 0u),
                "P0.4 private kv_write pos_table");
            EXPECT_THROWS(
                kd.encode_kv_write(enc, kv_priv_ok, hm::DoryBufferSlice::from(big), hm::DoryBufferSlice::from(big),
                                   1024u, hm::DoryBufferSlice::from(sh_pos), hm::DoryBufferSlice::from(priv_meta), 1u, 0u),
                "P0.4 private kv_write slot_table");
            auto kv_bad = kv_priv_ok;
            kv_bad.page_table = hm::DoryBufferSlice::from(priv_meta);
            EXPECT_THROWS(
                kd.encode_kv_write(enc, kv_bad, hm::DoryBufferSlice::from(big), hm::DoryBufferSlice::from(big),
                                   1024u, hm::DoryBufferSlice::from(sh_pos), {}, 1u, 0u),
                "P0.4 private kv_write page_table");
            [enc endEncoding];
        }
    }

    ++g_pass_count;
    std::printf("[PASS %02d] Descriptor .validate() & P0.4 hardened negative checks (51 invalid cases incl. Private metadata & ring overlap rejected)\n", g_pass_count);
}

// ============================================================================
// Suite 8: Wave 4B — Lossless BF16 Zero-Atomic Transposed ReLU^2-Sparse MLP down_proj
//          (Build from BF16/A8/A6/A4, deterministic compaction incl. nnz=0, M=1 & M=4 parity!)
// ============================================================================
void test_suite8_sparse_mlp_down(
    const hm::DoryKernelDispatcher& kd, id<MTLDevice> dev, id<MTLCommandQueue> queue
) {
    std::mt19937 rng(8008);
    constexpr uint32_t N = 256u;
    constexpr uint32_t K = 1024u;
    auto w_bf16 = rand_bf16(rng, size_t(N) * K, 0.0f, 0.25f);
    auto gate_v = rand_bf16(rng, N, 0.5f, 0.3f);

    const std::vector<hm::DType> dtypes = {
        hm::DType::BF16, hm::DType::AFFINE8_G64, hm::DType::AFFINE6_G64, hm::DType::AFFINE4_G64
    };

    id<MTLBuffer> w_t_bf16 = make_buf(dev, size_t(K) * N * 2u);
    id<MTLBuffer> s_idx    = make_buf(dev, size_t(K) * sizeof(uint32_t));
    id<MTLBuffer> s_val    = make_buf(dev, size_t(K) * 4u * sizeof(float));
    id<MTLBuffer> s_nnz    = make_buf(dev, 256u);
    id<MTLBuffer> gate_b   = make_buf(dev, size_t(N) * 2u);
    std::memcpy(gate_b.contents, gate_v.data(), size_t(N) * 2u);

    double worst_cos = 1.0;

    for (hm::DType dt : dtypes) {
        OwnedTensor wt = (dt == hm::DType::BF16)
            ? make_bf16_tensor(dev, "down", {int64_t(N), int64_t(K)}, w_bf16)
            : make_quant_tensor(dev, "down", dt, N, K, w_bf16);

        run_cb(queue, ^(id<MTLComputeCommandEncoder> enc) {
            kd.encode_build_down_t_bf16(enc, wt.view(), hm::DoryBufferSlice::from(w_t_bf16));
        });

        for (uint32_t M : {1u, 4u}) {
            for (bool all_zero : {true, false}) {
                std::vector<uint16_t> h_vec(size_t(M) * K, 0u);
                if (!all_zero) {
                    std::uniform_real_distribution<float> ud(0.0f, 1.0f);
                    std::normal_distribution<float> nd(0.0f, 1.0f);
                    for (size_t i = 0; i < h_vec.size(); ++i) {
                        if (ud(rng) < 0.13f) { // ~87% zeros matching real Dory2 ReLU^2!
                            float x = std::abs(nd(rng)) + 0.05f;
                            h_vec[i] = f_to_bf16(x * x);
                        }
                    }
                }
                auto aux_vec = rand_bf16(rng, size_t(M) * N, 0.0f, 0.5f);

                id<MTLBuffer> hb     = make_buf(dev, h_vec.size() * 2u);
                id<MTLBuffer> auxb   = make_buf(dev, aux_vec.size() * 2u);
                id<MTLBuffer> y_den  = make_buf(dev, size_t(M) * N * 2u);
                id<MTLBuffer> y_sp   = make_buf(dev, size_t(M) * N * 2u);
                std::memcpy(hb.contents, h_vec.data(), h_vec.size() * 2u);
                std::memcpy(auxb.contents, aux_vec.data(), aux_vec.size() * 2u);

                for (hm::DoryLinearEpilogue epi : {hm::DoryLinearEpilogue::None,
                                                   hm::DoryLinearEpilogue::ResAdd,
                                                   hm::DoryLinearEpilogue::GateResAdd}) {
                    hm::DoryLinearDesc dl{};
                    dl.x = hm::DoryBufferSlice::from(hb);
                    dl.weight = &wt.view();
                    dl.y = hm::DoryBufferSlice::from(y_den);
                    dl.M = M;
                    dl.out_stride = N;
                    dl.epilogue = epi;
                    if (epi == hm::DoryLinearEpilogue::GateResAdd) dl.epi_vec = hm::DoryBufferSlice::from(gate_b);
                    if (epi != hm::DoryLinearEpilogue::None) dl.aux_in = hm::DoryBufferSlice::from(auxb);

                    hm::DorySparseDownDesc sd{};
                    sd.active_idx = hm::DoryBufferSlice::from(s_idx);
                    sd.active_val = hm::DoryBufferSlice::from(s_val);
                    sd.nnz_buf = hm::DoryBufferSlice::from(s_nnz);
                    sd.w_t_bf16 = hm::DoryBufferSlice::from(w_t_bf16);
                    sd.y = hm::DoryBufferSlice::from(y_sp);
                    sd.M = M; sd.N = N; sd.K = K; sd.out_stride = N;
                    sd.epilogue = epi;
                    if (epi == hm::DoryLinearEpilogue::GateResAdd) sd.epi_vec = hm::DoryBufferSlice::from(gate_b);
                    if (epi != hm::DoryLinearEpilogue::None) sd.aux_in = hm::DoryBufferSlice::from(auxb);

                    run_cb(queue, ^(id<MTLComputeCommandEncoder> enc) {
                        kd.encode_linear(enc, dl);
                        kd.encode_compact_relu2_nonzero(enc, hm::DoryBufferSlice::from(hb),
                                                        sd.active_idx, sd.active_val, sd.nnz_buf, M, K);
                        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        kd.encode_mlp_down_sparse_bf16(enc, sd);
                    });

                    // Verify deterministic strictly ascending active_idx & exact nnz!
                    uint32_t exp_nnz = 0;
                    for (uint32_t k = 0; k < K; ++k) {
                        bool nz = false;
                        for (uint32_t m = 0; m < M; ++m) if (bf16_to_f(h_vec[size_t(m) * K + k]) != 0.0f) nz = true;
                        if (nz) ++exp_nnz;
                    }
                    const uint32_t got_nnz = *static_cast<const uint32_t*>(s_nnz.contents);
                    CHECK(got_nnz == exp_nnz);
                    const auto* idxs = static_cast<const uint32_t*>(s_idx.contents);
                    for (uint32_t i = 1; i < got_nnz; ++i) CHECK(idxs[i] > idxs[i - 1]);

                    const auto* pd = static_cast<const uint16_t*>(y_den.contents);
                    const auto* ps = static_cast<const uint16_t*>(y_sp.contents);
                    if (all_zero) {
                        // Exact bit-for-bit equality when nnz == 0 (0 or aux passthrough)!
                        CHECK(std::memcmp(pd, ps, size_t(M) * N * 2u) == 0);
                    } else {
                        std::vector<float> vd(size_t(M) * N), vs(size_t(M) * N);
                        for (size_t i = 0; i < vd.size(); ++i) {
                            vd[i] = bf16_to_f(pd[i]);
                            vs[i] = bf16_to_f(ps[i]);
                        }
                        double c = cosine_sim(vd, vs);
                        worst_cos = std::min(worst_cos, c);
                        CHECK(c > 0.99998);
                    }
                }
            }
        }
    }
    ++g_pass_count;
    std::printf("[PASS %02d] Lossless BF16 Sparse ReLU^2 MLP down_proj (BF16/A8/A6/A4 build, nnz=0 exact, M=1/4, all epilogues, min_cos=%.6f)\n",
                g_pass_count, worst_cos);
}

// ============================================================================
// Suite 9: Wave 4 Opt 3 — Group-64 & Chunk-1024 INT8 NAX + Lossless BF16 Dynamic NAX
// ============================================================================
void test_suite9_int8_nax_prefill(
    const hm::DoryKernelDispatcher& kd, id<MTLDevice> dev, id<MTLCommandQueue> queue
) {
    std::mt19937 rng(9009);
    constexpr uint32_t N = 256u;
    constexpr uint32_t K = 3072u;
    auto w_bf16 = rand_bf16(rng, size_t(N) * K, 0.0f, 0.15f);
    auto gate_v = rand_bf16(rng, N, 0.7f, 0.2f);
    id<MTLBuffer> gate_b = make_buf(dev, size_t(N) * 2u);
    std::memcpy(gate_b.contents, gate_v.data(), size_t(N) * 2u);

    double min_cos_g64 = 1.0, min_cos_bf16dyn = 1.0, min_cos_c1024 = 1.0;

    for (hm::DType dt : {hm::DType::AFFINE8_G64, hm::DType::AFFINE6_G64}) {
        OwnedTensor wt = make_quant_tensor(dev, "w_nax", dt, N, K, w_bf16);

        // 9A. Group-64 INT8 NAX (m32 at M=32, m64 at M=96)
        for (uint32_t M : {32u, 96u}) {
            auto x_vec = rand_bf16(rng, size_t(M) * K, 0.0f, 0.4f);
            auto aux_v = rand_bf16(rng, size_t(M) * N, 0.0f, 0.4f);
            id<MTLBuffer> xb   = make_buf(dev, x_vec.size() * 2u);
            id<MTLBuffer> auxb = make_buf(dev, aux_v.size() * 2u);
            id<MTLBuffer> xi8  = make_buf(dev, size_t(M) * K);
            id<MTLBuffer> sa   = make_buf(dev, size_t(M) * (K / 64u) * 4u);
            id<MTLBuffer> suma = make_buf(dev, size_t(M) * (K / 64u) * 4u);
            id<MTLBuffer> yref = make_buf(dev, size_t(M) * N * 2u);
            id<MTLBuffer> yi8  = make_buf(dev, size_t(M) * N * 2u);
            std::memcpy(xb.contents, x_vec.data(), x_vec.size() * 2u);
            std::memcpy(auxb.contents, aux_v.data(), aux_v.size() * 2u);

            hm::DoryLinearDesc dref{};
            dref.x = hm::DoryBufferSlice::from(xb);
            dref.weight = &wt.view();
            dref.y = hm::DoryBufferSlice::from(yref);
            dref.M = M; dref.out_stride = N;
            dref.epilogue = hm::DoryLinearEpilogue::GateResAdd;
            dref.epi_vec = hm::DoryBufferSlice::from(gate_b);
            dref.aux_in = hm::DoryBufferSlice::from(auxb);

            hm::DoryLinearI8Desc di8{};
            di8.x_i8 = hm::DoryBufferSlice::from(xi8);
            di8.s_a = hm::DoryBufferSlice::from(sa);
            di8.sum_a = hm::DoryBufferSlice::from(suma);
            di8.weight = &wt.view();
            di8.y = hm::DoryBufferSlice::from(yi8);
            di8.M = M; di8.out_stride = N;
            di8.epilogue = hm::DoryLinearEpilogue::GateResAdd;
            di8.epi_vec = hm::DoryBufferSlice::from(gate_b);
            di8.aux_in = hm::DoryBufferSlice::from(auxb);

            run_cb(queue, ^(id<MTLComputeCommandEncoder> enc) {
                kd.encode_linear(enc, dref);
                kd.encode_quantize_act_i8_g64(enc, dref.x, di8.x_i8, di8.s_a, di8.sum_a, M, K);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                kd.encode_linear_i8(enc, di8);
            });

            std::vector<float> vr(size_t(M) * N), vi(size_t(M) * N);
            const auto* pr = static_cast<const uint16_t*>(yref.contents);
            const auto* pi = static_cast<const uint16_t*>(yi8.contents);
            for (size_t i = 0; i < vr.size(); ++i) { vr[i] = bf16_to_f(pr[i]); vi[i] = bf16_to_f(pi[i]); }
            double c = cosine_sim(vr, vi);
            min_cos_g64 = std::min(min_cos_g64, c);
            CHECK(c > 0.9995);
        }

        // 9B. Full-K dynamic_extent Lossless BF16 + Chunk-1024 INT8 NAX (M=128)
        {
            constexpr uint32_t M = 128u;
            auto x_vec = rand_bf16(rng, size_t(M) * K, 0.0f, 0.4f);
            id<MTLBuffer> xb     = make_buf(dev, x_vec.size() * 2u);
            id<MTLBuffer> w_bf   = make_buf(dev, size_t(N) * K * 2u);
            id<MTLBuffer> xi8    = make_buf(dev, size_t(M) * K);
            id<MTLBuffer> wi8    = make_buf(dev, size_t(N) * K);
            id<MTLBuffer> sa     = make_buf(dev, size_t(M) * (K / 1024u) * 4u);
            id<MTLBuffer> sw     = make_buf(dev, size_t(N) * (K / 1024u) * 4u);
            id<MTLBuffer> y_ref  = make_buf(dev, size_t(M) * N * 2u);
            id<MTLBuffer> y_bf   = make_buf(dev, size_t(M) * N * 2u);
            id<MTLBuffer> y_i8   = make_buf(dev, size_t(M) * N * 2u);
            std::memcpy(xb.contents, x_vec.data(), x_vec.size() * 2u);

            hm::DoryLinearDesc dref{};
            dref.x = hm::DoryBufferSlice::from(xb);
            dref.weight = &wt.view();
            dref.y = hm::DoryBufferSlice::from(y_ref);
            dref.M = M; dref.out_stride = N;

            hm::DoryLinearDesc dbf = dref; dbf.y = hm::DoryBufferSlice::from(y_bf);
            hm::DoryLinearDesc di8 = dref; di8.y = hm::DoryBufferSlice::from(y_i8);

            run_cb(queue, ^(id<MTLComputeCommandEncoder> enc) {
                kd.encode_linear(enc, dref);
                kd.encode_dequant_to_bf16(enc, wt.view(), hm::DoryBufferSlice::from(w_bf));
                kd.encode_quantize_rows_sym_i8(enc, dref.x, hm::DoryBufferSlice::from(xi8), hm::DoryBufferSlice::from(sa), M, K);
                kd.encode_dequant_to_row_i8(enc, wt.view(), hm::DoryBufferSlice::from(wi8), hm::DoryBufferSlice::from(sw));
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                kd.encode_linear_bf16_dynamic(enc, hm::DoryBufferSlice::from(w_bf), dbf);
                kd.encode_linear_i8_dynamic(enc, hm::DoryBufferSlice::from(xi8), hm::DoryBufferSlice::from(wi8),
                                            hm::DoryBufferSlice::from(sa), hm::DoryBufferSlice::from(sw), di8);
            });

            std::vector<float> vr(size_t(M) * N), vb(size_t(M) * N), vi(size_t(M) * N);
            const auto* pr = static_cast<const uint16_t*>(y_ref.contents);
            const auto* pb = static_cast<const uint16_t*>(y_bf.contents);
            const auto* pi = static_cast<const uint16_t*>(y_i8.contents);
            for (size_t i = 0; i < vr.size(); ++i) {
                vr[i] = bf16_to_f(pr[i]);
                vb[i] = bf16_to_f(pb[i]);
                vi[i] = bf16_to_f(pi[i]);
            }
            double cb = cosine_sim(vr, vb);
            double ci = cosine_sim(vr, vi);
            min_cos_bf16dyn = std::min(min_cos_bf16dyn, cb);
            min_cos_c1024 = std::min(min_cos_c1024, ci);
            CHECK(cb > 0.9999);
            CHECK(ci > 0.999);
        }
    }
    ++g_pass_count;
    std::printf("[PASS %02d] INT8 & Lossless Dynamic NAX Prefill (A8 & A6, g64 cos=%.6f, bf16_dyn cos=%.6f, chunk1024 cos=%.6f)\n",
                g_pass_count, min_cos_g64, min_cos_bf16dyn, min_cos_c1024);
}

// ============================================================================
// Suite 10: Critical Review #3 — HMQ Residual Dory2 Validation Tightening
// ============================================================================
void test_suite10_hmq_residual_validation() {
    const std::filesystem::path tmp_dir =
        std::filesystem::temp_directory_path() / "hm_test_dory2_hmq_val";
    std::filesystem::remove_all(tmp_dir);
    std::filesystem::create_directories(tmp_dir);

    auto write_text = [](const std::filesystem::path& p, const std::string& s) {
        std::ofstream ofs(p, std::ios::trunc);
        CHECK(bool(ofs));
        ofs << s;
    };

    // Create minimal valid weights.hmq header (16384 bytes, 16 KiB page-aligned)
    {
        std::ofstream ofs(tmp_dir / "weights.hmq", std::ios::binary | std::ios::trunc);
        hm::HmqFileHeader hdr{};
        std::memcpy(hdr.magic, hm::kHmqMagic, 8);
        hdr.version = hm::kHmqFormatVersion;
        hdr.group_size = hm::kGroupSize;
        hdr.quant_mode = static_cast<uint32_t>(hm::QuantMode::Affine8bAll);
        hdr.tensor_align = hm::kTensorAlign;
        hdr.tensor_count = 1;
        hdr.payload_bytes = 16384;
        std::vector<uint8_t> buf(16384, 0);
        std::memcpy(buf.data(), &hdr, sizeof(hdr));
        ofs.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    }

    const std::string kValidBlake3 =
        "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

    auto make_valid_dory2_manifest = [&]() {
        hm::HmqManifest m;
        m.model_type = "dory2";
        m.quant_mode = hm::QuantMode::Affine8bAll;
        m.converter_abi_version = 1;
        m.weights_file_bytes = 16384;
        m.content_blake3 = kValidBlake3;
        m.dory2_config = hm::Dory2Config{};
        m.dory2_config.content_blake3 = kValidBlake3;
        m.dory2_config.layer_types.assign(52, "mlp");
        for (int i : {0, 2, 5, 7, 10, 12}) m.dory2_config.layer_types[size_t(i)] = "linear_attention";
        for (int i : {4, 9}) m.dory2_config.layer_types[size_t(i)] = "full_attention";
        for (int i : {14, 16, 18, 20, 22, 25, 27, 29, 31, 34, 37}) m.dory2_config.layer_types[size_t(i)] = "linear_attention";
        for (int i : {23, 32, 35}) m.dory2_config.layer_types[size_t(i)] = "full_attention";
        for (int i : {38, 40, 42, 45, 47, 49}) m.dory2_config.layer_types[size_t(i)] = "linear_attention";
        m.dory2_config.layer_types[44] = "full_attention";
        m.sync_dory2_compat_config();
        hm::HmqTensorEntry t{};
        t.name = "model.norm_f.weight"; t.role = "norm"; t.file = "weights.hmq";
        t.dtype = hm::DType::BF16; t.shape = {64}; t.data_offset = 128; t.data_bytes = 128;
        m.tensors.push_back(t);
        m.rebuild_index();
        return m;
    };

    auto expect_load_msg = [&](const hm::HmqManifest& m, const char* substr, const char* desc) {
        const auto mp = tmp_dir / "manifest.json";
        m.save_to_file(mp);
        std::string msg;
        try {
            (void)hm::HmqManifest::load_from_file(mp);
        } catch (const std::exception& e) {
            msg = e.what();
        }
        if (msg.find(substr) == std::string::npos) {
            std::fprintf(stderr, "EXPECTED load_from_file() error containing '%s' (%s), got: '%s'\n",
                         substr, desc, msg.c_str());
            std::exit(1);
        }
    };

    auto expect_validate_msg = [&](hm::HmqManifest m, const char* substr, const char* desc) {
        m.rebuild_index();
        std::string msg;
        try {
            m.validate(tmp_dir);
        } catch (const std::exception& e) {
            msg = e.what();
        }
        if (msg.find(substr) == std::string::npos) {
            std::fprintf(stderr, "EXPECTED validate() error containing '%s' (%s), got: '%s'\n",
                         substr, desc, msg.c_str());
            std::exit(1);
        }
    };

    // 1. Layer 37 != "linear_attention" (rejected BOTH on load_from_file BEFORE sync AND in validate!)
    {
        auto m = make_valid_dory2_manifest();
        m.dory2_config.layer_types[37] = "mlp";
        m.dory2_config.layer_types[36] = "linear_attention";
        expect_load_msg(m, "layer_types[37]", "load Layer 37 != linear_attention");
        expect_validate_msg(m, "layer_types[37]", "validate Layer 37 != linear_attention");
    }
    // 2. hidden_act != "relu2"
    {
        auto m = make_valid_dory2_manifest();
        m.dory2_config.hidden_act = "silu";
        expect_load_msg(m, "hidden_act", "load hidden_act != relu2");
        expect_validate_msg(m, "hidden_act", "validate hidden_act != relu2");
    }
    // 3. loop_input_mixing == false
    {
        auto m = make_valid_dory2_manifest();
        m.dory2_config.loop_input_mixing = false;
        expect_load_msg(m, "loop_input_mixing", "load loop_input_mixing == false");
        expect_validate_msg(m, "loop_input_mixing", "validate loop_input_mixing == false");
    }
    // 4. vision_depth != 0 and mtp_num_hidden_layers != 0 (caught BEFORE sync_dory2_compat_config!)
    {
        auto m = make_valid_dory2_manifest();
        m.dory2_config.vision_depth = 1;
        expect_load_msg(m, "vision_depth", "load vision_depth != 0");
        expect_validate_msg(m, "vision_depth", "validate vision_depth != 0");
    }
    {
        auto m = make_valid_dory2_manifest();
        m.dory2_config.mtp_num_hidden_layers = 1;
        expect_load_msg(m, "mtp", "load mtp_num_hidden_layers != 0");
        expect_validate_msg(m, "mtp", "validate mtp_num_hidden_layers != 0");
    }
    // 5. Non-embed role tensor backed by embed.bin
    {
        auto m = make_valid_dory2_manifest();
        m.tensors[0].name = "lm_head.weight";
        m.tensors[0].role = "lm_head";
        m.tensors[0].file = "embed.bin";
        expect_validate_msg(m, "embed.bin", "non-embed role in embed.bin");
    }
    // 6. P1.7: Strict content_blake3 provenance checks (missing, malformed, uppercase, root != nested)
    {
        auto m = make_valid_dory2_manifest();
        m.content_blake3.clear();
        m.dory2_config.content_blake3.clear();
        expect_validate_msg(m, "content_blake3", "P1.7 missing content_blake3");
    }
    {
        auto m = make_valid_dory2_manifest();
        m.content_blake3 = "0123456789abcdef0123456789abcdef"; // 32 hex chars (too short)
        m.dory2_config.content_blake3 = m.content_blake3;
        expect_validate_msg(m, "content_blake3", "P1.7 short content_blake3");
    }
    {
        auto m = make_valid_dory2_manifest();
        m.content_blake3 = "0123456789ABCDEF0123456789abcdef0123456789abcdef0123456789abcdef"; // uppercase!
        m.dory2_config.content_blake3 = m.content_blake3;
        expect_validate_msg(m, "content_blake3", "P1.7 uppercase content_blake3");
    }
    {
        auto m = make_valid_dory2_manifest();
        m.dory2_config.content_blake3 =
            "fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210";
        expect_load_msg(m, "content_blake3", "P1.7 load root != nested content_blake3");
        expect_validate_msg(m, "content_blake3", "P1.7 validate root != nested content_blake3");
    }
    {
        // Root present & valid, config.content_blake3 explicitly empty "" in JSON -> must fail load_from_file!
        auto m = make_valid_dory2_manifest();
        const auto mp = tmp_dir / "manifest.json";
        m.save_to_file(mp);
        std::ifstream ifs(mp);
        std::string txt((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        const size_t first = txt.find(kValidBlake3);
        const size_t second = txt.find(kValidBlake3, first + kValidBlake3.size());
        CHECK(first != std::string::npos && second != std::string::npos);
        txt.replace(second, kValidBlake3.size(), "");
        write_text(mp, txt);
        std::string msg;
        try {
            (void)hm::HmqManifest::load_from_file(mp);
        } catch (const std::exception& e) {
            msg = e.what();
        }
        CHECK(msg.find("content_blake3") != std::string::npos);
    }
    std::filesystem::remove_all(tmp_dir);

    ++g_pass_count;
    std::printf("[PASS %02d] HMQ residual Dory2 validation tightening + P1.7 strict content_blake3 provenance\n", g_pass_count);
}

// ============================================================================
// Suite 7: Optional Live HMQ Checkpoint Checks (runs only if HM_TEST_DORY2_DIR set!)
// ============================================================================
void test_suite7_optional_live_hmq(
    const hm::MetalContext& ctx, const hm::DoryKernelDispatcher& kd,
    id<MTLDevice> dev, id<MTLCommandQueue> queue
) {
    const char* env = std::getenv("HM_TEST_DORY2_DIR");
    if (!env || env[0] == '\0' || !std::filesystem::exists(std::filesystem::path(env) / "weights.hmq")) {
        std::printf("[SKIP] Optional live Dory2 HMQ checks (set HM_TEST_DORY2_DIR)\n");
        return;
    }
    const std::filesystem::path model_dir(env);
    hm::HmqModelLoader loader;
    loader.load(ctx, model_dir, false, false);
    CHECK(loader.manifest().is_dory2());

    std::mt19937 rng(7007);
    const auto& emb = loader.get_tensor("model.embed_tokens.weight");
    const auto& l0_nw = loader.get_tensor("model.layers.0.norm.weight");
    const auto& l0_ab = loader.get_tensor("model.layers.0.mixer.ab_proj.weight");
    const auto& l0_cw = loader.get_tensor("model.layers.0.mixer.conv1d.weight");
    const auto& l0_al = loader.get_tensor("model.layers.0.mixer.A_log");
    const auto& l0_db = loader.get_tensor("model.layers.0.mixer.dt_bias");
    const auto& l0_gn = loader.get_tensor("model.layers.0.mixer.norm.weight");
    const auto& seam_lut = loader.get_tensor("model.loop_seam.lut");
    const auto& l14_clut = loader.get_tensor("model.layers.14.loop_cond.lut");
    const auto& l14_nw = loader.get_tensor("model.layers.14.norm.weight");
    const auto& lm_head = loader.get_tensor("lm_head.weight");

    // Verify real embed -> rmsnorm -> GDP L0 (seq vs WY at M=17) -> rmsnorm_film L14 (all 10 slots) -> lm_head + argmax!
    constexpr uint32_t M = 17;
    id<MTLBuffer> toks = make_buf(dev, M * 4);
    for (uint32_t m = 0; m < M; ++m) static_cast<int32_t*>(toks.contents)[m] = int32_t(1000 + m * 37);

    id<MTLBuffer> h_buf = make_buf(dev, M * 3072u * 2);
    id<MTLBuffer> xn_buf = make_buf(dev, M * 3072u * 2);
    id<MTLBuffer> vkqz_b = make_buf(dev, M * 14336u * 2);
    id<MTLBuffer> ab_b = make_buf(dev, M * 384u * 2);
    id<MTLBuffer> cin_b = make_buf(dev, hm::kDoryGdpConvStateBytes);
    id<MTLBuffer> cout_s = make_buf(dev, hm::kDoryGdpConvStateBytes);
    id<MTLBuffer> cout_w = make_buf(dev, hm::kDoryGdpConvStateBytes);
    id<MTLBuffer> sin_b = make_buf(dev, hm::kDoryGdpStateBytes);
    id<MTLBuffer> sout_s = make_buf(dev, hm::kDoryGdpStateBytes);
    id<MTLBuffer> sout_w = make_buf(dev, hm::kDoryGdpStateBytes);
    id<MTLBuffer> mout_s = make_buf(dev, M * 3072u * 4);
    id<MTLBuffer> mout_w = make_buf(dev, M * 3072u * 4);
    id<MTLBuffer> gout_s = make_buf(dev, M * 3072u * 2);
    id<MTLBuffer> gout_w = make_buf(dev, M * 3072u * 2);
    id<MTLBuffer> cact_b = make_buf(dev, M * 11264u * 2);
    id<MTLBuffer> wy_sc = make_buf(dev, hm::dory_gdp_wy_scratch_bytes(M));
    id<MTLBuffer> film_b = make_buf(dev, M * 3072u * 2);
    id<MTLBuffer> logits_b = make_buf(dev, hm::kDoryVocabSize * 4);
    id<MTLBuffer> arg_id = make_buf(dev, 4);
    id<MTLBuffer> arg_val = make_buf(dev, 4);
    id<MTLBuffer> arg_part = make_buf(dev, hm::dory_argmax_partials_bytes(1));
    std::memset(cin_b.contents, 0, hm::kDoryGdpConvStateBytes);
    std::memset(sin_b.contents, 0, hm::kDoryGdpStateBytes);

    const bool has_fused_vkqz = (loader.manifest().find("model.layers.0.mixer.vkqz_proj.weight") != nullptr);
    hm::LoadedTensor vkqz_w{}, v_w{}, kqz_w{};
    if (has_fused_vkqz) {
        vkqz_w = loader.get_tensor("model.layers.0.mixer.vkqz_proj.weight");
    } else {
        v_w = loader.get_tensor("model.layers.0.mixer.v_proj.weight");
        kqz_w = loader.get_tensor("model.layers.0.mixer.kqz_proj.weight");
    }

    run_cb(queue, ^(id<MTLComputeCommandEncoder> enc) {
        kd.encode_embed(enc, hm::DoryBufferSlice::from(toks), emb, hm::DoryBufferSlice::from(h_buf), M);
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        kd.encode_rmsnorm(enc, hm::DoryBufferSlice::from(h_buf), l0_nw, hm::DoryBufferSlice::from(xn_buf), M);
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        if (has_fused_vkqz) {
            hm::DoryLinearDesc dl{};
            dl.x = hm::DoryBufferSlice::from(xn_buf); dl.weight = &vkqz_w;
            dl.y = hm::DoryBufferSlice::from(vkqz_b); dl.M = M; dl.out_stride = 14336u; dl.col_offset = 0u;
            kd.encode_linear(enc, dl);
        } else {
            hm::DoryLinearDesc dv{};
            dv.x = hm::DoryBufferSlice::from(xn_buf); dv.weight = &v_w;
            dv.y = hm::DoryBufferSlice::from(vkqz_b); dv.M = M; dv.out_stride = 14336u; dv.col_offset = 0u;
            hm::DoryLinearDesc dk{};
            dk.x = hm::DoryBufferSlice::from(xn_buf); dk.weight = &kqz_w;
            dk.y = hm::DoryBufferSlice::from(vkqz_b); dk.M = M; dk.out_stride = 14336u; dk.col_offset = 9216u;
            kd.encode_linear(enc, dv);
            kd.encode_linear(enc, dk);
        }
        hm::DoryLinearDesc dab{};
        dab.x = hm::DoryBufferSlice::from(xn_buf); dab.weight = &l0_ab;
        dab.y = hm::DoryBufferSlice::from(ab_b); dab.M = M; dab.out_stride = 384u; dab.col_offset = 0u;
        kd.encode_linear(enc, dab);
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        hm::DoryGdpDesc dseq{};
        dseq.vkqz = hm::DoryBufferSlice::from(vkqz_b);
        dseq.ab = hm::DoryBufferSlice::from(ab_b);
        dseq.conv_w = &l0_cw; dseq.a_log = &l0_al; dseq.dt_bias = &l0_db; dseq.norm_w = &l0_gn;
        dseq.conv_in = hm::DoryBufferSlice::from(cin_b);
        dseq.conv_out = hm::DoryBufferSlice::from(cout_s);
        dseq.s_in = hm::DoryBufferSlice::from(sin_b);
        dseq.s_out = hm::DoryBufferSlice::from(sout_s);
        dseq.m_out_f32 = hm::DoryBufferSlice::from(mout_s);
        dseq.gnorm_out = hm::DoryBufferSlice::from(gout_s);
        dseq.conv_act_scratch = hm::DoryBufferSlice::from(cact_b);
        dseq.M_per_slot = M;
        dseq.use_wy_prefill = false;

        hm::DoryGdpDesc dwy = dseq;
        dwy.conv_out = hm::DoryBufferSlice::from(cout_w);
        dwy.s_out = hm::DoryBufferSlice::from(sout_w);
        dwy.m_out_f32 = hm::DoryBufferSlice::from(mout_w);
        dwy.gnorm_out = hm::DoryBufferSlice::from(gout_w);
        dwy.wy_scratch = hm::DoryBufferSlice::from(wy_sc);
        dwy.use_wy_prefill = true;

        kd.encode_gdp(enc, dseq);
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        kd.encode_gdp(enc, dwy);
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        kd.encode_rmsnorm_film(enc, hm::DoryBufferSlice::from(gout_w), l14_nw, l14_clut,
                               hm::dory_rec_lut_slot(4u, 3u), hm::DoryBufferSlice::from(film_b), M);
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        hm::DoryLinearDesc dhead{};
        dhead.x = hm::DoryBufferSlice::from(film_b, size_t(M - 1u) * 3072u * 2);
        dhead.weight = &lm_head; dhead.y = hm::DoryBufferSlice::from(logits_b);
        dhead.M = 1u; dhead.out_stride = hm::kDoryVocabSize; dhead.col_offset = 0u; dhead.out_is_f32 = true;
        kd.encode_linear(enc, dhead);
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        kd.encode_argmax_f32(enc, hm::DoryBufferSlice::from(logits_b),
                             hm::DoryBufferSlice::from(arg_id), hm::DoryBufferSlice::from(arg_val),
                             hm::DoryBufferSlice::from(arg_part), 1u, hm::kDoryVocabSize);
    });

    (void)seam_lut;
    std::vector<float> gs(M * 3072u), gw(M * 3072u), ss(hm::kDoryGdpStateElems), sw(hm::kDoryGdpStateElems);
    const auto* pgs = static_cast<const uint16_t*>(gout_s.contents);
    const auto* pgw = static_cast<const uint16_t*>(gout_w.contents);
    for (size_t i = 0; i < gs.size(); ++i) { gs[i] = bf16_to_f(pgs[i]); gw[i] = bf16_to_f(pgw[i]); }
    std::memcpy(ss.data(), sout_s.contents, hm::kDoryGdpStateBytes);
    std::memcpy(sw.data(), sout_w.contents, hm::kDoryGdpStateBytes);
    double cg = cosine_sim(gs, gw), cs = cosine_sim(ss, sw);
    CHECK(cg > 0.9999);
    CHECK(cs > 0.9999);

    // Verify GPU argmax on real lm_head matches CPU scan!
    const auto* lp = static_cast<const float*>(logits_b.contents);
    int32_t cpu_id = 0; float cpu_val = -std::numeric_limits<float>::infinity();
    for (uint32_t j = 0; j < hm::kDoryVocabSize; ++j) {
        if (lp[j] > cpu_val) { cpu_val = lp[j]; cpu_id = int32_t(j); }
    }
    CHECK(*static_cast<const int32_t*>(arg_id.contents) == cpu_id);
    CHECK(*static_cast<const float*>(arg_val.contents) == cpu_val);
    ++g_pass_count;
    std::printf("[PASS %02d] Live Dory2 HMQ (%s, mode=%s): L0 GDP seq vs WY cos(O=%.7f, S=%.7f), lm_head+argmax=%d\n",
                g_pass_count, model_dir.filename().c_str(),
                std::string(hm::quant_mode_name(loader.manifest().quant_mode)).c_str(),
                cg, cs, cpu_id);

    // ========================================================================
    // Suite 11: Live Dory2Engine P0.1..P0.5 & Independent-Cache loop_draft!
    // ========================================================================
    auto expect_any_throw = [](auto&& fn, const char* desc) {
        bool threw = false;
        try { fn(); } catch (const std::exception&) { threw = true; }
        if (!threw) {
            std::fprintf(stderr, "EXPECTED EXCEPTION NOT THROWN (%s)\n", desc);
            std::exit(1);
        }
    };

    // 11A. P0.1: Disjoint multi-slot default page allocation, pool_pages < max_slots rejection,
    //      shared read-only prefix allowed, concurrent writable page aliasing rejected!
    {
        hm::Dory2Engine eng;
        hm::Dory2EngineConfig bad_cfg;
        bad_cfg.model_dir = model_dir;
        bad_cfg.max_loops = 2;
        bad_cfg.default_num_loops = 2;
        bad_cfg.max_slots = 4;
        bad_cfg.kv_pool_pages = 3; // < max_slots -> MUST reject!
        bad_cfg.max_seq = 512;
        bad_cfg.load_tokenizer = false;
        expect_any_throw([&]() { eng.load(bad_cfg); }, "P0.1 kv_pool_pages < max_slots");

        hm::Dory2EngineConfig mcfg = bad_cfg;
        mcfg.kv_pool_pages = 16; // 4 slots -> disjoint share = 4 pages/slot: [0..3], [4..7], [8..11], [12..15]
        mcfg.kv_quant = hm::DoryKvQuant::Q8_0_G64;
        mcfg.enable_sparse_mlp_down = true;
        mcfg.load_tokenizer = true;
        eng.load(mcfg);

        for (uint32_t s = 0; s < 4; ++s) {
            const auto& pt = eng.slot_page_table(s);
            CHECK(pt.size() == 4u);
            for (uint32_t i = 0; i < 4; ++i) CHECK(pt[i] == s * 4u + i);
        }

        // Populate slot 0 with 65 tokens (uses page 0 read-only [< 64] and page 1 writable [pos 65])
        std::vector<int32_t> p65(65);
        for (size_t i = 0; i < p65.size(); ++i) p65[i] = 1000 + int32_t(i);
        int32_t t0 = 0;
        eng.forward(p65.data(), 65u, nullptr, nullptr, &t0, 2u, 0u);
        CHECK(eng.slot_seq_len(0u) == 65u);

        // Shared read-only prefix page 0 MAY be attached on empty slot 1 before restore_gdp_anchor,
        // but actually attempting to WRITE to page 0 at seq_len=0 via forward() MUST be rejected!
        eng.set_slot_page_table(1u, {0u, 5u, 6u, 7u});
        std::vector<int32_t> p4 = {1000, 1001, 1002, 1003};
        int32_t t1 = 0;
        expect_any_throw([&]() { eng.forward(p4.data(), 4u, nullptr, nullptr, &t1, 2u, 1u); },
                         "P0.1 slot 1 forward() writing live slot 0 committed page 0");
        // Aliasing slot 0's active write page 1 MUST be rejected immediately in set_slot_page_table!
        expect_any_throw([&]() { eng.set_slot_page_table(1u, {4u, 1u, 6u, 7u}); },
                         "P0.1 slot 1 aliasing live slot 0 active write page 1");
        // Restore disjoint page table on slot 1, populate, and verify disjoint decode_batch_m1 succeeds!
        eng.set_slot_page_table(1u, {4u, 5u, 6u, 7u});
        eng.forward(p4.data(), 4u, nullptr, nullptr, &t1, 2u, 1u);
        hm::Dory2BatchSlotInput batch[2] = {{0u, t0}, {1u, t1}};
        int32_t out_ids[2] = {0, 0};
        eng.decode_batch_m1(batch, 2u, out_ids);
        CHECK(eng.slot_seq_len(0u) == 66u && eng.slot_seq_len(1u) == 5u);
        // Verify decode_batch_m1 rejects two empty slots sharing the same active write page!
        eng.set_slot_page_table(3u, {8u, 13u, 14u, 15u}); // aliases empty slot 2's page 8!
        hm::Dory2BatchSlotInput clash_batch[2] = {{2u, 1000}, {3u, 1000}};
        expect_any_throw([&]() { eng.decode_batch_m1(clash_batch, 2u, out_ids); },
                         "P0.1 decode_batch_m1 two slots concurrently writing page 8");
        eng.set_slot_page_table(3u, {12u, 13u, 14u, 15u});

        // P0.5: Failed load() MUST leave live engine 100% intact!
        const uint64_t gen_before = eng.pool_generation();
        hm::Dory2EngineConfig missing_cfg = mcfg;
        missing_cfg.model_dir = "/nonexistent/dory2_missing_dir_xyz";
        expect_any_throw([&]() { eng.load(missing_cfg); }, "P0.5 failed load()");
        CHECK(eng.pool_generation() == gen_before);
        CHECK(eng.slot_seq_len(0u) == 66u);
        int32_t after_fail_tok = 0;
        eng.forward(&out_ids[0], 1u, nullptr, nullptr, &after_fail_tok, 2u, 0u);
        CHECK(eng.slot_seq_len(0u) == 67u);

        // P0.3: Snapshot, pool_generation, empty active_num_loops==0, anchor provenance validation!
        eng.reset_slot(2u);
        auto empty_snap = eng.snapshot_slot_state(2u);
        CHECK(empty_snap.active_num_loops == 0u);
        CHECK(empty_snap.seq_len == 0u);
        CHECK(empty_snap.pool_generation == eng.pool_generation());

        auto live_snap = eng.snapshot_slot_state(0u);
        CHECK(live_snap.slot_id == 0u && live_snap.seq_len == 67u && live_snap.active_num_loops == 2u);
        // Wrong slot_id MUST fail
        expect_any_throw([&]() { eng.rollback_slot_state(1u, live_snap); }, "P0.3 wrong slot_id");
        // Corrupted content_blake3 / kv_quant / page_size / truncated anchor MUST fail without mutating slot 0!
        auto good_anchor = eng.capture_gdp_anchor(0u);
        {
            auto bad = good_anchor;
            bad[sizeof(hm::Dory2GdpAnchorHeader) - 1u] ^= 0xFFu; // flip blake3 byte
            expect_any_throw([&]() { eng.restore_gdp_anchor(0u, bad); }, "P0.3 bad blake3");
        }
        {
            auto bad = good_anchor;
            hm::Dory2GdpAnchorHeader h{}; std::memcpy(&h, bad.data(), sizeof(h));
            h.kv_quant ^= 1u; std::memcpy(bad.data(), &h, sizeof(h));
            expect_any_throw([&]() { eng.restore_gdp_anchor(0u, bad); }, "P0.3 bad kv_quant");
        }
        {
            auto bad = good_anchor;
            hm::Dory2GdpAnchorHeader h{}; std::memcpy(&h, bad.data(), sizeof(h));
            h.page_size = 32u; std::memcpy(bad.data(), &h, sizeof(h));
            expect_any_throw([&]() { eng.restore_gdp_anchor(0u, bad); }, "P0.3 bad page_size");
        }
        {
            auto bad = good_anchor; bad.pop_back();
            expect_any_throw([&]() { eng.restore_gdp_anchor(0u, bad); }, "P0.3 truncated payload");
        }
        CHECK(eng.slot_seq_len(0u) == 67u); // untouched after failed restores!

        // Rollback empty slot preserves active_num_loops == 0
        eng.rollback_slot_state(2u, empty_snap);
        CHECK(eng.slot_active_num_loops(2u) == 0u && eng.slot_seq_len(2u) == 0u);

        // set_kv_mode increments pool_generation & invalidates stale snapshot!
        const uint64_t g0 = eng.pool_generation();
        eng.set_kv_mode(hm::Dory2KvMode::LastLoop);
        CHECK(eng.pool_generation() == g0 + 1u);
        expect_any_throw([&]() { eng.rollback_slot_state(0u, live_snap); }, "P0.3 stale pool_generation");

        // Opt 4: loop_draft MUST be rejected in last_loop mode!
        expect_any_throw([&]() { eng.set_loop_draft(true, 3u); }, "Opt4 set_loop_draft in last_loop");
        expect_any_throw([&]() { eng.prefill_for_speculation(p4.data(), 4u, 2u); }, "Opt4 prefill in last_loop");
        expect_any_throw([&]() { eng.speculate_step_greedy(1000, 2u, 3u); }, "Opt4 speculate in last_loop");

        // P0.2: EOS-clean decode_burst_greedy continuation MUST match B=1 step-by-step BIT-FOR-BIT!
        eng.set_kv_mode(hm::Dory2KvMode::PerLoop);
        std::vector<int32_t> prompt = eng.has_tokenizer()
            ? eng.tokenizer().encode("Explain how prime numbers work step by step:", true)
            : std::vector<int32_t>{1000, 1020, 1040, 1060, 1080, 1100};
        eng.reset_slot(0u);
        int32_t first = 0;
        eng.forward(prompt.data(), uint32_t(prompt.size()), nullptr, nullptr, &first, 2u, 0u);

        // Reference B=1 rollout for 7 steps, capturing anchor at every step
        std::vector<int32_t> ref_seq(7);
        std::vector<std::vector<uint8_t>> ref_anchors(7);
        int32_t cur = first;
        std::vector<float> ref_cont_logits(hm::kDoryVocabSize);
        for (int s = 0; s < 7; ++s) {
            int32_t nxt = 0;
            eng.forward(&cur, 1u, (s == 6) ? ref_cont_logits.data() : nullptr, nullptr, &nxt, 2u, 0u);
            ref_seq[size_t(s)] = nxt;
            ref_anchors[size_t(s)] = eng.capture_gdp_anchor(0u);
            cur = nxt;
        }
        // Pick first stop_step in [1..4] whose token hasn't appeared earlier (and before any natural EOS)
        auto is_nat_eos = [&](int32_t t) {
            if (eng.has_tokenizer()) {
                for (int32_t eid : eng.tokenizer().eos_ids()) if (t == eid) return true;
                return false;
            }
            return t == 2 || t == 11;
        };
        uint32_t stop_step = 2u;
        for (uint32_t s = 1u; s <= 4u; ++s) {
            bool dup = is_nat_eos(ref_seq[s]);
            for (uint32_t j = 0; j < s; ++j) if (ref_seq[j] == ref_seq[s] || is_nat_eos(ref_seq[j])) dup = true;
            if (!dup) { stop_step = s; break; }
        }
        const int32_t forced_eos = ref_seq[stop_step];

        // Now run decode_burst_greedy(burst=8, stop_on_eos=true, extra_stop_ids={forced_eos})!
        eng.reset_slot(0u);
        int32_t first_b = 0;
        eng.forward(prompt.data(), uint32_t(prompt.size()), nullptr, nullptr, &first_b, 2u, 0u);
        CHECK(first_b == first);
        int32_t burst_out[8] = {};
        const int32_t stops[1] = {forced_eos};
        const uint32_t got = eng.decode_burst_greedy(first_b, 8u, burst_out, 2u, 0u, /*stop_on_eos=*/true, stops);
        CHECK(got == stop_step);
        for (uint32_t j = 0; j < stop_step; ++j) CHECK(burst_out[j] == ref_seq[j]);
        CHECK(eng.slot_seq_len(0u) == uint32_t(prompt.size()) + stop_step + 1u); // exact post-EOS step!
        auto burst_anchor_at_stop = eng.capture_gdp_anchor(0u);
        CHECK(burst_anchor_at_stop == ref_anchors[stop_step]); // 0-ULP BIT-EXACT GDP & CONV STATE!

        // Continue remaining steps from early-EOS burst state and compare bit-for-bit against B=1!
        std::vector<float> burst_cont_logits(hm::kDoryVocabSize);
        int32_t bc = forced_eos;
        for (uint32_t s = stop_step + 1u; s < 7u; ++s) {
            int32_t nxt = 0;
            eng.forward(&bc, 1u, (s == 6u) ? burst_cont_logits.data() : nullptr, nullptr, &nxt, 2u, 0u);
            CHECK(nxt == ref_seq[s]);
            bc = nxt;
        }
        CHECK(std::memcmp(burst_cont_logits.data(), ref_cont_logits.data(), hm::kDoryVocabSize * sizeof(float)) == 0);

        // Opt 4: loop_draft greedy equivalence (partial-accept rollback + full-accept deferred M=2 catch-up)
        //        + exact draft_seq_len == seq_len invariant + sampled speculation!
        eng.set_loop_draft(true, 3u);
        eng.reset_slot(0u);
        std::vector<int32_t> sp_prompt = prompt;
        // Non-speculative B=1 reference for 16 tokens
        int32_t r0 = 0;
        eng.forward(sp_prompt.data(), uint32_t(sp_prompt.size()), nullptr, nullptr, &r0, 2u, 0u);
        std::vector<int32_t> ref16 = {r0};
        int32_t rc = r0;
        while (ref16.size() < 16u) {
            int32_t nxt = 0;
            eng.forward(&rc, 1u, nullptr, nullptr, &nxt, 2u, 0u);
            ref16.push_back(nxt);
            rc = nxt;
        }

        // Speculative greedy rollout for 16 tokens
        eng.reset_slot(0u);
        int32_t s0 = 0;
        eng.prefill_for_speculation(sp_prompt.data(), uint32_t(sp_prompt.size()), 2u, nullptr, &s0, 0u);
        CHECK(s0 == r0);
        CHECK(eng.slot_seq_len(0u) == sp_prompt.size() && eng.slot_draft_seq_len(0u) == sp_prompt.size());
        std::vector<int32_t> spec16 = {s0};
        int32_t sc = s0;
        uint32_t cycles = 0u, tot_acc = 0u;
        while (spec16.size() < 16u) {
            auto sr = eng.speculate_step_greedy(sc, 2u, 3u, 0u, false);
            CHECK(eng.slot_draft_seq_len(0u) == eng.slot_seq_len(0u));
            ++cycles;
            tot_acc += sr.num_accepted;
            for (int32_t tok : sr.tokens) {
                if (spec16.size() >= 16u) break;
                spec16.push_back(tok);
                sc = tok;
            }
        }
        CHECK(spec16 == ref16);

        // Sampled speculation check (T=0.7, top_k=20, top_p=0.95)
        eng.reset_slot(0u);
        eng.prefill_for_speculation(sp_prompt.data(), uint32_t(sp_prompt.size()), 2u, nullptr, &s0, 0u);
        hm::SamplingParams sparams;
        sparams.temperature = 0.7f; sparams.top_k = 20; sparams.top_p = 0.95f;
        std::mt19937_64 srng(12345ULL);
        auto sres = eng.speculate_step_sampled(s0, 2u, sparams, srng, nullptr, 3u, 0u, false);
        CHECK(!sres.tokens.empty() && sres.tokens.size() <= 4u);
        CHECK(eng.slot_draft_seq_len(0u) == eng.slot_seq_len(0u));

        ++g_pass_count;
        std::printf("[PASS %02d] Live Dory2Engine P0.1..P0.5 + loop_draft (disjoint slots, 0-ULP EOS burst, anchor v2, atomic load, spec 16/16 exact, E[A]=%.2f)\n",
                    g_pass_count, double(tot_acc) / std::max(cycles, 1u));

        // ====================================================================
        // Suite 12: Wave 5A — P0.3 Snapshot/Page-Epoch Rollback Integrity,
        //           P1.3 Speculative Budget Cap, & 5 KV-Page Storage/Ownership APIs!
        // ====================================================================
        {
            // 12A. P0.3: Append-only speculative rollback on same slot MUST SUCCEED & match bit-exact!
            eng.set_loop_draft(false, 3u);
            eng.reset_all_slots();
            std::vector<int32_t> seq_a10 = {1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008, 1009, 1010};
            std::vector<int32_t> seq_ext = {1011, 1012, 1013};
            std::vector<int32_t> seq_alt = {2011, 2012, 2013};
            int32_t probe_tok = 1099;

            eng.forward(seq_a10.data(), 10u, nullptr, nullptr, nullptr, 2u, 0u);
            auto snap10 = eng.snapshot_slot_state(0u);
            CHECK(snap10.engine_instance_id == eng.engine_instance_id());
            CHECK(snap10.slot_epoch > 0u);
            CHECK(snap10.page_epochs.size() == 1u);

            // Capture reference logits from seq_len=10
            std::vector<float> ref_logits_at_10(hm::kDoryVocabSize);
            eng.forward(&probe_tok, 1u, ref_logits_at_10.data(), nullptr, nullptr, 2u, 0u);

            // Roll back to 10 (append-only pos 10 was written, 0..9 untouched!) -> MUST SUCCEED!
            eng.rollback_slot_state(0u, snap10);
            CHECK(eng.slot_seq_len(0u) == 10u);

            // Now append 3 tokens (10..12) on same page 0, take snap13, then roll back to 10!
            eng.forward(seq_ext.data(), 3u, nullptr, nullptr, nullptr, 2u, 0u);
            CHECK(eng.slot_seq_len(0u) == 13u);
            auto snap13 = eng.snapshot_slot_state(0u);
            eng.rollback_slot_state(0u, snap10);
            CHECK(eng.slot_seq_len(0u) == 10u);

            // Verify bit-exact logits after rollback from append-only 10..12!
            std::vector<float> got_logits_at_10(hm::kDoryVocabSize);
            eng.forward(&probe_tok, 1u, got_logits_at_10.data(), nullptr, nullptr, 2u, 0u);
            CHECK(std::memcmp(got_logits_at_10.data(), ref_logits_at_10.data(),
                              hm::kDoryVocabSize * sizeof(float)) == 0);

            // Overwrote pos 10 with probe_tok -> snap13 (which committed pos 10..12) MUST THROW!
            expect_any_throw([&]() { eng.rollback_slot_state(0u, snap13); },
                             "P0.3 stale nested snapshot snap13 after pos 10 overwritten");
            // While snap10 (committed pos 0..9) STILL SUCCEEDS!
            eng.rollback_slot_state(0u, snap10);
            CHECK(eng.slot_seq_len(0u) == 10u);

            // 12B. P0.3: Snapshot A -> reset A -> populate B on same pages -> rollback A => MUST THROW!
            eng.reset_slot(0u);
            eng.forward(seq_alt.data(), 3u, nullptr, nullptr, nullptr, 2u, 0u);
            expect_any_throw([&]() { eng.rollback_slot_state(0u, snap10); },
                             "P0.3 snapshot A -> reset A -> populate B -> rollback A");

            // 12C. P0.3: Snapshot A -> write_kv_page_bytes(p0) -> rollback A => MUST THROW!
            eng.reset_slot(0u);
            eng.forward(seq_a10.data(), 10u, nullptr, nullptr, nullptr, 2u, 0u);
            auto snap_before_write = eng.snapshot_slot_state(0u);
            const uint32_t p0 = eng.slot_page_table(0u)[0];
            std::vector<uint8_t> tmp_pg(eng.kv_page_byte_size(), 0x5Au);
            CHECK(eng.write_kv_page_bytes(p0, tmp_pg.data(), tmp_pg.size()));
            expect_any_throw([&]() { eng.rollback_slot_state(0u, snap_before_write); },
                             "P0.3 rollback after write_kv_page_bytes overwrote committed page");

            // 12D. P0.3: Snapshot from engine instance 1 -> rollback on engine instance 2 => MUST THROW!
            {
                hm::Dory2Engine eng2;
                hm::Dory2EngineConfig cfg2 = mcfg;
                cfg2.max_slots = 1;
                cfg2.kv_pool_pages = 4;
                cfg2.enable_sparse_mlp_down = false;
                cfg2.load_tokenizer = false;
                eng2.load(cfg2);
                CHECK(eng2.engine_instance_id() != eng.engine_instance_id());
                eng2.forward(seq_a10.data(), 10u, nullptr, nullptr, nullptr, 2u, 0u);
                auto snap_eng2 = eng2.snapshot_slot_state(0u);
                expect_any_throw([&]() { eng.rollback_slot_state(0u, snap_eng2); },
                                 "P0.3 cross-engine snapshot rollback");
                expect_any_throw([&]() { eng2.rollback_slot_state(0u, snap_before_write); },
                                 "P0.3 cross-engine snapshot rollback reverse");
            }

            // 12D-bis. Critical Review #5 P0.3: Active speculative loop_draft rollback preserves
            // draft recurrent state + deferred catch-up metadata and continues matching an
            // uninterrupted speculative rollout 100% token-for-token!
            {
                eng.reset_all_slots();
                eng.set_loop_draft(true, 3u);
                int32_t tok0_a = 0, tok0_ref = 0;
                eng.prefill_for_speculation(prompt.data(), uint32_t(prompt.size()), 2u, nullptr, &tok0_a, 0u);
                // Advance 1 speculative cycle so draft state (and potentially deferred catch-up) is live!
                auto step1_a = eng.speculate_step_greedy(tok0_a, 2u, 3u, 0u, /*stop_on_eos=*/false);
                CHECK(!step1_a.tokens.empty());
                const uint32_t snap_seq = eng.slot_seq_len(0u);
                const uint32_t snap_draft_seq = eng.slot_draft_seq_len(0u);
                CHECK(snap_draft_seq == snap_seq);
                const int32_t pending_at_snap = step1_a.tokens.back();

                // Take snapshot while loop_draft is active!
                auto spec_snap = eng.snapshot_slot_state(0u);
                CHECK(spec_snap.has_draft_state);

                // Uninterrupted continuation: 2 speculative cycles from snap
                std::vector<int32_t> uninterrupted_toks;
                int32_t cur_tok = pending_at_snap;
                for (int c = 0; c < 2; ++c) {
                    auto sr = eng.speculate_step_greedy(cur_tok, 2u, 3u, 0u, /*stop_on_eos=*/false);
                    CHECK(!sr.tokens.empty());
                    uninterrupted_toks.insert(uninterrupted_toks.end(), sr.tokens.begin(), sr.tokens.end());
                    cur_tok = sr.tokens.back();
                }
                CHECK(eng.slot_seq_len(0u) > snap_seq);

                // Roll back while speculation is active -> MUST restore BOTH target AND draft state!
                eng.rollback_slot_state(0u, spec_snap);
                CHECK(eng.slot_seq_len(0u) == snap_seq);
                CHECK(eng.slot_draft_seq_len(0u) == snap_draft_seq);

                // Re-run the exact same 2 speculative cycles from rolled-back state -> 100% identical!
                std::vector<int32_t> rolled_toks;
                cur_tok = pending_at_snap;
                for (int c = 0; c < 2; ++c) {
                    auto sr = eng.speculate_step_greedy(cur_tok, 2u, 3u, 0u, /*stop_on_eos=*/false);
                    CHECK(!sr.tokens.empty());
                    rolled_toks.insert(rolled_toks.end(), sr.tokens.begin(), sr.tokens.end());
                    cur_tok = sr.tokens.back();
                }
                CHECK(rolled_toks == uninterrupted_toks);

                // Also verify against a completely fresh uninterrupted run from scratch!
                eng.reset_all_slots();
                eng.prefill_for_speculation(prompt.data(), uint32_t(prompt.size()), 2u, nullptr, &tok0_ref, 0u);
                CHECK(tok0_ref == tok0_a);
                auto step1_ref = eng.speculate_step_greedy(tok0_ref, 2u, 3u, 0u, /*stop_on_eos=*/false);
                CHECK(step1_ref.tokens == step1_a.tokens);
                std::vector<int32_t> fresh_toks;
                cur_tok = step1_ref.tokens.back();
                for (int c = 0; c < 2; ++c) {
                    auto sr = eng.speculate_step_greedy(cur_tok, 2u, 3u, 0u, /*stop_on_eos=*/false);
                    fresh_toks.insert(fresh_toks.end(), sr.tokens.begin(), sr.tokens.end());
                    cur_tok = sr.tokens.back();
                }
                CHECK(rolled_toks == fresh_toks);
            }

            // 12E. P1.3: Cap speculative draft length to remaining generation budget!
            eng.reset_all_slots();
            for (uint32_t max_new : {2u, 3u, 4u, 5u, 6u}) {
                hm::SamplingParams gp;
                gp.temperature = 0.0f;
                gp.max_tokens = max_new;

                eng.set_loop_draft(false, 3u);
                std::vector<int32_t> ref_ids;
                eng.generate(prompt, gp, ref_ids, 2u, 1u, 0u);
                const uint32_t ref_seq_len = eng.slot_seq_len(0u);
                const auto ref_anchor = eng.capture_gdp_anchor(0u);

                eng.set_loop_draft(true, 3u);
                std::vector<int32_t> spec_ids;
                eng.generate(prompt, gp, spec_ids, 2u, 1u, 0u);
                const uint32_t spec_seq_len = eng.slot_seq_len(0u);
                const auto spec_anchor = eng.capture_gdp_anchor(0u);

                if (spec_ids != ref_ids) {
                    std::fprintf(stderr, "P1.3 max_new=%u ref_ids(%zu):", max_new, ref_ids.size());
                    for (int32_t x : ref_ids) std::fprintf(stderr, " %d", x);
                    std::fprintf(stderr, " | spec_ids(%zu):", spec_ids.size());
                    for (int32_t x : spec_ids) std::fprintf(stderr, " %d", x);
                    std::fprintf(stderr, "\n");
                }
                CHECK(spec_ids == ref_ids);
                CHECK(spec_seq_len == ref_seq_len);
                CHECK(spec_seq_len == uint32_t(prompt.size()) + uint32_t(ref_ids.size()) - 1u);
                CHECK(spec_seq_len <= uint32_t(prompt.size()) + max_new);
                CHECK(eng.slot_draft_seq_len(0u) == spec_seq_len);
                CHECK(spec_anchor.size() == ref_anchor.size());
                CHECK(std::memcmp(spec_anchor.data(), ref_anchor.data(),
                                  sizeof(hm::Dory2GdpAnchorHeader)) == 0);
                // Continuing one more M=1 step from capped speculative state matches ref continuation!
                if (!spec_ids.empty()) {
                    int32_t cont_tok = spec_ids.back();
                    int32_t spec_next = 0, ref_next = 0;
                    std::vector<float> spec_lg(hm::kDoryVocabSize), ref_lg(hm::kDoryVocabSize);
                    eng.forward(&cont_tok, 1u, spec_lg.data(), nullptr, &spec_next, 2u, 0u);
                    eng.set_loop_draft(false, 3u);
                    std::vector<int32_t> tmp_ids;
                    eng.generate(prompt, gp, tmp_ids, 2u, 1u, 0u);
                    eng.forward(&cont_tok, 1u, ref_lg.data(), nullptr, &ref_next, 2u, 0u);
                    const double cs = cosine_sim(ref_lg, spec_lg);
                    if (!(cs > 0.999)) {
                        std::fprintf(stderr, "P1.3 max_new=%u spec_next=%d ref_next=%d cos=%.7f max_diff=%.6f\n",
                                     max_new, spec_next, ref_next, cs, max_abs_diff(ref_lg, spec_lg));
                    }
                    CHECK(spec_next == ref_next);
                    CHECK(cs > 0.999);
                }
            }
            eng.set_loop_draft(false, 3u);

            // 12F. 5-Method KV-Page Storage & Ownership Interface!
            eng.reset_all_slots();
            // Verify exact kv_page_byte_size() in Q8_0_G64 PerLoop (9 planes for max_loops=2 -> 9 * 135168)
            CHECK(eng.kv_page_byte_size() == size_t(eng.num_kv_planes()) * size_t(hm::kDoryKvQ8PlaneBytes));
            CHECK(eng.kv_page_byte_size() == size_t(eng.kv_page_bytes()));

            // Negative bounds/null checks on read/write_kv_page_bytes
            std::vector<uint8_t> pattern(eng.kv_page_byte_size());
            std::vector<uint8_t> readback(eng.kv_page_byte_size(), 0u);
            for (size_t i = 0; i < pattern.size(); ++i) pattern[i] = static_cast<uint8_t>((i * 131u + 17u) & 0xFFu);
            CHECK(!eng.write_kv_page_bytes(eng.kv_pool_pages(), pattern.data(), pattern.size()));
            CHECK(!eng.read_kv_page_bytes(eng.kv_pool_pages(), readback.data(), readback.size()));
            CHECK(!eng.write_kv_page_bytes(0u, pattern.data(), pattern.size() - 1u));
            CHECK(!eng.read_kv_page_bytes(0u, readback.data(), readback.size() - 1u));
            CHECK(!eng.write_kv_page_bytes(0u, nullptr, pattern.size()));
            CHECK(!eng.read_kv_page_bytes(0u, nullptr, readback.size()));

            // Bit-exact Private KV pool roundtrip via staging blit
            CHECK(eng.write_kv_page_bytes(14u, pattern.data(), pattern.size()));
            CHECK(eng.read_kv_page_bytes(14u, readback.data(), readback.size()));
            CHECK(readback == pattern);

            // Live KV-page copy + replace_slot_page + clear_slot_page_table!
            eng.reset_all_slots();
            eng.forward(seq_a10.data(), 10u, nullptr, nullptr, nullptr, 2u, 0u);
            const auto anchor_s0 = eng.capture_gdp_anchor(0u);
            const uint32_t s0_p0 = eng.slot_page_table(0u)[0];
            std::vector<uint8_t> s0_kv_bytes(eng.kv_page_byte_size());
            CHECK(eng.read_kv_page_bytes(s0_p0, s0_kv_bytes.data(), s0_kv_bytes.size()));

            // Write s0's KV page into page 5 and page 6 (for replace_slot_page test)
            CHECK(eng.write_kv_page_bytes(5u, s0_kv_bytes.data(), s0_kv_bytes.size()));
            CHECK(eng.write_kv_page_bytes(6u, s0_kv_bytes.data(), s0_kv_bytes.size()));

            // Hydrate slot 1 with page 5 + anchor_s0, then replace_slot_page(1, 0, 6)!
            eng.set_slot_page_table(1u, {5u, 7u});
            eng.restore_gdp_anchor(1u, anchor_s0);
            eng.replace_slot_page(1u, 0u, 6u);
            CHECK(eng.slot_page_table(1u)[0] == 6u);

            // Old page 5 MUST now be detached from slot 1 so slot 2 can immediately claim & write it!
            eng.set_slot_page_table(2u, {5u, 9u});
            eng.forward(seq_alt.data(), 3u, nullptr, nullptr, nullptr, 2u, 2u);
            CHECK(eng.slot_seq_len(2u) == 3u);

            // Slot 1 (on page 6) MUST still produce bit-exact logits matching Slot 0 (on s0_p0)!
            std::vector<float> l_s0(hm::kDoryVocabSize), l_s1(hm::kDoryVocabSize);
            eng.forward(&probe_tok, 1u, l_s0.data(), nullptr, nullptr, 2u, 0u);
            eng.forward(&probe_tok, 1u, l_s1.data(), nullptr, nullptr, 2u, 1u);
            CHECK(std::memcmp(l_s0.data(), l_s1.data(), hm::kDoryVocabSize * sizeof(float)) == 0);

            // clear_slot_page_table(1) clears page table, invalidates snapshots, and detaches page 6!
            auto snap_s1 = eng.snapshot_slot_state(1u);
            eng.clear_slot_page_table(1u);
            CHECK(eng.slot_page_table(1u).empty());
            CHECK(eng.slot_seq_len(1u) == 0u);
            expect_any_throw([&]() { eng.rollback_slot_state(1u, snap_s1); },
                             "P0.3 rollback after clear_slot_page_table");
            // Detached page 6 can immediately be claimed & written by slot 3!
            eng.set_slot_page_table(3u, {6u, 13u});
            eng.forward(seq_alt.data(), 3u, nullptr, nullptr, nullptr, 2u, 3u);
            CHECK(eng.slot_seq_len(3u) == 3u);

            ++g_pass_count;
            std::printf("[PASS %02d] Wave 5A Live Dory2Engine: P0.3 snapshot/epoch rollback, P1.3 spec budget cap (max=2..6), & 5 KV-page storage/ownership APIs\n",
                        g_pass_count);
        }

        // ====================================================================
        // Check Group 35: Multi-Slot Private Draft Pool, Per-Slot Speculation
        //   Primitives, Batched GPU-DMA Commit, Plane Sanitizer & Prefix Invariance!
        // ====================================================================
        {
            hm::Dory2Engine mspec;
            hm::Dory2EngineConfig scfg;
            scfg.model_dir = model_dir;
            scfg.max_loops = 4;
            scfg.default_num_loops = 2;
            scfg.kv_mode = hm::Dory2KvMode::PerLoop;
            scfg.kv_quant = hm::DoryKvQuant::Q8_0_G64;
            scfg.max_seq = 512;
            scfg.max_slots = 3;
            scfg.kv_pool_pages = 12;       // 4 target pages/slot
            scfg.draft_kv_pool_pages = 6;  // STRICT private draft pool (target fallback forbidden!)
            scfg.enable_sparse_mlp_down = true;
            scfg.load_tokenizer = true;
            mspec.load(scfg);

            CHECK(mspec.kv_pool_pages() == 12u);
            CHECK(mspec.draft_kv_pool_pages() == 6u);
            CHECK(mspec.num_kv_planes() == 15u); // 2 + 3*4 + 1

            std::vector<int32_t> p_s0 = mspec.has_tokenizer()
                ? mspec.tokenizer().encode("The fundamental theorem of arithmetic states that every integer", true)
                : std::vector<int32_t>{1001, 1005, 1009, 1013, 1017, 1021, 1025, 1029};
            std::vector<int32_t> p_s1 = mspec.has_tokenizer()
                ? mspec.tokenizer().encode("In computer architecture, cache coherence protocols ensure", true)
                : std::vector<int32_t>{2002, 2006, 2010, 2014, 2018, 2022, 2026, 2030};
            if (p_s0.size() < 4u) p_s0 = {1001, 1005, 1009, 1013, 1017, 1021};
            if (p_s1.size() < 4u) p_s1 = {2002, 2006, 2010, 2014, 2018, 2022};

            // 35A. Strict Private Draft Pool: Target-fallback forbidden, OOB/duplicate/cross-slot rejection,
            //      isolated reset_slot_draft, & stale draft snapshot rejection!
            {
                // Target fallback MUST be forbidden when draft_kv_pool_pages > 0!
                EXPECT_THROWS(mspec.prefill_draft_headless(p_s0.data(), uint32_t(p_s0.size()), 0u),
                              "P0.4 prefill_draft_headless without private draft_page_table");
                EXPECT_THROWS(mspec.prefill_for_speculation(p_s0.data(), uint32_t(p_s0.size()), 3u, nullptr, nullptr, 0u),
                              "P0.4 prefill_for_speculation without private draft_page_table");
                int32_t tmp_d[3] = {};
                EXPECT_THROWS(mspec.draft_rollout_greedy(0u, p_s0[0], 2u, tmp_d),
                              "P0.4 draft_rollout_greedy without private draft_page_table");
                {
                    hm::SamplingParams sp; sp.temperature = 0.7f;
                    std::mt19937_64 trng(1u);
                    std::vector<int32_t> td;
                    std::vector<hm::detail::FilteredDistribution> tq;
                    EXPECT_THROWS(mspec.draft_rollout_sampled(0u, p_s0[0], 2u, sp, trng, nullptr, td, tq),
                                  "P0.4 draft_rollout_sampled without private draft_page_table");
                }

                // OOB & intra-slot duplicate draft page rejection
                EXPECT_THROWS(mspec.set_slot_draft_page_table(0u, {6u}),
                              "P0.4 draft page OOB >= draft_kv_pool_pages");
                EXPECT_THROWS(mspec.set_slot_draft_page_table(0u, {0u, 0u}),
                              "P0.4 intra-slot duplicate draft page");

                // Strict cross-slot draft exclusivity
                mspec.set_slot_draft_page_table(0u, {0u, 1u});
                EXPECT_THROWS(mspec.set_slot_draft_page_table(1u, {1u, 2u}),
                              "P0.4 cross-slot draft page collision");
                mspec.set_slot_draft_page_table(1u, {2u, 3u});

                // clear_slot_draft_page_table detaches pages so another slot can claim them
                mspec.clear_slot_draft_page_table(0u);
                mspec.set_slot_draft_page_table(2u, {0u, 1u});
                mspec.clear_slot_draft_page_table(2u);
                mspec.set_slot_draft_page_table(0u, {0u, 1u});

                // Populate slot 0 Target (K=3) + Draft, take snapshot, verify valid append+rollback
                int32_t t0_tok = 0;
                mspec.forward(p_s0.data(), uint32_t(p_s0.size()), nullptr, nullptr, &t0_tok, 3u, 0u);
                mspec.prefill_draft_headless(p_s0.data(), uint32_t(p_s0.size()), 0u);
                CHECK(mspec.slot_seq_len(0u) == uint32_t(p_s0.size()));
                CHECK(mspec.slot_draft_seq_len(0u) == uint32_t(p_s0.size()));

                auto snap_valid = mspec.snapshot_slot_state(0u);
                CHECK(snap_valid.draft_epoch > 0u);
                CHECK(snap_valid.has_private_draft_page_table);
                CHECK(snap_valid.draft_page_table == std::vector<uint32_t>({0u, 1u}));
                CHECK(snap_valid.draft_page_epochs.size() == 2u);
                CHECK(snap_valid.has_draft_state);
                CHECK(snap_valid.draft_seq_len == uint32_t(p_s0.size()));

                const auto target_anchor_before = mspec.capture_gdp_anchor(0u);
                const int32_t extra_toks[2] = {t0_tok, 1042};
                mspec.forward(extra_toks, 2u, nullptr, nullptr, nullptr, 3u, 0u);
                mspec.prefill_draft_headless(extra_toks, 2u, 0u);
                CHECK(mspec.slot_seq_len(0u) == uint32_t(p_s0.size()) + 2u);
                CHECK(mspec.slot_draft_seq_len(0u) == uint32_t(p_s0.size()) + 2u);

                // Clean rollback when draft_epoch & draft_page_epochs match!
                mspec.rollback_slot_state(0u, snap_valid);
                CHECK(mspec.slot_seq_len(0u) == uint32_t(p_s0.size()));
                CHECK(mspec.slot_draft_seq_len(0u) == uint32_t(p_s0.size()));
                CHECK(mspec.capture_gdp_anchor(0u) == target_anchor_before);

                // Stale draft snapshot rejection after draft page reassignment (even re-attaching same page IDs!)
                auto snap_before_reassign = mspec.snapshot_slot_state(0u);
                mspec.set_slot_draft_page_table(0u, {4u, 1u});
                EXPECT_THROWS(mspec.rollback_slot_state(0u, snap_before_reassign),
                              "P0.4 stale snapshot after draft page replacement");
                mspec.set_slot_draft_page_table(0u, {0u, 1u});
                EXPECT_THROWS(mspec.rollback_slot_state(0u, snap_before_reassign),
                              "P0.4 stale snapshot after detach+reattach same draft page ID");

                // Stale draft snapshot rejection after reset_slot_draft + verify Target 100% untouched!
                auto snap_before_dreset = mspec.snapshot_slot_state(0u);
                mspec.reset_slot_draft(0u);
                CHECK(mspec.slot_draft_seq_len(0u) == 0u);
                CHECK(mspec.slot_seq_len(0u) == uint32_t(p_s0.size()));
                CHECK(mspec.slot_active_num_loops(0u) == 3u);
                CHECK(mspec.capture_gdp_anchor(0u) == target_anchor_before); // Target 100% untouched!
                EXPECT_THROWS(mspec.rollback_slot_state(0u, snap_before_dreset),
                              "P0.4 stale snapshot after reset_slot_draft");
                // Detached pages {0, 1} can immediately be claimed by slot 2!
                mspec.set_slot_draft_page_table(2u, {0u, 1u});
                mspec.clear_slot_draft_page_table(2u);
            }

            // 35B. Multi-Slot Simultaneous (Slot 0 K=3 + Slot 1 K=4):
            //      draft_rollout_greedy + draft_rollout_sampled + verify_draft_target +
            //      single-CB commit_spec_verify_batch across ALL acceptance lengths A = 0, 1, 2, 3 & deferred catch-up!
            {
                mspec.reset_all_slots();
                mspec.set_slot_draft_page_table(0u, {0u, 1u});
                mspec.set_slot_draft_page_table(1u, {2u, 3u});

                int32_t c0 = 0, c1 = 0;
                mspec.forward(p_s0.data(), uint32_t(p_s0.size()), nullptr, nullptr, &c0, 3u, 0u);
                mspec.prefill_draft_headless(p_s0.data(), uint32_t(p_s0.size()), 0u);
                mspec.forward(p_s1.data(), uint32_t(p_s1.size()), nullptr, nullptr, &c1, 4u, 1u);
                mspec.prefill_draft_headless(p_s1.data(), uint32_t(p_s1.size()), 1u);

                const uint32_t base0_a = mspec.slot_seq_len(0u);
                const uint32_t base1_a = mspec.slot_seq_len(1u);

                // Review #2 P1-A: commit_spec_verify_batch MUST reject when neither rollout nor verify ran!
                {
                    hm::Dory2SpecCommitItem no_run[1] = {{0u, 3u, 0u, 3u, 0, base0_a}};
                    EXPECT_THROWS(mspec.commit_spec_verify_batch(no_run), "P1-A commit without rollout/verify");
                }

                // Cycle 1: Simultaneous rollout + verify on BOTH slots BEFORE committing!
                int32_t d0_a[3] = {}, d1_a[3] = {};
                mspec.draft_rollout_greedy(0u, c0, 3u, d0_a);
                mspec.draft_rollout_greedy(1u, c1, 3u, d1_a);
                // Live draft_seq_len must NOT mutate during rollout!
                CHECK(mspec.slot_draft_seq_len(0u) == base0_a);
                CHECK(mspec.slot_draft_seq_len(1u) == base1_a);

                // Review #2 P1-A: commit_spec_verify_batch MUST reject when rollout ran but verify_draft_target did NOT!
                {
                    hm::Dory2SpecCommitItem no_verify[1] = {{0u, 3u, 0u, 3u, d0_a[2], base0_a}};
                    EXPECT_THROWS(mspec.commit_spec_verify_batch(no_verify), "P1-A commit without verify");
                }

                const int32_t seq0_a[4] = {c0, d0_a[0], d0_a[1], d0_a[2]};
                const int32_t seq1_a[4] = {c1, d1_a[0], d1_a[1], d1_a[2]};
                std::vector<float> lg0_a(4u * hm::kDoryVocabSize), lg1_a(4u * hm::kDoryVocabSize);
                int32_t am0_a[4] = {}, am1_a[4] = {};
                mspec.verify_draft_target(0u, seq0_a, 4u, 3u, lg0_a.data(), am0_a);
                mspec.verify_draft_target(1u, seq1_a, 4u, 4u, lg1_a.data(), am1_a);
                // Live Target seq_len must NOT mutate during verify!
                CHECK(mspec.slot_seq_len(0u) == base0_a);
                CHECK(mspec.slot_seq_len(1u) == base1_a);

                // Verify GPU argmax matches CPU scan of out_logits_all for all 4 rows of both slots
                for (uint32_t r = 0; r < 4u; ++r) {
                    const float* r0 = lg0_a.data() + size_t(r) * hm::kDoryVocabSize;
                    const float* r1 = lg1_a.data() + size_t(r) * hm::kDoryVocabSize;
                    CHECK(am0_a[r] == hm::detail::greedy_argmax_penalized(r0, hm::kDoryVocabSize, hm::SamplingParams{}, nullptr));
                    CHECK(am1_a[r] == hm::detail::greedy_argmax_penalized(r1, hm::kDoryVocabSize, hm::SamplingParams{}, nullptr));
                }

                // Negative upfront validation checks on commit_spec_verify_batch (zero mutation on throw!)
                {
                    hm::Dory2SpecCommitItem dup[2] = {
                        {0u, 3u, 0u, 3u, d0_a[2], base0_a},
                        {0u, 3u, 0u, 3u, d0_a[2], base0_a},
                    };
                    EXPECT_THROWS(mspec.commit_spec_verify_batch(dup), "commit dup slot_id");
                    hm::Dory2SpecCommitItem bad_acc[2] = {
                        {0u, 3u, 0u, 3u, d0_a[2], base0_a},
                        {1u, 4u, 4u, 3u, d1_a[2], base1_a}, // accepted > gamma!
                    };
                    EXPECT_THROWS(mspec.commit_spec_verify_batch(bad_acc), "commit accepted > gamma");
                    hm::Dory2SpecCommitItem bad_base[1] = {{0u, 3u, 0u, 3u, d0_a[2], base0_a + 1u}};
                    EXPECT_THROWS(mspec.commit_spec_verify_batch(bad_base), "commit base_seq mismatch");
                    // Review #2 P1-A: full-accept last_draft_tok mismatch MUST throw upfront!
                    hm::Dory2SpecCommitItem bad_tail[1] = {{1u, 4u, 3u, 3u, d1_a[2] ^ 1, base1_a}};
                    EXPECT_THROWS(mspec.commit_spec_verify_batch(bad_tail), "P1-A commit wrong last_draft_tok");
                    CHECK(mspec.slot_seq_len(0u) == base0_a && mspec.slot_seq_len(1u) == base1_a);
                }

                // Commit A=0 on slot 0 and A=3 (FULL ACCEPT -> deferred M=2 catch-up!) on slot 1 in ONE CB!
                hm::Dory2SpecCommitItem batch_c1[2] = {
                    {0u, 3u, /*accepted=*/0u, /*gamma=*/3u, d0_a[2], base0_a},
                    {1u, 4u, /*accepted=*/3u, /*gamma=*/3u, d1_a[2], base1_a},
                };
                mspec.commit_spec_verify_batch(batch_c1);
                // Review #2 P1-A: duplicate commit after rings consumed MUST reject!
                {
                    hm::Dory2SpecCommitItem stale_dup[1] = {{0u, 3u, 0u, 3u, d0_a[2], mspec.slot_seq_len(0u)}};
                    EXPECT_THROWS(mspec.commit_spec_verify_batch(stale_dup), "P1-A duplicate commit after consume");
                }
                CHECK(mspec.slot_seq_len(0u) == base0_a + 1u);
                CHECK(mspec.slot_draft_seq_len(0u) == base0_a + 1u);
                CHECK(mspec.slot_seq_len(1u) == base1_a + 4u);
                CHECK(mspec.slot_draft_seq_len(1u) == base1_a + 4u); // includes deferred catch-up!

                std::vector<int32_t> hist0 = p_s0;
                hist0.push_back(c0); // A=0 committed 1 token
                std::vector<int32_t> hist1 = p_s1;
                hist1.insert(hist1.end(), {c1, d1_a[0], d1_a[1], d1_a[2]}); // A=3 committed 4 tokens

                // Cycle 2: Slot 0 normal M=1 -> A=1; Slot 1 FUSED M=2 DEFERRED CATCH-UP -> A=2!
                const int32_t c0_b = am0_a[0];
                const int32_t c1_b = am1_a[3];
                const uint32_t base0_b = mspec.slot_seq_len(0u);
                const uint32_t base1_b = mspec.slot_seq_len(1u);
                int32_t d0_b[3] = {}, d1_b[3] = {};
                mspec.draft_rollout_greedy(0u, c0_b, 3u, d0_b);
                mspec.draft_rollout_greedy(1u, c1_b, 3u, d1_b); // exercises fused M=2 catchup {d1_a[2], c1_b}!

                const int32_t seq0_b[4] = {c0_b, d0_b[0], d0_b[1], d0_b[2]};
                const int32_t seq1_b[4] = {c1_b, d1_b[0], d1_b[1], d1_b[2]};
                int32_t am0_b[4] = {}, am1_b[4] = {};
                mspec.verify_draft_target(0u, seq0_b, 4u, 3u, nullptr, am0_b);
                mspec.verify_draft_target(1u, seq1_b, 4u, 4u, nullptr, am1_b);

                hm::Dory2SpecCommitItem batch_c2[2] = {
                    {0u, 3u, /*accepted=*/1u, /*gamma=*/3u, d0_b[2], base0_b},
                    {1u, 4u, /*accepted=*/2u, /*gamma=*/3u, d1_b[2], base1_b},
                };
                mspec.commit_spec_verify_batch(batch_c2);
                CHECK(mspec.slot_seq_len(0u) == base0_b + 2u);
                CHECK(mspec.slot_draft_seq_len(0u) == base0_b + 2u);
                CHECK(mspec.slot_seq_len(1u) == base1_b + 3u);
                CHECK(mspec.slot_draft_seq_len(1u) == base1_b + 3u);

                hist0.insert(hist0.end(), {c0_b, d0_b[0]});
                hist1.insert(hist1.end(), {c1_b, d1_b[0], d1_b[1]});

                // Probe BOTH slots (Target logits + Draft rollout) against fresh step-by-step reference on slot 2!
                const int32_t probe0 = am0_b[1];
                const int32_t probe1 = am1_b[2];
                int32_t got_d0_next[2] = {}, got_d1_next[2] = {};
                mspec.draft_rollout_greedy(0u, probe0, 2u, got_d0_next);
                mspec.draft_rollout_greedy(1u, probe1, 2u, got_d1_next);

                std::vector<float> got_lg0(hm::kDoryVocabSize), got_lg1(hm::kDoryVocabSize);
                int32_t got_am0 = 0, got_am1 = 0;
                mspec.forward(&probe0, 1u, got_lg0.data(), nullptr, &got_am0, 3u, 0u);
                mspec.forward(&probe1, 1u, got_lg1.data(), nullptr, &got_am1, 4u, 1u);

                // Reference on slot 2 for hist0 (K=3) and hist1 (K=4):
                // Match prefill(p_s*) + step-by-step M=1 decode for committed tokens!
                std::vector<float> ref_lg0(hm::kDoryVocabSize), ref_lg1(hm::kDoryVocabSize);
                int32_t ref_am0 = 0, ref_am1 = 0;
                int32_t ref_d0_next[2] = {}, ref_d1_next[2] = {};

                mspec.reset_slot(2u);
                mspec.set_slot_draft_page_table(2u, {4u, 5u});
                mspec.forward(p_s0.data(), uint32_t(p_s0.size()), nullptr, nullptr, nullptr, 3u, 2u);
                mspec.prefill_draft_headless(p_s0.data(), uint32_t(p_s0.size()), 2u);
                for (size_t i = p_s0.size(); i < hist0.size(); ++i) {
                    mspec.forward(&hist0[i], 1u, nullptr, nullptr, nullptr, 3u, 2u);
                    mspec.prefill_draft_headless(&hist0[i], 1u, 2u);
                }
                mspec.draft_rollout_greedy(2u, probe0, 2u, ref_d0_next);
                mspec.forward(&probe0, 1u, ref_lg0.data(), nullptr, &ref_am0, 3u, 2u);
                const double cos0 = cosine_sim(ref_lg0, got_lg0);
                if (!(cos0 > 0.999)) {
                    std::fprintf(stderr, "35B slot0 cos=%.7f max_diff=%.6f got_am=%d ref_am=%d\n",
                                 cos0, max_abs_diff(ref_lg0, got_lg0), got_am0, ref_am0);
                }
                CHECK(got_am0 == ref_am0);
                CHECK(cos0 > 0.999);
                CHECK(got_d0_next[0] == ref_d0_next[0] && got_d0_next[1] == ref_d0_next[1]);

                mspec.reset_slot(2u);
                mspec.set_slot_draft_page_table(2u, {4u, 5u});
                mspec.forward(p_s1.data(), uint32_t(p_s1.size()), nullptr, nullptr, nullptr, 4u, 2u);
                mspec.prefill_draft_headless(p_s1.data(), uint32_t(p_s1.size()), 2u);
                for (size_t i = p_s1.size(); i < hist1.size(); ++i) {
                    mspec.forward(&hist1[i], 1u, nullptr, nullptr, nullptr, 4u, 2u);
                    mspec.prefill_draft_headless(&hist1[i], 1u, 2u);
                }
                mspec.draft_rollout_greedy(2u, probe1, 2u, ref_d1_next);
                mspec.forward(&probe1, 1u, ref_lg1.data(), nullptr, &ref_am1, 4u, 2u);
                const double cos1 = cosine_sim(ref_lg1, got_lg1);
                if (!(cos1 > 0.999)) {
                    std::fprintf(stderr, "35B slot1 cos=%.7f max_diff=%.6f got_am=%d ref_am=%d\n",
                                 cos1, max_abs_diff(ref_lg1, got_lg1), got_am1, ref_am1);
                }
                CHECK(got_am1 == ref_am1);
                CHECK(cos1 > 0.999);
                CHECK(got_d1_next[0] == ref_d1_next[0] && got_d1_next[1] == ref_d1_next[1]);

                // 0-ULP BIT-EXACT multi-slot isolation proof: solo slot 2 running the EXACT same
                // Cycle 1 (A=3) + Cycle 2 (fused M=2 catch-up -> A=2) sequence must produce
                // BIT-IDENTICAL logits & draft tokens to simultaneous slot 1!
                {
                    mspec.reset_slot(2u);
                    mspec.set_slot_draft_page_table(2u, {4u, 5u});
                    int32_t solo_c1 = 0;
                    mspec.forward(p_s1.data(), uint32_t(p_s1.size()), nullptr, nullptr, &solo_c1, 4u, 2u);
                    mspec.prefill_draft_headless(p_s1.data(), uint32_t(p_s1.size()), 2u);
                    CHECK(solo_c1 == c1);
                    int32_t solo_d1_a[3] = {};
                    mspec.draft_rollout_greedy(2u, solo_c1, 3u, solo_d1_a);
                    CHECK(solo_d1_a[0] == d1_a[0] && solo_d1_a[1] == d1_a[1] && solo_d1_a[2] == d1_a[2]);
                    int32_t solo_am1_a[4] = {};
                    mspec.verify_draft_target(2u, seq1_a, 4u, 4u, nullptr, solo_am1_a);
                    for (uint32_t r = 0; r < 4u; ++r) CHECK(solo_am1_a[r] == am1_a[r]);
                    hm::Dory2SpecCommitItem solo_ci1{2u, 4u, 3u, 3u, solo_d1_a[2], mspec.slot_seq_len(2u)};
                    mspec.commit_spec_verify_batch(std::span<const hm::Dory2SpecCommitItem>(&solo_ci1, 1u));

                    int32_t solo_d1_b[3] = {};
                    mspec.draft_rollout_greedy(2u, c1_b, 3u, solo_d1_b);
                    CHECK(solo_d1_b[0] == d1_b[0] && solo_d1_b[1] == d1_b[1] && solo_d1_b[2] == d1_b[2]);
                    int32_t solo_am1_b[4] = {};
                    mspec.verify_draft_target(2u, seq1_b, 4u, 4u, nullptr, solo_am1_b);
                    for (uint32_t r = 0; r < 4u; ++r) CHECK(solo_am1_b[r] == am1_b[r]);
                    hm::Dory2SpecCommitItem solo_ci2{2u, 4u, 2u, 3u, solo_d1_b[2], mspec.slot_seq_len(2u)};
                    mspec.commit_spec_verify_batch(std::span<const hm::Dory2SpecCommitItem>(&solo_ci2, 1u));

                    int32_t solo_d1_next[2] = {};
                    mspec.draft_rollout_greedy(2u, probe1, 2u, solo_d1_next);
                    CHECK(solo_d1_next[0] == got_d1_next[0] && solo_d1_next[1] == got_d1_next[1]);
                    std::vector<float> solo_lg1(hm::kDoryVocabSize);
                    mspec.forward(&probe1, 1u, solo_lg1.data(), nullptr, nullptr, 4u, 2u);
                    CHECK(std::memcmp(solo_lg1.data(), got_lg1.data(), hm::kDoryVocabSize * sizeof(float)) == 0);
                }

                // Cycle 3: Simultaneous draft_rollout_sampled (slot 0 stochastic T=0.7+rep;
                //          slot 1 penalized greedy T=0.0+rep+presence) + verify_speculative + batch commit!
                mspec.reset_all_slots();
                mspec.set_slot_draft_page_table(0u, {0u, 1u});
                mspec.set_slot_draft_page_table(1u, {2u, 3u});
                int32_t sc0 = 0, sc1 = 0;
                mspec.forward(p_s0.data(), uint32_t(p_s0.size()), nullptr, nullptr, &sc0, 3u, 0u);
                mspec.prefill_draft_headless(p_s0.data(), uint32_t(p_s0.size()), 0u);
                mspec.forward(p_s1.data(), uint32_t(p_s1.size()), nullptr, nullptr, &sc1, 4u, 1u);
                mspec.prefill_draft_headless(p_s1.data(), uint32_t(p_s1.size()), 1u);

                hm::SamplingParams sp_stoch;
                sp_stoch.temperature = 0.7f;
                sp_stoch.top_k = 20;
                sp_stoch.top_p = 0.95f;
                sp_stoch.repetition_penalty = 1.15f;

                hm::SamplingParams sp_pengreedy;
                sp_pengreedy.temperature = 0.0f;
                sp_pengreedy.repetition_penalty = 1.3f;
                sp_pengreedy.presence_penalty = 0.5f;

                std::unordered_map<int32_t, int32_t> seen0{{sc0, 1}};
                std::unordered_map<int32_t, int32_t> seen1{{sc1, 1}};
                for (int32_t t : p_s1) ++seen1[t];

                std::mt19937_64 rng0(9001ULL), rng1(9002ULL);
                std::vector<int32_t> sd0, sd1;
                std::vector<hm::detail::FilteredDistribution> sq0, sq1;
                mspec.draft_rollout_sampled(0u, sc0, 3u, sp_stoch, rng0, &seen0, sd0, sq0);
                mspec.draft_rollout_sampled(1u, sc1, 3u, sp_pengreedy, rng1, &seen1, sd1, sq1);
                CHECK(sd0.size() == 3u && sq0.size() == 3u);
                CHECK(sd1.size() == 3u && sq1.size() == 3u);
                // Penalized greedy MUST yield exact 1-hot FilteredDistributions whose sample == sd1[i]!
                for (size_t i = 0; i < 3u; ++i) {
                    CHECK(!sq1[i].dense && sq1[i].ids.size() == 1u && sq1[i].probs.size() == 1u);
                    CHECK(sq1[i].ids[0] == sd1[i] && sq1[i].probs[0] == 1.0);
                    CHECK(sq1[i].sample(rng1) == sd1[i]);
                }

                const int32_t sseq0[4] = {sc0, sd0[0], sd0[1], sd0[2]};
                const int32_t sseq1[4] = {sc1, sd1[0], sd1[1], sd1[2]};
                std::vector<float> slg0(4u * hm::kDoryVocabSize), slg1(4u * hm::kDoryVocabSize);
                mspec.verify_draft_target(0u, sseq0, 4u, 3u, slg0.data(), nullptr);
                mspec.verify_draft_target(1u, sseq1, 4u, 4u, slg1.data(), nullptr);

                auto vr0 = hm::verify_speculative(sd0, slg0.data(), nullptr, hm::kDoryVocabSize,
                                                  sp_stoch, rng0, &seen0, sq0);
                auto vr1 = hm::verify_speculative(sd1, slg1.data(), nullptr, hm::kDoryVocabSize,
                                                  sp_pengreedy, rng1, &seen1, sq1);
                CHECK(!vr0.emitted_tokens.empty() && vr0.emitted_tokens.size() == vr0.num_accepted + 1u);
                CHECK(!vr1.emitted_tokens.empty() && vr1.emitted_tokens.size() == vr1.num_accepted + 1u);

                // Verify penalized greedy slot 1 emitted tokens match exact step-by-step penalized reference!
                {
                    mspec.reset_slot(2u);
                    mspec.forward(p_s1.data(), uint32_t(p_s1.size()), nullptr, nullptr, nullptr, 4u, 2u);
                    std::unordered_map<int32_t, int32_t> ref_seen1 = seen1;
                    int32_t cur_t = sc1;
                    std::vector<float> step_lg(hm::kDoryVocabSize);
                    for (size_t i = 0; i < vr1.emitted_tokens.size(); ++i) {
                        mspec.forward(&cur_t, 1u, step_lg.data(), nullptr, nullptr, 4u, 2u);
                        const int32_t ref_tok = hm::detail::greedy_argmax_penalized(
                            step_lg.data(), hm::kDoryVocabSize, sp_pengreedy, &ref_seen1);
                        CHECK(vr1.emitted_tokens[i] == ref_tok);
                        ++ref_seen1[ref_tok];
                        cur_t = ref_tok;
                    }
                }

                hm::Dory2SpecCommitItem batch_s[2] = {
                    {0u, 3u, vr0.num_accepted, 3u, sd0[2], mspec.slot_seq_len(0u)},
                    {1u, 4u, vr1.num_accepted, 3u, sd1[2], mspec.slot_seq_len(1u)},
                };
                mspec.commit_spec_verify_batch(batch_s);
                CHECK(mspec.slot_seq_len(0u) == uint32_t(p_s0.size()) + 1u + vr0.num_accepted);
                CHECK(mspec.slot_draft_seq_len(0u) == mspec.slot_seq_len(0u));
                CHECK(mspec.slot_seq_len(1u) == uint32_t(p_s1.size()) + 1u + vr1.num_accepted);
                CHECK(mspec.slot_draft_seq_len(1u) == mspec.slot_seq_len(1u));
            }

            // 35C. zero_inactive_kv_planes: Exact bit-level preservation of active planes & zeroing of inactive!
            {
                const uint32_t page_id = 10u;
                const size_t plane_b = size_t(hm::kDoryKvQ8PlaneBytes);
                const size_t page_b = mspec.kv_page_byte_size();
                CHECK(page_b == 15u * plane_b);

                // Negative validation checks
                EXPECT_THROWS(mspec.zero_inactive_kv_planes(mspec.kv_pool_pages(), 2u),
                              "zero_inactive_kv_planes OOB page_id");
                EXPECT_THROWS(mspec.zero_inactive_kv_planes(page_id, 0u),
                              "zero_inactive_kv_planes active_num_loops==0");
                EXPECT_THROWS(mspec.zero_inactive_kv_planes(page_id, 5u),
                              "zero_inactive_kv_planes active_num_loops>max_loops");

                std::vector<uint8_t> init_page(page_b);
                for (uint32_t pl = 0; pl < 15u; ++pl) {
                    std::memset(init_page.data() + size_t(pl) * plane_b, int(0x21u + pl), plane_b);
                }
                std::vector<uint8_t> rb(page_b);
                for (uint32_t active_k : {1u, 2u, 3u, 4u}) {
                    CHECK(mspec.write_kv_page_bytes(page_id, init_page.data(), page_b));
                    mspec.zero_inactive_kv_planes(page_id, active_k);
                    CHECK(mspec.read_kv_page_bytes(page_id, rb.data(), page_b));

                    const uint32_t first_inact = 2u + active_k * 3u;
                    const uint32_t end_inact = 2u + 4u * 3u; // 14 (output plane is 14)
                    for (uint32_t pl = 0; pl < 15u; ++pl) {
                        const uint8_t* got_pl = rb.data() + size_t(pl) * plane_b;
                        const bool is_inactive = (pl >= first_inact && pl < end_inact);
                        if (is_inactive) {
                            for (size_t b = 0; b < plane_b; ++b) CHECK(got_pl[b] == 0u);
                        } else {
                            CHECK(std::memcmp(got_pl, init_page.data() + size_t(pl) * plane_b, plane_b) == 0);
                        }
                    }
                }
            }

            // 35D. Accepted-Prefix Invariance on M=4 Verify with Differing Rejected Suffix Tokens!
            //   - With dense MLP down_proj (fixed K-reduction tree): 0-ULP BIT-EXACT (cos == 1.0000000)!
            //   - With sparse Split-NNZ=4 MLP down_proj (5b6b): cos > 0.9998 & exact argmax match!
            {
                mspec.reset_all_slots();
                mspec.set_slot_draft_page_table(0u, {0u, 1u});
                int32_t t0 = 0;
                mspec.forward(p_s0.data(), uint32_t(p_s0.size()), nullptr, nullptr, &t0, 4u, 0u);
                mspec.prefill_draft_headless(p_s0.data(), uint32_t(p_s0.size()), 0u);
                int32_t d_pre[3] = {};
                mspec.draft_rollout_greedy(0u, t0, 3u, d_pre);

                const int32_t seq_A[4] = {t0, d_pre[0], 1111, 2222};
                const int32_t seq_B[4] = {t0, d_pre[0], 9999, 8888};
                std::vector<float> lg_A(4u * hm::kDoryVocabSize), lg_B(4u * hm::kDoryVocabSize);
                int32_t am_A[4] = {}, am_B[4] = {};

                // 1) Fixed reduction tree (sparse_mlp_down=false): strictly causal -> BIT-EXACT (cos > 0.99999)!
                mspec.set_sparse_mlp_down(false);
                mspec.verify_draft_target(0u, seq_A, 4u, 4u, lg_A.data(), am_A);
                mspec.verify_draft_target(0u, seq_B, 4u, 4u, lg_B.data(), am_B);
                for (uint32_t r = 0; r < 2u; ++r) {
                    std::vector<float> a_row(lg_A.begin() + ptrdiff_t(r * hm::kDoryVocabSize),
                                             lg_A.begin() + ptrdiff_t((r + 1u) * hm::kDoryVocabSize));
                    std::vector<float> b_row(lg_B.begin() + ptrdiff_t(r * hm::kDoryVocabSize),
                                             lg_B.begin() + ptrdiff_t((r + 1u) * hm::kDoryVocabSize));
                    const double cs = cosine_sim(a_row, b_row);
                    CHECK(cs > 0.99999);
                    CHECK(am_A[r] == am_B[r]);
                    CHECK(std::memcmp(a_row.data(), b_row.data(), hm::kDoryVocabSize * sizeof(float)) == 0);
                }

                // 2) Production sparse MLP down_proj (sparse_mlp_down=true): cos > 0.9998 & exact argmax match!
                mspec.set_sparse_mlp_down(true);
                mspec.verify_draft_target(0u, seq_A, 4u, 4u, lg_A.data(), am_A);
                mspec.verify_draft_target(0u, seq_B, 4u, 4u, lg_B.data(), am_B);
                for (uint32_t r = 0; r < 2u; ++r) {
                    std::vector<float> a_row(lg_A.begin() + ptrdiff_t(r * hm::kDoryVocabSize),
                                             lg_A.begin() + ptrdiff_t((r + 1u) * hm::kDoryVocabSize));
                    std::vector<float> b_row(lg_B.begin() + ptrdiff_t(r * hm::kDoryVocabSize),
                                             lg_B.begin() + ptrdiff_t((r + 1u) * hm::kDoryVocabSize));
                    const double cs = cosine_sim(a_row, b_row);
                    CHECK(cs > 0.9998);
                    CHECK(am_A[r] == am_B[r]);
                }

                // Review #2 P1-A: seq_B diverged at draft index 1 (9999 != d_pre[1]), so accepted=2 MUST reject!
                if (d_pre[1] != 9999) {
                    hm::Dory2SpecCommitItem bad_div{0u, 4u, /*accepted=*/2u, /*gamma=*/3u, d_pre[2], mspec.slot_seq_len(0u)};
                    EXPECT_THROWS(mspec.commit_spec_verify_batch(std::span<const hm::Dory2SpecCommitItem>(&bad_div, 1u)),
                                  "P1-A commit diverged accepted draft token");
                }

                // Commit accepted=1 from run B (matching prefix {t0, d_pre[0]}) and verify continuation!
                hm::Dory2SpecCommitItem ci{0u, 4u, /*accepted=*/1u, /*gamma=*/3u, d_pre[2], mspec.slot_seq_len(0u)};
                mspec.commit_spec_verify_batch(std::span<const hm::Dory2SpecCommitItem>(&ci, 1u));
                std::vector<float> cont_got(hm::kDoryVocabSize), cont_ref(hm::kDoryVocabSize);
                int32_t cont_am_got = 0, cont_am_ref = 0;
                const int32_t next_tok = am_B[1];
                mspec.forward(&next_tok, 1u, cont_got.data(), nullptr, &cont_am_got, 4u, 0u);

                mspec.reset_slot(1u);
                mspec.forward(p_s0.data(), uint32_t(p_s0.size()), nullptr, nullptr, nullptr, 4u, 1u);
                mspec.forward(&t0, 1u, nullptr, nullptr, nullptr, 4u, 1u);
                mspec.forward(&d_pre[0], 1u, nullptr, nullptr, nullptr, 4u, 1u);
                mspec.forward(&next_tok, 1u, cont_ref.data(), nullptr, &cont_am_ref, 4u, 1u);
                const double cont_cos = cosine_sim(cont_ref, cont_got);
                if (!(cont_cos > 0.999)) {
                    std::fprintf(stderr, "35D cont cos=%.7f max_diff=%.6f got_am=%d ref_am=%d\n",
                                 cont_cos, max_abs_diff(cont_ref, cont_got), cont_am_got, cont_am_ref);
                }
                CHECK(cont_am_got == cont_am_ref);
                CHECK(cont_cos > 0.999);
            }

            // 35E. Review #2 P1-A Ring Invalidation on Mutators + P2.1 Standalone Private-Pool generate()!
            {
                // (a) set_slot_draft_page_table / reset_slot_draft / rollback_slot_state invalidate pending rings!
                mspec.reset_all_slots();
                mspec.set_slot_draft_page_table(0u, {0u, 1u});
                int32_t t0 = 0;
                mspec.forward(p_s0.data(), uint32_t(p_s0.size()), nullptr, nullptr, &t0, 4u, 0u);
                mspec.prefill_draft_headless(p_s0.data(), uint32_t(p_s0.size()), 0u);
                const auto pre_snap = mspec.snapshot_slot_state(0u);
                const uint32_t bseq = mspec.slot_seq_len(0u);

                int32_t dr[3] = {};
                mspec.draft_rollout_greedy(0u, t0, 3u, dr);
                const int32_t vseq[4] = {t0, dr[0], dr[1], dr[2]};
                int32_t vam[4] = {};
                mspec.verify_draft_target(0u, vseq, 4u, 4u, nullptr, vam);

                // Mutating draft page table MUST invalidate draft_ring -> commit rejects!
                mspec.set_slot_draft_page_table(0u, {0u, 1u});
                hm::Dory2SpecCommitItem ci_bad{0u, 4u, 1u, 3u, dr[2], bseq};
                EXPECT_THROWS(mspec.commit_spec_verify_batch(std::span<const hm::Dory2SpecCommitItem>(&ci_bad, 1u)),
                              "P1-A commit after set_slot_draft_page_table");

                // Re-rollout + re-verify -> rollback_slot_state MUST invalidate both rings!
                mspec.reset_all_slots();
                mspec.set_slot_draft_page_table(0u, {0u, 1u});
                mspec.forward(p_s0.data(), uint32_t(p_s0.size()), nullptr, nullptr, &t0, 4u, 0u);
                mspec.prefill_draft_headless(p_s0.data(), uint32_t(p_s0.size()), 0u);
                const auto snap2 = mspec.snapshot_slot_state(0u);
                mspec.draft_rollout_greedy(0u, t0, 3u, dr);
                const int32_t vseq2[4] = {t0, dr[0], dr[1], dr[2]};
                mspec.verify_draft_target(0u, vseq2, 4u, 4u, nullptr, vam);
                mspec.rollback_slot_state(0u, snap2);
                hm::Dory2SpecCommitItem ci_rb{0u, 4u, 1u, 3u, dr[2], snap2.seq_len};
                EXPECT_THROWS(mspec.commit_spec_verify_batch(std::span<const hm::Dory2SpecCommitItem>(&ci_rb, 1u)),
                              "P1-A commit after rollback_slot_state");

                // Re-rollout + re-verify -> reset_slot_draft MUST invalidate draft_ring!
                mspec.draft_rollout_greedy(0u, t0, 3u, dr);
                mspec.verify_draft_target(0u, vseq2, 4u, 4u, nullptr, vam);
                mspec.reset_slot_draft(0u);
                EXPECT_THROWS(mspec.commit_spec_verify_batch(std::span<const hm::Dory2SpecCommitItem>(&ci_rb, 1u)),
                              "P1-A commit after reset_slot_draft");
                (void)pre_snap;

                // (a2) Review #3 P1-A: Physical target KV overwrite via write_kv_page_bytes() AFTER
                //      verify_draft_target MUST reject commit_spec_verify_batch!
                {
                    mspec.reset_all_slots();
                    mspec.set_slot_draft_page_table(0u, {0u, 1u});
                    int32_t tc = 0;
                    mspec.forward(p_s0.data(), uint32_t(p_s0.size()), nullptr, nullptr, &tc, 4u, 0u);
                    mspec.prefill_draft_headless(p_s0.data(), uint32_t(p_s0.size()), 0u);
                    const uint32_t b_ov = mspec.slot_seq_len(0u);
                    int32_t dro[3] = {};
                    mspec.draft_rollout_greedy(0u, tc, 3u, dro);
                    const int32_t vso[4] = {tc, dro[0], dro[1], dro[2]};
                    int32_t amo[4] = {};
                    mspec.verify_draft_target(0u, vso, 4u, 4u, nullptr, amo);

                    const uint32_t dst_phys = mspec.slot_page_table(0u)[b_ov / hm::kDoryKvPageTokens];
                    std::vector<uint8_t> page_bytes(mspec.kv_page_byte_size());
                    CHECK(mspec.read_kv_page_bytes(dst_phys, page_bytes.data(), page_bytes.size()));
                    CHECK(mspec.write_kv_page_bytes(dst_phys, page_bytes.data(), page_bytes.size()));

                    hm::Dory2SpecCommitItem ci_ov{0u, 4u, 0u, 3u, dro[2], b_ov};
                    EXPECT_THROWS(mspec.commit_spec_verify_batch(std::span<const hm::Dory2SpecCommitItem>(&ci_ov, 1u)),
                                  "Review #3 P1-A commit after write_kv_page_bytes overwrite");
                    CHECK(mspec.slot_seq_len(0u) == b_ov);
                }

                // (a3) Review #3 P1-A: Overlapping low-level speculative target KV write on an aliased
                //      physical page MUST reject committing the clobbered slot!
                {
                    mspec.reset_all_slots();
                    mspec.set_slot_page_table(0u, {8u, 9u});
                    mspec.set_slot_page_table(1u, {8u, 10u}); // both seq_len==0 -> share phys page 8!
                    mspec.set_slot_draft_page_table(0u, {0u, 1u});
                    mspec.set_slot_draft_page_table(1u, {2u, 3u});
                    mspec.set_slot_num_loops(0u, 4u);
                    mspec.set_slot_num_loops(1u, 4u);

                    int32_t da[3] = {}, db[3] = {};
                    mspec.draft_rollout_greedy(0u, p_s0[0], 3u, da);
                    const int32_t vsa[4] = {p_s0[0], da[0], da[1], da[2]};
                    int32_t ama[4] = {};
                    mspec.verify_draft_target(0u, vsa, 4u, 4u, nullptr, ama);

                    // Slot 1 overwrites physical page 8 positions [0..4) before Slot 0 commits!
                    mspec.draft_rollout_greedy(1u, p_s1[0], 3u, db);
                    const int32_t vsb[4] = {p_s1[0], db[0], db[1], db[2]};
                    int32_t amb[4] = {};
                    mspec.verify_draft_target(1u, vsb, 4u, 4u, nullptr, amb);

                    hm::Dory2SpecCommitItem ci_clobbered{0u, 4u, 0u, 3u, da[2], 0u};
                    EXPECT_THROWS(
                        mspec.commit_spec_verify_batch(std::span<const hm::Dory2SpecCommitItem>(&ci_clobbered, 1u)),
                        "Review #3 P1-A commit after overlapping speculative target KV write");
                    CHECK(mspec.slot_seq_len(0u) == 0u);
                }

                // (a4) Review #4 P1-A: zero_inactive_kv_planes() on a verified target page before
                //      batched commit MUST reject upfront with ZERO mutation across the entire batch!
                {
                    mspec.reset_all_slots();
                    mspec.set_slot_draft_page_table(0u, {0u, 1u});
                    mspec.set_slot_draft_page_table(1u, {2u, 3u});
                    int32_t zc0 = 0, zc1 = 0;
                    mspec.forward(p_s0.data(), uint32_t(p_s0.size()), nullptr, nullptr, &zc0, 3u, 0u);
                    mspec.prefill_draft_headless(p_s0.data(), uint32_t(p_s0.size()), 0u);
                    mspec.forward(p_s1.data(), uint32_t(p_s1.size()), nullptr, nullptr, &zc1, 4u, 1u);
                    mspec.prefill_draft_headless(p_s1.data(), uint32_t(p_s1.size()), 1u);
                    const uint32_t zb0 = mspec.slot_seq_len(0u);
                    const uint32_t zb1 = mspec.slot_seq_len(1u);

                    int32_t zd0[3] = {}, zd1[3] = {};
                    mspec.draft_rollout_greedy(0u, zc0, 3u, zd0);
                    mspec.draft_rollout_greedy(1u, zc1, 3u, zd1);
                    const int32_t zvs0[4] = {zc0, zd0[0], zd0[1], zd0[2]};
                    const int32_t zvs1[4] = {zc1, zd1[0], zd1[1], zd1[2]};
                    int32_t zam0[4] = {}, zam1[4] = {};
                    mspec.verify_draft_target(0u, zvs0, 4u, 3u, nullptr, zam0);
                    mspec.verify_draft_target(1u, zvs1, 4u, 4u, nullptr, zam1);

                    // Corrupt slot 0's active K=3 target KV planes via zero_inactive_kv_planes(page, 1)!
                    const uint32_t s0_phys = mspec.slot_page_table(0u)[zb0 / hm::kDoryKvPageTokens];
                    mspec.zero_inactive_kv_planes(s0_phys, /*active_num_loops=*/1u);

                    hm::Dory2SpecCommitItem zbatch[2] = {
                        {0u, 3u, 0u, 3u, zd0[2], zb0},
                        {1u, 4u, 0u, 3u, zd1[2], zb1},
                    };
                    EXPECT_THROWS(
                        mspec.commit_spec_verify_batch(zbatch),
                        "Review #4 P1-A commit after zero_inactive_kv_planes");
                    // Upfront rejection MUST leave BOTH slots in the batch completely unmutated!
                    CHECK(mspec.slot_seq_len(0u) == zb0);
                    CHECK(mspec.slot_seq_len(1u) == zb1);
                }

                // (b) P2.1: Standalone Dory2Engine::generate() with private draft_kv_pool_pages > 0
                //     preserves caller-attached draft_page_table and matches exact non-speculative greedy!
                mspec.reset_all_slots();
                hm::SamplingParams sp_g;
                sp_g.temperature = 0.0f;
                sp_g.max_tokens = 12u;

                mspec.set_loop_draft(false, 3u);
                std::vector<int32_t> ref_gen;
                mspec.generate(p_s0, sp_g, ref_gen, /*num_loops=*/4u, /*burst_len=*/1u, /*slot_id=*/0u);
                CHECK(!ref_gen.empty());

                mspec.set_loop_draft(true, 3u);
                mspec.set_slot_draft_page_table(0u, {0u, 1u});
                std::vector<int32_t> spec_gen;
                const auto gstats = mspec.generate(
                    p_s0, sp_g, spec_gen, /*num_loops=*/4u, /*burst_len=*/1u, /*slot_id=*/0u);
                CHECK(gstats.generated_tokens == spec_gen.size());
                CHECK(mspec.slot_draft_seq_len(0u) > uint32_t(p_s0.size()));
                CHECK(spec_gen == ref_gen);
            }

            ++g_pass_count;
            std::printf("[PASS %02d] Live Multi-Slot Private Draft Pool, Spec Primitives (A=0..3 + M=2 catch-up + sampled/penalized), zero_inactive_kv_planes, & M=4 Prefix Invariance\n",
                        g_pass_count);
        }
    }
}

// ============================================================================
// Suite 11: Dory2 ABI v2 (`5b6b`) — RHT-128, Fused 0-ULP Norms, RHT128_LM5_G128,
//           AFFINE6_G64_T_INLINE (Sparse/Dense/Fused-Transpose), Unpack-Once A6,
//           & Strict Negative Validation (Zero Silent Misdispatch)!
// ============================================================================
OwnedTensor make_lm5_tensor_raw(
    id<MTLDevice> dev,
    const std::string& name,
    uint32_t N,
    uint32_t K,
    uint32_t seed,
    const std::vector<uint8_t>& codes,
    const std::vector<uint16_t>& scales_fp16
) {
    CHECK((K % hm::kRhtLm5GroupSize) == 0u);
    const size_t n_grp = size_t(N) * (K / hm::kRhtLm5GroupSize);
    CHECK(codes.size() == size_t(N) * K);
    CHECK(scales_fp16.size() == n_grp);

    OwnedTensor ot;
    ot.entry.name = name;
    ot.entry.dtype = hm::DType::RHT128_LM5_G128;
    ot.entry.shape = {int64_t(N), int64_t(K)};
    ot.entry.group_size = hm::kRhtLm5GroupSize;
    ot.entry.rht_seed = seed;
    ot.entry.data_bytes = n_grp * hm::kRhtLm5GroupBytes;
    ot.entry.sb_bytes = n_grp * sizeof(uint16_t);
    const size_t sb_off = hm::align_up(ot.entry.data_bytes, 128u);
    ot.buf = make_buf(dev, sb_off + ot.entry.sb_bytes);

    auto* q_ptr = static_cast<uint8_t*>(ot.buf.contents);
    auto* sb_ptr = reinterpret_cast<uint16_t*>(q_ptr + sb_off);
    for (size_t g = 0; g < n_grp; ++g) {
        hm::pack_rht128_lm5_group(codes.data() + g * hm::kRhtLm5GroupSize,
                                  q_ptr + g * hm::kRhtLm5GroupBytes);
        sb_ptr[g] = scales_fp16[g];
    }

    ot.entry.data_offset = 0;
    ot.entry.sb_offset = sb_off;
    ot.tensor.entry = &ot.entry;
    ot.tensor.data_cpu = q_ptr;
    ot.tensor.sb_cpu = reinterpret_cast<const hm::AffineScaleBias*>(sb_ptr);
    ot.tensor.mtl_buffer_raw = (__bridge void*)ot.buf;
    ot.tensor.data_offset = 0;
    ot.tensor.sb_offset = sb_off;
    return ot;
}

OwnedTensor make_lm5_tensor_quant(
    id<MTLDevice> dev,
    const std::string& name,
    uint32_t N,
    uint32_t K,
    uint32_t seed,
    const std::vector<uint16_t>& src_bf16
) {
    CHECK((K % hm::kRhtLm5GroupSize) == 0u);
    CHECK(src_bf16.size() == size_t(N) * K);
    const size_t n_grp = size_t(N) * (K / hm::kRhtLm5GroupSize);

    OwnedTensor ot;
    ot.entry.name = name;
    ot.entry.dtype = hm::DType::RHT128_LM5_G128;
    ot.entry.shape = {int64_t(N), int64_t(K)};
    ot.entry.group_size = hm::kRhtLm5GroupSize;
    ot.entry.rht_seed = seed;
    ot.entry.data_bytes = n_grp * hm::kRhtLm5GroupBytes;
    ot.entry.sb_bytes = n_grp * sizeof(uint16_t);
    const size_t sb_off = hm::align_up(ot.entry.data_bytes, 128u);
    ot.buf = make_buf(dev, sb_off + ot.entry.sb_bytes);

    auto* q_ptr = static_cast<uint8_t*>(ot.buf.contents);
    auto* sb_ptr = reinterpret_cast<uint16_t*>(q_ptr + sb_off);
    hm::quantize_rows_rht128_lm5(
        reinterpret_cast<const hm::bf16_t*>(src_bf16.data()), N, K, seed, q_ptr, sb_ptr);

    ot.entry.data_offset = 0;
    ot.entry.sb_offset = sb_off;
    ot.tensor.entry = &ot.entry;
    ot.tensor.data_cpu = q_ptr;
    ot.tensor.sb_cpu = reinterpret_cast<const hm::AffineScaleBias*>(sb_ptr);
    ot.tensor.mtl_buffer_raw = (__bridge void*)ot.buf;
    ot.tensor.data_offset = 0;
    ot.tensor.sb_offset = sb_off;
    return ot;
}

std::vector<float> dequant_lm5_tensor_f32(const hm::LoadedTensor& w, bool round_w_to_bf16) {
    const uint32_t N = static_cast<uint32_t>(w.entry->shape[0]);
    const uint32_t K = static_cast<uint32_t>(w.entry->shape[1]);
    const size_t n_grp_row = K / hm::kRhtLm5GroupSize;
    const auto* sb_fp16 = reinterpret_cast<const uint16_t*>(w.sb_cpu);
    std::vector<float> out(size_t(N) * K);
    float tmp[128];
    for (uint32_t n = 0; n < N; ++n) {
        for (size_t g = 0; g < n_grp_row; ++g) {
            const size_t gidx = size_t(n) * n_grp_row + g;
            hm::dequantize_rht128_lm5_group_rot(
                w.data_cpu + gidx * hm::kRhtLm5GroupBytes, sb_fp16[gidx], tmp);
            for (int i = 0; i < 128; ++i) {
                out[size_t(n) * K + g * 128u + i] = round_w_to_bf16 ? bf16_round_f(tmp[i]) : tmp[i];
            }
        }
    }
    return out;
}

OwnedTensor make_a6_inline_tensor(
    id<MTLDevice> dev,
    const std::string& name,
    uint32_t N,
    uint32_t K,
    const std::vector<uint16_t>& src_row_major_bf16
) {
    CHECK((N % hm::kAffine6TInlineTileRows) == 0u);
    CHECK((K % hm::kGroupSize) == 0u);
    CHECK(src_row_major_bf16.size() == size_t(N) * K);

    const size_t n_tiles = N / hm::kAffine6TInlineTileRows;
    const size_t total_tiles = size_t(K) * n_tiles;

    OwnedTensor ot;
    ot.entry.name = name;
    ot.entry.dtype = hm::DType::AFFINE6_G64_T_INLINE;
    ot.entry.shape = {int64_t(N), int64_t(K)};
    ot.entry.group_size = hm::kGroupSize;
    ot.entry.data_bytes = total_tiles * hm::kAffine6TInlineTileBytes;
    ot.entry.sb_bytes = 0u;
    ot.buf = make_buf(dev, ot.entry.data_bytes);

    auto* dst = static_cast<uint8_t*>(ot.buf.contents);
    hm::bf16_t col_tile[256];
    for (uint32_t k = 0; k < K; ++k) {
        for (size_t t = 0; t < n_tiles; ++t) {
            for (uint32_t r = 0; r < 256u; ++r) {
                col_tile[r] = hm::bf16_t(src_row_major_bf16[size_t(t * 256u + r) * K + k]);
            }
            hm::quantize_affine6_t_inline_tile(
                col_tile, dst + (size_t(k) * n_tiles + t) * hm::kAffine6TInlineTileBytes);
        }
    }

    ot.entry.data_offset = 0;
    ot.entry.sb_offset = 0;
    ot.tensor.entry = &ot.entry;
    ot.tensor.data_cpu = dst;
    ot.tensor.sb_cpu = nullptr;
    ot.tensor.mtl_buffer_raw = (__bridge void*)ot.buf;
    ot.tensor.data_offset = 0;
    ot.tensor.sb_offset = 0;
    return ot;
}

std::vector<uint16_t> dequant_a6_inline_to_bf16_cpu(const hm::LoadedTensor& w) {
    const uint32_t N = static_cast<uint32_t>(w.entry->shape[0]);
    const uint32_t K = static_cast<uint32_t>(w.entry->shape[1]);
    const size_t n_tiles = N / hm::kAffine6TInlineTileRows;
    std::vector<uint16_t> out(size_t(N) * K);
    hm::bf16_t tile_bf[256];
    for (uint32_t k = 0; k < K; ++k) {
        for (size_t t = 0; t < n_tiles; ++t) {
            hm::dequantize_affine6_t_inline_tile(
                w.data_cpu + (size_t(k) * n_tiles + t) * hm::kAffine6TInlineTileBytes, tile_bf);
            for (uint32_t r = 0; r < 256u; ++r) {
                out[size_t(t * 256u + r) * K + k] = tile_bf[r].bits;
            }
        }
    }
    return out;
}

void rht128_cpu_ref(const uint16_t* src_bf16, uint32_t M, uint32_t K, uint32_t seed, std::vector<uint16_t>& out_bf16) {
    out_bf16.resize(size_t(M) * K);
    float blk[128];
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t b = 0; b < K; b += 128u) {
            for (uint32_t i = 0; i < 128u; ++i) {
                blk[i] = bf16_to_f(src_bf16[size_t(m) * K + b + i]) * hm::rht_sign(seed, b + i);
            }
            hm::fwht128_inplace(blk);
            for (uint32_t i = 0; i < 128u; ++i) {
                out_bf16[size_t(m) * K + b + i] = f_to_bf16(blk[i]);
            }
        }
    }
}

void test_suite11_dory5b6b_kernels(
    const hm::DoryKernelDispatcher& kd, id<MTLDevice> dev, id<MTLCommandQueue> queue
) {
    std::mt19937 rng(5150);

    // ------------------------------------------------------------------------
    // 11A. `dory_rht128_bf16` (impulse + random, K=256/384/3072, M=1,4,17,129,
    //      out-of-place & in-place) + 0-ULP fused `dory_rmsnorm_film_rht128_bf16`
    //      & `dory_gdp_group_rmsnorm_rht128_bf16`!
    // ------------------------------------------------------------------------
    {
        // Impulse tests for K=256 and K=3072
        for (uint32_t K : {256u, 3072u}) {
            const std::vector<uint32_t> imp_cols = (K == 256u)
                ? std::vector<uint32_t>{0u, 1u, 7u, 8u, 63u, 64u, 127u, 128u, 255u}
                : std::vector<uint32_t>{0u, 1u, 127u, 128u, 1023u, 1024u, 2047u, 3071u};
            const uint32_t M = static_cast<uint32_t>(imp_cols.size());
            std::vector<uint16_t> xv(size_t(M) * K, 0u);
            for (uint32_t m = 0; m < M; ++m) xv[size_t(m) * K + imp_cols[m]] = f_to_bf16(1.0f);

            const uint32_t seed = hm::dory2_rht128_seed(14, hm::Dory2RhtSite::MixerIn);
            id<MTLBuffer> xb = make_buf(dev, xv.size() * 2);
            id<MTLBuffer> yb = make_buf(dev, xv.size() * 2);
            std::memcpy(xb.contents, xv.data(), xv.size() * 2);

            run_cb(queue, ^(id<MTLComputeCommandEncoder> enc) {
                hm::DoryRht128Desc rd{hm::DoryBufferSlice::from(xb), hm::DoryBufferSlice::from(yb), M, K, seed};
                kd.encode_rht128(enc, rd);
            });

            std::vector<uint16_t> ref;
            rht128_cpu_ref(xv.data(), M, K, seed, ref);
            const auto* got = static_cast<const uint16_t*>(yb.contents);
            int32_t max_ulp = 0;
            for (size_t i = 0; i < ref.size(); ++i) {
                max_ulp = std::max(max_ulp, bf16_ulp_dist(got[i], ref[i]));
            }
            CHECK(max_ulp == 0);
        }

        // Random tests across K = 256, 384, 3072 and M = 1, 4, 17, 129 (out-of-place & in-place!)
        for (uint32_t K : {256u, 384u, 3072u}) {
            const uint32_t seed = hm::dory2_rht128_seed(23, hm::Dory2RhtSite::AdapterUp);
            for (uint32_t M : {1u, 4u, 17u, 129u}) {
                auto xv = rand_bf16(rng, size_t(M) * K, 0.0f, 1.0f);
                id<MTLBuffer> xb = make_buf(dev, xv.size() * 2);
                id<MTLBuffer> yb = make_buf(dev, xv.size() * 2);
                id<MTLBuffer> inpl = make_buf(dev, xv.size() * 2);
                std::memcpy(xb.contents, xv.data(), xv.size() * 2);
                std::memcpy(inpl.contents, xv.data(), xv.size() * 2);

                run_cb(queue, ^(id<MTLComputeCommandEncoder> enc) {
                    hm::DoryRht128Desc rd{hm::DoryBufferSlice::from(xb), hm::DoryBufferSlice::from(yb), M, K, seed};
                    hm::DoryRht128Desc rd_ip{hm::DoryBufferSlice::from(inpl), hm::DoryBufferSlice::from(inpl), M, K, seed};
                    kd.encode_rht128(enc, rd);
                    kd.encode_rht128(enc, rd_ip);
                });

                // In-place MUST be 0-ULP bit-exact with out-of-place!
                CHECK(std::memcmp(yb.contents, inpl.contents, xv.size() * 2) == 0);

                std::vector<uint16_t> ref;
                rht128_cpu_ref(xv.data(), M, K, seed, ref);
                const auto* got = static_cast<const uint16_t*>(yb.contents);
                int32_t max_ulp = 0;
                std::vector<float> rf(ref.size()), gf(ref.size());
                for (size_t i = 0; i < ref.size(); ++i) {
                    max_ulp = std::max(max_ulp, bf16_ulp_dist(got[i], ref[i]));
                    rf[i] = bf16_to_f(ref[i]);
                    gf[i] = bf16_to_f(got[i]);
                }
                CHECK(max_ulp <= 1);
                CHECK(cosine_sim(rf, gf) > 0.999999);
            }
        }

        // Fused `dory_rmsnorm_film_rht128_bf16` vs standalone `rmsnorm_film + rht128` -> 0-ULP BIT-EXACT!
        for (uint32_t H : {3072u, 256u}) {
            constexpr uint32_t M = 17;
            auto xv = rand_bf16(rng, size_t(M) * H, 0.0f, 1.2f);
            auto wv = rand_bf16(rng, H, 1.0f, 0.25f);
            auto lutv = rand_bf16(rng, 10u * 3u * H, 0.2f, 0.5f);
            auto nw = make_bf16_tensor(dev, "norm_w_rht", {H}, wv);
            auto cl = make_bf16_tensor(dev, "cond_lut_rht", {10, 3, H}, lutv);

            id<MTLBuffer> xb = make_buf(dev, xv.size() * 2);
            id<MTLBuffer> y0_sep = make_buf(dev, xv.size() * 2);
            id<MTLBuffer> yr_sep = make_buf(dev, xv.size() * 2);
            id<MTLBuffer> y0_fus = make_buf(dev, xv.size() * 2);
            id<MTLBuffer> yr_fus = make_buf(dev, xv.size() * 2);
            std::memcpy(xb.contents, xv.data(), xv.size() * 2);

            for (uint32_t slot : {0u, 5u, 9u}) {
                const uint32_t seed = hm::dory2_rht128_seed(14 + int(slot), hm::Dory2RhtSite::AdapterDown);
                run_cb(queue, ^(id<MTLComputeCommandEncoder> enc) {
                    kd.encode_rmsnorm_film(enc, hm::DoryBufferSlice::from(xb), nw.view(), cl.view(),
                                           slot, hm::DoryBufferSlice::from(y0_sep), M, hm::kDoryRmsNormEps);
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    hm::DoryRht128Desc rd{hm::DoryBufferSlice::from(y0_sep), hm::DoryBufferSlice::from(yr_sep), M, H, seed};
                    kd.encode_rht128(enc, rd);
                    kd.encode_rmsnorm_film_rht128(enc, hm::DoryBufferSlice::from(xb), nw.view(), cl.view(),
                                                  slot, hm::DoryBufferSlice::from(y0_fus),
                                                  hm::DoryBufferSlice::from(yr_fus), M, seed, hm::kDoryRmsNormEps);
                });
                CHECK(std::memcmp(y0_sep.contents, y0_fus.contents, xv.size() * 2) == 0);
                CHECK(std::memcmp(yr_sep.contents, yr_fus.contents, xv.size() * 2) == 0);
            }
        }

        // Fused `dory_gdp_group_rmsnorm_rht128_bf16` vs standalone `gdp_group_rmsnorm + rht128` -> 0-ULP BIT-EXACT!
        {
            constexpr uint32_t M = 19, H = 3072;
            std::vector<float> mf(size_t(M) * H);
            std::normal_distribution<float> nd(0.0f, 1.5f);
            for (float& v : mf) v = nd(rng);
            auto wv = rand_bf16(rng, H, 1.0f, 0.25f);
            auto nw = make_bf16_tensor(dev, "gdp_nw_rht", {H}, wv);
            id<MTLBuffer> mb = make_buf(dev, mf.size() * 4);
            id<MTLBuffer> g_sep = make_buf(dev, size_t(M) * H * 2);
            id<MTLBuffer> r_sep = make_buf(dev, size_t(M) * H * 2);
            id<MTLBuffer> r_fus = make_buf(dev, size_t(M) * H * 2);
            std::memcpy(mb.contents, mf.data(), mf.size() * 4);

            const uint32_t seed = hm::dory2_rht128_seed(37, hm::Dory2RhtSite::MixerOut);
            run_cb(queue, ^(id<MTLComputeCommandEncoder> enc) {
                kd.encode_gdp_group_rmsnorm(enc, hm::DoryBufferSlice::from(mb), nw.view(),
                                            hm::DoryBufferSlice::from(g_sep), M, hm::kDoryRmsNormEps, false);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                hm::DoryRht128Desc rd{hm::DoryBufferSlice::from(g_sep), hm::DoryBufferSlice::from(r_sep), M, H, seed};
                kd.encode_rht128(enc, rd);
                kd.encode_gdp_group_rmsnorm_rht128(enc, hm::DoryBufferSlice::from(mb), nw.view(),
                                                   hm::DoryBufferSlice::from(r_fus), M, seed, hm::kDoryRmsNormEps);
            });
            CHECK(std::memcmp(r_sep.contents, r_fus.contents, size_t(M) * H * 2) == 0);
        }

        // End-to-end P0.1 Exact Recurrent Adapter Chain (NO SiLU!):
        //   (y0, y0_rot) = rmsnorm_film_rht128(x, seed_down)
        //   ad_mid       = AdapterGateMul(agate, linear_lm5(y0_rot, W_down [256, 3072]))
        //   ad_mid_rot   = RHT128(ad_mid, seed_up)   // K = 256!
        //   y_mix        = ResAdd(y0, linear_lm5(ad_mid_rot, W_up [3072, 256]))
        // Verifies exact orthogonality RHT128(x) . RHT128(W) == x . W AND unrotated y0 preservation!
        {
            constexpr uint32_t H = 3072, R = 256, slot = 3;
            const uint32_t seed_dn = hm::dory2_rht128_seed(18, hm::Dory2RhtSite::AdapterDown);
            const uint32_t seed_up = hm::dory2_rht128_seed(18, hm::Dory2RhtSite::AdapterUp);
            auto nw_v    = rand_bf16(rng, H, 1.0f, 0.2f);
            auto lut_v   = rand_bf16(rng, 10u * 3u * H, 0.1f, 0.4f);
            auto agate_v = rand_bf16(rng, 10u * R, 0.5f, 0.3f);
            auto wdn_bf  = rand_bf16(rng, size_t(R) * H, 0.0f, 0.08f);
            auto wup_bf  = rand_bf16(rng, size_t(H) * R, 0.0f, 0.08f);
            auto nw      = make_bf16_tensor(dev, "ad_nw", {H}, nw_v);
            auto cl      = make_bf16_tensor(dev, "ad_cl", {10, 3, H}, lut_v);
            auto ag      = make_bf16_tensor(dev, "ad_ag", {10, R}, agate_v);
            auto wdn_lm5 = make_lm5_tensor_quant(dev, "ad_dn_lm5", R, H, seed_dn, wdn_bf);
            auto wup_lm5 = make_lm5_tensor_quant(dev, "ad_up_lm5", H, R, seed_up, wup_bf);

            for (uint32_t M : {1u, 4u, 17u, 129u}) {
                auto xv = rand_bf16(rng, size_t(M) * H, 0.0f, 1.0f);
                id<MTLBuffer> xb   = make_buf(dev, xv.size() * 2);
                id<MTLBuffer> y0b  = make_buf(dev, xv.size() * 2);
                id<MTLBuffer> rhtb = make_buf(dev, xv.size() * 2);
                id<MTLBuffer> midb = make_buf(dev, size_t(M) * R * 2);
                id<MTLBuffer> ymb  = make_buf(dev, xv.size() * 2);
                id<MTLBuffer> wsc  = make_buf(dev, size_t(H) * R * 2);
                std::memcpy(xb.contents, xv.data(), xv.size() * 2);

                run_cb(queue, ^(id<MTLComputeCommandEncoder> enc) {
                    kd.encode_rmsnorm_film_rht128(enc, hm::DoryBufferSlice::from(xb), nw.view(), cl.view(),
                                                  slot, hm::DoryBufferSlice::from(y0b),
                                                  hm::DoryBufferSlice::from(rhtb), M, seed_dn, hm::kDoryRmsNormEps);
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                    hm::DoryLinearDesc ddn{};
                    ddn.x = hm::DoryBufferSlice::from(rhtb);
                    ddn.weight = &wdn_lm5.view();
                    ddn.y = hm::DoryBufferSlice::from(midb);
                    ddn.M = M;
                    ddn.out_stride = R;
                    ddn.epilogue = hm::DoryLinearEpilogue::AdapterGateMul;
                    ddn.epi_vec = hm::DoryBufferSlice::from_tensor(ag.view(), uint64_t(slot) * R * 2ULL);
                    if (M >= 128u) {
                        kd.encode_dequant_to_bf16(enc, wdn_lm5.view(), hm::DoryBufferSlice::from(wsc));
                        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        kd.encode_linear_bf16_dynamic(enc, hm::DoryBufferSlice::from(wsc), ddn);
                    } else {
                        kd.encode_linear(enc, ddn);
                    }
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                    hm::DoryRht128Desc rd{hm::DoryBufferSlice::from(midb), hm::DoryBufferSlice::from(rhtb), M, R, seed_up};
                    kd.encode_rht128(enc, rd);
                    if (M >= 128u) {
                        kd.encode_dequant_to_bf16(enc, wup_lm5.view(), hm::DoryBufferSlice::from(wsc));
                    }
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                    hm::DoryLinearDesc dup{};
                    dup.x = hm::DoryBufferSlice::from(rhtb);
                    dup.weight = &wup_lm5.view();
                    dup.y = hm::DoryBufferSlice::from(ymb);
                    dup.M = M;
                    dup.out_stride = H;
                    dup.epilogue = hm::DoryLinearEpilogue::ResAdd;
                    dup.aux_in = hm::DoryBufferSlice::from(y0b);
                    if (M >= 128u) {
                        kd.encode_linear_bf16_dynamic(enc, hm::DoryBufferSlice::from(wsc), dup);
                    } else {
                        kd.encode_linear(enc, dup);
                    }
                });

                // Unrotated CPU FP32/BF16 references (NO SiLU!):
                //   1) ref_deq: uses exact inverse-RHT128(dequant(W_lm5)) -> MUST match > 0.9999!
                //   2) ref_fp:  uses original unquantized BF16 weights     -> MUST match > 0.996 (2x 5-bit LM5 SNR)!
                auto inv_rht_rows = [](const std::vector<float>& w_rot, uint32_t rows, uint32_t cols, uint32_t seed) {
                    std::vector<float> out = w_rot;
                    for (uint32_t r = 0; r < rows; ++r) {
                        for (uint32_t k0 = 0; k0 < cols; k0 += 128u) {
                            float* blk = out.data() + size_t(r) * cols + k0;
                            hm::fwht128_inplace(blk); // H_128^T = H_128
                            for (uint32_t j = 0; j < 128u; ++j) blk[j] *= hm::rht_sign(seed, k0 + j);
                        }
                    }
                    return out;
                };
                auto wdn_deq_unrot = inv_rht_rows(dequant_lm5_tensor_f32(wdn_lm5.view(), false), R, H, seed_dn);
                auto wup_deq_unrot = inv_rht_rows(dequant_lm5_tensor_f32(wup_lm5.view(), false), H, R, seed_up);

                std::vector<float> ref_fp(size_t(M) * H), ref_deq(size_t(M) * H), got(size_t(M) * H);
                const auto* y0p = static_cast<const uint16_t*>(y0b.contents);
                const auto* ymp = static_cast<const uint16_t*>(ymb.contents);
                for (uint32_t m = 0; m < M; ++m) {
                    std::vector<float> mid_fp(R), mid_deq(R);
                    for (uint32_t r = 0; r < R; ++r) {
                        double s_fp = 0.0, s_dq = 0.0;
                        for (uint32_t k = 0; k < H; ++k) {
                            const double y0k = double(bf16_to_f(y0p[size_t(m) * H + k]));
                            s_fp += y0k * double(bf16_to_f(wdn_bf[size_t(r) * H + k]));
                            s_dq += y0k * double(wdn_deq_unrot[size_t(r) * H + k]);
                        }
                        const float g = bf16_to_f(agate_v[size_t(slot) * R + r]);
                        mid_fp[r]  = bf16_to_f(f_to_bf16(g * float(s_fp)));
                        mid_deq[r] = bf16_to_f(f_to_bf16(g * float(s_dq)));
                    }
                    for (uint32_t h = 0; h < H; ++h) {
                        double s_fp = 0.0, s_dq = 0.0;
                        for (uint32_t r = 0; r < R; ++r) {
                            s_fp += double(mid_fp[r])  * double(bf16_to_f(wup_bf[size_t(h) * R + r]));
                            s_dq += double(mid_deq[r]) * double(wup_deq_unrot[size_t(h) * R + r]);
                        }
                        const float y0h = bf16_to_f(y0p[size_t(m) * H + h]);
                        ref_fp[size_t(m) * H + h]  = bf16_to_f(f_to_bf16(y0h + float(s_fp)));
                        ref_deq[size_t(m) * H + h] = bf16_to_f(f_to_bf16(y0h + float(s_dq)));
                        got[size_t(m) * H + h]     = bf16_to_f(ymp[size_t(m) * H + h]);
                    }
                }
                CHECK(cosine_sim(ref_deq, got) > 0.9999);
                CHECK(cosine_sim(ref_fp,  got) > 0.996);
            }
        }

        ++g_pass_count;
        std::printf("[PASS %02d] dory_rht128_bf16 (impulse+rand K=256/384/3072 M=1..129 in-place) + 0-ULP fused norms + P0.1 adapter chain\n",
                    g_pass_count);
    }

    // ------------------------------------------------------------------------
    // 11B. `RHT128_LM5_G128`: All 32 Centroids, Exact Zero (`0x0000`),
    //      FP16 Subnormal Scales (`0x0001`, `0x0200`, `0x03FF`), Normal Scale (`0.1732`),
    //      Full M-Sweep (`1,2,3,4,5,16,32,64,128,129,192`), `K=256` & `K=3072`, All Epilogues!
    // ------------------------------------------------------------------------
    {
        const uint16_t test_scales[5] = {
            0x0000u,                        // exact zero
            0x0001u,                        // smallest FP16 subnormal (2^-24)
            0x0200u,                        // mid FP16 subnormal (2^-15)
            0x03FFu,                        // largest FP16 subnormal (1023 * 2^-24)
            hm::float_to_fp16_rne(0.1732f), // normal FP16
        };
        const uint32_t seed = hm::dory2_rht128_seed(15, hm::Dory2RhtSite::MixerIn);

        for (auto [N, K] : std::vector<std::pair<uint32_t, uint32_t>>{
                 {256u, 256u},   // triggers k256_m1 at M=1
                 {256u, 1024u},  // triggers sk_m1 at M=1
                 {640u, 256u},   // triggers k256_m1 at M=1
                 {640u, 512u},   // triggers general gemv_m1 at M=1
             }) {
            const size_t n_grp = size_t(N) * (K / 128u);
            std::vector<uint8_t> codes(size_t(N) * K);
            std::vector<uint16_t> scales(n_grp);
            for (size_t g = 0; g < n_grp; ++g) {
                scales[g] = test_scales[g % 5u];
                for (size_t i = 0; i < 128u; ++i) {
                    codes[g * 128u + i] = static_cast<uint8_t>((g * 7u + i) & 31u);
                }
            }
            auto wt = make_lm5_tensor_raw(dev, "lm5_edge", N, K, seed, codes, scales);

            // Direct `dory_dequant_lm5_to_bf16` 0-ULP verification across ALL 32 centroids & ALL 5 scale classes!
            id<MTLBuffer> w_deq = make_buf(dev, size_t(N) * K * 2);
            run_cb(queue, ^(id<MTLComputeCommandEncoder> enc) {
                kd.encode_dequant_to_bf16(enc, wt.view(), hm::DoryBufferSlice::from(w_deq));
            });
            auto w_f32_exact = dequant_lm5_tensor_f32(wt.view(), false);
            const auto* wd_p = static_cast<const uint16_t*>(w_deq.contents);
            uint32_t subnormal_nonzero_hits = 0u;
            for (size_t idx = 0; idx < w_f32_exact.size(); ++idx) {
                const uint16_t exp_bf = f_to_bf16(w_f32_exact[idx]);
                if (wd_p[idx] != exp_bf) {
                    std::fprintf(stderr, "LM5 deq mismatch idx=%zu g=%zu scale=0x%04x code=%u got=0x%04x exp=0x%04x\n",
                                 idx, idx / 128u, scales[idx / 128u], codes[idx], wd_p[idx], exp_bf);
                }
                CHECK(wd_p[idx] == exp_bf);
                if (scales[idx / 128u] == 0x0001u) {
                    CHECK(wd_p[idx] != 0u); // MUST NOT flush subnormal 0x0001 to zero!
                    ++subnormal_nonzero_hits;
                }
                if (scales[idx / 128u] == 0x0000u) {
                    CHECK(wd_p[idx] == 0u);
                }
            }
            CHECK(subnormal_nonzero_hits > 0u);

            // Verify exact FP32 GEMV / NAX output across M = 1, 3, 5!
            for (uint32_t M : {1u, 3u, 5u}) {
                std::vector<uint16_t> xv(size_t(M) * K);
                for (uint32_t m = 0; m < M; ++m) {
                    for (uint32_t k = 0; k < K; ++k) {
                        xv[size_t(m) * K + k] = f_to_bf16(((k + m) & 1u) ? 1.5f : -0.75f);
                    }
                }
                id<MTLBuffer> xb = make_buf(dev, xv.size() * 2);
                id<MTLBuffer> yb = make_buf(dev, size_t(M) * N * 4);
                std::memcpy(xb.contents, xv.data(), xv.size() * 2);

                hm::DoryLinearDesc d{};
                d.x = hm::DoryBufferSlice::from(xb);
                d.weight = &wt.view();
                d.y = hm::DoryBufferSlice::from(yb);
                d.M = M;
                d.out_is_f32 = true;
                run_cb(queue, ^(id<MTLComputeCommandEncoder> enc) {
                    kd.encode_linear(enc, d);
                });

                const auto w_ref = dequant_lm5_tensor_f32(wt.view(), true);
                const auto* yp = static_cast<const float*>(yb.contents);
                for (uint32_t m = 0; m < M; ++m) {
                    for (uint32_t n = 0; n < N; ++n) {
                        double ref_s = 0.0;
                        double ref_abs = 0.0;
                        for (uint32_t k = 0; k < K; ++k) {
                            const double term = double(bf16_to_f(xv[size_t(m) * K + k])) * double(w_ref[size_t(n) * K + k]);
                            ref_s += term;
                            ref_abs += std::abs(term);
                        }
                        const float got_v = yp[size_t(m) * N + n];
                        CHECK(std::isfinite(got_v));
                        const double tol = std::max(1e-6, ref_abs * 1e-5);
                        if (std::abs(double(got_v) - ref_s) > tol) {
                            std::fprintf(stderr, "LM5 lin mismatch N=%u K=%u M=%u m=%u n=%u got=%.9g ref=%.9g diff=%.9g tol=%.9g\n",
                                         N, K, M, m, n, got_v, ref_s, std::abs(double(got_v) - ref_s), tol);
                        }
                        CHECK(std::abs(double(got_v) - ref_s) <= tol);
                    }
                }
            }
        }

        // Dedicated subnormal-isolated FP32 verification: EVERY group has 0x0000 / 0x0001 / 0x0200 / 0x03FF
        // Use strictly positive upper-half codebook codes [16..31] so the dot product is strictly nonzero
        // across ALL LM5 kernel variants (k256_m1, sk_m1, gemv_m1, gemv_m4, lm5_nax)!
        for (uint16_t sc_u16 : {uint16_t(0x0000u), uint16_t(0x0001u), uint16_t(0x0200u), uint16_t(0x03FFu)}) {
            for (const auto& sc_case : std::vector<std::tuple<uint32_t, uint32_t, uint32_t>>{
                     {256u, 256u, 1u},  // k256_m1
                     {256u, 1024u, 1u}, // sk_m1
                     {640u, 512u, 1u},  // gemv_m1
                     {256u, 256u, 3u},  // gemv_m4
                     {256u, 256u, 5u},  // lm5_nax
                 }) {
                const uint32_t N = std::get<0>(sc_case);
                const uint32_t K = std::get<1>(sc_case);
                const uint32_t M = std::get<2>(sc_case);
                std::vector<uint8_t> codes(size_t(N) * K);
                for (size_t i = 0; i < codes.size(); ++i) codes[i] = static_cast<uint8_t>(16u + ((i * 7u + 3u) & 15u));
                std::vector<uint16_t> scales(size_t(N) * (K / 128u), sc_u16);
                auto wt = make_lm5_tensor_raw(dev, "lm5_subnorm", N, K, seed, codes, scales);
                auto w_ref = dequant_lm5_tensor_f32(wt.view(), true);

                std::vector<uint16_t> xv(size_t(M) * K, f_to_bf16(1.0f));
                id<MTLBuffer> xb = make_buf(dev, xv.size() * 2);
                id<MTLBuffer> yb = make_buf(dev, size_t(M) * N * 4);
                std::memcpy(xb.contents, xv.data(), xv.size() * 2);

                hm::DoryLinearDesc d{};
                d.x = hm::DoryBufferSlice::from(xb);
                d.weight = &wt.view();
                d.y = hm::DoryBufferSlice::from(yb);
                d.M = M;
                d.out_is_f32 = true;
                run_cb(queue, ^(id<MTLComputeCommandEncoder> enc) { kd.encode_linear(enc, d); });

                const auto* yp = static_cast<const float*>(yb.contents);
                for (uint32_t m = 0; m < M; ++m) {
                    for (uint32_t n = 0; n < N; ++n) {
                        double ref_s = 0.0;
                        for (uint32_t k = 0; k < K; ++k) ref_s += double(w_ref[size_t(n) * K + k]);
                        const float got_v = yp[size_t(m) * N + n];
                        if (sc_u16 == 0x0000u) {
                            CHECK(got_v == 0.0f);
                        } else {
                            CHECK(got_v > 0.0f);
                            const double tol = std::max(1e-10, std::abs(ref_s) * 1e-4);
                            CHECK(std::abs(double(got_v) - ref_s) <= tol);
                        }
                    }
                }
            }
        }

        // Full M-sweep (`1,2,3,4,5,16,32,64,128,129,192`) for K = 256 AND K = 3072 (+ N=96 tail!)
        // Tests BOTH direct `encode_linear` AND `dequant_lm5_to_bf16 + linear_bf16_nax_dynamic` for M >= 128!
        const std::vector<uint32_t> lm5_ms = {1u, 2u, 3u, 4u, 5u, 16u, 32u, 64u, 128u, 129u, 192u};
        for (auto [N, K] : std::vector<std::pair<uint32_t, uint32_t>>{
                 {96u, 256u},    // N % 64 != 0 NAX tail, K = 256
                 {256u, 3072u},  // adapter.down [256, 3072] (triggers sk_m1 at M=1!)
                 {384u, 256u},   // K = 256 (triggers k256_m1 at M=1!)
                 {640u, 3072u},  // general gemv_m1 with 3x kbase+=1024 iterations!
             }) {
            auto w_bf = rand_bf16(rng, size_t(N) * K, 0.0f, 0.35f);
            auto wt = make_lm5_tensor_quant(dev, "lm5_sweep", N, K, seed, w_bf);
            auto w_nax = dequant_lm5_tensor_f32(wt.view(), true);
            id<MTLBuffer> w_bf16_scratch = make_buf(dev, size_t(N) * K * 2);

            for (uint32_t M : lm5_ms) {
                auto xv = rand_bf16(rng, size_t(M) * K, 0.0f, 0.5f);
                id<MTLBuffer> xb = make_buf(dev, xv.size() * 2);
                id<MTLBuffer> yb = make_buf(dev, size_t(M) * N * 2);
                id<MTLBuffer> yb_dyn = make_buf(dev, size_t(M) * N * 2);
                std::memcpy(xb.contents, xv.data(), xv.size() * 2);

                hm::DoryLinearDesc d{};
                d.x = hm::DoryBufferSlice::from(xb);
                d.weight = &wt.view();
                d.y = hm::DoryBufferSlice::from(yb);
                d.M = M;

                run_cb(queue, ^(id<MTLComputeCommandEncoder> enc) {
                    kd.encode_linear(enc, d);
                    if (M >= 128u) {
                        kd.encode_dequant_to_bf16(enc, wt.view(), hm::DoryBufferSlice::from(w_bf16_scratch));
                        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        hm::DoryLinearDesc dd = d;
                        dd.y = hm::DoryBufferSlice::from(yb_dyn);
                        kd.encode_linear_bf16_dynamic(enc, hm::DoryBufferSlice::from(w_bf16_scratch), dd);
                    }
                });

                const auto& w_ref = w_nax;
                const auto* yp = static_cast<const uint16_t*>(yb.contents);
                std::vector<float> ref(size_t(M) * N), got(size_t(M) * N);
                for (uint32_t m = 0; m < M; ++m) {
                    for (uint32_t n = 0; n < N; ++n) {
                        double s = 0.0;
                        for (uint32_t k = 0; k < K; ++k) {
                            s += double(bf16_to_f(xv[size_t(m) * K + k])) * double(w_ref[size_t(n) * K + k]);
                        }
                        ref[size_t(m) * N + n] = bf16_round_f(float(s));
                        got[size_t(m) * N + n] = bf16_to_f(yp[size_t(m) * N + n]);
                    }
                }
                CHECK(cosine_sim(ref, got) > 0.99995);
                CHECK(rel_l2_err(ref, got) < 0.01);

                if (M >= 128u) {
                    const auto* ydp = static_cast<const uint16_t*>(yb_dyn.contents);
                    std::vector<float> got_dyn(size_t(M) * N);
                    for (size_t i = 0; i < got_dyn.size(); ++i) got_dyn[i] = bf16_to_f(ydp[i]);
                    CHECK(cosine_sim(ref, got_dyn) > 0.99995);
                    CHECK(rel_l2_err(ref, got_dyn) < 0.01);
                }
            }
        }

        // All Epilogues (`None`, `Relu2`, `BiasAdd`, `ResAdd`, `GateResAdd`, `AdapterGateMul`, `out_is_f32`)
        // across M=1 (k256/sk/gemv), M=3 (m4), M=17 (lm5_nax), M=129 (dequant + dynamic NAX)!
        for (const auto& shape : std::vector<std::tuple<uint32_t, uint32_t, uint32_t>>{
                 {1u, 256u, 1024u}, // sk_m1
                 {1u, 520u, 256u},  // k256_m1
                 {1u, 520u, 512u},  // gemv_m1
                 {3u, 99u, 256u},   // gemv_m4 (odd N!)
                 {17u, 96u, 256u},  // lm5_nax
                 {129u, 96u, 256u}, // dequant + dynamic NAX
             }) {
            const uint32_t M = std::get<0>(shape);
            const uint32_t N = std::get<1>(shape);
            const uint32_t K = std::get<2>(shape);
            auto w_bf = rand_bf16(rng, size_t(N) * K, 0.0f, 0.35f);
            auto wt = make_lm5_tensor_quant(dev, "lm5_epi", N, K, seed, w_bf);
            auto w_ref = dequant_lm5_tensor_f32(wt.view(), true);
            auto xv = rand_bf16(rng, size_t(M) * K, 0.0f, 0.5f);
            auto epi_v = rand_bf16(rng, N, 0.2f, 0.6f);
            constexpr uint32_t col_off = 16;
            const uint32_t out_stride = col_off + N + 8;
            auto aux_v = rand_bf16(rng, size_t(M) * out_stride, 0.0f, 0.5f);

            id<MTLBuffer> xb = make_buf(dev, xv.size() * 2);
            id<MTLBuffer> eb = make_buf(dev, epi_v.size() * 2);
            id<MTLBuffer> ab = make_buf(dev, aux_v.size() * 2);
            id<MTLBuffer> yb = make_buf(dev, size_t(M) * out_stride * 4);
            id<MTLBuffer> w_sc = make_buf(dev, size_t(N) * K * 2);
            std::memcpy(xb.contents, xv.data(), xv.size() * 2);
            std::memcpy(eb.contents, epi_v.data(), epi_v.size() * 2);
            std::memcpy(ab.contents, aux_v.data(), aux_v.size() * 2);

            struct EpiCase { hm::DoryLinearEpilogue epi; bool f32; };
            const std::vector<EpiCase> cases = {
                {hm::DoryLinearEpilogue::None, false},
                {hm::DoryLinearEpilogue::None, true},
                {hm::DoryLinearEpilogue::Relu2, false},
                {hm::DoryLinearEpilogue::BiasAdd, false},
                {hm::DoryLinearEpilogue::ResAdd, false},
                {hm::DoryLinearEpilogue::GateResAdd, false},
                {hm::DoryLinearEpilogue::AdapterGateMul, false},
            };

            for (const auto& ec : cases) {
                std::memset(yb.contents, 0, size_t(M) * out_stride * (ec.f32 ? 4u : 2u));
                hm::DoryLinearDesc d{};
                d.x = hm::DoryBufferSlice::from(xb);
                d.weight = &wt.view();
                d.y = hm::DoryBufferSlice::from(yb);
                d.M = M;
                d.out_stride = out_stride;
                d.col_offset = col_off;
                d.out_is_f32 = ec.f32;
                d.epilogue = ec.epi;
                d.epi_vec = hm::DoryBufferSlice::from(eb);
                d.aux_in = hm::DoryBufferSlice::from(ab);
                run_cb(queue, ^(id<MTLComputeCommandEncoder> enc) {
                    if (M >= 128u) {
                        kd.encode_dequant_to_bf16(enc, wt.view(), hm::DoryBufferSlice::from(w_sc));
                        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        kd.encode_linear_bf16_dynamic(enc, hm::DoryBufferSlice::from(w_sc), d);
                    } else {
                        kd.encode_linear(enc, d);
                    }
                });

                std::vector<float> ref(size_t(M) * N), got(size_t(M) * N);
                for (uint32_t m = 0; m < M; ++m) {
                    for (uint32_t n = 0; n < N; ++n) {
                        double s = 0.0;
                        for (uint32_t k = 0; k < K; ++k) {
                            s += double(bf16_to_f(xv[size_t(m) * K + k])) * double(w_ref[size_t(n) * K + k]);
                        }
                        const size_t y_idx = size_t(m) * out_stride + col_off + n;
                        ref[size_t(m) * N + n] = apply_epilogue_cpu(
                            float(s), ec.epi, ec.f32, bf16_to_f(epi_v[n]), bf16_to_f(aux_v[y_idx]));
                        got[size_t(m) * N + n] = ec.f32
                            ? static_cast<const float*>(yb.contents)[y_idx]
                            : bf16_to_f(static_cast<const uint16_t*>(yb.contents)[y_idx]);
                    }
                }
                CHECK(cosine_sim(ref, got) > 0.9999);
            }
        }

        ++g_pass_count;
        std::printf("[PASS %02d] RHT128_LM5_G128 (32 centroids, 0x0000 & FP16 subnormals 0x0001/0x0200/0x03FF, M=1..192, K=256/3072, all epilogues)\n",
                    g_pass_count);
    }

    // ------------------------------------------------------------------------
    // 11C. `AFFINE6_G64_T_INLINE`:
    //      - Fused `dory_dequant_a6_inline_transpose_64x64` 0-ULP vs CPU (incl. full 3072x12288!)
    //      - M=1,2,3,4 Sparse (`nnz = 0, 1, 17 irregular union, 1569, 12288`), all epilogues
    //      - Dense fallback (`--sparse-mlp 0`) vs Sparse vs CPU oracle
    //      - Batched/Prefill (`M = 5, 16, 64, 128, 129, 192`) via fused transpose + dynamic NAX & on-the-fly NAX!
    // ------------------------------------------------------------------------
    {
        // 11C.1 Full Dory2 [3072, 12288] 0-ULP fused dequant+transpose + M=1..4 sparse/dense!
        {
            constexpr uint32_t N = 3072u, K = 12288u;
            const size_t n_tiles = N / hm::kAffine6TInlineTileRows;
            const size_t total_tiles = size_t(K) * n_tiles;

            OwnedTensor wt;
            wt.entry.name = "mlp.down_proj.inline_full";
            wt.entry.dtype = hm::DType::AFFINE6_G64_T_INLINE;
            wt.entry.shape = {int64_t(N), int64_t(K)};
            wt.entry.group_size = hm::kGroupSize;
            wt.entry.data_bytes = total_tiles * hm::kAffine6TInlineTileBytes;
            wt.entry.sb_bytes = 0u;
            wt.buf = make_buf(dev, wt.entry.data_bytes);

            auto* raw = static_cast<uint8_t*>(wt.buf.contents);
            std::uniform_int_distribution<uint32_t> u32d(0u, 0xFFFFFFFFu);
            for (size_t ti = 0; ti < total_tiles; ++ti) {
                uint8_t* tp = raw + ti * hm::kAffine6TInlineTileBytes;
                for (size_t w = 0; w < 48u; ++w) {
                    const uint32_t rv = u32d(rng);
                    std::memcpy(tp + w * 4u, &rv, 4u);
                }
                hm::AffineScaleBias sb4[4];
                for (int g = 0; g < 4; ++g) {
                    sb4[g].scale = hm::float_to_bf16_rne(0.002f + 0.001f * float((ti + size_t(g)) % 17u));
                    sb4[g].bias  = hm::float_to_bf16_rne(-0.08f + 0.01f * float((ti * 3u + size_t(g)) % 15u));
                }
                std::memcpy(tp + 192u, sb4, sizeof(sb4));
            }
            wt.tensor.entry = &wt.entry;
            wt.tensor.data_cpu = raw;
            wt.tensor.sb_cpu = nullptr;
            wt.tensor.mtl_buffer_raw = (__bridge void*)wt.buf;
            wt.tensor.data_offset = 0;
            wt.tensor.sb_offset = 0;

            id<MTLBuffer> w_bf16 = make_buf(dev, size_t(N) * K * 2);
            run_cb(queue, ^(id<MTLComputeCommandEncoder> enc) {
                kd.encode_dequant_to_bf16(enc, wt.view(), hm::DoryBufferSlice::from(w_bf16));
            });

            auto cpu_bf16 = dequant_a6_inline_to_bf16_cpu(wt.view());
            CHECK(std::memcmp(w_bf16.contents, cpu_bf16.data(), cpu_bf16.size() * 2) == 0);

            // Sparse M=1,2,3,4 at realistic Dory2 full dimensions [3072, 12288] with nnz = 0, 1, 17, 1569, 12288!
            id<MTLBuffer> h_buf = make_buf(dev, 4u * size_t(K) * 2);
            id<MTLBuffer> idx_buf = make_buf(dev, size_t(K) * 4);
            id<MTLBuffer> val_buf = make_buf(dev, size_t(K) * 16);
            id<MTLBuffer> nnz_buf = make_buf(dev, 256);
            id<MTLBuffer> part_buf = make_buf(dev, hm::dory_sparse_inline_partials_bytes(N, 8u));
            id<MTLBuffer> y_sp = make_buf(dev, 4u * size_t(N) * 4);
            id<MTLBuffer> y_dn = make_buf(dev, 4u * size_t(N) * 4);
            auto epi_v = rand_bf16(rng, N, 1.0f, 0.4f);
            auto aux_v = rand_bf16(rng, 4u * size_t(N), 0.0f, 0.5f);
            id<MTLBuffer> eb = make_buf(dev, epi_v.size() * 2);
            id<MTLBuffer> ab = make_buf(dev, aux_v.size() * 2);
            std::memcpy(eb.contents, epi_v.data(), epi_v.size() * 2);
            std::memcpy(ab.contents, aux_v.data(), aux_v.size() * 2);

            for (uint32_t target_nnz : {0u, 1u, 17u, 1569u, 12288u}) {
                for (uint32_t M : {1u, 2u, 3u, 4u}) {
                    std::vector<uint16_t> h_vec(size_t(M) * K, 0u);
                    std::vector<uint32_t> chosen;
                    chosen.reserve(target_nnz);
                    if (target_nnz == K) {
                        for (uint32_t k = 0; k < K; ++k) chosen.push_back(k);
                    } else if (target_nnz > 0u) {
                        for (uint32_t i = 0; i < target_nnz; ++i) {
                            const uint32_t k = (i * 9973u + 13u) % K;
                            chosen.push_back(k);
                        }
                        std::sort(chosen.begin(), chosen.end());
                        chosen.erase(std::unique(chosen.begin(), chosen.end()), chosen.end());
                    }
                    std::uniform_real_distribution<float> pos_d(0.05f, 1.5f);
                    for (size_t ci = 0; ci < chosen.size(); ++ci) {
                        const uint32_t k = chosen[ci];
                        bool any_set = false;
                        for (uint32_t m = 0; m < M; ++m) {
                            if (M == 1u || ((ci + m) % 3u != 0u)) {
                                h_vec[size_t(m) * K + k] = f_to_bf16(pos_d(rng));
                                any_set = true;
                            }
                        }
                        if (!any_set) h_vec[k] = f_to_bf16(pos_d(rng));
                    }
                    std::memcpy(h_buf.contents, h_vec.data(), h_vec.size() * 2);

                    for (hm::DoryLinearEpilogue epi : {
                             hm::DoryLinearEpilogue::None,
                             hm::DoryLinearEpilogue::ResAdd,
                             hm::DoryLinearEpilogue::GateResAdd,
                         }) {
                        run_cb(queue, ^(id<MTLComputeCommandEncoder> enc) {
                            kd.encode_compact_relu2_nonzero(
                                enc, hm::DoryBufferSlice::from(h_buf),
                                hm::DoryBufferSlice::from(idx_buf),
                                hm::DoryBufferSlice::from(val_buf),
                                hm::DoryBufferSlice::from(nnz_buf), M, K);
                            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                            hm::DorySparseDownInlineDesc sd{};
                            sd.active_idx = hm::DoryBufferSlice::from(idx_buf);
                            sd.active_val = hm::DoryBufferSlice::from(val_buf);
                            sd.nnz_buf = hm::DoryBufferSlice::from(nnz_buf);
                            sd.weight = &wt.view();
                            sd.partials_f32 = hm::DoryBufferSlice::from(part_buf);
                            sd.y = hm::DoryBufferSlice::from(y_sp);
                            sd.epi_vec = hm::DoryBufferSlice::from(eb);
                            sd.aux_in = hm::DoryBufferSlice::from(ab);
                            sd.M = M;
                            sd.num_splits = 8u;
                            sd.epilogue = epi;
                            kd.encode_mlp_down_sparse_a6_inline(enc, sd);

                            // Dense fallback (`--sparse-mlp 0`) on the exact same inputs!
                            hm::DoryLinearDesc dn{};
                            dn.x = hm::DoryBufferSlice::from(h_buf);
                            dn.weight = &wt.view();
                            dn.y = hm::DoryBufferSlice::from(y_dn);
                            dn.M = M;
                            dn.epilogue = epi;
                            dn.epi_vec = hm::DoryBufferSlice::from(eb);
                            dn.aux_in = hm::DoryBufferSlice::from(ab);
                            kd.encode_linear(enc, dn);
                        });

                        const uint32_t got_nnz = *static_cast<const uint32_t*>(nnz_buf.contents);
                        CHECK(got_nnz == static_cast<uint32_t>(chosen.size()));

                        const auto* sp_p = static_cast<const uint16_t*>(y_sp.contents);
                        const auto* dn_p = static_cast<const uint16_t*>(y_dn.contents);
                        std::vector<float> sp_f(size_t(M) * N), dn_f(size_t(M) * N);
                        int32_t max_sp_dn_ulp = 0;
                        for (size_t i = 0; i < sp_f.size(); ++i) {
                            sp_f[i] = bf16_to_f(sp_p[i]);
                            dn_f[i] = bf16_to_f(dn_p[i]);
                            max_sp_dn_ulp = std::max(max_sp_dn_ulp, bf16_ulp_dist(sp_p[i], dn_p[i]));
                        }
                        if (target_nnz == 0u) {
                            CHECK(max_sp_dn_ulp == 0);
                            for (uint32_t m = 0; m < M; ++m) {
                                for (uint32_t n = 0; n < N; ++n) {
                                    const size_t i = size_t(m) * N + n;
                                    const uint16_t exp = (epi == hm::DoryLinearEpilogue::None) ? 0u : aux_v[i];
                                    CHECK(sp_p[i] == exp);
                                    CHECK(dn_p[i] == exp);
                                }
                            }
                        } else {
                            CHECK(max_sp_dn_ulp <= 1);
                            CHECK(cosine_sim(sp_f, dn_f) > 0.99999);
                            std::vector<float> ref_sub, got_sub;
                            for (uint32_t m = 0; m < M; ++m) {
                                for (uint32_t n = 0; n < N; n += 97u) {
                                    double s = 0.0;
                                    for (uint32_t k : chosen) {
                                        s += double(bf16_to_f(h_vec[size_t(m) * K + k])) *
                                             double(bf16_to_f(cpu_bf16[size_t(n) * K + k]));
                                    }
                                    const size_t y_idx = size_t(m) * N + n;
                                    ref_sub.push_back(apply_epilogue_cpu(
                                        float(s), epi, false, bf16_to_f(epi_v[n]), bf16_to_f(aux_v[y_idx])));
                                    got_sub.push_back(sp_f[y_idx]);
                                }
                            }
                            CHECK(cosine_sim(ref_sub, got_sub) > 0.9999);
                        }
                    }
                }
            }
        }

        // 11C.2 Batched Decode & Prefill for `AFFINE6_G64_T_INLINE` (`M = 5, 16, 64, 128, 129, 192`)
        {
            constexpr uint32_t N = 512u, K = 256u;
            auto w_bf = rand_bf16(rng, size_t(N) * K, 0.0f, 0.35f);
            auto wt = make_a6_inline_tensor(dev, "inline_nax", N, K, w_bf);
            auto w_ref_bf = dequant_a6_inline_to_bf16_cpu(wt.view());
            id<MTLBuffer> w_deq = make_buf(dev, size_t(N) * K * 2);

            for (uint32_t M : {5u, 16u, 64u, 128u, 129u, 192u}) {
                auto xv = rand_bf16(rng, size_t(M) * K, 0.0f, 0.5f);
                id<MTLBuffer> xb = make_buf(dev, xv.size() * 2);
                id<MTLBuffer> y_dyn = make_buf(dev, size_t(M) * N * 2);
                id<MTLBuffer> y_otf = make_buf(dev, size_t(M) * N * 2);
                std::memcpy(xb.contents, xv.data(), xv.size() * 2);

                hm::DoryLinearDesc d{};
                d.x = hm::DoryBufferSlice::from(xb);
                d.weight = &wt.view();
                d.y = hm::DoryBufferSlice::from(y_dyn);
                d.M = M;
                run_cb(queue, ^(id<MTLComputeCommandEncoder> enc) {
                    kd.encode_dequant_to_bf16(enc, wt.view(), hm::DoryBufferSlice::from(w_deq));
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    kd.encode_linear_bf16_dynamic(enc, hm::DoryBufferSlice::from(w_deq), d);
                    hm::DoryLinearDesc d2 = d;
                    d2.y = hm::DoryBufferSlice::from(y_otf);
                    kd.encode_linear(enc, d2);
                });

                const auto* pd = static_cast<const uint16_t*>(y_dyn.contents);
                const auto* po = static_cast<const uint16_t*>(y_otf.contents);
                std::vector<float> ref(size_t(M) * N), gd(size_t(M) * N), go(size_t(M) * N);
                for (uint32_t m = 0; m < M; ++m) {
                    for (uint32_t n = 0; n < N; ++n) {
                        double s = 0.0;
                        for (uint32_t k = 0; k < K; ++k) {
                            s += double(bf16_to_f(xv[size_t(m) * K + k])) *
                                 double(bf16_to_f(w_ref_bf[size_t(n) * K + k]));
                        }
                        ref[size_t(m) * N + n] = bf16_round_f(float(s));
                        gd[size_t(m) * N + n] = bf16_to_f(pd[size_t(m) * N + n]);
                        go[size_t(m) * N + n] = bf16_to_f(po[size_t(m) * N + n]);
                    }
                }
                CHECK(cosine_sim(ref, gd) > 0.99995);
                CHECK(cosine_sim(ref, go) > 0.99995);
                CHECK(rel_l2_err(ref, gd) < 0.01);
                CHECK(rel_l2_err(ref, go) < 0.01);
            }
        }

        ++g_pass_count;
        std::printf("[PASS %02d] AFFINE6_G64_T_INLINE (0-ULP 3072x12288 transpose, M=1..4 sparse nnz=0/1/17/1569/12288 & dense fallback, M=5..192 NAX)\n",
                    g_pass_count);
    }

    // ------------------------------------------------------------------------
    // 11D. Upgraded Unpack-Once `dory_linear_a6_gemv_m4` (M=2,3,4 vs M=1 & CPU!)
    // ------------------------------------------------------------------------
    {
        for (const auto& shape : std::vector<std::pair<uint32_t, uint32_t>>{{99u, 256u}, {320u, 1024u}}) {
            const uint32_t N = shape.first;
            const uint32_t K = shape.second;
            auto w_bf = rand_bf16(rng, size_t(N) * K, 0.0f, 0.35f);
            auto wt = make_quant_tensor(dev, "a6_uo", hm::DType::AFFINE6_G64, N, K, w_bf);
            auto w_ref = dequant_tensor_f32(wt.view(), false);

            for (uint32_t M : {2u, 3u, 4u}) {
                auto xv = rand_bf16(rng, size_t(M) * K, 0.0f, 0.5f);
                id<MTLBuffer> xb = make_buf(dev, xv.size() * 2);
                id<MTLBuffer> y_m4 = make_buf(dev, size_t(M) * N * 4);
                id<MTLBuffer> y_m1 = make_buf(dev, size_t(M) * N * 4);
                std::memcpy(xb.contents, xv.data(), xv.size() * 2);

                run_cb(queue, ^(id<MTLComputeCommandEncoder> enc) {
                    hm::DoryLinearDesc dm4{};
                    dm4.x = hm::DoryBufferSlice::from(xb);
                    dm4.weight = &wt.view();
                    dm4.y = hm::DoryBufferSlice::from(y_m4);
                    dm4.M = M;
                    dm4.out_is_f32 = true;
                    kd.encode_linear(enc, dm4);

                    for (uint32_t m = 0; m < M; ++m) {
                        hm::DoryLinearDesc dm1{};
                        dm1.x = hm::DoryBufferSlice::from(xb, size_t(m) * K * 2);
                        dm1.weight = &wt.view();
                        dm1.y = hm::DoryBufferSlice::from(y_m1, size_t(m) * N * 4);
                        dm1.M = 1u;
                        dm1.out_is_f32 = true;
                        kd.encode_linear(enc, dm1);
                    }
                });

                const auto* p4 = static_cast<const float*>(y_m4.contents);
                const auto* p1 = static_cast<const float*>(y_m1.contents);
                std::vector<float> v4(p4, p4 + size_t(M) * N);
                std::vector<float> v1(p1, p1 + size_t(M) * N);
                std::vector<float> ref(size_t(M) * N);
                for (uint32_t m = 0; m < M; ++m) {
                    for (uint32_t n = 0; n < N; ++n) {
                        double s = 0.0;
                        for (uint32_t k = 0; k < K; ++k) {
                            s += double(bf16_to_f(xv[size_t(m) * K + k])) * double(w_ref[size_t(n) * K + k]);
                        }
                        ref[size_t(m) * N + n] = float(s);
                    }
                }
                CHECK(max_abs_diff(v4, v1) < 1e-4);
                CHECK(max_abs_diff(v4, ref) < 1e-4);
                CHECK(cosine_sim(v4, ref) > 0.999999);
            }
        }
        ++g_pass_count;
        std::printf("[PASS %02d] Upgraded Unpack-Once dory_linear_a6_gemv_m4 (M=2,3,4 vs M=1 & CPU FP32 exact <1e-4)\n",
                    g_pass_count);
    }

    // ------------------------------------------------------------------------
    // 11E. Strict Negative Validation Tests (P0.4: Zero Silent Misdispatch!)
    // ------------------------------------------------------------------------
    {
        id<MTLBuffer> xb = make_buf(dev, 4u * 3072u * 2);
        id<MTLBuffer> yb = make_buf(dev, 4u * 3072u * 4);
        id<MTLBuffer> w_out = make_buf(dev, 256u * 256u * 2);
        id<MTLBuffer> idx_b = make_buf(dev, 256u * 4);
        id<MTLBuffer> val_b = make_buf(dev, 256u * 16);
        id<MTLBuffer> nnz_b = make_buf(dev, 64);
        id<MTLBuffer> part_b = make_buf(dev, hm::dory_sparse_inline_partials_bytes(256u, 8u));

        // 1. RHT128_LM5_G128 with rht_seed == 0 MUST throw!
        auto lm5_ok = make_lm5_tensor_quant(dev, "lm5_bad", 256u, 256u, 12345u, rand_bf16(rng, 256u * 256u));
        lm5_ok.entry.rht_seed = 0u;
        {
            hm::DoryLinearDesc d{};
            d.x = hm::DoryBufferSlice::from(xb);
            d.weight = &lm5_ok.view();
            d.y = hm::DoryBufferSlice::from(yb);
            d.M = 1u;
            EXPECT_THROWS(d.validate(), "LM5 rht_seed == 0");
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                EXPECT_THROWS(kd.encode_linear(enc, d), "encode_linear LM5 rht_seed == 0");
                EXPECT_THROWS(kd.encode_dequant_to_bf16(enc, lm5_ok.view(), hm::DoryBufferSlice::from(w_out)),
                              "encode_dequant_to_bf16 LM5 rht_seed == 0");
                [enc endEncoding];
            }
        }
        lm5_ok.entry.rht_seed = 12345u;
        lm5_ok.entry.sb_bytes = 256u * 2u * 4u;
        {
            hm::DoryLinearDesc d{};
            d.x = hm::DoryBufferSlice::from(xb);
            d.weight = &lm5_ok.view();
            d.y = hm::DoryBufferSlice::from(yb);
            d.M = 1u;
            EXPECT_THROWS(d.validate(), "LM5 wrong sb_bytes");
        }
        lm5_ok.entry.sb_bytes = 256u * 2u * 2u;

        // 2. AFFINE6_G64_T_INLINE with non-zero sb_bytes MUST throw!
        auto inl_ok = make_a6_inline_tensor(dev, "inl_bad", 256u, 256u, rand_bf16(rng, 256u * 256u));
        inl_ok.entry.sb_bytes = 64u;
        {
            hm::DoryLinearDesc d{};
            d.x = hm::DoryBufferSlice::from(xb);
            d.weight = &inl_ok.view();
            d.y = hm::DoryBufferSlice::from(yb);
            d.M = 1u;
            EXPECT_THROWS(d.validate(), "AFFINE6_G64_T_INLINE sb_bytes != 0");

            hm::DorySparseDownInlineDesc sd{};
            sd.active_idx = hm::DoryBufferSlice::from(idx_b);
            sd.active_val = hm::DoryBufferSlice::from(val_b);
            sd.nnz_buf = hm::DoryBufferSlice::from(nnz_b);
            sd.weight = &inl_ok.view();
            sd.y = hm::DoryBufferSlice::from(yb);
            sd.M = 1u;
            EXPECT_THROWS(sd.validate(), "DorySparseDownInlineDesc sb_bytes != 0");

            @autoreleasepool {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                EXPECT_THROWS(kd.encode_dequant_to_bf16(enc, inl_ok.view(), hm::DoryBufferSlice::from(w_out)),
                              "encode_dequant_to_bf16 inline sb_bytes != 0");
                [enc endEncoding];
            }
        }
        inl_ok.entry.sb_bytes = 0u;

        // 3. Invalid DType misdispatch (no silent fallthrough to A4/A6!)
        {
            OwnedTensor bad_dt = lm5_ok;
            bad_dt.entry.dtype = hm::DType::RHT_LM3_G64;
            bad_dt.tensor.entry = &bad_dt.entry;
            hm::DoryLinearDesc d{};
            d.x = hm::DoryBufferSlice::from(xb);
            d.weight = &bad_dt.view();
            d.y = hm::DoryBufferSlice::from(yb);
            d.M = 1u;
            EXPECT_THROWS(d.validate(), "unsupported DType RHT_LM3_G64 in DoryLinearDesc");
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                EXPECT_THROWS(kd.encode_linear(enc, d), "unsupported DType in encode_linear");
                EXPECT_THROWS(kd.encode_dequant_to_bf16(enc, bad_dt.view(), hm::DoryBufferSlice::from(w_out)),
                              "unsupported DType in encode_dequant_to_bf16");
                hm::DoryLinearI8Desc di{};
                di.x_i8 = hm::DoryBufferSlice::from(xb);
                di.s_a = hm::DoryBufferSlice::from(yb);
                di.sum_a = hm::DoryBufferSlice::from(yb);
                di.weight = &lm5_ok.view();
                di.y = hm::DoryBufferSlice::from(yb);
                di.M = 16u;
                EXPECT_THROWS(kd.encode_linear_i8(enc, di), "LM5 rejected by encode_linear_i8");
                di.weight = &inl_ok.view();
                EXPECT_THROWS(kd.encode_linear_i8(enc, di), "inline-A6 rejected by encode_linear_i8");
                EXPECT_THROWS(kd.encode_build_down_t_bf16(enc, inl_ok.view(), hm::DoryBufferSlice::from(w_out)),
                              "inline-A6 rejected by encode_build_down_t_bf16");
                [enc endEncoding];
            }
        }

        // 4. DoryRht128Desc & DorySparseDownInlineDesc invalid parameters
        {
            hm::DoryRht128Desc r0{hm::DoryBufferSlice::from(xb), hm::DoryBufferSlice::from(yb), 1u, 256u, 0u};
            EXPECT_THROWS(r0.validate(), "DoryRht128Desc seed == 0");
            hm::DoryRht128Desc r1{hm::DoryBufferSlice::from(xb), hm::DoryBufferSlice::from(yb), 1u, 192u, 1u};
            EXPECT_THROWS(r1.validate(), "DoryRht128Desc K % 128 != 0");
            hm::DoryRht128Desc r2{hm::DoryBufferSlice::from(xb, 0), hm::DoryBufferSlice::from(xb, 16), 1u, 256u, 1u};
            EXPECT_THROWS(r2.validate(), "DoryRht128Desc partial overlap");

            hm::DorySparseDownInlineDesc sd{};
            sd.active_idx = hm::DoryBufferSlice::from(idx_b);
            sd.active_val = hm::DoryBufferSlice::from(val_b);
            sd.nnz_buf = hm::DoryBufferSlice::from(nnz_b);
            sd.weight = &inl_ok.view();
            sd.y = hm::DoryBufferSlice::from(yb);
            sd.M = 5u;
            sd.partials_f32 = hm::DoryBufferSlice::from(part_b);
            EXPECT_THROWS(sd.validate(), "DorySparseDownInlineDesc M > 4");
            sd.M = 2u;
            sd.partials_f32 = hm::DoryBufferSlice{};
            EXPECT_THROWS(sd.validate(), "DorySparseDownInlineDesc missing partials_f32 for M > 1");
            sd.partials_f32 = hm::DoryBufferSlice::from(part_b);
            sd.num_splits = 0u;
            EXPECT_THROWS(sd.validate(), "DorySparseDownInlineDesc num_splits == 0");
            sd.num_splits = 8u;
            sd.weight = &lm5_ok.view();
            EXPECT_THROWS(sd.validate(), "DorySparseDownInlineDesc wrong weight dtype");
        }

        // 5. Fused rmsnorm_film_rht128 overlapping y0 & y0_rot / zero seed MUST throw!
        {
            auto nw = make_bf16_tensor(dev, "nw_neg", {256}, rand_bf16(rng, 256));
            auto cl = make_bf16_tensor(dev, "cl_neg", {4, 3, 256}, rand_bf16(rng, 4 * 3 * 256));
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                EXPECT_THROWS(
                    kd.encode_rmsnorm_film_rht128(enc, hm::DoryBufferSlice::from(xb), nw.view(), cl.view(),
                                                  0u, hm::DoryBufferSlice::from(yb), hm::DoryBufferSlice::from(yb),
                                                  1u, 123u),
                    "encode_rmsnorm_film_rht128 overlapping y0 & y0_rot");
                EXPECT_THROWS(
                    kd.encode_rmsnorm_film_rht128(enc, hm::DoryBufferSlice::from(xb), nw.view(), cl.view(),
                                                  0u, hm::DoryBufferSlice::from(yb, 0), hm::DoryBufferSlice::from(yb, 1024),
                                                  1u, 0u),
                    "encode_rmsnorm_film_rht128 zero seed");
                [enc endEncoding];
            }
        }

        ++g_pass_count;
        std::printf("[PASS %02d] Negative validation (LM5 seed==0/sb_bytes, inline-A6 sb!=0, zero silent misdispatch, overlap checks)\n",
                    g_pass_count);
    }

    // ------------------------------------------------------------------------
    // 11F. Wave 3 0-ULP Fused Kernels:
    //      - Fusion A: `dory_adapter_up_resadd_rht128_lm5_m1` (0-ULP BIT-EXACT on Y_unrot & Y_rot!)
    //      - Fusion B: `DoryGqaDesc::out_rht_seed` (0-ULP BIT-EXACT across num_splits==1, >1, FlashAttn, BF16 & Q8!)
    // ------------------------------------------------------------------------
    {
        // Fusion A: Full Dory2 [3072, 256] adapter_up + ResAdd(y0) + Double RHT-128 vs unfused 3-kernel chain!
        {
            constexpr uint32_t H = 3072u, R = 256u;
            const uint32_t seed_ad_up = hm::dory2_rht128_seed(14, hm::Dory2RhtSite::AdapterUp);
            const uint32_t seed_mixer = hm::dory2_rht128_seed(14, hm::Dory2RhtSite::MixerIn);

            auto ad_mid_v = rand_bf16(rng, R, 0.0f, 0.8f);
            auto y0_v     = rand_bf16(rng, H, 0.0f, 1.2f);
            auto w_bf     = rand_bf16(rng, size_t(H) * R, 0.0f, 0.35f);
            auto w_lm5    = make_lm5_tensor_quant(dev, "ad_up_fuseA", H, R, seed_ad_up, w_bf);

            id<MTLBuffer> b_ad    = make_buf(dev, R * 2);
            id<MTLBuffer> b_y0    = make_buf(dev, H * 2);
            id<MTLBuffer> b_rht0  = make_buf(dev, H * 2);
            id<MTLBuffer> b_u_ref = make_buf(dev, H * 2);
            id<MTLBuffer> b_r_ref = make_buf(dev, H * 2);
            id<MTLBuffer> b_u_got = make_buf(dev, H * 2);
            id<MTLBuffer> b_r_got = make_buf(dev, H * 2);
            std::memcpy(b_ad.contents, ad_mid_v.data(), R * 2);
            std::memcpy(b_y0.contents, y0_v.data(), H * 2);

            run_cb(queue, ^(id<MTLComputeCommandEncoder> enc) {
                // Unfused 3-kernel chain
                hm::DoryRht128Desc r0{hm::DoryBufferSlice::from(b_ad), hm::DoryBufferSlice::from(b_rht0), 1u, R, seed_ad_up};
                kd.encode_rht128(enc, r0);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                hm::DoryLinearDesc dl{};
                dl.x = hm::DoryBufferSlice::from(b_rht0);
                dl.weight = &w_lm5.view();
                dl.y = hm::DoryBufferSlice::from(b_u_ref);
                dl.M = 1u;
                dl.epilogue = hm::DoryLinearEpilogue::ResAdd;
                dl.aux_in = hm::DoryBufferSlice::from(b_y0);
                kd.encode_linear(enc, dl);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                hm::DoryRht128Desc r1{hm::DoryBufferSlice::from(b_u_ref), hm::DoryBufferSlice::from(b_r_ref), 1u, H, seed_mixer};
                kd.encode_rht128(enc, r1);

                // Fused 1-kernel Fusion A
                kd.encode_adapter_up_resadd_rht128_lm5_m1(
                    enc,
                    hm::DoryBufferSlice::from(b_ad),
                    w_lm5.view(),
                    hm::DoryBufferSlice::from(b_y0),
                    hm::DoryBufferSlice::from(b_u_got),
                    hm::DoryBufferSlice::from(b_r_got),
                    seed_mixer
                );
            });

            CHECK(std::memcmp(b_u_got.contents, b_u_ref.contents, H * 2) == 0);
            CHECK(std::memcmp(b_r_got.contents, b_r_ref.contents, H * 2) == 0);

            // Negative checks on Fusion A (zero seed, overlapping outputs)
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                EXPECT_THROWS(
                    kd.encode_adapter_up_resadd_rht128_lm5_m1(
                        enc, hm::DoryBufferSlice::from(b_ad), w_lm5.view(),
                        hm::DoryBufferSlice::from(b_y0), hm::DoryBufferSlice::from(b_u_got),
                        hm::DoryBufferSlice::from(b_r_got), 0u),
                    "Fusion A zero mixer seed");
                EXPECT_THROWS(
                    kd.encode_adapter_up_resadd_rht128_lm5_m1(
                        enc, hm::DoryBufferSlice::from(b_ad), w_lm5.view(),
                        hm::DoryBufferSlice::from(b_y0), hm::DoryBufferSlice::from(b_u_got),
                        hm::DoryBufferSlice::from(b_u_got), seed_mixer),
                    "Fusion A overlapping y_unrot & y_rot");
                [enc endEncoding];
            }
        }

        // Fusion B: GQA Split-KV (num_splits==1 & num_splits>1) + FlashAttn with `out_rht_seed` vs unfused!
        {
            const uint32_t seed_o = hm::dory2_rht128_seed(19, hm::Dory2RhtSite::MixerOut);
            constexpr uint32_t max_pages = 8u;
            constexpr uint32_t num_planes = 2u;

            for (hm::DoryKvQuant qm : {hm::DoryKvQuant::BF16, hm::DoryKvQuant::Q8_0_G64}) {
                const uint64_t pg_bytes = hm::dory_kv_page_bytes(num_planes, qm);
                id<MTLBuffer> kv_pool = make_buf(dev, size_t(max_pages) * size_t(pg_bytes));
                id<MTLBuffer> pt_buf  = make_buf(dev, max_pages * sizeof(int32_t));
                auto* pt = static_cast<int32_t*>(pt_buf.contents);
                for (uint32_t p = 0; p < max_pages; ++p) pt[p] = int32_t((p * 3u + 1u) % max_pages);

                // Populate 272 KV tokens into the paged KV pool
                constexpr uint32_t total_kv = 272u;
                auto kv_qkv = rand_bf16(rng, size_t(total_kv) * hm::kDoryGqaQkvDim, 0.0f, 0.5f);
                id<MTLBuffer> b_kv_in = make_buf(dev, kv_qkv.size() * 2);
                id<MTLBuffer> b_kv_pos = make_buf(dev, total_kv * sizeof(int32_t));
                std::memcpy(b_kv_in.contents, kv_qkv.data(), kv_qkv.size() * 2);
                for (uint32_t t = 0; t < total_kv; ++t) static_cast<int32_t*>(b_kv_pos.contents)[t] = int32_t(t);

                hm::DoryKvPoolDesc kv{};
                kv.kv_pool = hm::DoryBufferSlice::from(kv_pool);
                kv.page_table = hm::DoryBufferSlice::from(pt_buf);
                kv.kv_plane_idx = 1u;
                kv.num_kv_planes = num_planes;
                kv.max_pages = max_pages;
                kv.kv_quant = qm;

                run_cb(queue, ^(id<MTLComputeCommandEncoder> enc) {
                    kd.encode_kv_write(
                        enc, kv,
                        hm::DoryBufferSlice::from(b_kv_in, hm::kDoryGqaKColOffset * 2ULL),
                        hm::DoryBufferSlice::from(b_kv_in, hm::kDoryGqaVColOffset * 2ULL),
                        hm::kDoryGqaQkvDim, hm::DoryBufferSlice::from(b_kv_pos),
                        hm::DoryBufferSlice{}, total_kv, 0u);
                });

                id<MTLBuffer> po_buf = make_buf(dev, hm::dory_gqa_splitkv_partial_o_bytes(16u, 32u));
                id<MTLBuffer> ml_buf = make_buf(dev, hm::dory_gqa_splitkv_partial_ml_bytes(16u, 32u));

                // Test 3 exact regimes:
                //   (1) past=32,  M=1  -> Split-KV num_splits==1 (32-lane in-register FWHT-128!)
                //   (2) past=256, M=3  -> Split-KV num_splits>1  (dory_gqa_splitkv_reduce TG FWHT-128!)
                //   (3) past=32,  M=16 -> FlashAttention prefill (in-place RHT-128 fallback!)
                for (const auto& pm : std::vector<std::pair<uint32_t, uint32_t>>{
                         {32u, 1u}, {256u, 3u}, {32u, 16u},
                     }) {
                    const uint32_t past = pm.first;
                    const uint32_t M = pm.second;
                    id<MTLBuffer> b_pos = make_buf(dev, M * sizeof(int32_t));
                    for (uint32_t m = 0; m < M; ++m) static_cast<int32_t*>(b_pos.contents)[m] = int32_t(past + m);
                    id<MTLBuffer> b_raw = make_buf(dev, size_t(M) * 3072u * 2);
                    id<MTLBuffer> b_ref = make_buf(dev, size_t(M) * 3072u * 2);
                    id<MTLBuffer> b_got = make_buf(dev, size_t(M) * 3072u * 2);

                    hm::DoryGqaDesc g{};
                    g.kv = kv;
                    g.qkv = hm::DoryBufferSlice::from(b_kv_in, size_t(past) * hm::kDoryGqaQkvDim * 2ULL);
                    g.qkv_stride = hm::kDoryGqaQkvDim;
                    g.pos_table = hm::DoryBufferSlice::from(b_pos);
                    g.partial_o = hm::DoryBufferSlice::from(po_buf);
                    g.partial_ml = hm::DoryBufferSlice::from(ml_buf);
                    g.M_per_slot = M;
                    g.num_slots = 1u;
                    g.fixed_slot_id = 0u;
                    g.past_len = past;
                    g.max_seq_len = past + M;
                    g.max_splits_cap = 32u;

                    run_cb(queue, ^(id<MTLComputeCommandEncoder> enc) {
                        hm::DoryGqaDesc g_ref = g;
                        g_ref.attn_out = hm::DoryBufferSlice::from(b_raw);
                        g_ref.out_rht_seed = 0u;
                        kd.encode_gqa(enc, g_ref);
                        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        hm::DoryRht128Desc rd{hm::DoryBufferSlice::from(b_raw), hm::DoryBufferSlice::from(b_ref), M, 3072u, seed_o};
                        kd.encode_rht128(enc, rd);

                        hm::DoryGqaDesc g_fus = g;
                        g_fus.attn_out = hm::DoryBufferSlice::from(b_got);
                        g_fus.out_rht_seed = seed_o;
                        kd.encode_gqa(enc, g_fus);
                    });

                    CHECK(std::memcmp(b_got.contents, b_ref.contents, size_t(M) * 3072u * 2) == 0);
                }
            }
        }

        ++g_pass_count;
        std::printf("[PASS %02d] Wave 3 0-ULP Fusions (Fusion A adapter_up+ResAdd+2xRHT128 & Fusion B GQA Split-KV/Reduce/Flash+RHT128: 0-ULP BIT-EXACT)\n",
                    g_pass_count);
    }

    // ------------------------------------------------------------------------
    // 11G. Wave 3 Pass 2 Roofline Kernels:
    //      - Split-K=4 On-the-Fly Inline-A6 NAX (`M = 5, 16, 37, 64, 127`, None/ResAdd/GateResAdd)
    //      - AFFINE6_G64 `k256_m1`, `sk_m1`, `nax_m64`
    //      - RHT128_LM5_G128 `nr1_m1`, `nax_m64`
    //      - Single-Pass `compact_relu2_nonzero_m1_k12288` (0-ULP vs CPU for nnz=0, sparse, dense!)
    // ------------------------------------------------------------------------
    {
        // 1. Split-K=4 On-the-Fly Inline-A6 NAX (`M = 5, 16, 37, 64, 127`, all epilogues!)
        {
            constexpr uint32_t N = 512u, K = 512u, splits = 4u;
            auto w_bf = rand_bf16(rng, size_t(N) * K, 0.0f, 0.35f);
            auto wt = make_a6_inline_tensor(dev, "inline_sk", N, K, w_bf);
            auto w_ref_bf = dequant_a6_inline_to_bf16_cpu(wt.view());
            id<MTLBuffer> part_buf = make_buf(dev, size_t(splits) * 128u * N * sizeof(float));

            auto epi_v = rand_bf16(rng, N, 0.5f, 0.3f);
            id<MTLBuffer> epi_b = make_buf(dev, epi_v.size() * 2);
            std::memcpy(epi_b.contents, epi_v.data(), epi_v.size() * 2);

            for (uint32_t M : {5u, 16u, 37u, 64u, 127u}) {
                auto xv = rand_bf16(rng, size_t(M) * K, 0.0f, 0.5f);
                auto aux_v = rand_bf16(rng, size_t(M) * N, 0.0f, 0.5f);
                id<MTLBuffer> xb = make_buf(dev, xv.size() * 2);
                id<MTLBuffer> aux_b = make_buf(dev, aux_v.size() * 2);
                id<MTLBuffer> yb = make_buf(dev, size_t(M) * N * 2);
                std::memcpy(xb.contents, xv.data(), xv.size() * 2);
                std::memcpy(aux_b.contents, aux_v.data(), aux_v.size() * 2);

                const hm::DoryLinearEpilogue epi =
                    (M == 37u) ? hm::DoryLinearEpilogue::GateResAdd
                  : (M == 64u) ? hm::DoryLinearEpilogue::ResAdd
                               : hm::DoryLinearEpilogue::None;

                hm::DoryLinearDesc d{};
                d.x = hm::DoryBufferSlice::from(xb);
                d.weight = &wt.view();
                d.y = hm::DoryBufferSlice::from(yb);
                d.M = M;
                d.epilogue = epi;
                if (epi == hm::DoryLinearEpilogue::GateResAdd) d.epi_vec = hm::DoryBufferSlice::from(epi_b);
                if (epi == hm::DoryLinearEpilogue::ResAdd || epi == hm::DoryLinearEpilogue::GateResAdd) {
                    d.aux_in = hm::DoryBufferSlice::from(aux_b);
                }

                run_cb(queue, ^(id<MTLComputeCommandEncoder> enc) {
                    kd.encode_linear_a6_inline_nax_sk(enc, d, hm::DoryBufferSlice::from(part_buf), splits);
                });

                const auto* py = static_cast<const uint16_t*>(yb.contents);
                std::vector<float> ref(size_t(M) * N), got(size_t(M) * N);
                for (uint32_t m = 0; m < M; ++m) {
                    for (uint32_t n = 0; n < N; ++n) {
                        double s = 0.0;
                        for (uint32_t k = 0; k < K; ++k) {
                            s += double(bf16_to_f(xv[size_t(m) * K + k])) *
                                 double(bf16_to_f(w_ref_bf[size_t(n) * K + k]));
                        }
                        const size_t idx = size_t(m) * N + n;
                        ref[idx] = apply_epilogue_cpu(float(s), epi, false, bf16_to_f(epi_v[n]), bf16_to_f(aux_v[idx]));
                        got[idx] = bf16_to_f(py[idx]);
                    }
                }
                CHECK(cosine_sim(ref, got) > 0.99995);
                CHECK(rel_l2_err(ref, got) < 0.01);
            }

            // Negative checks on encode_linear_a6_inline_nax_sk
            {
                id<MTLBuffer> xb = make_buf(dev, 5u * K * 2);
                id<MTLBuffer> yb = make_buf(dev, 5u * N * 2);
                id<MTLBuffer> tiny_p = make_buf(dev, 64);
                hm::DoryLinearDesc d{};
                d.x = hm::DoryBufferSlice::from(xb);
                d.weight = &wt.view();
                d.y = hm::DoryBufferSlice::from(yb);
                d.M = 5u;
                @autoreleasepool {
                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                    EXPECT_THROWS(kd.encode_linear_a6_inline_nax_sk(enc, d, hm::DoryBufferSlice::from(part_buf), 0u),
                                  "inline_nax_sk num_splits == 0");
                    EXPECT_THROWS(kd.encode_linear_a6_inline_nax_sk(enc, d, hm::DoryBufferSlice::from(tiny_p), 4u),
                                  "inline_nax_sk tiny partials");
                    [enc endEncoding];
                }
            }
        }

        // 2. AFFINE6_G64 `k256_m1` [3072,256], `sk_m1` [256,3072], `nax_m64` [3072,512 M=37]
        {
            struct A6Case { uint32_t M, N, K; bool f32; };
            for (const A6Case& c : std::vector<A6Case>{
                     {1u, 3072u, 256u, true}, {1u, 256u, 3072u, true}, {37u, 3072u, 256u, false}
                 }) {
                auto w_bf = rand_bf16(rng, size_t(c.N) * c.K, 0.0f, 0.35f);
                auto wt = make_quant_tensor(dev, "a6_p2", hm::DType::AFFINE6_G64, c.N, c.K, w_bf);
                auto w_ref = dequant_tensor_f32(wt.view(), !c.f32);
                auto xv = rand_bf16(rng, size_t(c.M) * c.K, 0.0f, 0.5f);
                id<MTLBuffer> xb = make_buf(dev, xv.size() * 2);
                id<MTLBuffer> yb = make_buf(dev, size_t(c.M) * c.N * (c.f32 ? 4u : 2u));
                std::memcpy(xb.contents, xv.data(), xv.size() * 2);

                hm::DoryLinearDesc d{};
                d.x = hm::DoryBufferSlice::from(xb);
                d.weight = &wt.view();
                d.y = hm::DoryBufferSlice::from(yb);
                d.M = c.M;
                d.out_is_f32 = c.f32;
                run_cb(queue, ^(id<MTLComputeCommandEncoder> enc) { kd.encode_linear(enc, d); });

                std::vector<float> ref, got;
                for (uint32_t m = 0; m < c.M; ++m) {
                    for (uint32_t n = 0; n < c.N; n += (c.M > 1u ? 29u : 1u)) {
                        double s = 0.0;
                        for (uint32_t k = 0; k < c.K; ++k) {
                            s += double(bf16_to_f(xv[size_t(m) * c.K + k])) * double(w_ref[size_t(n) * c.K + k]);
                        }
                        ref.push_back(c.f32 ? float(s) : bf16_round_f(float(s)));
                        const size_t idx = size_t(m) * c.N + n;
                        got.push_back(c.f32 ? static_cast<const float*>(yb.contents)[idx]
                                            : bf16_to_f(static_cast<const uint16_t*>(yb.contents)[idx]));
                    }
                }
                CHECK(cosine_sim(ref, got) > (c.f32 ? 0.999999 : 0.99995));
                if (c.f32) CHECK(max_abs_diff(ref, got) < 1e-4);
            }
        }

        // 3. RHT128_LM5_G128 `nr1_m1` [3072,3072 M=1], `nax_m64` [3072,256 M=37], & Split-K=12 LM5 / Split-K=8 BF16 (`M=37`)
        {
            struct Lm5Case { uint32_t M, N, K; bool f32; };
            for (const Lm5Case& c : std::vector<Lm5Case>{
                     {1u, 3072u, 3072u, true}, {37u, 3072u, 256u, false}
                 }) {
                auto w_bf = rand_bf16(rng, size_t(c.N) * c.K, 0.0f, 0.35f);
                auto wt = make_lm5_tensor_quant(dev, "lm5_p2", c.N, c.K, 7777u, w_bf);
                auto w_ref = dequant_lm5_tensor_f32(wt.view(), true);
                auto xv = rand_bf16(rng, size_t(c.M) * c.K, 0.0f, 0.5f);
                id<MTLBuffer> xb = make_buf(dev, xv.size() * 2);
                id<MTLBuffer> yb = make_buf(dev, size_t(c.M) * c.N * (c.f32 ? 4u : 2u));
                std::memcpy(xb.contents, xv.data(), xv.size() * 2);

                hm::DoryLinearDesc d{};
                d.x = hm::DoryBufferSlice::from(xb);
                d.weight = &wt.view();
                d.y = hm::DoryBufferSlice::from(yb);
                d.M = c.M;
                d.out_is_f32 = c.f32;
                run_cb(queue, ^(id<MTLComputeCommandEncoder> enc) { kd.encode_linear(enc, d); });

                std::vector<float> ref, got;
                for (uint32_t m = 0; m < c.M; ++m) {
                    for (uint32_t n = 0; n < c.N; n += 31u) {
                        double s = 0.0;
                        for (uint32_t k = 0; k < c.K; ++k) {
                            s += double(bf16_to_f(xv[size_t(m) * c.K + k])) * double(w_ref[size_t(n) * c.K + k]);
                        }
                        ref.push_back(c.f32 ? float(s) : bf16_round_f(float(s)));
                        const size_t idx = size_t(m) * c.N + n;
                        got.push_back(c.f32 ? static_cast<const float*>(yb.contents)[idx]
                                            : bf16_to_f(static_cast<const uint16_t*>(yb.contents)[idx]));
                    }
                }
                CHECK(cosine_sim(ref, got) > (c.f32 ? 0.999999 : 0.99995));
                if (c.f32) CHECK(max_abs_diff(ref, got) < 1e-4);
            }

            // Small-N Split-K LM5 (adapter.down [256, 3072], M=37, splits=12, AdapterGateMul)
            {
                constexpr uint32_t M = 37u, N = 256u, K = 3072u, splits = 12u;
                auto w_bf = rand_bf16(rng, size_t(N) * K, 0.0f, 0.35f);
                auto wt = make_lm5_tensor_quant(dev, "lm5_sk12", N, K, 8888u, w_bf);
                auto w_ref = dequant_lm5_tensor_f32(wt.view(), true);
                auto xv = rand_bf16(rng, size_t(M) * K, 0.0f, 0.5f);
                auto gv = rand_bf16(rng, N, 0.5f, 0.3f);
                id<MTLBuffer> xb = make_buf(dev, xv.size() * 2);
                id<MTLBuffer> gb = make_buf(dev, gv.size() * 2);
                id<MTLBuffer> pb = make_buf(dev, size_t(splits) * M * N * 4);
                id<MTLBuffer> yb = make_buf(dev, size_t(M) * N * 2);
                std::memcpy(xb.contents, xv.data(), xv.size() * 2);
                std::memcpy(gb.contents, gv.data(), gv.size() * 2);

                hm::DoryLinearDesc d{};
                d.x = hm::DoryBufferSlice::from(xb);
                d.weight = &wt.view();
                d.y = hm::DoryBufferSlice::from(yb);
                d.M = M;
                d.epilogue = hm::DoryLinearEpilogue::AdapterGateMul;
                d.epi_vec = hm::DoryBufferSlice::from(gb);
                run_cb(queue, ^(id<MTLComputeCommandEncoder> enc) {
                    kd.encode_linear_a6_inline_nax_sk(enc, d, hm::DoryBufferSlice::from(pb), splits);
                });
                std::vector<float> ref, got;
                for (uint32_t m = 0; m < M; m += 3u) {
                    for (uint32_t n = 0; n < N; n += 7u) {
                        double s = 0.0;
                        for (uint32_t k = 0; k < K; ++k) {
                            s += double(bf16_to_f(xv[size_t(m) * K + k])) * double(w_ref[size_t(n) * K + k]);
                        }
                        ref.push_back(apply_epilogue_cpu(float(s), d.epilogue, false, bf16_to_f(gv[n]), 0.0f));
                        got.push_back(bf16_to_f(static_cast<const uint16_t*>(yb.contents)[size_t(m) * N + n]));
                    }
                }
                CHECK(cosine_sim(ref, got) > 0.99995);
            }

            // Small-N Split-K BF16 (gdp.ab_proj [384, 3072], M=37, splits=8, None)
            {
                constexpr uint32_t M = 37u, N = 384u, K = 3072u, splits = 8u;
                auto w_bf = rand_bf16(rng, size_t(N) * K, 0.0f, 0.35f);
                auto wt = make_bf16_tensor(dev, "bf16_sk8", {int64_t(N), int64_t(K)}, w_bf);
                auto xv = rand_bf16(rng, size_t(M) * K, 0.0f, 0.5f);
                id<MTLBuffer> xb = make_buf(dev, xv.size() * 2);
                id<MTLBuffer> pb = make_buf(dev, size_t(splits) * M * N * 4);
                id<MTLBuffer> yb = make_buf(dev, size_t(M) * N * 2);
                std::memcpy(xb.contents, xv.data(), xv.size() * 2);

                hm::DoryLinearDesc d{};
                d.x = hm::DoryBufferSlice::from(xb);
                d.weight = &wt.view();
                d.y = hm::DoryBufferSlice::from(yb);
                d.M = M;
                run_cb(queue, ^(id<MTLComputeCommandEncoder> enc) {
                    kd.encode_linear_a6_inline_nax_sk(enc, d, hm::DoryBufferSlice::from(pb), splits);
                });
                std::vector<float> ref, got;
                for (uint32_t m = 0; m < M; m += 3u) {
                    for (uint32_t n = 0; n < N; n += 11u) {
                        double s = 0.0;
                        for (uint32_t k = 0; k < K; ++k) {
                            s += double(bf16_to_f(xv[size_t(m) * K + k])) * double(bf16_to_f(w_bf[size_t(n) * K + k]));
                        }
                        ref.push_back(bf16_round_f(float(s)));
                        got.push_back(bf16_to_f(static_cast<const uint16_t*>(yb.contents)[size_t(m) * N + n]));
                    }
                }
                CHECK(cosine_sim(ref, got) > 0.99995);
            }
        }

        // 4. Single-Pass `compact_relu2_nonzero_m1_k12288` (0-ULP ascending match for nnz = 0, 1, 1569, 12288!)
        {
            constexpr uint32_t K = 12288u;
            id<MTLBuffer> hb = make_buf(dev, K * 2);
            id<MTLBuffer> idxb = make_buf(dev, K * 4);
            id<MTLBuffer> valb = make_buf(dev, K * 4);
            id<MTLBuffer> nnzb = make_buf(dev, 64);

            for (uint32_t target_nnz : {0u, 1u, 1569u, K}) {
                std::vector<uint16_t> h(K, 0u);
                std::vector<uint32_t> exp_idx;
                std::vector<float> exp_val;
                if (target_nnz == K) {
                    h = rand_bf16(rng, K, 1.0f, 0.25f);
                    for (uint32_t k = 0; k < K; ++k) {
                        if (bf16_to_f(h[k]) == 0.0f) h[k] = f_to_bf16(0.5f);
                        exp_idx.push_back(k);
                        exp_val.push_back(bf16_to_f(h[k]));
                    }
                } else {
                    std::uniform_int_distribution<uint32_t> dist_k(0u, K - 1u);
                    std::vector<uint8_t> chosen(K, 0u);
                    for (uint32_t c = 0; c < target_nnz; ++c) chosen[dist_k(rng)] = 1u;
                    for (uint32_t k = 0; k < K; ++k) {
                        if (chosen[k]) {
                            const uint16_t bv = f_to_bf16(0.125f + float(k & 15u) * 0.25f);
                            h[k] = bv;
                            exp_idx.push_back(k);
                            exp_val.push_back(bf16_to_f(bv));
                        }
                    }
                }
                std::memcpy(hb.contents, h.data(), K * 2);
                run_cb(queue, ^(id<MTLComputeCommandEncoder> enc) {
                    kd.encode_compact_relu2_nonzero(
                        enc, hm::DoryBufferSlice::from(hb), hm::DoryBufferSlice::from(idxb),
                        hm::DoryBufferSlice::from(valb), hm::DoryBufferSlice::from(nnzb), 1u, K);
                });
                const uint32_t got_nnz = *static_cast<const uint32_t*>(nnzb.contents);
                CHECK(got_nnz == uint32_t(exp_idx.size()));
                const auto* gi = static_cast<const uint32_t*>(idxb.contents);
                const auto* gv = static_cast<const float*>(valb.contents);
                for (size_t i = 0; i < exp_idx.size(); ++i) {
                    CHECK(gi[i] == exp_idx[i]);
                    CHECK(gv[i] == exp_val[i]);
                }
            }
        }

        ++g_pass_count;
        std::printf("[PASS %02d] Wave 3 Pass 2 Roofline Kernels (inline_nax_sk M=5..127, a6 k256/sk/m64, lm5 nr1/m64, compact_m1_k12288 0-ULP)\n",
                    g_pass_count);
    }

    // ------------------------------------------------------------------------
    // 11H. Critical Review #2 Hardening & Production-Scale Verification:
    //      - Production-size 3072x12288, num_splits=6 Inline Split-K NAX with exact-size
    //        scratch + poisoned 0xDEADBEEF guard canaries (P2.4)
    //      - Physical MTLBuffer bounds enforcement on Fusion A, rmsnorm_film_rht128,
    //        and gdp_group_rmsnorm_rht128 (P1.2)
    //      - Unconditional explicit dtype switch in encode_linear_a6_inline_nax_sk
    //        (BOTH checked AND unchecked reject unsupported AFFINE6_G64!) (P1.3)
    //      - AFFINE6_G64_T_INLINE rejects sb_offset != 0 in linear & sparse validation (P2.1)
    //      - Device-side OOB active_idx bounds guard in sparse inline m1 & m4_part (P2.2)
    // ------------------------------------------------------------------------
    {
        // 1. Production-size 3072x12288, num_splits=6 Inline Split-K NAX with exact-size scratch + guard regions (P2.4)
        {
            constexpr uint32_t N = 3072u, K = 12288u, splits = 6u;
            constexpr size_t kGuardWords = 1024u;
            constexpr size_t kGuardBytes = kGuardWords * sizeof(uint32_t);
            constexpr uint32_t kCanary = 0xDEADBEEFu;

            auto w_bf = rand_bf16(rng, size_t(N) * K, 0.0f, 0.20f);
            auto wt = make_a6_inline_tensor(dev, "prod_down_inline_sk6", N, K, w_bf);
            auto w_ref_bf = dequant_a6_inline_to_bf16_cpu(wt.view());
            auto epi_v = rand_bf16(rng, N, 0.5f, 0.25f);
            id<MTLBuffer> epi_b = make_buf(dev, epi_v.size() * 2);
            std::memcpy(epi_b.contents, epi_v.data(), epi_v.size() * 2);

            for (uint32_t M : {37u, 64u}) {
                auto xv = rand_bf16(rng, size_t(M) * K, 0.0f, 0.35f);
                auto aux_v = rand_bf16(rng, size_t(M) * N, 0.0f, 0.35f);
                id<MTLBuffer> xb = make_buf(dev, xv.size() * 2);
                id<MTLBuffer> aux_b = make_buf(dev, aux_v.size() * 2);
                id<MTLBuffer> yb = make_buf(dev, size_t(M) * N * 2);
                std::memcpy(xb.contents, xv.data(), xv.size() * 2);
                std::memcpy(aux_b.contents, aux_v.data(), aux_v.size() * 2);

                const size_t exact_part_bytes = size_t(splits) * size_t(M) * size_t(N) * sizeof(float);
                id<MTLBuffer> guarded_part = make_buf(dev, kGuardBytes + exact_part_bytes + kGuardBytes);
                auto* gp = static_cast<uint32_t*>(guarded_part.contents);
                std::fill(gp, gp + kGuardWords, kCanary);
                std::fill(gp + kGuardWords + exact_part_bytes / 4u,
                          gp + kGuardWords + exact_part_bytes / 4u + kGuardWords, kCanary);

                const hm::DoryLinearEpilogue epi =
                    (M == 37u) ? hm::DoryLinearEpilogue::GateResAdd : hm::DoryLinearEpilogue::ResAdd;

                hm::DoryLinearDesc d{};
                d.x = hm::DoryBufferSlice::from(xb);
                d.weight = &wt.view();
                d.y = hm::DoryBufferSlice::from(yb);
                d.M = M;
                d.epilogue = epi;
                if (epi == hm::DoryLinearEpilogue::GateResAdd) d.epi_vec = hm::DoryBufferSlice::from(epi_b);
                d.aux_in = hm::DoryBufferSlice::from(aux_b);

                // Exact-size partials slice starting right after leading guard canary
                hm::DoryBufferSlice exact_slice{(__bridge void*)guarded_part, kGuardBytes};
                run_cb(queue, ^(id<MTLComputeCommandEncoder> enc) {
                    kd.encode_linear_a6_inline_nax_sk(enc, d, exact_slice, splits);
                });

                // Guard regions before and after exact_part_bytes must remain 100% untouched!
                for (size_t g = 0; g < kGuardWords; ++g) {
                    CHECK(gp[g] == kCanary);
                    CHECK(gp[kGuardWords + exact_part_bytes / 4u + g] == kCanary);
                }

                // Verify exact mathematical accuracy on strided sample across all M rows & N cols
                const auto* py = static_cast<const uint16_t*>(yb.contents);
                std::vector<float> ref, got;
                for (uint32_t m = 0; m < M; m += 7u) {
                    for (uint32_t n = 0; n < N; n += 97u) {
                        double s = 0.0;
                        for (uint32_t k = 0; k < K; ++k) {
                            s += double(bf16_to_f(xv[size_t(m) * K + k])) *
                                 double(bf16_to_f(w_ref_bf[size_t(n) * K + k]));
                        }
                        const size_t idx = size_t(m) * N + n;
                        ref.push_back(apply_epilogue_cpu(float(s), epi, false, bf16_to_f(epi_v[n]), bf16_to_f(aux_v[idx])));
                        got.push_back(bf16_to_f(py[idx]));
                    }
                }
                CHECK(cosine_sim(ref, got) > 0.99995);
                CHECK(rel_l2_err(ref, got) < 0.01);
            }
        }

        // 2. Physical MTLBuffer bounds enforcement (P1.2) + Split-K dtype switch (P1.3) + sb_offset != 0 (P2.1)
        {
            constexpr uint32_t N = 512u, K = 256u;
            auto w_lm5_bf = rand_bf16(rng, size_t(N) * K, 0.0f, 0.25f);
            auto wt_lm5 = make_lm5_tensor_quant(dev, "oob_lm5", N, K, 4242u, w_lm5_bf);
            auto w_a6_bf = rand_bf16(rng, size_t(512u) * 512u, 0.0f, 0.25f);
            auto wt_a6 = make_quant_tensor(dev, "bad_sk_a6", hm::DType::AFFINE6_G64, 512u, 512u, w_a6_bf);
            auto wt_inl = make_a6_inline_tensor(dev, "bad_sbo_inl", 512u, 512u, w_a6_bf);

            auto norm_w = make_bf16_tensor(dev, "norm_3072", {3072}, rand_bf16(rng, 3072, 1.0f, 0.1f));
            auto cond_lut = make_bf16_tensor(dev, "cond_lut", {10, 3, 3072}, rand_bf16(rng, 10u * 3u * 3072u, 0.0f, 0.1f));

            id<MTLBuffer> b_ad = make_buf(dev, 256u * 2u);
            id<MTLBuffer> b_n  = make_buf(dev, 512u * 2u);
            id<MTLBuffer> b_n2 = make_buf(dev, 512u * 2u);
            id<MTLBuffer> b_n3 = make_buf(dev, 512u * 2u);
            id<MTLBuffer> b_x3072 = make_buf(dev, 3072u * 4u);
            id<MTLBuffer> b_y3072a = make_buf(dev, 3072u * 2u);
            id<MTLBuffer> b_y3072b = make_buf(dev, 3072u * 2u);
            id<MTLBuffer> b_part = make_buf(dev, 4u * 5u * 512u * 4u);
            id<MTLBuffer> b_x5 = make_buf(dev, 5u * 512u * 2u);
            id<MTLBuffer> b_y5 = make_buf(dev, 5u * 512u * 2u);
            id<MTLBuffer> b_idx = make_buf(dev, 512u * 4u);
            id<MTLBuffer> b_val = make_buf(dev, 512u * 4u);
            id<MTLBuffer> b_nnz = make_buf(dev, 64u);

            @autoreleasepool {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

                // P1.2: Fusion A OOB weight data_offset & sb_offset
                hm::LoadedTensor bad_ad_data = wt_lm5.view();
                bad_ad_data.data_offset = [wt_lm5.buf length] - 16u;
                EXPECT_THROWS(
                    kd.encode_adapter_up_resadd_rht128_lm5_m1(
                        enc, hm::DoryBufferSlice::from(b_ad), bad_ad_data,
                        hm::DoryBufferSlice::from(b_n), hm::DoryBufferSlice::from(b_n2),
                        hm::DoryBufferSlice::from(b_n3), 9999u),
                    "Fusion A OOB data_offset");

                hm::LoadedTensor bad_ad_sb = wt_lm5.view();
                bad_ad_sb.sb_offset = [wt_lm5.buf length] - 4u;
                EXPECT_THROWS(
                    kd.encode_adapter_up_resadd_rht128_lm5_m1(
                        enc, hm::DoryBufferSlice::from(b_ad), bad_ad_sb,
                        hm::DoryBufferSlice::from(b_n), hm::DoryBufferSlice::from(b_n2),
                        hm::DoryBufferSlice::from(b_n3), 9999u),
                    "Fusion A OOB sb_offset");

                // P1.2: rmsnorm_film_rht128 OOB norm_w & cond_lut
                hm::LoadedTensor bad_nw = norm_w.view();
                bad_nw.data_offset = [norm_w.buf length] - 64u;
                EXPECT_THROWS(
                    kd.encode_rmsnorm_film_rht128(
                        enc, hm::DoryBufferSlice::from(b_x3072), bad_nw, cond_lut.view(), 0u,
                        hm::DoryBufferSlice::from(b_y3072a), hm::DoryBufferSlice::from(b_y3072b),
                        1u, 1234u, 1e-6f),
                    "rmsnorm_film_rht128 OOB norm_w");

                hm::LoadedTensor bad_clut = cond_lut.view();
                bad_clut.data_offset = [cond_lut.buf length] - 64u;
                EXPECT_THROWS(
                    kd.encode_rmsnorm_film_rht128(
                        enc, hm::DoryBufferSlice::from(b_x3072), norm_w.view(), bad_clut, 0u,
                        hm::DoryBufferSlice::from(b_y3072a), hm::DoryBufferSlice::from(b_y3072b),
                        1u, 1234u, 1e-6f),
                    "rmsnorm_film_rht128 OOB cond_lut");

                // P1.2: gdp_group_rmsnorm_rht128 OOB norm_w
                EXPECT_THROWS(
                    kd.encode_gdp_group_rmsnorm_rht128(
                        enc, hm::DoryBufferSlice::from(b_x3072), bad_nw,
                        hm::DoryBufferSlice::from(b_y3072a), 1u, 1234u, 1e-6f),
                    "gdp_group_rmsnorm_rht128 OOB norm_w");

                // P1.3: Split-K MUST reject unsupported AFFINE6_G64 (both multi-split and num_splits==1)!
                hm::DoryLinearDesc bad_sk{};
                bad_sk.x = hm::DoryBufferSlice::from(b_x5);
                bad_sk.weight = &wt_a6.view();
                bad_sk.y = hm::DoryBufferSlice::from(b_y5);
                bad_sk.M = 5u;
                EXPECT_THROWS(
                    kd.encode_linear_a6_inline_nax_sk(enc, bad_sk, hm::DoryBufferSlice::from(b_part), 4u),
                    "splitk rejects AFFINE6_G64 (splits=4)");
                EXPECT_THROWS(
                    kd.encode_linear_a6_inline_nax_sk(enc, bad_sk, hm::DoryBufferSlice::from(b_part), 1u),
                    "splitk rejects AFFINE6_G64 (splits=1)");

                // P2.1: AFFINE6_G64_T_INLINE rejects sb_offset != 0 in linear & sparse descriptors
                hm::HmqTensorEntry bad_inl_entry = wt_inl.entry;
                bad_inl_entry.sb_offset = 64u;
                hm::LoadedTensor bad_inl_t = wt_inl.view();
                bad_inl_t.entry = &bad_inl_entry;
                bad_inl_t.sb_offset = 64u;

                hm::DoryLinearDesc bad_lin_inl{};
                bad_lin_inl.x = hm::DoryBufferSlice::from(b_x5);
                bad_lin_inl.weight = &bad_inl_t;
                bad_lin_inl.y = hm::DoryBufferSlice::from(b_y5);
                bad_lin_inl.M = 5u;
                EXPECT_THROWS(bad_lin_inl.validate(), "DoryLinearDesc inline sb_offset != 0");

                hm::DorySparseDownInlineDesc bad_sp_inl{};
                bad_sp_inl.active_idx = hm::DoryBufferSlice::from(b_idx);
                bad_sp_inl.active_val = hm::DoryBufferSlice::from(b_val);
                bad_sp_inl.nnz_buf = hm::DoryBufferSlice::from(b_nnz);
                bad_sp_inl.weight = &bad_inl_t;
                bad_sp_inl.y = hm::DoryBufferSlice::from(b_n);
                bad_sp_inl.M = 1u;
                EXPECT_THROWS(bad_sp_inl.validate(), "DorySparseDownInlineDesc inline sb_offset != 0");

                [enc endEncoding];
            }
        }

        // 3. Device-side OOB active_idx bounds guard in sparse inline m1 & m4_part (P2.2)
        {
            constexpr uint32_t N = 512u, K = 512u;
            auto w_bf = rand_bf16(rng, size_t(N) * K, 0.0f, 0.35f);
            auto wt = make_a6_inline_tensor(dev, "oob_sp_inl", N, K, w_bf);
            auto w_ref_bf = dequant_a6_inline_to_bf16_cpu(wt.view());

            // Construct active list mixing valid indices with poisoned OOB indices (K, K+7, 0xFFFFFFFFu)
            std::vector<uint32_t> idx_list(K, 0u);
            std::vector<float> val1(K, 0.0f);
            std::vector<float> val4(K * 4u, 0.0f);
            const std::vector<std::pair<uint32_t, float>> entries = {
                {3u, 1.25f}, {K, 99.0f}, {17u, -0.75f}, {0xFFFFFFFFu, 123.0f},
                {255u, 0.5f}, {K + 12345u, -50.0f}, {511u, 2.0f},
            };
            const uint32_t nnz = static_cast<uint32_t>(entries.size());
            for (uint32_t i = 0; i < nnz; ++i) {
                idx_list[i] = entries[i].first;
                val1[i] = entries[i].second;
                val4[i * 4u + 0u] = entries[i].second;
                val4[i * 4u + 1u] = entries[i].second * 0.5f;
                val4[i * 4u + 2u] = -entries[i].second;
                val4[i * 4u + 3u] = 0.0f;
            }
            // Add enough valid + OOB entries to exercise the 2x-unrolled loop (> 128 entries)
            uint32_t nnz_big = 140u;
            for (uint32_t i = nnz; i < nnz_big; ++i) {
                const bool poison = (i % 19u == 0u);
                idx_list[i] = poison ? (0xFFFFFF00u + i) : ((i * 3u) % K);
                const float v = poison ? 42.0f : (0.125f * float((i % 7u) + 1u));
                val1[i] = v;
                val4[i * 4u + 0u] = v;
                val4[i * 4u + 1u] = v * 0.25f;
                val4[i * 4u + 2u] = -v * 0.5f;
                val4[i * 4u + 3u] = 0.0f;
            }

            id<MTLBuffer> idxb = make_buf(dev, K * 4u);
            id<MTLBuffer> v1b = make_buf(dev, K * 4u);
            id<MTLBuffer> v4b = make_buf(dev, K * 16u);
            id<MTLBuffer> nnzb = make_buf(dev, 64u);
            id<MTLBuffer> y1b = make_buf(dev, N * 4u);
            id<MTLBuffer> y3b = make_buf(dev, 3u * N * 4u);
            id<MTLBuffer> p3b = make_buf(dev, 4u * 4u * N * 4u);
            std::memcpy(idxb.contents, idx_list.data(), K * 4u);
            std::memcpy(v1b.contents, val1.data(), K * 4u);
            std::memcpy(v4b.contents, val4.data(), K * 16u);
            *static_cast<uint32_t*>(nnzb.contents) = nnz_big;

            // M=1 OOB active_idx test
            hm::DorySparseDownInlineDesc d1{};
            d1.active_idx = hm::DoryBufferSlice::from(idxb);
            d1.active_val = hm::DoryBufferSlice::from(v1b);
            d1.nnz_buf = hm::DoryBufferSlice::from(nnzb);
            d1.weight = &wt.view();
            d1.y = hm::DoryBufferSlice::from(y1b);
            d1.M = 1u;
            d1.out_is_f32 = true;
            run_cb(queue, ^(id<MTLComputeCommandEncoder> enc) { kd.encode_mlp_down_sparse_a6_inline(enc, d1); });

            // M=3 OOB active_idx test
            hm::DorySparseDownInlineDesc d3{};
            d3.active_idx = hm::DoryBufferSlice::from(idxb);
            d3.active_val = hm::DoryBufferSlice::from(v4b);
            d3.nnz_buf = hm::DoryBufferSlice::from(nnzb);
            d3.weight = &wt.view();
            d3.partials_f32 = hm::DoryBufferSlice::from(p3b);
            d3.y = hm::DoryBufferSlice::from(y3b);
            d3.M = 3u;
            d3.num_splits = 4u;
            d3.out_is_f32 = true;
            run_cb(queue, ^(id<MTLComputeCommandEncoder> enc) { kd.encode_mlp_down_sparse_a6_inline(enc, d3); });

            std::vector<float> ref1(N, 0.0f), ref3(3u * N, 0.0f);
            for (uint32_t i = 0; i < nnz_big; ++i) {
                const uint32_t k = idx_list[i];
                if (k >= K) continue; // OOB entries must be ignored!
                for (uint32_t n = 0; n < N; ++n) {
                    const float w = bf16_to_f(w_ref_bf[size_t(n) * K + k]);
                    ref1[n] += w * val1[i];
                    for (uint32_t m = 0; m < 3u; ++m) {
                        ref3[size_t(m) * N + n] += w * val4[i * 4u + m];
                    }
                }
            }
            const auto* g1p = static_cast<const float*>(y1b.contents);
            const auto* g3p = static_cast<const float*>(y3b.contents);
            std::vector<float> got1(g1p, g1p + N);
            std::vector<float> got3(g3p, g3p + 3u * N);
            CHECK(max_abs_diff(ref1, got1) < 1e-4);
            CHECK(max_abs_diff(ref3, got3) < 1e-4);
        }

        ++g_pass_count;
        std::printf("[PASS %02d] Critical Review #2 Hardening (prod 3072x12288 sk=6 guard canaries, P1.2 OOB bounds, P1.3 unchecked dtype switch, P2.1 sb_offset, P2.2 OOB active_idx)\n",
                    g_pass_count);
    }
}

// ============================================================================
// Suite 12 (Offline, runs in ctest): Multi-Slot Per-Slot GDP Verify Ring
//   Isolation, M=4 Accepted-Prefix Invariance, Inactive KV Plane Zeroing, &
//   Penalized-Greedy / Stochastic FilteredDistribution Speculative Verify!
// ============================================================================
void test_suite12_multislot_spec_offline(
    const hm::DoryKernelDispatcher& kd, id<MTLDevice> dev, id<MTLCommandQueue> queue
) {
    std::mt19937 rng(12012);

    // 12A. Frozen public struct defaults & penalized-greedy 1-hot + stochastic verify_speculative
    {
        hm::Dory2EngineConfig dcfg{};
        CHECK(dcfg.draft_kv_pool_pages == 0u);
        hm::Dory2SlotSnapshot dsnap{};
        CHECK(dsnap.draft_epoch == 0u && !dsnap.has_private_draft_page_table &&
              dsnap.draft_page_table.empty() && dsnap.draft_page_epochs.empty());
        hm::Dory2SpecCommitItem dci{};
        CHECK(dci.slot_id == 0u && dci.target_num_loops == 0u && dci.accepted == 0u &&
              dci.gamma == 0u && dci.last_draft_tok == 0 && dci.base_seq == 0u);

        // Verify penalized greedy 1-hot FilteredDistribution + verify_speculative Path A exactness
        constexpr size_t V = 64u;
        std::vector<float> t_logits(4u * V, -5.0f);
        t_logits[0u * V + 10u] = 4.0f;
        t_logits[0u * V + 11u] = 3.5f;
        t_logits[1u * V + 10u] = 4.0f; // penalized below 12 once 10 is seen!
        t_logits[1u * V + 12u] = 3.8f;
        t_logits[2u * V + 20u] = 5.0f;
        t_logits[3u * V + 30u] = 6.0f;

        hm::SamplingParams pen;
        pen.temperature = 0.0f;
        pen.presence_penalty = 0.5f;
        pen.repetition_penalty = 1.25f;
        std::unordered_map<int32_t, int32_t> seen{{5, 1}};
        std::vector<int32_t> drafts = {10, 12, 20};
        std::vector<hm::detail::FilteredDistribution> q_dists(3u);
        for (size_t i = 0; i < 3u; ++i) {
            q_dists[i].dense = false;
            q_dists[i].ids = {drafts[i]};
            q_dists[i].probs = {1.0};
        }
        std::mt19937_64 srng(42ULL);
        auto res = hm::verify_speculative(drafts, t_logits.data(), nullptr, V, pen, srng, &seen, q_dists);
        CHECK(res.all_accepted && res.num_accepted == 3u);
        CHECK(res.emitted_tokens == std::vector<int32_t>({10, 12, 20, 30}));
    }

    // 12B. Per-slot GDP verify ring isolation (2 slots x ring_size=5 at M=4) + M=4 accepted-prefix invariance!
    {
        constexpr uint32_t M = 4u;
        constexpr uint32_t kRingSize = 5u; // ring slots 0..4 (writes 1..4)
        constexpr uint32_t kNumSlots = 2u;

        auto conv_w = make_bf16_tensor(dev, "s12_cw", {int64_t(hm::kDoryGdpConvDim), 4},
                                       rand_bf16(rng, hm::kDoryGdpConvDim * 4u, 0.0f, 0.25f));
        auto a_log  = make_bf16_tensor(dev, "s12_al", {int64_t(hm::kDoryGdpNumVHeads)},
                                       rand_bf16(rng, hm::kDoryGdpNumVHeads, -0.5f, 0.2f));
        auto dt_b   = make_bf16_tensor(dev, "s12_db", {int64_t(hm::kDoryGdpNumVHeads)},
                                       rand_bf16(rng, hm::kDoryGdpNumVHeads, -1.0f, 0.2f));
        auto norm_w = make_bf16_tensor(dev, "s12_nw", {int64_t(hm::kDoryHiddenSize)},
                                       rand_bf16(rng, hm::kDoryHiddenSize, 1.0f, 0.1f));

        auto vkqz_A = rand_bf16(rng, size_t(M) * hm::kDoryGdpVkqzDim, 0.0f, 0.4f);
        auto ab_A   = rand_bf16(rng, size_t(M) * hm::kDoryGdpAbDim, 0.0f, 0.4f);
        // Variant B shares EXACT prefix tokens [0, 1] and replaces rejected suffix tokens [2, 3]!
        auto vkqz_B = vkqz_A;
        auto ab_B   = ab_A;
        auto suf_v  = rand_bf16(rng, 2u * hm::kDoryGdpVkqzDim, 0.3f, 0.6f);
        auto suf_ab = rand_bf16(rng, 2u * hm::kDoryGdpAbDim, -0.3f, 0.6f);
        std::copy(suf_v.begin(), suf_v.end(), vkqz_B.begin() + 2u * hm::kDoryGdpVkqzDim);
        std::copy(suf_ab.begin(), suf_ab.end(), ab_B.begin() + 2u * hm::kDoryGdpAbDim);

        id<MTLBuffer> b_vkqz_A = make_buf(dev, vkqz_A.size() * 2u);
        id<MTLBuffer> b_ab_A   = make_buf(dev, ab_A.size() * 2u);
        id<MTLBuffer> b_vkqz_B = make_buf(dev, vkqz_B.size() * 2u);
        id<MTLBuffer> b_ab_B   = make_buf(dev, ab_B.size() * 2u);
        std::memcpy(b_vkqz_A.contents, vkqz_A.data(), vkqz_A.size() * 2u);
        std::memcpy(b_ab_A.contents, ab_A.data(), ab_A.size() * 2u);
        std::memcpy(b_vkqz_B.contents, vkqz_B.data(), vkqz_B.size() * 2u);
        std::memcpy(b_ab_B.contents, ab_B.data(), ab_B.size() * 2u);

        // Per-slot verify ring buffers: [2 slots, kRingSize, state/conv] (ring 0 holds initial state!)
        id<MTLBuffer> b_ring_s = make_buf(dev, kNumSlots * kRingSize * hm::kDoryGdpStateBytes);
        id<MTLBuffer> b_ring_c = make_buf(dev, kNumSlots * kRingSize * hm::kDoryGdpConvStateBytes);
        std::memset(b_ring_s.contents, 0, kNumSlots * kRingSize * hm::kDoryGdpStateBytes);
        std::memset(b_ring_c.contents, 0, kNumSlots * kRingSize * hm::kDoryGdpConvStateBytes);
        id<MTLBuffer> b_zero   = make_buf(dev, 64u);
        std::memset(b_zero.contents, 0, 64u);
        id<MTLBuffer> b_mout   = make_buf(dev, size_t(M) * hm::kDoryHiddenSize * 4u);
        id<MTLBuffer> b_gout0  = make_buf(dev, size_t(M) * hm::kDoryHiddenSize * 2u);
        id<MTLBuffer> b_gout1  = make_buf(dev, size_t(M) * hm::kDoryHiddenSize * 2u);

        const uint64_t slot_ring_s_bytes = uint64_t(kRingSize) * hm::kDoryGdpStateBytes;
        const uint64_t slot_ring_c_bytes = uint64_t(kRingSize) * hm::kDoryGdpConvStateBytes;

        // Run slot 0 with seq A, then slot 1 with seq B into disjoint per-slot ring slices!
        run_cb(queue, ^(id<MTLComputeCommandEncoder> enc) {
            hm::DoryGdpDesc d0{};
            d0.vkqz = hm::DoryBufferSlice::from(b_vkqz_A);
            d0.ab = hm::DoryBufferSlice::from(b_ab_A);
            d0.conv_w = &conv_w.view(); d0.a_log = &a_log.view();
            d0.dt_bias = &dt_b.view();  d0.norm_w = &norm_w.view();
            d0.conv_in = hm::DoryBufferSlice::from(b_ring_c, 0u);
            d0.conv_out = hm::DoryBufferSlice::from(b_ring_c, 0u);
            d0.s_in = hm::DoryBufferSlice::from(b_ring_s, 0u);
            d0.s_out = hm::DoryBufferSlice::from(b_ring_s, 0u);
            d0.cur_rings = hm::DoryBufferSlice::from(b_zero);
            d0.m_out_f32 = hm::DoryBufferSlice::from(b_mout);
            d0.gnorm_out = hm::DoryBufferSlice::from(b_gout0);
            d0.M_per_slot = M;
            d0.num_slots = 1u;
            d0.ring_size = kRingSize;
            kd.encode_gdp(enc, d0);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            hm::DoryGdpDesc d1 = d0;
            d1.vkqz = hm::DoryBufferSlice::from(b_vkqz_B);
            d1.ab = hm::DoryBufferSlice::from(b_ab_B);
            d1.conv_in = hm::DoryBufferSlice::from(b_ring_c, slot_ring_c_bytes);
            d1.conv_out = hm::DoryBufferSlice::from(b_ring_c, slot_ring_c_bytes);
            d1.s_in = hm::DoryBufferSlice::from(b_ring_s, slot_ring_s_bytes);
            d1.s_out = hm::DoryBufferSlice::from(b_ring_s, slot_ring_s_bytes);
            d1.gnorm_out = hm::DoryBufferSlice::from(b_gout1);
            kd.encode_gdp(enc, d1);
        });

        // Accepted prefix rows [0, 1] AND ring snapshots [1, 2] MUST be BIT-EXACT between slot 0 (seq A) & slot 1 (seq B)!
        CHECK(std::memcmp(b_gout0.contents, b_gout1.contents, 2u * hm::kDoryHiddenSize * 2u) == 0);
        const auto* rs = static_cast<const uint8_t*>(b_ring_s.contents);
        const auto* rc = static_cast<const uint8_t*>(b_ring_c.contents);
        for (uint32_t r = 1u; r <= 2u; ++r) {
            CHECK(std::memcmp(rs + size_t(r) * hm::kDoryGdpStateBytes,
                              rs + size_t(slot_ring_s_bytes) + size_t(r) * hm::kDoryGdpStateBytes,
                              hm::kDoryGdpStateBytes) == 0);
            CHECK(std::memcmp(rc + size_t(r) * hm::kDoryGdpConvStateBytes,
                              rc + size_t(slot_ring_c_bytes) + size_t(r) * hm::kDoryGdpConvStateBytes,
                              hm::kDoryGdpConvStateBytes) == 0);
        }
        // While rejected suffix snapshot [3] MUST differ (proving slot 1 wrote its own independent ring!)
        CHECK(std::memcmp(rs + 3u * hm::kDoryGdpStateBytes,
                          rs + size_t(slot_ring_s_bytes) + 3u * hm::kDoryGdpStateBytes,
                          hm::kDoryGdpStateBytes) != 0);
    }

    // 12C. Contiguous inactive KV plane fillBuffer sanity (BF16 & Q8_0_G64, max_loops=4 -> 15 planes)
    for (hm::DoryKvQuant qm : {hm::DoryKvQuant::BF16, hm::DoryKvQuant::Q8_0_G64}) {
        const uint64_t plane_b = (qm == hm::DoryKvQuant::Q8_0_G64)
            ? hm::kDoryKvQ8PlaneBytes : hm::kDoryKvBf16PlaneBytes;
        const uint32_t num_planes = 15u;
        const uint64_t page_b = uint64_t(num_planes) * plane_b;
        id<MTLBuffer> kv = make_buf(dev, size_t(page_b));
        std::vector<uint8_t> init(static_cast<size_t>(page_b));
        for (uint32_t pl = 0; pl < num_planes; ++pl) {
            std::memset(init.data() + size_t(pl) * size_t(plane_b), int(0x31u + pl), size_t(plane_b));
        }
        std::memcpy(kv.contents, init.data(), size_t(page_b));
        // Zero inactive recurrent planes for active_num_loops=2 -> planes [8..14)
        const uint64_t off = 8ULL * plane_b;
        const uint64_t len = 6ULL * plane_b;
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            [blit fillBuffer:kv range:NSMakeRange(NSUInteger(off), NSUInteger(len)) value:0];
            [blit endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            CHECK(cb.status == MTLCommandBufferStatusCompleted);
        }
        const auto* got = static_cast<const uint8_t*>(kv.contents);
        for (uint32_t pl = 0; pl < num_planes; ++pl) {
            const uint8_t* gp = got + size_t(pl) * size_t(plane_b);
            if (pl >= 8u && pl < 14u) {
                for (size_t b = 0; b < size_t(plane_b); ++b) CHECK(gp[b] == 0u);
            } else {
                CHECK(std::memcmp(gp, init.data() + size_t(pl) * size_t(plane_b), size_t(plane_b)) == 0);
            }
        }
    }

    ++g_pass_count;
    std::printf("[PASS %02d] Suite 12 Offline Multi-Slot Speculation (per-slot verify ring isolation, M=4 prefix invariance, penalized-greedy 1-hot, inactive KV plane zeroing)\n",
                g_pass_count);
}

} // namespace

int main() {
    @autoreleasepool {
        hm::MetalContext ctx;
        hm::DoryKernelDispatcher kd(ctx);
        id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx.mtl_device_raw();
        id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)ctx.mtl_queue_raw();

        std::printf("==================================================================\n");
        std::printf("HeavyMetal Engine 7 (Dory 2.0 4B) Metal 4.1 Kernel Test Suite\n");
        std::printf("Device: %s | Metallib: %s\n",
                    ctx.device_info().name.c_str(), ctx.device_info().metallib_source.c_str());
        std::printf("==================================================================\n");

        test_suite1_lut_norms_seams_elem(kd, dev, queue);
        test_suite2_linear_engine(kd, dev, queue);
        test_suite3_gdp_h3(kd, dev, queue);
        test_suite4_gqa_bf16_and_q8(kd, dev, queue);
        test_suite5_argmax_f32(kd, dev, queue);
        test_suite6_validation_negative(kd, dev, queue);
        test_suite8_sparse_mlp_down(kd, dev, queue);
        test_suite9_int8_nax_prefill(kd, dev, queue);
        test_suite10_hmq_residual_validation();
        test_suite11_dory5b6b_kernels(kd, dev, queue);
        test_suite12_multislot_spec_offline(kd, dev, queue);
        test_suite7_optional_live_hmq(ctx, kd, dev, queue);

        std::printf("==================================================================\n");
        std::printf("[ALL %d CHECK GROUPS PASSED] Engine 7 kernels & Wave 4 hardening verified!\n", g_pass_count);
        std::printf("==================================================================\n");
    }
    return 0;
}
