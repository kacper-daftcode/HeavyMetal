#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "hm/trellis_kv.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <numeric>
#include <stdexcept>

namespace hm {
namespace {

struct TrellisStoreArgs {
    uint32_t M;
    uint32_t H_kv;
    uint32_t page_size;
    uint32_t page_stride_u32;
    uint32_t k_tok_stride;
    uint32_t v_tok_stride;
    uint32_t base_pos;
    uint32_t use_positions;
};

struct TrellisDecodeArgs {
    uint32_t M;
    uint32_t H_kv;
    uint32_t page_size;
    uint32_t page_stride_u32;
    uint32_t base_pos;
    uint32_t use_positions;
    uint32_t apply_inv_fwht;
    uint32_t out_is_f32;
};

struct TrellisDedupArgs {
    uint32_t M;
    uint32_t num_topk_blocks;
    uint32_t topk_stride;
    uint32_t m_offset;
    uint32_t ht_capacity;
    uint32_t _p0;
    uint32_t _p1;
    uint32_t _p2;
};

struct TrellisAttnArgs {
    uint32_t M;
    uint32_t H_q;
    uint32_t H_kv;
    uint32_t kv_len;
    uint32_t page_size;
    uint32_t page_stride_u32;
    uint32_t num_splits;
    uint32_t mode;
    uint32_t num_topk_blocks;
    uint32_t topk_stride;
    uint32_t q_tok_stride;
    uint32_t q_head_stride;
    uint32_t gate_tok_stride;
    uint32_t gate_head_stride;
    uint32_t out_tok_stride;
    uint32_t base_pos;
    uint32_t use_positions;
    uint32_t has_gate;
    uint32_t m_offset;
    float scale;
};

constexpr uint32_t kDevHtCapacity = 32768u;
constexpr double kTrellisGaussianSigma = 1.10; // Optimal 128-state finite-depth rate-distortion scale

// High-accuracy Acklam rational approximation to inverse standard normal CDF (< 1.15e-9 error)
double acklam_norm_ppf(double p) noexcept {
    static constexpr double a[] = {
        -3.969683028665376e+01,  2.209460984245205e+02,
        -2.759285104469687e+02,  1.383577518672690e+02,
        -3.066479806614716e+01,  2.506628277459239e+00
    };
    static constexpr double b[] = {
        -5.447609879822406e+01,  1.615858368580409e+02,
        -1.556989798598866e+02,  6.680131188771972e+01,
        -1.328068155288572e+01
    };
    static constexpr double c[] = {
        -7.784894002430293e-03, -3.223964580411365e-01,
        -2.400758277161838e+00, -2.549732539343734e+00,
         4.374664141464968e+00,  2.938163982698783e+00
    };
    static constexpr double d[] = {
         7.784695709041462e-03,  3.224671290700398e-01,
         2.445134137142996e+00,  3.754408661907416e+00
    };
    constexpr double plow = 0.02425;
    constexpr double phigh = 1.0 - plow;
    if (p < plow) {
        double q = std::sqrt(-2.0 * std::log(p));
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
               ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0);
    } else if (p <= phigh) {
        double q = p - 0.5;
        double r = q * q;
        return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q /
               (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0);
    } else {
        double q = std::sqrt(-2.0 * std::log(1.0 - p));
        return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
                ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0);
    }
}

inline uint64_t splitmix64_next(uint64_t& state) noexcept {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

inline float cpu_sign(uint32_t idx) noexcept {
    uint32_t bit = (kTrellisSignMask[idx >> 5u] >> (idx & 31u)) & 1u;
    return (bit != 0u) ? -1.0f : 1.0f;
}

inline void cpu_hadamard256_inplace(float* v) noexcept {
    for (uint32_t len = 1u; len < 256u; len <<= 1u) {
        for (uint32_t i = 0u; i < 256u; i += (len << 1u)) {
            for (uint32_t j = 0u; j < len; ++j) {
                float a = v[i + j];
                float b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    for (uint32_t i = 0u; i < 256u; ++i) {
        v[i] *= 0.0625f;
    }
}

} // namespace

// ============================================================================
// Pure C++ IEEE-754 fp16 <-> fp32 & CPU reference functions
// ============================================================================

float trellis_fp16_to_f32(uint16_t bits) noexcept {
    _Float16 h = std::bit_cast<_Float16>(bits);
    return static_cast<float>(h);
}

uint16_t trellis_f32_to_fp16_rne(float f) noexcept {
    _Float16 h = static_cast<_Float16>(f);
    return std::bit_cast<uint16_t>(h);
}

std::vector<uint16_t> build_trellis_lut_fp16() {
    std::vector<uint16_t> quantiles(kTrellisLutSize);
    for (uint32_t i = 0; i < kTrellisLutSize; ++i) {
        double p = (static_cast<double>(i) + 0.5) / static_cast<double>(kTrellisLutSize);
        double q = acklam_norm_ppf(p) * kTrellisGaussianSigma;
        quantiles[i] = trellis_f32_to_fp16_rne(static_cast<float>(q));
    }

    // Deterministic cross-platform Fisher-Yates permutation via SplitMix64
    std::vector<uint32_t> perm(kTrellisLutSize);
    std::iota(perm.begin(), perm.end(), 0u);
    uint64_t rng_state = 0x5452454C4C49534BULL; // "TRELLISK"
    for (uint32_t i = kTrellisLutSize - 1u; i > 0u; --i) {
        uint32_t j = static_cast<uint32_t>(splitmix64_next(rng_state) % (static_cast<uint64_t>(i) + 1u));
        std::swap(perm[i], perm[j]);
    }

    std::vector<uint16_t> lut(kTrellisLutSize);
    for (uint32_t i = 0; i < kTrellisLutSize; ++i) {
        lut[i] = quantiles[perm[i]];
    }
    return lut;
}

void trellis_fwht256_forward(const float* in256, float* out256) noexcept {
    for (uint32_t i = 0; i < 256u; ++i) {
        out256[i] = in256[i] * cpu_sign(i);
    }
    cpu_hadamard256_inplace(out256);
}

void trellis_fwht256_inverse(const float* in256, float* out256) noexcept {
    if (out256 != in256) {
        std::memcpy(out256, in256, 256u * sizeof(float));
    }
    cpu_hadamard256_inplace(out256);
    for (uint32_t i = 0; i < 256u; ++i) {
        out256[i] *= cpu_sign(i);
    }
}

void trellis_encode_vector_cpu(
    const float* in256,
    const uint16_t* lut_fp16,
    uint32_t* out_packed33
) noexcept {
    float x_rot[256];
    trellis_fwht256_forward(in256, x_rot);

    float ss = 0.0f;
    for (uint32_t i = 0; i < 256u; ++i) ss = std::fma(x_rot[i], x_rot[i], ss);
    if (ss == 0.0f) {
        std::memset(out_packed33, 0, kTrellisVecU32 * sizeof(uint32_t));
        return;
    }

    float rms_f = std::sqrt(ss * (1.0f / 256.0f) + 1e-8f);
    uint16_t rms_bits = trellis_f32_to_fp16_rne(std::min(rms_f, 65504.0f));
    float rms_q = trellis_fp16_to_f32(rms_bits);
    float inv_rms = (rms_q > 0.0f) ? (1.0f / rms_q) : 0.0f;
    for (uint32_t i = 0; i < 256u; ++i) x_rot[i] *= inv_rms;

    float lut_f[kTrellisLutSize];
    for (uint32_t i = 0; i < kTrellisLutSize; ++i) lut_f[i] = trellis_fp16_to_f32(lut_fp16[i]);

    float cost[2][128];
    for (uint32_t s = 0; s < 128u; ++s) cost[0][s] = 0.0f;
    uint8_t bp[128u * 128u];

    for (uint32_t k = 0; k < 128u; ++k) {
        const float x0 = x_rot[2u * k];
        const float x1 = x_rot[2u * k + 1u];
        uint8_t bp0_arr[128];

        for (uint32_t sn = 0; sn < 128u; ++sn) {
            const uint32_t base_sp = sn >> 4u;
            float best_c = 1e30f;
            uint32_t best_p = 0u;
            for (uint32_t p = 0; p < 16u; ++p) {
                float d = lut_f[(p << 7u) | sn] - x0;
                float c = std::fma(d, d, cost[0][(p << 3u) | base_sp]);
                if (c < best_c) { best_c = c; best_p = p; }
            }
            cost[1][sn] = best_c;
            bp0_arr[sn] = static_cast<uint8_t>(best_p);
        }

        for (uint32_t sn = 0; sn < 128u; ++sn) {
            const uint32_t base_sp = sn >> 4u;
            float best_c = 1e30f;
            uint32_t best_p = 0u;
            for (uint32_t p = 0; p < 16u; ++p) {
                float d = lut_f[(p << 7u) | sn] - x1;
                float c = std::fma(d, d, cost[1][(p << 3u) | base_sp]);
                if (c < best_c) { best_c = c; best_p = p; }
            }
            cost[0][sn] = best_c;
            bp[k * 128u + sn] = static_cast<uint8_t>(bp0_arr[sn] | (best_p << 4u));
        }
    }

    uint32_t s = 0u;
    float best_v = cost[0][0];
    for (uint32_t k = 1u; k < 128u; ++k) {
        if (cost[0][k] < best_v) { best_v = cost[0][k]; s = k; }
    }

    for (int w = 31; w >= 0; --w) {
        uint32_t packed = 0u;
        for (int j = 3; j >= 0; --j) {
            const uint32_t k_pair = static_cast<uint32_t>(w * 4 + j);
            uint32_t u_odd = s & 0xFu;
            uint32_t p_odd = (static_cast<uint32_t>(bp[k_pair * 128u + s]) >> 4u) & 0xFu;
            s = (p_odd << 3u) | (s >> 4u);

            uint32_t u_even = s & 0xFu;
            uint32_t p_even = static_cast<uint32_t>(bp[k_pair * 128u + s]) & 0xFu;
            s = (p_even << 3u) | (s >> 4u);

            const uint32_t shift = static_cast<uint32_t>(j) * 8u;
            packed |= (u_even << shift) | (u_odd << (shift + 4u));
        }
        out_packed33[1u + static_cast<uint32_t>(w)] = packed;
    }
    out_packed33[0] = static_cast<uint32_t>(rms_bits) | ((s & 0x7Fu) << 16u);
}

void trellis_decode_vector_cpu(
    const uint32_t* packed33,
    const uint16_t* lut_fp16,
    float* out256,
    bool apply_inv_fwht
) noexcept {
    const uint32_t hdr = packed33[0];
    const float rms = trellis_fp16_to_f32(static_cast<uint16_t>(hdr & 0xFFFFu));

    // Exact parallel-lane decode matching GPU hm_trellis_kv_decode_debug bit-for-bit
    for (uint32_t lane = 0u; lane < 32u; ++lane) {
        uint32_t w_cur = packed33[1u + lane];
        uint32_t s;
        if (lane == 0u) {
            s = (hdr >> 16u) & 0x7Fu;
        } else {
            uint32_t w_prev = packed33[lane];
            s = (((w_prev >> 24u) & 0x7u) << 4u) | (w_prev >> 28u);
        }
        for (uint32_t j = 0u; j < 8u; ++j) {
            uint32_t key = (s << 4u) | (w_cur & 0xFu);
            out256[lane * 8u + j] = trellis_fp16_to_f32(lut_fp16[key]) * rms;
            s = key & 0x7Fu;
            w_cur >>= 4u;
        }
    }

    if (apply_inv_fwht) {
        trellis_fwht256_inverse(out256, out256);
    }
}

// ============================================================================
// TrellisKvPool (Metal 4.1 unified-memory pool + dispatcher)
// ============================================================================

struct TrellisKvPool::Impl {
    const MetalContext& ctx;
    TrellisKvPoolConfig cfg;

    size_t page_bytes_layer = 0;
    size_t layer_nbytes = 0;
    size_t total_nbytes = 0;
    size_t max_q_heads = 0;
    uint32_t page_stride_words = 0;

    std::vector<uint16_t> lut_host;
    id<MTLBuffer> pool_buf = nil;
    id<MTLBuffer> lut_buf = nil;

    // Reusable internal scratch buffers for Split-K and 3-path block dedup
    id<MTLBuffer> partial_o_buf = nil;
    id<MTLBuffer> partial_ml_buf = nil;
    id<MTLBuffer> ht_keys_buf = nil;
    id<MTLBuffer> ht_masks_buf = nil;
    id<MTLBuffer> unique_blocks_buf = nil;
    id<MTLBuffer> unique_masks_buf = nil;
    id<MTLBuffer> unique_count_buf = nil;
    id<MTLBuffer> dummy_buf = nil;

    // Cached pipeline states (zero mutex lookup on hot path)
    id<MTLComputePipelineState> pso_store = nil;
    id<MTLComputePipelineState> pso_store_small = nil;
    id<MTLComputePipelineState> pso_decode = nil;
    id<MTLComputePipelineState> pso_dedup_small = nil;
    id<MTLComputePipelineState> pso_dedup_dev_clear = nil;
    id<MTLComputePipelineState> pso_dedup_dev_insert = nil;
    id<MTLComputePipelineState> pso_dedup_dev_compact = nil;
    id<MTLComputePipelineState> pso_attn_m1 = nil;
    id<MTLComputePipelineState> pso_attn_m2 = nil;
    id<MTLComputePipelineState> pso_attn_m4 = nil;
    id<MTLComputePipelineState> pso_reduce = nil;

    explicit Impl(const MetalContext& c, const TrellisKvPoolConfig& config)
        : ctx(c), cfg(config) {
        if (cfg.num_layers == 0 || cfg.max_pages == 0 || cfg.num_kv_heads == 0) {
            throw std::invalid_argument("TrellisKvPoolConfig dimensions must be non-zero");
        }
        if (cfg.page_size < 4 || (cfg.page_size & 3u) != 0u) {
            throw std::invalid_argument("TrellisKvPoolConfig page_size must be a positive multiple of 4");
        }
        if (cfg.max_batch_tokens == 0) cfg.max_batch_tokens = 32;
        if (cfg.max_splits == 0) cfg.max_splits = 32;

        // Per-layer page layout: [K: H_kv * page_size * 33 u32][V: H_kv * page_size * 33 u32]
        page_stride_words = 2u * cfg.num_kv_heads * cfg.page_size * kTrellisVecU32;
        page_bytes_layer = static_cast<size_t>(page_stride_words) * sizeof(uint32_t);
        layer_nbytes = static_cast<size_t>(cfg.max_pages) * page_bytes_layer;
        total_nbytes = static_cast<size_t>(cfg.num_layers) * layer_nbytes;

        @autoreleasepool {
            id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx.mtl_device_raw();

            pool_buf = [dev newBufferWithLength:total_nbytes options:MTLResourceStorageModeShared];
            if (!pool_buf) {
                throw std::runtime_error("Failed to allocate TrellisKvPool unified MTLBuffer (" +
                                         std::to_string(total_nbytes) + " bytes)");
            }

            lut_host = build_trellis_lut_fp16();
            lut_buf = [dev newBufferWithBytes:lut_host.data()
                                       length:lut_host.size() * sizeof(uint16_t)
                                      options:MTLResourceStorageModeShared];
            if (!lut_buf) {
                throw std::runtime_error("Failed to allocate Trellis-KV 4 KiB LUT MTLBuffer");
            }

            max_q_heads = std::max<size_t>(kTrellisDefaultQHeads, cfg.num_kv_heads * 8u);
            const size_t slots =
                static_cast<size_t>(cfg.max_batch_tokens) * max_q_heads * static_cast<size_t>(cfg.max_splits);

            partial_o_buf = [dev newBufferWithLength:slots * kTrellisHeadDim * sizeof(uint16_t)
                                             options:MTLResourceStorageModePrivate];
            if (!partial_o_buf) {
                throw std::runtime_error("Failed to allocate Trellis-KV FP16 Split-K partial_o scratch MTLBuffer");
            }
            partial_ml_buf = [dev newBufferWithLength:slots * 2u * sizeof(float)
                                              options:MTLResourceStorageModePrivate];
            if (!partial_ml_buf) {
                throw std::runtime_error("Failed to allocate Trellis-KV FP32 Split-K partial_ml scratch MTLBuffer");
            }
            ht_keys_buf = [dev newBufferWithLength:kDevHtCapacity * sizeof(uint32_t)
                                           options:MTLResourceStorageModePrivate];
            ht_masks_buf = [dev newBufferWithLength:kDevHtCapacity * sizeof(uint32_t)
                                            options:MTLResourceStorageModePrivate];
            unique_blocks_buf = [dev newBufferWithLength:kDevHtCapacity * sizeof(uint32_t)
                                                 options:MTLResourceStorageModePrivate];
            unique_masks_buf = [dev newBufferWithLength:kDevHtCapacity * sizeof(uint32_t)
                                                options:MTLResourceStorageModePrivate];
            unique_count_buf = [dev newBufferWithLength:64
                                                options:MTLResourceStorageModePrivate];
            dummy_buf = [dev newBufferWithLength:16
                                         options:MTLResourceStorageModeShared];
            std::memset([dummy_buf contents], 0, 16);

            auto get_pso = [&](const char* name) -> id<MTLComputePipelineState> {
                return (__bridge id<MTLComputePipelineState>)ctx.mtl_pipeline_raw(name);
            };
            pso_store             = get_pso("hm_trellis_kv_store_fused");
            pso_store_small       = get_pso("hm_trellis_kv_store_fused_small");
            pso_decode            = get_pso("hm_trellis_kv_decode_debug");
            pso_dedup_small       = get_pso("hm_trellis_kv_dedup_small");
            pso_dedup_dev_clear   = get_pso("hm_trellis_kv_dedup_dev_clear");
            pso_dedup_dev_insert  = get_pso("hm_trellis_kv_dedup_dev_insert");
            pso_dedup_dev_compact = get_pso("hm_trellis_kv_dedup_dev_compact");
            pso_attn_m1           = get_pso("hm_trellis_kv_qsa_attn_m1");
            pso_attn_m2           = get_pso("hm_trellis_kv_qsa_attn_m2");
            pso_attn_m4           = get_pso("hm_trellis_kv_qsa_attn_m4");
            pso_reduce            = get_pso("hm_trellis_kv_qsa_reduce");
        }
    }
};

TrellisKvPool::TrellisKvPool(const MetalContext& ctx, const TrellisKvPoolConfig& cfg)
    : impl_(std::make_unique<Impl>(ctx, cfg)) {}

TrellisKvPool::~TrellisKvPool() {
    if (impl_ && impl_->pool_buf != nil) {
        [impl_->pool_buf setPurgeableState:MTLPurgeableStateEmpty];
    }
}

const TrellisKvPoolConfig& TrellisKvPool::config() const noexcept {
    return impl_->cfg;
}

size_t TrellisKvPool::page_bytes_per_layer() const noexcept {
    return impl_->page_bytes_layer;
}

size_t TrellisKvPool::page_bytes() const noexcept {
    return impl_->page_bytes_layer * static_cast<size_t>(impl_->cfg.num_layers);
}

size_t TrellisKvPool::layer_bytes() const noexcept {
    return impl_->layer_nbytes;
}

size_t TrellisKvPool::total_bytes() const noexcept {
    return impl_->total_nbytes;
}

uint32_t TrellisKvPool::page_stride_u32() const noexcept {
    return impl_->page_stride_words;
}

size_t TrellisKvPool::page_byte_offset(uint32_t layer, uint32_t page_id) const noexcept {
    return static_cast<size_t>(layer) * impl_->layer_nbytes +
           static_cast<size_t>(page_id) * impl_->page_bytes_layer;
}

size_t TrellisKvPool::k_byte_offset(uint32_t layer, uint32_t page_id) const noexcept {
    return page_byte_offset(layer, page_id);
}

size_t TrellisKvPool::v_byte_offset(uint32_t layer, uint32_t page_id) const noexcept {
    return page_byte_offset(layer, page_id) + (impl_->page_bytes_layer >> 1u);
}

void* TrellisKvPool::pool_buffer_raw() const noexcept {
    return (__bridge void*)impl_->pool_buf;
}

void* TrellisKvPool::lut_buffer_raw() const noexcept {
    return (__bridge void*)impl_->lut_buf;
}

void* TrellisKvPool::pool_host_ptr() noexcept {
    return [impl_->pool_buf contents];
}

const void* TrellisKvPool::pool_host_ptr() const noexcept {
    return [impl_->pool_buf contents];
}

const uint16_t* TrellisKvPool::lut_fp16_ptr() const noexcept {
    return impl_->lut_host.data();
}

void TrellisKvPool::encode_store(
    void* mtl_encoder_raw,
    uint32_t layer,
    void* k_in_buf, uint64_t k_in_off,
    void* v_in_buf, uint64_t v_in_off,
    void* page_table_buf, uint64_t page_table_off,
    void* positions_buf, uint64_t positions_off,
    uint32_t M,
    uint32_t base_pos,
    uint32_t k_tok_stride,
    uint32_t v_tok_stride
) const {
    if (M == 0u) return;
    if (layer >= impl_->cfg.num_layers) {
        throw std::out_of_range("TrellisKvPool::encode_store layer out of range");
    }

    const uint32_t h_kv = impl_->cfg.num_kv_heads;
    const uint32_t default_stride = h_kv * kTrellisHeadDim;
    TrellisStoreArgs args{
        M,
        h_kv,
        impl_->cfg.page_size,
        impl_->page_stride_words,
        (k_tok_stride != 0u) ? k_tok_stride : default_stride,
        (v_tok_stride != 0u) ? v_tok_stride : default_stride,
        base_pos,
        (positions_buf != nullptr) ? 1u : 0u
    };

    const uint64_t k_layer_off = static_cast<uint64_t>(k_byte_offset(layer, 0u));
    const uint64_t v_layer_off = static_cast<uint64_t>(v_byte_offset(layer, 0u));

    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_encoder_raw;
    id<MTLBuffer> bK = (__bridge id<MTLBuffer>)k_in_buf;
    id<MTLBuffer> bV = (__bridge id<MTLBuffer>)v_in_buf;
    id<MTLBuffer> bPT = (__bridge id<MTLBuffer>)page_table_buf;
    id<MTLBuffer> bPos = positions_buf ? (__bridge id<MTLBuffer>)positions_buf : impl_->dummy_buf;

    const bool use_small = (M <= 16u);
    [enc setComputePipelineState:(use_small ? impl_->pso_store_small : impl_->pso_store)];
    [enc setBuffer:bK offset:k_in_off atIndex:0];
    [enc setBuffer:bV offset:v_in_off atIndex:1];
    [enc setBuffer:impl_->lut_buf offset:0 atIndex:2];
    [enc setBuffer:impl_->pool_buf offset:k_layer_off atIndex:3];
    [enc setBuffer:impl_->pool_buf offset:v_layer_off atIndex:4];
    [enc setBuffer:bPT offset:page_table_off atIndex:5];
    [enc setBuffer:bPos offset:(positions_buf ? positions_off : 0ull) atIndex:6];
    [enc setBytes:&args length:sizeof(args) atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(h_kv * 2u, M, 1)
        threadsPerThreadgroup:MTLSizeMake(use_small ? 512 : 128, 1, 1)];
}

void TrellisKvPool::encode_attention(
    void* mtl_encoder_raw,
    void* q_buf, uint64_t q_off,
    void* gate_buf, uint64_t gate_off,
    void* page_table_buf, uint64_t page_table_off,
    void* positions_buf, uint64_t positions_off,
    void* topk_blocks_buf, uint64_t topk_off,
    void* out_buf, uint64_t out_off,
    const TrellisAttnParams& p,
    uint32_t* out_num_splits
) const {
    if (out_num_splits) *out_num_splits = 0u;
    if (p.M == 0u || (p.splitk_phase != 2u && p.kv_len == 0u)) return;
    if (p.layer >= impl_->cfg.num_layers) {
        throw std::out_of_range("TrellisKvPool::encode_attention layer out of range");
    }
    if (p.splitk_phase > 2u) {
        throw std::invalid_argument("TrellisKvPool::encode_attention splitk_phase must be 0, 1, or 2");
    }
    const uint32_t h_kv = impl_->cfg.num_kv_heads;
    if (p.num_q_heads == 0u || (p.num_q_heads % h_kv) != 0u || (p.num_q_heads / h_kv) > 8u) {
        throw std::invalid_argument("TrellisKvPool::encode_attention requires GQA ratio in 1..8");
    }

    const uint64_t k_layer_off = static_cast<uint64_t>(k_byte_offset(p.layer, 0u));
    const uint64_t v_layer_off = static_cast<uint64_t>(v_byte_offset(p.layer, 0u));
    const uint32_t q_tok_stride = (p.q_tok_stride != 0u) ? p.q_tok_stride : (p.num_q_heads * kTrellisHeadDim);
    const uint32_t gate_tok_stride = (p.gate_tok_stride != 0u) ? p.gate_tok_stride : (p.num_q_heads * kTrellisHeadDim);
    const uint32_t out_tok_stride = (p.out_tok_stride != 0u) ? p.out_tok_stride : (p.num_q_heads * kTrellisHeadDim);

    // Partition Split-K scratch across concurrent Wave 3 slots by token offset using fixed
    // per-token stride (max_q_heads * max_splits) so slots with different num_splits never collide.
    const uint64_t partial_slot_base =
        static_cast<uint64_t>(p.scratch_m_offset) *
        static_cast<uint64_t>(impl_->max_q_heads) *
        static_cast<uint64_t>(impl_->cfg.max_splits);
    const uint64_t partial_o_off =
        partial_slot_base * static_cast<uint64_t>(kTrellisHeadDim) * sizeof(uint16_t);
    const uint64_t partial_ml_off =
        partial_slot_base * 2ull * sizeof(float);

    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_encoder_raw;
    id<MTLBuffer> bGate = gate_buf ? (__bridge id<MTLBuffer>)gate_buf : impl_->dummy_buf;
    id<MTLBuffer> bOut = (__bridge id<MTLBuffer>)out_buf;

    // Phase 2: reduce-only pass using caller-provided p.force_splits (Wave 3b concurrent multi-slot decode)
    if (p.splitk_phase == 2u) {
        const uint32_t num_splits = std::min(p.force_splits, impl_->cfg.max_splits);
        if (out_num_splits) *out_num_splits = num_splits;
        if (num_splits <= 1u) return;
        if (p.M > impl_->cfg.max_batch_tokens || p.scratch_m_offset > impl_->cfg.max_batch_tokens - p.M) {
            throw std::out_of_range("TrellisKvPool::encode_attention scratch_m_offset + M exceeds max_batch_tokens");
        }
        TrellisAttnArgs aa{
            p.M,
            p.num_q_heads,
            h_kv,
            p.kv_len,
            impl_->cfg.page_size,
            impl_->page_stride_words,
            num_splits,
            0u,
            0u,
            p.topk_stride,
            q_tok_stride,
            p.q_head_stride,
            gate_tok_stride,
            p.gate_head_stride,
            out_tok_stride,
            p.base_pos,
            (positions_buf != nullptr) ? 1u : 0u,
            (gate_buf != nullptr) ? 1u : 0u,
            0u,
            p.scale
        };
        [enc setComputePipelineState:impl_->pso_reduce];
        [enc setBuffer:impl_->partial_o_buf offset:partial_o_off atIndex:0];
        [enc setBuffer:impl_->partial_ml_buf offset:partial_ml_off atIndex:1];
        [enc setBuffer:bGate offset:(gate_buf ? gate_off : 0ull) atIndex:2];
        [enc setBuffer:bOut offset:out_off atIndex:3];
        [enc setBytes:&aa length:sizeof(aa) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(p.num_q_heads, p.M, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }

    const bool is_sparse = (topk_blocks_buf != nullptr && p.num_topk_blocks > 0u);
    const bool direct_sparse_full = is_sparse && (p.dedup_mode == 1u);
    // Phase 1.2: Zero-barrier single-launch prefill for M >= 128 when neither unique_* nor partial_*
    // scratch is needed (dense causal mode=0 or direct sparse mode=1 with num_splits=1).
    const bool single_launch_prefill =
        (p.force_splits == 0u && p.M >= 128u) && (!is_sparse || direct_sparse_full);
    const uint32_t max_chunk = single_launch_prefill
                                   ? p.M
                                   : std::min(impl_->cfg.max_batch_tokens, 32u);

    if (p.splitk_phase == 1u && p.M > max_chunk) {
        throw std::invalid_argument(
            "TrellisKvPool::encode_attention splitk_phase=1 requires single chunk (M <= max_chunk)");
    }

    id<MTLBuffer> bQ = (__bridge id<MTLBuffer>)q_buf;
    id<MTLBuffer> bPT = (__bridge id<MTLBuffer>)page_table_buf;
    id<MTLBuffer> bPos = positions_buf ? (__bridge id<MTLBuffer>)positions_buf : impl_->dummy_buf;
    id<MTLBuffer> bTopk = is_sparse ? (__bridge id<MTLBuffer>)topk_blocks_buf : impl_->dummy_buf;

    for (uint32_t m_off = 0u; m_off < p.M; m_off += max_chunk) {
        if (m_off > 0u) {
            // Concurrent-safe barrier: consecutive chunks reuse unique_* and partial_* scratch buffers.
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
        const uint32_t chunk_M = std::min(max_chunk, p.M - m_off);

        // Choose M_TILE (1, 2, or 4) and 3-Path Block Deduplication:
        //   Path 1 (direct sparse, m1): zero dedup overhead + ultra-low reg pressure
        //          (12 regs/lane -> max occupancy; optimal on M5 Max when K <= 512 since
        //          1 MiB/layer of trellis-kv blocks shares seamlessly in the 48 MiB L2!)
        //   Path 2 (TG hash dedup, m4): multi-TG per-4-query-tile 16 KiB TG-SRAM hash
        //   Path 3 (device hash dedup, m4): 32768-slot global L2 lock-free hash table
        const bool use_direct_sparse =
            is_sparse && (chunk_M == 1u || p.dedup_mode == 1u ||
                          (p.dedup_mode == 0u && chunk_M <= 4u && p.num_topk_blocks <= 513u)); // 512 top-k + 1 tail block
        const bool force_dev = (p.dedup_mode == 3u);
        const uint32_t m_tile = (!is_sparse) ? ((chunk_M > 1u) ? 4u : 1u)
                                             : (use_direct_sparse ? 1u : 4u);
        const uint32_t num_tiles = (chunk_M + m_tile - 1u) / m_tile;

        uint32_t mode = 0u;
        uint32_t approx_blocks = (p.kv_len + 3u) >> 2u;
        uint32_t attn_k_param = p.num_topk_blocks;
        if (!is_sparse) {
            mode = 0u; // Dense causal
        } else if (m_tile == 1u) {
            mode = 1u; // Path 1: Direct sparse (m1, max occupancy + L2 block sharing)
            approx_blocks = p.num_topk_blocks;
        } else if (!force_dev && (m_tile * p.num_topk_blocks) <= 3072u) {
            // Path 2: Multi-TG per-4-query-tile lock-free 4096-slot hash dedup (16 KiB TG-SRAM/TG)
            const uint32_t tile_cap = kDevHtCapacity / std::max(1u, num_tiles);
            mode = 2u;
            approx_blocks = p.num_topk_blocks;
            attn_k_param = tile_cap;
            TrellisDedupArgs da{chunk_M, p.num_topk_blocks, p.topk_stride, m_off, tile_cap, m_tile, 0u, 0u};
            [enc setComputePipelineState:impl_->pso_dedup_small];
            [enc setBuffer:bTopk offset:topk_off atIndex:0];
            [enc setBuffer:impl_->unique_blocks_buf offset:0 atIndex:1];
            [enc setBuffer:impl_->unique_masks_buf offset:0 atIndex:2];
            [enc setBuffer:impl_->unique_count_buf offset:0 atIndex:3];
            [enc setBytes:&da length:sizeof(da) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(num_tiles, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            // Concurrent-safe barrier: attn reads unique_blocks/masks/count written by dedup_small.
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        } else {
            // Path 3: 32768-slot device lock-free hash dedup (global cross-tile dedup)
            mode = 3u;
            approx_blocks = p.num_topk_blocks;
            TrellisDedupArgs da{chunk_M, p.num_topk_blocks, p.topk_stride, m_off, kDevHtCapacity, m_tile, 0u, 0u};

            [enc setComputePipelineState:impl_->pso_dedup_dev_clear];
            [enc setBuffer:impl_->ht_keys_buf offset:0 atIndex:0];
            [enc setBuffer:impl_->ht_masks_buf offset:0 atIndex:1];
            [enc setBuffer:impl_->unique_count_buf offset:0 atIndex:2];
            [enc setBytes:&da length:sizeof(da) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(kDevHtCapacity / 256u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            const uint32_t total_refs = chunk_M * p.num_topk_blocks;
            [enc setComputePipelineState:impl_->pso_dedup_dev_insert];
            [enc setBuffer:bTopk offset:topk_off atIndex:0];
            [enc setBuffer:impl_->ht_keys_buf offset:0 atIndex:1];
            [enc setBuffer:impl_->ht_masks_buf offset:0 atIndex:2];
            [enc setBytes:&da length:sizeof(da) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((total_refs + 255u) / 256u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            [enc setComputePipelineState:impl_->pso_dedup_dev_compact];
            [enc setBuffer:impl_->ht_keys_buf offset:0 atIndex:0];
            [enc setBuffer:impl_->ht_masks_buf offset:0 atIndex:1];
            [enc setBuffer:impl_->unique_blocks_buf offset:0 atIndex:2];
            [enc setBuffer:impl_->unique_masks_buf offset:0 atIndex:3];
            [enc setBuffer:impl_->unique_count_buf offset:0 atIndex:4];
            [enc setBytes:&da length:sizeof(da) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(kDevHtCapacity / 256u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }

        const uint32_t base_tgs = num_tiles * h_kv;

        uint32_t num_splits = 1u;
        if (single_launch_prefill) {
            num_splits = 1u;
        } else if (p.force_splits > 0u) {
            num_splits = std::min(p.force_splits, impl_->cfg.max_splits);
        } else if (approx_blocks >= 32u) {
            // M5 Max 40-core wave-aligned split-K targets:
            //   M=1  (base=2):  target 128 TGs -> 64 splits (0.305 ms / 10L)
            //   M=4  (base=8):  target 160 TGs -> 20 splits (0.647 ms / 10L)
            //   M=16 (base=32): target 512 TGs -> 16 splits (2.05 ms / 10L)
            uint32_t target_tgs = (base_tgs <= 2u) ? 128u :
                                  ((base_tgs <= 8u) ? 160u : 512u);
            uint32_t target_sp = (target_tgs + base_tgs - 1u) / base_tgs;
            uint32_t max_by_blks = std::max(1u, approx_blocks / 8u);
            num_splits = std::min({target_sp, impl_->cfg.max_splits, max_by_blks});
        }
        num_splits = std::max(1u, num_splits);

        if (out_num_splits) *out_num_splits = num_splits;

        if (num_splits > 1u &&
            (chunk_M > impl_->cfg.max_batch_tokens ||
             p.scratch_m_offset > impl_->cfg.max_batch_tokens - chunk_M)) {
            throw std::out_of_range(
                "TrellisKvPool::encode_attention scratch_m_offset + chunk_M exceeds max_batch_tokens");
        }
        const uint64_t bind_po_off = (num_splits > 1u) ? partial_o_off : 0ull;
        const uint64_t bind_pml_off = (num_splits > 1u) ? partial_ml_off : 0ull;

        TrellisAttnArgs aa{
            chunk_M,
            p.num_q_heads,
            h_kv,
            p.kv_len,
            impl_->cfg.page_size,
            impl_->page_stride_words,
            num_splits,
            mode,
            attn_k_param,
            p.topk_stride,
            q_tok_stride,
            p.q_head_stride,
            gate_tok_stride,
            p.gate_head_stride,
            out_tok_stride,
            p.base_pos,
            (positions_buf != nullptr) ? 1u : 0u,
            (gate_buf != nullptr) ? 1u : 0u,
            m_off,
            p.scale
        };

        id<MTLComputePipelineState> attn_pso =
            (m_tile == 1u) ? impl_->pso_attn_m1 :
            ((m_tile == 2u) ? impl_->pso_attn_m2 : impl_->pso_attn_m4);
        [enc setComputePipelineState:attn_pso];
        [enc setBuffer:bQ offset:q_off atIndex:0];
        [enc setBuffer:bGate offset:(gate_buf ? gate_off : 0ull) atIndex:1];
        [enc setBuffer:impl_->pool_buf offset:k_layer_off atIndex:2];
        [enc setBuffer:impl_->pool_buf offset:v_layer_off atIndex:3];
        [enc setBuffer:impl_->lut_buf offset:0 atIndex:4];
        [enc setBuffer:bPT offset:page_table_off atIndex:5];
        [enc setBuffer:bPos offset:(positions_buf ? positions_off : 0ull) atIndex:6];
        [enc setBuffer:bTopk offset:(is_sparse ? topk_off : 0ull) atIndex:7];
        [enc setBuffer:impl_->unique_blocks_buf offset:0 atIndex:8];
        [enc setBuffer:impl_->unique_masks_buf offset:0 atIndex:9];
        [enc setBuffer:impl_->unique_count_buf offset:0 atIndex:10];
        [enc setBuffer:impl_->partial_o_buf offset:bind_po_off atIndex:11];
        [enc setBuffer:impl_->partial_ml_buf offset:bind_pml_off atIndex:12];
        [enc setBuffer:bOut offset:out_off atIndex:13];
        [enc setBytes:&aa length:sizeof(aa) atIndex:14];
        [enc dispatchThreadgroups:MTLSizeMake(h_kv, num_splits, num_tiles)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        if (num_splits > 1u && p.splitk_phase == 0u) {
            // Concurrent-safe barrier: reduce reads partial_o_buf & partial_ml_buf written by attn.
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            [enc setComputePipelineState:impl_->pso_reduce];
            [enc setBuffer:impl_->partial_o_buf offset:bind_po_off atIndex:0];
            [enc setBuffer:impl_->partial_ml_buf offset:bind_pml_off atIndex:1];
            [enc setBuffer:bGate offset:(gate_buf ? gate_off : 0ull) atIndex:2];
            [enc setBuffer:bOut offset:out_off atIndex:3];
            [enc setBytes:&aa length:sizeof(aa) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(p.num_q_heads, chunk_M, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    }
}

void TrellisKvPool::encode_decode_debug(
    void* mtl_encoder_raw,
    uint32_t layer,
    bool is_value,
    void* page_table_buf, uint64_t page_table_off,
    void* positions_buf, uint64_t positions_off,
    void* out_buf, uint64_t out_off,
    uint32_t M,
    uint32_t base_pos,
    bool apply_inv_fwht,
    bool out_is_f32
) const {
    if (M == 0u) return;
    if (layer >= impl_->cfg.num_layers) {
        throw std::out_of_range("TrellisKvPool::encode_decode_debug layer out of range");
    }

    const uint32_t h_kv = impl_->cfg.num_kv_heads;
    const uint64_t cache_off = static_cast<uint64_t>(
        is_value ? v_byte_offset(layer, 0u) : k_byte_offset(layer, 0u));

    TrellisDecodeArgs da{
        M,
        h_kv,
        impl_->cfg.page_size,
        impl_->page_stride_words,
        base_pos,
        (positions_buf != nullptr) ? 1u : 0u,
        apply_inv_fwht ? 1u : 0u,
        out_is_f32 ? 1u : 0u
    };

    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_encoder_raw;
    id<MTLBuffer> bPT = (__bridge id<MTLBuffer>)page_table_buf;
    id<MTLBuffer> bPos = positions_buf ? (__bridge id<MTLBuffer>)positions_buf : impl_->dummy_buf;
    id<MTLBuffer> bOut = (__bridge id<MTLBuffer>)out_buf;

    [enc setComputePipelineState:impl_->pso_decode];
    [enc setBuffer:impl_->pool_buf offset:cache_off atIndex:0];
    [enc setBuffer:impl_->lut_buf offset:0 atIndex:1];
    [enc setBuffer:bPT offset:page_table_off atIndex:2];
    [enc setBuffer:bPos offset:(positions_buf ? positions_off : 0ull) atIndex:3];
    [enc setBuffer:(out_is_f32 ? impl_->dummy_buf : bOut) offset:(out_is_f32 ? 0ull : out_off) atIndex:4];
    [enc setBuffer:(out_is_f32 ? bOut : impl_->dummy_buf) offset:(out_is_f32 ? out_off : 0ull) atIndex:5];
    [enc setBytes:&da length:sizeof(da) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(h_kv, M, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

} // namespace hm
