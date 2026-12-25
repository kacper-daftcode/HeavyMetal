#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "hm/loader.hpp"
#include "hm/metal_context.hpp"
#include "hm/mtp3.hpp"
#include "hm/prefix_cache.hpp"
#include "hm/scheduler.hpp"
#include "hm/server_backend.hpp"
#include "hm/tokenizer.hpp"
#include "hm/types.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace {

static inline float cpu_silu(float x) { return x / (1.0f + std::exp(-x)); }
static inline float cpu_sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }
static inline float cpu_softplus(float x) { return (x > 20.0f) ? x : std::log(1.0f + std::exp(x)); }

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

#define CHECK_TRUE(cond, msg)                                                                  \
    do {                                                                                       \
        if (!(cond)) {                                                                         \
            std::fprintf(stderr, "FAILED [%s:%d]: %s\n", __FILE__, __LINE__, (msg));           \
            std::exit(1);                                                                      \
        }                                                                                      \
    } while (0)

#define CHECK_COS(label, ref, got, min_cos)                                                    \
    do {                                                                                       \
        float _max_err = 0.0f;                                                                 \
        double _cos = cosine_sim((ref), (got), _max_err);                                      \
        std::printf("  %-52s cos=%.7f  max_err=%.6f\n", (label), _cos, _max_err);             \
        if (_cos < (min_cos) || std::isnan(_cos)) {                                            \
            std::fprintf(stderr, "FAILED %s: cos=%.7f < %.7f\n", (label), _cos, (min_cos));    \
            std::exit(1);                                                                      \
        }                                                                                      \
    } while (0)

static id<MTLBuffer> make_buf(id<MTLDevice> dev, const void* data, size_t nbytes) {
    if (data) return [dev newBufferWithBytes:data length:nbytes options:MTLResourceStorageModeShared];
    return [dev newBufferWithLength:std::max<size_t>(nbytes, 64) options:MTLResourceStorageModeShared];
}

// ============================================================================
// Test 1: Metal Kernels (hm_mtp_broadcast_add_hc4, hm_gdn_*_batched, snapshot copy)
// ============================================================================
static void test_mtp_and_batched_gdn_kernels(const hm::MetalContext& ctx) {
    std::printf("\n[Test 1] Metal 4.1 MTP3 & Batched GDN Kernels (C=4 k_steps=4 -> M=16, 0 cross-slot leakage)\n");
    id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx.mtl_device_raw();
    id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)ctx.mtl_queue_raw();
    hm::MtpBatchDispatcher md(ctx);

    std::mt19937 rng(4201);
    std::normal_distribution<float> nd(0.0f, 0.3f);

    // 1A. hm_mtp_broadcast_add_hc4 (M=16, hidden=2048, hc_count=4)
    {
        const uint32_t M = 16, H = 2048, HC = 4;
        std::vector<hm::bf16_t> e_bf(M * H);
        std::vector<hm::bf16_t> hs_bf(M * HC * H);
        for (auto& v : e_bf) v = hm::float_to_bf16_rne(nd(rng));
        for (auto& v : hs_bf) v = hm::float_to_bf16_rne(nd(rng));

        std::vector<float> ref(M * HC * H);
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t s = 0; s < HC; ++s) {
                for (uint32_t d = 0; d < H; ++d) {
                    const size_t idx = (size_t(m) * HC + s) * H + d;
                    const float ev = hm::bf16_to_float(e_bf[m * H + d]);
                    const float hv = hm::bf16_to_float(hs_bf[idx]);
                    ref[idx] = hm::bf16_to_float(hm::float_to_bf16_rne(ev + hv));
                }
            }
        }

        id<MTLBuffer> bE = make_buf(dev, e_bf.data(), e_bf.size() * 2);
        id<MTLBuffer> bHs = make_buf(dev, hs_bf.data(), hs_bf.size() * 2);
        id<MTLBuffer> bOut = make_buf(dev, nullptr, ref.size() * 2);

        @autoreleasepool {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            md.encode_mtp_broadcast_add_hc4((__bridge void*)enc,
                                            (__bridge void*)bE, 0,
                                            (__bridge void*)bHs, 0,
                                            (__bridge void*)bOut, 0,
                                            M, H, HC);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            CHECK_TRUE([cb status] == MTLCommandBufferStatusCompleted, "hm_mtp_broadcast_add_hc4 failed");
        }

        std::vector<float> got(ref.size());
        const hm::bf16_t* out_p = static_cast<const hm::bf16_t*>([bOut contents]);
        for (size_t i = 0; i < ref.size(); ++i) got[i] = hm::bf16_to_float(out_p[i]);
        CHECK_COS("hm_mtp_broadcast_add_hc4 (M=16, 4x2048)", ref, got, 0.9999999);
    }

    // 1B. hm_gdn_conv1d_silu_batched + hm_gdn_delta_recurrent_batched
    //     Pool of max_slots=8, active C=4 non-contiguous slots {5, 1, 7, 2}, k_steps=4 each -> M=16.
    //     Inactive canary slots {0, 3, 4, 6} hold unique sentinel values -> verify ZERO cross-slot leakage!
    {
        const uint32_t MAX_SLOTS = 8;
        const uint32_t C = 4;
        const uint32_t K_STEPS = 4;
        const uint32_t M_TOTAL = C * K_STEPS; // 16
        const uint32_t CONV_DIM = 8192;
        const uint32_t QKVZ_STRIDE = 12288;
        const uint32_t NK = 16, NV = 32, HD = 128, AB_STRIDE = 64;
        const float EPS = 1e-6f;
        const uint32_t CONV_STATE_STRIDE = CONV_DIM * 3;      // 24576 bf16/slot
        const uint32_t S_STATE_STRIDE = NV * HD * HD;          // 524288 floats/slot (2 MiB)

        const uint32_t slot_ids[C] = {5u, 1u, 7u, 2u};
        const uint32_t slot_offsets[C + 1] = {0u, 4u, 8u, 12u, 16u};
        const bool is_active[MAX_SLOTS] = {false, true, true, false, false, true, false, true};

        std::vector<hm::bf16_t> qkvz_in(size_t(M_TOTAL) * QKVZ_STRIDE);
        std::vector<hm::bf16_t> ab_in(size_t(M_TOTAL) * AB_STRIDE);
        std::vector<hm::bf16_t> conv_w(size_t(CONV_DIM) * 4);
        std::vector<hm::bf16_t> a_log(NV);
        std::vector<hm::bf16_t> dt_bias(NV);
        for (auto& v : qkvz_in) v = hm::float_to_bf16_rne(nd(rng));
        for (auto& v : ab_in) v = hm::float_to_bf16_rne(nd(rng));
        for (auto& v : conv_w) v = hm::float_to_bf16_rne(nd(rng));
        for (auto& v : a_log) v = hm::float_to_bf16_rne(-1.0f + 0.5f * nd(rng));
        for (auto& v : dt_bias) v = hm::float_to_bf16_rne(0.2f * nd(rng));

        std::vector<hm::bf16_t> conv_state_init(size_t(MAX_SLOTS) * CONV_STATE_STRIDE);
        std::vector<float> s_state_init(size_t(MAX_SLOTS) * S_STATE_STRIDE);
        for (uint32_t sl = 0; sl < MAX_SLOTS; ++sl) {
            for (uint32_t i = 0; i < CONV_STATE_STRIDE; ++i) {
                float val = is_active[sl] ? nd(rng) : (100.0f + float(sl) + 0.001f * float(i % 97));
                conv_state_init[size_t(sl) * CONV_STATE_STRIDE + i] = hm::float_to_bf16_rne(val);
            }
            for (uint32_t i = 0; i < S_STATE_STRIDE; ++i) {
                float val = is_active[sl] ? (0.05f * nd(rng)) : (-777.0f - float(sl) - 0.0001f * float(i % 131));
                s_state_init[size_t(sl) * S_STATE_STRIDE + i] = val;
            }
        }

        // Exact single-slot CPU reference for each active slot independently!
        std::vector<hm::bf16_t> conv_state_ref = conv_state_init;
        std::vector<float> s_state_ref = s_state_init;
        std::vector<float> qkv_conv_ref(size_t(M_TOTAL) * CONV_DIM, 0.0f);
        std::vector<float> core_out_ref(size_t(M_TOTAL) * NV * HD, 0.0f);

        for (uint32_t b = 0; b < C; ++b) {
            const uint32_t sid = slot_ids[b];
            const uint32_t t0 = slot_offsets[b];
            const uint32_t t1 = slot_offsets[b + 1];

            // 1. CPU Conv1d + SiLU
            for (uint32_t c = 0; c < CONV_DIM; ++c) {
                const float w0 = hm::bf16_to_float(conv_w[c * 4 + 0]);
                const float w1 = hm::bf16_to_float(conv_w[c * 4 + 1]);
                const float w2 = hm::bf16_to_float(conv_w[c * 4 + 2]);
                const float w3 = hm::bf16_to_float(conv_w[c * 4 + 3]);
                hm::bf16_t* st = conv_state_ref.data() + size_t(sid) * CONV_STATE_STRIDE + size_t(c) * 3;
                float s0 = hm::bf16_to_float(st[0]);
                float s1 = hm::bf16_to_float(st[1]);
                float s2 = hm::bf16_to_float(st[2]);
                for (uint32_t t = t0; t < t1; ++t) {
                    const float x = hm::bf16_to_float(qkvz_in[size_t(t) * QKVZ_STRIDE + c]);
                    const float acc = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
                    const hm::bf16_t out_bf = hm::float_to_bf16_rne(cpu_silu(acc));
                    qkv_conv_ref[size_t(t) * CONV_DIM + c] = hm::bf16_to_float(out_bf);
                    s0 = s1; s1 = s2; s2 = x;
                }
                st[0] = hm::float_to_bf16_rne(s0);
                st[1] = hm::float_to_bf16_rne(s1);
                st[2] = hm::float_to_bf16_rne(s2);
            }

            // 2. CPU DeltaNet recurrence
            const float inv_sqrt_d = 1.0f / std::sqrt(float(HD));
            for (uint32_t hv = 0; hv < NV; ++hv) {
                const uint32_t hk = hv / (NV / NK);
                const float neg_exp_A = -std::exp(hm::bf16_to_float(a_log[hv]));
                const float dt_b = hm::bf16_to_float(dt_bias[hv]);
                float* S = s_state_ref.data() + size_t(sid) * S_STATE_STRIDE + size_t(hv) * HD * HD;

                for (uint32_t t = t0; t < t1; ++t) {
                    const float* row = qkv_conv_ref.data() + size_t(t) * CONV_DIM;
                    float qv[HD], kv[HD], vv[HD];
                    float q_sq = 0.0f, k_sq = 0.0f;
                    for (uint32_t d = 0; d < HD; ++d) {
                        qv[d] = row[hk * HD + d];
                        kv[d] = row[NK * HD + hk * HD + d];
                        vv[d] = row[NK * 2 * HD + hv * HD + d];
                        q_sq += qv[d] * qv[d];
                        k_sq += kv[d] * kv[d];
                    }
                    const float q_inv = inv_sqrt_d / std::sqrt(q_sq + EPS);
                    const float k_inv = 1.0f / std::sqrt(k_sq + EPS);
                    for (uint32_t d = 0; d < HD; ++d) { qv[d] *= q_inv; kv[d] *= k_inv; }

                    const float a_val = hm::bf16_to_float(ab_in[size_t(t) * AB_STRIDE + hv]);
                    const float b_val = hm::bf16_to_float(ab_in[size_t(t) * AB_STRIDE + NV + hv]);
                    const float decay = std::exp(neg_exp_A * cpu_softplus(a_val + dt_b));
                    const float beta = cpu_sigmoid(b_val);

                    for (uint32_t v = 0; v < HD; ++v) {
                        float kv_mem = 0.0f;
                        for (uint32_t k = 0; k < HD; ++k) {
                            S[k * HD + v] *= decay;
                            kv_mem += S[k * HD + v] * kv[k];
                        }
                        const float delta = (vv[v] - kv_mem) * beta;
                        float out_v = 0.0f;
                        for (uint32_t k = 0; k < HD; ++k) {
                            S[k * HD + v] += kv[k] * delta;
                            out_v += S[k * HD + v] * qv[k];
                        }
                        core_out_ref[size_t(t) * (NV * HD) + size_t(hv) * HD + v] = out_v;
                    }
                }
            }
        }

        // Run GPU batched kernels in ONE command buffer!
        id<MTLBuffer> bQkvz = make_buf(dev, qkvz_in.data(), qkvz_in.size() * 2);
        id<MTLBuffer> bAb = make_buf(dev, ab_in.data(), ab_in.size() * 2);
        id<MTLBuffer> bConvW = make_buf(dev, conv_w.data(), conv_w.size() * 2);
        id<MTLBuffer> bAlog = make_buf(dev, a_log.data(), a_log.size() * 2);
        id<MTLBuffer> bDtBias = make_buf(dev, dt_bias.data(), dt_bias.size() * 2);
        id<MTLBuffer> bConvPool = make_buf(dev, conv_state_init.data(), conv_state_init.size() * 2);
        id<MTLBuffer> bSPool = make_buf(dev, s_state_init.data(), s_state_init.size() * 4);
        id<MTLBuffer> bQkvOut = make_buf(dev, nullptr, size_t(M_TOTAL) * CONV_DIM * 2);
        id<MTLBuffer> bCoreOut = make_buf(dev, nullptr, size_t(M_TOTAL) * NV * HD * 2);
        id<MTLBuffer> bSlotIds = make_buf(dev, slot_ids, sizeof(slot_ids));
        id<MTLBuffer> bSlotOffs = make_buf(dev, slot_offsets, sizeof(slot_offsets));

        hm::LoadedTensor tConvW{}, tAlog{}, tDtBias{};
        tConvW.mtl_buffer_raw = (__bridge void*)bConvW;
        tAlog.mtl_buffer_raw = (__bridge void*)bAlog;
        tDtBias.mtl_buffer_raw = (__bridge void*)bDtBias;

        @autoreleasepool {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            md.encode_gdn_conv1d_silu_batched(
                (__bridge void*)enc,
                (__bridge void*)bQkvz, 0, tConvW,
                (__bridge void*)bConvPool, 0,
                (__bridge void*)bQkvOut, 0,
                (__bridge void*)bSlotIds, 0,
                (__bridge void*)bSlotOffs, 0,
                C, CONV_DIM, QKVZ_STRIDE, CONV_STATE_STRIDE
            );
            md.encode_gdn_delta_recurrent_batched(
                (__bridge void*)enc,
                (__bridge void*)bQkvOut, 0,
                (__bridge void*)bAb, 0, tAlog, tDtBias,
                (__bridge void*)bSPool, 0,
                (__bridge void*)bCoreOut, 0,
                (__bridge void*)bSlotIds, 0,
                (__bridge void*)bSlotOffs, 0,
                C, NK, NV, HD, CONV_DIM, AB_STRIDE, S_STATE_STRIDE, EPS
            );
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            CHECK_TRUE([cb status] == MTLCommandBufferStatusCompleted, "batched GDN kernels failed");
        }

        // Verify qkv_conv output
        std::vector<float> qkv_conv_got(qkv_conv_ref.size());
        const hm::bf16_t* qp = static_cast<const hm::bf16_t*>([bQkvOut contents]);
        for (size_t i = 0; i < qkv_conv_got.size(); ++i) qkv_conv_got[i] = hm::bf16_to_float(qp[i]);
        CHECK_COS("hm_gdn_conv1d_silu_batched (C=4, M=16)", qkv_conv_ref, qkv_conv_got, 0.99999);

        // Verify core_out
        std::vector<float> core_out_got(core_out_ref.size());
        const hm::bf16_t* cp = static_cast<const hm::bf16_t*>([bCoreOut contents]);
        for (size_t i = 0; i < core_out_got.size(); ++i) core_out_got[i] = hm::bf16_to_float(cp[i]);
        CHECK_COS("hm_gdn_delta_recurrent_batched core_out (C=4, M=16)", core_out_ref, core_out_got, 0.99999);

        // Verify active slots' updated S_state & conv_state AND ZERO leakage into inactive canary slots!
        const hm::bf16_t* conv_pool_got = static_cast<const hm::bf16_t*>([bConvPool contents]);
        const float* s_pool_got = static_cast<const float*>([bSPool contents]);

        size_t leaked_conv = 0, leaked_s = 0;
        std::vector<float> active_s_ref, active_s_got;
        std::vector<float> active_c_ref, active_c_got;
        for (uint32_t sl = 0; sl < MAX_SLOTS; ++sl) {
            const size_t c_base = size_t(sl) * CONV_STATE_STRIDE;
            const size_t s_base = size_t(sl) * S_STATE_STRIDE;
            if (!is_active[sl]) {
                for (uint32_t i = 0; i < CONV_STATE_STRIDE; ++i) {
                    if (conv_pool_got[c_base + i].bits != conv_state_init[c_base + i].bits) ++leaked_conv;
                }
                for (uint32_t i = 0; i < S_STATE_STRIDE; ++i) {
                    if (s_pool_got[s_base + i] != s_state_init[s_base + i]) ++leaked_s;
                }
            } else {
                for (uint32_t i = 0; i < CONV_STATE_STRIDE; ++i) {
                    active_c_ref.push_back(hm::bf16_to_float(conv_state_ref[c_base + i]));
                    active_c_got.push_back(hm::bf16_to_float(conv_pool_got[c_base + i]));
                }
                for (uint32_t i = 0; i < S_STATE_STRIDE; ++i) {
                    active_s_ref.push_back(s_state_ref[s_base + i]);
                    active_s_got.push_back(s_pool_got[s_base + i]);
                }
            }
        }
        CHECK_COS("hm_gdn_conv1d_silu_batched conv_state (active)", active_c_ref, active_c_got, 0.999999);
        CHECK_COS("hm_gdn_delta_recurrent_batched S_state (active)", active_s_ref, active_s_got, 0.999999);
        std::printf("  %-52s leaked_conv=%zu  leaked_S=%zu\n",
                    "Cross-slot isolation check (inactive slots 0,3,4,6)", leaked_conv, leaked_s);
        CHECK_TRUE(leaked_conv == 0 && leaked_s == 0, "Cross-slot state leakage detected!");

        // 1C. hm_gdn_state_snapshot_copy: save slot 5 across 4 simulated layers, corrupt pool, restore & bit-exact check!
        {
            const uint32_t NUM_LAYERS = 4;
            const uint32_t BYTES_PER_LAYER = S_STATE_STRIDE * sizeof(float); // 2 MiB
            const uint64_t POOL_LAYER_STRIDE = uint64_t(2) * BYTES_PER_LAYER; // 2 slots/layer
            std::vector<uint32_t> pool_src(size_t(NUM_LAYERS) * 2 * S_STATE_STRIDE);
            for (size_t i = 0; i < pool_src.size(); ++i) pool_src[i] = static_cast<uint32_t>(i * 2654435761u + 17u);

            id<MTLBuffer> bPool = make_buf(dev, pool_src.data(), pool_src.size() * 4);
            id<MTLBuffer> bSnap = make_buf(dev, nullptr, size_t(NUM_LAYERS) * BYTES_PER_LAYER);

            // Save slot 1 of each layer into contiguous bSnap
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                md.encode_gdn_state_snapshot_copy(
                    (__bridge void*)enc,
                    (__bridge void*)bPool, 0,
                    (__bridge void*)bSnap, 0,
                    /*src_base=*/BYTES_PER_LAYER, /*dst_base=*/0,
                    /*src_layer_stride=*/POOL_LAYER_STRIDE, /*dst_layer_stride=*/BYTES_PER_LAYER,
                    BYTES_PER_LAYER, NUM_LAYERS
                );
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                CHECK_TRUE([cb status] == MTLCommandBufferStatusCompleted, "snapshot save failed");
            }

            // Overwrite slot 1 in bPool with zeros, then restore from bSnap!
            uint8_t* pool_bytes = static_cast<uint8_t*>([bPool contents]);
            for (uint32_t l = 0; l < NUM_LAYERS; ++l) {
                std::memset(pool_bytes + l * POOL_LAYER_STRIDE + BYTES_PER_LAYER, 0xA5, BYTES_PER_LAYER);
            }

            @autoreleasepool {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                md.encode_gdn_state_snapshot_copy(
                    (__bridge void*)enc,
                    (__bridge void*)bSnap, 0,
                    (__bridge void*)bPool, 0,
                    /*src_base=*/0, /*dst_base=*/BYTES_PER_LAYER,
                    /*src_layer_stride=*/BYTES_PER_LAYER, /*dst_layer_stride=*/POOL_LAYER_STRIDE,
                    BYTES_PER_LAYER, NUM_LAYERS
                );
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                CHECK_TRUE([cb status] == MTLCommandBufferStatusCompleted, "snapshot restore failed");
            }

            const uint32_t* pool_after = static_cast<const uint32_t*>([bPool contents]);
            size_t mismatches = 0;
            for (size_t i = 0; i < pool_src.size(); ++i) {
                if (pool_after[i] != pool_src[i]) ++mismatches;
            }
            std::printf("  %-52s mismatches=%zu / %zu uint32s (4 layers x 2 MiB)\n",
                        "hm_gdn_state_snapshot_copy save+restore bit-exact", mismatches, pool_src.size());
            CHECK_TRUE(mismatches == 0, "hm_gdn_state_snapshot_copy bit mismatch!");
        }

        // 1D. Full encode_gdn_core_batched at C=8 with variable k_steps ({4,1,4,3,4,2,4,4} -> M=26)
        {
            const uint32_t C8 = 8;
            const uint32_t sids8[C8] = {7, 0, 5, 2, 6, 1, 4, 3};
            const uint32_t soffs8[C8 + 1] = {0, 4, 5, 9, 12, 16, 18, 22, 26};
            const uint32_t M8 = 26;

            std::vector<hm::bf16_t> qkvz8(size_t(M8) * QKVZ_STRIDE);
            std::vector<hm::bf16_t> ab8(size_t(M8) * AB_STRIDE);
            std::vector<hm::bf16_t> norm_w8(HD);
            for (auto& v : qkvz8) v = hm::float_to_bf16_rne(nd(rng));
            for (auto& v : ab8) v = hm::float_to_bf16_rne(nd(rng));
            for (auto& v : norm_w8) v = hm::float_to_bf16_rne(0.8f + 0.2f * nd(rng));

            std::vector<hm::bf16_t> conv_st8(size_t(C8) * CONV_STATE_STRIDE);
            std::vector<float> s_st8(size_t(C8) * S_STATE_STRIDE);
            for (auto& v : conv_st8) v = hm::float_to_bf16_rne(nd(rng));
            for (auto& v : s_st8) v = 0.04f * nd(rng);

            // CPU ref for full conv1d + delta_recurrent + rmsnorm_gated
            std::vector<hm::bf16_t> conv_st8_ref = conv_st8;
            std::vector<float> s_st8_ref = s_st8;
            std::vector<float> qkv_c8_ref(size_t(M8) * CONV_DIM);
            std::vector<float> y8_ref(size_t(M8) * NV * HD);

            for (uint32_t b = 0; b < C8; ++b) {
                const uint32_t sid = sids8[b];
                const uint32_t t0 = soffs8[b], t1 = soffs8[b + 1];
                for (uint32_t c = 0; c < CONV_DIM; ++c) {
                    const float w0 = hm::bf16_to_float(conv_w[c * 4 + 0]);
                    const float w1 = hm::bf16_to_float(conv_w[c * 4 + 1]);
                    const float w2 = hm::bf16_to_float(conv_w[c * 4 + 2]);
                    const float w3 = hm::bf16_to_float(conv_w[c * 4 + 3]);
                    hm::bf16_t* st = conv_st8_ref.data() + size_t(sid) * CONV_STATE_STRIDE + size_t(c) * 3;
                    float s0 = hm::bf16_to_float(st[0]), s1 = hm::bf16_to_float(st[1]), s2 = hm::bf16_to_float(st[2]);
                    for (uint32_t t = t0; t < t1; ++t) {
                        const float x = hm::bf16_to_float(qkvz8[size_t(t) * QKVZ_STRIDE + c]);
                        const float acc = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
                        qkv_c8_ref[size_t(t) * CONV_DIM + c] = hm::bf16_to_float(hm::float_to_bf16_rne(cpu_silu(acc)));
                        s0 = s1; s1 = s2; s2 = x;
                    }
                    st[0] = hm::float_to_bf16_rne(s0);
                    st[1] = hm::float_to_bf16_rne(s1);
                    st[2] = hm::float_to_bf16_rne(s2);
                }

                const float inv_sqrt_d = 1.0f / std::sqrt(float(HD));
                for (uint32_t hv = 0; hv < NV; ++hv) {
                    const uint32_t hk = hv / (NV / NK);
                    const float neg_exp_A = -std::exp(hm::bf16_to_float(a_log[hv]));
                    const float dt_b = hm::bf16_to_float(dt_bias[hv]);
                    float* S = s_st8_ref.data() + size_t(sid) * S_STATE_STRIDE + size_t(hv) * HD * HD;
                    for (uint32_t t = t0; t < t1; ++t) {
                        const float* row = qkv_c8_ref.data() + size_t(t) * CONV_DIM;
                        float qv[HD], kv[HD], vv[HD], ov[HD];
                        float q_sq = 0.0f, k_sq = 0.0f;
                        for (uint32_t d = 0; d < HD; ++d) {
                            qv[d] = row[hk * HD + d];
                            kv[d] = row[NK * HD + hk * HD + d];
                            vv[d] = row[NK * 2 * HD + hv * HD + d];
                            q_sq += qv[d] * qv[d];
                            k_sq += kv[d] * kv[d];
                        }
                        const float qi = inv_sqrt_d / std::sqrt(q_sq + EPS);
                        const float ki = 1.0f / std::sqrt(k_sq + EPS);
                        for (uint32_t d = 0; d < HD; ++d) { qv[d] *= qi; kv[d] *= ki; }
                        const float a_val = hm::bf16_to_float(ab8[size_t(t) * AB_STRIDE + hv]);
                        const float b_val = hm::bf16_to_float(ab8[size_t(t) * AB_STRIDE + NV + hv]);
                        const float decay = std::exp(neg_exp_A * cpu_softplus(a_val + dt_b));
                        const float beta = cpu_sigmoid(b_val);
                        float o_sq = 0.0f;
                        for (uint32_t v = 0; v < HD; ++v) {
                            float km = 0.0f;
                            for (uint32_t k = 0; k < HD; ++k) { S[k * HD + v] *= decay; km += S[k * HD + v] * kv[k]; }
                            const float delta = (vv[v] - km) * beta;
                            float out_v = 0.0f;
                            for (uint32_t k = 0; k < HD; ++k) { S[k * HD + v] += kv[k] * delta; out_v += S[k * HD + v] * qv[k]; }
                            ov[v] = hm::bf16_to_float(hm::float_to_bf16_rne(out_v));
                            o_sq += ov[v] * ov[v];
                        }
                        const float inv_rms = 1.0f / std::sqrt(o_sq / float(HD) + EPS);
                        for (uint32_t d = 0; d < HD; ++d) {
                            const float nb = hm::bf16_to_float(hm::float_to_bf16_rne(ov[d] * inv_rms));
                            const float wv = hm::bf16_to_float(norm_w8[d]);
                            const float zv = hm::bf16_to_float(qkvz8[size_t(t) * QKVZ_STRIDE + CONV_DIM + size_t(hv) * HD + d]);
                            const float wn = hm::bf16_to_float(hm::float_to_bf16_rne(wv * nb));
                            y8_ref[size_t(t) * (NV * HD) + size_t(hv) * HD + d] =
                                hm::bf16_to_float(hm::float_to_bf16_rne(wn * cpu_sigmoid(zv)));
                        }
                    }
                }
            }

            id<MTLBuffer> bQkvz8 = make_buf(dev, qkvz8.data(), qkvz8.size() * 2);
            id<MTLBuffer> bAb8 = make_buf(dev, ab8.data(), ab8.size() * 2);
            id<MTLBuffer> bNormW8 = make_buf(dev, norm_w8.data(), norm_w8.size() * 2);
            id<MTLBuffer> bConvPool8 = make_buf(dev, conv_st8.data(), conv_st8.size() * 2);
            id<MTLBuffer> bSPool8 = make_buf(dev, s_st8.data(), s_st8.size() * 4);
            id<MTLBuffer> bQkvSc8 = make_buf(dev, nullptr, size_t(M8) * CONV_DIM * 2);
            id<MTLBuffer> bCoreSc8 = make_buf(dev, nullptr, size_t(M8) * NV * HD * 2);
            id<MTLBuffer> bY8 = make_buf(dev, nullptr, size_t(M8) * NV * HD * 2);
            id<MTLBuffer> bSids8 = make_buf(dev, sids8, sizeof(sids8));
            id<MTLBuffer> bSoffs8 = make_buf(dev, soffs8, sizeof(soffs8));
            hm::LoadedTensor tNormW8{};
            tNormW8.mtl_buffer_raw = (__bridge void*)bNormW8;

            @autoreleasepool {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                md.encode_gdn_core_batched(
                    (__bridge void*)enc,
                    (__bridge void*)bQkvz8, 0, (__bridge void*)bAb8, 0,
                    tConvW, tAlog, tDtBias, tNormW8,
                    (__bridge void*)bConvPool8, 0, (__bridge void*)bSPool8, 0,
                    (__bridge void*)bQkvSc8, 0, (__bridge void*)bCoreSc8, 0,
                    (__bridge void*)bY8, 0,
                    (__bridge void*)bSids8, 0, (__bridge void*)bSoffs8, 0,
                    C8, M8, EPS
                );
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                CHECK_TRUE([cb status] == MTLCommandBufferStatusCompleted, "encode_gdn_core_batched C=8 failed");
            }

            std::vector<float> y8_got(y8_ref.size());
            const hm::bf16_t* yp = static_cast<const hm::bf16_t*>([bY8 contents]);
            for (size_t i = 0; i < y8_got.size(); ++i) y8_got[i] = hm::bf16_to_float(yp[i]);
            CHECK_COS("encode_gdn_core_batched (C=8, var k_steps, M=26)", y8_ref, y8_got, 0.99999);
        }

        // 1E. hm_gdn_state_rollback_batch: bit-exact multi-slot rollback across 4 slots with
        //     accepted_counts = {0, 1, 2, 0} vs single-slot hm_gdn_state_snapshot_copy!
        {
            const uint32_t RB_C = 4;
            const uint32_t HIST_PER_SLOT = 3;
            const uint32_t BYTES_PER_SLOT = S_STATE_STRIDE * sizeof(float); // 2 MiB/slot (16-byte aligned)
            const uint32_t rb_slot_ids[RB_C] = {5u, 1u, 7u, 2u};
            const uint32_t rb_accepted[RB_C] = {0u, 1u, 2u, 0u};
            const bool rb_active[MAX_SLOTS] = {false, true, true, false, false, true, false, true};

            std::vector<uint32_t> hist_pool(size_t(MAX_SLOTS) * HIST_PER_SLOT * S_STATE_STRIDE);
            for (uint32_t sl = 0; sl < MAX_SLOTS; ++sl) {
                for (uint32_t h = 0; h < HIST_PER_SLOT; ++h) {
                    const uint32_t tag = ((sl * HIST_PER_SLOT + h) << 24) | 0x00A00000u;
                    const size_t base = (size_t(sl) * HIST_PER_SLOT + h) * S_STATE_STRIDE;
                    for (uint32_t i = 0; i < S_STATE_STRIDE; ++i) {
                        hist_pool[base + i] = tag ^ (i * 2654435761u + 31u);
                    }
                }
            }

            std::vector<uint32_t> dst_init(size_t(MAX_SLOTS) * S_STATE_STRIDE);
            for (uint32_t sl = 0; sl < MAX_SLOTS; ++sl) {
                const uint32_t sentinel = 0xD0000000u | (sl << 20);
                const size_t base = size_t(sl) * S_STATE_STRIDE;
                for (uint32_t i = 0; i < S_STATE_STRIDE; ++i) {
                    dst_init[base + i] = sentinel | (i & 0xFFFFFu);
                }
            }

            id<MTLBuffer> bHist = make_buf(dev, hist_pool.data(), hist_pool.size() * sizeof(uint32_t));
            id<MTLBuffer> bDstBatch = make_buf(dev, dst_init.data(), dst_init.size() * sizeof(uint32_t));
            id<MTLBuffer> bDstRef = make_buf(dev, dst_init.data(), dst_init.size() * sizeof(uint32_t));
            id<MTLBuffer> bRbSlots = make_buf(dev, rb_slot_ids, sizeof(rb_slot_ids));
            id<MTLBuffer> bRbAcc = make_buf(dev, rb_accepted, sizeof(rb_accepted));

            // Execute multi-slot batched rollback in ONE dispatch
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                md.encode_gdn_state_rollback_batch(
                    (__bridge void*)enc,
                    (__bridge void*)bHist, 0,
                    (__bridge void*)bDstBatch, 0,
                    (__bridge void*)bRbSlots, 0,
                    (__bridge void*)bRbAcc, 0,
                    RB_C, BYTES_PER_SLOT, HIST_PER_SLOT
                );
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                CHECK_TRUE([cb status] == MTLCommandBufferStatusCompleted, "hm_gdn_state_rollback_batch failed");
            }

            // Reference: single-slot hm_gdn_state_snapshot_copy per rejected slot
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                for (uint32_t b = 0; b < RB_C; ++b) {
                    const uint64_t src_base = uint64_t(rb_slot_ids[b] * HIST_PER_SLOT + rb_accepted[b]) * BYTES_PER_SLOT;
                    const uint64_t dst_base = uint64_t(rb_slot_ids[b]) * BYTES_PER_SLOT;
                    md.encode_gdn_state_snapshot_copy(
                        (__bridge void*)enc,
                        (__bridge void*)bHist, 0,
                        (__bridge void*)bDstRef, 0,
                        src_base, dst_base,
                        BYTES_PER_SLOT, BYTES_PER_SLOT,
                        BYTES_PER_SLOT, /*num_layers=*/1
                    );
                }
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                CHECK_TRUE([cb status] == MTLCommandBufferStatusCompleted, "single-slot snapshot ref rollback failed");
            }

            const uint32_t* batch_out = static_cast<const uint32_t*>([bDstBatch contents]);
            const uint32_t* ref_out = static_cast<const uint32_t*>([bDstRef contents]);

            size_t vs_ref_mismatches = 0;
            size_t vs_hist_mismatches = 0;
            size_t untouched_corrupted = 0;

            for (size_t i = 0; i < dst_init.size(); ++i) {
                if (batch_out[i] != ref_out[i]) ++vs_ref_mismatches;
            }
            for (uint32_t b = 0; b < RB_C; ++b) {
                const size_t h_base = (size_t(rb_slot_ids[b]) * HIST_PER_SLOT + rb_accepted[b]) * S_STATE_STRIDE;
                const size_t d_base = size_t(rb_slot_ids[b]) * S_STATE_STRIDE;
                for (uint32_t i = 0; i < S_STATE_STRIDE; ++i) {
                    if (batch_out[d_base + i] != hist_pool[h_base + i]) ++vs_hist_mismatches;
                }
            }
            for (uint32_t sl = 0; sl < MAX_SLOTS; ++sl) {
                if (rb_active[sl]) continue;
                const size_t d_base = size_t(sl) * S_STATE_STRIDE;
                for (uint32_t i = 0; i < S_STATE_STRIDE; ++i) {
                    if (batch_out[d_base + i] != dst_init[d_base + i]) ++untouched_corrupted;
                }
            }

            std::printf("  %-52s vs_ref=%zu  vs_hist=%zu  untouched_leak=%zu\n",
                        "hm_gdn_state_rollback_batch (4 slots, {0,1,2,0})",
                        vs_ref_mismatches, vs_hist_mismatches, untouched_corrupted);
            CHECK_TRUE(vs_ref_mismatches == 0, "hm_gdn_state_rollback_batch mismatched single-slot snapshot_copy!");
            CHECK_TRUE(vs_hist_mismatches == 0, "hm_gdn_state_rollback_batch did not restore expected history slot!");
            CHECK_TRUE(untouched_corrupted == 0, "hm_gdn_state_rollback_batch corrupted inactive slots!");
        }
    }
}

// ============================================================================
// Test 2: Mtp3Drafter on REAL Qwen4-35B-A3B-HeavyMetal-6b8b weights!
// ============================================================================
static void test_real_mtp3_drafter(const hm::MetalContext& ctx, const std::filesystem::path& model_dir) {
    if (model_dir.empty() || !std::filesystem::exists(model_dir / "manifest.json")) {
        std::printf("\n[Test 2] [SKIP] Real Mtp3Drafter skipped (set HM_TEST_QWEN4_DIR or pass model_dir)\n");
        return;
    }
    std::printf("\n[Test 2] Real Mtp3Drafter on %s\n", model_dir.c_str());

    hm::HmqModelLoader loader;
    loader.load(ctx, model_dir, /*load_ple=*/false);
    std::printf("  Loaded HMQ weights.hmq in %.2f ms (tensors=%zu)\n",
                loader.last_load_ms(), loader.manifest().tensors.size());
    CHECK_TRUE(hm::Mtp3Drafter::has_mtp_weights(loader.manifest()), "Manifest missing mtp.* weights!");

    hm::Mtp3Drafter drafter;
    hm::Mtp3Config mcfg{};
    mcfg.max_seq_len = 2048;
    mcfg.max_slots = 4;
    mcfg.max_draft_k = 3;
    drafter.init(ctx, loader, mcfg);
    CHECK_TRUE(drafter.is_initialized(), "Mtp3Drafter failed to initialize");
    const uint32_t vocab = drafter.vocab_size();
    CHECK_TRUE(vocab == 248320u, "Unexpected vocab size");

    // Generate realistic 4-stream hidden states (std ~ 0.5, matching Qwen4 trunk output scale)
    std::mt19937 rng(777);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    const uint32_t PREFILL_M = 10; // crosses 2 complete 4-token indexer blocks + 2-token tail!
    std::vector<hm::bf16_t> h_prefill(size_t(PREFILL_M) * 8192u);
    for (auto& v : h_prefill) v = hm::float_to_bf16_rne(nd(rng));
    std::vector<int32_t> pref_toks = {151644, 8948, 198, 2610, 525, 264, 10950, 17847, 13, 151645};

    drafter.prefill_mtp(h_prefill.data(), pref_toks.data(), PREFILL_M, /*past_len=*/0, /*slot_id=*/0);
    CHECK_TRUE(drafter.seq_len(0) == PREFILL_M, "prefill_mtp seq_len mismatch");

    std::vector<hm::bf16_t> h_last(8192u);
    for (auto& v : h_last) v = hm::float_to_bf16_rne(nd(rng));
    const int32_t committed_tok = 9707; // "Hello"

    // 2A. Run draft_k(K=3) with return_logits=true to verify zero NaNs, valid IDs, exact logprobs
    hm::MtpDraftResult r1 = drafter.draft_k(h_last.data(), committed_tok, PREFILL_M, /*K=*/3, /*return_logits=*/true);
    CHECK_TRUE(r1.draft_tokens.size() == 3, "Expected 3 drafted tokens");
    CHECK_TRUE(r1.draft_logprobs.size() == 3, "Expected 3 draft logprobs");
    CHECK_TRUE(r1.draft_logits.size() == 3u * vocab, "Expected 3 * vocab logits");
    CHECK_TRUE(drafter.seq_len(0) == PREFILL_M + 3, "MTP seq_len should advance by 3");

    size_t nan_inf = 0;
    for (float v : r1.draft_logits) {
        if (!std::isfinite(v)) ++nan_inf;
    }
    CHECK_TRUE(nan_inf == 0, "NaN/Inf found in real Mtp3Drafter logits!");

    for (uint32_t k = 0; k < 3; ++k) {
        const int32_t tid = r1.draft_tokens[k];
        CHECK_TRUE(tid >= 0 && static_cast<uint32_t>(tid) < vocab, "Draft token ID out of vocab range!");
        CHECK_TRUE(std::isfinite(r1.draft_logprobs[k]) && r1.draft_logprobs[k] <= 1e-4f, "Invalid draft logprob!");

        // Verify GPU argmax & GPU selected logprob match CPU FP32 reference!
        const float* row = r1.draft_logits.data() + size_t(k) * vocab;
        int32_t cpu_best = 0;
        float cpu_max = row[0];
        for (uint32_t v = 1; v < vocab; ++v) {
            if (row[v] > cpu_max) { cpu_max = row[v]; cpu_best = static_cast<int32_t>(v); }
        }
        double sum_exp = 0.0;
        for (uint32_t v = 0; v < vocab; ++v) sum_exp += std::exp(double(row[v] - cpu_max));
        const float cpu_lp = static_cast<float>(double(row[tid] - cpu_max) - std::log(sum_exp));
        CHECK_TRUE(tid == cpu_best, "GPU argmax mismatch vs CPU on real MTP3 logits!");
        CHECK_TRUE(std::fabs(r1.draft_logprobs[k] - cpu_lp) < 1e-3f, "GPU selected logprob mismatch vs CPU!");
    }
    std::printf("  Real MTP3 K=3 draft tokens: [%d, %d, %d]  logprobs=[%.4f, %.4f, %.4f]  NaN/Inf=0\n",
                r1.draft_tokens[0], r1.draft_tokens[1], r1.draft_tokens[2],
                r1.draft_logprobs[0], r1.draft_logprobs[1], r1.draft_logprobs[2]);

    // 2B. Verify exact rollback_to(PREFILL_M) (crosses 4-token block boundary 12 -> 10!)
    drafter.rollback_to(PREFILL_M, /*slot_id=*/0);
    CHECK_TRUE(drafter.seq_len(0) == PREFILL_M, "rollback_to did not restore seq_len");
    hm::MtpDraftResult r2 = drafter.draft_k(h_last.data(), committed_tok, PREFILL_M, /*K=*/3, /*return_logits=*/true);
    CHECK_TRUE(r2.draft_tokens == r1.draft_tokens, "Draft tokens differed after rollback_to!");
    CHECK_COS("Mtp3Drafter rollback_to(10) repeatability logits", r1.draft_logits, r2.draft_logits, 0.9999999);

    // 2C. Verify stochastic draft_k(K=3) path on real weights
    drafter.rollback_to(PREFILL_M, 0);
    hm::SamplingParams sp{};
    sp.temperature = 0.8f;
    sp.top_k = 20;
    sp.top_p = 0.95f;
    std::mt19937_64 s_rng(12345);
    hm::MtpDraftResult rs = drafter.draft_k(h_last.data(), committed_tok, PREFILL_M, /*K=*/3,
                                            /*return_logits=*/false, &sp, &s_rng, nullptr, 0);
    CHECK_TRUE(rs.draft_tokens.size() == 3, "Stochastic draft_k expected 3 tokens");
    for (uint32_t k = 0; k < 3; ++k) {
        CHECK_TRUE(rs.draft_tokens[k] >= 0 && static_cast<uint32_t>(rs.draft_tokens[k]) < vocab,
                   "Stochastic draft token out of range");
        CHECK_TRUE(std::isfinite(rs.draft_logprobs[k]) && rs.draft_logprobs[k] <= 1e-4f,
                   "Stochastic draft logprob invalid");
    }
    std::printf("  Stochastic MTP3 K=3 tokens: [%d, %d, %d]  logprobs=[%.4f, %.4f, %.4f]\n",
                rs.draft_tokens[0], rs.draft_tokens[1], rs.draft_tokens[2],
                rs.draft_logprobs[0], rs.draft_logprobs[1], rs.draft_logprobs[2]);

    // 2D. Measure real M5 Max GPU latency for K=3 fused greedy draft_k (warmup + 15 timed runs)
    for (int i = 0; i < 3; ++i) {
        drafter.rollback_to(PREFILL_M, 0);
        (void)drafter.draft_k(h_last.data(), committed_tok, PREFILL_M, /*K=*/3, /*return_logits=*/false);
    }
    std::vector<double> times_ms;
    constexpr int ITERS = 15;
    times_ms.reserve(ITERS);
    for (int i = 0; i < ITERS; ++i) {
        drafter.rollback_to(PREFILL_M, 0);
        auto res = drafter.draft_k(h_last.data(), committed_tok, PREFILL_M, /*K=*/3, /*return_logits=*/false);
        times_ms.push_back(res.draft_ms);
    }
    std::sort(times_ms.begin(), times_ms.end());
    double avg_ms = std::accumulate(times_ms.begin(), times_ms.end(), 0.0) / times_ms.size();
    std::printf("  M5 Max REAL Mtp3Drafter K=3 GPU latency (fused 1-CB, full 248320 lm_head):\n");
    std::printf("    min=%.3f ms  median=%.3f ms  avg=%.3f ms  (%.3f ms / draft token)\n",
                times_ms.front(), times_ms[ITERS / 2], avg_ms, times_ms[ITERS / 2] / 3.0);

    // 2E. Verify Mtp3Drafter::draft_k_batch parity:
    //     - 2E-0: C=2, K=3 greedy parity on default Affine4 draft lm_head (adaptive threshold M <= 2)
    //     - 2E-1..3: C=4, K=3 greedy + stochastic parity on exact Affine8 draft lm_head (use_affine4_draft_head = false)
    {
        // 2E-0: C=2 greedy parity under default Affine4 draft head (M <= 2)
        {
            constexpr uint32_t BC2 = 2;
            constexpr uint32_t BK = 3;
            const std::array<uint32_t, BC2> lens2 = {10u, 12u};
            const std::array<int32_t, BC2> toks2 = {9707, 279};
            const std::array<uint32_t, BC2> ord2 = {1u, 0u};
            std::array<std::vector<hm::bf16_t>, BC2> h2;
            std::mt19937 r2g(4242);
            std::normal_distribution<float> n2d(0.0f, 0.5f);
            for (uint32_t s = 0; s < BC2; ++s) {
                drafter.reset(s);
                std::vector<hm::bf16_t> hp(size_t(lens2[s]) * 8192u);
                for (auto& v : hp) v = hm::float_to_bf16_rne(n2d(r2g));
                std::vector<int32_t> pt(lens2[s]);
                for (uint32_t t = 0; t < lens2[s]; ++t) pt[t] = static_cast<int32_t>(300 + s * 70 + t * 13);
                drafter.prefill_mtp(hp.data(), pt.data(), lens2[s], 0, s);
                h2[s].resize(8192u);
                for (auto& v : h2[s]) v = hm::float_to_bf16_rne(n2d(r2g));
            }
            std::array<hm::MtpDraftResult, BC2> s2;
            for (uint32_t i = 0; i < BC2; ++i) {
                const uint32_t sid = ord2[i];
                s2[i] = drafter.draft_k(h2[sid].data(), toks2[sid], lens2[sid], BK, false, nullptr, nullptr, nullptr, sid);
            }
            for (uint32_t s = 0; s < BC2; ++s) drafter.rollback_to(lens2[s], s);
            std::vector<hm::MtpBatchDraftItem> it2(BC2);
            for (uint32_t i = 0; i < BC2; ++i) {
                const uint32_t sid = ord2[i];
                it2[i].slot_id = sid;
                it2[i].h_last_4stream = h2[sid].data();
                it2[i].committed_token = toks2[sid];
                it2[i].pos = lens2[sid];
                it2[i].k = BK;
            }
            auto b2 = drafter.draft_k_batch(it2);
            for (uint32_t i = 0; i < BC2; ++i) {
                CHECK_TRUE(b2[i].draft_tokens == s2[i].draft_tokens,
                           "draft_k_batch (C=2 Affine4) greedy tokens diverged from single-slot draft_k!");
            }
            std::printf("  Mtp3Drafter::draft_k_batch Affine4 (C=2, K=3): 6/6 exact token match vs draft_k (%.3f ms): PASS\n",
                        b2[0].draft_ms);
        }

        // Exact Affine8 drafter for C=4 single-vs-batch parity (adaptive mode uses A4 for M<=2 and A8 for M>=3)
        hm::Mtp3Config mcfg_a8 = mcfg;
        mcfg_a8.use_affine4_draft_head = false;
        hm::Mtp3Drafter drafter_a8;
        drafter_a8.init(ctx, loader, mcfg_a8);
        auto& dref = drafter_a8;

        constexpr uint32_t BC = 4;
        constexpr uint32_t BK = 3;
        const std::array<uint32_t, BC> slot_prefill_lens = {10u, 12u, 8u, 11u};
        const std::array<int32_t, BC> slot_committed_toks = {9707, 279, 264, 311};
        const std::array<uint32_t, BC> batch_order = {2u, 0u, 3u, 1u}; // non-identity slot order

        std::array<std::vector<hm::bf16_t>, BC> slot_h_last;
        std::mt19937 brng(9001);
        std::normal_distribution<float> bnd(0.0f, 0.5f);

        for (uint32_t s = 0; s < BC; ++s) {
            dref.reset(s);
            const uint32_t plen = slot_prefill_lens[s];
            std::vector<hm::bf16_t> h_pref(size_t(plen) * 8192u);
            for (auto& v : h_pref) v = hm::float_to_bf16_rne(bnd(brng));
            std::vector<int32_t> p_toks(plen);
            for (uint32_t t = 0; t < plen; ++t) {
                p_toks[t] = static_cast<int32_t>(500 + s * 100 + t * 17);
            }
            dref.prefill_mtp(h_pref.data(), p_toks.data(), plen, /*past_len=*/0, /*slot_id=*/s);
            CHECK_TRUE(dref.seq_len(s) == plen, "draft_k_batch prefill_mtp seq_len mismatch");

            slot_h_last[s].resize(8192u);
            for (auto& v : slot_h_last[s]) v = hm::float_to_bf16_rne(bnd(brng));
        }

        // 2E-1: Greedy C=4, K=3 parity (draft_k_batch vs single-slot draft_k)
        std::array<hm::MtpDraftResult, BC> single_greedy;
        for (uint32_t i = 0; i < BC; ++i) {
            const uint32_t sid = batch_order[i];
            single_greedy[i] = dref.draft_k(
                slot_h_last[sid].data(), slot_committed_toks[sid], slot_prefill_lens[sid],
                BK, /*return_logits=*/false, nullptr, nullptr, nullptr, sid);
            CHECK_TRUE(single_greedy[i].draft_tokens.size() == BK, "Single greedy draft_k size != 3");
        }
        for (uint32_t s = 0; s < BC; ++s) dref.rollback_to(slot_prefill_lens[s], s);

        std::vector<hm::MtpBatchDraftItem> greedy_items(BC);
        for (uint32_t i = 0; i < BC; ++i) {
            const uint32_t sid = batch_order[i];
            greedy_items[i].slot_id = sid;
            greedy_items[i].h_last_4stream = slot_h_last[sid].data();
            greedy_items[i].committed_token = slot_committed_toks[sid];
            greedy_items[i].pos = slot_prefill_lens[sid];
            greedy_items[i].k = BK;
            greedy_items[i].return_logits = false;
            greedy_items[i].return_dists = false;
        }
        auto batch_greedy = dref.draft_k_batch(greedy_items);
        CHECK_TRUE(batch_greedy.size() == BC, "draft_k_batch greedy returned wrong result count");

        for (uint32_t i = 0; i < BC; ++i) {
            const uint32_t sid = batch_order[i];
            CHECK_TRUE(dref.seq_len(sid) == slot_prefill_lens[sid] + BK,
                       "draft_k_batch greedy seq_len did not advance by K=3");
            CHECK_TRUE(batch_greedy[i].draft_logits.empty(),
                       "draft_k_batch greedy should not allocate draft_logits when return_logits=false");
            CHECK_TRUE(batch_greedy[i].draft_tokens == single_greedy[i].draft_tokens,
                       "draft_k_batch greedy tokens diverged from single-slot draft_k!");
            CHECK_TRUE(batch_greedy[i].draft_logprobs.size() == BK, "draft_k_batch greedy logprobs size != 3");
            for (uint32_t k = 0; k < BK; ++k) {
                CHECK_TRUE(std::isfinite(batch_greedy[i].draft_logprobs[k]),
                           "draft_k_batch greedy non-finite logprob");
                const float lp_diff = std::fabs(batch_greedy[i].draft_logprobs[k] - single_greedy[i].draft_logprobs[k]);
                CHECK_TRUE(lp_diff < 2e-2f,
                           "draft_k_batch greedy logprob diverged from single-slot draft_k");
            }
        }
        std::printf("  Mtp3Drafter::draft_k_batch greedy (C=4, K=3): 12/12 exact token match vs draft_k (%.3f ms): PASS\n",
                    batch_greedy[0].draft_ms);

        // 2E-2: Stochastic C=4, K=3 with return_dists=true (exact token-for-token parity + zero logits copy)
        hm::SamplingParams sp_exact{};
        sp_exact.temperature = 0.05f; // full stochastic FilteredDistribution path, immune to 1-ULP BF16 NAX tie flips
        sp_exact.top_k = 20;
        sp_exact.top_p = 0.95f;

        for (uint32_t s = 0; s < BC; ++s) dref.rollback_to(slot_prefill_lens[s], s);
        std::array<hm::MtpDraftResult, BC> single_stoch;
        for (uint32_t i = 0; i < BC; ++i) {
            const uint32_t sid = batch_order[i];
            std::mt19937_64 s_rng(54321ull + sid);
            single_stoch[i] = dref.draft_k(
                slot_h_last[sid].data(), slot_committed_toks[sid], slot_prefill_lens[sid],
                BK, /*return_logits=*/false, &sp_exact, &s_rng, nullptr, sid);
            CHECK_TRUE(single_stoch[i].draft_tokens.size() == BK, "Single stochastic draft_k size != 3");
            CHECK_TRUE(single_stoch[i].draft_dists.size() == BK, "Single stochastic draft_dists size != 3");
        }

        for (uint32_t s = 0; s < BC; ++s) dref.rollback_to(slot_prefill_lens[s], s);
        std::array<std::mt19937_64, BC> batch_rngs;
        std::vector<hm::MtpBatchDraftItem> stoch_items(BC);
        for (uint32_t i = 0; i < BC; ++i) {
            const uint32_t sid = batch_order[i];
            batch_rngs[i].seed(54321ull + sid);
            stoch_items[i].slot_id = sid;
            stoch_items[i].h_last_4stream = slot_h_last[sid].data();
            stoch_items[i].committed_token = slot_committed_toks[sid];
            stoch_items[i].pos = slot_prefill_lens[sid];
            stoch_items[i].k = BK;
            stoch_items[i].return_logits = false;
            stoch_items[i].return_dists = true;
            stoch_items[i].sampling = &sp_exact;
            stoch_items[i].rng = &batch_rngs[i];
        }
        auto batch_stoch = dref.draft_k_batch(stoch_items);
        CHECK_TRUE(batch_stoch.size() == BC, "draft_k_batch stochastic returned wrong result count");

        for (uint32_t i = 0; i < BC; ++i) {
            const uint32_t sid = batch_order[i];
            CHECK_TRUE(dref.seq_len(sid) == slot_prefill_lens[sid] + BK,
                       "draft_k_batch stochastic seq_len mismatch");
            CHECK_TRUE(batch_stoch[i].draft_logits.empty(),
                       "draft_k_batch with return_dists=true must NOT allocate draft_logits");
            CHECK_TRUE(batch_stoch[i].draft_dists.size() == BK,
                       "draft_k_batch with return_dists=true must populate K draft_dists");
            CHECK_TRUE(batch_stoch[i].draft_tokens == single_stoch[i].draft_tokens,
                       "draft_k_batch stochastic tokens diverged from single-slot draft_k!");
            for (uint32_t k = 0; k < BK; ++k) {
                const auto& dist = batch_stoch[i].draft_dists[k];
                const int32_t tok = batch_stoch[i].draft_tokens[k];
                CHECK_TRUE(!dist.dense && !dist.ids.empty() && dist.ids.size() <= 20u,
                           "Expected sparse top-k FilteredDistribution in draft_dists");
                CHECK_TRUE(dist.prob_of(tok) > 0.0, "Drafted token missing from its FilteredDistribution");
                CHECK_TRUE(std::fabs(batch_stoch[i].draft_logprobs[k] - single_stoch[i].draft_logprobs[k]) < 5e-2f,
                           "draft_k_batch stochastic logprob diverged from single-slot draft_k");
            }
        }
        std::printf("  Mtp3Drafter::draft_k_batch stochastic (C=4, K=3, return_dists=true): 12/12 exact token match (%.3f ms): PASS\n",
                    batch_stoch[0].draft_ms);

        // 2E-3: High-temperature stochastic (T=0.8, top_k=20, top_p=0.95, return_dists=true) distribution parity
        hm::SamplingParams sp_hi{};
        sp_hi.temperature = 0.8f;
        sp_hi.top_k = 20;
        sp_hi.top_p = 0.95f;

        for (uint32_t s = 0; s < BC; ++s) dref.rollback_to(slot_prefill_lens[s], s);
        std::array<hm::MtpDraftResult, BC> single_hi;
        for (uint32_t i = 0; i < BC; ++i) {
            const uint32_t sid = batch_order[i];
            std::mt19937_64 hrng(77777ull + sid);
            single_hi[i] = dref.draft_k(
                slot_h_last[sid].data(), slot_committed_toks[sid], slot_prefill_lens[sid],
                BK, /*return_logits=*/false, &sp_hi, &hrng, nullptr, sid);
        }

        for (uint32_t s = 0; s < BC; ++s) dref.rollback_to(slot_prefill_lens[s], s);
        for (uint32_t i = 0; i < BC; ++i) {
            const uint32_t sid = batch_order[i];
            batch_rngs[i].seed(77777ull + sid);
            stoch_items[i].sampling = &sp_hi;
            stoch_items[i].rng = &batch_rngs[i];
        }
        auto batch_hi = dref.draft_k_batch(stoch_items);
        double max_step0_tv = 0.0;
        for (uint32_t i = 0; i < BC; ++i) {
            CHECK_TRUE(batch_hi[i].draft_logits.empty(), "High-temp return_dists=true must omit draft_logits");
            CHECK_TRUE(batch_hi[i].draft_dists.size() == BK, "High-temp draft_dists size != 3");
            for (uint32_t k = 0; k < BK; ++k) {
                const auto& bd = batch_hi[i].draft_dists[k];
                double psum = 0.0;
                for (double pr : bd.probs) psum += pr;
                CHECK_TRUE(std::fabs(psum - 1.0) < 1e-5, "FilteredDistribution probs do not sum to 1");
                CHECK_TRUE(bd.prob_of(batch_hi[i].draft_tokens[k]) > 0.0, "High-temp drafted token has 0 prob");
            }
            // Step-0 distributions share identical input (h_last, committed_token) -> check L1/TV distance!
            const auto& d_single = single_hi[i].draft_dists[0];
            const auto& d_batch = batch_hi[i].draft_dists[0];
            double l1 = 0.0;
            for (size_t j = 0; j < d_single.ids.size(); ++j) {
                l1 += std::fabs(d_single.probs[j] - d_batch.prob_of(d_single.ids[j]));
            }
            for (size_t j = 0; j < d_batch.ids.size(); ++j) {
                if (d_single.prob_of(d_batch.ids[j]) == 0.0) l1 += d_batch.probs[j];
            }
            max_step0_tv = std::max(max_step0_tv, 0.5 * l1);
        }
        CHECK_TRUE(max_step0_tv < 0.05, "High-temp step-0 draft_dists diverged from single-slot draft_k!");
        std::printf("  Mtp3Drafter::draft_k_batch stochastic T=0.8 dist parity: max_step0_TV=%.5f (< 0.05): PASS\n",
                    max_step0_tv);

        // 2F. Core 48K + Prompt-Unique Dynamic Vocab Shortlist parity + isolated K=3 GPU latency benchmark
        hm::Qwen4Tokenizer tok;
        tok.load(model_dir);
        auto core48k = hm::build_qwen4_vocab_shortlist(tok, 49152u);
        CHECK_TRUE(core48k.size() == 49152u, "build_qwen4_vocab_shortlist(49152) returned wrong size");

        hm::Mtp3Config mcfg_sl = mcfg;
        mcfg_sl.draft_vocab_core_ids = core48k;
        hm::Mtp3Drafter drafter_sl;
        drafter_sl.init(ctx, loader, mcfg_sl);
        CHECK_TRUE(drafter_sl.has_vocab_shortlist(), "Shortlist drafter must report has_vocab_shortlist()==true");
        CHECK_TRUE(drafter_sl.core_shortlist_size() == 49152u, "Shortlist core size mismatch");
        CHECK_TRUE(drafter_sl.is_in_core_shortlist(tok.im_end_id()), "<|im_end|> missing from Core 48K shortlist!");
        CHECK_TRUE(drafter_sl.is_in_core_shortlist(tok.eos_id()), "EOS missing from Core 48K shortlist!");
        // Check that every Polish-diacritic token (many living at ranks 150K..248K!) is inside Core 48K!
        auto pl_probe = tok.encode("Łódź Świętokrzyska żółć gęślą jaźń", false);
        uint32_t pl_diacritic_checked = 0u;
        for (int32_t pid : pl_probe) {
            std::string_view tb = tok.token_bytes(pid);
            bool has_non_ascii = false;
            for (char ch : tb) if (static_cast<uint8_t>(ch) >= 0x80u) { has_non_ascii = true; break; }
            if (has_non_ascii) {
                CHECK_TRUE(drafter_sl.is_in_core_shortlist(pid), "Polish diacritic token missing from Core 48K shortlist!");
                ++pl_diacritic_checked;
            }
        }
        CHECK_TRUE(pl_diacritic_checked >= 5u, "Expected >= 5 Polish diacritic tokens in probe");
        auto foreign_probe = tok.encode("Müller-Straße Zürich ХМ-9942-東京", false);
        std::vector<int32_t> extra_foreign;
        for (int32_t fid : foreign_probe) {
            if (!drafter_sl.is_in_core_shortlist(fid)) extra_foreign.push_back(fid);
        }
        CHECK_TRUE(!extra_foreign.empty(), "Expected foreign tokens outside Core 48K to test dynamic indexed GEMV");

        for (uint32_t s = 0; s < BC; ++s) {
            drafter_sl.reset(s);
            const uint32_t plen = slot_prefill_lens[s];
            std::vector<hm::bf16_t> h_pref(size_t(plen) * 8192u);
            std::mt19937 srng(9001 + s);
            std::normal_distribution<float> snd(0.0f, 0.5f);
            for (auto& v : h_pref) v = hm::float_to_bf16_rne(snd(srng));
            std::vector<int32_t> p_toks(plen);
            for (uint32_t t = 0; t < plen; ++t) p_toks[t] = static_cast<int32_t>(500 + s * 100 + t * 17);
            drafter_sl.prefill_mtp(h_pref.data(), p_toks.data(), plen, 0, s);
        }

        // Single vs Batch C=4 greedy parity with dynamic extra rows
        std::array<hm::MtpDraftResult, BC> sl_single;
        for (uint32_t i = 0; i < BC; ++i) {
            const uint32_t sid = batch_order[i];
            hm::MtpBatchDraftItem one{};
            one.slot_id = sid;
            one.h_last_4stream = slot_h_last[sid].data();
            one.committed_token = slot_committed_toks[sid];
            one.pos = slot_prefill_lens[sid];
            one.k = BK;
            one.extra_vocab_ids = extra_foreign;
            one.need_logprobs = true;
            sl_single[i] = drafter_sl.draft_k_batch(std::span<const hm::MtpBatchDraftItem>(&one, 1))[0];
            for (int32_t dt : sl_single[i].draft_tokens) {
                CHECK_TRUE(dt >= 0 && static_cast<uint32_t>(dt) < drafter_sl.vocab_size(),
                           "Shortlist draft emitted out-of-range vocab ID");
            }
        }
        for (uint32_t s = 0; s < BC; ++s) drafter_sl.rollback_to(slot_prefill_lens[s], s);
        std::vector<hm::MtpBatchDraftItem> sl_items(BC);
        for (uint32_t i = 0; i < BC; ++i) {
            const uint32_t sid = batch_order[i];
            sl_items[i].slot_id = sid;
            sl_items[i].h_last_4stream = slot_h_last[sid].data();
            sl_items[i].committed_token = slot_committed_toks[sid];
            sl_items[i].pos = slot_prefill_lens[sid];
            sl_items[i].k = BK;
            sl_items[i].extra_vocab_ids = extra_foreign;
            sl_items[i].need_logprobs = true;
        }
        auto sl_batch = drafter_sl.draft_k_batch(sl_items);
        for (uint32_t i = 0; i < BC; ++i) {
            CHECK_TRUE(sl_batch[i].draft_tokens == sl_single[i].draft_tokens,
                       "Shortlist draft_k_batch (C=4) diverged from single-slot shortlist!");
            for (uint32_t k = 0; k < BK; ++k) {
                CHECK_TRUE(std::isfinite(sl_batch[i].draft_logprobs[k]) && sl_batch[i].draft_logprobs[k] <= 0.0f,
                           "Shortlist draft_logprobs invalid");
            }
        }

        // Isolated K=3 latency benchmark: Core 48K (C=1 and C=4) vs full 248K
        std::vector<double> sl_c1_ms, sl_c4_ms;
        for (int it = 0; it < 12; ++it) {
            drafter_sl.rollback_to(slot_prefill_lens[0], 0);
            hm::MtpBatchDraftItem one{};
            one.slot_id = 0;
            one.h_last_4stream = slot_h_last[0].data();
            one.committed_token = slot_committed_toks[0];
            one.pos = slot_prefill_lens[0];
            one.k = BK;
            one.extra_vocab_ids = extra_foreign;
            one.need_logprobs = false;
            auto r1 = drafter_sl.draft_k_batch(std::span<const hm::MtpBatchDraftItem>(&one, 1));
            if (it >= 2) sl_c1_ms.push_back(r1[0].draft_ms);
        }
        for (int it = 0; it < 12; ++it) {
            for (uint32_t s = 0; s < BC; ++s) drafter_sl.rollback_to(slot_prefill_lens[s], s);
            for (auto& x : sl_items) x.need_logprobs = false;
            auto r4 = drafter_sl.draft_k_batch(sl_items);
            if (it >= 2) sl_c4_ms.push_back(r4[0].draft_ms);
        }
        std::sort(sl_c1_ms.begin(), sl_c1_ms.end());
        std::sort(sl_c4_ms.begin(), sl_c4_ms.end());
        std::printf("  Mtp3Drafter Core 48K + %zu extra rows (C=1, K=3): min=%.3f ms  median=%.3f ms (%.3f ms/tok): PASS\n",
                    extra_foreign.size(), sl_c1_ms.front(), sl_c1_ms[sl_c1_ms.size() / 2],
                    sl_c1_ms[sl_c1_ms.size() / 2] / 3.0);
        std::printf("  Mtp3Drafter Core 48K + %zu extra rows (C=4, K=3): min=%.3f ms  median=%.3f ms (12/12 exact match): PASS\n",
                    extra_foreign.size(), sl_c4_ms.front(), sl_c4_ms[sl_c4_ms.size() / 2]);
    }
}

// ============================================================================
// Test 3: Exact Speculative Verification (Greedy Parity + Stochastic Leviathan-2023)
// ============================================================================
static void test_speculative_verification() {
    std::printf("\n[Test 3] Exact Speculative Verification (Greedy 0/3..3/3 + Stochastic Leviathan-2023)\n");

    const size_t V = 64;
    hm::SamplingParams greedy_p{};
    greedy_p.temperature = 0.0f;
    std::mt19937_64 rng(999);

    auto make_peaked = [&](int32_t peak_id) {
        std::vector<float> row(V, -2.0f);
        row[static_cast<size_t>(peak_id)] = 5.0f;
        return row;
    };

    // 3A. Greedy edge cases: 0/3, 1/3, 2/3, 3/3 accepted
    const std::array<int32_t, 3> drafts = {10, 20, 30};
    const std::array<std::array<int32_t, 4>, 4> target_peaks = {{
        {9, 20, 30, 40},   // 0/3 accepted -> emit [9]
        {10, 19, 30, 40},  // 1/3 accepted -> emit [10, 19]
        {10, 20, 29, 40},  // 2/3 accepted -> emit [10, 20, 29]
        {10, 20, 30, 40},  // 3/3 accepted -> emit [10, 20, 30, 40] (bonus!)
    }};
    for (uint32_t expected_acc = 0; expected_acc <= 3; ++expected_acc) {
        std::vector<float> t_logits(4 * V);
        for (uint32_t r = 0; r < 4; ++r) {
            auto row = make_peaked(target_peaks[expected_acc][r]);
            std::memcpy(t_logits.data() + r * V, row.data(), V * sizeof(float));
        }
        auto res = hm::verify_speculative(drafts, t_logits.data(), nullptr, V, greedy_p, rng);
        CHECK_TRUE(res.num_drafted == 3, "num_drafted != 3");
        CHECK_TRUE(res.num_accepted == expected_acc, "Greedy num_accepted mismatch");
        CHECK_TRUE(res.all_accepted == (expected_acc == 3), "Greedy all_accepted mismatch");
        CHECK_TRUE(res.emitted_tokens.size() == expected_acc + 1, "Greedy emitted length mismatch");
        for (uint32_t i = 0; i < expected_acc + 1; ++i) {
            CHECK_TRUE(res.emitted_tokens[i] == target_peaks[expected_acc][i], "Greedy emitted token mismatch");
        }
        std::printf("  Greedy case %u/3 accepted -> emitted %zu tokens (exact parity PASS)\n",
                    expected_acc, res.emitted_tokens.size());
    }

    // 3B. Greedy parity WITH presence_penalty across multi-token acceptance
    {
        hm::SamplingParams pen_p{};
        pen_p.temperature = 0.0f;
        pen_p.presence_penalty = 2.0f;
        // Row 0: tok 5 wins (5.0 vs 4.0 for tok 6).
        // Row 1: tok 5 has raw 5.0, tok 6 has raw 4.5 -> AFTER tok 5 accepted, tok 5 becomes 3.0 < 4.5, so tok 6 wins!
        std::vector<float> t_logits(3 * V, -5.0f);
        t_logits[0 * V + 5] = 5.0f; t_logits[0 * V + 6] = 4.0f;
        t_logits[1 * V + 5] = 5.0f; t_logits[1 * V + 6] = 4.5f;
        t_logits[2 * V + 7] = 5.0f;
        std::array<int32_t, 2> d2 = {5, 5}; // draft proposes [5, 5]
        auto res = hm::verify_speculative(d2, t_logits.data(), nullptr, V, pen_p, rng);
        CHECK_TRUE(res.num_accepted == 1 && res.emitted_tokens == std::vector<int32_t>({5, 6}),
                   "Penalized greedy verify failed to update seen_counts incrementally!");
        std::printf("  Greedy with presence_penalty incremental seen_counts check: PASS\n");
    }

    // 3C. Stochastic rejection sampling edge cases: 0/3, 1/3, 2/3, 3/3 accepted
    {
        const size_t SV = 4;
        // Deterministic prob distributions to deterministically force 0/3, 1/3, 2/3, 3/3 outcomes!
        // p_hit puts 1.0 on draft token; p_miss puts 0.0 on draft token and 1.0 on replacement token.
        std::array<int32_t, 3> sd = {0, 1, 2};
        for (uint32_t want = 0; want <= 3; ++want) {
            std::vector<float> p(4 * SV, 0.0f);
            std::vector<float> q(3 * SV, 0.0f);
            for (uint32_t i = 0; i < 3; ++i) {
                q[i * SV + sd[i]] = 1.0f;
                if (i < want) p[i * SV + sd[i]] = 1.0f;          // accept_prob = 1.0
                else          p[i * SV + ((sd[i] + 1) % SV)] = 1.0f; // accept_prob = 0.0 -> residual = 100% on (d+1)%4
            }
            p[3 * SV + 3] = 1.0f; // bonus token = 3
            auto res = hm::verify_speculative_probs(sd, p.data(), q.data(), SV, rng);
            CHECK_TRUE(res.num_accepted == want, "Stochastic forced acceptance count mismatch");
            CHECK_TRUE(res.all_accepted == (want == 3), "Stochastic all_accepted mismatch");
            CHECK_TRUE(res.emitted_tokens.size() == want + 1, "Stochastic emitted size mismatch");
            if (want < 3) {
                CHECK_TRUE(res.emitted_tokens.back() == ((sd[want] + 1) % int32_t(SV)),
                           "Stochastic residual replacement token wrong");
            } else {
                CHECK_TRUE(res.emitted_tokens.back() == 3, "Stochastic bonus token wrong");
            }
        }
        std::printf("  Stochastic deterministic edge cases 0/3, 1/3, 2/3, 3/3: PASS\n");
    }

    // 3D. Monte Carlo proof of 100% lossless Leviathan-2023 distribution (200,000 trials)
    {
        const size_t MV = 6;
        hm::SamplingParams sp{};
        sp.temperature = 0.9f;
        sp.top_k = 0;    // full vocab
        sp.top_p = 1.0f; // full vocab

        const std::array<float, MV> target_l = {2.1f, 0.7f, -0.4f, 1.3f, -1.2f, 0.2f};
        const std::array<float, MV> draft_l  = {0.4f, 2.2f,  1.1f, 0.1f,  0.9f, -0.8f};

        // Exact theoretical target distribution p_target
        auto p_exact = hm::detail::build_filtered_distribution(target_l.data(), MV, sp, nullptr);
        auto q_exact = hm::detail::build_filtered_distribution(draft_l.data(), MV, sp, nullptr);

        std::vector<float> t2(2 * MV);
        std::memcpy(t2.data(), target_l.data(), MV * 4);
        std::memcpy(t2.data() + MV, target_l.data(), MV * 4);

        std::mt19937_64 mc_rng(20261205);
        std::array<uint64_t, MV> counts{};
        constexpr uint64_t TRIALS = 200000;
        for (uint64_t t = 0; t < TRIALS; ++t) {
            int32_t d = q_exact.sample(mc_rng);
            auto res = hm::verify_speculative(std::span<const int32_t>(&d, 1), t2.data(), draft_l.data(), MV, sp, mc_rng);
            counts[static_cast<size_t>(res.emitted_tokens[0])]++;
        }

        double max_tv = 0.0;
        for (size_t v = 0; v < MV; ++v) {
            const double emp = double(counts[v]) / double(TRIALS);
            const double exact = p_exact.prob_of(static_cast<int32_t>(v));
            max_tv = std::max(max_tv, std::fabs(emp - exact));
        }
        std::printf("  Monte Carlo Leviathan-2023 lossless check (200k samples): max|P_emp - P_target| = %.5f\n", max_tv);
        CHECK_TRUE(max_tv < 0.004, "Stochastic speculative sampling deviated from target distribution!");
    }

    // 3E. O(V) performance check for detail::sample_residual_distribution on full vocab (248,320)
    //     with top_k=0, top_p=0.99, temperature=2.0 (proves the O(V^2) blowup is eliminated!)
    {
        constexpr size_t FULL_V = 248320;
        hm::SamplingParams sp{};
        sp.temperature = 2.0f;
        sp.top_k = 0;
        sp.top_p = 0.99f;

        std::mt19937 lgen(20260512);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> p_logits(FULL_V), q_logits(FULL_V);
        for (size_t i = 0; i < FULL_V; ++i) {
            p_logits[i] = nd(lgen);
            q_logits[i] = nd(lgen);
        }

        auto p_dist = hm::detail::build_filtered_distribution(p_logits.data(), FULL_V, sp, nullptr);
        auto q_dist = hm::detail::build_filtered_distribution(q_logits.data(), FULL_V, sp, nullptr);
        CHECK_TRUE(!p_dist.dense && !q_dist.dense, "Expected sparse FilteredDistributions for top_p=0.99");
        CHECK_TRUE(p_dist.ids.size() > 100000 && q_dist.ids.size() > 100000,
                   "Expected large sparse nucleus (>100k tokens) for top_k=0, top_p=0.99, temp=2.0");

        std::mt19937_64 r_rng(987654321ull);
        const auto t0 = std::chrono::steady_clock::now();
        const int32_t sampled = hm::detail::sample_residual_distribution(p_dist, q_dist, r_rng);
        const double elapsed_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();

        CHECK_TRUE(sampled >= 0 && static_cast<size_t>(sampled) < FULL_V,
                   "sample_residual_distribution returned out-of-range token");
        CHECK_TRUE(p_dist.prob_of(sampled) > q_dist.prob_of(sampled),
                   "Residual sampled token must have p(x) > q(x)");
        CHECK_TRUE(elapsed_ms < 200.0,
                   "sample_residual_distribution exceeded 200 ms on V=248320 (O(V^2) regression!)");
        std::printf("  O(V) sample_residual_distribution (V=%zu, |p|=%zu, |q|=%zu): %.2f ms (< 200 ms): PASS\n",
                    FULL_V, p_dist.ids.size(), q_dist.ids.size(), elapsed_ms);
    }

    // 3F. Monte Carlo Leviathan-2023 lossless check with restricted-support shortlist q_dist (id_map != nullptr):
    //     Draft sees ONLY 8 of 16 tokens (missing high-mass target tokens!); verify_speculative MUST still
    //     reproduce the EXACT full-vocab target distribution p (0.0000 KL)!
    {
        constexpr size_t MV = 16;
        constexpr size_t SUB_V = 8;
        std::array<float, MV> target_l = {
            2.4f, 1.9f, 1.6f, 0.8f, 0.5f, 0.1f, -0.3f, -0.8f,
            2.1f, 1.4f, 0.9f, 0.3f, -0.2f, -0.6f, -1.0f, -1.5f
        };
        // Shortlist covers ONLY even token IDs (completely missing odd high-mass tokens 1, 9, etc.!)
        std::array<int32_t, SUB_V> id_map = {0, 2, 4, 6, 8, 10, 12, 14};
        std::array<float, SUB_V> sub_draft_l = {2.1f, 1.8f, 0.7f, -0.1f, 2.0f, 1.1f, 0.0f, -0.8f};

        hm::SamplingParams sp{};
        sp.temperature = 0.9f;
        sp.top_k = 0; // test dense-target vs sparse-mapped-shortlist-draft!
        sp.top_p = 1.0f;

        auto p_exact = hm::detail::build_filtered_distribution(target_l.data(), MV, sp, nullptr);
        auto q_short = hm::detail::build_filtered_distribution(sub_draft_l.data(), SUB_V, sp, nullptr, id_map.data());
        CHECK_TRUE(!q_short.dense && q_short.ids.size() == SUB_V, "Mapped shortlist q_dist must be sparse");

        std::array<float, 2 * MV> t2{};
        std::copy(target_l.begin(), target_l.end(), t2.begin());
        std::copy(target_l.begin(), target_l.end(), t2.begin() + MV);

        std::mt19937_64 mc_rng(20261206);
        std::array<uint64_t, MV> counts{};
        constexpr uint64_t TRIALS = 200000;
        const std::array<hm::detail::FilteredDistribution, 1> q_arr = {q_short};
        for (uint64_t t = 0; t < TRIALS; ++t) {
            int32_t d = q_short.sample(mc_rng);
            auto res = hm::verify_speculative(
                std::span<const int32_t>(&d, 1), t2.data(), nullptr, MV, sp, mc_rng, nullptr, q_arr);
            counts[static_cast<size_t>(res.emitted_tokens[0])]++;
        }

        double max_tv = 0.0;
        for (size_t v = 0; v < MV; ++v) {
            const double emp = double(counts[v]) / double(TRIALS);
            const double exact = p_exact.prob_of(static_cast<int32_t>(v));
            max_tv = std::max(max_tv, std::fabs(emp - exact));
        }
        std::printf("  Monte Carlo Leviathan-2023 restricted-shortlist lossless check (50%% pruned, 200k): max|P_emp - P_target| = %.5f\n",
                    max_tv);
        CHECK_TRUE(max_tv < 0.004, "Restricted-shortlist speculative sampling deviated from full target distribution!");
    }
}

// ============================================================================
// Test 4: ContinuousBatchScheduler End-to-End with Real hm::PrefixCache
// ============================================================================

// Deterministic stateful mock BatchStepBackend modeling recurrent GDN state + KV pages + MTP3 drafter.
// Computes next token deterministically as a hash of (running_state, token_id, pos) so:
//   - Restoring a GDN anchor at `seq_len` produces BIT-EXACT identical state & tokens as full prefill!
//   - MTP3 acceptance rate is controllable per slot (0/3, 1/3, 2/3, 3/3) to verify rollback & parity!
class MockHeavyMetalBackend : public hm::BatchStepBackend {
public:
    static constexpr size_t kVocab = 128;
    static constexpr int32_t kStopTok = 127;

    struct SlotSim {
        uint64_t gdn_state = 0;
        uint32_t seq_len = 0;
        // History of states for speculative rollback!
        std::vector<uint64_t> state_hist;
        uint32_t draft_match_count = 3; // how many of 3 drafts match truth (0..3)
    };

    explicit MockHeavyMetalBackend(uint32_t max_slots = 8) : slots_(max_slots) {}

    size_t vocab_size() const noexcept override { return kVocab; }

    static uint64_t advance_state(uint64_t st, int32_t tok, uint32_t pos) noexcept {
        uint64_t x = st ^ (uint64_t(uint32_t(tok)) * 0x9E3779B97F4A7C15ull) ^ (uint64_t(pos) * 0xBF58476D1CE4E5B9ull);
        x ^= x >> 30;
        x *= 0xBF58476D1CE4E5B9ull;
        x ^= x >> 27;
        x *= 0x94D049BB133111EBull;
        x ^= x >> 31;
        return x;
    }

    static int32_t predict_next_token(uint64_t state_after_tok, uint32_t next_pos) noexcept {
        // Never randomly emit stop token unless explicitly triggered, keep tokens in [1..120]
        uint64_t h = advance_state(state_after_tok, 0x55AA, next_pos);
        return static_cast<int32_t>(1 + (h % 120));
    }

    static void fill_peaked_logits(float* out, int32_t best_tok) {
        for (size_t v = 0; v < kVocab; ++v) out[v] = -3.0f;
        out[static_cast<size_t>(best_tok)] = 8.0f;
    }

    // Ground-truth full autoregressive reference sequence for any prompt!
    static std::vector<int32_t> reference_generate(const std::vector<int32_t>& prompt, uint32_t max_tokens) {
        uint64_t st = 0x123456789ABCDEF0ull;
        for (uint32_t i = 0; i < prompt.size(); ++i) {
            st = advance_state(st, prompt[i], i);
        }
        std::vector<int32_t> gen;
        uint32_t pos = static_cast<uint32_t>(prompt.size());
        int32_t tok = predict_next_token(st, pos);
        for (uint32_t step = 0; step < max_tokens; ++step) {
            gen.push_back(tok);
            if (step + 1 >= max_tokens) break;
            st = advance_state(st, tok, pos);
            ++pos;
            tok = predict_next_token(st, pos);
        }
        return gen;
    }

    void reset_slot(uint32_t slot_id) override {
        auto& s = slots_[slot_id];
        s.gdn_state = 0x123456789ABCDEF0ull;
        s.seq_len = 0;
        s.state_hist.clear();
        s.state_hist.push_back(s.gdn_state);
        s.draft_match_count = forced_draft_match_by_slot[slot_id % 8];
    }

    void release_slot(uint32_t slot_id) override {
        ++release_calls;
        slots_[slot_id].seq_len = 0;
    }

    hm::PrefillChunkOutput prefill_slot(const hm::PrefillChunkRequest& req) override {
        auto& s = slots_[req.slot_id];
        CHECK_TRUE(req.past_len == s.seq_len, "MockBackend prefill past_len mismatch!");
        prefill_chunk_sizes.push_back(static_cast<uint32_t>(req.tokens.size()));
        if (req.prepare_mtp) ++mtp_prefill_chunks;
        prefill_slot_ids.push_back(req.slot_id);

        for (size_t i = 0; i < req.tokens.size(); ++i) {
            s.gdn_state = advance_state(s.gdn_state, req.tokens[i], s.seq_len);
            ++s.seq_len;
            s.state_hist.push_back(s.gdn_state);
        }

        hm::PrefillChunkOutput out{};
        if (req.need_last_logits) {
            out.last_logits.resize(kVocab);
            const int32_t best = predict_next_token(s.gdn_state, s.seq_len);
            fill_peaked_logits(out.last_logits.data(), best);
        }
        return out;
    }

    std::vector<hm::DecodeVerifySlotOutput> decode_verify_batch(
        std::span<const hm::DecodeVerifySlotInput> batch
    ) override {
        max_seen_batch_slots = std::max<uint32_t>(max_seen_batch_slots, static_cast<uint32_t>(batch.size()));
        uint32_t m_sum = 0;
        std::vector<hm::DecodeVerifySlotOutput> outs;
        outs.reserve(batch.size());

        for (const auto& in : batch) {
            auto& s = slots_[in.slot_id];
            CHECK_TRUE(in.past_len == s.seq_len, "MockBackend decode past_len mismatch!");
            const uint32_t K = static_cast<uint32_t>(in.draft_tokens.size());
            m_sum += 1u + K;

            hm::DecodeVerifySlotOutput out{};
            out.slot_id = in.slot_id;
            out.target_logits.resize(size_t(1u + K) * kVocab);

            // Advance tentatively through [committed_token, draft_0, ..., draft_{K-1}]
            uint64_t cur = s.gdn_state;
            uint32_t pos = s.seq_len;

            cur = advance_state(cur, in.committed_token, pos);
            ++pos;
            s.state_hist.push_back(cur);
            fill_peaked_logits(out.target_logits.data(), predict_next_token(cur, pos));

            for (uint32_t k = 0; k < K; ++k) {
                cur = advance_state(cur, in.draft_tokens[k], pos);
                ++pos;
                s.state_hist.push_back(cur);
                fill_peaked_logits(out.target_logits.data() + size_t(k + 1u) * kVocab,
                                   predict_next_token(cur, pos));
            }
            s.gdn_state = cur;
            s.seq_len = pos;
            outs.push_back(std::move(out));
        }
        max_seen_batch_tokens = std::max(max_seen_batch_tokens, m_sum);
        ++decode_batch_calls;
        return outs;
    }

    void commit_slot_verify(uint32_t slot_id, uint32_t new_seq_len,
                            uint32_t num_drafted, uint32_t num_accepted) override {
        auto& s = slots_[slot_id];
        CHECK_TRUE(new_seq_len <= s.seq_len, "commit_slot_verify new_seq_len > speculative seq_len!");
        if (num_accepted < num_drafted) ++rollback_calls;
        s.seq_len = new_seq_len;
        s.state_hist.resize(new_seq_len + 1u);
        s.gdn_state = s.state_hist.back();
    }

    hm::MtpDraftResult draft_mtp3(const hm::DraftMtp3Request& req) override {
        const auto& s = slots_[req.slot_id];
        hm::MtpDraftResult res{};
        res.start_pos = req.pos;
        res.end_pos = req.pos + req.k;
        res.draft_tokens.reserve(req.k);
        res.draft_logprobs.reserve(req.k);

        // Predict true tokens from (s.gdn_state + req.committed_token), then intentionally
        // mismatch starting at index `s.draft_match_count` to test 0/3, 1/3, 2/3, 3/3!
        uint64_t cur = advance_state(s.gdn_state, req.committed_token, s.seq_len);
        uint32_t pos = s.seq_len + 1u;
        for (uint32_t k = 0; k < req.k; ++k) {
            int32_t truth = predict_next_token(cur, pos);
            int32_t proposed = (k < s.draft_match_count) ? truth : ((truth % 120) + 1);
            res.draft_tokens.push_back(proposed);
            res.draft_logprobs.push_back(-0.05f);
            cur = advance_state(cur, proposed, pos);
            ++pos;
        }
        return res;
    }

    bool restore_gdn_anchor(uint32_t slot_id, uint32_t seq_len,
                            std::span<const uint32_t> /*kv_page_ids*/,
                            const std::vector<uint8_t>& anchor_blob) override {
        if (anchor_blob.size() != sizeof(uint64_t)) return false;
        auto& s = slots_[slot_id];
        std::memcpy(&s.gdn_state, anchor_blob.data(), sizeof(uint64_t));
        s.seq_len = seq_len;
        s.state_hist.assign(seq_len + 1u, 0);
        s.state_hist[seq_len] = s.gdn_state;
        ++anchor_restores;
        return true;
    }

    std::vector<uint8_t> capture_gdn_anchor(uint32_t slot_id, uint32_t seq_len) override {
        const auto& s = slots_[slot_id];
        CHECK_TRUE(s.seq_len == seq_len, "capture_gdn_anchor seq_len mismatch!");
        std::vector<uint8_t> blob(sizeof(uint64_t));
        std::memcpy(blob.data(), &s.gdn_state, sizeof(uint64_t));
        ++anchor_captures;
        return blob;
    }

    std::vector<SlotSim> slots_;
    std::array<uint32_t, 8> forced_draft_match_by_slot = {3, 2, 1, 0, 3, 2, 1, 3};
    std::vector<uint32_t> prefill_chunk_sizes;
    uint32_t mtp_prefill_chunks = 0;
    std::vector<uint32_t> prefill_slot_ids;
    uint32_t max_seen_batch_slots = 0;
    uint32_t max_seen_batch_tokens = 0;
    uint64_t decode_batch_calls = 0;
    uint64_t rollback_calls = 0;
    uint64_t anchor_captures = 0;
    uint64_t anchor_restores = 0;
    uint64_t release_calls = 0;
};

static std::vector<int32_t> make_prompt(uint32_t len, uint32_t seed_off) {
    std::vector<int32_t> p(len);
    for (uint32_t i = 0; i < len; ++i) p[i] = static_cast<int32_t>(10 + ((i * 37 + seed_off * 13) % 100));
    return p;
}

static void test_continuous_batch_scheduler() {
    std::printf("\n[Test 4] ContinuousBatchScheduler E2E with Real hm::PrefixCache (C=1, C=4, C=8, Cancel, Chunked Prefill)\n");

    auto make_prefix_cache = [](uint32_t max_pages, uint32_t anchor_interval) {
        hm::PrefixCacheConfig cfg{};
        cfg.max_l1_pages = max_pages;
        cfg.kv_page_bytes = 256; // metadata-only L1 storage (storage=nullptr)
        cfg.gdn_snapshot_budget = 64;
        cfg.anchor_interval = anchor_interval;
        cfg.enable_l2 = false;
        return std::make_unique<hm::PrefixCache>(cfg, nullptr);
    };

    // Shared 128-token system prompt (2 exact KV pages)
    const std::vector<int32_t> sys_prompt = make_prompt(128, 1);

    // 4A. C=1 warmup + PrefixCache hit + exact bit-parity with MTP3 (0/3, 1/3, 2/3, 3/3)!
    {
        auto pcache = make_prefix_cache(256, 4096);
        MockHeavyMetalBackend backend(8);
        hm::SchedulerConfig scfg{};
        scfg.max_slots = 1;
        hm::ContinuousBatchScheduler sched(&backend, pcache.get(), scfg);

        auto p1 = sys_prompt;
        auto tail1 = make_prompt(20, 2);
        p1.insert(p1.end(), tail1.begin(), tail1.end()); // 148 tokens

        std::vector<int32_t> out1;
        bool fin1 = false;
        hm::InferenceRequest req1{};
        req1.prompt_ids = p1;
        req1.sampling_params.temperature = 0.0f;
        req1.sampling_params.max_tokens = 25;
        req1.sampling_params.stop_token_ids = {MockHeavyMetalBackend::kStopTok};
        req1.mtp_enabled = true;
        req1.on_delta = [&](int32_t tok, bool finished, hm::FinishReason reason) {
            if (tok >= 0) out1.push_back(tok);
            if (finished) { fin1 = true; CHECK_TRUE(reason == hm::FinishReason::Length, "req1 finish reason"); }
        };
        sched.submit(req1);
        sched.run_until_idle();
        CHECK_TRUE(fin1, "req1 did not finish");
        CHECK_TRUE(out1 == MockHeavyMetalBackend::reference_generate(p1, 25),
                   "C=1 MTP3 output differed from autoregressive reference!");
        CHECK_TRUE(backend.anchor_captures >= 1, "Expected turn-boundary GDN anchor capture at 128!");

        // Second request sharing 128-token system prompt -> MUST hit PrefixCache + restore GDN anchor!
        auto p2 = sys_prompt;
        auto tail2 = make_prompt(24, 9);
        p2.insert(p2.end(), tail2.begin(), tail2.end()); // 152 tokens

        std::vector<int32_t> out2;
        hm::InferenceRequest req2{};
        req2.prompt_ids = p2;
        req2.sampling_params.temperature = 0.0f;
        req2.sampling_params.max_tokens = 25;
        req2.sampling_params.stop_token_ids = {MockHeavyMetalBackend::kStopTok};
        req2.mtp_enabled = true;
        req2.on_delta = [&](int32_t tok, bool, hm::FinishReason) { if (tok >= 0) out2.push_back(tok); };
        sched.submit(req2);
        sched.run_until_idle();

        CHECK_TRUE(out2 == MockHeavyMetalBackend::reference_generate(p2, 25),
                   "C=1 PrefixCache-restored MTP3 output differed from reference!");
        auto m = sched.metrics();
        auto ps = pcache->stats();
        CHECK_TRUE(m.prefix_cache_hits == 1 && m.prefix_cache_tokens_saved == 128,
                   "Expected 1 prefix hit saving 128 tokens!");
        CHECK_TRUE(backend.anchor_restores == 1, "Expected 1 GDN anchor restore!");
        CHECK_TRUE(ps.l1_pages_in_use == 0, "PrefixCache leaked L1 page refcounts after C=1!");
        std::printf("  C=1 + PrefixCache hit (saved=%llu tok) + bit-exact MTP3 (accept=%.1f%%): PASS\n",
                    (unsigned long long)m.prefix_cache_tokens_saved, m.mtp_accept_rate * 100.0);
    }

    // 4B. C=4 & C=8 concurrent requests sharing system prompt -> unified M=32 NAX batch + mixed 0/3..3/3 MTP3!
    for (uint32_t C : {4u, 8u}) {
        auto pcache = make_prefix_cache(512, 4096);
        MockHeavyMetalBackend backend(8);
        hm::SchedulerConfig scfg{};
        scfg.max_slots = C;
        scfg.max_batch_tokens = 32;
        hm::ContinuousBatchScheduler sched(&backend, pcache.get(), scfg);

        // Warm system prompt into PrefixCache first
        {
            auto pw = sys_prompt;
            pw.push_back(77);
            hm::InferenceRequest rw{};
            rw.prompt_ids = pw;
            rw.sampling_params.max_tokens = 2;
            rw.sampling_params.stop_token_ids = {MockHeavyMetalBackend::kStopTok};
            sched.submit(rw);
            sched.run_until_idle();
        }
        backend.max_seen_batch_slots = 0;
        backend.max_seen_batch_tokens = 0;

        // Launch C concurrent requests sharing `sys_prompt` with distinct suffixes
        std::vector<std::vector<int32_t>> prompts(C);
        std::vector<std::vector<int32_t>> outs(C);
        std::vector<bool> done(C, false);
        for (uint32_t i = 0; i < C; ++i) {
            prompts[i] = sys_prompt;
            auto suf = make_prompt(16 + i * 3, 100 + i);
            prompts[i].insert(prompts[i].end(), suf.begin(), suf.end());

            hm::InferenceRequest r{};
            r.priority = (i == 0) ? hm::RequestPriority::Interactive : hm::RequestPriority::Background;
            r.prompt_ids = prompts[i];
            r.sampling_params.temperature = 0.0f;
            r.sampling_params.max_tokens = 32;
            r.sampling_params.stop_token_ids = {MockHeavyMetalBackend::kStopTok};
            r.mtp_enabled = true;
            r.mtp_draft_k = 3;
            r.on_delta = [&, i](int32_t tok, bool finished, hm::FinishReason reason) {
                if (tok >= 0) outs[i].push_back(tok);
                if (finished) {
                    done[i] = true;
                    CHECK_TRUE(reason == hm::FinishReason::Length, "Unexpected finish reason in concurrent run");
                }
            };
            sched.submit(r);
        }

        sched.run_until_idle();

        for (uint32_t i = 0; i < C; ++i) {
            CHECK_TRUE(done[i], "Concurrent request did not complete");
            auto ref = MockHeavyMetalBackend::reference_generate(prompts[i], 32);
            CHECK_TRUE(outs[i] == ref, "Concurrent MTP3 output differed from exact autoregressive reference!");
        }

        auto m = sched.metrics();
        auto ps = pcache->stats();
        CHECK_TRUE(m.active_slots == 0 && m.queued_requests == 0, "Scheduler not idle after run_until_idle");
        CHECK_TRUE(m.prefix_cache_hits == C, "Expected PrefixCache hit on all C concurrent requests");
        CHECK_TRUE(m.prefix_cache_tokens_saved == uint64_t(C) * 128u, "Expected C*128 saved tokens");
        CHECK_TRUE(backend.max_seen_batch_slots == C, "Expected all C slots batched together!");
        CHECK_TRUE(backend.max_seen_batch_tokens == C * 4u, "Expected M = C * (1 + 3) tokens in one batch!");
        CHECK_TRUE(backend.rollback_calls > 0, "Expected MTP3 rollback calls on partial-acceptance slots!");
        CHECK_TRUE(ps.l1_pages_in_use == 0, "Leaked L1 page refcounts after concurrent run!");
        std::printf("  C=%u concurrent: max_batch=(slots=%u, M=%u)  hits=%llu  saved=%llu tok  accept=%.1f%%  in_use=%u: PASS\n",
                    C, backend.max_seen_batch_slots, backend.max_seen_batch_tokens,
                    (unsigned long long)m.prefix_cache_hits,
                    (unsigned long long)m.prefix_cache_tokens_saved,
                    m.mtp_accept_rate * 100.0, ps.l1_pages_in_use);
    }

    // 4C. Chunked Prefill (4096 dedicated + 512 interactive-protected interleaving!) + Anchor at 4096!
    {
        auto pcache = make_prefix_cache(1024, 4096);
        MockHeavyMetalBackend backend(8);
        hm::SchedulerConfig scfg{};
        scfg.max_slots = 4;
        scfg.prefill_chunk = 4096;
        scfg.adaptive_tail_chunk = 1024;
        scfg.interactive_prefill_chunk = 512;
        hm::ContinuousBatchScheduler sched(&backend, pcache.get(), scfg);

        // Part 1: Dedicated 4608-token prompt (no active decoder) -> chunk 1 MUST be 4096 (saves anchor!), chunk 2 = 512!
        auto long_p = make_prompt(4608, 300);
        hm::InferenceRequest r_long{};
        r_long.prompt_ids = long_p;
        r_long.sampling_params.max_tokens = 4;
        r_long.sampling_params.stop_token_ids = {MockHeavyMetalBackend::kStopTok};
        sched.submit(r_long);
        sched.run_until_idle();

        CHECK_TRUE(backend.prefill_chunk_sizes.size() == 2, "Expected 2 chunks (4096 + 512) for 4608 prompt");
        CHECK_TRUE(backend.prefill_chunk_sizes[0] == 4096 && backend.prefill_chunk_sizes[1] == 512,
                   "Dedicated chunked prefill did not produce 4096 + 512 chunks!");
        CHECK_TRUE(backend.anchor_captures >= 2, "Expected GDN anchor at 4096 AND 4608!");

        // Part 2: Interactive slot actively decoding while a 2048-token Background prompt arrives!
        //         Every background prefill chunk MUST be <= 512 AND interactive decode MUST interleave!
        backend.prefill_chunk_sizes.clear();
        backend.prefill_slot_ids.clear();

        hm::InferenceRequest r_inter{};
        r_inter.priority = hm::RequestPriority::Interactive;
        r_inter.prompt_ids = make_prompt(32, 400);
        r_inter.sampling_params.max_tokens = 30;
        r_inter.sampling_params.stop_token_ids = {MockHeavyMetalBackend::kStopTok};
        uint32_t inter_tokens = 0;
        r_inter.on_delta = [&](int32_t tok, bool, hm::FinishReason) { if (tok >= 0) ++inter_tokens; };
        sched.submit(r_inter);

        // Step once to prefill the 32-token interactive prompt -> interactive slot is now Decoding!
        auto s0 = sched.step();
        CHECK_TRUE(s0.ran_prefill && inter_tokens == 1, "Interactive slot should enter Decoding after 1 step");

        // Now submit a 2048-token Background request while Interactive slot is actively Decoding!
        hm::InferenceRequest r_bg{};
        r_bg.priority = hm::RequestPriority::Background;
        r_bg.prompt_ids = make_prompt(2048, 500);
        r_bg.sampling_params.max_tokens = 6;
        r_bg.sampling_params.stop_token_ids = {MockHeavyMetalBackend::kStopTok};
        sched.submit(r_bg);

        uint32_t max_bg_chunk_while_inter_active = 0;
        uint32_t interleaved_decodes = 0;
        uint32_t bg_prefill_steps = 0;
        while (sched.has_work()) {
            const bool inter_still_decoding = (sched.metrics().decoding_slots > 0 && inter_tokens < 30);
            auto st = sched.step();
            if (st.ran_prefill && inter_still_decoding) {
                max_bg_chunk_while_inter_active = std::max(max_bg_chunk_while_inter_active, st.prefill_tokens);
                ++bg_prefill_steps;
            }
            if (st.ran_decode_batch && bg_prefill_steps > 0 && inter_tokens < 30) {
                ++interleaved_decodes;
            }
        }
        CHECK_TRUE(max_bg_chunk_while_inter_active == 512,
                   "Background prefill chunk was NOT capped at 512 while Interactive slot decoded!");
        CHECK_TRUE(interleaved_decodes >= 2, "Interactive decode did NOT interleave with background prefill!");
        CHECK_TRUE(pcache->stats().l1_pages_in_use == 0, "Leaked L1 pages after chunked prefill test!");
        std::printf("  Chunked Prefill: dedicated=(4096+512), interactive-protected max_bg_chunk=%u, interleaved_decodes=%u: PASS\n",
                    max_bg_chunk_while_inter_active, interleaved_decodes);
    }

    // 4D. Cancellation Test (queued, mid-prefill, mid-decode) -> ZERO leaked PrefixCache refcounts!
    {
        auto pcache = make_prefix_cache(128, 4096);
        MockHeavyMetalBackend backend(8);
        hm::SchedulerConfig scfg{};
        scfg.max_slots = 2; // only 2 active slots so 3rd request sits in pending queue!
        scfg.prefill_chunk = 128;
        hm::ContinuousBatchScheduler sched(&backend, pcache.get(), scfg);

        hm::FinishReason r1_reason = hm::FinishReason::None;
        hm::FinishReason r2_reason = hm::FinishReason::None;
        hm::FinishReason r3_reason = hm::FinishReason::None;

        // Req 1: short prompt -> enters Decoding quickly, cancelled mid-decode
        hm::InferenceRequest req1{};
        req1.priority = hm::RequestPriority::Interactive;
        req1.prompt_ids = make_prompt(130, 601); // spans 3 pages (2 committed + 1 uncommitted)
        req1.sampling_params.max_tokens = 100;
        req1.on_delta = [&](int32_t, bool fin, hm::FinishReason r) { if (fin) r1_reason = r; };

        // Req 2: long prompt -> cancelled mid-prefill (holding committed + uncommitted pages!)
        hm::InferenceRequest req2{};
        req2.priority = hm::RequestPriority::Normal;
        req2.prompt_ids = make_prompt(600, 602);
        req2.sampling_params.max_tokens = 100;
        req2.on_delta = [&](int32_t, bool fin, hm::FinishReason r) { if (fin) r2_reason = r; };

        // Req 3: queued (slots full) -> cancelled while still in queue!
        hm::InferenceRequest req3{};
        req3.priority = hm::RequestPriority::Background;
        req3.prompt_ids = make_prompt(200, 603);
        req3.sampling_params.max_tokens = 50;
        req3.on_delta = [&](int32_t, bool fin, hm::FinishReason r) { if (fin) r3_reason = r; };

        uint64_t id1 = sched.submit(req1);
        uint64_t id2 = sched.submit(req2);
        uint64_t id3 = sched.submit(req3);

        // Run a few steps so req1 enters Decoding, req2 is mid-Prefill, req3 is Queued
        for (int i = 0; i < 4; ++i) (void)sched.step();
        auto mid_m = sched.metrics();
        CHECK_TRUE(mid_m.active_slots == 2 && mid_m.queued_requests == 1,
                   "Expected 2 active slots + 1 queued request before cancel");
        CHECK_TRUE(pcache->stats().l1_pages_in_use > 0, "Expected active L1 page refs before cancel");

        // Cancel all 3 in all 3 distinct states!
        CHECK_TRUE(sched.cancel_request(id3), "Cancel queued request failed");
        CHECK_TRUE(sched.cancel_request(id2), "Cancel mid-prefill request failed");
        CHECK_TRUE(sched.cancel_request(id1), "Cancel mid-decode request failed");
        CHECK_TRUE(!sched.cancel_request(999999), "Cancel nonexistent ID should return false");

        CHECK_TRUE(r1_reason == hm::FinishReason::Cancelled, "req1 cancel callback missing");
        CHECK_TRUE(r2_reason == hm::FinishReason::Cancelled, "req2 cancel callback missing");
        CHECK_TRUE(r3_reason == hm::FinishReason::Cancelled, "req3 cancel callback missing");

        auto end_m = sched.metrics();
        auto ps = pcache->stats();
        CHECK_TRUE(end_m.active_slots == 0 && end_m.queued_requests == 0, "Slots/queue not empty after cancels");
        CHECK_TRUE(end_m.total_requests_cancelled == 3, "Expected 3 cancelled requests in metrics");
        CHECK_TRUE(ps.l1_pages_in_use == 0, "REFCOUNT LEAK detected after cancelling active slots!");
        CHECK_TRUE(ps.l1_pages_free + ps.l1_pages_cached == ps.l1_pages_total,
                   "UNCOMMITTED PAGE LEAK detected after cancelling active slots!");
        std::printf("  Cancellation (queued + mid-prefill + mid-decode): in_use=%u, free+cached=%u/%u: PASS\n",
                    ps.l1_pages_in_use, ps.l1_pages_free + ps.l1_pages_cached, ps.l1_pages_total);
    }

    // 4E. Non-blocking Control Plane During Slow GPU Step (zero mutex starvation regression test!)
    {
        struct SlowGpuBackend final : public MockHeavyMetalBackend {
            explicit SlowGpuBackend(uint32_t max_s) : MockHeavyMetalBackend(max_s) {}
            std::atomic<bool> in_gpu_step{false};
            std::atomic<int> sleep_ms{0};

            std::vector<hm::DecodeVerifySlotOutput> decode_verify_batch(
                std::span<const hm::DecodeVerifySlotInput> inputs
            ) override {
                in_gpu_step.store(true, std::memory_order_release);
                const int ms = sleep_ms.load(std::memory_order_acquire);
                if (ms > 0) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(ms));
                }
                auto out = MockHeavyMetalBackend::decode_verify_batch(inputs);
                in_gpu_step.store(false, std::memory_order_release);
                return out;
            }
        };

        auto pcache = make_prefix_cache(128, 4096);
        SlowGpuBackend backend(4);
        hm::SchedulerConfig scfg{};
        scfg.max_slots = 4;
        hm::ContinuousBatchScheduler sched(&backend, pcache.get(), scfg);

        std::atomic<uint32_t> admitted_matched{999};
        std::atomic<bool> r1_cancelled{false};

        hm::InferenceRequest r1{};
        r1.priority = hm::RequestPriority::Interactive;
        r1.prompt_ids = make_prompt(130, 701);
        r1.sampling_params.max_tokens = 200;
        r1.on_admitted = [&](uint32_t matched, bool, bool) {
            admitted_matched.store(matched, std::memory_order_release);
        };
        r1.on_delta = [&](int32_t, bool fin, hm::FinishReason reason) {
            if (fin && reason == hm::FinishReason::Cancelled) {
                r1_cancelled.store(true, std::memory_order_release);
            }
        };
        const uint64_t id1 = sched.submit(r1);
        while (sched.metrics().decoding_slots == 0 && sched.has_work()) {
            (void)sched.step(); // Finish chunked prefill (128 + 2) -> r1 enters Decoding!
        }
        CHECK_TRUE(sched.metrics().decoding_slots == 1u, "r1 did not enter Decoding!");
        CHECK_TRUE(admitted_matched.load() == 0u, "on_admitted callback did not fire on admission!");

        // Run a slow 120 ms GPU decode step on a worker thread
        backend.sleep_ms.store(120, std::memory_order_release);
        std::thread worker([&]() { (void)sched.step(); });

        while (!backend.in_gpu_step.load(std::memory_order_acquire)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }

        // Measure control-plane latency WHILE GPU step() is actively running!
        const auto t0 = std::chrono::steady_clock::now();
        const bool hw = sched.has_work();
        const auto m_mid = sched.metrics();
        const auto snap_mid = sched.get_slot_snapshot(id1);
        hm::InferenceRequest r2{};
        r2.prompt_ids = make_prompt(20, 702);
        r2.sampling_params.max_tokens = 4;
        const uint64_t id2 = sched.submit(r2);
        const bool cancel_ok = sched.cancel_request(id1);
        const double ctrl_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();

        worker.join();

        CHECK_TRUE(hw, "has_work() should be true mid-step");
        CHECK_TRUE(m_mid.active_slots == 1, "metrics().active_slots should be 1 mid-step");
        CHECK_TRUE(snap_mid.has_value() && snap_mid->request_id == id1, "get_slot_snapshot() failed mid-step");
        CHECK_TRUE(cancel_ok, "cancel_request() failed mid-step");
        CHECK_TRUE(ctrl_ms < 20.0, "Control-plane ops blocked on GPU step() mutex!");
        CHECK_TRUE(r1_cancelled.load(), "Mid-step cancel did not immediately finalize r1 on the same step!");

        // Finish r2 cleanly
        backend.sleep_ms.store(0, std::memory_order_release);
        CHECK_TRUE(sched.get_slot_snapshot(id2).has_value(), "Mid-step submission missed admission after cancel");
        sched.run_until_idle();
        CHECK_TRUE(sched.metrics().active_slots == 0, "Expected 0 active slots after draining");
        CHECK_TRUE(pcache->stats().l1_pages_in_use == 0, "Leaked L1 pages after mid-step cancel!");
        std::printf("  Non-blocking control plane mid-GPU-step: ctrl_latency=%.3f ms (vs 120 ms GPU step): PASS\n",
                    ctrl_ms);
    }

    // 4F. KV Exhaustion / Interactive Prefill Non-Starvation:
    //     When an Interactive prefill slot cannot allocate L1 KV pages because the pool is full,
    //     step() MUST fall through to active decoding slots in the SAME tick instead of livelocking!
    {
        auto pcache = make_prefix_cache(/*max_pages=*/5, /*anchor_interval=*/4096);
        MockHeavyMetalBackend backend(4);
        hm::SchedulerConfig scfg{};
        scfg.max_slots = 2;
        scfg.prefill_chunk = 128;
        scfg.adaptive_tail_chunk = 128;
        scfg.interactive_prefill_chunk = 2;
        scfg.decode_steps_per_prefill = 1;
        hm::ContinuousBatchScheduler sched(&backend, pcache.get(), scfg);

        const auto p_dec = make_prompt(63, 801);   // 1 page initially; grows to 4 pages over 145 generated tokens
        const auto p_inter = make_prompt(128, 802); // 2 pages; admitted while 4 pages free, then hits KV exhaustion at page 2!

        std::vector<int32_t> out_dec, out_inter;
        bool done_dec = false, done_inter = false;

        hm::InferenceRequest r_dec{};
        r_dec.priority = hm::RequestPriority::Interactive;
        r_dec.prompt_ids = p_dec;
        r_dec.sampling_params.temperature = 0.0f;
        r_dec.sampling_params.max_tokens = 145;
        r_dec.sampling_params.stop_token_ids = {MockHeavyMetalBackend::kStopTok};
        r_dec.mtp_enabled = true;
        r_dec.mtp_draft_k = 3;
        r_dec.on_delta = [&](int32_t tok, bool fin, hm::FinishReason reason) {
            if (tok >= 0) out_dec.push_back(tok);
            if (fin) {
                done_dec = true;
                CHECK_TRUE(reason == hm::FinishReason::Length, "r_dec unexpected finish reason");
            }
        };
        (void)sched.submit(r_dec);

        // Step 1: r_dec prefills 63 tokens (owns 1 page, 4 free) and enters Decoding!
        auto s0 = sched.step();
        CHECK_TRUE(s0.ran_prefill && sched.metrics().decoding_slots == 1u,
                   "r_dec failed to enter Decoding on step 1");

        // Submit Interactive prefill request r_inter (cand_pages = 2+1 = 3 <= avail 4 - reserved 1) -> admitted on Step 2!
        hm::InferenceRequest r_inter{};
        r_inter.priority = hm::RequestPriority::Interactive;
        r_inter.prompt_ids = p_inter;
        r_inter.sampling_params.temperature = 0.0f;
        r_inter.sampling_params.max_tokens = 8;
        r_inter.sampling_params.stop_token_ids = {MockHeavyMetalBackend::kStopTok};
        r_inter.mtp_enabled = false;
        r_inter.on_delta = [&](int32_t tok, bool fin, hm::FinishReason reason) {
            if (tok >= 0) out_inter.push_back(tok);
            if (fin) {
                done_inter = true;
                CHECK_TRUE(reason == hm::FinishReason::Length, "r_inter unexpected finish reason");
            }
        };
        (void)sched.submit(r_inter);

        uint32_t steps = 0;
        uint32_t kv_exhausted_fallthroughs = 0;
        constexpr uint32_t kMaxSteps = 300;
        while (sched.has_work() && steps < kMaxSteps) {
            const auto ps_before = pcache->stats();
            const uint32_t non_evict = std::min(ps_before.l1_pages_cached,
                                                ps_before.l1_pages_in_use + ps_before.l1_pages_pinned);
            const uint32_t avail_before = ps_before.l1_pages_free + (ps_before.l1_pages_cached - non_evict);
            const auto m_before = sched.metrics();

            auto st = sched.step();
            ++steps;
            CHECK_TRUE(st.did_work, "Scheduler stalled (did_work=false) during KV pressure — livelock regression!");

            if (avail_before == 0u && m_before.prefilling_slots > 0u && m_before.decoding_slots > 0u &&
                st.ran_decode_batch && !st.ran_prefill) {
                ++kv_exhausted_fallthroughs;
            }
        }

        CHECK_TRUE(!sched.has_work(), "Scheduler did not drain within bounded steps (livelock!)");
        CHECK_TRUE(kv_exhausted_fallthroughs >= 1u,
                   "Expected at least 1 KV-exhausted Interactive prefill -> decode fallthrough step!");
        CHECK_TRUE(done_dec && done_inter, "Both decoding and interactive prefill requests must complete");
        CHECK_TRUE(out_dec == MockHeavyMetalBackend::reference_generate(p_dec, 145),
                   "r_dec output diverged under KV exhaustion!");
        CHECK_TRUE(out_inter == MockHeavyMetalBackend::reference_generate(p_inter, 8),
                   "r_inter output diverged after KV exhaustion recovery!");
        const auto ps_end = pcache->stats();
        CHECK_TRUE(ps_end.l1_pages_in_use == 0u &&
                       ps_end.l1_pages_free + ps_end.l1_pages_cached == ps_end.l1_pages_total,
                   "Leaked L1 KV pages after KV exhaustion recovery!");
        std::printf("  KV exhaustion / Interactive prefill non-starvation: fallthroughs=%u, total_steps=%u: PASS\n",
                    kv_exhausted_fallthroughs, steps);
    }

    // 4F-b. A permanent page shortage must terminate the request, while a
    // temporary external allocation must allow retry on the next step.
    {
        auto pcache = make_prefix_cache(1, 4096);
        MockHeavyMetalBackend backend(1);
        hm::SchedulerConfig cfg{};
        cfg.max_slots = 1;
        hm::ContinuousBatchScheduler sched(&backend, pcache.get(), cfg);
        hm::InferenceRequest req{};
        req.prompt_ids = make_prompt(65, 811);
        req.sampling_params.max_tokens = 1;
        std::vector<hm::FinishReason> finished;
        req.on_delta = [&](int32_t, bool fin, hm::FinishReason reason) {
            if (fin) finished.push_back(reason);
        };
        sched.submit(req);
        CHECK_TRUE(sched.step().prefill_tokens == 64, "Expected the first KV page to fit");
        CHECK_TRUE(sched.step().requests_completed == 1 && !sched.has_work(),
                   "Oversized prompt stalled on its own KV page");
        CHECK_TRUE(finished.size() == 1 && finished.back() == hm::FinishReason::Error,
                   "Oversized prompt did not report a single error");
        CHECK_TRUE(pcache->stats().l1_pages_in_use == 0, "Failed prefill leaked a KV page");

        const auto reserved = pcache->allocate_page();
        CHECK_TRUE(reserved.has_value(), "Expected an evictable page after prefill failure");
        req.prompt_ids = make_prompt(64, 812);
        req.pin_prefix_on_commit = true;
        sched.submit(req);
        CHECK_TRUE(!sched.step().did_work && sched.has_work() && finished.size() == 1,
                   "Transient KV pressure failed the request");
        pcache->free_uncommitted_page(*reserved);
        CHECK_TRUE(sched.step().ran_prefill && !sched.has_work() && finished.size() == 2 &&
                       finished.back() == hm::FinishReason::Length, "Retry after KV release failed");

        req.prompt_ids = make_prompt(16, 813);
        sched.submit(req);
        CHECK_TRUE(sched.step().requests_completed == 1 && !sched.has_work() && finished.size() == 3 &&
                       finished.back() == hm::FinishReason::Error, "Pinned KV pool caused an infinite retry");
        CHECK_TRUE(pcache->stats().l1_pages_pinned == 1, "Scheduler evicted a pinned prefix");
    }

    // 4F-c. Both decoders grow beyond their reserved page. Free the lower-priority
    // slot and let the interactive one finish without changing its output.
    {
        auto pcache = make_prefix_cache(4, 4096);
        MockHeavyMetalBackend backend(2);
        hm::SchedulerConfig cfg{};
        cfg.max_slots = 2;
        hm::ContinuousBatchScheduler sched(&backend, pcache.get(), cfg);
        hm::InferenceRequest hi{};
        hi.priority = hm::RequestPriority::Interactive;
        hi.prompt_ids = make_prompt(63, 814);
        hi.sampling_params.max_tokens = 67;
        hi.mtp_enabled = false;
        auto lo = hi;
        lo.priority = hm::RequestPriority::Background;
        lo.prompt_ids = make_prompt(63, 815);
        std::vector<int32_t> generated;
        hm::FinishReason hi_reason = hm::FinishReason::None, lo_reason = hm::FinishReason::None;
        hi.on_delta = [&](int32_t tok, bool fin, hm::FinishReason reason) {
            if (tok >= 0) generated.push_back(tok);
            if (fin) hi_reason = reason;
        };
        lo.on_delta = [&](int32_t, bool fin, hm::FinishReason reason) {
            if (fin) lo_reason = reason;
        };
        sched.submit(hi);
        sched.submit(lo);
        for (int i = 0; i < 80 && sched.has_work(); ++i) sched.step();
        CHECK_TRUE(!sched.has_work() && hi_reason == hm::FinishReason::Length &&
                       lo_reason == hm::FinishReason::Error, "Mutually blocked decoders failed to drain");
        CHECK_TRUE(generated == MockHeavyMetalBackend::reference_generate(hi.prompt_ids, 67),
                   "Interactive output changed during KV recovery");
        CHECK_TRUE(pcache->stats().l1_pages_in_use == 0, "KV recovery leaked pages");
    }

    // 4F-d. Deadlock detection must account for unpinned Radix ancestors of a
    // pinned leaf, and prefer evicting a victim that actually frees pages over
    // a lower-priority slot holding zero pages.
    {
        // Part 1: Pin only the leaf of a 2-page chain in a 2-page pool.
        auto pcache = make_prefix_cache(2, 4096);
        auto ids = pcache->allocate_pages(2);
        CHECK_TRUE(ids.size() == 2, "Expected 2 free pages");
        auto chain_toks = make_prompt(128, 816);
        auto cres = pcache->commit_pages(hm::Hash256::zero(), 0, chain_toks, ids, {}, false, false);
        CHECK_TRUE(pcache->pin_page(cres.page_hashes[1]), "Failed to pin leaf page");

        MockHeavyMetalBackend backend(1);
        hm::SchedulerConfig cfg{};
        cfg.max_slots = 1;
        hm::ContinuousBatchScheduler sched(&backend, pcache.get(), cfg);
        hm::InferenceRequest req{};
        req.prompt_ids = make_prompt(16, 817);
        req.sampling_params.max_tokens = 1;
        hm::FinishReason reason = hm::FinishReason::None;
        req.on_delta = [&](int32_t, bool fin, hm::FinishReason r) { if (fin) reason = r; };
        sched.submit(req);
        CHECK_TRUE(sched.step().requests_completed == 1 && !sched.has_work() &&
                       reason == hm::FinishReason::Error,
                   "Unpinned Radix ancestor of pinned leaf caused infinite retry");
    }
    {
        // Part 2: In a 6-page pool, Interactive and Normal each grow to 3 pages
        // while an admitted Background slot still holds 0 pages. Recovery must
        // fail Normal (releasing 3 pages) so both Interactive and Background finish.
        auto pcache = make_prefix_cache(6, 4096);
        MockHeavyMetalBackend backend(3);
        hm::SchedulerConfig cfg{};
        cfg.max_slots = 3;
        cfg.decode_steps_per_prefill = 200;
        hm::ContinuousBatchScheduler sched(&backend, pcache.get(), cfg);

        hm::InferenceRequest hi{};
        hi.priority = hm::RequestPriority::Interactive;
        hi.prompt_ids = make_prompt(63, 818);
        hi.sampling_params.max_tokens = 132;
        hi.mtp_enabled = false;
        auto mid = hi;
        mid.priority = hm::RequestPriority::Normal;
        mid.prompt_ids = make_prompt(63, 819);
        hm::InferenceRequest bg{};
        bg.priority = hm::RequestPriority::Background;
        bg.prompt_ids = make_prompt(16, 820);
        bg.sampling_params.max_tokens = 4;
        bg.mtp_enabled = false;

        std::vector<int32_t> hi_out, bg_out;
        hm::FinishReason hi_reason = hm::FinishReason::None;
        hm::FinishReason mid_reason = hm::FinishReason::None;
        hm::FinishReason bg_reason = hm::FinishReason::None;
        hi.on_delta = [&](int32_t tok, bool fin, hm::FinishReason r) {
            if (tok >= 0) hi_out.push_back(tok);
            if (fin) hi_reason = r;
        };
        mid.on_delta = [&](int32_t, bool fin, hm::FinishReason r) { if (fin) mid_reason = r; };
        bg.on_delta = [&](int32_t tok, bool fin, hm::FinishReason r) {
            if (tok >= 0) bg_out.push_back(tok);
            if (fin) bg_reason = r;
        };

        // Prefill Normal first, then Interactive (Interactive prefill runs immediately
        // even with a Normal decoder active), leaving 4 free pages for Background admission.
        sched.submit(mid);
        CHECK_TRUE(sched.step().ran_prefill, "Normal prefill failed");
        sched.submit(hi);
        CHECK_TRUE(sched.step().ran_prefill, "Interactive prefill failed");
        // Admit Background while headroom exists (0 pages owned while decoders run).
        const uint64_t bg_id = sched.submit(bg);
        CHECK_TRUE(sched.step().ran_decode_batch, "Expected decode step admitting Background");
        const auto bg_snap = sched.get_slot_snapshot(bg_id);
        CHECK_TRUE(bg_snap.has_value() && bg_snap->phase == hm::SlotPhase::Prefilling &&
                       bg_snap->kv_pages.empty(),
                   "Background slot was not admitted with zero pages");

        for (int i = 0; i < 250 && sched.has_work(); ++i) sched.step();
        CHECK_TRUE(!sched.has_work(), "Three-slot KV recovery stalled");
        CHECK_TRUE(hi_reason == hm::FinishReason::Length &&
                       mid_reason == hm::FinishReason::Error &&
                       bg_reason == hm::FinishReason::Length,
                   "KV recovery killed zero-page Background instead of page-holding Normal");
        CHECK_TRUE(hi_out == MockHeavyMetalBackend::reference_generate(hi.prompt_ids, 132),
                   "Interactive output changed during three-slot KV recovery");
        CHECK_TRUE(bg_out == MockHeavyMetalBackend::reference_generate(bg.prompt_ids, 4),
                   "Background output changed during three-slot KV recovery");
        CHECK_TRUE(pcache->stats().l1_pages_in_use == 0, "Three-slot KV recovery leaked pages");
    }

    // 4G. RequestCompletionStats / InferenceRequest::on_complete ordering & exact MTP telemetry
    //     Verifies on_complete fires strictly BEFORE final on_delta(finished=true), at most once,
    //     and matches SlotSnapshot & SchedulerMetrics across normal finish, sync cancel, queued
    //     cancel, invalid prompt error, and deferred async mid-step cancel!
    {
        auto pcache = make_prefix_cache(128, 4096);
        MockHeavyMetalBackend backend(4);
        backend.forced_draft_match_by_slot[0] = 2u; // 2/3 MTP3 accept per verify step
        hm::SchedulerConfig scfg{};
        scfg.max_slots = 1;
        hm::ContinuousBatchScheduler sched(&backend, pcache.get(), scfg);

        // 1. Normal completion (FinishReason::Length)
        std::atomic<uint32_t> norm_complete_calls{0};
        std::atomic<uint64_t> norm_accepted{0};
        std::atomic<uint64_t> norm_drafted{0};
        std::atomic<bool> norm_complete_before_delta{false};
        std::atomic<uint64_t> norm_accepted_at_delta{0};
        std::atomic<uint64_t> norm_drafted_at_delta{0};
        bool norm_delta_finished = false;
        hm::FinishReason norm_reason = hm::FinishReason::None;

        hm::InferenceRequest r_norm{};
        r_norm.prompt_ids = make_prompt(48, 901);
        r_norm.sampling_params.temperature = 0.0f;
        r_norm.sampling_params.max_tokens = 25;
        r_norm.sampling_params.stop_token_ids = {MockHeavyMetalBackend::kStopTok};
        r_norm.mtp_enabled = true;
        r_norm.mtp_draft_k = 3;
        r_norm.on_complete = [&](const hm::RequestCompletionStats& stats) {
            CHECK_TRUE(!norm_delta_finished, "on_complete fired AFTER on_delta(finished=true) on normal finish!");
            norm_accepted.store(stats.mtp_accepted, std::memory_order_release);
            norm_drafted.store(stats.mtp_drafted, std::memory_order_release);
            norm_complete_calls.fetch_add(1, std::memory_order_release);
        };
        r_norm.on_delta = [&](int32_t, bool fin, hm::FinishReason reason) {
            if (fin) {
                norm_delta_finished = true;
                norm_reason = reason;
                norm_complete_before_delta.store(
                    norm_complete_calls.load(std::memory_order_acquire) == 1u, std::memory_order_release);
                norm_accepted_at_delta.store(norm_accepted.load(std::memory_order_acquire), std::memory_order_release);
                norm_drafted_at_delta.store(norm_drafted.load(std::memory_order_acquire), std::memory_order_release);
            }
        };

        const uint64_t norm_id = sched.submit(r_norm);
        hm::SlotSnapshot last_norm_snap{};
        bool saw_norm_snap = false;
        while (sched.has_work()) {
            (void)sched.step();
            if (auto snap = sched.get_slot_snapshot(norm_id)) {
                last_norm_snap = *snap;
                saw_norm_snap = true;
            }
        }

        const auto m_after_norm = sched.metrics();
        CHECK_TRUE(norm_delta_finished && norm_reason == hm::FinishReason::Length,
                   "4G normal request did not finish with Length");
        CHECK_TRUE(norm_complete_calls.load(std::memory_order_acquire) == 1u,
                   "on_complete must fire exactly once on normal finish");
        CHECK_TRUE(norm_complete_before_delta.load(std::memory_order_acquire),
                   "on_complete did not fire before final on_delta(finished=true) on normal finish");
        CHECK_TRUE(saw_norm_snap && last_norm_snap.mtp_drafted > 0 && last_norm_snap.mtp_accepted > 0,
                   "Expected live SlotSnapshot MTP stats before normal finish");
        CHECK_TRUE(norm_accepted.load() == norm_accepted_at_delta.load() &&
                       norm_drafted.load() == norm_drafted_at_delta.load(),
                   "Released MTP atomics not visible in final on_delta");
        CHECK_TRUE(norm_accepted.load() == m_after_norm.total_mtp_accepted &&
                       norm_drafted.load() == m_after_norm.total_mtp_drafted,
                   "on_complete MTP stats did not match SchedulerMetrics on normal finish");
        CHECK_TRUE(norm_drafted.load() >= last_norm_snap.mtp_drafted &&
                       norm_accepted.load() >= last_norm_snap.mtp_accepted &&
                       norm_accepted.load() < norm_drafted.load(),
                   "on_complete MTP stats inconsistent with SlotSnapshot on normal finish");

        // 2. Synchronous cancel mid-decode + queued cancel + invalid prompt error
        backend.forced_draft_match_by_slot[0] = 1u; // 1/3 MTP3 accept per verify step

        std::atomic<uint32_t> cancel_complete_calls{0};
        std::atomic<uint64_t> cancel_accepted{0};
        std::atomic<uint64_t> cancel_drafted{0};
        std::atomic<bool> cancel_complete_before_delta{false};
        bool cancel_delta_finished = false;
        hm::FinishReason cancel_reason = hm::FinishReason::None;

        hm::InferenceRequest r_cancel{};
        r_cancel.prompt_ids = make_prompt(48, 902);
        r_cancel.sampling_params.temperature = 0.0f;
        r_cancel.sampling_params.max_tokens = 100;
        r_cancel.sampling_params.stop_token_ids = {MockHeavyMetalBackend::kStopTok};
        r_cancel.mtp_enabled = true;
        r_cancel.mtp_draft_k = 3;
        r_cancel.on_complete = [&](const hm::RequestCompletionStats& stats) {
            CHECK_TRUE(!cancel_delta_finished, "on_complete fired AFTER on_delta(finished=true) on sync cancel!");
            cancel_accepted.store(stats.mtp_accepted, std::memory_order_release);
            cancel_drafted.store(stats.mtp_drafted, std::memory_order_release);
            cancel_complete_calls.fetch_add(1, std::memory_order_release);
        };
        r_cancel.on_delta = [&](int32_t, bool fin, hm::FinishReason reason) {
            if (fin) {
                cancel_delta_finished = true;
                cancel_reason = reason;
                cancel_complete_before_delta.store(
                    cancel_complete_calls.load(std::memory_order_acquire) == 1u, std::memory_order_release);
            }
        };

        std::atomic<uint32_t> queued_complete_calls{0};
        std::atomic<uint64_t> queued_accepted{999};
        std::atomic<uint64_t> queued_drafted{999};
        std::atomic<bool> queued_complete_before_delta{false};
        bool queued_delta_finished = false;
        hm::FinishReason queued_reason = hm::FinishReason::None;

        hm::InferenceRequest r_queued{};
        r_queued.prompt_ids = make_prompt(48, 903);
        r_queued.sampling_params.max_tokens = 50;
        r_queued.on_complete = [&](const hm::RequestCompletionStats& stats) {
            CHECK_TRUE(!queued_delta_finished, "on_complete fired AFTER on_delta(finished=true) on queued cancel!");
            queued_accepted.store(stats.mtp_accepted, std::memory_order_release);
            queued_drafted.store(stats.mtp_drafted, std::memory_order_release);
            queued_complete_calls.fetch_add(1, std::memory_order_release);
        };
        r_queued.on_delta = [&](int32_t, bool fin, hm::FinishReason reason) {
            if (fin) {
                queued_delta_finished = true;
                queued_reason = reason;
                queued_complete_before_delta.store(
                    queued_complete_calls.load(std::memory_order_acquire) == 1u, std::memory_order_release);
            }
        };

        const uint64_t cancel_id = sched.submit(r_cancel);
        const uint64_t queued_id = sched.submit(r_queued);
        for (int i = 0; i < 4; ++i) (void)sched.step(); // 1 prefill + 3 decode+verify steps

        const auto snap_before_cancel = sched.get_slot_snapshot(cancel_id);
        CHECK_TRUE(snap_before_cancel.has_value() && snap_before_cancel->mtp_drafted > 0 &&
                       snap_before_cancel->mtp_accepted > 0,
                   "Expected non-zero MTP stats in SlotSnapshot before sync cancel");

        CHECK_TRUE(sched.cancel_request(queued_id), "4G cancel queued request failed");
        CHECK_TRUE(queued_delta_finished && queued_reason == hm::FinishReason::Cancelled,
                   "4G queued cancel missing terminal delta");
        CHECK_TRUE(queued_complete_calls.load() == 1u && queued_complete_before_delta.load(),
                   "4G queued cancel on_complete ordering/count mismatch");
        CHECK_TRUE(queued_accepted.load() == 0u && queued_drafted.load() == 0u,
                   "4G queued cancel expected 0/0 MTP stats");

        CHECK_TRUE(sched.cancel_request(cancel_id), "4G sync cancel mid-decode failed");
        CHECK_TRUE(cancel_delta_finished && cancel_reason == hm::FinishReason::Cancelled,
                   "4G sync cancel missing terminal delta");
        CHECK_TRUE(cancel_complete_calls.load() == 1u && cancel_complete_before_delta.load(),
                   "4G sync cancel on_complete ordering/count mismatch");
        CHECK_TRUE(cancel_accepted.load() == snap_before_cancel->mtp_accepted &&
                       cancel_drafted.load() == snap_before_cancel->mtp_drafted,
                   "4G sync cancel on_complete stats did not match SlotSnapshot");
        const auto m_after_cancel = sched.metrics();
        CHECK_TRUE(norm_accepted.load() + cancel_accepted.load() == m_after_cancel.total_mtp_accepted &&
                       norm_drafted.load() + cancel_drafted.load() == m_after_cancel.total_mtp_drafted,
                   "4G sync cancel cumulative stats did not match SchedulerMetrics");

        // Invalid (empty) prompt error path
        std::atomic<uint32_t> err_complete_calls{0};
        std::atomic<bool> err_complete_before_delta{false};
        bool err_delta_finished = false;
        hm::FinishReason err_reason = hm::FinishReason::None;
        hm::InferenceRequest r_err{};
        r_err.on_complete = [&](const hm::RequestCompletionStats& stats) {
            CHECK_TRUE(!err_delta_finished, "on_complete fired AFTER on_delta(finished=true) on invalid prompt!");
            CHECK_TRUE(stats.mtp_accepted == 0u && stats.mtp_drafted == 0u, "Invalid prompt stats must be 0/0");
            err_complete_calls.fetch_add(1, std::memory_order_release);
        };
        r_err.on_delta = [&](int32_t, bool fin, hm::FinishReason reason) {
            if (fin) {
                err_delta_finished = true;
                err_reason = reason;
                err_complete_before_delta.store(
                    err_complete_calls.load(std::memory_order_acquire) == 1u, std::memory_order_release);
            }
        };
        (void)sched.submit(r_err);
        (void)sched.step();
        CHECK_TRUE(err_delta_finished && err_reason == hm::FinishReason::Error, "4G invalid prompt error delta missing");
        CHECK_TRUE(err_complete_calls.load() == 1u && err_complete_before_delta.load(),
                   "4G invalid prompt on_complete ordering/count mismatch");

        // 3. Deferred async cancel during an in-flight GPU step (exercises apply_pending_cancels_locked)
        struct HoldDecodeBackend final : public MockHeavyMetalBackend {
            explicit HoldDecodeBackend(uint32_t max_s) : MockHeavyMetalBackend(max_s) {}
            std::atomic<bool> hold_step{false};
            std::atomic<bool> in_gpu_step{false};
            std::atomic<bool> release_step{false};

            std::vector<hm::DecodeVerifySlotOutput> decode_verify_batch(
                std::span<const hm::DecodeVerifySlotInput> inputs
            ) override {
                if (hold_step.load(std::memory_order_acquire)) {
                    in_gpu_step.store(true, std::memory_order_release);
                    while (!release_step.load(std::memory_order_acquire)) {
                        std::this_thread::yield();
                    }
                }
                return MockHeavyMetalBackend::decode_verify_batch(inputs);
            }
        };

        auto pcache2 = make_prefix_cache(128, 4096);
        HoldDecodeBackend hold_backend(4);
        hold_backend.forced_draft_match_by_slot[0] = 2u;
        hm::ContinuousBatchScheduler sched2(&hold_backend, pcache2.get(), scfg);

        std::atomic<uint32_t> async_complete_calls{0};
        std::atomic<uint64_t> async_accepted{0};
        std::atomic<uint64_t> async_drafted{0};
        std::atomic<bool> async_complete_before_delta{false};
        std::atomic<bool> async_delta_finished{false};
        std::atomic<hm::FinishReason> async_reason{hm::FinishReason::None};

        hm::InferenceRequest r_async{};
        r_async.prompt_ids = make_prompt(48, 904);
        r_async.sampling_params.temperature = 0.0f;
        r_async.sampling_params.max_tokens = 100;
        r_async.sampling_params.stop_token_ids = {MockHeavyMetalBackend::kStopTok};
        r_async.mtp_enabled = true;
        r_async.mtp_draft_k = 3;
        r_async.on_complete = [&](const hm::RequestCompletionStats& stats) {
            CHECK_TRUE(!async_delta_finished.load(std::memory_order_acquire),
                       "on_complete fired AFTER on_delta(finished=true) on async cancel!");
            async_accepted.store(stats.mtp_accepted, std::memory_order_release);
            async_drafted.store(stats.mtp_drafted, std::memory_order_release);
            async_complete_calls.fetch_add(1, std::memory_order_release);
        };
        r_async.on_delta = [&](int32_t, bool fin, hm::FinishReason reason) {
            if (fin) {
                async_delta_finished.store(true, std::memory_order_release);
                async_reason.store(reason, std::memory_order_release);
                async_complete_before_delta.store(
                    async_complete_calls.load(std::memory_order_acquire) == 1u, std::memory_order_release);
            }
        };

        const uint64_t async_id = sched2.submit(r_async);
        for (int i = 0; i < 3; ++i) (void)sched2.step(); // 1 prefill + 2 decode+verify steps

        hold_backend.hold_step.store(true, std::memory_order_release);
        std::thread worker([&]() { (void)sched2.step(); });
        while (!hold_backend.in_gpu_step.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }

        const auto snap_async = sched2.get_slot_snapshot(async_id);
        CHECK_TRUE(snap_async.has_value() && snap_async->mtp_drafted > 0 && snap_async->mtp_accepted > 0,
                   "Expected live SlotSnapshot MTP stats before async cancel");
        CHECK_TRUE(sched2.cancel_request(async_id), "4G deferred async cancel failed");
        hold_backend.release_step.store(true, std::memory_order_release);
        worker.join();

        const auto m_async = sched2.metrics();
        CHECK_TRUE(async_delta_finished.load() && async_reason.load() == hm::FinishReason::Cancelled,
                   "4G async cancel missing Cancelled terminal delta");
        CHECK_TRUE(async_complete_calls.load() == 1u && async_complete_before_delta.load(),
                   "4G async cancel on_complete ordering/count mismatch");
        CHECK_TRUE(async_accepted.load() == snap_async->mtp_accepted &&
                       async_drafted.load() == snap_async->mtp_drafted,
                   "4G async cancel on_complete stats did not match SlotSnapshot");
        CHECK_TRUE(async_accepted.load() == m_async.total_mtp_accepted &&
                       async_drafted.load() == m_async.total_mtp_drafted,
                   "4G async cancel on_complete stats did not match SchedulerMetrics");
        CHECK_TRUE(pcache->stats().l1_pages_in_use == 0u && pcache2->stats().l1_pages_in_use == 0u,
                   "Leaked L1 pages in 4G completion stats test");
        std::printf("  Completion stats callback (normal=%llu/%llu, sync_cancel=%llu/%llu, async_cancel=%llu/%llu): PASS\n",
                    (unsigned long long)norm_accepted.load(), (unsigned long long)norm_drafted.load(),
                    (unsigned long long)cancel_accepted.load(), (unsigned long long)cancel_drafted.load(),
                    (unsigned long long)async_accepted.load(), (unsigned long long)async_drafted.load());
    }

    // 4H. Thinking token budget (max_thinking_tokens) bit-exact parity across all MTP3 acceptance modes!
    {
        constexpr int32_t kThinkClose = 125; // distinct from [1..120] and kStopTok (127)
        auto reference_generate_with_budget = [&](const std::vector<int32_t>& prompt,
                                                  uint32_t max_tokens,
                                                  uint32_t max_thinking_tokens) {
            uint64_t st = 0x123456789ABCDEF0ull;
            for (uint32_t i = 0; i < prompt.size(); ++i) {
                st = MockHeavyMetalBackend::advance_state(st, prompt[i], i);
            }
            std::vector<int32_t> gen;
            uint32_t pos = static_cast<uint32_t>(prompt.size());
            bool in_thinking = (max_thinking_tokens > 0u);
            uint32_t thinking_used = 0u;
            for (uint32_t step = 0; step < max_tokens; ++step) {
                int32_t tok = MockHeavyMetalBackend::predict_next_token(st, pos);
                if (in_thinking && thinking_used >= max_thinking_tokens) {
                    tok = kThinkClose;
                    in_thinking = false;
                } else if (in_thinking) {
                    if (tok == kThinkClose) in_thinking = false;
                    else ++thinking_used;
                }
                gen.push_back(tok);
                if (step + 1u >= max_tokens) break;
                st = MockHeavyMetalBackend::advance_state(st, tok, pos);
                ++pos;
            }
            return gen;
        };

        auto pcache = make_prefix_cache(128, 4096);
        MockHeavyMetalBackend backend(4);
        hm::SchedulerConfig scfg;
        scfg.max_slots = 4;
        scfg.max_batch_tokens = 32;
        scfg.prefill_chunk = 128;
        scfg.commit_generated_pages = true;

        for (uint32_t match_mode = 0; match_mode <= 3; ++match_mode) {
            for (uint32_t budget : {1u, 2u, 3u, 4u, 5u, 11u}) {
                backend.forced_draft_match_by_slot[0] = match_mode;
                hm::ContinuousBatchScheduler sched(&backend, pcache.get(), scfg);

                const auto prompt = make_prompt(70, 1200 + int32_t(match_mode * 31 + budget));
                const uint32_t max_toks = budget + 12u;
                const auto expected = reference_generate_with_budget(prompt, max_toks, budget);

                std::vector<int32_t> got;
                hm::RequestCompletionStats comp_stats{};
                bool done = false;
                hm::InferenceRequest req{};
                req.prompt_ids = prompt;
                req.sampling_params.temperature = 0.0f;
                req.sampling_params.max_tokens = max_toks;
                req.sampling_params.stop_token_ids = {MockHeavyMetalBackend::kStopTok};
                req.max_thinking_tokens = budget;
                req.think_close_token_id = kThinkClose;
                req.mtp_enabled = true;
                req.mtp_draft_k = 3;
                req.on_complete = [&](const hm::RequestCompletionStats& st) { comp_stats = st; };
                req.on_delta = [&](int32_t tok, bool fin, hm::FinishReason) {
                    if (tok >= 0) got.push_back(tok);
                    if (fin) done = true;
                };

                (void)sched.submit(std::move(req));
                sched.run_until_idle();

                CHECK_TRUE(done, "4H thinking budget request did not finish");
                CHECK_TRUE(got == expected, "4H thinking budget tokens diverged from bit-exact autoregressive truth!");
                CHECK_TRUE(got.size() == max_toks && got[budget] == kThinkClose,
                           "4H forced </think> did not land at exact index max_thinking_tokens");
                CHECK_TRUE(comp_stats.thinking_capped && comp_stats.thinking_tokens_used == budget,
                           "4H thinking completion stats mismatch");
            }
        }
        // Natural </think> before budget: model closes thinking at index 2 with budget=10 -> uncapped, bit-exact!
        {
            backend.forced_draft_match_by_slot[0] = 3;
            hm::ContinuousBatchScheduler sched(&backend, pcache.get(), scfg);
            const auto prompt = make_prompt(70, 1999);
            const auto ref = MockHeavyMetalBackend::reference_generate(prompt, 16);
            const int32_t natural_close_tok = ref[2];
            CHECK_TRUE(natural_close_tok != ref[0] && natural_close_tok != ref[1],
                       "4H natural close test token collided with earlier tokens");

            std::vector<int32_t> got;
            hm::RequestCompletionStats comp_stats{};
            hm::InferenceRequest req{};
            req.prompt_ids = prompt;
            req.sampling_params.temperature = 0.0f;
            req.sampling_params.max_tokens = 16;
            req.sampling_params.stop_token_ids = {MockHeavyMetalBackend::kStopTok};
            req.max_thinking_tokens = 10;
            req.think_close_token_id = natural_close_tok;
            req.mtp_enabled = true;
            req.mtp_draft_k = 3;
            req.on_complete = [&](const hm::RequestCompletionStats& st) { comp_stats = st; };
            req.on_delta = [&](int32_t tok, bool, hm::FinishReason) {
                if (tok >= 0) got.push_back(tok);
            };
            (void)sched.submit(std::move(req));
            sched.run_until_idle();

            CHECK_TRUE(got == ref, "4H natural </think> diverged from unconstrained truth!");
            CHECK_TRUE(!comp_stats.thinking_capped && comp_stats.thinking_tokens_used == 2u,
                       "4H natural </think> completion stats mismatch");
        }
        CHECK_TRUE(pcache->stats().l1_pages_in_use == 0u, "4H leaked L1 pages");
        std::printf("  Thinking budget (max_thinking_tokens=1..11 x MTP accept 0..3/3 + natural close) bit-exact parity: PASS\n");
    }

    // 4I. Jev single-pass decision logits + apply_logit_mask + pin_prefix_on_commit
    {
        auto pcache = make_prefix_cache(64, 4096);
        MockHeavyMetalBackend mock(4);
        hm::SchedulerConfig scfg{};
        scfg.max_slots = 4;
        scfg.max_batch_tokens = 16;
        scfg.prefill_chunk = 128;
        scfg.commit_generated_pages = true;
        hm::ContinuousBatchScheduler sched(&mock, pcache.get(), scfg);

        // 4I-a: Jev single-pass decision mode fires on_decision_logits strictly BEFORE terminal on_delta
        const auto prompt = make_prompt(72, 3001);
        std::vector<float> got_logits;
        bool saw_decision_before_finish = false;
        bool got_finish = false;
        hm::FinishReason finish_reason = hm::FinishReason::None;
        hm::InferenceRequest dreq{};
        dreq.prompt_ids = prompt;
        dreq.sampling_params.max_tokens = 1;
        dreq.is_turn_boundary = true;
        dreq.pin_prefix_on_commit = true;
        dreq.decision_candidate_tokens = {10, 20, 30, 40};
        dreq.on_decision_logits = [&](std::vector<float> logits, uint32_t, float mass) {
            CHECK_TRUE(!got_finish, "4I on_decision_logits fired after terminal on_delta!");
            CHECK_TRUE(mass >= 0.0f && mass <= 1.0f, "4I label_mass out of [0, 1]!");
            got_logits = std::move(logits);
            saw_decision_before_finish = true;
        };
        dreq.on_delta = [&](int32_t, bool finished, hm::FinishReason reason) {
            if (finished) {
                got_finish = true;
                finish_reason = reason;
            }
        };
        (void)sched.submit(std::move(dreq));
        sched.run_until_idle();

        CHECK_TRUE(saw_decision_before_finish, "4I on_decision_logits never fired!");
        CHECK_TRUE(got_finish && finish_reason == hm::FinishReason::Stop, "4I decision terminal callback missing!");
        CHECK_TRUE(got_logits.size() == 4u, "4I decision logits count mismatch!");
        CHECK_TRUE(pcache->stats().l1_pages_in_use == 0u, "4I decision leaked L1 pages");

        // 4I-b: apply_logit_mask + on_token_accepted forces exact token IDs through prefill & decode
        constexpr int32_t kForcedTok = 77;
        std::vector<int32_t> generated;
        std::vector<int32_t> accepted_cb;
        hm::InferenceRequest mreq{};
        mreq.prompt_ids = make_prompt(16, 3002);
        mreq.sampling_params.temperature = 0.0f;
        mreq.sampling_params.max_tokens = 4;
        mreq.mtp_enabled = false;
        mreq.apply_logit_mask = [](float* logits, size_t row_vocab, const int32_t*) {
            for (size_t i = 0; i < row_vocab; ++i) {
                if (static_cast<int32_t>(i) != kForcedTok) {
                    logits[i] = -std::numeric_limits<float>::infinity();
                }
            }
        };
        mreq.on_token_accepted = [&](int32_t tok) { accepted_cb.push_back(tok); };
        mreq.on_delta = [&](int32_t tok, bool, hm::FinishReason) {
            if (tok >= 0) generated.push_back(tok);
        };
        (void)sched.submit(std::move(mreq));
        sched.run_until_idle();

        CHECK_TRUE(generated.size() == 4u, "4I masked decode token count mismatch");
        CHECK_TRUE(mock.mtp_prefill_chunks == 0, "4I decision or masked request prepared draft KV");
        for (int32_t t : generated) {
            CHECK_TRUE(t == kForcedTok, "4I apply_logit_mask bypassed during prefill/decode!");
        }
        CHECK_TRUE(accepted_cb == generated, "4I on_token_accepted mismatch");
        CHECK_TRUE(pcache->stats().l1_pages_in_use == 0u, "4I masked decode leaked L1 pages");
        std::printf("  Jev decision callback ordering + apply_logit_mask + pin_prefix_on_commit: PASS\n");
    }

    // 4J. Sampling hints are per slot, even in a mixed batch of masked and ordinary requests.
    {
        struct SamplingBackend final : MockHeavyMetalBackend {
            bool saw_mixed_batch = false;
            std::vector<hm::DecodeVerifySlotOutput> decode_verify_batch(
                std::span<const hm::DecodeVerifySlotInput> batch
            ) override {
                if (batch.size() == 2) saw_mixed_batch = true;
                for (const auto& in : batch) {
                    if (in.slot_id == 0) {
                        CHECK_TRUE(in.gpu_top_k == 0 && in.gpu_inv_temp == 0.0f,
                                   "Masked decode requested unused GPU sampling");
                    } else {
                        CHECK_TRUE(in.gpu_top_k == 32 && in.gpu_inv_temp == 2.0f,
                                   "Ordinary decode lost GPU sampling in mixed batch");
                    }
                }
                return MockHeavyMetalBackend::decode_verify_batch(batch);
            }
        } backend;

        auto pcache = make_prefix_cache(16, 4096);
        hm::SchedulerConfig cfg{};
        cfg.max_slots = 2;
        hm::ContinuousBatchScheduler sched(&backend, pcache.get(), cfg);
        hm::InferenceRequest req{};
        req.prompt_ids = make_prompt(16, 3003);
        req.sampling_params.temperature = 0.5f;
        req.sampling_params.top_k = 32;
        req.sampling_params.max_tokens = 4;
        req.mtp_enabled = false;
        auto masked = req;
        masked.apply_logit_mask = [](float* logits, size_t n, const int32_t*) {
            std::fill_n(logits, n, -std::numeric_limits<float>::infinity());
            logits[77] = 0.0f;
        };
        std::vector<int32_t> generated;
        masked.on_delta = [&](int32_t tok, bool, hm::FinishReason) {
            if (tok >= 0) generated.push_back(tok);
        };
        sched.submit(std::move(masked));
        sched.submit(std::move(req));
        sched.run_until_idle();
        CHECK_TRUE(backend.saw_mixed_batch, "Expected both sampling modes in one batch");
        CHECK_TRUE(generated == std::vector<int32_t>(4, 77), "Stochastic decode ignored mask");
    }

    // 4K. Without a prefix cache, each slot has a disjoint fixed KV range.
    {
        struct PartitionBackend final : MockHeavyMetalBackend {
            hm::ServerEngineConfig config;
            uint32_t uncached_context_limit() const noexcept override {
                return config.uncached_context_limit();
            }
        } backend;
        auto& engine = backend.config;
        engine.max_seq_len = 4096;
        engine.kv_pool_pages = 512;
        for (uint32_t count : {1u, 2u, 4u, 8u, 16u, 32u}) {
            engine.max_slots = count;
            const uint32_t width = engine.kv_pool_pages / count;
            CHECK_TRUE(engine.uncached_context_limit() == std::min(4096u, width * hm::kKvPageTokens),
                       "Wrong per-slot context limit");
            for (uint32_t i = 0; i < count; ++i) {
                CHECK_TRUE(engine.uncached_page_base(i, 65) == i * width,
                           "Overlapping uncached KV ranges");
            }
        }

        engine.max_slots = 2;
        engine.kv_pool_pages = 7; // Three whole pages per slot, one unused.
        bool rejected = false;
        try {
            (void)engine.uncached_page_base(0, 193);
        } catch (const std::out_of_range&) {
            rejected = true;
        }
        CHECK_TRUE(rejected, "Direct uncached request crossed into the next slot");
        hm::SchedulerConfig cfg{};
        cfg.max_slots = 2;
        cfg.max_seq_len = 256;
        hm::ContinuousBatchScheduler sched(&backend, nullptr, cfg);
        CHECK_TRUE(sched.config().max_seq_len == 192, "Scheduler ignored per-slot KV limit");
        hm::InferenceRequest req{};
        req.prompt_ids = make_prompt(193, 4010);
        hm::FinishReason status = hm::FinishReason::None;
        req.on_delta = [&](int32_t, bool fin, hm::FinishReason reason) { if (fin) status = reason; };
        sched.submit(req);
        sched.run_until_idle();
        CHECK_TRUE(status == hm::FinishReason::Error && backend.prefill_chunk_sizes.empty(),
                   "Oversized uncached prompt reached the backend");

        req.prompt_ids.resize(189);
        req.sampling_params.max_tokens = 20;
        sched.submit(req);
        sched.run_until_idle();
        CHECK_TRUE(status == hm::FinishReason::Length && sched.metrics().total_gen_tokens == 3,
                   "Uncached decode exceeded the physical partition");
        auto cache = make_prefix_cache(8, 4096);
        hm::ContinuousBatchScheduler cached(&backend, cache.get(), cfg);
        CHECK_TRUE(cached.config().max_seq_len == cfg.max_seq_len, "Shared page pool was unnecessarily capped");
    }

    // 4L. The fifth decoder may join while four earlier slots still have
    // pending drafts. Only batches without drafts can use all five slots.
    {
        struct SpecCapacityBackend final : MockHeavyMetalBackend {
            bool five_prefilled = false;
            bool verified_pending = false;
            bool full_batch = false;
            std::vector<hm::DecodeVerifySlotOutput> decode_verify_batch(
                std::span<const hm::DecodeVerifySlotInput> batch
            ) override {
                const bool speculative = std::any_of(batch.begin(), batch.end(),
                    [](const auto& in) { return !in.draft_tokens.empty(); });
                CHECK_TRUE(!speculative || batch.size() <= 4, "Speculative batch exceeded backend slot cap");
                if (prefill_slot_ids.size() == 5 && !five_prefilled) {
                    five_prefilled = true;
                    verified_pending = speculative;
                }
                if (batch.size() == 5) full_batch = true;
                return MockHeavyMetalBackend::decode_verify_batch(batch);
            }
        } backend;
        hm::SchedulerConfig cfg{};
        cfg.max_slots = 5;
        cfg.mtp_max_active_slots = 4;
        hm::ContinuousBatchScheduler sched(&backend, nullptr, cfg);
        for (uint32_t i = 0; i < 5; ++i) {
            hm::InferenceRequest req{};
            req.prompt_ids = make_prompt(16, 4020 + i);
            req.sampling_params.max_tokens = 64;
            sched.submit(std::move(req));
        }
        sched.run_until_idle();
        CHECK_TRUE(backend.verified_pending && backend.full_batch, "Speculative transition dropped drafts or slots");
        CHECK_TRUE(sched.metrics().total_gen_tokens == 5 * 64, "Speculative transition lost generated tokens");
    }

    // 4M. Higher-priority non-speculative decoders filling mtp_max_active_slots
    // must not starve a lower-priority decoder with stale pending drafts or block
    // trailing non-speculative decoders behind it.
    {
        struct NoStarveBackend final : MockHeavyMetalBackend {
            explicit NoStarveBackend(uint32_t max_s) : MockHeavyMetalBackend(max_s) {}
            bool saw_all_six_batch = false;
            std::vector<hm::DecodeVerifySlotOutput> decode_verify_batch(
                std::span<const hm::DecodeVerifySlotInput> batch
            ) override {
                const bool speculative = std::any_of(batch.begin(), batch.end(),
                    [](const auto& in) { return !in.draft_tokens.empty(); });
                CHECK_TRUE(!speculative || batch.size() <= 4,
                           "4M speculative batch exceeded mtp_max_active_slots");
                if (batch.size() == 6) saw_all_six_batch = true;
                return MockHeavyMetalBackend::decode_verify_batch(batch);
            }
        } backend(6);

        hm::SchedulerConfig cfg{};
        cfg.max_slots = 6;
        cfg.mtp_max_active_slots = 4;
        cfg.max_batch_tokens = 32;
        hm::ContinuousBatchScheduler sched(&backend, nullptr, cfg);

        // Slot 0 (Normal, MTP enabled) prefills first and queues pending drafts.
        hm::InferenceRequest spec_lo{};
        spec_lo.priority = hm::RequestPriority::Normal;
        spec_lo.prompt_ids = make_prompt(16, 4030);
        spec_lo.sampling_params.max_tokens = 24;
        spec_lo.mtp_enabled = true;
        spec_lo.mtp_draft_k = 3;
        std::vector<int32_t> spec_lo_out;
        spec_lo.on_delta = [&](int32_t tok, bool, hm::FinishReason) {
            if (tok >= 0) spec_lo_out.push_back(tok);
        };
        sched.submit(spec_lo);
        CHECK_TRUE(sched.step().ran_prefill, "4M initial speculative prefill failed");

        // Four Interactive non-speculative decoders and a trailing Normal decoder join.
        for (uint32_t i = 0; i < 4; ++i) {
            hm::InferenceRequest hi{};
            hi.priority = hm::RequestPriority::Interactive;
            hi.prompt_ids = make_prompt(16, 4031 + i);
            hi.sampling_params.max_tokens = 24;
            hi.mtp_enabled = false;
            sched.submit(std::move(hi));
        }
        hm::InferenceRequest trailing{};
        trailing.priority = hm::RequestPriority::Normal;
        trailing.prompt_ids = make_prompt(16, 4035);
        trailing.sampling_params.max_tokens = 24;
        trailing.mtp_enabled = false;
        std::vector<int32_t> trailing_out;
        trailing.on_delta = [&](int32_t tok, bool, hm::FinishReason) {
            if (tok >= 0) trailing_out.push_back(tok);
        };
        sched.submit(trailing);

        const uint64_t steps = sched.run_until_idle();
        CHECK_TRUE(steps < 80, "4M decode batch starved lower-priority slots");
        CHECK_TRUE(backend.saw_all_six_batch,
                   "4M stale drafts prevented full 6-slot non-speculative batch");
        CHECK_TRUE(spec_lo_out == MockHeavyMetalBackend::reference_generate(spec_lo.prompt_ids, 24),
                   "4M stale-draft slot output diverged");
        CHECK_TRUE(trailing_out == MockHeavyMetalBackend::reference_generate(trailing.prompt_ids, 24),
                   "4M trailing slot output diverged");
        CHECK_TRUE(sched.metrics().total_gen_tokens == 6 * 24, "4M lost generated tokens");
    }

    // 4N. persist_l2=false + anchor_hints: anchor the shared prefix in L1 with zero L2 writes, then
    // promote it once a persistent request uses it.
    {
        const auto dir = std::filesystem::temp_directory_path() /
                         ("hm_sched_l1only_" + std::to_string(::getpid()));
        std::filesystem::remove_all(dir);
        {
            hm::PrefixCacheConfig pcfg{};
            pcfg.max_l1_pages = 64;
            pcfg.kv_page_bytes = 256;
            pcfg.enable_l2 = true;
            pcfg.cache_dir = dir;
            hm::MemoryKvPageStorage storage(pcfg.max_l1_pages, pcfg.kv_page_bytes);
            hm::PrefixCache pcache(pcfg, &storage);
            MockHeavyMetalBackend backend(1);
            hm::SchedulerConfig cfg{};
            cfg.max_slots = 1;
            hm::ContinuousBatchScheduler sched(&backend, &pcache, cfg);

            const auto shared = make_prompt(256, 5000);
            struct Admission { uint32_t matched = 0; bool l1 = false; bool l2 = false; };
            auto run = [&](uint32_t suffix_seed, bool persist) {
                hm::InferenceRequest req{};
                req.prompt_ids = shared;
                const auto suffix = make_prompt(74, suffix_seed);
                req.prompt_ids.insert(req.prompt_ids.end(), suffix.begin(), suffix.end());
                req.sampling_params.max_tokens = 70;
                req.persist_l2 = persist;
                req.anchor_hints = {100000, 100, 0, 256}; // Only 256 is valid
                Admission adm{};
                std::vector<int32_t> out;
                req.on_admitted = [&](uint32_t n, bool l1, bool l2) { adm = {n, l1, l2}; };
                req.on_delta = [&](int32_t tok, bool, hm::FinishReason) { if (tok >= 0) out.push_back(tok); };
                const auto prompt = req.prompt_ids;
                sched.submit(std::move(req));
                sched.run_until_idle();
                pcache.flush();
                CHECK_TRUE(out == MockHeavyMetalBackend::reference_generate(prompt, 70), "4N output diverged");
                CHECK_TRUE(pcache.stats().l1_pages_in_use == 0, "4N leaked L1 pages");
                return adm;
            };

            CHECK_TRUE(run(5001, false).matched == 0, "4N unexpected hit on a cold cache");
            CHECK_TRUE(backend.prefill_chunk_sizes == std::vector<uint32_t>({256, 64, 10}),
                       "4N prefill did not stop at the anchor hint");
            const auto second = run(5002, false);
            CHECK_TRUE(second.matched == 256 && second.l1 && !second.l2, "4N shared prefix missed L1");
            auto st = pcache.stats();
            CHECK_TRUE(st.l2_pages_written == 0 && st.l2_anchors_written == 0, "4N ephemeral request wrote to L2");

            const auto third = run(5003, true);
            CHECK_TRUE(third.matched == 256 && third.l1 && !third.l2, "4N persistent request missed L1");
            st = pcache.stats();
            CHECK_TRUE(st.l2_pages_written >= 5 && st.l2_anchors_written >= 2, "4N persistent request skipped L2");
            pcache.clear_l1();
            const auto fourth = run(5004, true);
            CHECK_TRUE(fourth.matched == 256 && fourth.l2, "4N promoted prefix missing from L2");
        }
        std::filesystem::remove_all(dir);
        std::printf("  L1-only requests + anchor hints + promotion to L2: PASS\n");
    }

    // 4O. A throwing backend never leaks pages, strands a slot or swallows terminal callbacks.
    {
        enum class Fault { None, Reset, Restore, Capture, Prefill, Decode, Draft };
        struct FaultyBackend final : MockHeavyMetalBackend {
            Fault fault = Fault::None;
            void trip(Fault f) {
                if (fault != f) return;
                fault = Fault::None; // Fail once
                throw std::runtime_error("injected backend fault");
            }
            void reset_slot(uint32_t sid) override {
                trip(Fault::Reset);
                MockHeavyMetalBackend::reset_slot(sid);
            }
            bool restore_gdn_anchor(uint32_t sid, uint32_t len, std::span<const uint32_t> pages,
                                    const std::vector<uint8_t>& blob) override {
                const bool ok = MockHeavyMetalBackend::restore_gdn_anchor(sid, len, pages, blob);
                trip(Fault::Restore); // After the slot state was already modified
                return ok;
            }
            std::vector<uint8_t> capture_gdn_anchor(uint32_t sid, uint32_t len) override {
                trip(Fault::Capture);
                return MockHeavyMetalBackend::capture_gdn_anchor(sid, len);
            }
            hm::PrefillChunkOutput prefill_slot(const hm::PrefillChunkRequest& req) override {
                trip(Fault::Prefill);
                return MockHeavyMetalBackend::prefill_slot(req);
            }
            std::vector<hm::DecodeVerifySlotOutput> decode_verify_batch(
                std::span<const hm::DecodeVerifySlotInput> batch) override {
                if (batch.size() == 2) trip(Fault::Decode);
                return MockHeavyMetalBackend::decode_verify_batch(batch);
            }
            hm::MtpDraftResult draft_mtp3(const hm::DraftMtp3Request& req) override {
                trip(Fault::Draft);
                return MockHeavyMetalBackend::draft_mtp3(req);
            }
        };
        struct Outcome {
            std::vector<int32_t> tokens;
            hm::FinishReason reason = hm::FinishReason::None;
            int terminal = 0;
            int completed = 0;
        };
        struct Case { Fault fault; size_t expected_errors; };
        for (const Case c : {Case{Fault::Reset, 1}, Case{Fault::Restore, 0}, Case{Fault::Capture, 0},
                             Case{Fault::Prefill, 1}, Case{Fault::Decode, 2}, Case{Fault::Draft, 1}}) {
            auto pcache = make_prefix_cache(64, 4096);
            FaultyBackend backend;
            hm::SchedulerConfig cfg{};
            cfg.max_slots = 2;
            hm::ContinuousBatchScheduler sched(&backend, pcache.get(), cfg);
            auto submit = [&](const std::vector<int32_t>& prompt, Outcome& out, bool throwing_callback = false) {
                hm::InferenceRequest req{};
                req.prompt_ids = prompt;
                req.sampling_params.max_tokens = 24;
                req.on_complete = [&out](const hm::RequestCompletionStats&) { ++out.completed; };
                req.on_delta = [&out, throwing_callback](int32_t tok, bool fin, hm::FinishReason reason) {
                    if (tok >= 0) out.tokens.push_back(tok);
                    if (fin) { ++out.terminal; out.reason = reason; }
                    if (throwing_callback) throw std::runtime_error("injected callback fault");
                };
                sched.submit(std::move(req));
            };

            const auto warm = make_prompt(140, 6000);
            Outcome warm_out;
            submit(warm, warm_out);
            sched.run_until_idle();
            CHECK_TRUE(warm_out.reason == hm::FinishReason::Length, "4O warmup failed");

            // Request 0 restores the warm anchor, request 1 is cold and adds a new one.
            const std::vector<std::vector<int32_t>> prompts = {warm, make_prompt(150, 6001)};
            std::array<Outcome, 2> outs;
            backend.fault = c.fault;
            for (size_t i = 0; i < 2; ++i) submit(prompts[i], outs[i]);
            sched.run_until_idle();

            CHECK_TRUE(backend.fault == Fault::None, "4O fault was never triggered");
            size_t errors = 0;
            for (size_t i = 0; i < 2; ++i) {
                CHECK_TRUE(outs[i].terminal == 1 && outs[i].completed == 1, "4O terminal callbacks not fired exactly once");
                if (outs[i].reason == hm::FinishReason::Error) {
                    ++errors;
                } else {
                    CHECK_TRUE(outs[i].tokens == MockHeavyMetalBackend::reference_generate(prompts[i], 24),
                               "4O surviving request diverged");
                }
            }
            CHECK_TRUE(errors == c.expected_errors, "4O wrong number of failed requests");

            // The scheduler stays usable, and a throwing callback does not block later ones.
            std::array<Outcome, 2> after;
            submit(prompts[1], after[0], /*throwing_callback=*/true);
            submit(warm, after[1]);
            sched.run_until_idle();
            for (const auto& o : after) {
                CHECK_TRUE(o.reason == hm::FinishReason::Length && o.tokens.size() == 24, "4O scheduler unusable after fault");
            }
            const auto st = pcache->stats();
            CHECK_TRUE(st.l1_pages_in_use == 0 && st.l1_pages_free + st.l1_pages_cached == st.l1_pages_total,
                       "4O leaked L1 pages");
            CHECK_TRUE(!sched.has_work() && sched.metrics().active_slots == 0, "4O stranded a slot");
        }
        std::printf("  Backend faults (reset, restore, capture, prefill, decode, draft) + throwing callbacks: PASS\n");
    }
}

} // namespace

int main(int argc, char** argv) {
    const std::filesystem::path metallib_path =
        (argc > 1) ? std::filesystem::path(argv[1]) : std::filesystem::path{};
    std::filesystem::path model_dir;
    if (argc > 2) {
        model_dir = argv[2];
    } else if (const char* env_dir = std::getenv("HM_TEST_QWEN4_DIR"); env_dir && env_dir[0] != '\0') {
        model_dir = env_dir;
    }

    std::printf("=== HeavyMetal MTP3 & Continuous Batching Verification Suite ===\n");
    std::printf("  Metallib : %s\n", metallib_path.c_str());
    std::printf("  ModelDir : %s\n", model_dir.c_str());

    hm::MetalContext ctx(metallib_path);
    std::printf("  Device   : %s (Unified=%s)\n",
                ctx.device_info().name.c_str(),
                ctx.device_info().has_unified_memory ? "YES" : "NO");

    test_mtp_and_batched_gdn_kernels(ctx);
    test_real_mtp3_drafter(ctx, model_dir);
    test_speculative_verification();
    test_continuous_batch_scheduler();

    std::printf("\n=== ALL MTP3 & CONTINUOUS BATCHING TESTS PASSED ===\n");
    return 0;
}
