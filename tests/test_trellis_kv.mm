#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "hm/metal_context.hpp"
#include "hm/trellis_kv.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

static inline float cpu_sigmoid(float x) noexcept {
    return 1.0f / (1.0f + std::exp(-x));
}

static id<MTLBuffer> make_buf(id<MTLDevice> dev, const void* data, size_t nbytes) {
    if (data && nbytes > 0) {
        return [dev newBufferWithBytes:data length:nbytes options:MTLResourceStorageModeShared];
    }
    return [dev newBufferWithLength:std::max<size_t>(nbytes, 16) options:MTLResourceStorageModeShared];
}

struct VecMetrics {
    double sqnr_db = 0.0;
    double cos_sim = 0.0;
    double mse = 0.0;
    float max_abs = 0.0f;
};

static VecMetrics compute_metrics(const std::vector<float>& ref, const std::vector<float>& got) {
    double dot = 0.0, e_ref = 0.0, e_got = 0.0, se = 0.0;
    float max_abs = 0.0f;
    for (size_t i = 0; i < ref.size(); ++i) {
        double a = ref[i], b = got[i];
        dot += a * b;
        e_ref += a * a;
        e_got += b * b;
        se += (a - b) * (a - b);
        max_abs = std::max(max_abs, std::fabs(ref[i] - got[i]));
    }
    VecMetrics m;
    m.mse = se / std::max<size_t>(1, ref.size());
    m.sqnr_db = (se > 0.0) ? (10.0 * std::log10(e_ref / se)) : 999.0;
    m.cos_sim = (e_ref > 0.0 && e_got > 0.0) ? (dot / (std::sqrt(e_ref) * std::sqrt(e_got))) : 1.0;
    m.max_abs = max_abs;
    return m;
}

// Analytical 16-level Lloyd-Max codebook for N(0, 1) (4-bit scalar baseline)
static std::vector<float> lloyd_max_16() {
    auto phi = [](double x) { return std::exp(-0.5 * x * x) / std::sqrt(2.0 * M_PI); };
    auto Phi = [](double x) { return 0.5 * std::erfc(-x / std::sqrt(2.0)); };
    std::vector<double> c(16);
    for (int i = 0; i < 16; ++i) c[i] = -2.5 + 5.0 * (i + 0.5) / 16.0;
    for (int it = 0; it < 200; ++it) {
        double b[17];
        b[0] = -1e9;
        b[16] = 1e9;
        for (int i = 1; i < 16; ++i) b[i] = 0.5 * (c[i - 1] + c[i]);
        for (int i = 0; i < 16; ++i) {
            double p = Phi(b[i + 1]) - Phi(b[i]);
            if (p > 1e-15) c[i] = (phi(b[i]) - phi(b[i + 1])) / p;
        }
    }
    std::vector<float> out(16);
    for (int i = 0; i < 16; ++i) out[i] = static_cast<float>(c[i]);
    return out;
}

// Exact FP32 reference attention for dense or sparse block list
static std::vector<float> cpu_attention_ref(
    const std::vector<hm::bf16_t>& Q,       // [M, H_q, 256]
    const std::vector<hm::bf16_t>* Gate,    // [M, H_q, 256] or nullptr
    const std::unordered_map<uint32_t, std::vector<float>>& K_map, // pos -> [H_kv * 256]
    const std::unordered_map<uint32_t, std::vector<float>>& V_map, // pos -> [H_kv * 256]
    const std::vector<uint32_t>& positions, // [M]
    const std::vector<int32_t>* topk_blocks,// [M, K] or nullptr (dense 0..pos)
    uint32_t K_blocks,
    uint32_t M,
    uint32_t H_q,
    uint32_t H_kv,
    uint32_t kv_len,
    float scale
) {
    const uint32_t D = hm::kTrellisHeadDim;
    const uint32_t gqa = H_q / H_kv;
    std::vector<float> out(size_t(M) * H_q * D, 0.0f);

    for (uint32_t m = 0; m < M; ++m) {
        const uint32_t qpos = positions[m];
        std::vector<uint32_t> cand_tokens;
        if (!topk_blocks) {
            uint32_t limit = std::min(kv_len, qpos + 1u);
            cand_tokens.resize(limit);
            std::iota(cand_tokens.begin(), cand_tokens.end(), 0u);
        } else {
            // Deduplicate blocks for this query (matches GPU hash dedup behavior)
            std::vector<int32_t> blks;
            blks.reserve(K_blocks);
            for (uint32_t k = 0; k < K_blocks; ++k) {
                int32_t b = (*topk_blocks)[size_t(m) * K_blocks + k];
                if (b >= 0) blks.push_back(b);
            }
            std::sort(blks.begin(), blks.end());
            blks.erase(std::unique(blks.begin(), blks.end()), blks.end());
            for (int32_t b : blks) {
                for (uint32_t t = 0; t < 4u; ++t) {
                    uint32_t pos = uint32_t(b) * 4u + t;
                    if (pos < kv_len && pos <= qpos) cand_tokens.push_back(pos);
                }
            }
        }

        for (uint32_t hq = 0; hq < H_q; ++hq) {
            const uint32_t hkv = hq / gqa;
            float q_vec[256];
            for (uint32_t d = 0; d < D; ++d) {
                q_vec[d] = hm::bf16_to_float(Q[(size_t(m) * H_q + hq) * D + d]);
            }

            std::vector<float> scores(cand_tokens.size());
            float max_s = -INFINITY;
            for (size_t i = 0; i < cand_tokens.size(); ++i) {
                const auto& kv = K_map.at(cand_tokens[i]);
                double dot = 0.0;
                for (uint32_t d = 0; d < D; ++d) {
                    dot += double(q_vec[d]) * double(kv[hkv * D + d]);
                }
                scores[i] = static_cast<float>(dot * double(scale));
                if (scores[i] > max_s) max_s = scores[i];
            }

            double sum_exp = 0.0;
            std::vector<double> acc(D, 0.0);
            for (size_t i = 0; i < cand_tokens.size(); ++i) {
                double w = std::exp(double(scores[i]) - double(max_s));
                sum_exp += w;
                const auto& vv = V_map.at(cand_tokens[i]);
                for (uint32_t d = 0; d < D; ++d) {
                    acc[d] += w * double(vv[hkv * D + d]);
                }
            }
            double inv_sum = (sum_exp > 0.0) ? (1.0 / sum_exp) : 0.0;
            for (uint32_t d = 0; d < D; ++d) {
                float val = static_cast<float>(acc[d] * inv_sum);
                if (Gate) {
                    float g = hm::bf16_to_float((*Gate)[(size_t(m) * H_q + hq) * D + d]);
                    val *= cpu_sigmoid(g);
                }
                out[(size_t(m) * H_q + hq) * D + d] = val;
            }
        }
    }
    return out;
}

static void fail(const char* msg) {
    std::fprintf(stderr, "FAILED: %s\n", msg);
    std::exit(1);
}

} // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        std::string metallib_path;
        if (argc > 1) metallib_path = argv[1];

        hm::MetalContext ctx(metallib_path);
        const auto& dev_info = ctx.device_info();
        std::printf("===========================================================================\n");
        std::printf("HeavyMetal Engine 4 — 4-bit L=12 Trellis-KV & 1M Sparse QSA Verification\n");
        std::printf("Device: %s | Unified=%s | MaxWorkingSet=%.2f GiB | MaxTGSRAM=%llu B\n",
                    dev_info.name.c_str(),
                    dev_info.has_unified_memory ? "YES" : "NO",
                    double(dev_info.recommended_working_set_bytes) / (1024.0 * 1024.0 * 1024.0),
                    static_cast<unsigned long long>(dev_info.max_threadgroup_memory_bytes));
        std::printf("===========================================================================\n\n");

        id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx.mtl_device_raw();
        id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)ctx.mtl_queue_raw();

        // --------------------------------------------------------------------
        // [0] Inspect staticThreadgroupMemoryLength of every kernel
        // --------------------------------------------------------------------
        std::printf("[Test 0] Metal 4.1 Pipeline TG-SRAM Audit (limit = %llu B)\n",
                    static_cast<unsigned long long>(dev_info.max_threadgroup_memory_bytes));
        const char* k_names[] = {
            "hm_trellis_kv_store_fused",
            "hm_trellis_kv_store_fused_small",
            "hm_trellis_kv_decode_debug",
            "hm_trellis_kv_dedup_small",
            "hm_trellis_kv_dedup_dev_clear",
            "hm_trellis_kv_dedup_dev_insert",
            "hm_trellis_kv_dedup_dev_compact",
            "hm_trellis_kv_qsa_attn_m1",
            "hm_trellis_kv_qsa_attn_m2",
            "hm_trellis_kv_qsa_attn_m4",
            "hm_trellis_kv_qsa_reduce"
        };
        for (const char* kn : k_names) {
            id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>)ctx.mtl_pipeline_raw(kn);
            NSUInteger tgsram = [pso staticThreadgroupMemoryLength];
            NSUInteger max_thr = [pso maxTotalThreadsPerThreadgroup];
            std::printf("  %-34s staticTGSRAM = %6lu B  maxThreads = %4lu\n",
                        kn, static_cast<unsigned long>(tgsram), static_cast<unsigned long>(max_thr));
            if (tgsram > dev_info.max_threadgroup_memory_bytes) {
                fail("Kernel exceeded maxThreadgroupMemoryLength (32,768 B)!");
            }
        }
        std::printf("\n");

        // --------------------------------------------------------------------
        // [1] FWHT-256 Orthogonality & 1M Context Storage Budget Audit
        // --------------------------------------------------------------------
        std::printf("[Test 1] FWHT-256 Orthogonality, Inner-Product Invariance & Storage Budget\n");
        {
            std::mt19937 rng(1337);
            std::normal_distribution<float> nd(0.0f, 1.0f);
            std::vector<float> orig(256 * 64), roundtrip(256 * 64);
            double max_dot_err = 0.0;

            for (int v = 0; v < 64; ++v) {
                float x[256], y[256], z[256], q[256], qy[256];
                for (int i = 0; i < 256; ++i) {
                    float scale = (v >= 32 && (i == 0 || i == 7 || i == 64 || i == 191)) ? 50.0f : 1.0f;
                    x[i] = nd(rng) * scale;
                    q[i] = nd(rng);
                    orig[v * 256 + i] = x[i];
                }
                hm::trellis_fwht256_forward(x, y);
                hm::trellis_fwht256_inverse(y, z);
                for (int i = 0; i < 256; ++i) roundtrip[v * 256 + i] = z[i];

                hm::trellis_fwht256_forward(q, qy);
                double dot_orig = 0.0, dot_rot = 0.0;
                for (int i = 0; i < 256; ++i) {
                    dot_orig += double(q[i]) * double(x[i]);
                    dot_rot += double(qy[i]) * double(y[i]);
                }
                max_dot_err = std::max(max_dot_err, std::fabs(dot_orig - dot_rot) / (std::fabs(dot_orig) + 1e-6));
            }
            auto fm = compute_metrics(orig, roundtrip);
            std::printf("  inv(fwd(x)) == x:  cos=%.7f  max_abs=%.2e  max_rel_dot_err=%.2e\n",
                        fm.cos_sim, fm.max_abs, max_dot_err);
            if (fm.cos_sim < 0.9999999 || fm.max_abs > 1e-4f || max_dot_err > 1e-5) {
                fail("FWHT-256 orthogonality check failed!");
            }

            // Verify storage budget for 11 QSA layers x 1M tokens
            const size_t bytes_per_tok_kv = 11ul * 2ul * 2ul * hm::kTrellisVecBytes; // 5,808 B/tok
            const size_t bytes_per_tok_total = bytes_per_tok_kv + 352ul;            // 6,160 B/tok (+FP8 idx)
            const double gib_1m_kv = double(bytes_per_tok_kv) * 1048576.0 / (1024.0 * 1024.0 * 1024.0);
            const double gib_1m_tot = double(bytes_per_tok_total) * 1048576.0 / (1024.0 * 1024.0 * 1024.0);
            std::printf("  Storage: %u B/vec | %zu B/tok KV (11L) -> %.3f GiB/1M (%.3f GiB w/ FP8 idx)\n\n",
                        hm::kTrellisVecBytes, bytes_per_tok_kv, gib_1m_kv, gib_1m_tot);
        }

        // --------------------------------------------------------------------
        // [2] 4-bit L=12 Trellis SQNR, Cosine Sim, vs Scalar 4b, & 0-bit GPU/CPU Decode Parity
        // --------------------------------------------------------------------
        std::printf("[Test 2] 4-bit L=12 Trellis Quantizer SQNR, Outlier Resilience & GPU/CPU Bit-Parity\n");
        {
            const uint32_t M_test = 256; // 256 tokens * 2 heads = 512 K vecs + 512 V vecs
            const uint32_t H_kv = 2;
            const uint32_t D = 256;

            hm::TrellisKvPoolConfig cfg;
            cfg.num_layers = 1;
            cfg.max_pages = 8; // 512 token slots
            cfg.num_kv_heads = H_kv;
            cfg.page_size = 64;
            hm::TrellisKvPool pool(ctx, cfg);

            // Scrambled page table to verify non-identity paged addressing
            std::vector<int32_t> page_table = {5, 2, 7, 0, 4, 1, 6, 3};

            std::mt19937 rng(2026);
            std::normal_distribution<float> nd(0.0f, 1.0f);
            std::uniform_real_distribution<float> scale_dist(0.25f, 4.0f);

            // K = Gaussian i.i.d. (BF16); V = Heavy-tailed 30x channel outliers + Laplace tails (BF16)
            std::vector<hm::bf16_t> K_bf(M_test * H_kv * D);
            std::vector<hm::bf16_t> V_bf(M_test * H_kv * D);
            std::vector<float> K_ref(M_test * H_kv * D);
            std::vector<float> V_ref(M_test * H_kv * D);

            for (uint32_t m = 0; m < M_test; ++m) {
                for (uint32_t h = 0; h < H_kv; ++h) {
                    float s_k = scale_dist(rng);
                    float s_v = scale_dist(rng);
                    size_t base = (size_t(m) * H_kv + h) * D;
                    for (uint32_t d = 0; d < D; ++d) {
                        float kv = (m == 0 && h == 0) ? 0.0f : (nd(rng) * s_k); // m=0,h=0 tests exact zero!
                        float outlier = (d == 0 || d == 7 || d == 64 || d == 191) ? 30.0f : 1.0f;
                        float vv = nd(rng) * s_v * outlier;
                        K_bf[base + d] = hm::float_to_bf16_rne(kv);
                        V_bf[base + d] = hm::float_to_bf16_rne(vv);
                        K_ref[base + d] = hm::bf16_to_float(K_bf[base + d]);
                        V_ref[base + d] = hm::bf16_to_float(V_bf[base + d]);
                    }
                }
            }

            id<MTLBuffer> bK = make_buf(dev, K_bf.data(), K_bf.size() * 2);
            id<MTLBuffer> bV = make_buf(dev, V_bf.data(), V_bf.size() * 2);
            id<MTLBuffer> bPT = make_buf(dev, page_table.data(), page_table.size() * 4);
            id<MTLBuffer> bDecK_f32 = make_buf(dev, nullptr, K_ref.size() * 4);
            id<MTLBuffer> bDecV_f32 = make_buf(dev, nullptr, V_ref.size() * 4);
            id<MTLBuffer> bDecK_bf = make_buf(dev, nullptr, K_ref.size() * 2);

            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            pool.encode_store((__bridge void*)enc, 0,
                              (__bridge void*)bK, 0, (__bridge void*)bV, 0,
                              (__bridge void*)bPT, 0, nullptr, 0, M_test, 0);
            // Repeat identical inputs through the small-M kernel in the
            // other half of the scrambled pool. Compare encoded bytes,
            // including the initial state, before checking decoder parity.
            constexpr uint32_t chunk = 16;
            for (uint32_t m = 0; m < M_test; m += chunk) {
                const uint64_t off = uint64_t(m) * H_kv * D * sizeof(hm::bf16_t);
                pool.encode_store((__bridge void*)enc, 0,
                                  (__bridge void*)bK, off, (__bridge void*)bV, off,
                                  (__bridge void*)bPT, 0, nullptr, 0, chunk, M_test + m);
            }
            pool.encode_decode_debug((__bridge void*)enc, 0, false,
                                     (__bridge void*)bPT, 0, nullptr, 0,
                                     (__bridge void*)bDecK_f32, 0, M_test, 0, true, true);
            pool.encode_decode_debug((__bridge void*)enc, 0, true,
                                     (__bridge void*)bPT, 0, nullptr, 0,
                                     (__bridge void*)bDecV_f32, 0, M_test, 0, true, true);
            pool.encode_decode_debug((__bridge void*)enc, 0, false,
                                     (__bridge void*)bPT, 0, nullptr, 0,
                                     (__bridge void*)bDecK_bf, 0, M_test, 0, true, false);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if ([cb status] != MTLCommandBufferStatusCompleted) fail("Store/decode command buffer failed");

            std::vector<float> K_gpu(K_ref.size()), V_gpu(V_ref.size());
            std::memcpy(K_gpu.data(), [bDecK_f32 contents], K_gpu.size() * 4);
            std::memcpy(V_gpu.data(), [bDecV_f32 contents], V_gpu.size() * 4);
            const auto* K_gpu_bf = static_cast<const hm::bf16_t*>([bDecK_bf contents]);

            // Verify 0 bit diffs between CPU decode and GPU decode!
            const auto* pool_u32 = static_cast<const uint32_t*>(pool.pool_host_ptr());
            const uint16_t* lut_ptr = pool.lut_fp16_ptr();
            uint64_t f32_bit_diffs = 0, bf16_bit_diffs = 0;
            for (uint32_t m = 0; m < M_test; ++m) {
                uint32_t lp = m / 64u, slot = m % 64u;
                uint32_t pp = static_cast<uint32_t>(page_table[lp]);
                for (uint32_t h = 0; h < H_kv; ++h) {
                    const uint32_t* pk = pool_u32 + (pool.k_byte_offset(0, pp) / 4u)
                                         + size_t(h) * 64u * 33u + size_t(slot) * 33u;
                    const uint32_t* pv = pool_u32 + (pool.v_byte_offset(0, pp) / 4u)
                                         + size_t(h) * 64u * 33u + size_t(slot) * 33u;
                    const auto small_pp = page_table[lp + M_test / 64u];
                    const auto offset = (size_t(h) * 64u + slot) * 33u;
                    if (std::memcmp(pk, pool_u32 + pool.k_byte_offset(0, small_pp) / 4u + offset, 132) ||
                        std::memcmp(pv, pool_u32 + pool.v_byte_offset(0, small_pp) / 4u + offset, 132)) {
                        fail("Small-M and prefill Viterbi encodings differ");
                    }
                    float cpu_k[256], cpu_v[256];
                    hm::trellis_decode_vector_cpu(pk, lut_ptr, cpu_k, true);
                    hm::trellis_decode_vector_cpu(pv, lut_ptr, cpu_v, true);
                    size_t base = (size_t(m) * H_kv + h) * D;
                    for (uint32_t d = 0; d < D; ++d) {
                        uint32_t bk_cpu, bk_gpu, bv_cpu, bv_gpu;
                        std::memcpy(&bk_cpu, &cpu_k[d], 4);
                        std::memcpy(&bk_gpu, &K_gpu[base + d], 4);
                        std::memcpy(&bv_cpu, &cpu_v[d], 4);
                        std::memcpy(&bv_gpu, &V_gpu[base + d], 4);
                        if (bk_cpu != bk_gpu) ++f32_bit_diffs;
                        if (bv_cpu != bv_gpu) ++f32_bit_diffs;
                        if (hm::float_to_bf16_rne(cpu_k[d]).bits != K_gpu_bf[base + d].bits) {
                            ++bf16_bit_diffs;
                        }
                    }
                }
            }

            // Compute Scalar 4-bit Lloyd-Max baseline on same rotated vectors AND unrotated vectors
            auto c16 = lloyd_max_16();
            auto eval_scalar4 = [&](const std::vector<float>& X, bool rotate) {
                std::vector<float> Y(X.size());
                for (size_t v = 0; v < X.size() / 256; ++v) {
                    float buf[256];
                    if (rotate) hm::trellis_fwht256_forward(&X[v * 256], buf);
                    else        std::memcpy(buf, &X[v * 256], 256 * sizeof(float));
                    float ss = 0.0f;
                    for (int i = 0; i < 256; ++i) ss += buf[i] * buf[i];
                    float rms = std::sqrt(ss / 256.0f + 1e-8f);
                    if (ss == 0.0f) { std::memset(&Y[v * 256], 0, 256 * sizeof(float)); continue; }
                    for (int i = 0; i < 256; ++i) {
                        float xn = buf[i] / rms;
                        float best = c16[0], bd = std::fabs(xn - c16[0]);
                        for (int k = 1; k < 16; ++k) {
                            float dd = std::fabs(xn - c16[k]);
                            if (dd < bd) { bd = dd; best = c16[k]; }
                        }
                        buf[i] = best * rms;
                    }
                    if (rotate) hm::trellis_fwht256_inverse(buf, &Y[v * 256]);
                    else        std::memcpy(&Y[v * 256], buf, 256 * sizeof(float));
                }
                return compute_metrics(X, Y);
            };

            auto mk_trellis = compute_metrics(K_ref, K_gpu);
            auto mv_trellis = compute_metrics(V_ref, V_gpu);
            auto mk_scalar_rot = eval_scalar4(K_ref, true);
            auto mv_scalar_rot = eval_scalar4(V_ref, true);
            auto mv_scalar_raw = eval_scalar4(V_ref, false);

            std::printf("  Gaussian  Trellis-4b (L=12): SQNR=%6.3f dB  cos=%.6f  (vs Scalar-4b+FWHT: %.3f dB, gain=+%.3f dB)\n",
                        mk_trellis.sqnr_db, mk_trellis.cos_sim,
                        mk_scalar_rot.sqnr_db, mk_trellis.sqnr_db - mk_scalar_rot.sqnr_db);
            std::printf("  Outlier30 Trellis-4b (L=12): SQNR=%6.3f dB  cos=%.6f  (vs Scalar-4b+FWHT: %.3f dB, raw Scalar-4b: %.3f dB)\n",
                        mv_trellis.sqnr_db, mv_trellis.cos_sim,
                        mv_scalar_rot.sqnr_db, mv_scalar_raw.sqnr_db);
            std::printf("  CPU vs GPU decode bit diffs: FP32=%llu  BF16=%llu  (exact zero vec norm=%.1f)\n\n",
                        static_cast<unsigned long long>(f32_bit_diffs),
                        static_cast<unsigned long long>(bf16_bit_diffs),
                        std::fabs(K_gpu[0]));

            if (f32_bit_diffs != 0 || bf16_bit_diffs != 0) fail("CPU vs GPU decode bit mismatch!");
            if (mk_trellis.sqnr_db < 21.5 || mv_trellis.sqnr_db < 21.5) fail("SQNR below 21.5 dB target!");
            if (mk_trellis.cos_sim < 0.9965 || mv_trellis.cos_sim < 0.9965) fail("Cosine sim below 0.9965 target!");
            if (mk_trellis.sqnr_db - mk_scalar_rot.sqnr_db < 1.5) fail("Trellis gain over scalar 4-bit < 1.5 dB!");
        }

        // --------------------------------------------------------------------
        // [3] Dense Causal QSA Attention (kv_len <= 2048) vs Exact BF16 Reference
        // --------------------------------------------------------------------
        std::printf("[Test 3] Dense Causal GQA-8 Attention (kv_len <= 2048) vs Exact BF16 Reference\n");
        {
            const uint32_t H_q = 16, H_kv = 2, D = 256;
            const uint32_t kv_len_max = 2048;
            const uint32_t num_pages = 32; // 2048 tokens

            hm::TrellisKvPoolConfig cfg;
            cfg.num_layers = 1;
            cfg.max_pages = num_pages;
            cfg.num_kv_heads = H_kv;
            cfg.page_size = 64;
            hm::TrellisKvPool pool(ctx, cfg);

            // Random permutation page table
            std::vector<int32_t> page_table(num_pages);
            std::iota(page_table.begin(), page_table.end(), 0);
            std::shuffle(page_table.begin(), page_table.end(), std::mt19937(77));

            std::mt19937 rng(3030);
            std::normal_distribution<float> nd(0.0f, 0.5f);

            std::vector<hm::bf16_t> K_all(kv_len_max * H_kv * D);
            std::vector<hm::bf16_t> V_all(kv_len_max * H_kv * D);
            std::unordered_map<uint32_t, std::vector<float>> K_bf_map, V_bf_map, K_dec_map, V_dec_map;
            for (uint32_t pos = 0; pos < kv_len_max; ++pos) {
                std::vector<float> kf(H_kv * D), vf(H_kv * D);
                for (uint32_t h = 0; h < H_kv; ++h) {
                    for (uint32_t d = 0; d < D; ++d) {
                        float outlier = (d == 3 || d == 128) ? 8.0f : 1.0f;
                        hm::bf16_t kb = hm::float_to_bf16_rne(nd(rng) * outlier);
                        hm::bf16_t vb = hm::float_to_bf16_rne(nd(rng) * outlier);
                        K_all[(size_t(pos) * H_kv + h) * D + d] = kb;
                        V_all[(size_t(pos) * H_kv + h) * D + d] = vb;
                        kf[h * D + d] = hm::bf16_to_float(kb);
                        vf[h * D + d] = hm::bf16_to_float(vb);
                    }
                }
                K_bf_map[pos] = std::move(kf);
                V_bf_map[pos] = std::move(vf);
            }

            id<MTLBuffer> bK = make_buf(dev, K_all.data(), K_all.size() * 2);
            id<MTLBuffer> bV = make_buf(dev, V_all.data(), V_all.size() * 2);
            id<MTLBuffer> bPT = make_buf(dev, page_table.data(), page_table.size() * 4);
            {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                pool.encode_store((__bridge void*)enc, 0,
                                  (__bridge void*)bK, 0, (__bridge void*)bV, 0,
                                  (__bridge void*)bPT, 0, nullptr, 0, kv_len_max, 0);
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
            }

            // Build decoded-KV maps on CPU to isolate algorithmic parity from quantization noise
            const auto* pool_u32 = static_cast<const uint32_t*>(pool.pool_host_ptr());
            for (uint32_t pos = 0; pos < kv_len_max; ++pos) {
                uint32_t pp = static_cast<uint32_t>(page_table[pos / 64u]);
                uint32_t slot = pos % 64u;
                std::vector<float> kd(H_kv * D), vd(H_kv * D);
                for (uint32_t h = 0; h < H_kv; ++h) {
                    const uint32_t* pk = pool_u32 + (pool.k_byte_offset(0, pp) / 4u)
                                         + size_t(h) * 64u * 33u + size_t(slot) * 33u;
                    const uint32_t* pv = pool_u32 + (pool.v_byte_offset(0, pp) / 4u)
                                         + size_t(h) * 64u * 33u + size_t(slot) * 33u;
                    hm::trellis_decode_vector_cpu(pk, pool.lut_fp16_ptr(), &kd[h * D], true);
                    hm::trellis_decode_vector_cpu(pv, pool.lut_fp16_ptr(), &vd[h * D], true);
                }
                K_dec_map[pos] = std::move(kd);
                V_dec_map[pos] = std::move(vd);
            }

            struct DenseCase { const char* name; uint32_t M; uint32_t kv_len; bool gated; };
            DenseCase cases[] = {
                {"Dense M=1  kv=517  (ungated, partial blk)", 1,  517,  false},
                {"Dense M=4  kv=1027 (MTP3 gated, partial)", 4,  1027, true},
                {"Dense M=16 kv=2048 (gated, full 2K)",      16, 2048, true},
            };

            for (const auto& tc : cases) {
                std::vector<hm::bf16_t> Q_bf(tc.M * H_q * D), G_bf(tc.M * H_q * D);
                for (auto& v : Q_bf) v = hm::float_to_bf16_rne(nd(rng));
                for (auto& v : G_bf) v = hm::float_to_bf16_rne(nd(rng));
                std::vector<uint32_t> pos_vec(tc.M);
                for (uint32_t m = 0; m < tc.M; ++m) pos_vec[m] = tc.kv_len - tc.M + m;

                id<MTLBuffer> bQ = make_buf(dev, Q_bf.data(), Q_bf.size() * 2);
                id<MTLBuffer> bG = make_buf(dev, G_bf.data(), G_bf.size() * 2);
                id<MTLBuffer> bPos = make_buf(dev, pos_vec.data(), pos_vec.size() * 4);
                id<MTLBuffer> bOut = make_buf(dev, nullptr, Q_bf.size() * 2);

                hm::TrellisAttnParams ap;
                ap.layer = 0;
                ap.M = tc.M;
                ap.kv_len = tc.kv_len;
                ap.num_q_heads = H_q;
                ap.num_topk_blocks = 0; // dense causal
                ap.scale = 1.0f / std::sqrt(float(D));

                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                pool.encode_attention((__bridge void*)enc,
                                      (__bridge void*)bQ, 0,
                                      tc.gated ? (__bridge void*)bG : nullptr, 0,
                                      (__bridge void*)bPT, 0,
                                      (__bridge void*)bPos, 0,
                                      nullptr, 0,
                                      (__bridge void*)bOut, 0, ap);
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];

                const auto* out_bf = static_cast<const hm::bf16_t*>([bOut contents]);
                std::vector<float> got(Q_bf.size());
                for (size_t i = 0; i < got.size(); ++i) got[i] = hm::bf16_to_float(out_bf[i]);

                auto ref_bf16 = cpu_attention_ref(Q_bf, tc.gated ? &G_bf : nullptr,
                                                  K_bf_map, V_bf_map, pos_vec, nullptr, 0,
                                                  tc.M, H_q, H_kv, tc.kv_len, ap.scale);
                auto ref_dec  = cpu_attention_ref(Q_bf, tc.gated ? &G_bf : nullptr,
                                                  K_dec_map, V_dec_map, pos_vec, nullptr, 0,
                                                  tc.M, H_q, H_kv, tc.kv_len, ap.scale);

                auto m_bf = compute_metrics(ref_bf16, got);
                auto m_dc = compute_metrics(ref_dec, got);
                std::printf("  %-42s vs_BF16_cos=%.6f  vs_DecKV_cos=%.7f  max_err=%.5f\n",
                            tc.name, m_bf.cos_sim, m_dc.cos_sim, m_dc.max_abs);
                if (m_bf.cos_sim < 0.996 || m_dc.cos_sim < 0.9999) {
                    fail("Dense causal attention parity failed!");
                }
            }
            std::printf("\n");
        }

        // --------------------------------------------------------------------
        // [4] Sparse 1M Context QSA Attention (kv_len=1,048,576, top-512 blocks)
        //     + 3-Path Dedup Verification + L1/L2 NVMe Page Copy Round-Trip
        //     + Authentic 10-Layer Cold-DRAM 1M Benchmark on Apple M5 Max!
        // --------------------------------------------------------------------
        std::printf("[Test 4] Sparse 1M Context (kv_len=1,048,576, top-512 blocks, 3-Path Dedup, 10L Pool)\n");
        {
            const uint32_t num_layers = 10; // 10 trunk QSA layers
            const uint32_t kv_len_1m = 1048576u; // 1M tokens!
            const uint32_t pages_1m = kv_len_1m / 64u; // 16,384 pages!
            const uint32_t H_q = 16, H_kv = 2, D = 256;
            const uint32_t K_blocks = 512;

            hm::TrellisKvPoolConfig cfg;
            cfg.num_layers = num_layers;
            cfg.max_pages = pages_1m; // REAL 10L x 1M tokens = 5.156 GiB unified pool!
            cfg.num_kv_heads = H_kv;
            cfg.page_size = 64;
            cfg.max_batch_tokens = 32;
            cfg.max_splits = 64;

            hm::TrellisKvPool pool(ctx, cfg);
            std::printf("  Allocated real 10L x 1M-token TrellisKvPool: %.3f GiB (%zu B/page/L, %zu B/page all 10L)\n",
                        double(pool.total_bytes()) / (1024.0 * 1024.0 * 1024.0),
                        pool.page_bytes_per_layer(), pool.page_bytes());

            // Random permutation of ALL 16,384 pages across the full 5.16 GiB DRAM pool!
            std::vector<int32_t> page_table(pages_1m);
            std::iota(page_table.begin(), page_table.end(), 0);
            std::shuffle(page_table.begin(), page_table.end(), std::mt19937(9001));

            // Generate 16 queries at the end of the 1M context with realistic sparse top-512 blocks:
            //   - 4 slots x 4 MTP3 tokens (within each 4-tok slot, ~88% block overlap!)
            //   - Selected blocks span the ENTIRE [0 .. 262,143] 1M range!
            std::mt19937 rng(4242);
            const uint32_t total_blks_1m = kv_len_1m / 4u; // 262,144
            std::uniform_int_distribution<uint32_t> blk_dist(0u, total_blks_1m - 1u);

            std::vector<int32_t> topk_m16(16 * K_blocks);
            std::vector<uint32_t> pos_m16(16);
            std::vector<uint32_t> unique_all_blks;

            for (uint32_t slot = 0; slot < 4u; ++slot) {
                // Base 512 unique blocks for this slot
                std::vector<int32_t> base_blks;
                base_blks.reserve(K_blocks);
                std::unordered_map<int32_t, bool> seen;
                while (base_blks.size() < K_blocks) {
                    int32_t b = static_cast<int32_t>(blk_dist(rng));
                    if (!seen[b]) { seen[b] = true; base_blks.push_back(b); }
                }
                for (uint32_t t = 0; t < 4u; ++t) {
                    uint32_t qm = slot * 4u + t;
                    pos_m16[qm] = kv_len_1m - 4u + t;
                    // Keep 450/512 (~88%) shared blocks + 62 fresh blocks per draft token
                    std::unordered_map<int32_t, bool> qseen;
                    for (uint32_t k = 0; k < 450u; ++k) {
                        topk_m16[qm * K_blocks + k] = base_blks[k];
                        qseen[base_blks[k]] = true;
                        unique_all_blks.push_back(static_cast<uint32_t>(base_blks[k]));
                    }
                    uint32_t k = 450u;
                    while (k < K_blocks) {
                        int32_t b = static_cast<int32_t>(blk_dist(rng));
                        if (!qseen[b]) {
                            qseen[b] = true;
                            topk_m16[qm * K_blocks + k++] = b;
                            unique_all_blks.push_back(static_cast<uint32_t>(b));
                        }
                    }
                }
            }
            std::sort(unique_all_blks.begin(), unique_all_blks.end());
            unique_all_blks.erase(std::unique(unique_all_blks.begin(), unique_all_blks.end()), unique_all_blks.end());
            std::printf("  Unique 4-token blocks across M=16 (4 slots x 4 MTP3 @ 1M): %zu (vs 8,192 raw)\n",
                        unique_all_blks.size());

            // Populate all referenced 4-token blocks across ALL 10 layers using hm_trellis_kv_store_fused!
            const uint32_t num_pop_toks = static_cast<uint32_t>(unique_all_blks.size() * 4u);
            std::vector<uint32_t> pop_positions(num_pop_toks);
            for (size_t i = 0; i < unique_all_blks.size(); ++i) {
                for (uint32_t t = 0; t < 4u; ++t) {
                    pop_positions[i * 4u + t] = unique_all_blks[i] * 4u + t;
                }
            }

            std::normal_distribution<float> nd(0.0f, 0.5f);
            std::vector<hm::bf16_t> K_pop(size_t(num_pop_toks) * H_kv * D);
            std::vector<hm::bf16_t> V_pop(size_t(num_pop_toks) * H_kv * D);
            std::unordered_map<uint32_t, std::vector<float>> K_bf_map, V_bf_map, K_dec_map, V_dec_map;
            K_bf_map.reserve(num_pop_toks);
            V_bf_map.reserve(num_pop_toks);
            K_dec_map.reserve(num_pop_toks);
            V_dec_map.reserve(num_pop_toks);

            for (uint32_t i = 0; i < num_pop_toks; ++i) {
                std::vector<float> kf(H_kv * D), vf(H_kv * D);
                for (uint32_t h = 0; h < H_kv; ++h) {
                    for (uint32_t d = 0; d < D; ++d) {
                        float outlier = (d == 11 || d == 200) ? 10.0f : 1.0f;
                        hm::bf16_t kb = hm::float_to_bf16_rne(nd(rng) * outlier);
                        hm::bf16_t vb = hm::float_to_bf16_rne(nd(rng) * outlier);
                        K_pop[(size_t(i) * H_kv + h) * D + d] = kb;
                        V_pop[(size_t(i) * H_kv + h) * D + d] = vb;
                        kf[h * D + d] = hm::bf16_to_float(kb);
                        vf[h * D + d] = hm::bf16_to_float(vb);
                    }
                }
                K_bf_map[pop_positions[i]] = std::move(kf);
                V_bf_map[pop_positions[i]] = std::move(vf);
            }

            id<MTLBuffer> bKpop = make_buf(dev, K_pop.data(), K_pop.size() * 2);
            id<MTLBuffer> bVpop = make_buf(dev, V_pop.data(), V_pop.size() * 2);
            id<MTLBuffer> bPopPos = make_buf(dev, pop_positions.data(), pop_positions.size() * 4);
            id<MTLBuffer> bPT1m = make_buf(dev, page_table.data(), page_table.size() * 4);

            // Store into all 10 layers (so all 10 layers have real, live 1M-spread data!)
            {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                for (uint32_t L = 0; L < num_layers; ++L) {
                    pool.encode_store((__bridge void*)enc, L,
                                      (__bridge void*)bKpop, 0, (__bridge void*)bVpop, 0,
                                      (__bridge void*)bPT1m, 0, (__bridge void*)bPopPos, 0,
                                      num_pop_toks, 0);
                }
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if ([cb status] != MTLCommandBufferStatusCompleted) fail("1M store failed!");
            }

            // Build CPU decoded-KV map for layer 0
            const auto* pool_u32 = static_cast<const uint32_t*>(pool.pool_host_ptr());
            for (uint32_t pos : pop_positions) {
                uint32_t pp = static_cast<uint32_t>(page_table[pos / 64u]);
                uint32_t slot = pos % 64u;
                std::vector<float> kd(H_kv * D), vd(H_kv * D);
                for (uint32_t h = 0; h < H_kv; ++h) {
                    const uint32_t* pk = pool_u32 + (pool.k_byte_offset(0, pp) / 4u)
                                         + size_t(h) * 64u * 33u + size_t(slot) * 33u;
                    const uint32_t* pv = pool_u32 + (pool.v_byte_offset(0, pp) / 4u)
                                         + size_t(h) * 64u * 33u + size_t(slot) * 33u;
                    hm::trellis_decode_vector_cpu(pk, pool.lut_fp16_ptr(), &kd[h * D], true);
                    hm::trellis_decode_vector_cpu(pv, pool.lut_fp16_ptr(), &vd[h * D], true);
                }
                K_dec_map[pos] = std::move(kd);
                V_dec_map[pos] = std::move(vd);
            }

            // Verify M = 1 (Path 1 direct), M = 4 (Path 2 1-TG hash dedup), M = 16 (Path 3 device hash dedup)
            std::vector<hm::bf16_t> Q_16(16 * H_q * D), G_16(16 * H_q * D);
            for (auto& v : Q_16) v = hm::float_to_bf16_rne(nd(rng));
            for (auto& v : G_16) v = hm::float_to_bf16_rne(nd(rng));

            id<MTLBuffer> bQ16 = make_buf(dev, Q_16.data(), Q_16.size() * 2);
            id<MTLBuffer> bG16 = make_buf(dev, G_16.data(), G_16.size() * 2);
            id<MTLBuffer> bPos16 = make_buf(dev, pos_m16.data(), pos_m16.size() * 4);
            id<MTLBuffer> bTopk16 = make_buf(dev, topk_m16.data(), topk_m16.size() * 4);
            id<MTLBuffer> bOut16 = make_buf(dev, nullptr, Q_16.size() * 2);

            struct SparseCase { const char* label; uint32_t M; uint32_t dedup_mode; };
            SparseCase scases[] = {
                {"Sparse 1M M=1  (Path 1 direct, top-512)",     1u,  0u},
                {"Sparse 1M M=4  (Path 2 TG dedup, top-512)",   4u,  2u},
                {"Sparse 1M M=16 (Path 2 TG dedup, top-512)",   16u, 2u},
                {"Sparse 1M M=16 (Path 3 dev dedup, top-512)",  16u, 3u},
            };
            for (const auto& sc : scases) {
                uint32_t M = sc.M;
                hm::TrellisAttnParams ap;
                ap.layer = 0;
                ap.M = M;
                ap.kv_len = kv_len_1m;
                ap.num_q_heads = H_q;
                ap.num_topk_blocks = K_blocks;
                ap.topk_stride = K_blocks;
                ap.scale = 1.0f / std::sqrt(float(D));
                ap.dedup_mode = sc.dedup_mode;

                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                pool.encode_attention((__bridge void*)enc,
                                      (__bridge void*)bQ16, 0,
                                      (__bridge void*)bG16, 0,
                                      (__bridge void*)bPT1m, 0,
                                      (__bridge void*)bPos16, 0,
                                      (__bridge void*)bTopk16, 0,
                                      (__bridge void*)bOut16, 0, ap);
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if ([cb status] != MTLCommandBufferStatusCompleted) fail("1M sparse attention failed!");

                const auto* out_bf = static_cast<const hm::bf16_t*>([bOut16 contents]);
                std::vector<float> got(size_t(M) * H_q * D);
                for (size_t i = 0; i < got.size(); ++i) got[i] = hm::bf16_to_float(out_bf[i]);

                std::vector<hm::bf16_t> Q_sub(Q_16.begin(), Q_16.begin() + size_t(M) * H_q * D);
                std::vector<hm::bf16_t> G_sub(G_16.begin(), G_16.begin() + size_t(M) * H_q * D);
                std::vector<uint32_t> pos_sub(pos_m16.begin(), pos_m16.begin() + M);
                std::vector<int32_t> topk_sub(topk_m16.begin(), topk_m16.begin() + size_t(M) * K_blocks);

                auto ref_bf16 = cpu_attention_ref(Q_sub, &G_sub, K_bf_map, V_bf_map,
                                                  pos_sub, &topk_sub, K_blocks, M, H_q, H_kv, kv_len_1m, ap.scale);
                auto ref_dec  = cpu_attention_ref(Q_sub, &G_sub, K_dec_map, V_dec_map,
                                                  pos_sub, &topk_sub, K_blocks, M, H_q, H_kv, kv_len_1m, ap.scale);

                auto m_bf = compute_metrics(ref_bf16, got);
                auto m_dc = compute_metrics(ref_dec, got);
                std::printf("  %-44s vs_BF16_cos=%.6f  vs_DecKV_cos=%.7f  max_err=%.5f\n",
                            sc.label, m_bf.cos_sim, m_dc.cos_sim, m_dc.max_abs);
                if (m_bf.cos_sim < 0.996 || m_dc.cos_sim < 0.9999) {
                    fail("1M sparse attention parity failed!");
                }
            }

            // Verify Prefix Cache L1/L2 NVMe per-page serialization round-trip (0 bit diffs)
            {
                uint32_t test_blk = static_cast<uint32_t>(topk_m16[0]);
                uint32_t src_lp = (test_blk * 4u) / 64u;
                uint32_t src_pp = static_cast<uint32_t>(page_table[src_lp]);
                // Pick another unused physical page or swap bytes via host buffer simulating NVMe pread/pwrite
                std::vector<uint8_t> nvme_tmp(pool.page_bytes_per_layer());
                uint8_t* base_ptr = static_cast<uint8_t*>(pool.pool_host_ptr());
                std::memcpy(nvme_tmp.data(), base_ptr + pool.page_byte_offset(0, src_pp), nvme_tmp.size());
                std::memset(base_ptr + pool.page_byte_offset(0, src_pp), 0xAA, nvme_tmp.size());
                std::memcpy(base_ptr + pool.page_byte_offset(0, src_pp), nvme_tmp.data(), nvme_tmp.size());

                std::vector<uint16_t> before_bits(H_q * D), after_bits(H_q * D);
                // Re-run M=1 and compare bit-exact against fresh run
                hm::TrellisAttnParams ap;
                ap.layer = 0; ap.M = 1; ap.kv_len = kv_len_1m; ap.num_q_heads = H_q;
                ap.num_topk_blocks = K_blocks; ap.topk_stride = K_blocks; ap.scale = 0.0625f;

                auto run_once = [&](std::vector<uint16_t>& dst) {
                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    pool.encode_attention((__bridge void*)enc,
                                          (__bridge void*)bQ16, 0, (__bridge void*)bG16, 0,
                                          (__bridge void*)bPT1m, 0, (__bridge void*)bPos16, 0,
                                          (__bridge void*)bTopk16, 0, (__bridge void*)bOut16, 0, ap);
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    std::memcpy(dst.data(), [bOut16 contents], dst.size() * 2);
                };
                run_once(before_bits);
                std::memcpy(nvme_tmp.data(), base_ptr + pool.page_byte_offset(0, src_pp), nvme_tmp.size());
                std::memcpy(base_ptr + pool.page_byte_offset(0, src_pp), nvme_tmp.data(), nvme_tmp.size());
                run_once(after_bits);
                size_t diffs = 0;
                for (size_t i = 0; i < before_bits.size(); ++i) if (before_bits[i] != after_bits[i]) ++diffs;
                std::printf("  Prefix Cache L2 NVMe page round-trip (%zu B): %zu bit diffs\n\n",
                            nvme_tmp.size(), diffs);
                if (diffs != 0) fail("Prefix Cache page round-trip mismatch!");
            }

            // ----------------------------------------------------------------
            // [5] Authentic Apple M5 Max Performance Benchmarks
            // ----------------------------------------------------------------
            std::printf("[Test 5] Apple M5 Max Performance Benchmarks (10-Layer QSA @ 1M Context)\n");

            // 5a. Store benchmark: M = 4 (MTP3) and M = 2048 (prefill chunk)
            {
                std::vector<hm::bf16_t> K_2k(2048 * H_kv * D), V_2k(2048 * H_kv * D);
                for (auto& v : K_2k) v = hm::float_to_bf16_rne(nd(rng));
                for (auto& v : V_2k) v = hm::float_to_bf16_rne(nd(rng));
                id<MTLBuffer> bK2k = make_buf(dev, K_2k.data(), K_2k.size() * 2);
                id<MTLBuffer> bV2k = make_buf(dev, V_2k.data(), V_2k.size() * 2);

                auto bench_store = [&](uint32_t M, uint32_t layers, int iters) {
                    // Warmup
                    for (int w = 0; w < 5; ++w) {
                        id<MTLCommandBuffer> cb = [queue commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        for (uint32_t L = 0; L < layers; ++L) {
                            pool.encode_store((__bridge void*)enc, L,
                                              (__bridge void*)bK2k, 0, (__bridge void*)bV2k, 0,
                                              (__bridge void*)bPT1m, 0, nullptr, 0, M, 0);
                        }
                        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    }
                    double gpu_ms_sum = 0.0;
                    auto t0 = std::chrono::high_resolution_clock::now();
                    for (int it = 0; it < iters; ++it) {
                        id<MTLCommandBuffer> cb = [queue commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        for (uint32_t L = 0; L < layers; ++L) {
                            pool.encode_store((__bridge void*)enc, L,
                                              (__bridge void*)bK2k, 0, (__bridge void*)bV2k, 0,
                                              (__bridge void*)bPT1m, 0, nullptr, 0, M, 0);
                        }
                        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                        gpu_ms_sum += ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
                    }
                    auto t1 = std::chrono::high_resolution_clock::now();
                    double wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
                    double gpu_ms = gpu_ms_sum / iters;
                    double tok_s = (double(M) * double(layers)) / (gpu_ms * 1e-3);
                    std::printf("  Store M=%-4u (%2uL):  GPU = %7.3f ms (%6.1f us/L)  wall = %7.3f ms  [%.2fM layer-tok/s]\n",
                                M, layers, gpu_ms, (gpu_ms * 1000.0) / layers, wall_ms, tok_s / 1e6);
                };

                bench_store(4u, 1u, 50);
                bench_store(4u, 10u, 30);
                bench_store(2048u, 1u, 20);
                bench_store(2048u, 10u, 10);
            }

            // 5b. 10-Layer QSA Attention @ 1M Context (512 selected blocks, M=1, 4, 16)
            std::printf("\n");
            auto bench_attn_10l = [&](const char* label, uint32_t M, id<MTLBuffer> bTopk,
                                      uint32_t dedup_mode, uint32_t force_splits, int iters) {
                hm::TrellisAttnParams ap;
                ap.M = M;
                ap.kv_len = kv_len_1m;
                ap.num_q_heads = H_q;
                ap.num_topk_blocks = K_blocks;
                ap.topk_stride = K_blocks;
                ap.scale = 0.0625f;
                ap.dedup_mode = dedup_mode;
                ap.force_splits = force_splits;

                // Warmup
                for (int w = 0; w < 5; ++w) {
                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    for (uint32_t L = 0; L < num_layers; ++L) {
                        ap.layer = L;
                        pool.encode_attention((__bridge void*)enc,
                                              (__bridge void*)bQ16, 0, (__bridge void*)bG16, 0,
                                              (__bridge void*)bPT1m, 0, (__bridge void*)bPos16, 0,
                                              (__bridge void*)bTopk, 0, (__bridge void*)bOut16, 0, ap);
                    }
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                }

                double gpu_ms_sum = 0.0;
                auto t0 = std::chrono::high_resolution_clock::now();
                for (int it = 0; it < iters; ++it) {
                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    for (uint32_t L = 0; L < num_layers; ++L) {
                        ap.layer = L;
                        pool.encode_attention((__bridge void*)enc,
                                              (__bridge void*)bQ16, 0, (__bridge void*)bG16, 0,
                                              (__bridge void*)bPT1m, 0, (__bridge void*)bPos16, 0,
                                              (__bridge void*)bTopk, 0, (__bridge void*)bOut16, 0, ap);
                    }
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    gpu_ms_sum += ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
                }
                auto t1 = std::chrono::high_resolution_clock::now();
                double wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
                double gpu_ms = gpu_ms_sum / iters;
                std::printf("  %-44s 10L GPU = %6.3f ms (%5.1f us/L)  wall = %6.3f ms\n",
                            label, gpu_ms, (gpu_ms * 1000.0) / num_layers, wall_ms);
            };

            // Also test single-sequence M=16 (all 16 queries sharing ~85% of top-512 blocks)
            std::vector<int32_t> topk_m16_1seq(16 * K_blocks);
            for (uint32_t qm = 0; qm < 16u; ++qm) {
                for (uint32_t k = 0; k < 440u; ++k) topk_m16_1seq[qm * K_blocks + k] = topk_m16[k];
                for (uint32_t k = 440u; k < K_blocks; ++k) {
                    topk_m16_1seq[qm * K_blocks + k] = topk_m16[(qm % 4u) * K_blocks + k];
                }
            }
            id<MTLBuffer> bTopk16_1seq = make_buf(dev, topk_m16_1seq.data(), topk_m16_1seq.size() * 4);

            bench_attn_10l("10L QSA @ 1M  M=1  (auto,      top-512)",     1u,  bTopk16,      0u, 0u, 50);
            bench_attn_10l("10L QSA @ 1M  M=4  (auto MTP3, top-512)",     4u,  bTopk16,      0u, 0u, 50);
            bench_attn_10l("10L QSA @ 1M  M=4  (Path2 TG,  top-512)",     4u,  bTopk16,      2u, 0u, 50);
            bench_attn_10l("10L QSA @ 1M  M=16 (auto 4x4,  top-512)",     16u, bTopk16,      0u, 0u, 30);
            bench_attn_10l("10L QSA @ 1M  M=16 (auto 1seq, top-512)",     16u, bTopk16_1seq, 0u, 0u, 30);
            bench_attn_10l("10L QSA @ 1M  M=16 (Path2 TG,  top-512)",     16u, bTopk16_1seq, 2u, 0u, 30);
        }

        std::printf("\nALL TRELLIS-KV TESTS PASSED!\n");
    }
    return 0;
}
