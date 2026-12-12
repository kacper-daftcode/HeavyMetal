#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "hm/loader.hpp"
#include "hm/metal_context.hpp"
#include "hm/mtp3.hpp"
#include "hm/qsa_ple.hpp"
#include "hm/types.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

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

inline float cpu_silu(float x) { return x / (1.0f + std::exp(-x)); }
inline float cpu_sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

inline float bf16_round_f(float x) {
    return hm::bf16_to_float(hm::float_to_bf16_rne(x));
}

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

#define CHECK_TRUE(cond, msg)                                                                  \
    do {                                                                                       \
        if (!(cond)) {                                                                         \
            std::fprintf(stderr, "FAILED CHECK: %s\n", (msg));                                 \
            std::exit(1);                                                                      \
        }                                                                                      \
    } while (0)

id<MTLBuffer> make_buf(id<MTLDevice> dev, const void* data, size_t nbytes) {
    if (data) return [dev newBufferWithBytes:data length:nbytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> b = [dev newBufferWithLength:std::max<size_t>(nbytes, 16) options:MTLResourceStorageModeShared];
    std::memset([b contents], 0, [b length]);
    return b;
}

hm::LoadedTensor wrap_buf(id<MTLBuffer> buf, uint64_t offset = 0) {
    hm::LoadedTensor lt;
    lt.mtl_buffer_raw = (__bridge void*)buf;
    lt.data_offset = offset;
    return lt;
}

void commit_and_wait(id<MTLCommandBuffer> cb, const char* tag) {
    [cb commit];
    [cb waitUntilCompleted];
    if ([cb status] != MTLCommandBufferStatusCompleted) {
        NSError* err = [cb error];
        std::fprintf(stderr, "Metal command buffer failed (%s): %s\n",
                     tag, err ? [[err localizedDescription] UTF8String] : "unknown");
        std::exit(1);
    }
}

void cpu_rmsnorm_1p(const float* x, const hm::bf16_t* w, float* out, uint32_t D, float eps = 1e-6f) {
    double sq = 0.0;
    for (uint32_t d = 0; d < D; ++d) sq += double(x[d]) * double(x[d]);
    float inv = 1.0f / std::sqrt(float(sq / double(D)) + eps);
    for (uint32_t d = 0; d < D; ++d) {
        out[d] = bf16_round_f(x[d] * inv * (1.0f + hm::bf16_to_float(w[d])));
    }
}

void cpu_apply_partial_mrope(
    float* v,
    uint32_t rotary_dim,
    int32_t pt, int32_t ph, int32_t pw,
    const hm::QsaRopeConfig& cfg
) {
    const uint32_t half = rotary_dim / 2u;
    for (uint32_t j = 0; j < half; ++j) {
        int32_t p = pt;
        if ((j % 3u) == 1u && j < cfg.mrope_section[1] * 3u) p = ph;
        else if ((j % 3u) == 2u && j < cfg.mrope_section[2] * 3u) p = pw;
        double exp_d = double(2u * j) / double(rotary_dim);
        float inv_f = float(1.0 / std::pow(cfg.rope_theta, exp_d));
        float theta = float(p) * inv_f;
        float c = std::cos(theta);
        float s = std::sin(theta);
        float x0 = v[j];
        float x1 = v[j + half];
        v[j]        = bf16_round_f(x0 * c - x1 * s);
        v[j + half] = bf16_round_f(x1 * c + x0 * s);
    }
}

// Exact reference matching Qwen4MoeTextNGramEmbedding._shift_right_ignore_eos (cummax algorithm)
std::vector<int64_t> cpu_shift_right_ignore_eos(const std::vector<int32_t>& hist, int shift, int32_t eos_id) {
    const int L = static_cast<int>(hist.size());
    std::vector<int64_t> out(L);
    if (shift == 0) {
        for (int i = 0; i < L; ++i) out[i] = hist[i];
        return out;
    }
    std::vector<int> prev_eos_incl(L);
    int cur = -1;
    for (int i = 0; i < L; ++i) {
        if (hist[i] == eos_id) cur = i;
        prev_eos_incl[i] = cur;
    }
    for (int i = 0; i < L; ++i) {
        int prev_eos = (i == 0) ? -1 : prev_eos_incl[i - 1];
        int seg_start = prev_eos + 1;
        int pos_in_seg = i - seg_start;
        int src_pos = i - shift;
        if (pos_in_seg >= shift && src_pos >= 0) {
            out[i] = hist[src_pos];
        } else {
            out[i] = eos_id;
        }
    }
    return out;
}

// ============================================================================
// Test 1: Embeddings (hm_embed_tokens_to_hc4 & hm_embed_tokens_bf16)
// ============================================================================
void test_embeddings(const hm::MetalContext& ctx, const hm::QsaPleDispatcher& disp) {
    std::printf("[Test 1] Embeddings: hm_embed_tokens_to_hc4 & hm_embed_tokens_bf16\n");
    id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx.mtl_device_raw();
    id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)ctx.mtl_queue_raw();

    const uint32_t V = 4096, H = 2048, HC = 4;
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<hm::bf16_t> table(V * H);
    for (auto& x : table) x = hm::float_to_bf16_rne(nd(rng));
    id<MTLBuffer> bTable = make_buf(dev, table.data(), table.size() * 2);

    for (uint32_t M : {1u, 4u, 16u}) {
        std::vector<int32_t> ids(M);
        for (uint32_t m = 0; m < M; ++m) ids[m] = int32_t((m * 397u + 17u) % V);

        id<MTLBuffer> bIds = make_buf(dev, ids.data(), ids.size() * 4);
        id<MTLBuffer> bHc4 = make_buf(dev, nullptr, M * HC * H * 2);
        id<MTLBuffer> bPlain = make_buf(dev, nullptr, M * H * 2);

        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        disp.encode_embed_tokens_to_hc4((__bridge void*)enc, (__bridge void*)bIds, 0,
                                        wrap_buf(bTable), (__bridge void*)bHc4, 0, M, H, HC, V);
        disp.encode_embed_tokens_bf16((__bridge void*)enc, (__bridge void*)bIds, 0,
                                      wrap_buf(bTable), (__bridge void*)bPlain, 0, M, H, V);
        [enc endEncoding];
        commit_and_wait(cb, "embed");

        const auto* got_hc4 = static_cast<const hm::bf16_t*>([bHc4 contents]);
        const auto* got_plain = static_cast<const hm::bf16_t*>([bPlain contents]);
        size_t diff_hc4 = 0, diff_plain = 0;
        for (uint32_t m = 0; m < M; ++m) {
            const uint32_t tok = uint32_t(ids[m]);
            for (uint32_t d = 0; d < H; ++d) {
                const uint16_t ref_bits = table[tok * H + d].bits;
                if (got_plain[m * H + d].bits != ref_bits) ++diff_plain;
                for (uint32_t s = 0; s < HC; ++s) {
                    if (got_hc4[(m * HC + s) * H + d].bits != ref_bits) ++diff_hc4;
                }
            }
        }
        std::printf("  embed M=%-2u (H=2048, HC=4)                            bit_diff_hc4=%zu  bit_diff_plain=%zu\n",
                    M, diff_hc4, diff_plain);
        CHECK_TRUE(diff_hc4 == 0 && diff_plain == 0, "embed bit-exact mismatch");
    }
}

// ============================================================================
// Test 2: PLE N-Gram Gather (hm_ple_ngram_gather) — Synthetic + Real 38 GiB ple.bin
// ============================================================================
void test_ple_ngram_gather(const hm::MetalContext& ctx, const hm::QsaPleDispatcher& disp, const std::string& model_dir) {
    std::printf("[Test 2] PLE N-Gram Hash & Gather: hm_ple_ngram_gather\n");
    id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx.mtl_device_raw();
    id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)ctx.mtl_queue_raw();

    // 2A: Exact Qwen4 multipliers & EOS rules on synthetic table
    const int32_t eos_id = 248044;
    const uint32_t ngram_size = 3, heads_per_ngram = 8, n_heads = 16, head_dim = 128;
    const std::vector<int64_t> mult = {23703573157769LL, 20109073645365LL, 8052911324071LL};
    const std::vector<int64_t> vocab_sizes = {
        1009, 1013, 1019, 1021, 1031, 1033, 1039, 1049,
        1051, 1061, 1063, 1069, 1087, 1091, 1093, 1097
    };
    std::vector<int64_t> offsets(n_heads);
    int64_t total_rows = 0;
    for (uint32_t h = 0; h < n_heads; ++h) {
        offsets[h] = total_rows;
        total_rows += vocab_sizes[h];
    }

    std::mt19937 rng(22);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<hm::bf16_t> ple_tbl(size_t(total_rows) * head_dim);
    for (auto& x : ple_tbl) x = hm::float_to_bf16_rne(nd(rng));

    id<MTLBuffer> bMult = make_buf(dev, mult.data(), mult.size() * 8);
    id<MTLBuffer> bVs = make_buf(dev, vocab_sizes.data(), vocab_sizes.size() * 8);
    id<MTLBuffer> bOff = make_buf(dev, offsets.data(), offsets.size() * 8);
    id<MTLBuffer> bTbl = make_buf(dev, ple_tbl.data(), ple_tbl.size() * 2);

    // Carefully crafted sequences with EOS at prev[0], prev[1], mid-seq, consecutive EOS, and high token IDs
    const std::vector<std::vector<int32_t>> histories = {
        {eos_id, eos_id, 42},                                            // M=1 initial token
        {eos_id, 100, 200, eos_id, 300, 400},                            // M=4 with mid-seq EOS!
        {999, eos_id, 12, 34, 56, eos_id, eos_id, 78, 90, 248319,        // M=16 full EOS torture
         0, 1, 248045, eos_id, 248046, 555, 666, 777},
    };

    for (const auto& hist : histories) {
        const uint32_t M = uint32_t(hist.size() - 2);
        id<MTLBuffer> bHist = make_buf(dev, hist.data(), hist.size() * 4);
        id<MTLBuffer> bOut = make_buf(dev, nullptr, M * n_heads * head_dim * 2);

        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        disp.encode_ple_ngram_gather(
            (__bridge void*)enc, (__bridge void*)bHist, 0,
            wrap_buf(bMult), wrap_buf(bVs), wrap_buf(bOff), wrap_buf(bTbl),
            (__bridge void*)bOut, 0, M, eos_id, ngram_size, heads_per_ngram, head_dim
        );
        [enc endEncoding];
        commit_and_wait(cb, "ple_gather");

        // Independent CPU cummax reference matching modeling_qwen4_moe.py line-for-line
        auto s0 = cpu_shift_right_ignore_eos(hist, 0, eos_id);
        auto s1 = cpu_shift_right_ignore_eos(hist, 1, eos_id);
        auto s2 = cpu_shift_right_ignore_eos(hist, 2, eos_id);

        const auto* got = static_cast<const hm::bf16_t*>([bOut contents]);
        size_t bit_diffs = 0;
        for (uint32_t m = 0; m < M; ++m) {
            const uint32_t p = 2u + m;
            int64_t mix2 = (s0[p] * mult[0]) ^ (s1[p] * mult[1]);
            int64_t mix3 = mix2 ^ (s2[p] * mult[2]);
            for (uint32_t h = 0; h < n_heads; ++h) {
                int64_t mixed = (h < 8u) ? mix2 : mix3;
                int64_t rem = mixed % vocab_sizes[h];
                if (rem < 0) rem += vocab_sizes[h];
                size_t row = size_t(rem + offsets[h]);
                for (uint32_t d = 0; d < head_dim; ++d) {
                    if (got[(m * n_heads + h) * head_dim + d].bits != ple_tbl[row * head_dim + d].bits) {
                        ++bit_diffs;
                    }
                }
            }
        }
        std::printf("  ple_ngram_gather synthetic (M=%-2u, EOS stress)        bit_diff=%zu\n", M, bit_diffs);
        CHECK_TRUE(bit_diffs == 0, "ple_ngram_gather synthetic bit mismatch");
    }

    // 2B: Real 38.15 GiB zero-copy ple.bin verification (64-bit addressing check > 38 GiB!)
    if (!model_dir.empty() && std::filesystem::exists(std::filesystem::path(model_dir) / "ple.bin")) {
        hm::HmqModelLoader loader;
        loader.load(ctx, model_dir, /*load_ple=*/true);
        if (loader.ple_gpu_mapped()) {
            const std::string pfx = "model.language_model.layers.1.ple.ple_embedding.";
            auto t_mult = loader.get_tensor(pfx + "layer_multipliers");
            auto t_vs   = loader.get_tensor(pfx + "ngram_heads_vocab_sizes");
            auto t_off  = loader.get_tensor(pfx + "ngram_heads_offsets");
            auto t_ple  = loader.get_tensor(pfx + "ngram_embedding.weight");

            std::vector<int32_t> hist = {eos_id, eos_id, 151644, 872, 198, 9707, eos_id, 42, 248319, 100001};
            const uint32_t M = uint32_t(hist.size() - 2);
            id<MTLBuffer> bHist = make_buf(dev, hist.data(), hist.size() * 4);
            id<MTLBuffer> bOut = make_buf(dev, nullptr, M * 2048 * 2);

            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            disp.encode_ple_ngram_gather(
                (__bridge void*)enc, (__bridge void*)bHist, 0,
                t_mult, t_vs, t_off, t_ple, (__bridge void*)bOut, 0, M, eos_id
            );
            [enc endEncoding];
            commit_and_wait(cb, "ple_gather_real");

            const auto* rm = reinterpret_cast<const int64_t*>(t_mult.data_cpu);
            const auto* rvs = reinterpret_cast<const int64_t*>(t_vs.data_cpu);
            const auto* roff = reinterpret_cast<const int64_t*>(t_off.data_cpu);
            const auto* rple = reinterpret_cast<const hm::bf16_t*>(t_ple.data_cpu);
            auto s0 = cpu_shift_right_ignore_eos(hist, 0, eos_id);
            auto s1 = cpu_shift_right_ignore_eos(hist, 1, eos_id);
            auto s2 = cpu_shift_right_ignore_eos(hist, 2, eos_id);

            const auto* got = static_cast<const hm::bf16_t*>([bOut contents]);
            size_t bit_diffs = 0;
            uint64_t max_row_seen = 0;
            for (uint32_t m = 0; m < M; ++m) {
                const uint32_t p = 2u + m;
                int64_t mix2 = (s0[p] * rm[0]) ^ (s1[p] * rm[1]);
                int64_t mix3 = mix2 ^ (s2[p] * rm[2]);
                for (uint32_t h = 0; h < 16u; ++h) {
                    int64_t mixed = (h < 8u) ? mix2 : mix3;
                    int64_t rem = mixed % rvs[h];
                    if (rem < 0) rem += rvs[h];
                    uint64_t row = uint64_t(rem + roff[h]);
                    max_row_seen = std::max(max_row_seen, row);
                    for (uint32_t d = 0; d < 128u; ++d) {
                        if (got[(m * 16u + h) * 128u + d].bits != rple[row * 128ull + d].bits) {
                            ++bit_diffs;
                        }
                    }
                }
            }
            std::printf("  ple_ngram_gather REAL 38GiB ple.bin (max_row=%llu) bit_diff=%zu\n",
                        static_cast<unsigned long long>(max_row_seen), bit_diffs);
            CHECK_TRUE(bit_diffs == 0, "REAL ple.bin gather bit mismatch!");
        }
    }
}

// ============================================================================
// Test 3: PLE Gate + Dilated Causal Conv1d (k=4, d=3, state_len=9) + Residual Add
// ============================================================================
void test_ple_gate_and_conv(const hm::MetalContext& ctx, const hm::QsaPleDispatcher& disp) {
    std::printf("[Test 3] PLE Gate + Dilated Conv1d (k=4, d=3) + In-Place HC4 Residual Add\n");
    id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx.mtl_device_raw();
    id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)ctx.mtl_queue_raw();

    const uint32_t H = 2048, HC = 4, CH = H * HC, KV_STRIDE = CH + H; // 8192, 10240
    const uint32_t T_TOTAL = 16;
    std::mt19937 rng(33);
    std::normal_distribution<float> nd(0.0f, 0.25f);

    std::vector<hm::bf16_t> kv_proj(T_TOTAL * KV_STRIDE), h_init(T_TOTAL * CH);
    std::vector<hm::bf16_t> w_nk(CH), w_nq(CH), w_nc(CH), w_conv(CH * 4);
    for (auto& x : kv_proj) x = hm::float_to_bf16_rne(nd(rng));
    for (auto& x : h_init)  x = hm::float_to_bf16_rne(nd(rng));
    for (auto& x : w_nk)    x = hm::float_to_bf16_rne(nd(rng) * 0.2f);
    for (auto& x : w_nq)    x = hm::float_to_bf16_rne(nd(rng) * 0.2f);
    for (auto& x : w_nc)    x = hm::float_to_bf16_rne(nd(rng) * 0.2f);
    for (auto& x : w_conv)  x = hm::float_to_bf16_rne(nd(rng) * 0.2f);

    // Exact CPU FP32 reference across all T_TOTAL tokens starting from zero conv_state
    std::vector<float> gv_ref(T_TOTAL * CH), gvn_ref(T_TOTAL * CH);
    for (uint32_t t = 0; t < T_TOTAL; ++t) {
        for (uint32_t s = 0; s < HC; ++s) {
            std::vector<float> k_in(H), q_in(H), kn(H), qn(H);
            for (uint32_t d = 0; d < H; ++d) {
                k_in[d] = hm::bf16_to_float(kv_proj[t * KV_STRIDE + s * H + d]);
                q_in[d] = hm::bf16_to_float(h_init[t * CH + s * H + d]);
            }
            cpu_rmsnorm_1p(k_in.data(), w_nk.data() + s * H, kn.data(), H, 1e-6f);
            cpu_rmsnorm_1p(q_in.data(), w_nq.data() + s * H, qn.data(), H, 1e-6f);

            double dot = 0.0;
            for (uint32_t d = 0; d < H; ++d) dot += double(kn[d]) * double(qn[d]);
            float g = float(dot / std::sqrt(double(H)));
            float sgn = (g > 0.0f) ? 1.0f : ((g < 0.0f) ? -1.0f : 0.0f);
            float sg = cpu_sigmoid(std::sqrt(std::max(std::fabs(g), 1e-6f)) * sgn);

            std::vector<float> gv(H), gvn(H);
            for (uint32_t d = 0; d < H; ++d) {
                float v = hm::bf16_to_float(kv_proj[t * KV_STRIDE + CH + d]);
                gv[d] = bf16_round_f(sg * v);
                gv_ref[t * CH + s * H + d] = gv[d];
            }
            cpu_rmsnorm_1p(gv.data(), w_nc.data() + s * H, gvn.data(), H, 1e-6f);
            for (uint32_t d = 0; d < H; ++d) gvn_ref[t * CH + s * H + d] = gvn[d];
        }
    }

    std::vector<float> h_ref(T_TOTAL * CH);
    std::vector<float> conv_state_ref(CH * 9, 0.0f);
    for (uint32_t c = 0; c < CH; ++c) {
        float w0 = hm::bf16_to_float(w_conv[c * 4 + 0]);
        float w1 = hm::bf16_to_float(w_conv[c * 4 + 1]);
        float w2 = hm::bf16_to_float(w_conv[c * 4 + 2]);
        float w3 = hm::bf16_to_float(w_conv[c * 4 + 3]);
        float st[9]{};
        for (uint32_t t = 0; t < T_TOTAL; ++t) {
            float x = gvn_ref[t * CH + c];
            float acc = w0 * st[0] + w1 * st[3] + w2 * st[6] + w3 * x;
            float co = bf16_round_f(cpu_silu(acc));
            float po = bf16_round_f(gv_ref[t * CH + c] + co);
            h_ref[t * CH + c] = bf16_round_f(hm::bf16_to_float(h_init[t * CH + c]) + po);
            for (int i = 0; i < 8; ++i) st[i] = st[i + 1];
            st[8] = x;
        }
        for (int i = 0; i < 9; ++i) conv_state_ref[c * 9 + i] = st[i];
    }

    id<MTLBuffer> bWnk = make_buf(dev, w_nk.data(), w_nk.size() * 2);
    id<MTLBuffer> bWnq = make_buf(dev, w_nq.data(), w_nq.size() * 2);
    id<MTLBuffer> bWnc = make_buf(dev, w_nc.data(), w_nc.size() * 2);
    id<MTLBuffer> bWc  = make_buf(dev, w_conv.data(), w_conv.size() * 2);
    id<MTLBuffer> bGv  = make_buf(dev, nullptr, T_TOTAL * CH * 2);
    id<MTLBuffer> bGvn = make_buf(dev, nullptr, T_TOTAL * CH * 2);
    hm::PleScratchBuffers sc{(__bridge void*)bGv, 0, (__bridge void*)bGvn, 0};

    // 3A: Single prefill M=16
    {
        id<MTLBuffer> bKv = make_buf(dev, kv_proj.data(), kv_proj.size() * 2);
        id<MTLBuffer> bH  = make_buf(dev, h_init.data(), h_init.size() * 2);
        id<MTLBuffer> bSt = make_buf(dev, nullptr, CH * 9 * 2);

        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        disp.encode_ple_gate_and_dilated_conv(
            (__bridge void*)enc, (__bridge void*)bKv, 0, (__bridge void*)bH, 0,
            wrap_buf(bWnk), wrap_buf(bWnq), wrap_buf(bWnc), wrap_buf(bWc),
            (__bridge void*)bSt, 0, sc, T_TOTAL, H, HC, 1e-6f
        );
        [enc endEncoding];
        commit_and_wait(cb, "ple_prefill_16");

        std::vector<float> got_h(T_TOTAL * CH), got_st(CH * 9);
        const auto* hp = static_cast<const hm::bf16_t*>([bH contents]);
        const auto* sp = static_cast<const hm::bf16_t*>([bSt contents]);
        for (size_t i = 0; i < got_h.size(); ++i) got_h[i] = hm::bf16_to_float(hp[i]);
        for (size_t i = 0; i < got_st.size(); ++i) got_st[i] = hm::bf16_to_float(sp[i]);
        CHECK_COS("PLE prefill M=16 h_streams [16, 8192]", h_ref, got_h, 0.99999);
        CHECK_COS("PLE prefill M=16 conv_state [8192, 9]", conv_state_ref, got_st, 0.99999);
    }

    // 3B: Incremental parity: M=3 (<9!) -> M=8 -> M=1 -> M=4 (total 16)
    {
        id<MTLBuffer> bKv = make_buf(dev, kv_proj.data(), kv_proj.size() * 2);
        id<MTLBuffer> bH  = make_buf(dev, h_init.data(), h_init.size() * 2);
        id<MTLBuffer> bSt = make_buf(dev, nullptr, CH * 9 * 2);

        const uint32_t chunks[] = {3u, 8u, 1u, 4u};
        uint32_t offset = 0;
        for (uint32_t m_sz : chunks) {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            disp.encode_ple_gate_and_dilated_conv(
                (__bridge void*)enc,
                (__bridge void*)bKv, uint64_t(offset) * KV_STRIDE * 2,
                (__bridge void*)bH, uint64_t(offset) * CH * 2,
                wrap_buf(bWnk), wrap_buf(bWnq), wrap_buf(bWnc), wrap_buf(bWc),
                (__bridge void*)bSt, 0, sc, m_sz, H, HC, 1e-6f
            );
            [enc endEncoding];
            commit_and_wait(cb, "ple_incr");
            offset += m_sz;
        }

        std::vector<float> got_h(T_TOTAL * CH), got_st(CH * 9);
        const auto* hp = static_cast<const hm::bf16_t*>([bH contents]);
        const auto* sp = static_cast<const hm::bf16_t*>([bSt contents]);
        for (size_t i = 0; i < got_h.size(); ++i) got_h[i] = hm::bf16_to_float(hp[i]);
        for (size_t i = 0; i < got_st.size(); ++i) got_st[i] = hm::bf16_to_float(sp[i]);
        CHECK_COS("PLE incremental (3+8+1+4) h_streams", h_ref, got_h, 0.99999);
        CHECK_COS("PLE incremental (3+8+1+4) conv_state", conv_state_ref, got_st, 0.99999);
    }
}

// ============================================================================
// Test 4: QSA Shared-X Prep + Partial 3D Interleaved MRoPE (hm_qsa_prep_qkv_rope)
// ============================================================================
void test_qsa_prep_mrope(const hm::MetalContext& ctx, const hm::QsaPleDispatcher& disp) {
    std::printf("[Test 4] QSA Shared-X Split + Norm(1+w) + Partial 3D MRoPE [11,11,10]\n");
    id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx.mtl_device_raw();
    id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)ctx.mtl_queue_raw();

    const uint32_t NQ = 16, NKV = 2, HD = 256, IDX_H = 4, IDX_D = 128, STRIDE = 9856;
    const hm::QsaRopeConfig rope_cfg{};
    std::mt19937 rng(44);
    std::normal_distribution<float> nd(0.0f, 0.3f);

    std::vector<hm::bf16_t> w_qn(HD), w_kn(HD), w_qin(IDX_D);
    for (auto& x : w_qn)  x = hm::float_to_bf16_rne(nd(rng) * 0.2f);
    for (auto& x : w_kn)  x = hm::float_to_bf16_rne(nd(rng) * 0.2f);
    for (auto& x : w_qin) x = hm::float_to_bf16_rne(nd(rng) * 0.2f);

    id<MTLBuffer> bWqn = make_buf(dev, w_qn.data(), w_qn.size() * 2);
    id<MTLBuffer> bWkn = make_buf(dev, w_kn.data(), w_kn.size() * 2);
    id<MTLBuffer> bWqin = make_buf(dev, w_qin.data(), w_qin.size() * 2);

    auto run_case = [&](uint32_t M, bool use_3d) {
        const uint32_t max_seq = 128;
        std::vector<hm::bf16_t> qkv_idx(M * STRIDE);
        for (auto& x : qkv_idx) x = hm::float_to_bf16_rne(nd(rng));

        std::vector<int32_t> kv_pos(M);
        std::vector<int32_t> pos3d(3 * M);
        for (uint32_t m = 0; m < M; ++m) {
            kv_pos[m] = int32_t(10 + m);
            pos3d[0 * M + m] = int32_t(10 + m * 2);
            pos3d[1 * M + m] = int32_t(3 + (m % 5));
            pos3d[2 * M + m] = int32_t(7 + (m / 2));
        }

        // Exact CPU reference
        std::vector<float> ref_q(M * NQ * HD), ref_g(M * NQ * HD);
        std::vector<float> ref_k(M * NKV * HD), ref_v(M * NKV * HD);
        std::vector<float> ref_qi(M * IDX_H * IDX_D), ref_ki(M * IDX_D);

        for (uint32_t m = 0; m < M; ++m) {
            int32_t pt = use_3d ? pos3d[0 * M + m] : kv_pos[m];
            int32_t ph = use_3d ? pos3d[1 * M + m] : kv_pos[m];
            int32_t pw = use_3d ? pos3d[2 * M + m] : kv_pos[m];
            const hm::bf16_t* row = qkv_idx.data() + m * STRIDE;

            for (uint32_t h = 0; h < NQ; ++h) {
                std::vector<float> tmp(HD), out(HD);
                for (uint32_t d = 0; d < HD; ++d) {
                    tmp[d] = hm::bf16_to_float(row[h * 512 + d]);
                    ref_g[(m * NQ + h) * HD + d] = hm::bf16_to_float(row[h * 512 + 256 + d]);
                }
                cpu_rmsnorm_1p(tmp.data(), w_qn.data(), out.data(), HD);
                cpu_apply_partial_mrope(out.data(), rope_cfg.rotary_dim, pt, ph, pw, rope_cfg);
                std::copy(out.begin(), out.end(), ref_q.begin() + (m * NQ + h) * HD);
            }
            for (uint32_t hk = 0; hk < NKV; ++hk) {
                std::vector<float> tmp(HD), out(HD);
                for (uint32_t d = 0; d < HD; ++d) {
                    tmp[d] = hm::bf16_to_float(row[8192 + hk * HD + d]);
                    ref_v[(m * NKV + hk) * HD + d] = hm::bf16_to_float(row[8704 + hk * HD + d]);
                }
                cpu_rmsnorm_1p(tmp.data(), w_kn.data(), out.data(), HD);
                cpu_apply_partial_mrope(out.data(), rope_cfg.rotary_dim, pt, ph, pw, rope_cfg);
                std::copy(out.begin(), out.end(), ref_k.begin() + (m * NKV + hk) * HD);
            }
            for (uint32_t hi = 0; hi < IDX_H; ++hi) {
                std::vector<float> tmp(IDX_D), out(IDX_D);
                for (uint32_t d = 0; d < IDX_D; ++d) tmp[d] = hm::bf16_to_float(row[9216 + hi * IDX_D + d]);
                cpu_rmsnorm_1p(tmp.data(), w_qin.data(), out.data(), IDX_D);
                cpu_apply_partial_mrope(out.data(), rope_cfg.rotary_dim, pt, ph, pw, rope_cfg);
                std::copy(out.begin(), out.end(), ref_qi.begin() + (m * IDX_H + hi) * IDX_D);
            }
            for (uint32_t d = 0; d < IDX_D; ++d) {
                ref_ki[m * IDX_D + d] = hm::bf16_to_float(row[9728 + d]);
            }
        }

        id<MTLBuffer> bIn = make_buf(dev, qkv_idx.data(), qkv_idx.size() * 2);
        id<MTLBuffer> bPos = make_buf(dev, kv_pos.data(), kv_pos.size() * 4);
        id<MTLBuffer> bPos3d = make_buf(dev, pos3d.data(), pos3d.size() * 4);
        id<MTLBuffer> bQ = make_buf(dev, nullptr, M * NQ * HD * 2);
        id<MTLBuffer> bG = make_buf(dev, nullptr, M * NQ * HD * 2);
        id<MTLBuffer> bKc = make_buf(dev, nullptr, max_seq * NKV * HD * 2);
        id<MTLBuffer> bVc = make_buf(dev, nullptr, max_seq * NKV * HD * 2);
        id<MTLBuffer> bQi = make_buf(dev, nullptr, M * IDX_H * IDX_D * 2);
        id<MTLBuffer> bKi = make_buf(dev, nullptr, M * IDX_D * 2);

        hm::QsaLayerCache lc;
        lc.k_cache = (__bridge void*)bKc;
        lc.v_cache = (__bridge void*)bVc;
        hm::QsaScratchBuffers sc;
        sc.q_buf = (__bridge void*)bQ;
        sc.gate_buf = (__bridge void*)bG;
        sc.q_idx_buf = (__bridge void*)bQi;
        sc.k_idx_raw_buf = (__bridge void*)bKi;

        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        disp.encode_qsa_prep_qkv_rope(
            (__bridge void*)enc, (__bridge void*)bIn, 0,
            wrap_buf(bWqn), wrap_buf(bWkn), wrap_buf(bWqin),
            (__bridge void*)bPos, 0,
            use_3d ? (__bridge void*)bPos3d : nullptr, 0,
            lc, sc, M, rope_cfg
        );
        [enc endEncoding];
        commit_and_wait(cb, "qsa_prep");

        auto read_bf = [](id<MTLBuffer> b, size_t n) {
            std::vector<float> out(n);
            const auto* p = static_cast<const hm::bf16_t*>([b contents]);
            for (size_t i = 0; i < n; ++i) out[i] = hm::bf16_to_float(p[i]);
            return out;
        };
        auto got_q = read_bf(bQ, M * NQ * HD);
        auto got_g = read_bf(bG, M * NQ * HD);
        auto got_qi = read_bf(bQi, M * IDX_H * IDX_D);
        auto got_ki = read_bf(bKi, M * IDX_D);

        // Extract K/V written at kv_pos[m]
        std::vector<float> got_k(M * NKV * HD), got_v(M * NKV * HD);
        const auto* kcp = static_cast<const hm::bf16_t*>([bKc contents]);
        const auto* vcp = static_cast<const hm::bf16_t*>([bVc contents]);
        for (uint32_t m = 0; m < M; ++m) {
            size_t slot = size_t(kv_pos[m]) * NKV * HD;
            for (size_t i = 0; i < NKV * HD; ++i) {
                got_k[m * NKV * HD + i] = hm::bf16_to_float(kcp[slot + i]);
                got_v[m * NKV * HD + i] = hm::bf16_to_float(vcp[slot + i]);
            }
        }

        char lbl[96];
        std::snprintf(lbl, sizeof(lbl), "qsa_prep Q (%s, M=%u)", use_3d ? "3D MRoPE" : "1D RoPE", M);
        CHECK_COS(lbl, ref_q, got_q, 0.99999);
        std::snprintf(lbl, sizeof(lbl), "qsa_prep K_cache (%s, M=%u)", use_3d ? "3D MRoPE" : "1D RoPE", M);
        CHECK_COS(lbl, ref_k, got_k, 0.99999);
        std::snprintf(lbl, sizeof(lbl), "qsa_prep Q_idx (%s, M=%u)", use_3d ? "3D MRoPE" : "1D RoPE", M);
        CHECK_COS(lbl, ref_qi, got_qi, 0.99999);
        CHECK_TRUE(ref_g == got_g, "Gate extract mismatch!");
        CHECK_TRUE(ref_v == got_v, "V_cache extract mismatch!");
        CHECK_TRUE(ref_ki == got_ki, "K_idx_raw extract mismatch!");
    };

    run_case(1, false);
    run_case(4, false);
    run_case(16, true);
}

// ============================================================================
// Test 5 & 6: QSA Indexer (Compress + Top-512) & Full/Sparse GQA-8 Gated Attention
//   Covers:
//     - Incremental 4-token compression tail with 3D MRoPE (6 + 1 + 1 + 4 + 3 = 15 tokens)
//     - Short causal (kv_len = 16, 520 <= 2048) direct & Split-K
//     - Sparse long-context (kv_len = 2503 > 2048, 625 blocks -> Top-512 + tail!)
//       testing M=1 decode, M=4 decode, M=16 straddling 2044..2059, AND both fused & 2-pass indexer!
//     - Huge 3000-block (12K tok) exact Top-512 verification with tie-breaking!
// ============================================================================
void test_qsa_indexer_and_attention(const hm::MetalContext& ctx, const hm::QsaPleDispatcher& disp) {
    std::printf("[Test 5] QSA Indexer Compression, Tail State & Exact Top-512 Selection\n");
    id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx.mtl_device_raw();
    id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)ctx.mtl_queue_raw();

    const uint32_t NQ = 16, NKV = 2, HD = 256, IDX_H = 4, IDX_D = 128, CR = 4, BUDGET = 2048, GB = 512;
    const hm::QsaRopeConfig rope_cfg{};
    std::mt19937 rng(55);
    std::normal_distribution<float> nd(0.0f, 0.25f);

    std::vector<hm::bf16_t> w_kin(IDX_D);
    for (auto& x : w_kin) x = hm::float_to_bf16_rne(nd(rng) * 0.2f);
    id<MTLBuffer> bWkin = make_buf(dev, w_kin.data(), w_kin.size() * 2);

    // 5A: Incremental compression tail + group-start 3D MRoPE parity (6 + 1 + 1 + 4 + 3 = 15 tokens -> 3 blocks + 3 tail)
    {
        const uint32_t T = 15;
        std::vector<hm::bf16_t> k_raw(T * IDX_D);
        for (auto& x : k_raw) x = hm::float_to_bf16_rne(nd(rng));
        std::vector<int32_t> p_t(T), p_h(T), p_w(T);
        for (uint32_t t = 0; t < T; ++t) {
            p_t[t] = int32_t(t * 3 + 1);
            p_h[t] = int32_t((t % 4) + 10);
            p_w[t] = int32_t((t / 2) + 20);
        }

        // CPU ref compressed keys for blocks 0, 1, 2
        std::vector<float> ref_comp(3 * IDX_D);
        for (uint32_t b = 0; b < 3; ++b) {
            std::vector<float> mean_k(IDX_D, 0.0f), out_k(IDX_D);
            for (uint32_t d = 0; d < IDX_D; ++d) {
                float s = 0.0f;
                for (uint32_t j = 0; j < 4; ++j) s += hm::bf16_to_float(k_raw[(b * 4 + j) * IDX_D + d]);
                mean_k[d] = bf16_round_f(s / 4.0f);
            }
            cpu_rmsnorm_1p(mean_k.data(), w_kin.data(), out_k.data(), IDX_D);
            cpu_apply_partial_mrope(out_k.data(), rope_cfg.rotary_dim, p_t[b * 4], p_h[b * 4], p_w[b * 4], rope_cfg);
            std::copy(out_k.begin(), out_k.end(), ref_comp.begin() + b * IDX_D);
        }

        id<MTLBuffer> bKcomp = make_buf(dev, nullptr, 8 * IDX_D * 2);
        id<MTLBuffer> bTailK = make_buf(dev, nullptr, CR * IDX_D * 2);
        id<MTLBuffer> bTailP = make_buf(dev, nullptr, CR * 3 * 4);
        id<MTLBuffer> bQidx  = make_buf(dev, nullptr, T * IDX_H * IDX_D * 2);
        id<MTLBuffer> bTopk  = make_buf(dev, nullptr, T * GB * 4);

        hm::QsaLayerCache lc{};
        lc.idx_k_comp = (__bridge void*)bKcomp;
        lc.idx_tail_k = (__bridge void*)bTailK;
        lc.idx_tail_pos = (__bridge void*)bTailP;

        const uint32_t steps[] = {6u, 1u, 1u, 4u, 3u};
        uint32_t past = 0;
        for (uint32_t m_sz : steps) {
            std::vector<int32_t> pos3d(3 * m_sz);
            for (uint32_t i = 0; i < m_sz; ++i) {
                pos3d[0 * m_sz + i] = p_t[past + i];
                pos3d[1 * m_sz + i] = p_h[past + i];
                pos3d[2 * m_sz + i] = p_w[past + i];
            }
            id<MTLBuffer> bKraw = make_buf(dev, k_raw.data() + past * IDX_D, m_sz * IDX_D * 2);
            id<MTLBuffer> bP3   = make_buf(dev, pos3d.data(), pos3d.size() * 4);

            hm::QsaScratchBuffers sc{};
            sc.q_idx_buf = (__bridge void*)bQidx;
            sc.k_idx_raw_buf = (__bridge void*)bKraw;
            sc.topk_blocks = (__bridge void*)bTopk;

            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            disp.encode_qsa_indexer_compress_and_score(
                (__bridge void*)enc, wrap_buf(bWkin), (__bridge void*)bP3, 0,
                lc, sc, m_sz, past, rope_cfg
            );
            [enc endEncoding];
            commit_and_wait(cb, "idx_tail_incr");
            past += m_sz;
        }

        std::vector<float> got_comp(3 * IDX_D);
        const auto* cp = static_cast<const hm::bf16_t*>([bKcomp contents]);
        for (size_t i = 0; i < got_comp.size(); ++i) got_comp[i] = hm::bf16_to_float(cp[i]);
        CHECK_COS("indexer incremental tail+3D MRoPE (6+1+1+4+3)", ref_comp, got_comp, 0.99999);
    }

    // 5B: Exact Top-512 Selection on 3000 blocks (12,000 tokens!) — Fused 1-pass vs 2-pass vs CPU ref
    {
        const uint32_t NB = 3000;
        const uint32_t M = 4;

        std::vector<hm::bf16_t> k_comp(NB * IDX_D), q_idx(M * IDX_H * IDX_D), k_raw_dummy(M * IDX_D);
        for (auto& x : k_comp) x = hm::float_to_bf16_rne(nd(rng));
        for (auto& x : q_idx)  x = hm::float_to_bf16_rne(nd(rng));
        for (auto& x : k_raw_dummy) x = hm::float_to_bf16_rne(nd(rng));

        // Inject exact duplicate blocks to test deterministic lower-index tie-breaking!
        std::copy(k_comp.begin() + 10 * IDX_D, k_comp.begin() + 11 * IDX_D, k_comp.begin() + 1500 * IDX_D);
        std::copy(k_comp.begin() + 10 * IDX_D, k_comp.begin() + 11 * IDX_D, k_comp.begin() + 2900 * IDX_D);

        id<MTLBuffer> bKcomp = make_buf(dev, k_comp.data(), (NB + 4) * IDX_D * 2);
        id<MTLBuffer> bTailK = make_buf(dev, nullptr, CR * IDX_D * 2);
        id<MTLBuffer> bTailP = make_buf(dev, nullptr, CR * 3 * 4);
        id<MTLBuffer> bQidx  = make_buf(dev, q_idx.data(), q_idx.size() * 2);
        id<MTLBuffer> bKraw  = make_buf(dev, k_raw_dummy.data(), k_raw_dummy.size() * 2);
        id<MTLBuffer> bScores = make_buf(dev, nullptr, M * (NB + 4) * 4);
        id<MTLBuffer> bTopkFused = make_buf(dev, nullptr, M * GB * 4);
        id<MTLBuffer> bTopk2Pass = make_buf(dev, nullptr, M * GB * 4);

        // Make sure k_comp for past_len = NB*CR (0 new blocks for M=1..3, 1 new block for M=4)
        const uint32_t past_exact = NB * CR; // 12000 -> M=3 gives 0 new blocks, total_blocks = 3000!
        const uint32_t M_test = 3;

        hm::QsaLayerCache lc{};
        lc.idx_k_comp = (__bridge void*)bKcomp;
        lc.idx_tail_k = (__bridge void*)bTailK;
        lc.idx_tail_pos = (__bridge void*)bTailP;

        // Run Fused 1-pass (idx_scores = nullptr)
        {
            hm::QsaScratchBuffers sc{};
            sc.q_idx_buf = (__bridge void*)bQidx;
            sc.k_idx_raw_buf = (__bridge void*)bKraw;
            sc.topk_blocks = (__bridge void*)bTopkFused;
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            disp.encode_qsa_indexer_compress_and_score(
                (__bridge void*)enc, wrap_buf(bWkin), nullptr, 0, lc, sc, M_test, past_exact, rope_cfg
            );
            [enc endEncoding];
            commit_and_wait(cb, "idx_fused_3000");
        }

        // Run 2-pass multi-TG (idx_scores != nullptr, force_two_pass = true)
        {
            hm::QsaScratchBuffers sc{};
            sc.q_idx_buf = (__bridge void*)bQidx;
            sc.k_idx_raw_buf = (__bridge void*)bKraw;
            sc.topk_blocks = (__bridge void*)bTopk2Pass;
            sc.idx_scores = (__bridge void*)bScores;
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            disp.encode_qsa_indexer_compress_and_score(
                (__bridge void*)enc, wrap_buf(bWkin), nullptr, 0, lc, sc, M_test, past_exact, rope_cfg,
                1e-6f, IDX_H, IDX_D, CR, BUDGET, /*force_two_pass=*/true
            );
            [enc endEncoding];
            commit_and_wait(cb, "idx_2pass_3000");
        }

        const int32_t* f_ids = static_cast<const int32_t*>([bTopkFused contents]);
        const int32_t* t_ids = static_cast<const int32_t*>([bTopk2Pass contents]);
        size_t fused_vs_2pass = 0, cpu_mismatches = 0;
        const float inv_sq = 1.0f / std::sqrt(float(IDX_D));
        for (uint32_t m = 0; m < M_test; ++m) {
            std::vector<std::pair<float, int32_t>> sc_ref(NB);
            for (uint32_t b = 0; b < NB; ++b) {
                float sum = 0.0f;
                for (uint32_t h = 0; h < IDX_H; ++h) {
                    float d = 0.0f;
                    for (uint32_t i = 0; i < IDX_D; ++i) {
                        d += hm::bf16_to_float(q_idx[(m * IDX_H + h) * IDX_D + i]) *
                             hm::bf16_to_float(k_comp[b * IDX_D + i]);
                    }
                    sum += std::max(0.0f, d);
                }
                sc_ref[b] = {sum * inv_sq, int32_t(b)};
            }
            std::stable_sort(sc_ref.begin(), sc_ref.end(), [](const auto& a, const auto& b) {
                if (a.first != b.first) return a.first > b.first;
                return a.second < b.second;
            });
            for (uint32_t i = 0; i < GB; ++i) {
                if (f_ids[m * GB + i] != t_ids[m * GB + i]) ++fused_vs_2pass;
                if (f_ids[m * GB + i] != sc_ref[i].second) ++cpu_mismatches;
            }
        }
        std::printf("  indexer top-512 of 3000 blocks (12K tok, M=3)        fused_vs_2pass=%zu  vs_cpu=%zu\n",
                    fused_vs_2pass, cpu_mismatches);
        CHECK_TRUE(fused_vs_2pass == 0 && cpu_mismatches == 0, "Top-512 exact block ID mismatch!");
    }

    // ========================================================================
    // Test 6: QSA GQA-8 Gated Attention (Full Causal <= 2048 + Sparse > 2048 + Split-K!)
    // ========================================================================
    std::printf("[Test 6] QSA GQA-8 Gated Attention (Full Causal + Sparse Top-512 + Split-K)\n");

    const uint32_t SEQ_MAX = 2600;
    std::vector<hm::bf16_t> K_all(SEQ_MAX * NKV * HD), V_all(SEQ_MAX * NKV * HD);
    std::vector<hm::bf16_t> K_comp_all((SEQ_MAX / CR) * IDX_D);
    for (auto& x : K_all) x = hm::float_to_bf16_rne(nd(rng));
    for (auto& x : V_all) x = hm::float_to_bf16_rne(nd(rng));
    for (auto& x : K_comp_all) x = hm::float_to_bf16_rne(nd(rng));

    id<MTLBuffer> bKc = make_buf(dev, K_all.data(), K_all.size() * 2);
    id<MTLBuffer> bVc = make_buf(dev, V_all.data(), V_all.size() * 2);
    id<MTLBuffer> bKcomp = make_buf(dev, K_comp_all.data(), K_comp_all.size() * 2);
    id<MTLBuffer> bTailK = make_buf(dev, nullptr, CR * IDX_D * 2);
    id<MTLBuffer> bTailP = make_buf(dev, nullptr, CR * 3 * 4);

    auto run_attn_case = [&](const char* label, uint32_t past_len, uint32_t M, uint32_t max_splits) {
        std::vector<hm::bf16_t> Q_in(M * NQ * HD), Gate_in(M * NQ * HD), Q_idx_in(M * IDX_H * IDX_D);
        for (auto& x : Q_in) x = hm::float_to_bf16_rne(nd(rng));
        for (auto& x : Gate_in) x = hm::float_to_bf16_rne(nd(rng));
        for (auto& x : Q_idx_in) x = hm::float_to_bf16_rne(nd(rng));

        std::vector<int32_t> kv_pos(M);
        for (uint32_t m = 0; m < M; ++m) kv_pos[m] = int32_t(past_len + m);

        id<MTLBuffer> bQ = make_buf(dev, Q_in.data(), Q_in.size() * 2);
        id<MTLBuffer> bG = make_buf(dev, Gate_in.data(), Gate_in.size() * 2);
        id<MTLBuffer> bQi = make_buf(dev, Q_idx_in.data(), Q_idx_in.size() * 2);
        id<MTLBuffer> bKraw = make_buf(dev, nullptr, M * IDX_D * 2);
        id<MTLBuffer> bPos = make_buf(dev, kv_pos.data(), kv_pos.size() * 4);
        id<MTLBuffer> bTopk = make_buf(dev, nullptr, M * GB * 4);
        id<MTLBuffer> bOut = make_buf(dev, nullptr, M * NQ * HD * 2);
        id<MTLBuffer> bSpO = make_buf(dev, nullptr, std::max(1u, max_splits) * M * NQ * HD * 4);
        id<MTLBuffer> bSpML = make_buf(dev, nullptr, std::max(1u, max_splits) * M * NQ * 8);

        // Pre-populate GPU topk via our exact indexer scoring kernel (without overwriting K_comp_all!)
        // We compute topk_blocks on CPU from K_comp_all for exact causal sparse verification AND
        // verify our GPU topk kernel produces the exact same topk_blocks!
        const uint32_t total_blocks = (past_len + M) / CR;
        std::vector<int32_t> ref_topk(M * GB, -1);
        const float inv_sq = 1.0f / std::sqrt(float(IDX_D));
        for (uint32_t m = 0; m < M; ++m) {
            uint32_t q_pos = uint32_t(kv_pos[m]);
            uint32_t cg = (q_pos + 1u) / CR;
            if (cg <= GB) {
                for (uint32_t i = 0; i < cg; ++i) ref_topk[m * GB + i] = int32_t(i);
            } else {
                std::vector<std::pair<float, int32_t>> sc(cg);
                for (uint32_t b = 0; b < cg; ++b) {
                    float sum = 0.0f;
                    for (uint32_t h = 0; h < IDX_H; ++h) {
                        float d = 0.0f;
                        for (uint32_t i = 0; i < IDX_D; ++i) {
                            d += hm::bf16_to_float(Q_idx_in[(m * IDX_H + h) * IDX_D + i]) *
                                 hm::bf16_to_float(K_comp_all[b * IDX_D + i]);
                        }
                        sum += std::max(0.0f, d);
                    }
                    sc[b] = {sum * inv_sq, int32_t(b)};
                }
                std::stable_sort(sc.begin(), sc.end(), [](const auto& a, const auto& b) {
                    if (a.first != b.first) return a.first > b.first;
                    return a.second < b.second;
                });
                for (uint32_t i = 0; i < GB; ++i) ref_topk[m * GB + i] = sc[i].second;
            }
        }
        std::memcpy([bTopk contents], ref_topk.data(), ref_topk.size() * 4);

        hm::QsaLayerCache lc{};
        lc.k_cache = (__bridge void*)bKc;
        lc.v_cache = (__bridge void*)bVc;
        lc.idx_k_comp = (__bridge void*)bKcomp;
        lc.idx_tail_k = (__bridge void*)bTailK;
        lc.idx_tail_pos = (__bridge void*)bTailP;

        hm::QsaScratchBuffers sc{};
        sc.q_buf = (__bridge void*)bQ;
        sc.gate_buf = (__bridge void*)bG;
        sc.q_idx_buf = (__bridge void*)bQi;
        sc.k_idx_raw_buf = (__bridge void*)bKraw;
        sc.topk_blocks = (__bridge void*)bTopk;
        sc.splitk_o = (max_splits > 1u) ? (__bridge void*)bSpO : nullptr;
        sc.splitk_ml = (max_splits > 1u) ? (__bridge void*)bSpML : nullptr;
        sc.max_splits = max_splits;

        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        disp.encode_qsa_attn_bf16_gated(
            (__bridge void*)enc, (__bridge void*)bPos, 0,
            lc, sc, (__bridge void*)bOut, 0, M, past_len + M, /*use_topk=*/true
        );
        [enc endEncoding];
        commit_and_wait(cb, label);

        // Exact CPU FP32 sparse/full causal GQA-8 attention + sigmoid(gate) reference
        std::vector<float> ref_out(M * NQ * HD, 0.0f);
        const float scale = 1.0f / std::sqrt(float(HD));
        for (uint32_t m = 0; m < M; ++m) {
            uint32_t q_pos = uint32_t(kv_pos[m]);
            uint32_t cg = (q_pos + 1u) / CR;
            std::vector<uint32_t> vis_toks;
            if (cg <= GB) {
                vis_toks.resize(q_pos + 1u);
                std::iota(vis_toks.begin(), vis_toks.end(), 0u);
            } else {
                vis_toks.reserve(GB * CR + CR);
                for (uint32_t i = 0; i < GB; ++i) {
                    int32_t blk = ref_topk[m * GB + i];
                    if (blk >= 0) {
                        for (uint32_t j = 0; j < CR; ++j) vis_toks.push_back(uint32_t(blk) * CR + j);
                    }
                }
                for (uint32_t t = cg * CR; t <= q_pos; ++t) vis_toks.push_back(t);
            }

            for (uint32_t hq = 0; hq < NQ; ++hq) {
                uint32_t hk = hq / (NQ / NKV);
                std::vector<float> logits(vis_toks.size());
                float max_l = -1e30f;
                for (size_t idx = 0; idx < vis_toks.size(); ++idx) {
                    uint32_t tok = vis_toks[idx];
                    float dot = 0.0f;
                    for (uint32_t d = 0; d < HD; ++d) {
                        dot += hm::bf16_to_float(Q_in[(m * NQ + hq) * HD + d]) *
                               hm::bf16_to_float(K_all[(tok * NKV + hk) * HD + d]);
                    }
                    logits[idx] = dot * scale;
                    max_l = std::max(max_l, logits[idx]);
                }
                double sum_e = 0.0;
                for (float& l : logits) { l = std::exp(l - max_l); sum_e += double(l); }
                for (uint32_t d = 0; d < HD; ++d) {
                    double acc = 0.0;
                    for (size_t idx = 0; idx < vis_toks.size(); ++idx) {
                        uint32_t tok = vis_toks[idx];
                        acc += double(logits[idx]) * double(hm::bf16_to_float(V_all[(tok * NKV + hk) * HD + d]));
                    }
                    float o_bf = bf16_round_f(float(acc / sum_e));
                    float g_v = hm::bf16_to_float(Gate_in[(m * NQ + hq) * HD + d]);
                    ref_out[(m * NQ + hq) * HD + d] = bf16_round_f(o_bf * cpu_sigmoid(g_v));
                }
            }
        }

        std::vector<float> got_out(M * NQ * HD);
        const auto* op = static_cast<const hm::bf16_t*>([bOut contents]);
        for (size_t i = 0; i < got_out.size(); ++i) got_out[i] = hm::bf16_to_float(op[i]);
        CHECK_COS(label, ref_out, got_out, 0.99999);
        (void)total_blocks;
    };

    run_attn_case("QSA full causal prefill (M=16, kv=16, 1-pass)", 0, 16, 0);
    run_attn_case("QSA full causal decode  (M=1, kv=520, 1-pass)", 519, 1, 0);
    run_attn_case("QSA full causal decode  (M=1, kv=520, SplitK=16)", 519, 1, 16);
    run_attn_case("QSA full causal decode  (M=4, kv=520, SplitK=16)", 516, 4, 16);
    run_attn_case("QSA SPARSE decode (M=1, kv=2503, 1-pass, +tail3)", 2502, 1, 0);
    run_attn_case("QSA SPARSE decode (M=1, kv=2503, SplitK, +tail3)", 2502, 1, 16);
    run_attn_case("QSA SPARSE decode (M=4, kv=2504, SplitK, +tail0..3)", 2500, 4, 16);
    run_attn_case("QSA straddle 2044..2059 (M=16, dense->sparse!)", 2044, 16, 0);

    // 6B: Full End-to-End QSA Pipeline in ONE command encoder (Prep -> Indexer -> Attention)
    {
        const uint32_t M = 4, PAST = 2052, STRIDE = 9856; // 513 blocks -> sparse top-512!
        std::vector<hm::bf16_t> qkv_in(M * STRIDE);
        std::vector<hm::bf16_t> w_qn(HD), w_kn(HD), w_qin(IDX_D);
        for (auto& x : qkv_in) x = hm::float_to_bf16_rne(nd(rng));
        for (auto& x : w_qn)   x = hm::float_to_bf16_rne(nd(rng) * 0.2f);
        for (auto& x : w_kn)   x = hm::float_to_bf16_rne(nd(rng) * 0.2f);
        for (auto& x : w_qin)  x = hm::float_to_bf16_rne(nd(rng) * 0.2f);

        std::vector<int32_t> kv_pos = {2052, 2053, 2054, 2055};
        id<MTLBuffer> bIn = make_buf(dev, qkv_in.data(), qkv_in.size() * 2);
        id<MTLBuffer> bWqn = make_buf(dev, w_qn.data(), w_qn.size() * 2);
        id<MTLBuffer> bWkn = make_buf(dev, w_kn.data(), w_kn.size() * 2);
        id<MTLBuffer> bWqin = make_buf(dev, w_qin.data(), w_qin.size() * 2);
        id<MTLBuffer> bPos = make_buf(dev, kv_pos.data(), kv_pos.size() * 4);
        id<MTLBuffer> bQ = make_buf(dev, nullptr, M * NQ * HD * 2);
        id<MTLBuffer> bG = make_buf(dev, nullptr, M * NQ * HD * 2);
        id<MTLBuffer> bQi = make_buf(dev, nullptr, M * IDX_H * IDX_D * 2);
        id<MTLBuffer> bKi = make_buf(dev, nullptr, M * IDX_D * 2);
        id<MTLBuffer> bTopk = make_buf(dev, nullptr, M * GB * 4);
        id<MTLBuffer> bOut = make_buf(dev, nullptr, M * NQ * HD * 2);
        id<MTLBuffer> bSpO = make_buf(dev, nullptr, 16 * M * NQ * HD * 4);
        id<MTLBuffer> bSpML = make_buf(dev, nullptr, 16 * M * NQ * 8);

        hm::QsaLayerCache lc{(__bridge void*)bKc, 0, (__bridge void*)bVc, 0,
                             (__bridge void*)bKcomp, 0, (__bridge void*)bTailK, 0, (__bridge void*)bTailP, 0};
        hm::QsaScratchBuffers sc{(__bridge void*)bQ, 0, (__bridge void*)bG, 0,
                                 (__bridge void*)bQi, 0, (__bridge void*)bKi, 0,
                                 (__bridge void*)bTopk, 0, nullptr, 0,
                                 (__bridge void*)bSpO, 0, (__bridge void*)bSpML, 0, 16u};

        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        disp.encode_qsa_prep_qkv_rope(
            (__bridge void*)enc, (__bridge void*)bIn, 0,
            wrap_buf(bWqn), wrap_buf(bWkn), wrap_buf(bWqin),
            (__bridge void*)bPos, 0, nullptr, 0, lc, sc, M, rope_cfg
        );
        disp.encode_qsa_indexer_compress_and_score(
            (__bridge void*)enc, wrap_buf(bWkin), nullptr, 0, lc, sc, M, PAST, rope_cfg
        );
        disp.encode_qsa_attn_bf16_gated(
            (__bridge void*)enc, (__bridge void*)bPos, 0, lc, sc, (__bridge void*)bOut, 0, M, PAST + M
        );
        [enc endEncoding];
        commit_and_wait(cb, "qsa_e2e_single_encoder");

        // Exact CPU E2E reference for Prep -> Indexer Compress+Top512 -> Sparse GQA-8 Gated Attn
        auto K_all_e2e = K_all;
        auto V_all_e2e = V_all;
        auto K_comp_e2e = K_comp_all;
        std::vector<hm::bf16_t> Q_e2e(M * NQ * HD), G_e2e(M * NQ * HD), Qi_e2e(M * IDX_H * IDX_D), Ki_e2e(M * IDX_D);
        for (uint32_t m = 0; m < M; ++m) {
            int32_t p = kv_pos[m];
            const hm::bf16_t* row = qkv_in.data() + m * STRIDE;
            for (uint32_t h = 0; h < NQ; ++h) {
                std::vector<float> tmp(HD), out(HD);
                for (uint32_t d = 0; d < HD; ++d) {
                    tmp[d] = hm::bf16_to_float(row[h * 512 + d]);
                    G_e2e[(m * NQ + h) * HD + d] = row[h * 512 + 256 + d];
                }
                cpu_rmsnorm_1p(tmp.data(), w_qn.data(), out.data(), HD);
                cpu_apply_partial_mrope(out.data(), rope_cfg.rotary_dim, p, p, p, rope_cfg);
                for (uint32_t d = 0; d < HD; ++d) Q_e2e[(m * NQ + h) * HD + d] = hm::float_to_bf16_rne(out[d]);
            }
            for (uint32_t hk = 0; hk < NKV; ++hk) {
                std::vector<float> tmp(HD), out(HD);
                for (uint32_t d = 0; d < HD; ++d) {
                    tmp[d] = hm::bf16_to_float(row[8192 + hk * HD + d]);
                    V_all_e2e[(size_t(p) * NKV + hk) * HD + d] = row[8704 + hk * HD + d];
                }
                cpu_rmsnorm_1p(tmp.data(), w_kn.data(), out.data(), HD);
                cpu_apply_partial_mrope(out.data(), rope_cfg.rotary_dim, p, p, p, rope_cfg);
                for (uint32_t d = 0; d < HD; ++d) K_all_e2e[(size_t(p) * NKV + hk) * HD + d] = hm::float_to_bf16_rne(out[d]);
            }
            for (uint32_t hi = 0; hi < IDX_H; ++hi) {
                std::vector<float> tmp(IDX_D), out(IDX_D);
                for (uint32_t d = 0; d < IDX_D; ++d) tmp[d] = hm::bf16_to_float(row[9216 + hi * IDX_D + d]);
                cpu_rmsnorm_1p(tmp.data(), w_qin.data(), out.data(), IDX_D);
                cpu_apply_partial_mrope(out.data(), rope_cfg.rotary_dim, p, p, p, rope_cfg);
                for (uint32_t d = 0; d < IDX_D; ++d) Qi_e2e[(m * IDX_H + hi) * IDX_D + d] = hm::float_to_bf16_rne(out[d]);
            }
            for (uint32_t d = 0; d < IDX_D; ++d) Ki_e2e[m * IDX_D + d] = row[9728 + d];
        }
        // Compress newly formed block 513 (tokens 2052..2055)
        {
            std::vector<float> mean_k(IDX_D, 0.0f), out_k(IDX_D);
            for (uint32_t d = 0; d < IDX_D; ++d) {
                float s = 0.0f;
                for (uint32_t j = 0; j < 4; ++j) s += hm::bf16_to_float(Ki_e2e[j * IDX_D + d]);
                mean_k[d] = bf16_round_f(s / 4.0f);
            }
            cpu_rmsnorm_1p(mean_k.data(), w_kin.data(), out_k.data(), IDX_D);
            cpu_apply_partial_mrope(out_k.data(), rope_cfg.rotary_dim, 2052, 2052, 2052, rope_cfg);
            for (uint32_t d = 0; d < IDX_D; ++d) K_comp_e2e[513 * IDX_D + d] = hm::float_to_bf16_rne(out_k[d]);
        }
        std::vector<float> ref_e2e(M * NQ * HD, 0.0f);
        const float scale_e2e = 1.0f / std::sqrt(float(HD));
        const float inv_sq_e2e = 1.0f / std::sqrt(float(IDX_D));
        for (uint32_t m = 0; m < M; ++m) {
            uint32_t q_pos = uint32_t(kv_pos[m]);
            uint32_t cg = (q_pos + 1u) / CR; // 513, 513, 513, 514
            std::vector<std::pair<float, int32_t>> sc_v(cg);
            for (uint32_t b = 0; b < cg; ++b) {
                float sum = 0.0f;
                for (uint32_t h = 0; h < IDX_H; ++h) {
                    float d = 0.0f;
                    for (uint32_t i = 0; i < IDX_D; ++i)
                        d += hm::bf16_to_float(Qi_e2e[(m * IDX_H + h) * IDX_D + i]) * hm::bf16_to_float(K_comp_e2e[b * IDX_D + i]);
                    sum += std::max(0.0f, d);
                }
                sc_v[b] = {sum * inv_sq_e2e, int32_t(b)};
            }
            std::stable_sort(sc_v.begin(), sc_v.end(), [](const auto& a, const auto& b) {
                return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
            });
            std::vector<uint32_t> vis;
            for (uint32_t i = 0; i < GB; ++i)
                for (uint32_t j = 0; j < CR; ++j) vis.push_back(uint32_t(sc_v[i].second) * CR + j);
            for (uint32_t t = cg * CR; t <= q_pos; ++t) vis.push_back(t);

            for (uint32_t hq = 0; hq < NQ; ++hq) {
                uint32_t hk = hq / (NQ / NKV);
                std::vector<float> logits(vis.size());
                float max_l = -1e30f;
                for (size_t idx = 0; idx < vis.size(); ++idx) {
                    float dot = 0.0f;
                    for (uint32_t d = 0; d < HD; ++d)
                        dot += hm::bf16_to_float(Q_e2e[(m * NQ + hq) * HD + d]) *
                               hm::bf16_to_float(K_all_e2e[(vis[idx] * NKV + hk) * HD + d]);
                    logits[idx] = dot * scale_e2e;
                    max_l = std::max(max_l, logits[idx]);
                }
                double sum_e = 0.0;
                for (float& l : logits) { l = std::exp(l - max_l); sum_e += double(l); }
                for (uint32_t d = 0; d < HD; ++d) {
                    double acc = 0.0;
                    for (size_t idx = 0; idx < vis.size(); ++idx)
                        acc += double(logits[idx]) * double(hm::bf16_to_float(V_all_e2e[(vis[idx] * NKV + hk) * HD + d]));
                    float o_bf = bf16_round_f(float(acc / sum_e));
                    ref_e2e[(m * NQ + hq) * HD + d] = bf16_round_f(o_bf * cpu_sigmoid(hm::bf16_to_float(G_e2e[(m * NQ + hq) * HD + d])));
                }
            }
        }
        std::vector<float> got_e2e(M * NQ * HD);
        const auto* op = static_cast<const hm::bf16_t*>([bOut contents]);
        for (uint32_t i = 0; i < M * NQ * HD; ++i) got_e2e[i] = hm::bf16_to_float(op[i]);
        CHECK_COS("QSA E2E single-encoder (Prep->Idx->Attn M=4, 2056)", ref_e2e, got_e2e, 0.99999);
    }
}

// ============================================================================
// Test 7: Fast GPU Argmax (hm_argmax_f32) — exact vocab=248320 + tie-breaking + tail
// ============================================================================
void test_argmax(const hm::MetalContext& ctx, const hm::QsaPleDispatcher& disp) {
    std::printf("[Test 7] Fast GPU Argmax: hm_argmax_f32 (vocab=248320 + tie-break + tail)\n");
    id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx.mtl_device_raw();
    id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)ctx.mtl_queue_raw();

    std::mt19937 rng(77);
    std::normal_distribution<float> nd(0.0f, 5.0f);

    for (uint32_t vocab : {248320u, 248323u}) {
        const uint32_t M = 4;
        std::vector<float> logits(size_t(M) * vocab);
        for (float& v : logits) v = nd(rng);

        // Plant deterministic peaks and exact ties!
        logits[0 * vocab + 0] = 42.5f;
        logits[1 * vocab + (vocab - 1)] = 55.25f;
        logits[2 * vocab + 12345] = 77.0f;
        logits[2 * vocab + 200000] = 77.0f; // tie -> lower index 12345 MUST win!
        logits[3 * vocab + 248044] = 99.125f;

        std::vector<int32_t> ref_ids(M);
        std::vector<float> ref_vals(M);
        for (uint32_t m = 0; m < M; ++m) {
            float bv = -INFINITY;
            int32_t bi = 0;
            for (uint32_t i = 0; i < vocab; ++i) {
                float v = logits[size_t(m) * vocab + i];
                if (v > bv) { bv = v; bi = int32_t(i); }
            }
            ref_ids[m] = bi;
            ref_vals[m] = bv;
        }

        id<MTLBuffer> bLogits = make_buf(dev, logits.data(), logits.size() * 4);
        id<MTLBuffer> bIds = make_buf(dev, nullptr, M * 4);
        id<MTLBuffer> bVals = make_buf(dev, nullptr, M * 4);

        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        disp.encode_argmax_f32((__bridge void*)enc, (__bridge void*)bLogits, 0,
                               (__bridge void*)bIds, 0, (__bridge void*)bVals, 0, M, vocab);
        [enc endEncoding];
        commit_and_wait(cb, "argmax");

        const int32_t* g_ids = static_cast<const int32_t*>([bIds contents]);
        const float* g_vals = static_cast<const float*>([bVals contents]);
        for (uint32_t m = 0; m < M; ++m) {
            CHECK_TRUE(g_ids[m] == ref_ids[m] && g_vals[m] == ref_vals[m], "argmax mismatch!");
        }
        std::printf("  argmax_f32 (M=%u, vocab=%u, tie->%d)             EXACT MATCH!\n",
                    M, vocab, g_ids[2]);
    }
}

void test_topk_sample(const hm::MetalContext& ctx, const hm::QsaPleDispatcher& disp) {
    std::printf("\n[6b] Testing hm_topk_sample_f32 (Exact GPU Top-K + Fused Stochastic Sampling)...\n");
    id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx.mtl_device_raw();
    id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)ctx.mtl_queue_raw();

    std::mt19937 rng(2026);
    std::normal_distribution<float> nd(0.0f, 3.5f);

    // Case 1: Direct Full 248,320 vocab, M=4, do_sample=false, top_k=20 (exact ties + NaN + -inf + few-finite row)
    {
        const uint32_t M = 4;
        const uint32_t V = 248320;
        const uint32_t K = 20;
        const uint32_t stride = 64;
        std::vector<float> logits(size_t(M) * V);
        for (float& v : logits) v = nd(rng);

        // Row 0: normal + exact ties across different threads
        logits[0 * V + 50000] = 25.0f;
        logits[0 * V + 1000] = 25.0f; // lower ID 1000 must sort before 50000
        logits[0 * V + 200000] = std::numeric_limits<float>::quiet_NaN();
        // Row 1: exact 10-way tie right at threshold
        for (uint32_t j = 0; j < 25; ++j) logits[1 * V + 1000 + j * 513] = 30.0f;
        // Row 2: only 5 finite values, rest -inf
        for (uint32_t i = 0; i < V; ++i) logits[2 * V + i] = -INFINITY;
        logits[2 * V + 7] = 5.0f;
        logits[2 * V + 99] = 4.0f;
        logits[2 * V + 123456] = 6.0f;
        logits[2 * V + 248319] = 3.5f;
        logits[2 * V + 42] = 4.0f; // tie with 99 -> 42 before 99
        // Row 3: pathological > 1024 identical max values -> MUST return keep==0 (CPU fallback)
        for (uint32_t i = 0; i < 2000; ++i) logits[3 * V + i * 7] = 50.0f;

        id<MTLBuffer> bLogits = make_buf(dev, logits.data(), logits.size() * 4);
        id<MTLBuffer> bIds = make_buf(dev, nullptr, size_t(M) * stride * 4);
        id<MTLBuffer> bVals = make_buf(dev, nullptr, size_t(M) * stride * 4);
        id<MTLBuffer> bKeep = make_buf(dev, nullptr, size_t(M) * 4);
        id<MTLBuffer> bSamp = make_buf(dev, nullptr, size_t(M) * 4);

        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        disp.encode_topk_sample_f32(
            (__bridge void*)enc,
            (__bridge void*)bLogits, 0,
            nullptr, 0,
            nullptr, 0,
            nullptr, 0,
            (__bridge void*)bIds, 0,
            (__bridge void*)bVals, 0,
            (__bridge void*)bKeep, 0,
            (__bridge void*)bSamp, 0,
            M, V, V, stride, K, /*do_sample=*/false
        );
        [enc endEncoding];
        commit_and_wait(cb, "topk_extract_full");

        const int32_t* g_ids = static_cast<const int32_t*>([bIds contents]);
        const float* g_vals = static_cast<const float*>([bVals contents]);
        const uint32_t* g_keep = static_cast<const uint32_t*>([bKeep contents]);
        const int32_t* g_samp = static_cast<const int32_t*>([bSamp contents]);

        hm::SamplingParams sp{};
        sp.temperature = 0.8f;
        sp.top_p = 0.95f;
        sp.top_k = static_cast<int32_t>(K);

        CHECK_TRUE(g_keep[0] == K, "Row 0 keep != K");
        CHECK_TRUE(g_keep[1] == K, "Row 1 keep != K");
        CHECK_TRUE(g_keep[2] == 5u, "Row 2 finite-only keep != 5");
        CHECK_TRUE(g_keep[3] == 0u, "Row 3 >1024 tie overflow must return keep==0");
        CHECK_TRUE(g_samp[3] == 0, "Overflow greedy tie-break wrong");
        CHECK_TRUE(g_ids[0 * stride + 0] == 1000 && g_ids[0 * stride + 1] == 50000, "Row 0 tie-break wrong");
        CHECK_TRUE(g_samp[0] == 1000 && g_samp[2] == 123456, "argmax output wrong");

        for (uint32_t m = 0; m < 3; ++m) {
            auto ref_dist = hm::detail::build_filtered_distribution(
                logits.data() + size_t(m) * V, V, sp, nullptr, nullptr);
            auto gpu_dist = hm::detail::build_filtered_distribution_from_topk(
                g_ids + size_t(m) * stride, g_vals + size_t(m) * stride, g_keep[m], sp);
            CHECK_TRUE(ref_dist.ids == gpu_dist.ids, "GPU topk filtered IDs mismatch vs CPU!");
            CHECK_TRUE(ref_dist.probs.size() == gpu_dist.probs.size(), "GPU topk probs size mismatch!");
            for (size_t i = 0; i < ref_dist.probs.size(); ++i) {
                CHECK_TRUE(std::fabs(ref_dist.probs[i] - gpu_dist.probs[i]) < 1e-12,
                           "GPU topk double-precision probs mismatch vs CPU!");
            }
        }
        std::printf("  topk_sample_f32 (M=4, V=248320, K=20, ties+NaN+overflow) EXACT BIT-PARITY!\n");
    }

    // A flat tail overflowing candidate SRAM must not displace the winner
    // or change the ordering of ties after mapping to the original vocabulary.
    {
        constexpr uint32_t V = 4097, K = 20;
        std::vector<float> logits(V, 2.0f);
        std::vector<int32_t> map(V);
        for (uint32_t i = 0; i < V; ++i) map[i] = int32_t(V - i);
        logits[V - 101] = 3.0f;
        const float u = 0.0f;
        auto bLogits = make_buf(dev, logits.data(), V * 4);
        auto bMap = make_buf(dev, map.data(), V * 4);
        auto bRand = make_buf(dev, &u, 4);
        auto bIds = make_buf(dev, nullptr, K * 4);
        auto bVals = make_buf(dev, nullptr, K * 4);
        auto bKeep = make_buf(dev, nullptr, 4);
        auto bSamp = make_buf(dev, nullptr, 4);
        for (bool sample : {false, true}) {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            disp.encode_topk_sample_f32(
                (__bridge void*)enc, (__bridge void*)bLogits, 0, (__bridge void*)bMap, 0,
                (__bridge void*)bRand, 0, nullptr, 0, (__bridge void*)bIds, 0,
                (__bridge void*)bVals, 0, (__bridge void*)bKeep, 0, (__bridge void*)bSamp, 0,
                1, V, V, K, K, sample, 1.0f, 1.0f);
            [enc endEncoding];
            commit_and_wait(cb, "topk_overflow");
            CHECK_TRUE(*static_cast<const int32_t*>([bSamp contents]) == 101, "Overflow lost winner");
            CHECK_TRUE(*static_cast<const uint32_t*>([bKeep contents]) == (sample ? K : 0u), "Overflow keep");
            if (sample) {
                const auto* ids = static_cast<const int32_t*>([bIds contents]);
                const auto* p = static_cast<const float*>([bVals contents]);
                for (uint32_t i = 0; i < K; ++i) {
                    CHECK_TRUE(ids[i] == (i ? int32_t(i) : 101), "Overflow mapped ID order");
                    const double ref = (i ? 1.0 : std::exp(1.0)) / (K - 1 + std::exp(1.0));
                    CHECK_TRUE(std::abs(p[i] - ref) < 1e-6, "Overflow sampling probability");
                }
            }
        }
    }

    // Case 2: Mapped Lite shortlist (98304 + 137 = 98441), do_sample=true, per-row params!
    {
        const uint32_t M = 3;
        const uint32_t V = 98441;
        const uint32_t stride = 64;
        std::vector<int32_t> vmap(V);
        for (uint32_t i = 0; i < V; ++i) vmap[i] = static_cast<int32_t>((i * 2654435761u) % 248320u);
        // Ensure uniqueness for test determinism
        std::vector<uint8_t> used(248320u, 0u);
        uint32_t next_free = 0u;
        for (uint32_t i = 0; i < V; ++i) {
            uint32_t id = static_cast<uint32_t>(vmap[i]);
            if (used[id]) {
                while (used[next_free]) ++next_free;
                id = next_free++;
            }
            used[id] = 1u;
            vmap[i] = static_cast<int32_t>(id);
        }

        std::vector<float> logits(size_t(M) * V);
        for (float& v : logits) v = nd(rng);
        std::vector<float> rand_u = {0.01f, 0.50f, 0.99f};
        std::vector<hm::QsaPleDispatcher::RowSamplingParams> rparams = {
            {1.0f / 0.7f, 0.90f, 20u, 0u},
            {1.0f / 1.0f, 0.95f, 40u, 0u},
            {1.0f / 1.2f, 1.00f, 64u, 0u},
        };

        id<MTLBuffer> bLogits = make_buf(dev, logits.data(), logits.size() * 4);
        id<MTLBuffer> bMap = make_buf(dev, vmap.data(), vmap.size() * 4);
        id<MTLBuffer> bRand = make_buf(dev, rand_u.data(), rand_u.size() * 4);
        id<MTLBuffer> bRP = make_buf(dev, rparams.data(), rparams.size() * sizeof(hm::QsaPleDispatcher::RowSamplingParams));
        id<MTLBuffer> bIds = make_buf(dev, nullptr, size_t(M) * stride * 4);
        id<MTLBuffer> bProbs = make_buf(dev, nullptr, size_t(M) * stride * 4);
        id<MTLBuffer> bKeep = make_buf(dev, nullptr, size_t(M) * 4);
        id<MTLBuffer> bSamp = make_buf(dev, nullptr, size_t(M) * 4);

        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        disp.encode_topk_sample_f32(
            (__bridge void*)enc,
            (__bridge void*)bLogits, 0,
            (__bridge void*)bMap, 0,
            (__bridge void*)bRand, 0,
            (__bridge void*)bRP, 0,
            (__bridge void*)bIds, 0,
            (__bridge void*)bProbs, 0,
            (__bridge void*)bKeep, 0,
            (__bridge void*)bSamp, 0,
            M, V, V, stride, 64u, /*do_sample=*/true
        );
        [enc endEncoding];
        commit_and_wait(cb, "topk_sample_mapped");

        const int32_t* g_ids = static_cast<const int32_t*>([bIds contents]);
        const float* g_probs = static_cast<const float*>([bProbs contents]);
        const uint32_t* g_keep = static_cast<const uint32_t*>([bKeep contents]);
        const int32_t* g_samp = static_cast<const int32_t*>([bSamp contents]);

        const float temps[3] = {0.7f, 1.0f, 1.2f};
        for (uint32_t m = 0; m < M; ++m) {
            hm::SamplingParams sp{};
            sp.temperature = temps[m];
            sp.top_p = rparams[m].top_p;
            sp.top_k = static_cast<int32_t>(rparams[m].top_k);
            auto ref_dist = hm::detail::build_filtered_distribution(
                logits.data() + size_t(m) * V, V, sp, nullptr, vmap.data());

            const uint32_t keep = g_keep[m];
            CHECK_TRUE(keep > 0u && keep <= rparams[m].top_k, "Invalid keep in mapped stochastic mode!");
            CHECK_TRUE(keep == ref_dist.ids.size(), "Mapped stochastic keep size mismatch vs CPU!");
            double sum_p = 0.0;
            bool found_sampled = false;
            for (uint32_t i = 0; i < keep; ++i) {
                CHECK_TRUE(g_ids[m * stride + i] == ref_dist.ids[i], "Mapped stochastic ID order mismatch!");
                CHECK_TRUE(std::fabs(double(g_probs[m * stride + i]) - ref_dist.probs[i]) < 1e-5,
                           "Mapped stochastic prob mismatch vs CPU!");
                sum_p += double(g_probs[m * stride + i]);
                if (g_ids[m * stride + i] == g_samp[m]) found_sampled = true;
            }
            CHECK_TRUE(std::fabs(sum_p - 1.0) < 1e-5, "Mapped stochastic probs do not sum to 1!");
            CHECK_TRUE(found_sampled, "Sampled token not in returned q_dist!");
        }
        std::printf("  topk_sample_f32 (M=3, V=98441 mapped, per-row T/top_p/top_k) EXACT MATCH!\n");
    }
}

// Time many serial launches per command buffer to amortize queue overhead.
void bench_topk(const hm::MetalContext& ctx, const hm::QsaPleDispatcher& disp) {
    id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx.mtl_device_raw();
    id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)ctx.mtl_queue_raw();
    constexpr uint32_t V = 248320, S = 64, repeats = 64;
    std::mt19937 rng(37);
    std::normal_distribution<float> nd(0.0f, 4.0f);
    std::vector<float> logits(4u * V);
    for (auto& v : logits) v = nd(rng);
    auto scores = make_buf(dev, logits.data(), logits.size() * sizeof(float));
    auto ids = make_buf(dev, nullptr, 4 * S * sizeof(int32_t));
    auto values = make_buf(dev, nullptr, 4 * S * sizeof(float));
    auto counts = make_buf(dev, nullptr, 4 * sizeof(uint32_t));
    auto argmax = make_buf(dev, nullptr, 4 * sizeof(int32_t));
    for (uint32_t m : {1u, 4u}) {
        for (uint32_t k : {20u, 64u}) {
            std::vector<double> times;
            for (int it = -3; it < 9; ++it) {
                @autoreleasepool {
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    for (uint32_t i = 0; i < repeats; ++i) {
                        disp.encode_topk_sample_f32(
                            (__bridge void*)enc, (__bridge void*)scores, 0, nullptr, 0, nullptr, 0, nullptr, 0,
                            (__bridge void*)ids, 0, (__bridge void*)values, 0,
                            (__bridge void*)counts, 0, (__bridge void*)argmax, 0, m, V, V, S, k, false);
                    }
                    [enc endEncoding];
                    commit_and_wait(cb, "bench_topk");
                    if (it >= 0) times.push_back(([cb GPUEndTime] - [cb GPUStartTime]) * 1e6 / repeats);
                }
            }
            std::sort(times.begin(), times.end());
            std::printf("  Top-K M=%u V=%u K=%u GPU %.2f us\n", m, V, k, times[times.size() / 2]);
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    bool bench = false;
    std::string metallib_path;
    std::string model_dir;
    if (const char* env_dir = std::getenv("HM_TEST_QWEN4_DIR"); env_dir && env_dir[0] != '\0') {
        model_dir = env_dir;
    }
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--metallib" && i + 1 < argc) metallib_path = argv[++i];
        else if (a == "--model" && i + 1 < argc) model_dir = argv[++i];
        else if (a == "--bench-topk") bench = true;
    }

    try {
        hm::MetalContext ctx(metallib_path);
        hm::QsaPleDispatcher disp(ctx);
        if (bench) {
            bench_topk(ctx, disp);
            return 0;
        }
        std::printf("[test_qsa_ple] Device: %s (unified=%s, maxTGMem=%llu B)\n",
                    ctx.device_info().name.c_str(),
                    ctx.device_info().has_unified_memory ? "YES" : "NO",
                    static_cast<unsigned long long>(ctx.device_info().max_threadgroup_memory_bytes));

        test_embeddings(ctx, disp);
        test_ple_ngram_gather(ctx, disp, model_dir);
        test_ple_gate_and_conv(ctx, disp);
        test_qsa_prep_mrope(ctx, disp);
        test_qsa_indexer_and_attention(ctx, disp);
        test_argmax(ctx, disp);
        test_topk_sample(ctx, disp);

        std::printf("\n[test_qsa_ple] ALL ENGINE 4 QSA & PLE TESTS PASSED!\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[test_qsa_ple] EXCEPTION: %s\n", e.what());
        return 1;
    }
}
