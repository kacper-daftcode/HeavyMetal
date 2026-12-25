#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "hm/bailing_engine.hpp"
#include "hm/bailing_kernels.hpp"
#include "hm/bailing_server_backend.hpp"
#include "hm/loader.hpp"
#include "hm/metal_context.hpp"
#include "hm/mtp3.hpp"
#include "hm/ngram_drafter.hpp"
#include "hm/quant_spec.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

inline float bf16_to_f(uint16_t b) { return hm::bf16_to_float(hm::bf16_t(b)); }
inline uint16_t f_to_bf16(float f) { return hm::float_to_bf16_rne(f).bits; }
inline float fp16_to_f(uint16_t h) { return hm::fp16_to_float(h); }
inline float sigmoid_f(float x) { return 1.0f / (1.0f + std::exp(-x)); }

double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += double(a[i]) * double(b[i]);
        na += double(a[i]) * double(a[i]);
        nb += double(b[i]) * double(b[i]);
    }
    if (na == 0.0 || nb == 0.0) return 0.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    double md = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        md = std::max(md, std::abs(double(a[i]) - double(b[i])));
    }
    return md;
}

#define CHECK(cond)                                                                              \
    do {                                                                                         \
        if (!(cond)) {                                                                           \
            std::fprintf(stderr, "CHECK FAILED (%s:%d): %s\n", __FILE__, __LINE__, #cond);       \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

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

void dequant_row_affine4(
    const hm::LoadedTensor& w,
    size_t row,
    std::vector<float>& out
) {
    const size_t K = w.entry->shape.back();
    const size_t n_grp = K / 64;
    out.resize(K);
    const uint8_t* q_row = w.data_cpu + row * (K / 2);
    const hm::AffineScaleBias* sb_row = w.sb_cpu + row * n_grp;
    for (size_t g = 0; g < n_grp; ++g) {
        hm::dequantize_affine4_group_f32(q_row + g * 32, sb_row[g], out.data() + g * 64);
    }
}

void test_affine4_scratch_capacity(
    const hm::BailingKernelDispatcher& kd, id<MTLDevice> dev, id<MTLCommandQueue> queue
) {
    // At M=48 the dispatcher may dequantize the whole matrix. A nonzero
    // offset makes the same buffer too small, as with the real LM head.
    constexpr uint32_t M = 48, N = 128, K = 128;
    constexpr size_t packed_bytes = N * K / 2;
    constexpr size_t scratch_bytes = N * K * sizeof(uint16_t);
    __attribute__((objc_precise_lifetime)) id<MTLBuffer> weights =
        make_buf(dev, packed_bytes + N * (K / 64) * sizeof(hm::AffineScaleBias));
    auto x = make_buf(dev, M * K * sizeof(uint16_t));
    auto y = make_buf(dev, M * N * sizeof(float));
    auto scratch = make_buf(dev, scratch_bytes);
    auto* q = static_cast<uint8_t*>(weights.contents);
    auto* sb = reinterpret_cast<hm::AffineScaleBias*>(q + packed_bytes);
    auto* xp = static_cast<uint16_t*>(x.contents);
    for (size_t i = 0; i < packed_bytes; ++i) q[i] = uint8_t(i * 13 + i / 37);
    for (size_t i = 0; i < N * (K / 64); ++i) {
        sb[i] = {hm::float_to_bf16_rne(0.5f), hm::float_to_bf16_rne(-4.0f)};
    }
    for (size_t i = 0; i < M * K; ++i) xp[i] = f_to_bf16(float(i % 7) - 3.0f);

    hm::HmqTensorEntry entry;
    entry.dtype = hm::DType::AFFINE4_G64;
    entry.shape = {N, K};
    hm::LoadedTensor w{&entry, q, sb, (__bridge void*)weights, 0, packed_bytes};
    for (uint64_t offset : {0u, 256u}) {
        std::memset(scratch.contents, 0xa5, scratch_bytes);
        std::memset(y.contents, 0xff, y.length);
        run_cb(queue, ^(id<MTLComputeCommandEncoder> enc) {
            kd.encode_affine4_lora_linear(
                (__bridge void*)enc, (__bridge void*)x, 0, w, nullptr,
                nullptr, 0, (__bridge void*)scratch, offset,
                nullptr, 0, (__bridge void*)y, 0, M, true);
        });
        if (offset != 0) {
            const auto* bytes = static_cast<const uint8_t*>(scratch.contents);
            CHECK(std::all_of(bytes, bytes + scratch_bytes, [](uint8_t b) { return b == 0xa5; }));
        }
        std::vector<float> row;
        const auto* yp = static_cast<const float*>(y.contents);
        for (uint32_t n = 0; n < N; ++n) {
            dequant_row_affine4(w, n, row);
            for (uint32_t m = 0; m < M; ++m) {
                float ref = 0.0f;
                for (uint32_t k = 0; k < K; ++k) ref += bf16_to_f(xp[m * K + k]) * row[k];
                CHECK(yp[m * N + n] == ref); // All products and sums are exact half-integers.
            }
        }
    }
    std::printf("[PASS] AFFINE4 full and undersized BF16 scratch\n");
}

void test_generation_page_budget(const std::filesystem::path& model_dir) {
    hm::EngineOptions opts;
    opts.model_dir = model_dir;
    opts.max_seq_len = 256;
    opts.kv_pool_pages = 4;
    opts.enable_prefix_cache = true;
    opts.prefix_cache_cfg.enable_l2 = false;
    hm::BailingEngine engine;
    engine.init(opts);

    hm::SamplingParams params;
    params.max_tokens = 64;
    std::vector<int32_t> prompt(255, 42), generated;
    engine.generate(prompt, params, generated);
    CHECK(generated.size() <= 1);
    CHECK(engine.seq_len() == 255);
    const auto expected = generated;

    // Three cached pages are retained by a prefix hit. Temporarily reserve
    // the fourth and verify that the engine fails before writing any KV.
    auto held = engine.prefix_cache()->allocate_page();
    CHECK(held.has_value());
    bool exhausted = false;
    try {
        engine.generate(prompt, params, generated);
    } catch (const std::runtime_error& e) {
        exhausted = std::strstr(e.what(), "insufficient free KV pages") != nullptr;
    }
    CHECK(exhausted);
    engine.prefix_cache()->free_uncommitted_page(*held);

    params.max_tokens = UINT32_MAX;
    const auto stats = engine.generate(prompt, params, generated);
    CHECK(stats.cached_prefix_tokens == 192);
    CHECK(generated == expected);
    prompt.resize(257, 42);
    bool oversized = false;
    try {
        engine.generate(prompt, params, generated);
    } catch (const std::runtime_error& e) {
        oversized = std::strstr(e.what(), "prompt exceeds max_seq_len") != nullptr;
    }
    CHECK(oversized);
    engine.reset_state();
    engine.set_page_table({3});
    for (const auto& pages : std::vector<std::vector<int32_t>>{{-1}, {4}, {1, 1}}) {
        bool rejected = false;
        try {
            engine.set_page_table(pages);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        CHECK(rejected);
        CHECK(engine.page_table() == std::vector<int32_t>{3});
    }
    bool unmapped = false;
    try {
        engine.forward(prompt.data(), 65);
    } catch (const std::runtime_error& e) {
        unmapped = std::strstr(e.what(), "insufficient mapped KV pages") != nullptr;
    }
    CHECK(unmapped);
    CHECK(engine.seq_len() == 0);
    std::printf("[PASS] Bailing generation page budget and cache exhaustion\n");
}

void test_batch_restore_anchor_validation(const std::filesystem::path& model_dir) {
    hm::ServerEngineConfig cfg{};
    cfg.model_dir = model_dir;
    cfg.max_slots = 1;
    cfg.max_seq_len = 256;
    cfg.prefill_chunk = 256;
    cfg.kv_pool_pages = 4;
    cfg.enable_prefix_cache = false;
    cfg.warmup = false;

    hm::BailingBatchEngine engine;
    engine.init(cfg);
    engine.reset_slot(0);

    std::vector<int32_t> p64(64, 42);
    const std::vector<uint32_t> pages1{0};
    hm::PrefillChunkRequest pr{};
    pr.slot_id = 0;
    pr.past_len = 0;
    pr.tokens = p64;
    pr.kv_page_ids = pages1;
    pr.need_last_logits = true;
    (void)engine.prefill_slot(pr);

    const auto valid_blob = engine.capture_gdn_anchor(0, 64);
    CHECK(valid_blob.size() > 16);

    // Build a distinct sentinel blob with corrupted header or invalid page table;
    // every invalid restore must return false without throwing or mutating slot 0.
    auto bad_ver = valid_blob;
    std::memset(bad_ver.data() + 16, 0x5A, std::min<size_t>(256, bad_ver.size() - 16));
    uint32_t v2 = 2u;
    std::memcpy(bad_ver.data() + 4, &v2, sizeof(v2));
    CHECK(!engine.restore_gdn_anchor(0, 64, pages1, bad_ver));

    auto other_blob = valid_blob;
    std::memset(other_blob.data() + 16, 0xA5, std::min<size_t>(256, other_blob.size() - 16));
    const std::vector<uint32_t> pages2{0, 1};
    // Mismatched seq_len between argument and header.
    CHECK(!engine.restore_gdn_anchor(0, 128, pages2, other_blob));
    // OOB physical page ID.
    const std::vector<uint32_t> oob_pages{4};
    CHECK(!engine.restore_gdn_anchor(0, 64, oob_pages, other_blob));
    // Insufficient page table for declared anchor seq_len (128 tokens with only 1 page).
    uint32_t seq128 = 128u;
    std::memcpy(other_blob.data() + 12, &seq128, sizeof(seq128));
    CHECK(!engine.restore_gdn_anchor(0, 128, pages1, other_blob));
    // Exceeds max_seq_len.
    uint32_t seq320 = 320u;
    std::memcpy(other_blob.data() + 12, &seq320, sizeof(seq320));
    CHECK(!engine.restore_gdn_anchor(0, 320, pages2, other_blob));

    // A bad page after a valid one must be rejected before the table or KDA state changes.
    std::memcpy(other_blob.data() + 12, &seq128, sizeof(seq128));
    const std::vector<uint32_t> second_page_oob{1, 4};
    CHECK(!engine.restore_gdn_anchor(0, 128, second_page_oob, other_blob));
    // Invalid slot and truncated payload.
    CHECK(!engine.restore_gdn_anchor(1, 128, pages2, other_blob));
    auto truncated = valid_blob;
    truncated.pop_back();
    CHECK(!engine.restore_gdn_anchor(0, 64, pages1, truncated));

    // Slot 0 state must remain byte-exact with the original captured anchor.
    CHECK(engine.capture_gdn_anchor(0, 64) == valid_blob);

    // The same modified state is accepted once the page table is valid, so the checks above
    // compared against state that a restore really would have replaced.
    CHECK(engine.restore_gdn_anchor(0, 128, pages2, other_blob));
    CHECK(engine.capture_gdn_anchor(0, 128) == other_blob);
    // Uncached mode: no explicit pages, bounded by the slot's own partition.
    CHECK(engine.restore_gdn_anchor(0, 64, {}, valid_blob));
    CHECK(engine.capture_gdn_anchor(0, 64) == valid_blob);
    std::printf("[PASS] BailingBatchEngine restore_gdn_anchor validation & atomicity\n");
}

} // namespace

int main() {
    @autoreleasepool {
        hm::MetalContext ctx;
        hm::BailingKernelDispatcher kd(ctx);
        id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx.mtl_device_raw();
        id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)ctx.mtl_queue_raw();
        test_affine4_scratch_capacity(kd, dev, queue);

        std::filesystem::path model_dir;
        if (const char* env_hmq = std::getenv("HM_TEST_EDGE0_DIR"); env_hmq && env_hmq[0] != '\0') {
            model_dir = env_hmq;
        }
        if (model_dir.empty() || !std::filesystem::exists(model_dir / "weights.hmq")) {
            std::printf("[SKIP] Edge0-8B-A1B HMQ not found (set HM_TEST_EDGE0_DIR)\n");
            return 0;
        }

        test_generation_page_budget(model_dir);
        test_batch_restore_anchor_validation(model_dir);
        hm::HmqModelLoader loader;
        loader.load(ctx, model_dir, false, false);

        std::mt19937 rng(42);
        std::normal_distribution<float> nd(0.0f, 0.5f);

        // --------------------------------------------------------------------
        // Test 1: Embed + Fused Residual-Add RMSNorm (add_one = false)
        // --------------------------------------------------------------------
        {
            const auto& emb_w = loader.get_tensor("model.word_embeddings.weight");
            const auto& norm_w = loader.get_tensor("model.layers.0.input_layernorm.weight");
            constexpr uint32_t M = 4, H = 1536;
            id<MTLBuffer> tok_buf = make_buf(dev, M * sizeof(int32_t));
            id<MTLBuffer> h_buf = make_buf(dev, M * H * 2);
            id<MTLBuffer> blk_buf = make_buf(dev, M * H * 2);
            id<MTLBuffer> y_buf = make_buf(dev, M * H * 2);

            int32_t toks[4] = {10, 1234, 56789, 156895};
            std::memcpy(tok_buf.contents, toks, sizeof(toks));
            auto* blk_ptr = static_cast<uint16_t*>(blk_buf.contents);
            for (size_t i = 0; i < M * H; ++i) blk_ptr[i] = f_to_bf16(nd(rng));

            run_cb(queue, ^(id<MTLComputeCommandEncoder> enc) {
                kd.encode_embed_affine4((__bridge void*)enc, (__bridge void*)tok_buf, 0, emb_w,
                                        (__bridge void*)h_buf, 0, M);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                kd.encode_residual_add_rmsnorm((__bridge void*)enc, (__bridge void*)h_buf, 0,
                                               (__bridge void*)blk_buf, 0, norm_w,
                                               (__bridge void*)y_buf, 0, M, H, true, 1e-6f);
            });

            const auto* nw = reinterpret_cast<const uint16_t*>(
                static_cast<const uint8_t*>([(__bridge id<MTLBuffer>)norm_w.mtl_buffer_raw contents]) + norm_w.data_offset);
            std::vector<float> ref_y(M * H), got_y(M * H), row_w;
            const auto* y_ptr = static_cast<const uint16_t*>(y_buf.contents);
            for (uint32_t m = 0; m < M; ++m) {
                dequant_row_affine4(emb_w, static_cast<size_t>(toks[m]), row_w);
                double sq = 0.0;
                std::vector<float> h_ref(H);
                for (uint32_t d = 0; d < H; ++d) {
                    float e_bf = bf16_to_f(f_to_bf16(row_w[d]));
                    float b_bf = bf16_to_f(blk_ptr[m * H + d]);
                    float sum_bf = bf16_to_f(f_to_bf16(e_bf + b_bf));
                    h_ref[d] = sum_bf;
                    sq += double(sum_bf) * double(sum_bf);
                }
                float inv = 1.0f / std::sqrt(float(sq / H) + 1e-6f);
                for (uint32_t d = 0; d < H; ++d) {
                    ref_y[m * H + d] = h_ref[d] * inv * bf16_to_f(nw[d]);
                    got_y[m * H + d] = bf16_to_f(y_ptr[m * H + d]);
                }
            }
            double c = cosine_sim(ref_y, got_y);
            std::printf("[Test 1] Embed + Fused ResidualAdd+RMSNorm: cos=%.7f max_diff=%.5f\n",
                        c, max_abs_diff(ref_y, got_y));
            CHECK(c > 0.99999);
        }

        // --------------------------------------------------------------------
        // Test 2: Native AFFINE4_G64 + 6-Slot Fused Recover-LoRA (qkvfgb_proj)
        //         Tests M=1, M=4, M=8 (NR=2 GEMV), M=17 (NAX m16), M=64 (NAX dynamic)!
        // --------------------------------------------------------------------
        {
            const auto& w_qkv = loader.get_tensor("model.layers.0.attention.qkvfgb_proj.weight");
            const auto& lA = loader.get_tensor("model.layers.0.attention.qkvfgb_proj.lora_A");
            const auto& lB = loader.get_tensor("model.layers.0.attention.qkvfgb_proj.lora_B");
            hm::BailingLoraAdapter lora{&lA, &lB, 6u, 2048u, 2.0f};
            constexpr uint32_t N = 10256, K = 1536;

            id<MTLBuffer> w_bf16 = make_buf(dev, size_t(N) * K * 2);
            const auto* a_ptr = reinterpret_cast<const uint16_t*>(
                static_cast<const uint8_t*>([(__bridge id<MTLBuffer>)lA.mtl_buffer_raw contents]) + lA.data_offset);
            const auto* b_ptr = reinterpret_cast<const uint16_t*>(
                static_cast<const uint8_t*>([(__bridge id<MTLBuffer>)lB.mtl_buffer_raw contents]) + lB.data_offset);

            // Spot-check 64 rows across all 6 slots (incl. slot 5 rows 10240..10255!)
            std::vector<uint32_t> check_rows;
            for (uint32_t s = 0; s < 5; ++s) {
                for (uint32_t j = 0; j < 8; ++j) check_rows.push_back(s * 2048 + j * 137);
            }
            for (uint32_t r = 10240; r < 10256; ++r) check_rows.push_back(r);

            for (uint32_t M : {1u, 4u, 8u, 17u, 64u}) {
                id<MTLBuffer> x_buf = make_buf(dev, size_t(M) * K * 2);
                id<MTLBuffer> lh_buf = make_buf(dev, size_t(M) * 96 * 4);
                id<MTLBuffer> y_buf = make_buf(dev, size_t(M) * N * 2);
                auto* xp = static_cast<uint16_t*>(x_buf.contents);
                for (size_t i = 0; i < size_t(M) * K; ++i) xp[i] = f_to_bf16(nd(rng));

                run_cb(queue, ^(id<MTLComputeCommandEncoder> enc) {
                    kd.encode_affine4_lora_linear(
                        (__bridge void*)enc, (__bridge void*)x_buf, 0, w_qkv, &lora,
                        (__bridge void*)lh_buf, 0, (__bridge void*)w_bf16, 0,
                        (__bridge void*)y_buf, 0, nullptr, 0, M, false);
                });

                // CPU reference on check_rows for tokens m = 0 and m = M-1
                std::vector<float> ref, got, row_w;
                const auto* yp = static_cast<const uint16_t*>(y_buf.contents);
                for (uint32_t m : {0u, M - 1u}) {
                    float h_lora[96];
                    for (uint32_t r = 0; r < 96; ++r) {
                        double s = 0.0;
                        for (uint32_t k = 0; k < K; ++k) {
                            s += double(bf16_to_f(xp[m * K + k])) * double(fp16_to_f(a_ptr[r * K + k]));
                        }
                        h_lora[r] = float(s);
                    }
                    for (uint32_t row : check_rows) {
                        dequant_row_affine4(w_qkv, row, row_w);
                        double s = 0.0;
                        for (uint32_t k = 0; k < K; ++k) {
                            s += double(bf16_to_f(xp[m * K + k])) * double(row_w[k]);
                        }
                        uint32_t slot = std::min(row / 2048u, 5u);
                        double ld = 0.0;
                        for (uint32_t r = 0; r < 16; ++r) {
                            ld += double(h_lora[slot * 16 + r]) * double(fp16_to_f(b_ptr[row * 16 + r]));
                        }
                        ref.push_back(float(s + 2.0 * ld));
                        got.push_back(bf16_to_f(yp[size_t(m) * N + row]));
                    }
                }
                double c = cosine_sim(ref, got);
                std::printf("[Test 2] AFFINE4+LoRA6 (M=%2u): cos=%.7f max_diff=%.5f\n",
                            M, c, max_abs_diff(ref, got));
                CHECK(c > 0.9999);
            }
        }

        // --------------------------------------------------------------------
        // Test 3: KDA Conv1d + Recurrent vs BT=16 WY-KDA Prefill + Batched Decode + NormGate
        // --------------------------------------------------------------------
        {
            const auto& conv_w = loader.get_tensor("model.layers.0.attention.qkv_conv1d.weight");
            const auto& a_log = loader.get_tensor("model.layers.0.attention.A_log");
            const auto& dt_bias = loader.get_tensor("model.layers.0.attention.dt_bias");
            const auto& o_norm = loader.get_tensor("model.layers.0.attention.o_norm.weight");

            constexpr uint32_t M = 37; // non-multiple of 16 -> tests full chunks + partial tail!
            id<MTLBuffer> qkvfgb = make_buf(dev, size_t(M) * 10256 * 2);
            id<MTLBuffer> qkv_conv = make_buf(dev, size_t(M) * 6144 * 2);
            id<MTLBuffer> qkv_conv_tiled = make_buf(dev, size_t(M) * 6144 * 2);
            id<MTLBuffer> c_state = make_buf(dev, 6144 * 3 * 2);
            id<MTLBuffer> c_state_in = make_buf(dev, 6144 * 3 * 2);
            id<MTLBuffer> c_state_out = make_buf(dev, 6144 * 3 * 2);
            id<MTLBuffer> s_rec = make_buf(dev, 16 * 128 * 128 * 4);
            id<MTLBuffer> s_wy = make_buf(dev, 16 * 128 * 128 * 4);
            id<MTLBuffer> s_nax = make_buf(dev, 16 * 128 * 128 * 4);
            id<MTLBuffer> o_rec = make_buf(dev, size_t(M) * 2048 * 2);
            id<MTLBuffer> o_wy = make_buf(dev, size_t(M) * 2048 * 2);
            id<MTLBuffer> o_nax = make_buf(dev, size_t(M) * 2048 * 2);
            id<MTLBuffer> o_gated = make_buf(dev, size_t(M) * 2048 * 2);
            id<MTLBuffer> wy_scratch = make_buf(dev, size_t(M) * 24576);

            auto* qp = static_cast<uint16_t*>(qkvfgb.contents);
            for (size_t i = 0; i < size_t(M) * 10256; ++i) qp[i] = f_to_bf16(nd(rng));
            auto* csp = static_cast<uint16_t*>(c_state.contents);
            for (size_t i = 0; i < 6144 * 3; ++i) csp[i] = f_to_bf16(nd(rng) * 0.25f);
            std::memcpy(c_state_in.contents, c_state.contents, 6144 * 3 * 2);
            std::memset(c_state_out.contents, 0, 6144 * 3 * 2);
            // Initialize non-zero initial state S_0 to test continuation parity!
            auto* sp0 = static_cast<float*>(s_rec.contents);
            for (size_t i = 0; i < 16 * 128 * 128; ++i) sp0[i] = nd(rng) * 0.1f;
            std::memcpy(s_wy.contents, s_rec.contents, 16 * 128 * 128 * 4);
            std::memcpy(s_nax.contents, s_rec.contents, 16 * 128 * 128 * 4);

            run_cb(queue, ^(id<MTLComputeCommandEncoder> enc) {
                // Compare 1D in-place conv vs 2D tiled ping-pong conv
                kd.encode_kda_conv1d_silu((__bridge void*)enc, (__bridge void*)qkvfgb, 0, conv_w,
                                          (__bridge void*)c_state, 0, (__bridge void*)qkv_conv, 0, M);
                kd.encode_kda_conv1d_silu((__bridge void*)enc, (__bridge void*)qkvfgb, 0, conv_w,
                                          (__bridge void*)c_state_in, 0, (__bridge void*)qkv_conv_tiled, 0, M,
                                          6144, 10256, (__bridge void*)c_state_out, 0);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                kd.encode_kda_delta((__bridge void*)enc, (__bridge void*)qkv_conv, 0, (__bridge void*)qkvfgb, 0,
                                    a_log, dt_bias, (__bridge void*)s_rec, 0, (__bridge void*)o_rec, 0, M, false);
                kd.encode_kda_delta((__bridge void*)enc, (__bridge void*)qkv_conv, 0, (__bridge void*)qkvfgb, 0,
                                    a_log, dt_bias, (__bridge void*)s_wy, 0, (__bridge void*)o_wy, 0, M, true);
                kd.encode_kda_delta((__bridge void*)enc, (__bridge void*)qkv_conv_tiled, 0, (__bridge void*)qkvfgb, 0,
                                    a_log, dt_bias, (__bridge void*)s_nax, 0, (__bridge void*)o_nax, 0, M, true,
                                    -5.0f, 1e-6f, (__bridge void*)wy_scratch, 0);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                kd.encode_kda_rmsnorm_sigmoid_gate((__bridge void*)enc, (__bridge void*)o_wy, 0,
                                                   (__bridge void*)qkvfgb, 0, o_norm,
                                                   (__bridge void*)o_gated, 0, M);
            });

            // Verify tiled ping-pong conv is bit-exact against 1D conv on both output and updated conv_state!
            CHECK(std::memcmp(qkv_conv.contents, qkv_conv_tiled.contents, size_t(M) * 6144 * 2) == 0);
            CHECK(std::memcmp(c_state.contents, c_state_out.contents, 6144 * 3 * 2) == 0);

            std::vector<float> vr(M * 2048), vw(M * 2048), vn(M * 2048);
            const auto* pr = static_cast<const uint16_t*>(o_rec.contents);
            const auto* pw = static_cast<const uint16_t*>(o_wy.contents);
            const auto* pn = static_cast<const uint16_t*>(o_nax.contents);
            for (size_t i = 0; i < vr.size(); ++i) {
                vr[i] = bf16_to_f(pr[i]);
                vw[i] = bf16_to_f(pw[i]);
                vn[i] = bf16_to_f(pn[i]);
            }
            double co = cosine_sim(vr, vw);
            double co_nax = cosine_sim(vr, vn);

            std::vector<float> sr(16 * 128 * 128), sw(16 * 128 * 128), sn(16 * 128 * 128);
            std::memcpy(sr.data(), s_rec.contents, sr.size() * 4);
            std::memcpy(sw.data(), s_wy.contents, sw.size() * 4);
            std::memcpy(sn.data(), s_nax.contents, sn.size() * 4);
            double cs = cosine_sim(sr, sw);
            double cs_nax = cosine_sim(sr, sn);

            // Also verify CPU reference for o_gated on last token
            const auto* onw = reinterpret_cast<const uint16_t*>(
                static_cast<const uint8_t*>([(__bridge id<MTLBuffer>)o_norm.mtl_buffer_raw contents]) + o_norm.data_offset);
            const auto* ogp = static_cast<const uint16_t*>(o_gated.contents);
            std::vector<float> ref_og(2048), got_og(2048);
            for (uint32_t h = 0; h < 16; ++h) {
                double sq = 0.0;
                for (uint32_t d = 0; d < 128; ++d) {
                    float v = bf16_to_f(pw[(M - 1) * 2048 + h * 128 + d]);
                    sq += double(v) * double(v);
                }
                float inv = 1.0f / std::sqrt(float(sq / 128.0) + 1e-6f);
                for (uint32_t d = 0; d < 128; ++d) {
                    float v = bf16_to_f(pw[(M - 1) * 2048 + h * 128 + d]);
                    float g = bf16_to_f(qp[(M - 1) * 10256 + 8192 + h * 128 + d]);
                    ref_og[h * 128 + d] = v * inv * bf16_to_f(onw[d]) * sigmoid_f(g);
                    got_og[h * 128 + d] = bf16_to_f(ogp[(M - 1) * 2048 + h * 128 + d]);
                }
            }
            double cg = cosine_sim(ref_og, got_og);
            std::printf("[Test 3] KDA (M=%u, non-zero S0): TiledConv=bit-exact | WY-BT16 O=%.7f S=%.7f | 2Stage-NAX O=%.7f S=%.7f | Gate=%.7f\n",
                        M, co, cs, co_nax, cs_nax, cg);
            CHECK(co > 0.99999);
            CHECK(cs > 0.99999);
            CHECK(co_nax > 0.9999);
            CHECK(cs_nax > 0.9999);
            CHECK(cg > 0.99999);
        }

        // --------------------------------------------------------------------
        // Test 4: Compressed-Latent Absorbed MLA (Prefill + Decode + Split-K > 256!)
        // --------------------------------------------------------------------
        {
            const auto& qa_nw = loader.get_tensor("model.layers.3.attention.q_a_layernorm.weight");
            const auto& kva_nw = loader.get_tensor("model.layers.3.attention.kv_a_layernorm.weight");
            const auto& w_uk_t = loader.get_tensor("model.layers.3.attention.kv_b_uk_t.weight");
            const auto& w_uv = loader.get_tensor("model.layers.3.attention.kv_b_uv.weight");
            const auto& qb_w = loader.get_tensor("model.layers.3.attention.q_b_proj.weight");
            const auto& qb_a = loader.get_tensor("model.layers.3.attention.q_b_proj.lora_A");
            const auto& qb_b = loader.get_tensor("model.layers.3.attention.q_b_proj.lora_B");
            hm::BailingLoraAdapter qb_lora{&qb_a, &qb_b, 1u, 0u, 2.0f};

            constexpr uint32_t P = 300; // > 256 so decode tests Split-K path too!
            constexpr uint32_t max_pages = 8;
            const float scale = 1.0f / std::sqrt(192.0f);

            id<MTLBuffer> qkv_a = make_buf(dev, size_t(P) * 832 * 2);
            id<MTLBuffer> q_a_norm = make_buf(dev, size_t(P) * 256 * 2);
            id<MTLBuffer> q_b = make_buf(dev, size_t(P) * 3072 * 2);
            id<MTLBuffer> q_lat = make_buf(dev, size_t(P) * 9216 * 2);
            id<MTLBuffer> o_lat_pre = make_buf(dev, size_t(P) * 8192 * 2);
            id<MTLBuffer> o_lat_dec = make_buf(dev, 8192 * 2);
            id<MTLBuffer> o_gated_pre = make_buf(dev, size_t(P) * 2048 * 2);
            id<MTLBuffer> o_gated_dec = make_buf(dev, 2048 * 2);
            id<MTLBuffer> g_gate = make_buf(dev, size_t(P) * 16 * 2);
            id<MTLBuffer> kv_pool = make_buf(dev, size_t(max_pages) * 6 * 64 * 576 * 2);
            id<MTLBuffer> pos_buf = make_buf(dev, P * 4);
            id<MTLBuffer> slot_buf = make_buf(dev, P * 4);
            id<MTLBuffer> pt_buf = make_buf(dev, max_pages * 4);
            id<MTLBuffer> seqlen_buf = make_buf(dev, 4);
            id<MTLBuffer> part_o = make_buf(dev, 16 * 32 * 512 * 4);
            id<MTLBuffer> part_ml = make_buf(dev, 16 * 32 * 8);
            id<MTLBuffer> lh_buf = make_buf(dev, size_t(P) * 16 * 4);
            id<MTLBuffer> w_bf16 = make_buf(dev, 3072 * 256 * 2);

            auto* qap = static_cast<uint16_t*>(qkv_a.contents);
            for (size_t i = 0; i < size_t(P) * 832; ++i) qap[i] = f_to_bf16(nd(rng));
            auto* ggp = static_cast<uint16_t*>(g_gate.contents);
            for (size_t i = 0; i < size_t(P) * 16; ++i) ggp[i] = f_to_bf16(nd(rng));
            for (uint32_t i = 0; i < P; ++i) {
                static_cast<int32_t*>(pos_buf.contents)[i] = int32_t(i);
                static_cast<int32_t*>(slot_buf.contents)[i] = 0;
            }
            for (uint32_t p = 0; p < max_pages; ++p) static_cast<int32_t*>(pt_buf.contents)[p] = int32_t(p);
            static_cast<int32_t*>(seqlen_buf.contents)[0] = int32_t(P);

            // Run full MLA prefill on all P=300 tokens, AND run decode Split-K on last token (pos=299)
            // + decode Short (pos=99, seq_len=100 <= 256) using fused q_b.lora_A inside mla_prep_kv_q!
            id<MTLBuffer> seqlen_short = make_buf(dev, 4);
            static_cast<int32_t*>(seqlen_short.contents)[0] = 100;
            id<MTLBuffer> o_lat_short = make_buf(dev, 8192 * 2);
            id<MTLBuffer> o_gated_short = make_buf(dev, 2048 * 2);
            run_cb(queue, ^(id<MTLComputeCommandEncoder> enc) {
                kd.encode_mla_prep_kv_q((__bridge void*)enc, (__bridge void*)qkv_a, 0, qa_nw, kva_nw,
                                        (__bridge void*)pos_buf, 0, (__bridge void*)slot_buf, 0,
                                        (__bridge void*)pt_buf, 0, (__bridge void*)q_a_norm, 0,
                                        (__bridge void*)kv_pool, 0, P, 0, 6, max_pages,
                                        6000000.0f, 1e-6f, &qb_a, (__bridge void*)lh_buf, 0);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                kd.encode_affine4_lora_linear((__bridge void*)enc, (__bridge void*)q_a_norm, 0, qb_w, &qb_lora,
                                              (__bridge void*)lh_buf, 0, (__bridge void*)w_bf16, 0,
                                              (__bridge void*)q_b, 0, nullptr, 0, P, false, true);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                kd.encode_mla_q_rope_absorb((__bridge void*)enc, (__bridge void*)q_b, 0, w_uk_t,
                                            (__bridge void*)pos_buf, 0, (__bridge void*)q_lat, 0, P);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                kd.encode_mla_latent_prefill((__bridge void*)enc, (__bridge void*)q_lat, 0,
                                             (__bridge void*)kv_pool, 0, (__bridge void*)pt_buf, 0,
                                             (__bridge void*)o_lat_pre, 0, P, 0, 0, 0, 6, max_pages, scale);
                // Decode Split-K for last token (pos=P-1, seq_len=P=300)
                kd.encode_mla_latent_decode((__bridge void*)enc, (__bridge void*)q_lat, size_t(P - 1) * 9216 * 2,
                                            (__bridge void*)kv_pool, 0, (__bridge void*)seqlen_buf, 0,
                                            (__bridge void*)slot_buf, 0, (__bridge void*)pt_buf, 0,
                                            (__bridge void*)part_o, 0, (__bridge void*)part_ml, 0,
                                            (__bridge void*)o_lat_dec, 0, 1, P, 0, 6, max_pages, scale);
                // Decode Short single-pass for token 99 (seq_len=100 <= 256)
                kd.encode_mla_latent_decode((__bridge void*)enc, (__bridge void*)q_lat, size_t(99) * 9216 * 2,
                                            (__bridge void*)kv_pool, 0, (__bridge void*)seqlen_short, 0,
                                            (__bridge void*)slot_buf, 0, (__bridge void*)pt_buf, 0,
                                            (__bridge void*)part_o, 0, (__bridge void*)part_ml, 0,
                                            (__bridge void*)o_lat_short, 0, 1, 100, 0, 6, max_pages, scale);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                kd.encode_mla_out_proj_gate((__bridge void*)enc, (__bridge void*)o_lat_pre, 0, w_uv,
                                            (__bridge void*)g_gate, 0, (__bridge void*)o_gated_pre, 0, P);
                kd.encode_mla_out_proj_gate((__bridge void*)enc, (__bridge void*)o_lat_dec, 0, w_uv,
                                            (__bridge void*)g_gate, size_t(P - 1) * 16 * 2,
                                            (__bridge void*)o_gated_dec, 0, 1);
                kd.encode_mla_out_proj_gate((__bridge void*)enc, (__bridge void*)o_lat_short, 0, w_uv,
                                            (__bridge void*)g_gate, size_t(99) * 16 * 2,
                                            (__bridge void*)o_gated_short, 0, 1);
            });

            std::vector<float> vp(2048), vd(2048), vps(2048), vds(2048);
            const auto* pp = static_cast<const uint16_t*>(o_gated_pre.contents) + size_t(P - 1) * 2048;
            const auto* pd = static_cast<const uint16_t*>(o_gated_dec.contents);
            const auto* pps = static_cast<const uint16_t*>(o_gated_pre.contents) + size_t(99) * 2048;
            const auto* pds = static_cast<const uint16_t*>(o_gated_short.contents);
            for (size_t i = 0; i < 2048; ++i) {
                vp[i] = bf16_to_f(pp[i]); vd[i] = bf16_to_f(pd[i]);
                vps[i] = bf16_to_f(pps[i]); vds[i] = bf16_to_f(pds[i]);
            }
            double c = cosine_sim(vp, vd);
            double cs = cosine_sim(vps, vds);
            std::printf("[Test 4] Absorbed MLA Prefill vs Split-K (seq=%u): cos=%.7f | vs Short (seq=100): cos=%.7f\n",
                        P, c, cs);
            CHECK(c > 0.9999);
            CHECK(cs > 0.9999);
        }

        // --------------------------------------------------------------------
        // Test 5: Bailing Group-Limited Sigmoid Router + Native 4-bit MoE (GEMV & 122-TOPS INT8 NAX!)
        // --------------------------------------------------------------------
        {
            const auto& sh_gu = loader.get_tensor("model.layers.1.mlp.shared_experts.gate_up_proj.weight");
            const auto& sh_dn = loader.get_tensor("model.layers.1.mlp.shared_experts.down_proj.weight");
            const auto& w_gate = loader.get_tensor("model.layers.1.mlp.gate.weight");
            const auto& e_bias = loader.get_tensor("model.layers.1.mlp.gate.expert_bias");
            const auto& exp_gu = loader.get_tensor("model.layers.1.mlp.experts.gate_up_proj");
            const auto& exp_dn = loader.get_tensor("model.layers.1.mlp.experts.down_proj");

            constexpr uint32_t max_M = 64, H = 1536, I = 512;
            hm::BailingScratchBuffers sc{};
            id<MTLBuffer> b_wb = make_buf(dev, 1024 * H * 2);
            id<MTLBuffer> b_xi8 = make_buf(dev, max_M * H);
            id<MTLBuffer> b_sa = make_buf(dev, max_M * (H / 64) * 4);
            id<MTLBuffer> b_suma = make_buf(dev, max_M * (H / 64) * 4);
            id<MTLBuffer> b_rl = make_buf(dev, max_M * 128 * 4);
            id<MTLBuffer> b_ti = make_buf(dev, max_M * 8 * 2);
            id<MTLBuffer> b_tw = make_buf(dev, max_M * 8 * 4);
            id<MTLBuffer> b_eo = make_buf(dev, 129 * 4);
            id<MTLBuffer> b_sts = make_buf(dev, max_M * 8 * 4);
            id<MTLBuffer> b_sw = make_buf(dev, max_M * 8 * 4);
            id<MTLBuffer> b_ag = make_buf(dev, 128 * 4);
            id<MTLBuffer> b_an = make_buf(dev, (128 + max_M) * 4);
            id<MTLBuffer> b_ia = make_buf(dev, 12 * 4);
            id<MTLBuffer> b_mid = make_buf(dev, max_M * 8 * I * 2);
            id<MTLBuffer> b_so = make_buf(dev, max_M * 8 * H * 2);
            id<MTLBuffer> b_sgu = make_buf(dev, max_M * 2 * I * 2);
            id<MTLBuffer> b_smid = make_buf(dev, max_M * I * 2);
            id<MTLBuffer> b_sout = make_buf(dev, max_M * H * 2);
            sc.w_bf16 = (__bridge void*)b_wb; sc.x_i8 = (__bridge void*)b_xi8;
            sc.s_a = (__bridge void*)b_sa; sc.sum_a = (__bridge void*)b_suma;
            sc.router_logits = (__bridge void*)b_rl; sc.topk_ids = (__bridge void*)b_ti;
            sc.topk_weights = (__bridge void*)b_tw; sc.expert_offsets = (__bridge void*)b_eo;
            sc.sorted_tok_slot = (__bridge void*)b_sts; sc.sorted_weights = (__bridge void*)b_sw;
            sc.active_gemv_ids = (__bridge void*)b_ag; sc.active_nax_ids = (__bridge void*)b_an;
            sc.indirect_args = (__bridge void*)b_ia; sc.moe_mid = (__bridge void*)b_mid;
            sc.moe_slot_out = (__bridge void*)b_so; sc.sh_gu = (__bridge void*)b_sgu;
            sc.sh_mid = (__bridge void*)b_smid; sc.sh_out = (__bridge void*)b_sout;

            // Compare GEMV-only (nax_thresh=9999) vs Mixed GEMV+INT8 NAX (nax_thresh=2) on M=64!
            // AND verify exact CPU reference for token 0 on M=1!
            id<MTLBuffer> x_buf = make_buf(dev, max_M * H * 2);
            id<MTLBuffer> y_gemv = make_buf(dev, max_M * H * 2);
            id<MTLBuffer> y_nax = make_buf(dev, max_M * H * 2);
            auto* xp = static_cast<uint16_t*>(x_buf.contents);
            for (size_t i = 0; i < max_M * H; ++i) xp[i] = f_to_bf16(nd(rng));

            // M=64: GEMV vs INT8-NAX parity!
            run_cb(queue, ^(id<MTLComputeCommandEncoder> enc) {
                kd.encode_moe_with_shared_concurrent(
                    (__bridge void*)enc, (__bridge void*)x_buf, 0,
                    sh_gu, sh_dn, w_gate, e_bias, exp_gu, exp_dn,
                    (__bridge void*)y_gemv, 0, sc, 64, H, I, 128, 8, 8, 4, 2.5f, 9999u);
            });
            run_cb(queue, ^(id<MTLComputeCommandEncoder> enc) {
                kd.encode_moe_with_shared_concurrent(
                    (__bridge void*)enc, (__bridge void*)x_buf, 0,
                    sh_gu, sh_dn, w_gate, e_bias, exp_gu, exp_dn,
                    (__bridge void*)y_nax, 0, sc, 64, H, I, 128, 8, 8, 4, 2.5f, 2u);
            });

            std::vector<float> vg(64 * H), vn(64 * H);
            const auto* pg = static_cast<const uint16_t*>(y_gemv.contents);
            const auto* pn = static_cast<const uint16_t*>(y_nax.contents);
            for (size_t i = 0; i < vg.size(); ++i) { vg[i] = bf16_to_f(pg[i]); vn[i] = bf16_to_f(pn[i]); }
            double c_gn = cosine_sim(vg, vn);

            // Also verify M=1 exact CPU reference (Bailing group-limited sigmoid routing + 8 experts + shared!)
            run_cb(queue, ^(id<MTLComputeCommandEncoder> enc) {
                kd.encode_moe_with_shared_concurrent(
                    (__bridge void*)enc, (__bridge void*)x_buf, 0,
                    sh_gu, sh_dn, w_gate, e_bias, exp_gu, exp_dn,
                    (__bridge void*)y_gemv, 0, sc, 1, H, I, 128, 8, 8, 4, 2.5f, 8u);
            });
            // CPU router check on token 0
            const auto* gw = reinterpret_cast<const uint16_t*>(
                static_cast<const uint8_t*>([(__bridge id<MTLBuffer>)w_gate.mtl_buffer_raw contents]) + w_gate.data_offset);
            const auto* eb = reinterpret_cast<const uint16_t*>(
                static_cast<const uint8_t*>([(__bridge id<MTLBuffer>)e_bias.mtl_buffer_raw contents]) + e_bias.data_offset);
            std::vector<float> s_raw(128), s_bias(128);
            for (uint32_t e = 0; e < 128; ++e) {
                double s = 0.0;
                for (uint32_t k = 0; k < H; ++k) s += double(bf16_to_f(xp[k])) * double(bf16_to_f(gw[e * H + k]));
                s_raw[e] = sigmoid_f(float(s));
                s_bias[e] = s_raw[e] + bf16_to_f(eb[e]);
            }
            float grp_sc[8];
            for (uint32_t g = 0; g < 8; ++g) {
                std::vector<float> v(s_bias.begin() + g * 16, s_bias.begin() + (g + 1) * 16);
                std::sort(v.begin(), v.end(), std::greater<float>());
                grp_sc[g] = v[0] + v[1];
            }
            std::vector<uint32_t> g_idx(8);
            std::iota(g_idx.begin(), g_idx.end(), 0);
            std::stable_sort(g_idx.begin(), g_idx.end(), [&](uint32_t a, uint32_t b) { return grp_sc[a] > grp_sc[b]; });
            bool keep_g[8] = {};
            for (int i = 0; i < 4; ++i) keep_g[g_idx[i]] = true;
            std::vector<std::pair<float, uint32_t>> cand;
            for (uint32_t e = 0; e < 128; ++e) {
                cand.push_back({keep_g[e / 16] ? s_bias[e] : -1e30f, e});
            }
            std::stable_sort(cand.begin(), cand.end(), [](auto a, auto b) { return a.first > b.first; });
            const auto* gpu_ids = static_cast<const uint16_t*>(b_ti.contents);
            const auto* gpu_ws = static_cast<const float*>(b_tw.contents);
            float wsum = 0.0f;
            for (int k = 0; k < 8; ++k) wsum += s_raw[cand[k].second];
            for (int k = 0; k < 8; ++k) {
                CHECK(gpu_ids[k] == cand[k].second);
                float ref_w = (s_raw[cand[k].second] / (wsum + 1e-20f)) * 2.5f;
                CHECK(std::abs(gpu_ws[k] - ref_w) < 1e-5f);
            }
            std::printf("[Test 5] Bailing MoE Router (8/8 exact IDs & weights) + BF16-NAX vs GEMV (M=64): cos=%.7f\n", c_gn);
            CHECK(c_gn > 0.9999);
        }

        // --------------------------------------------------------------------
        // Test 6: Wave 4 Track 4C — Exact GPU Top-64 + Softmax Exp-Sum (V=157,184)
        // --------------------------------------------------------------------
        {
            const uint32_t M = 4, V = 157184;
            id<MTLBuffer> b_logits = make_buf(dev, size_t(M) * size_t(V) * sizeof(float));
            id<MTLBuffer> b_invt   = make_buf(dev, M * sizeof(float));
            id<MTLBuffer> b_ids    = make_buf(dev, M * 64 * sizeof(int32_t));
            id<MTLBuffer> b_vals   = make_buf(dev, M * 64 * sizeof(float));
            id<MTLBuffer> b_cnt    = make_buf(dev, M * sizeof(uint32_t));
            id<MTLBuffer> b_es     = make_buf(dev, M * sizeof(float));
            id<MTLBuffer> b_argm   = make_buf(dev, M * sizeof(int32_t));

            auto* lp = static_cast<float*>(b_logits.contents);
            std::normal_distribution<float> ld(0.0f, 3.0f);
            for (size_t i = 0; i < size_t(M) * size_t(V); ++i) lp[i] = ld(rng);
            // Plant sharp realistic peaks in rows 0..3 so top_p=0.95 is covered inside Top-64
            for (uint32_t r = 0; r < M; ++r) {
                lp[size_t(r) * V + (1000 + r * 37)] = 22.0f;
                lp[size_t(r) * V + (50000 + r * 13)] = 21.5f;
                lp[size_t(r) * V + (157180 - r)] = 20.8f;
            }
            auto* itp = static_cast<float*>(b_invt.contents);
            itp[0] = 0.0f;         // greedy row
            itp[1] = 1.0f / 0.7f;  // temp = 0.7
            itp[2] = 1.0f;         // temp = 1.0
            itp[3] = 1.0f / 0.85f; // temp = 0.85

            run_cb(queue, ^(id<MTLComputeCommandEncoder> enc) {
                kd.encode_topk64_softmax_f32(
                    (__bridge void*)enc, (__bridge void*)b_logits, 0,
                    (__bridge void*)b_invt, 0, (__bridge void*)b_ids, 0,
                    (__bridge void*)b_vals, 0, (__bridge void*)b_cnt, 0,
                    (__bridge void*)b_es, 0, (__bridge void*)b_argm, 0,
                    M, V, 64u, 64u);
            });

            const auto* g_ids = static_cast<const int32_t*>(b_ids.contents);
            const auto* g_vals = static_cast<const float*>(b_vals.contents);
            const auto* g_cnt = static_cast<const uint32_t*>(b_cnt.contents);
            const auto* g_es = static_cast<const float*>(b_es.contents);
            const auto* g_am = static_cast<const int32_t*>(b_argm.contents);

            // Row 0: greedy exact argmax
            CHECK(g_am[0] == 1000);
            CHECK(g_cnt[0] == 0u);

            // Rows 1..3: exact Top-64 IDs, values, Z relative error < 1e-5, and exact nucleus parity!
            double max_z_rel = 0.0, max_p_diff = 0.0;
            for (uint32_t r = 1; r < M; ++r) {
                CHECK(g_cnt[r] == 64u);
                const float* row = lp + size_t(r) * V;
                std::vector<std::pair<float, int32_t>> ref(V);
                for (uint32_t i = 0; i < V; ++i) ref[i] = {row[i], int32_t(i)};
                std::partial_sort(ref.begin(), ref.begin() + 64, ref.end(),
                                  [](auto a, auto b) { return (a.first > b.first) || (a.first == b.first && a.second < b.second); });
                CHECK(g_am[r] == ref[0].second);
                for (uint32_t k = 0; k < 64; ++k) {
                    CHECK(g_ids[r * 64 + k] == ref[k].second);
                    CHECK(g_vals[r * 64 + k] == ref[k].first);
                }
                double ref_z = 0.0;
                for (uint32_t i = 0; i < V; ++i) ref_z += std::exp((double(row[i]) - double(ref[0].first)) * double(itp[r]));
                max_z_rel = std::max(max_z_rel, std::abs(double(g_es[r]) - ref_z) / ref_z);

                hm::SamplingParams sp;
                sp.temperature = 1.0f / itp[r];
                sp.top_k = 0;
                sp.top_p = 0.95f;
                auto d_ref = hm::detail::build_filtered_distribution(row, V, sp, nullptr);
                auto d_gpu = hm::detail::build_filtered_distribution_from_topk_with_z(
                    g_ids + r * 64, g_vals + r * 64, g_cnt[r], g_es[r], sp);
                CHECK(d_gpu.ids == d_ref.ids);
                for (size_t j = 0; j < d_ref.probs.size(); ++j) {
                    max_p_diff = std::max(max_p_diff, std::abs(d_gpu.probs[j] - d_ref.probs[j]));
                }
            }
            CHECK(max_z_rel < 1e-5);
            CHECK(max_p_diff < 1e-6);
            std::printf("[Test 6] GPU Top-64+Softmax (V=157184): 64/64 exact IDs | Z rel_err=%.2e | nucleus max_diff=%.2e\n",
                        max_z_rel, max_p_diff);
        }

        // --------------------------------------------------------------------
        // Test 7: Wave 4 Track 4A + 4B — 16-Head NAX MLA Decode (Out+Gate) &
        //         Absorbed NAX FlashMLA Prefill (Spec M=5, Single-Win, Multi-Win >16K)
        // --------------------------------------------------------------------
        {
            const uint32_t max_pages = 300; // covers > 19,200 tokens
            const uint32_t num_mla_layers = 6;
            const uint32_t mla_layer = 2;
            const float scale = 1.0f / std::sqrt(192.0f);
            const size_t kv_elems = size_t(max_pages) * num_mla_layers * 64u * 576u;

            id<MTLBuffer> b_kv   = make_buf(dev, kv_elems * 2u);
            id<MTLBuffer> b_pt   = make_buf(dev, 2u * max_pages * sizeof(int32_t));
            id<MTLBuffer> b_q    = make_buf(dev, 64u * 9216u * 2u);
            id<MTLBuffer> b_g    = make_buf(dev, 64u * 16u * 2u);
            id<MTLBuffer> b_wuv  = make_buf(dev, 16u * 128u * 512u * 2u);
            const size_t po_bytes_test = 8ull * 1024ull * 1024ull;
            id<MTLBuffer> b_po   = make_buf(dev, po_bytes_test);
            id<MTLBuffer> b_pml  = make_buf(dev, 512ull * 1024ull);
            id<MTLBuffer> b_scr  = make_buf(dev, 30ull * 1024ull * 1024ull);
            id<MTLBuffer> b_o_ref = make_buf(dev, 64u * 8192u * 2u);
            id<MTLBuffer> b_o_nax = make_buf(dev, 64u * 8192u * 2u);
            id<MTLBuffer> b_og_ref = make_buf(dev, 2u * 2048u * 2u);
            id<MTLBuffer> b_og_nax = make_buf(dev, 2u * 2048u * 2u);
            id<MTLBuffer> b_lens = make_buf(dev, 2u * sizeof(int32_t));
            id<MTLBuffer> b_sids = make_buf(dev, 2u * sizeof(int32_t));

            // Fill KV layer 2 with realistic BF16 values + NaN-poison unused tail slots of partial pages!
            auto* kvp = static_cast<uint16_t*>(b_kv.contents);
            std::normal_distribution<float> kvd(0.0f, 0.25f);
            for (uint32_t p = 0; p < max_pages; ++p) {
                uint16_t* base = kvp + ((size_t(p) * num_mla_layers + mla_layer) * 64u) * 576u;
                for (size_t i = 0; i < 64u * 576u; ++i) base[i] = f_to_bf16(kvd(rng));
            }
            // Non-trivial scrambled page table for slot 0 and slot 1
            auto* ptp = static_cast<int32_t*>(b_pt.contents);
            for (uint32_t p = 0; p < max_pages; ++p) {
                ptp[p] = int32_t((p * 7u + 3u) % max_pages);
                ptp[max_pages + p] = int32_t((max_pages - 1u - p));
            }
            auto* qp = static_cast<uint16_t*>(b_q.contents);
            for (size_t i = 0; i < 64u * 9216u; ++i) qp[i] = f_to_bf16(kvd(rng));
            auto* gp = static_cast<uint16_t*>(b_g.contents);
            for (size_t i = 0; i < 64u * 16u; ++i) gp[i] = f_to_bf16(kvd(rng));
            auto* wp = static_cast<uint16_t*>(b_wuv.contents);
            for (size_t i = 0; i < 16u * 128u * 512u; ++i) wp[i] = f_to_bf16(kvd(rng) * 0.25f);
            hm::LoadedTensor w_uv_t{};
            w_uv_t.mtl_buffer_raw = (__bridge void*)b_wuv;
            w_uv_t.data_offset = 0;

            auto read_bf16_vec = [](id<MTLBuffer> b, size_t n) {
                std::vector<float> v(n);
                const auto* p = static_cast<const uint16_t*>(b.contents);
                for (size_t i = 0; i < n; ++i) v[i] = bf16_to_f(p[i]);
                return v;
            };

            // (7a) Track 4A: C=2 fused decode_nax_out_gate (seq_lens=1037, 290) vs scalar reference
            static_cast<int32_t*>(b_lens.contents)[0] = 1037;
            static_cast<int32_t*>(b_lens.contents)[1] = 290;
            static_cast<int32_t*>(b_sids.contents)[0] = 0;
            static_cast<int32_t*>(b_sids.contents)[1] = 1;
            // Poison tail of slot 0's last page (tokens 1037..1087) with BF16 NaN (0x7fc0)!
            {
                const uint32_t last_pid = uint32_t(ptp[1036u >> 6u]);
                uint16_t* base = kvp + ((size_t(last_pid) * num_mla_layers + mla_layer) * 64u) * 576u;
                for (uint32_t t = (1037u & 63u); t < 64u; ++t) {
                    for (uint32_t d = 0; d < 576u; ++d) base[t * 576u + d] = 0x7fc0u;
                }
            }
            run_cb(queue, ^(id<MTLComputeCommandEncoder> enc) {
                kd.encode_mla_latent_prefill(
                    (__bridge void*)enc, (__bridge void*)b_q, 0, (__bridge void*)b_kv, 0,
                    (__bridge void*)b_pt, 0, (__bridge void*)b_o_ref, 0,
                    1u, 1036u, 0u, mla_layer, num_mla_layers, max_pages, scale);
                kd.encode_mla_latent_prefill(
                    (__bridge void*)enc, (__bridge void*)b_q, 9216u * 2u, (__bridge void*)b_kv, 0,
                    (__bridge void*)b_pt, 0, (__bridge void*)b_o_ref, 8192u * 2u,
                    1u, 289u, 1u, mla_layer, num_mla_layers, max_pages, scale);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                kd.encode_mla_out_proj_gate(
                    (__bridge void*)enc, (__bridge void*)b_o_ref, 0, w_uv_t,
                    (__bridge void*)b_g, 0, (__bridge void*)b_og_ref, 0, 2u);
            });
            run_cb(queue, ^(id<MTLComputeCommandEncoder> enc) {
                kd.encode_mla_latent_decode_nax_out_gate(
                    (__bridge void*)enc, (__bridge void*)b_q, 0, (__bridge void*)b_kv, 0,
                    (__bridge void*)b_lens, 0, (__bridge void*)b_sids, 0, (__bridge void*)b_pt, 0,
                    (__bridge void*)b_po, 0, (__bridge void*)b_pml, 0,
                    w_uv_t, (__bridge void*)b_g, 0, (__bridge void*)b_og_nax, 0,
                    2u, 1037u, mla_layer, num_mla_layers, max_pages, scale, 100u);
            });
            auto v_dec_ref = read_bf16_vec(b_og_ref, 2u * 2048u);
            auto v_dec_nax = read_bf16_vec(b_og_nax, 2u * 2048u);
            for (float x : v_dec_nax) CHECK(std::isfinite(x));
            double c_dec = cosine_sim(v_dec_ref, v_dec_nax);
            CHECK(c_dec > 0.9999);

            // Restore page 115 before running slot 1 long-context tests (slot 1 maps page 184 -> 115)
            {
                const uint32_t last_pid = uint32_t(ptp[1036u >> 6u]);
                uint16_t* base = kvp + ((size_t(last_pid) * num_mla_layers + mla_layer) * 64u) * 576u;
                for (uint32_t t = (1037u & 63u); t < 64u; ++t) {
                    for (uint32_t d = 0; d < 576u; ++d) base[t * 576u + d] = f_to_bf16(kvd(rng));
                }
            }

            // (7b) Track 4B Path 1: Speculative Verify M=5, past_len=500 (Paged BM=16 NAX)
            run_cb(queue, ^(id<MTLComputeCommandEncoder> enc) {
                kd.encode_mla_latent_prefill(
                    (__bridge void*)enc, (__bridge void*)b_q, 0, (__bridge void*)b_kv, 0,
                    (__bridge void*)b_pt, 0, (__bridge void*)b_o_ref, 0,
                    5u, 500u, 1u, mla_layer, num_mla_layers, max_pages, scale);
            });
            run_cb(queue, ^(id<MTLComputeCommandEncoder> enc) {
                kd.encode_mla_latent_prefill_nax(
                    (__bridge void*)enc, (__bridge void*)b_q, 0, (__bridge void*)b_kv, 0,
                    (__bridge void*)b_pt, 0, (__bridge void*)b_o_nax, 0,
                    (__bridge void*)b_scr, 0, (__bridge void*)b_po, 0, 8ull * 1024ull * 1024ull,
                    (__bridge void*)b_pml, 0, 5u, 500u, 1u, mla_layer, num_mla_layers, max_pages, scale);
            });
            double c_spec = cosine_sim(read_bf16_vec(b_o_ref, 5u * 8192u), read_bf16_vec(b_o_nax, 5u * 8192u));
            CHECK(c_spec > 0.9999);

            // (7c) Track 4B Path 2: Single-Window Contiguous NAX (M=64, past_len=512)
            run_cb(queue, ^(id<MTLComputeCommandEncoder> enc) {
                kd.encode_mla_latent_prefill(
                    (__bridge void*)enc, (__bridge void*)b_q, 0, (__bridge void*)b_kv, 0,
                    (__bridge void*)b_pt, 0, (__bridge void*)b_o_ref, 0,
                    64u, 512u, 1u, mla_layer, num_mla_layers, max_pages, scale);
            });
            run_cb(queue, ^(id<MTLComputeCommandEncoder> enc) {
                kd.encode_mla_latent_prefill_nax(
                    (__bridge void*)enc, (__bridge void*)b_q, 0, (__bridge void*)b_kv, 0,
                    (__bridge void*)b_pt, 0, (__bridge void*)b_o_nax, 0,
                    (__bridge void*)b_scr, 0, (__bridge void*)b_po, 0, 8ull * 1024ull * 1024ull,
                    (__bridge void*)b_pml, 0, 64u, 512u, 1u, mla_layer, num_mla_layers, max_pages, scale);
            });
            double c_p2 = cosine_sim(read_bf16_vec(b_o_ref, 64u * 8192u), read_bf16_vec(b_o_nax, 64u * 8192u));
            CHECK(c_p2 > 0.9999);

            // (7d) Track 4B Path 3: Multi-Window Infinite-Context Merge (M=32, past_len=16448 -> crosses 16K!)
            run_cb(queue, ^(id<MTLComputeCommandEncoder> enc) {
                kd.encode_mla_latent_prefill(
                    (__bridge void*)enc, (__bridge void*)b_q, 0, (__bridge void*)b_kv, 0,
                    (__bridge void*)b_pt, 0, (__bridge void*)b_o_ref, 0,
                    32u, 16448u, 1u, mla_layer, num_mla_layers, max_pages, scale);
            });
            run_cb(queue, ^(id<MTLComputeCommandEncoder> enc) {
                kd.encode_mla_latent_prefill_nax(
                    (__bridge void*)enc, (__bridge void*)b_q, 0, (__bridge void*)b_kv, 0,
                    (__bridge void*)b_pt, 0, (__bridge void*)b_o_nax, 0,
                    (__bridge void*)b_scr, 0, (__bridge void*)b_po, 0, 8ull * 1024ull * 1024ull,
                    (__bridge void*)b_pml, 0, 32u, 16448u, 1u, mla_layer, num_mla_layers, max_pages, scale);
            });
            double c_p3 = cosine_sim(read_bf16_vec(b_o_ref, 32u * 8192u), read_bf16_vec(b_o_nax, 32u * 8192u));
            CHECK(c_p3 > 0.9999);

            std::printf("[Test 7] Wave 4 MLA NAX Parity: Decode(C=2,NaN-tail)=%.7f | Spec(M=5)=%.7f | Win1(M=64)=%.7f | MultiWin(>16K)=%.7f\n",
                        c_dec, c_spec, c_p2, c_p3);
        }

        // --------------------------------------------------------------------
        // Test 8: Wave 5 Track 5C+5D — Fused KDA Conv+Delta+Norm+Gate,
        //         GPU Burst Sampler (Greedy + Stochastic + Tail), 128K RollingNgramIndex
        // --------------------------------------------------------------------
        {
            // (8a) Fused KDA Conv+Delta+Norm+Gate vs Unfused (C=1 with LoRA=1)
            const uint32_t conv_elems = 6144u * 3u;
            const uint32_t s_elems = 16u * 128u * 128u;
            id<MTLBuffer> b_qkvfgb = make_buf(dev, 10256u * 2u);
            id<MTLBuffer> b_cw     = make_buf(dev, 6144u * 4u * 2u);
            id<MTLBuffer> b_cin    = make_buf(dev, conv_elems * 2u);
            id<MTLBuffer> b_cout1  = make_buf(dev, conv_elems * 2u);
            id<MTLBuffer> b_cout2  = make_buf(dev, conv_elems * 2u);
            id<MTLBuffer> b_alog   = make_buf(dev, 16u * 2u);
            id<MTLBuffer> b_dtb    = make_buf(dev, 2048u * 2u);
            id<MTLBuffer> b_onorm  = make_buf(dev, 128u * 2u);
            id<MTLBuffer> b_s1     = make_buf(dev, s_elems * sizeof(float));
            id<MTLBuffer> b_s2     = make_buf(dev, s_elems * sizeof(float));
            id<MTLBuffer> b_core   = make_buf(dev, 2048u * 2u);
            id<MTLBuffer> b_out1   = make_buf(dev, 2048u * 2u);
            id<MTLBuffer> b_out2   = make_buf(dev, 2048u * 2u);
            id<MTLBuffer> b_lh     = make_buf(dev, 96u * sizeof(float));
            id<MTLBuffer> b_lb     = make_buf(dev, 10256u * 16u * 2u);

            std::normal_distribution<float> nd(0.0f, 0.3f);
            auto fill_bf16 = [&](id<MTLBuffer> b, size_t n) {
                auto* p = static_cast<uint16_t*>(b.contents);
                for (size_t i = 0; i < n; ++i) p[i] = f_to_bf16(nd(rng));
            };
            fill_bf16(b_qkvfgb, 10256u); fill_bf16(b_cw, 6144u * 4u);
            fill_bf16(b_cin, conv_elems); fill_bf16(b_alog, 16u);
            fill_bf16(b_dtb, 2048u); fill_bf16(b_onorm, 128u);
            for (size_t i = 0; i < s_elems; ++i) {
                float v = nd(rng) * 0.2f;
                static_cast<float*>(b_s1.contents)[i] = v;
                static_cast<float*>(b_s2.contents)[i] = v;
            }
            for (size_t i = 0; i < 96u; ++i) static_cast<float*>(b_lh.contents)[i] = nd(rng);
            for (size_t i = 0; i < 10256u * 16u; ++i)
                static_cast<__fp16*>(b_lb.contents)[i] = static_cast<__fp16>(nd(rng) * 0.1f);

            auto wrap_t = [](id<MTLBuffer> b) {
                hm::LoadedTensor t{};
                t.mtl_buffer_raw = (__bridge void*)b;
                t.data_offset = 0;
                return t;
            };
            auto t_cw = wrap_t(b_cw), t_alog = wrap_t(b_alog), t_dtb = wrap_t(b_dtb),
                 t_onorm = wrap_t(b_onorm), t_lb = wrap_t(b_lb);
            hm::BailingLoraAdapter lora{nullptr, &t_lb, 6u, 2048u, 2.0f};

            run_cb(queue, ^(id<MTLComputeCommandEncoder> enc) {
                kd.encode_kda_conv_delta_fused(
                    (__bridge void*)enc, (__bridge void*)b_qkvfgb, 0, t_cw,
                    (__bridge void*)b_cin, 0, (__bridge void*)b_cout1, 0,
                    t_alog, t_dtb, (__bridge void*)b_s1, 0, (__bridge void*)b_core, 0,
                    -5.0f, 1e-6f, &lora, (__bridge void*)b_lh, 0);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                kd.encode_kda_rmsnorm_sigmoid_gate(
                    (__bridge void*)enc, (__bridge void*)b_core, 0, (__bridge void*)b_qkvfgb, 0,
                    t_onorm, (__bridge void*)b_out1, 0, 1u, 1e-6f, &lora, (__bridge void*)b_lh, 0);
            });
            run_cb(queue, ^(id<MTLComputeCommandEncoder> enc) {
                kd.encode_kda_conv_delta_norm_gate_fused(
                    (__bridge void*)enc, (__bridge void*)b_qkvfgb, 0, t_cw,
                    (__bridge void*)b_cin, 0, (__bridge void*)b_cout2, 0,
                    t_alog, t_dtb, t_onorm, (__bridge void*)b_s2, 0, (__bridge void*)b_out2, 0,
                    -5.0f, 1e-6f, &lora, (__bridge void*)b_lh, 0);
            });
            std::vector<float> o1(2048u), o2(2048u);
            for (size_t i = 0; i < 2048u; ++i) {
                o1[i] = bf16_to_f(static_cast<const uint16_t*>(b_out1.contents)[i]);
                o2[i] = bf16_to_f(static_cast<const uint16_t*>(b_out2.contents)[i]);
            }
            double c_kda_ng = cosine_sim(o1, o2);
            CHECK(c_kda_ng > 0.99999);
            CHECK(std::memcmp(b_cout1.contents, b_cout2.contents, conv_elems * 2u) == 0);

            // (8b) GPU Burst Sampler (V=157184): 4-step Greedy + Stochastic state update & forced tail check
            const uint32_t V = 157184u;
            id<MTLBuffer> b_log = make_buf(dev, size_t(V) * sizeof(float));
            id<MTLBuffer> b_tid = make_buf(dev, 4u);
            id<MTLBuffer> b_pos = make_buf(dev, 4u);
            id<MTLBuffer> b_seq = make_buf(dev, 4u);
            id<MTLBuffer> b_out = make_buf(dev, 16u * 4u);
            id<MTLBuffer> b_flg = make_buf(dev, 8u * 4u);
            auto* lp = static_cast<float*>(b_log.contents);
            for (uint32_t i = 0; i < V; ++i) lp[i] = -5.0f;
            lp[12345] = 18.0f; lp[54321] = 17.5f;
            std::memset(b_flg.contents, 0, 32u);
            run_cb(queue, ^(id<MTLComputeCommandEncoder> enc) {
                for (uint32_t s = 0; s < 4u; ++s) {
                    kd.encode_burst_sample_f32(
                        (__bridge void*)enc, (__bridge void*)b_log, 0,
                        (__bridge void*)b_tid, 0, (__bridge void*)b_pos, 0,
                        (__bridge void*)b_seq, 0, (__bridge void*)b_out, 0,
                        (__bridge void*)b_flg, 0, V, s, 500u, 501u, 0.0f, 0u, 1.0f, 0x123456789ull);
                    if (s + 1u < 4u) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }
            });
            for (uint32_t s = 0; s < 4u; ++s) {
                CHECK(static_cast<const int32_t*>(b_out.contents)[s] == 12345);
            }
            CHECK(static_cast<const int32_t*>(b_pos.contents)[0] == 504);
            CHECK(static_cast<const int32_t*>(b_seq.contents)[0] == 505);

            // (8c) 128K RollingNgramIndex: exact match 100,000 tokens back!
            std::vector<int32_t> long_prompt(105000);
            for (size_t i = 0; i < long_prompt.size(); ++i) long_prompt[i] = int32_t((i * 2654435761u) % 150000u);
            // Plant a unique 12-token code pattern at offset 1234 (104K tokens before tail!)
            const int32_t pat[12] = {150001, 150002, 150003, 150004, 150005, 150006, 150007, 150008, 150009, 150010, 150011, 150012};
            for (int k = 0; k < 12; ++k) long_prompt[1234 + k] = pat[k];
            std::vector<int32_t> gen = {pat[0], pat[1], pat[2], pat[3]};
            hm::RollingNgramIndex idx;
            auto prop = idx.propose(long_prompt, gen, 8u, 3u, 8u);
            CHECK(prop.match_len == 4u);
            CHECK(prop.count == 8u);
            for (int k = 0; k < 8; ++k) CHECK(prop.tokens[k] == pat[4 + k]);

            std::printf("[Test 8] Wave 5 Decode Fusion & 128K N-gram: KDA-NG cos=%.7f | Burst4 greedy=EXACT | Rolling128K=%u/%u exact\n",
                        c_kda_ng, prop.count, 8u);
        }

        // --------------------------------------------------------------------
        // Test 9: Wave 5 Q8_0 Paged MLA KV & Windowed Standard FlashMLA Parity
        // --------------------------------------------------------------------
        {
            const uint32_t max_pages = 64u;
            const uint32_t num_mla_layers = 6u;
            const uint32_t mla_layer = 1u;
            const size_t q8_layer_bytes = 41984u;
            const float scale = 1.0f / std::sqrt(192.0f);
            const float rope_theta = 6000000.0f;

            id<MTLBuffer> b_kv_bf16 = make_buf(dev, size_t(max_pages) * num_mla_layers * 64u * 576u * 2u);
            id<MTLBuffer> b_kv_q8   = make_buf(dev, size_t(max_pages) * num_mla_layers * q8_layer_bytes);
            id<MTLBuffer> b_pt      = make_buf(dev, max_pages * sizeof(int32_t));
            id<MTLBuffer> b_qkv_a   = make_buf(dev, 600u * 832u * 2u);
            id<MTLBuffer> b_qa_w    = make_buf(dev, 256u * 2u);
            id<MTLBuffer> b_kva_w   = make_buf(dev, 512u * 2u);
            id<MTLBuffer> b_pos     = make_buf(dev, 3600u * sizeof(int32_t));
            id<MTLBuffer> b_sids    = make_buf(dev, 3600u * sizeof(int32_t));
            id<MTLBuffer> b_qa_out1 = make_buf(dev, 600u * 256u * 2u);
            id<MTLBuffer> b_qa_out2 = make_buf(dev, 600u * 256u * 2u);
            id<MTLBuffer> b_qb      = make_buf(dev, 600u * 3072u * 2u);
            id<MTLBuffer> b_qlat    = make_buf(dev, 600u * 9216u * 2u);
            id<MTLBuffer> b_olat    = make_buf(dev, 600u * 8192u * 2u);
            id<MTLBuffer> b_g       = make_buf(dev, 600u * 16u * 2u);
            id<MTLBuffer> b_wukt    = make_buf(dev, 16u * 512u * 128u * 2u);
            id<MTLBuffer> b_wuv     = make_buf(dev, 16u * 128u * 512u * 2u);
            id<MTLBuffer> b_po      = make_buf(dev, 32ull * 1024ull * 1024ull);
            id<MTLBuffer> b_pml     = make_buf(dev, 512ull * 1024ull);
            id<MTLBuffer> b_scr     = make_buf(dev, 30ull * 1024ull * 1024ull);
            id<MTLBuffer> b_og_ref  = make_buf(dev, 600u * 2048u * 2u);
            id<MTLBuffer> b_og_q8   = make_buf(dev, 600u * 2048u * 2u);
            id<MTLBuffer> b_lens    = make_buf(dev, 4u);

            std::normal_distribution<float> nd(0.0f, 0.25f);
            auto fill_bf16 = [&](id<MTLBuffer> b, size_t n, float sc_val = 1.0f) {
                auto* p = static_cast<uint16_t*>(b.contents);
                for (size_t i = 0; i < n; ++i) p[i] = f_to_bf16(nd(rng) * sc_val);
            };
            auto* ptp = static_cast<int32_t*>(b_pt.contents);
            for (uint32_t p = 0; p < max_pages; ++p) ptp[p] = int32_t((p * 11u + 5u) % max_pages);
            fill_bf16(b_qa_w, 256u, 1.0f);
            fill_bf16(b_kva_w, 512u, 1.0f);
            fill_bf16(b_qb, 600u * 3072u, 1.0f);
            fill_bf16(b_g, 600u * 16u, 1.0f);
            fill_bf16(b_wukt, 16u * 512u * 128u, 0.2f);
            fill_bf16(b_wuv, 16u * 128u * 512u, 0.2f);

            auto wrap_t = [](id<MTLBuffer> b) {
                hm::LoadedTensor t{};
                t.mtl_buffer_raw = (__bridge void*)b;
                t.data_offset = 0;
                return t;
            };
            auto t_qa = wrap_t(b_qa_w), t_kva = wrap_t(b_kva_w),
                 t_wukt = wrap_t(b_wukt), t_wuv = wrap_t(b_wuv);

            // Populate 3550 tokens into BOTH BF16 kv_pool and Q8_0 kv_pool via prep kernels!
            const uint32_t total_kv = 3550u;
            for (uint32_t base = 0u; base < total_kv; base += 600u) {
                const uint32_t chunk = std::min<uint32_t>(600u, total_kv - base);
                fill_bf16(b_qkv_a, size_t(chunk) * 832u, 1.0f);
                for (uint32_t i = 0; i < chunk; ++i) {
                    static_cast<int32_t*>(b_pos.contents)[i] = int32_t(base + i);
                    static_cast<int32_t*>(b_sids.contents)[i] = 0;
                }
                run_cb(queue, ^(id<MTLComputeCommandEncoder> enc) {
                    kd.encode_mla_prep_kv_q(
                        (__bridge void*)enc, (__bridge void*)b_qkv_a, 0, t_qa, t_kva,
                        (__bridge void*)b_pos, 0, (__bridge void*)b_sids, 0, (__bridge void*)b_pt, 0,
                        (__bridge void*)b_qa_out1, 0, (__bridge void*)b_kv_bf16, 0,
                        chunk, mla_layer, num_mla_layers, max_pages, rope_theta, 1e-6f);
                    kd.encode_mla_prep_kv_q_q8(
                        (__bridge void*)enc, (__bridge void*)b_qkv_a, 0, t_qa, t_kva,
                        (__bridge void*)b_pos, 0, (__bridge void*)b_sids, 0, (__bridge void*)b_pt, 0,
                        (__bridge void*)b_qa_out2, 0, (__bridge void*)b_kv_q8, 0,
                        chunk, mla_layer, num_mla_layers, max_pages, rope_theta, 1e-6f);
                });
                CHECK(std::memcmp(b_qa_out1.contents, b_qa_out2.contents, size_t(chunk) * 256u * 2u) == 0);
            }

            auto read_bf16_vec = [](id<MTLBuffer> b, size_t n) {
                std::vector<float> v(n);
                const auto* p = static_cast<const uint16_t*>(b.contents);
                for (size_t i = 0; i < n; ++i) v[i] = bf16_to_f(p[i]);
                return v;
            };

            // (9a) Q8_0 Split-K Decode (seq=3550) vs BF16 Split-K Decode
            static_cast<int32_t*>(b_pos.contents)[0] = 3549;
            static_cast<int32_t*>(b_sids.contents)[0] = 0;
            static_cast<int32_t*>(b_lens.contents)[0] = 3550;
            run_cb(queue, ^(id<MTLComputeCommandEncoder> enc) {
                kd.encode_mla_q_rope_absorb(
                    (__bridge void*)enc, (__bridge void*)b_qb, 0, t_wukt,
                    (__bridge void*)b_pos, 0, (__bridge void*)b_qlat, 0, 1u, rope_theta);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                kd.encode_mla_latent_decode_nax_out_gate(
                    (__bridge void*)enc, (__bridge void*)b_qlat, 0, (__bridge void*)b_kv_bf16, 0,
                    (__bridge void*)b_lens, 0, (__bridge void*)b_sids, 0, (__bridge void*)b_pt, 0,
                    (__bridge void*)b_po, 0, (__bridge void*)b_pml, 0,
                    t_wuv, (__bridge void*)b_g, 0, (__bridge void*)b_og_ref, 0,
                    1u, 3550u, mla_layer, num_mla_layers, max_pages, scale, 100u);
            });
            run_cb(queue, ^(id<MTLComputeCommandEncoder> enc) {
                kd.encode_mla_latent_decode_nax_out_gate_q8(
                    (__bridge void*)enc, (__bridge void*)b_qlat, 0, (__bridge void*)b_kv_q8, 0,
                    (__bridge void*)b_lens, 0, (__bridge void*)b_sids, 0, (__bridge void*)b_pt, 0,
                    (__bridge void*)b_po, 0, (__bridge void*)b_pml, 0,
                    t_wuv, (__bridge void*)b_g, 0, (__bridge void*)b_og_q8, 0,
                    1u, 3550u, mla_layer, num_mla_layers, max_pages, scale, 160u);
            });
            double c_q8_dec = cosine_sim(read_bf16_vec(b_og_ref, 2048u), read_bf16_vec(b_og_q8, 2048u));
            CHECK(c_q8_dec > 0.9998);

            // (9b) Q8_0 Spec Verify Out-Gate (M=9, past=3541) vs BF16 Prefill+OutProjGate
            for (uint32_t i = 0; i < 9u; ++i) static_cast<int32_t*>(b_pos.contents)[i] = int32_t(3541u + i);
            run_cb(queue, ^(id<MTLComputeCommandEncoder> enc) {
                kd.encode_mla_q_rope_absorb(
                    (__bridge void*)enc, (__bridge void*)b_qb, 0, t_wukt,
                    (__bridge void*)b_pos, 0, (__bridge void*)b_qlat, 0, 9u, rope_theta);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                kd.encode_mla_latent_prefill(
                    (__bridge void*)enc, (__bridge void*)b_qlat, 0, (__bridge void*)b_kv_bf16, 0,
                    (__bridge void*)b_pt, 0, (__bridge void*)b_olat, 0,
                    9u, 3541u, 0u, mla_layer, num_mla_layers, max_pages, scale);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                kd.encode_mla_out_proj_gate(
                    (__bridge void*)enc, (__bridge void*)b_olat, 0, t_wuv,
                    (__bridge void*)b_g, 0, (__bridge void*)b_og_ref, 0, 9u);
            });
            run_cb(queue, ^(id<MTLComputeCommandEncoder> enc) {
                kd.encode_mla_spec_verify_out_gate_q8(
                    (__bridge void*)enc, (__bridge void*)b_qlat, 0, (__bridge void*)b_kv_q8, 0,
                    (__bridge void*)b_pt, 0, (__bridge void*)b_olat, 0,
                    (__bridge void*)b_po, 0, 16ull * 1024ull * 1024ull, (__bridge void*)b_pml, 0,
                    t_wuv, (__bridge void*)b_g, 0, (__bridge void*)b_og_q8, 0,
                    9u, 3541u, 0u, mla_layer, num_mla_layers, max_pages, scale);
            });
            double c_q8_spec = cosine_sim(read_bf16_vec(b_og_ref, 9u * 2048u), read_bf16_vec(b_og_q8, 9u * 2048u));
            CHECK(c_q8_spec > 0.9998);

            // (9c) Windowed Standard FlashMLA (M=537, past=3013 -> 2 unaligned windows!) vs BF16 Absorbed Ref
            const uint32_t m_win = 537u, past_win = 3013u;
            for (uint32_t i = 0; i < m_win; ++i) static_cast<int32_t*>(b_pos.contents)[i] = int32_t(past_win + i);
            run_cb(queue, ^(id<MTLComputeCommandEncoder> enc) {
                kd.encode_mla_q_rope_absorb(
                    (__bridge void*)enc, (__bridge void*)b_qb, 0, t_wukt,
                    (__bridge void*)b_pos, 0, (__bridge void*)b_qlat, 0, m_win, rope_theta);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                kd.encode_mla_latent_prefill_nax(
                    (__bridge void*)enc, (__bridge void*)b_qlat, 0, (__bridge void*)b_kv_bf16, 0,
                    (__bridge void*)b_pt, 0, (__bridge void*)b_olat, 0,
                    (__bridge void*)b_scr, 0, (__bridge void*)b_po, 0, 32ull * 1024ull * 1024ull,
                    (__bridge void*)b_pml, 0, m_win, past_win, 0u, mla_layer, num_mla_layers, max_pages, scale);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                kd.encode_mla_out_proj_gate(
                    (__bridge void*)enc, (__bridge void*)b_olat, 0, t_wuv,
                    (__bridge void*)b_g, 0, (__bridge void*)b_og_ref, 0, m_win);
            });
            run_cb(queue, ^(id<MTLComputeCommandEncoder> enc) {
                kd.encode_mla_flash_prefill_std_win_q8(
                    (__bridge void*)enc, (__bridge void*)b_kv_q8, 0, (__bridge void*)b_pt, 0,
                    t_wukt, t_wuv, (__bridge void*)b_qb, 0, (__bridge void*)b_pos, 0,
                    (__bridge void*)b_g, 0, (__bridge void*)b_qlat, 0,
                    (__bridge void*)b_scr, 0, (__bridge void*)b_po, 0,
                    (__bridge void*)b_og_q8, 0,
                    m_win, past_win, 0u, mla_layer, num_mla_layers, max_pages, scale, rope_theta);
            });
            double c_std_win = cosine_sim(read_bf16_vec(b_og_ref, size_t(m_win) * 2048u),
                                          read_bf16_vec(b_og_q8, size_t(m_win) * 2048u));
            CHECK(c_std_win > 0.9998);

            std::printf("[Test 9] Wave 5 Q8_0 MLA & Std-Win FlashMLA: Decode(3550)=%.7f | Spec(M=9)=%.7f | StdWin(537+3013)=%.7f\n",
                        c_q8_dec, c_q8_spec, c_std_win);
        }

        std::printf("[test_bailing_kernels] ALL 9 KERNEL SUITES PASSED ON M5 MAX SILICON!\n");
    }
    return 0;
}
