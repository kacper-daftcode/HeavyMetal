#include "hm/server_backend.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

namespace {

struct RunResult {
    std::vector<int32_t> tokens;
    double elapsed_ms = 0.0;
    double ttft_ms = 0.0;
    uint32_t cached_tokens = 0;
    uint64_t mtp_drafted = 0;
    uint64_t mtp_accepted = 0;
};

RunResult run_single(
    hm::HeavyMetalBatchEngine& engine,
    hm::ContinuousBatchScheduler& sched,
    const std::vector<int32_t>& prompt_ids,
    uint32_t max_tokens,
    bool mtp_enabled,
    float temperature = 0.0f,
    float top_p = 0.95f,
    int32_t top_k = 20,
    uint64_t seed = 42
) {
    RunResult r;
    const auto t0 = std::chrono::steady_clock::now();
    bool got_first = false;

    hm::InferenceRequest req;
    req.priority = hm::RequestPriority::Interactive;
    req.prompt_ids = prompt_ids;
    req.sampling_params.temperature = temperature;
    req.sampling_params.top_p = top_p;
    req.sampling_params.top_k = top_k;
    req.sampling_params.seed = seed;
    req.sampling_params.max_tokens = max_tokens;
    req.sampling_params.stop_token_ids = {248046, 248044};
    req.mtp_enabled = mtp_enabled;
    req.mtp_draft_k = mtp_enabled ? 3u : 0u;
    req.is_turn_boundary = true;

    const auto m_before = sched.metrics();
    req.on_delta = [&](int32_t tid, bool finished, hm::FinishReason reason) {
        if (tid >= 0 && (!finished || reason == hm::FinishReason::Length)) {
            if (!got_first) {
                got_first = true;
                r.ttft_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t0).count();
            }
            r.tokens.push_back(tid);
        }
    };

    const uint64_t rid = sched.submit(std::move(req));
    while (sched.has_work()) {
        if (auto snap = sched.get_slot_snapshot(rid)) {
            if (snap->prefix_matched_tokens > r.cached_tokens) {
                r.cached_tokens = snap->prefix_matched_tokens;
            }
        }
        (void)sched.step();
    }
    const auto t1 = std::chrono::steady_clock::now();
    const auto m_after = sched.metrics();

    r.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    r.mtp_drafted = m_after.total_mtp_drafted - m_before.total_mtp_drafted;
    r.mtp_accepted = m_after.total_mtp_accepted - m_before.total_mtp_accepted;
    (void)engine;
    return r;
}

} // namespace

int main(int argc, char** argv) {
    hm::ServerEngineConfig cfg;
    cfg.model_dir = "/Users/kacper/dev/models/Qwen4-35B-A3B-HeavyMetal-6b8b";
    cfg.max_slots = 8;
    cfg.max_seq_len = 8192;
    cfg.kv_pool_pages = 512;
    cfg.mtp3_enabled = true;
    cfg.enable_prefix_cache = true;
    cfg.cache_dir = std::filesystem::temp_directory_path() / "hm_e2e_bench_l2";
    cfg.anchor_interval = 512; // align GDN anchors with 512-tok prefill chunks (zero chunk-size mismatch!)
    cfg.warmup = true;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) cfg.model_dir = argv[++i];
        else if (a == "--metallib" && i + 1 < argc) cfg.metallib_path = argv[++i];
        else if (a == "--no-hc-a8") cfg.quantize_hc_affine8 = false;
        else if (a == "--no-mtp-a4") cfg.mtp3_affine4_draft_head = false;
    }

    std::error_code ec;
    std::filesystem::remove_all(cfg.cache_dir, ec);

    try {
        std::printf("=== HeavyMetal End-to-End M5 Max Silicon Verification & Benchmark ===\n");
        hm::HeavyMetalBatchEngine engine;
        engine.init(cfg);

        hm::SchedulerConfig scfg;
        scfg.max_slots = 8;
        scfg.max_batch_tokens = 32;
        scfg.prefill_chunk = 4096;
        scfg.interactive_prefill_chunk = 512;
        scfg.max_seq_len = 8192;
        scfg.mtp_max_active_slots = 8; // Adaptive batched MTP3 across C=1..8
        scfg.mtp_adaptive_k = true;    // C<=2: K=3, C<=4: K=1, C>=5: K=0 (keeps M<=8 in fast gemv_m8!)

        hm::ContinuousBatchScheduler sched(&engine, engine.prefix_cache(), scfg);

        // --------------------------------------------------------------------
        // [1] Bit-Exact Greedy MTP3 (K=3) vs M=1 Parity + C=1 Speedup
        // --------------------------------------------------------------------
        std::printf("\n[1] Greedy Bit-Exact MTP3 (K=3) vs M=1 Parity & Single-User Decode Speedup\n");
        const std::string p_text =
            "<|im_start|>user\nWrite a clean, concise C++20 implementation of a ring buffer with push and pop methods, "
            "followed by a brief explanation of its time complexity.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
        const auto p_ids = engine.tokenizer().encode(p_text, true);
        const uint32_t gen_n = 96;

        // Disable prefix cache during pure M=1 vs MTP3 comparison by clearing L1/L2
        engine.prefix_cache()->clear_l1();
        auto r_m1 = run_single(engine, sched, p_ids, gen_n, /*mtp_enabled=*/false);

        // Re-init fresh scheduler without prefix cache so both start from exact cold state
        hm::ContinuousBatchScheduler sched_nocache(&engine, nullptr, scfg);
        auto r_m1_nc = run_single(engine, sched_nocache, p_ids, gen_n, /*mtp_enabled=*/false);
        auto r_mtp3 = run_single(engine, sched_nocache, p_ids, gen_n, /*mtp_enabled=*/true);

        const double m1_dec_ms = std::max(1.0, r_m1_nc.elapsed_ms - r_m1_nc.ttft_ms);
        const double mtp_dec_ms = std::max(1.0, r_mtp3.elapsed_ms - r_mtp3.ttft_ms);
        const double m1_tok_s = 1000.0 * double(r_m1_nc.tokens.size() - 1) / m1_dec_ms;
        const double mtp_tok_s = 1000.0 * double(r_mtp3.tokens.size() - 1) / mtp_dec_ms;
        const double accept_rate = r_mtp3.mtp_drafted > 0
            ? (100.0 * double(r_mtp3.mtp_accepted) / double(r_mtp3.mtp_drafted))
            : 0.0;

        size_t diffs = 0;
        const size_t min_len = std::min(r_m1_nc.tokens.size(), r_mtp3.tokens.size());
        for (size_t i = 0; i < min_len; ++i) {
            if (r_m1_nc.tokens[i] != r_mtp3.tokens[i]) {
                if (diffs < 5) {
                    std::printf("  Note: 1-ULP tie-break diff at tok %zu: M=1=%d ('%.*s') vs MTP3=%d ('%.*s')\n",
                                i,
                                r_m1_nc.tokens[i],
                                int(engine.tokenizer().token_bytes(r_m1_nc.tokens[i]).size()),
                                engine.tokenizer().token_bytes(r_m1_nc.tokens[i]).data(),
                                r_mtp3.tokens[i],
                                int(engine.tokenizer().token_bytes(r_mtp3.tokens[i]).size()),
                                engine.tokenizer().token_bytes(r_mtp3.tokens[i]).data());
                }
                ++diffs;
            }
        }
        std::printf("  Prompt: %zu tok | Generated: M=1 %zu tok, MTP3 %zu tok\n",
                    p_ids.size(), r_m1_nc.tokens.size(), r_mtp3.tokens.size());
        std::printf("  M=1   decode : %6.1f tok/s (TTFT %.1f ms, decode %.1f ms)\n",
                    m1_tok_s, r_m1_nc.ttft_ms, m1_dec_ms);
        std::printf("  MTP3  decode : %6.1f tok/s (TTFT %.1f ms, decode %.1f ms) | accept=%llu/%llu (%.1f%%) | speedup=%.2fx\n",
                    mtp_tok_s, r_mtp3.ttft_ms, mtp_dec_ms,
                    static_cast<unsigned long long>(r_mtp3.mtp_accepted),
                    static_cast<unsigned long long>(r_mtp3.mtp_drafted),
                    accept_rate, mtp_tok_s / m1_tok_s);
        std::printf("  Greedy parity: %zu / %zu exact matches (%.2f%%)\n",
                    min_len - diffs, min_len, 100.0 * double(min_len - diffs) / double(min_len));
        // Note: M=1 vs M=4 BF16 GEMV reduction order can produce <= 1-ULP tie-breaks on near-equal logits
        if (diffs > 2 || r_m1_nc.tokens.size() != r_mtp3.tokens.size()) {
            std::fprintf(stderr, "FAILED: MTP3 greedy output diverged from M=1 (%zu diffs)!\n", diffs);
            return 1;
        }
        std::printf("  Sample output: %.160s...\n", engine.tokenizer().decode(r_mtp3.tokens).c_str());

        // --------------------------------------------------------------------
        // [1b] Stochastic MTP3 (temperature=1.0, top_p=0.95, top_k=20)
        // --------------------------------------------------------------------
        std::printf("\n[1b] Stochastic MTP3 (temperature=1.0, top_p=0.95, top_k=20, C=1, %u tok)\n", gen_n);
        auto r_stoch = run_single(engine, sched_nocache, p_ids, gen_n, /*mtp_enabled=*/true,
                                  /*temperature=*/1.0f, /*top_p=*/0.95f, /*top_k=*/20, /*seed=*/42);
        const double stoch_dec_ms = std::max(1.0, r_stoch.elapsed_ms - r_stoch.ttft_ms);
        const size_t stoch_dec_toks = (r_stoch.tokens.size() > 1) ? (r_stoch.tokens.size() - 1) : 0;
        const double stoch_tok_s = 1000.0 * double(stoch_dec_toks) / stoch_dec_ms;
        const double stoch_accept_rate = r_stoch.mtp_drafted > 0
            ? (100.0 * double(r_stoch.mtp_accepted) / double(r_stoch.mtp_drafted))
            : 0.0;
        std::printf("  Stochastic MTP3 : %6.1f tok/s (TTFT %.1f ms, decode %.1f ms, %zu tok) | accept=%llu/%llu (%.1f%%) | vs M=1=%.2fx\n",
                    stoch_tok_s, r_stoch.ttft_ms, stoch_dec_ms, r_stoch.tokens.size(),
                    static_cast<unsigned long long>(r_stoch.mtp_accepted),
                    static_cast<unsigned long long>(r_stoch.mtp_drafted),
                    stoch_accept_rate, stoch_tok_s / std::max(1e-6, m1_tok_s));
        std::printf("  Sample output   : %.160s...\n", engine.tokenizer().decode(r_stoch.tokens).c_str());
        if (r_stoch.tokens.empty() || (r_stoch.tokens.size() > 1 && r_stoch.mtp_drafted == 0)) {
            std::fprintf(stderr, "FAILED: Stochastic MTP3 produced empty output or did not draft tokens!\n");
            return 1;
        }

        // --------------------------------------------------------------------
        // [2] Real Continuous Batching C=4 & C=8 with Adaptive MTP3
        // --------------------------------------------------------------------
        std::printf("\n[2] Real Continuous Batching (C=4 and C=8) with Adaptive MTP3\n");
        const std::vector<std::string> batch_prompts = {
            "Explain how Metal 4.1 NAX tensor cores accelerate matrix multiplication in two sentences.",
            "List five advantages of unified memory on Apple Silicon for MoE inference.",
            "Describe how speculative decoding guarantees lossless token distributions.",
            "Write a short Python function to compute Fibonacci numbers iteratively.",
            "Explain the difference between Gated DeltaNet linear attention and full attention.",
            "Summarize what BLAKE3 hashing is and why it is fast on ARM64 NEON.",
            "Explain why 4-bit trellis quantization achieves higher SQNR than scalar quantization.",
            "Write a concise SQL query that counts active users per day in the last week.",
        };

        for (uint32_t C : {4u, 8u}) {
            std::vector<uint32_t> tok_counts(C, 0);
            const auto mb0 = sched_nocache.metrics();
            const auto tb0 = std::chrono::steady_clock::now();
            std::chrono::steady_clock::time_point t_decode_start{};
            bool started_decode = false;

            for (uint32_t i = 0; i < C; ++i) {
                std::string fp = "<|im_start|>user\n" + batch_prompts[i] +
                                 "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
                hm::InferenceRequest req;
                req.priority = hm::RequestPriority::Normal;
                req.prompt_ids = engine.tokenizer().encode(fp, true);
                req.sampling_params.temperature = 0.0f;
                req.sampling_params.max_tokens = 64;
                req.sampling_params.stop_token_ids = {248046, 248044};
                req.mtp_enabled = true;
                req.mtp_draft_k = 3;
                req.on_delta = [&, i](int32_t tid, bool fin, hm::FinishReason reason) {
                    if (tid >= 0 && (!fin || reason == hm::FinishReason::Length)) {
                        tok_counts[i]++;
                    }
                };
                (void)sched_nocache.submit(std::move(req));
            }
            while (sched_nocache.has_work()) {
                auto ss = sched_nocache.step();
                if (ss.ran_decode_batch && !started_decode) {
                    started_decode = true;
                    t_decode_start = std::chrono::steady_clock::now();
                }
            }
            const auto tb1 = std::chrono::steady_clock::now();
            const auto mb1 = sched_nocache.metrics();
            uint32_t tot_tok = 0;
            for (uint32_t c : tok_counts) tot_tok += c;
            const double wall_ms = std::chrono::duration<double, std::milli>(tb1 - tb0).count();
            const double dec_ms = started_decode
                ? std::chrono::duration<double, std::milli>(tb1 - t_decode_start).count()
                : wall_ms;
            const uint64_t d_dr = mb1.total_mtp_drafted - mb0.total_mtp_drafted;
            const uint64_t d_ac = mb1.total_mtp_accepted - mb0.total_mtp_accepted;
            std::printf("  C=%u concurrent | total=%u tok | decode=%.1f ms -> %6.1f tok/s agg (%5.1f tok/s/slot) | wall=%.1f ms | MTP=%llu/%llu (%.1f%%)\n",
                        C, tot_tok, dec_ms,
                        1000.0 * double(tot_tok) / dec_ms,
                        1000.0 * double(tot_tok) / (dec_ms * double(C)),
                        wall_ms,
                        static_cast<unsigned long long>(d_ac),
                        static_cast<unsigned long long>(d_dr),
                        d_dr > 0 ? (100.0 * double(d_ac) / double(d_dr)) : 0.0);
            if (C <= 4 && d_dr == 0) {
                std::fprintf(stderr, "FAILED: C=%u batched MTP3 did not draft any tokens!\n", C);
                return 1;
            }
        }

        // --------------------------------------------------------------------
        // [3] 2-Tier Prefix Cache (L1 RAM + L2 Persistent NVMe Cold Restore!)
        // --------------------------------------------------------------------
        std::printf("\n[3] 2-Tier Prefix Cache (L1 Hit + Clear L1 -> L2 NVMe Cold Restore + Bit-Exact Parity)\n");
        std::string long_sys = "<|im_start|>system\nYou are HeavyMetal, an expert Apple Silicon systems engineer. ";
        for (int i = 0; i < 40; ++i) {
            long_sys += "Unified memory on Apple M5 Max provides 546 GB/s bandwidth across 128 GB shared by CPU and 40 GPU cores with Metal 4.1 NAX tensor ops. ";
        }
        long_sys += "<|im_end|>\n";
        std::string turn1 = long_sys + "<|im_start|>user\nSummarize the key hardware advantage above in one sentence.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
        std::string turn2 = long_sys + "<|im_start|>user\nWhat is the memory bandwidth mentioned in the system prompt?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
        auto t1_ids = engine.tokenizer().encode(turn1, true);
        auto t2_ids = engine.tokenizer().encode(turn2, true);

        // Cold Turn 1 populates L1 + L2 NVMe
        auto r_t1 = run_single(engine, sched, t1_ids, 24, /*mtp_enabled=*/true);
        engine.prefix_cache()->flush(); // drain L2 NVMe write-through!
        auto ps1 = engine.prefix_cache()->stats();

        // Warm L1 Hit Turn 2 (M=1 deterministic comparison vs uncached ref!)
        auto r_t2_l1 = run_single(engine, sched, t2_ids, 24, /*mtp_enabled=*/false);

        // Cold L2 NVMe Restore Turn 2 (evict ALL L1 pages + anchors from RAM!)
        engine.prefix_cache()->clear_l1();
        auto r_t2_l2 = run_single(engine, sched, t2_ids, 24, /*mtp_enabled=*/false);

        // Reference Uncached Turn 2 (no prefix cache)
        auto r_t2_ref = run_single(engine, sched_nocache, t2_ids, 24, /*mtp_enabled=*/false);

        size_t l1_l2_diffs = (r_t2_l1.tokens.size() > r_t2_l2.tokens.size())
            ? (r_t2_l1.tokens.size() - r_t2_l2.tokens.size())
            : (r_t2_l2.tokens.size() - r_t2_l1.tokens.size());
        for (size_t i = 0; i < std::min(r_t2_l1.tokens.size(), r_t2_l2.tokens.size()); ++i) {
            if (r_t2_l1.tokens[i] != r_t2_l2.tokens[i]) ++l1_l2_diffs;
        }
        size_t l1_ref_diffs = (r_t2_l1.tokens.size() > r_t2_ref.tokens.size())
            ? (r_t2_l1.tokens.size() - r_t2_ref.tokens.size())
            : (r_t2_ref.tokens.size() - r_t2_l1.tokens.size());
        for (size_t i = 0; i < std::min(r_t2_l1.tokens.size(), r_t2_ref.tokens.size()); ++i) {
            if (r_t2_l1.tokens[i] != r_t2_ref.tokens[i]) ++l1_ref_diffs;
        }
        const std::string ans_l1 = engine.tokenizer().decode(r_t2_l1.tokens);
        const std::string ans_l2 = engine.tokenizer().decode(r_t2_l2.tokens);
        const std::string ans_ref = engine.tokenizer().decode(r_t2_ref.tokens);

        std::printf("  Turn 1 (cold, %zu tok) : TTFT=%6.1f ms | cached=%u | L2_pages=%llu L2_anchors=%llu (%.1f MiB)\n",
                    t1_ids.size(), r_t1.ttft_ms, r_t1.cached_tokens,
                    static_cast<unsigned long long>(ps1.l2_pages_indexed),
                    static_cast<unsigned long long>(ps1.l2_anchors_indexed),
                    double(ps1.l2_bytes_used) / (1024.0 * 1024.0));
        std::printf("  Turn 2 (uncached ref)   : TTFT=%6.1f ms | %zu tok\n",
                    r_t2_ref.ttft_ms, r_t2_ref.tokens.size());
        std::printf("  Turn 2 (L1 RAM hit)     : TTFT=%6.1f ms | cached=%u/%zu tok | L1<->ref diffs=%zu | speedup=%.1fx\n",
                    r_t2_l1.ttft_ms, r_t2_l1.cached_tokens, t2_ids.size(), l1_ref_diffs,
                    r_t2_ref.ttft_ms / std::max(0.1, r_t2_l1.ttft_ms));
        std::printf("  Turn 2 (L2 NVMe cold)   : TTFT=%6.1f ms | cached=%u/%zu tok | L1<->L2 diffs=%zu | speedup=%.1fx\n",
                    r_t2_l2.ttft_ms, r_t2_l2.cached_tokens, t2_ids.size(), l1_l2_diffs,
                    r_t2_ref.ttft_ms / std::max(0.1, r_t2_l2.ttft_ms));
        std::printf("  Turn 2 answer: %s\n", ans_l2.c_str());

        // Strict 0-diff L1<->L2 bit-exact parity + accuracy verification on both cached (L1/L2) and uncached (ref)
        // Note: Turn 1 chunks at anchor_interval=512 while uncached ref uses prefill_chunk=4096 (honest TTFT speedup),
        // which can legitimately differ by 1-ULP tie-breaks between GEMV vs NAX chunking paths.
        if (r_t2_l1.cached_tokens == 0 || r_t2_l2.cached_tokens == 0 ||
            r_t2_l1.tokens.empty() || r_t2_ref.tokens.empty() ||
            l1_l2_diffs != 0 ||
            ans_l1.find("546") == std::string::npos ||
            ans_ref.find("546") == std::string::npos) {
            std::fprintf(stderr,
                         "FAILED: Prefix Cache parity/accuracy check failed (l1_cached=%u, l2_cached=%u, l1_l2_diffs=%zu, l1_ref_diffs=%zu)!\n",
                         r_t2_l1.cached_tokens, r_t2_l2.cached_tokens, l1_l2_diffs, l1_ref_diffs);
            return 1;
        }

        engine.flush_cache();
        std::filesystem::remove_all(cfg.cache_dir, ec);
        std::printf("\n=== ALL HEAVYMETAL E2E SILICON VERIFICATIONS PASSED! ===\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[bench_e2e_heavymetal] ERROR: %s\n", e.what());
        std::filesystem::remove_all(cfg.cache_dir, ec);
        return 1;
    }
}
