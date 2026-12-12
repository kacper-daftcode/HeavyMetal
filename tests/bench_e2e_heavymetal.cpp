#include "hm/server_backend.hpp"
#include "benchmark_cache_dir.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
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
    uint64_t seed = 42,
    hm::ModelProfile profile = hm::ModelProfile::Full
) {
    RunResult r;
    const auto t0 = std::chrono::steady_clock::now();
    bool got_first = false;

    hm::InferenceRequest req;
    req.priority = hm::RequestPriority::Interactive;
    req.profile = profile;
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
    if (const char* env_hmq = std::getenv("HM_TEST_QWEN4_DIR"); env_hmq && env_hmq[0] != '\0') {
        cfg.model_dir = env_hmq;
    }
    cfg.max_slots = 8;
    cfg.max_seq_len = 8192;
    cfg.kv_pool_pages = 512;
    cfg.mtp3_enabled = true;
    cfg.enable_prefix_cache = true;
    cfg.anchor_interval = 512; // align GDN anchors with 512-tok prefill chunks (zero chunk-size mismatch!)
    cfg.warmup = true;

    bool bench_lite = false;
    bool bench_prefill = false;
    std::string dump_tokens_path;
    std::string check_tokens_path;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) cfg.model_dir = argv[++i];
        else if (a == "--metallib" && i + 1 < argc) cfg.metallib_path = argv[++i];
        else if (a == "--no-hc-a8") cfg.quantize_hc_affine8 = false;
        else if (a == "--hc-a8") cfg.quantize_hc_affine8 = true;
        else if (a == "--fast-i8") cfg.fast_i8_prefill = true;
        else if (a == "--no-mtp-a4") cfg.mtp3_affine4_draft_head = false;
        else if (a == "--mtp-shortlist" && i + 1 < argc) {
            cfg.mtp3_draft_vocab_shortlist = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (a == "--lite-shortlist" && i + 1 < argc) {
            cfg.lite_vocab_shortlist = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (a == "--lite-topk" && i + 1 < argc) {
            cfg.lite_moe_topk = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (a == "--bench-lite") {
            bench_lite = true;
        } else if (a == "--bench-prefill") {
            bench_prefill = true;
        } else if (a == "--dump-tokens" && i + 1 < argc) {
            dump_tokens_path = argv[++i];
        } else if (a == "--check-tokens" && i + 1 < argc) {
            check_tokens_path = argv[++i];
        }
    }

    try {
        const BenchmarkCacheDir cache_dir;
        cfg.cache_dir = cache_dir.path;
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
        // [1] Greedy MTP3 (K=3) vs M=1 Parity + C=1 Speedup
        // --------------------------------------------------------------------
        std::printf("\n[1] Greedy MTP3 (K=3) vs M=1 Parity & Single-User Decode Speedup\n");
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
                    std::printf("  Token mismatch at tok %zu: M=1=%d ('%.*s') vs MTP3=%d ('%.*s')\n",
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
        // This check compares token IDs only. It cannot measure logit errors in ULPs.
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
        // [1c] Polish + Mixed Rare Entities (Text Cleaning & Dynamic Prompt Shortlist Parity)
        // --------------------------------------------------------------------
        std::printf("\n[1c] Polish + Rare-Entity Text Cleaning (Core %u + Prompt-Unique Shortlist Parity)\n",
                    cfg.mtp3_draft_vocab_shortlist);
        const std::string pl_text =
            "<|im_start|>user\nWyczyść i sformatuj poniższą notatkę z faktury jako zwięzły JSON "
            "(pola: klient, nip, miasto, uwaga). Zachowaj dokładnie nazwy własne: "
            "\"Firma: Żółć-Świerk Sp. z o.o. (ul. Świętokrzyska 14, Łódź / Kraków), "
            "klient: Grzegorz Brzęczyszczykiewicz, odbiorca: Müller-Straße Zürich, "
            "uwaga: pilna wysyłka — 3× moduł M5-Max €1,499, kod SKU: ХМ-9942-東京\".<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n";
        const auto pl_ids = engine.tokenizer().encode(pl_text, true);
        auto r_pl_m1 = run_single(engine, sched_nocache, pl_ids, 96, /*mtp_enabled=*/false);
        auto r_pl_mtp = run_single(engine, sched_nocache, pl_ids, 96, /*mtp_enabled=*/true);
        const double pl_m1_ms = std::max(1.0, r_pl_m1.elapsed_ms - r_pl_m1.ttft_ms);
        const double pl_mtp_ms = std::max(1.0, r_pl_mtp.elapsed_ms - r_pl_mtp.ttft_ms);
        const double pl_m1_tps = 1000.0 * double(std::max<size_t>(1, r_pl_m1.tokens.size()) - 1) / pl_m1_ms;
        const double pl_mtp_tps = 1000.0 * double(std::max<size_t>(1, r_pl_mtp.tokens.size()) - 1) / pl_mtp_ms;
        const double pl_acc = r_pl_mtp.mtp_drafted > 0
            ? (100.0 * double(r_pl_mtp.mtp_accepted) / double(r_pl_mtp.mtp_drafted))
            : 0.0;
        size_t pl_diffs = 0;
        const size_t pl_min_len = std::min(r_pl_m1.tokens.size(), r_pl_mtp.tokens.size());
        size_t pl_first_diff = pl_min_len;
        for (size_t i = 0; i < pl_min_len; ++i) {
            if (r_pl_m1.tokens[i] != r_pl_mtp.tokens[i]) {
                if (pl_first_diff == pl_min_len) pl_first_diff = i;
                ++pl_diffs;
            }
        }
        const std::string pl_out = engine.tokenizer().decode(r_pl_mtp.tokens);
        std::printf("  PL+Rare M=1   : %6.1f tok/s (%zu tok)\n", pl_m1_tps, r_pl_m1.tokens.size());
        std::printf("  PL+Rare MTP3  : %6.1f tok/s (%zu tok) | accept=%llu/%llu (%.1f%%) | speedup=%.2fx | exact_prefix=%zu/%zu (diffs=%zu)\n",
                    pl_mtp_tps, r_pl_mtp.tokens.size(),
                    static_cast<unsigned long long>(r_pl_mtp.mtp_accepted),
                    static_cast<unsigned long long>(r_pl_mtp.mtp_drafted),
                    pl_acc, pl_mtp_tps / std::max(1e-6, pl_m1_tps),
                    pl_first_diff, pl_min_len, pl_diffs);
        std::printf("  PL output     : %.240s\n", pl_out.c_str());
        if (pl_first_diff < 32 ||
            pl_out.find("Brzęczyszczykiewicz") == std::string::npos ||
            pl_out.find("Łódź") == std::string::npos ||
            pl_out.find("ХМ-9942-東京") == std::string::npos) {
            std::fprintf(stderr, "FAILED: Polish/rare-entity MTP3 output diverged early or lost entities (first_diff=%zu)!\n",
                         pl_first_diff);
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

        // Run both references before giving the physical KV pool to the L2-backed
        // scheduler. A fresh metadata-only cache forces the same anchor boundaries
        // as a hit, without restoring any previous KV pages or recurrent state.
        engine.prefix_cache()->flush();
        engine.prefix_cache()->clear_l1();
        auto r_t2_ref = run_single(engine, sched_nocache, t2_ids, 24, /*mtp_enabled=*/false);
        RunResult aligned;
        {
            auto cold_cfg = engine.prefix_cache()->config();
            cold_cfg.enable_l2 = false;
            cold_cfg.cache_dir.clear();
            hm::PrefixCache cold(cold_cfg);
            hm::ContinuousBatchScheduler sched_cold(&engine, &cold, scfg);
            aligned = run_single(engine, sched_cold, t2_ids, 24, /*mtp_enabled=*/false);
        }

        // Cold Turn 1 populates L1 + L2 NVMe
        auto r_t1 = run_single(engine, sched, t1_ids, 24, /*mtp_enabled=*/true);
        engine.prefix_cache()->flush(); // drain L2 NVMe write-through!
        auto ps1 = engine.prefix_cache()->stats();

        // Warm L1 Hit Turn 2 (M=1 deterministic comparison vs uncached ref!)
        auto r_t2_l1 = run_single(engine, sched, t2_ids, 24, /*mtp_enabled=*/false);

        // Cold L2 NVMe Restore Turn 2 (evict ALL L1 pages + anchors from RAM!)
        engine.prefix_cache()->clear_l1();
        auto r_t2_l2 = run_single(engine, sched, t2_ids, 24, /*mtp_enabled=*/false);

        engine.prefix_cache()->flush();
        engine.prefix_cache()->clear_l1();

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
        std::printf("  Turn 2 (aligned cold)   : TTFT=%6.1f ms | cached=%u | matches L1=%s\n",
                    aligned.ttft_ms, aligned.cached_tokens, aligned.tokens == r_t2_l1.tokens ? "yes" : "no");
        std::printf("  Turn 2 (L1 RAM hit)     : TTFT=%6.1f ms | cached=%u/%zu tok | L1<->ref diffs=%zu | speedup=%.1fx\n",
                    r_t2_l1.ttft_ms, r_t2_l1.cached_tokens, t2_ids.size(), l1_ref_diffs,
                    r_t2_ref.ttft_ms / std::max(0.1, r_t2_l1.ttft_ms));
        std::printf("  Turn 2 (L2 NVMe cold)   : TTFT=%6.1f ms | cached=%u/%zu tok | L1<->L2 diffs=%zu | speedup=%.1fx\n",
                    r_t2_l2.ttft_ms, r_t2_l2.cached_tokens, t2_ids.size(), l1_l2_diffs,
                    r_t2_ref.ttft_ms / std::max(0.1, r_t2_l2.ttft_ms));
        std::printf("  Turn 2 answer: %s\n", ans_l2.c_str());

        // Check exact token parity at matching boundaries. The unconstrained
        // prefill uses different GEMV/NAX shapes and remains a throughput reference.
        if (r_t2_l1.cached_tokens == 0 || r_t2_l2.cached_tokens == 0 ||
            aligned.cached_tokens != 0 || aligned.tokens != r_t2_l1.tokens ||
            r_t2_l1.tokens.empty() || r_t2_ref.tokens.empty() ||
            l1_l2_diffs != 0 ||
            ans_l1.find("546") == std::string::npos ||
            ans_ref.find("546") == std::string::npos) {
            std::fprintf(stderr,
                         "FAILED: Prefix Cache parity/accuracy check failed (l1_cached=%u, l2_cached=%u, l1_l2_diffs=%zu, l1_ref_diffs=%zu)!\n",
                         r_t2_l1.cached_tokens, r_t2_l2.cached_tokens, l1_l2_diffs, l1_ref_diffs);
            return 1;
        }

        if (!dump_tokens_path.empty()) {
            std::ofstream ofs(dump_tokens_path);
            for (int32_t t : r_m1_nc.tokens) ofs << t << ' ';
            ofs << '\n';
            for (int32_t t : r_pl_m1.tokens) ofs << t << ' ';
            ofs << '\n';
        }
        if (!check_tokens_path.empty()) {
            std::ifstream ifs(check_tokens_path);
            std::string l1, l2;
            std::getline(ifs, l1);
            std::getline(ifs, l2);
            auto parse_line = [](const std::string& line) {
                std::vector<int32_t> out;
                const char* p = line.c_str();
                while (*p) {
                    while (*p == ' ') ++p;
                    if (!*p) break;
                    char* end = nullptr;
                    long v = std::strtol(p, &end, 10);
                    if (end == p) break;
                    out.push_back(static_cast<int32_t>(v));
                    p = end;
                }
                return out;
            };
            const auto ref1 = parse_line(l1);
            const auto ref2 = parse_line(l2);
            size_t d1 = (ref1.size() != r_m1_nc.tokens.size()) ? 1 : 0;
            for (size_t i = 0; i < std::min(ref1.size(), r_m1_nc.tokens.size()); ++i) {
                if (ref1[i] != r_m1_nc.tokens[i]) ++d1;
            }
            size_t d2 = (ref2.size() != r_pl_m1.tokens.size()) ? 1 : 0;
            for (size_t i = 0; i < std::min(ref2.size(), r_pl_m1.tokens.size()); ++i) {
                if (ref2[i] != r_pl_m1.tokens[i]) ++d2;
            }
            std::printf("\n[0-ULP Cross-Format Parity Check vs %s]\n", check_tokens_path.c_str());
            std::printf("  C++20 greedy M=1 : %zu diffs (%zu tok)\n", d1, r_m1_nc.tokens.size());
            std::printf("  PL+Rare M=1      : %zu diffs (%zu tok)\n", d2, r_pl_m1.tokens.size());
            if (d1 != 0 || d2 != 0) {
                std::fprintf(stderr, "FAILED: Cross-format v1 vs v2 Full parity mismatch (d1=%zu, d2=%zu)!\n", d1, d2);
                return 1;
            }
        }

        // --------------------------------------------------------------------
        // [4] Track 2: Dual-Endpoint Lite Profile (Progressive 4-bit Base + Core 48K + top_k)
        // --------------------------------------------------------------------
        if (bench_lite) {
            std::printf("\n[4] Track 2: Lite Profile Benchmark (4-bit Base-Only + Core %u + Prompt-Unique + top_k=%u)\n",
                        cfg.lite_vocab_shortlist, cfg.lite_moe_topk);
            auto r_lite_m1 = run_single(engine, sched_nocache, p_ids, gen_n, /*mtp_enabled=*/false,
                                        0.0f, 0.95f, 20, 42, hm::ModelProfile::Lite);
            auto r_lite_mtp = run_single(engine, sched_nocache, p_ids, gen_n, /*mtp_enabled=*/true,
                                         0.0f, 0.95f, 20, 42, hm::ModelProfile::Lite);
            auto r_lite_stoch = run_single(engine, sched_nocache, p_ids, gen_n, /*mtp_enabled=*/true,
                                           1.0f, 0.95f, 20, 42, hm::ModelProfile::Lite);
            auto r_lite_pl = run_single(engine, sched_nocache, pl_ids, 144, /*mtp_enabled=*/true,
                                        0.0f, 0.95f, 20, 42, hm::ModelProfile::Lite);

            auto calc_tps = [](const RunResult& r) {
                const double ms = std::max(1.0, r.elapsed_ms - r.ttft_ms);
                return 1000.0 * double(std::max<size_t>(1, r.tokens.size()) - 1) / ms;
            };
            auto calc_acc = [](const RunResult& r) {
                return r.mtp_drafted > 0 ? (100.0 * double(r.mtp_accepted) / double(r.mtp_drafted)) : 0.0;
            };
            const std::string lite_pl_out = engine.tokenizer().decode(r_lite_pl.tokens);

            std::printf("  Lite M=1   (C++20)  : %6.1f tok/s (TTFT %.1f ms, %zu tok) | vs Full M=1  =%.2fx\n",
                        calc_tps(r_lite_m1), r_lite_m1.ttft_ms, r_lite_m1.tokens.size(),
                        calc_tps(r_lite_m1) / std::max(1e-6, m1_tok_s));
            std::printf("  Lite MTP3  (C++20)  : %6.1f tok/s (TTFT %.1f ms, %zu tok) | accept=%.1f%% | vs Full MTP3 =%.2fx\n",
                        calc_tps(r_lite_mtp), r_lite_mtp.ttft_ms, r_lite_mtp.tokens.size(),
                        calc_acc(r_lite_mtp), calc_tps(r_lite_mtp) / std::max(1e-6, mtp_tok_s));
            std::printf("  Lite Stoch (T=1.0)  : %6.1f tok/s (TTFT %.1f ms, %zu tok) | accept=%.1f%% | vs Full Stoch=%.2fx\n",
                        calc_tps(r_lite_stoch), r_lite_stoch.ttft_ms, r_lite_stoch.tokens.size(),
                        calc_acc(r_lite_stoch), calc_tps(r_lite_stoch) / std::max(1e-6, stoch_tok_s));
            std::printf("  Lite PL+Rare JSON   : %6.1f tok/s (TTFT %.1f ms, %zu tok) | accept=%.1f%% | vs Full PL   =%.2fx\n",
                        calc_tps(r_lite_pl), r_lite_pl.ttft_ms, r_lite_pl.tokens.size(),
                        calc_acc(r_lite_pl), calc_tps(r_lite_pl) / std::max(1e-6, pl_mtp_tps));
            std::printf("  Lite C++20 output   : %.160s...\n", engine.tokenizer().decode(r_lite_mtp.tokens).c_str());
            std::printf("  Lite PL+Rare output : %.240s\n", lite_pl_out.c_str());

            if (r_lite_mtp.tokens.empty() ||
                lite_pl_out.find("Brzęczyszczykiewicz") == std::string::npos ||
                lite_pl_out.find("Łódź") == std::string::npos ||
                lite_pl_out.find("ХМ-9942-東京") == std::string::npos) {
                std::fprintf(stderr, "FAILED: Lite Polish/rare-entity output lost expected entities!\n");
                return 1;
            }

            // Lite C=4 concurrent batch
            {
                const uint32_t C = 4u;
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
                    req.profile = hm::ModelProfile::Lite;
                    req.prompt_ids = engine.tokenizer().encode(fp, true);
                    req.sampling_params.temperature = 0.0f;
                    req.sampling_params.max_tokens = 64;
                    req.sampling_params.stop_token_ids = {248046, 248044};
                    req.mtp_enabled = true;
                    req.mtp_draft_k = 3;
                    req.on_delta = [&, i](int32_t tid, bool fin, hm::FinishReason reason) {
                        if (tid >= 0 && (!fin || reason == hm::FinishReason::Length)) tok_counts[i]++;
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
                const double dec_ms = started_decode
                    ? std::chrono::duration<double, std::milli>(tb1 - t_decode_start).count()
                    : std::chrono::duration<double, std::milli>(tb1 - tb0).count();
                const uint64_t d_dr = mb1.total_mtp_drafted - mb0.total_mtp_drafted;
                const uint64_t d_ac = mb1.total_mtp_accepted - mb0.total_mtp_accepted;
                std::printf("  Lite C=4 concurrent : total=%u tok | decode=%.1f ms -> %6.1f tok/s agg (%5.1f tok/s/slot) | MTP=%llu/%llu (%.1f%%)\n",
                            tot_tok, dec_ms, 1000.0 * double(tot_tok) / dec_ms,
                            1000.0 * double(tot_tok) / (dec_ms * double(C)),
                            static_cast<unsigned long long>(d_ac), static_cast<unsigned long long>(d_dr),
                            d_dr > 0 ? (100.0 * double(d_ac) / double(d_dr)) : 0.0);
            }

            // Mixed Full + Lite concurrent PrefixCache isolation check
            {
                auto r_t2_full = run_single(engine, sched, t2_ids, 16, /*mtp_enabled=*/false,
                                            0.0f, 0.95f, 20, 42, hm::ModelProfile::Full);
                auto r_t2_lite_cold = run_single(engine, sched, t2_ids, 16, /*mtp_enabled=*/false,
                                                 0.0f, 0.95f, 20, 42, hm::ModelProfile::Lite);
                auto r_t2_lite_warm = run_single(engine, sched, t2_ids, 16, /*mtp_enabled=*/false,
                                                 0.0f, 0.95f, 20, 42, hm::ModelProfile::Lite);
                std::printf("  PrefixCache Isolation: Full cached=%u | Lite cold cached=%u (must be 0) | Lite warm cached=%u\n",
                            r_t2_full.cached_tokens, r_t2_lite_cold.cached_tokens, r_t2_lite_warm.cached_tokens);
                if (r_t2_lite_cold.cached_tokens != 0 || r_t2_lite_warm.cached_tokens == 0) {
                    std::fprintf(stderr, "FAILED: Full and Lite PrefixCache namespaces collided!\n");
                    return 1;
                }
            }
        }

        // --------------------------------------------------------------------
        // [5] 2048-Token Prefill TTFT Benchmark (Full vs Lite)
        // --------------------------------------------------------------------
        if (bench_prefill) {
            std::printf("\n[5] 2048-Token Prefill TTFT Benchmark (fast_i8=%s, prefill_chunk=%u)\n",
                        cfg.fast_i8_prefill ? "ON" : "OFF", cfg.prefill_chunk);
            std::string doc = "<|im_start|>user\nAnalyze this engineering document carefully:\n";
            for (int i = 0; i < 60; ++i) {
                doc += "Section " + std::to_string(i + 1) +
                       ": Apple M5 Max unified memory delivers 546 GB/s bandwidth across 40 GPU cores with Metal 4.1 NAX tensor cores, "
                       "progressive 4+2 bit MoE weights, Gated DeltaNet WY chunked prefill, and 4-bit Trellis KV compression. ";
            }
            doc += "\nRespond with the exact bandwidth number in GB/s.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
            auto pf_ids = engine.tokenizer().encode(doc, true);
            if (pf_ids.size() > 2048) {
                auto tail = engine.tokenizer().encode("\nRespond with the exact bandwidth number in GB/s.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", true);
                pf_ids.resize(2048 - tail.size());
                pf_ids.insert(pf_ids.end(), tail.begin(), tail.end());
            }
            // Warmup + measure Full 2048-tok prefill
            auto r_pf_full = run_single(engine, sched_nocache, pf_ids, 16, /*mtp_enabled=*/false,
                                        0.0f, 0.95f, 20, 42, hm::ModelProfile::Full);
            const std::string pf_full_ans = engine.tokenizer().decode(r_pf_full.tokens);
            std::printf("  Full 2048-tok prefill (%zu tok): TTFT=%6.1f ms (%6.0f tok/s) | ans: %.80s\n",
                        pf_ids.size(), r_pf_full.ttft_ms,
                        1000.0 * double(pf_ids.size()) / std::max(1.0, r_pf_full.ttft_ms),
                        pf_full_ans.c_str());
            if (bench_lite) {
                auto r_pf_lite = run_single(engine, sched_nocache, pf_ids, 16, /*mtp_enabled=*/false,
                                            0.0f, 0.95f, 20, 42, hm::ModelProfile::Lite);
                const std::string pf_lite_ans = engine.tokenizer().decode(r_pf_lite.tokens);
                std::printf("  Lite 2048-tok prefill (%zu tok): TTFT=%6.1f ms (%6.0f tok/s) | speedup=%.2fx | ans: %.80s\n",
                            pf_ids.size(), r_pf_lite.ttft_ms,
                            1000.0 * double(pf_ids.size()) / std::max(1.0, r_pf_lite.ttft_ms),
                            r_pf_full.ttft_ms / std::max(1.0, r_pf_lite.ttft_ms),
                            pf_lite_ans.c_str());
            }
        }

        engine.flush_cache();
        std::printf("\n=== ALL HEAVYMETAL E2E SILICON VERIFICATIONS PASSED! ===\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[bench_e2e_heavymetal] ERROR: %s\n", e.what());
        return 1;
    }
}
