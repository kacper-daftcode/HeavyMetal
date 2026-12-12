#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "hm/bailing_engine.hpp"
#include "hm/bailing_server_backend.hpp"
#include "hm/chat_template.hpp"
#include "hm/ngram_drafter.hpp"

#include "benchmark_cache_dir.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <numeric>
#include <optional>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    @autoreleasepool {
        std::filesystem::path model_dir;
        if (argc >= 2) {
            model_dir = argv[1];
        } else if (const char* env_hmq = std::getenv("HM_TEST_EDGE0_DIR"); env_hmq && env_hmq[0] != '\0') {
            model_dir = env_hmq;
        }
        if (model_dir.empty() || !std::filesystem::exists(model_dir / "weights.hmq")) {
            std::fprintf(stderr, "Usage: %s <edge0_hmq_dir> (or set HM_TEST_EDGE0_DIR)\n", argv[0]);
            return 1;
        }

        // --------------------------------------------------------------------
        // 1. Single-Sequence BailingEngine: Cold Load, Warmup, Prefill & Decode M=1
        // --------------------------------------------------------------------
        {
            hm::EngineOptions opts;
            opts.model_dir = model_dir;
            opts.max_seq_len = 8192;
            opts.prefill_chunk = 2048;
            opts.enable_prefix_cache = true;
            const BenchmarkCacheDir cache_dir;
            opts.prefix_cache_cfg.cache_dir = cache_dir.path;
            opts.prefix_cache_cfg.fail_on_lock_conflict = true;

            std::optional<hm::BailingEngine> eng(std::in_place);
            eng->init(opts);
            const double load_ms = eng->loader().last_load_ms();
            eng->warmup();

            std::printf("==================================================================\n");
            std::printf("HeavyMetal Edge0-8B-A1B Silicon Benchmark on %s\n",
                        eng->metal_context().device_info().name.c_str());
            std::printf("Cold mmap+MTLBuffer load: %.2f ms\n", load_ms);
            std::printf("==================================================================\n");

            // 1a. Warmed-up Prefill sweep (M = 128, 512, 2048)
            for (uint32_t plen : {128u, 512u, 2048u}) {
                std::vector<int32_t> ids(plen);
                for (uint32_t i = 0; i < plen; ++i) ids[i] = 100 + int32_t(i % 5000);
                eng->reset_state();
                int32_t argmax = 0;
                const auto t0 = std::chrono::steady_clock::now();
                eng->forward(ids.data(), plen, nullptr, nullptr, &argmax);
                const double ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t0).count();
                std::printf("Prefill M=%4u : %7.2f ms  (%8.1f tok/s)\n",
                            plen, ms, 1000.0 * plen / ms);
            }

            // 1b. Warmed-up Decode M=1 (128 tokens at ctx ~ 64, and at ctx ~ 2048):
            //     Compare 1-step sync vs Multi-Step Single-CB (K=8) + assert 128/128 bit-exact parity!
            for (uint32_t ctx_len : {64u, 2048u}) {
                std::vector<int32_t> prompt(ctx_len);
                for (uint32_t i = 0; i < ctx_len; ++i) prompt[i] = 100 + int32_t(i % 5000);
                constexpr int N_DEC = 128;
                std::vector<int32_t> ref_toks(N_DEC), ms_toks(N_DEC);
                const double active_mb = 715.0 + double(ctx_len) * 6.0 * 1152.0 / (1024.0 * 1024.0);

                // (i) 1-step sync decode
                eng->reset_state();
                int32_t tok = 0;
                eng->forward(prompt.data(), ctx_len, nullptr, nullptr, &tok);
                for (int w = 0; w < 4; ++w) eng->forward(&tok, 1, nullptr, nullptr, &tok);
                const auto t0 = std::chrono::steady_clock::now();
                for (int s = 0; s < N_DEC; ++s) {
                    eng->forward(&tok, 1, nullptr, nullptr, &tok);
                    ref_toks[s] = tok;
                }
                const double ms_sync = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t0).count();
                const double ms_per_tok = ms_sync / N_DEC;
                const double tps = 1000.0 / ms_per_tok;
                const double bw_gbs = (active_mb / 1024.0) / (ms_per_tok / 1000.0);
                std::printf("Decode M=1 sync    (ctx=%4u, %d toks): %6.2f ms/tok | %6.1f tok/s | ~%.0f GB/s eff\n",
                            ctx_len, N_DEC, ms_per_tok, tps, bw_gbs);

                // (ii) Autonomous Pipelined CB Greedy Decode (K=8 and K=32, starting from exact same state!)
                for (uint32_t K_STEP : {8u, 32u}) {
                    eng->reset_state();
                    tok = 0;
                    eng->forward(prompt.data(), ctx_len, nullptr, nullptr, &tok);
                    for (int w = 0; w < 4; ++w) eng->forward(&tok, 1, nullptr, nullptr, &tok);
                    const auto t1 = std::chrono::steady_clock::now();
                    for (uint32_t s = 0; s < N_DEC; s += K_STEP) {
                        eng->forward_greedy_steps(tok, K_STEP, ms_toks.data() + s);
                        tok = ms_toks[s + K_STEP - 1u];
                    }
                    const double ms_multi = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t1).count();
                    const double ms_per_tok_m = ms_multi / N_DEC;
                    const double tps_m = 1000.0 / ms_per_tok_m;
                    const double bw_gbs_m = (active_mb / 1024.0) / (ms_per_tok_m / 1000.0);
                    int exact = 0;
                    for (int s = 0; s < N_DEC; ++s) exact += (ref_toks[s] == ms_toks[s]) ? 1 : 0;
                    std::printf("Decode M=1 CB-K=%-2u (ctx=%4u, %d toks): %6.2f ms/tok | %6.1f tok/s | ~%.0f GB/s eff | parity=%d/%d\n",
                                K_STEP, ctx_len, N_DEC, ms_per_tok_m, tps_m, bw_gbs_m, exact, N_DEC);
                    if (exact != N_DEC) {
                        std::fprintf(stderr, "ERROR: Multi-step greedy K=%u parity mismatch (%d/%d)!\n",
                                     K_STEP, exact, N_DEC);
                        return 2;
                    }
                }
            }

            // 1c. PrefixCache Cold vs L1 RAM vs L2 NVMe (2048-token shared prefix!)
            {
                std::vector<int32_t> prompt(2048 + 16);
                for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = 500 + int32_t(i % 4000);
                hm::SamplingParams sp;
                sp.temperature = 0.0f;
                sp.max_tokens = 8;
                std::vector<int32_t> g1, g2;

                auto s_cold = eng->generate(prompt, sp, g1);
                auto s_l1 = eng->generate(prompt, sp, g2);
                eng->flush_cache();

                // Destroy the writer (and its exclusive lock) before reopening L2.
                eng.emplace();
                eng->init(opts);
                eng->warmup();
                std::vector<int32_t> g3;
                auto s_l2 = eng->generate(prompt, sp, g3);
                const auto cache = eng->prefix_cache()->stats();

                bool exact_l1 = (g1 == g2);
                bool exact_l2 = (g1 == g3);
                std::printf("PrefixCache 2048+16 tok:\n");
                std::printf("  Cold : prefill=%6.1f ms | cached=%4u/%4u\n",
                            s_cold.prefill_ms, s_cold.cached_prefix_tokens, s_cold.prompt_tokens);
                std::printf("  L1   : restore=%5.2f ms + tail=%5.1f ms | cached=%4u/%4u | bit-exact=%s\n",
                            s_l1.prefix_restore_ms, s_l1.prefill_ms, s_l1.cached_prefix_tokens, s_l1.prompt_tokens,
                            exact_l1 ? "YES" : "NO");
                std::printf("  L2   : restore=%5.2f ms + tail=%5.1f ms | cached=%4u/%4u | bit-exact=%s\n",
                            s_l2.prefix_restore_ms, s_l2.prefill_ms, s_l2.cached_prefix_tokens, s_l2.prompt_tokens,
                            exact_l2 ? "YES" : "NO");
                if (s_cold.cached_prefix_tokens != 0 || s_l1.cached_prefix_tokens != 2048 ||
                    s_l2.cached_prefix_tokens != 2048 || cache.l2_pages_restored != 32 ||
                    cache.l2_anchors_restored != 1 || !exact_l1 || !exact_l2) {
                    std::fprintf(stderr, "ERROR: PrefixCache hit or parity mismatch "
                                 "(L2 restored %llu pages, %llu anchors)\n",
                                 static_cast<unsigned long long>(cache.l2_pages_restored),
                                 static_cast<unsigned long long>(cache.l2_anchors_restored));
                    return 4;
                }
            }

            // 1d. Wave 3 Track D1: Zero-Cost Lossless N-gram Speculative Decoding (Code Refactor Prompt)
            {
                const std::string code_prompt =
                    "Rewrite the following C++ class verbatim, changing ONLY the class name from "
                    "`TensorRingQueue` to `FastRingQueue` and changing `capacity_` default from 64 to 128. "
                    "Output only the C++ code block, no explanations.\n\n"
                    "```cpp\n"
                    "class TensorRingQueue {\n"
                    "public:\n"
                    "    explicit TensorRingQueue(size_t capacity = 64)\n"
                    "        : capacity_(capacity), head_(0), tail_(0), count_(0), data_(capacity) {}\n"
                    "    bool push(float value) {\n"
                    "        if (count_ == capacity_) return false;\n"
                    "        data_[tail_] = value;\n"
                    "        tail_ = (tail_ + 1) % capacity_;\n"
                    "        ++count_;\n"
                    "        return true;\n"
                    "    }\n"
                    "    bool pop(float& out) {\n"
                    "        if (count_ == 0) return false;\n"
                    "        out = data_[head_];\n"
                    "        head_ = (head_ + 1) % capacity_;\n"
                    "        --count_;\n"
                    "        return true;\n"
                    "    }\n"
                    "    size_t size() const noexcept { return count_; }\n"
                    "    bool empty() const noexcept { return count_ == 0; }\n"
                    "private:\n"
                    "    size_t capacity_;\n"
                    "    size_t head_;\n"
                    "    size_t tail_;\n"
                    "    size_t count_;\n"
                    "    std::vector<float> data_;\n"
                    "};\n"
                    "```";

                hm::ChatTemplateRequest creq;
                creq.add_generation_prompt = true;
                creq.enable_thinking = false;
                hm::JsonValue user_msg = hm::JsonValue::object();
                user_msg.set("role", hm::JsonValue("user"));
                user_msg.set("content", hm::JsonValue(code_prompt));
                creq.messages.push_back(std::move(user_msg));
                auto rendered = hm::BailingChatRenderer::render_tokens(eng->tokenizer(), creq);
                const auto& pids = rendered.token_ids;
                const int32_t eos_id = eng->tokenizer().eos_id();
                const int32_t pad_id = eng->tokenizer().pad_id();
                constexpr uint32_t MAX_SPEC_GEN = 128u;

                // (i) 1-step sync greedy reference
                eng->reset_state();
                int32_t tok = 0;
                eng->forward(pids.data(), static_cast<uint32_t>(pids.size()), nullptr, nullptr, &tok);
                std::vector<int32_t> ref_ids;
                ref_ids.reserve(MAX_SPEC_GEN);
                const auto t_ref0 = std::chrono::steady_clock::now();
                if (tok != eos_id && tok != pad_id) {
                    ref_ids.push_back(tok);
                    while (ref_ids.size() < MAX_SPEC_GEN) {
                        eng->forward(&tok, 1u, nullptr, nullptr, &tok);
                        if (tok == eos_id || tok == pad_id) break;
                        ref_ids.push_back(tok);
                    }
                }
                const double ref_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t_ref0).count();
                const double ref_tps = 1000.0 * double(ref_ids.size()) / ref_ms;

                // (ii) Direct N-gram Speculative Verification Loop (with acceptance stats!)
                eng->reset_state();
                tok = 0;
                eng->forward(pids.data(), static_cast<uint32_t>(pids.size()), nullptr, nullptr, &tok);
                std::vector<int32_t> spec_ids;
                spec_ids.reserve(MAX_SPEC_GEN);
                std::vector<int32_t> hist = pids;
                uint32_t total_drafted = 0u, total_accepted = 0u, spec_calls = 0u;
                const auto t_sp0 = std::chrono::steady_clock::now();
                if (tok != eos_id && tok != pad_id) {
                    spec_ids.push_back(tok);
                    hist.push_back(tok);
                    while (spec_ids.size() < MAX_SPEC_GEN) {
                        const uint32_t rem = MAX_SPEC_GEN - static_cast<uint32_t>(spec_ids.size());
                        const uint32_t max_k = (rem > 1u) ? std::min<uint32_t>(4u, rem - 1u) : 0u;
                        const auto prop = (max_k >= 2u)
                                              ? hm::NgramSpecDrafter::propose(hist, max_k, 3u, 6u)
                                              : hm::NgramSpecDrafter::Proposal{};
                        if (prop.count >= 2u) {
                            int32_t acc[5];
                            const uint32_t n_em = eng->forward_verify_speculative(
                                tok, std::span<const int32_t>(prop.tokens, prop.count), acc);
                            ++spec_calls;
                            total_drafted += prop.count;
                            total_accepted += (n_em - 1u);
                            bool stop = false;
                            for (uint32_t i = 0; i < n_em; ++i) {
                                if (acc[i] == eos_id || acc[i] == pad_id) { stop = true; break; }
                                spec_ids.push_back(acc[i]);
                                hist.push_back(acc[i]);
                            }
                            if (stop) break;
                            tok = acc[n_em - 1u];
                        } else {
                            eng->forward(&tok, 1u, nullptr, nullptr, &tok);
                            if (tok == eos_id || tok == pad_id) break;
                            spec_ids.push_back(tok);
                            hist.push_back(tok);
                        }
                    }
                }
                const double spec_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t_sp0).count();
                const double spec_tps = 1000.0 * double(spec_ids.size()) / spec_ms;

                // (iii) Full BailingEngine::generate() hybrid pipelined + N-gram overdrive!
                hm::SamplingParams sp_code;
                sp_code.temperature = 0.0f;
                sp_code.max_tokens = MAX_SPEC_GEN;
                std::vector<int32_t> gen_ids;
                auto st_code = eng->generate(pids, sp_code, gen_ids);
                const double gen_tps = 1000.0 * double(gen_ids.size()) / std::max(st_code.decode_ms, 1e-6);

                const bool spec_exact = (spec_ids == ref_ids);
                const bool gen_exact = (gen_ids == ref_ids);
                const double acc_rate = (total_drafted > 0u)
                                            ? (100.0 * double(total_accepted) / double(total_drafted))
                                            : 0.0;
                std::printf("N-gram Speculative Decode (code edit, %zu prompt -> %zu gen toks):\n",
                            pids.size(), ref_ids.size());
                std::printf("  1-step sync ref : %6.1f ms | %6.1f tok/s\n", ref_ms, ref_tps);
                std::printf("  N-gram spec     : %6.1f ms | %6.1f tok/s (%.2fx) | calls=%u acc=%u/%u (%.1f%%) | bit-exact=%s\n",
                            spec_ms, spec_tps, spec_tps / std::max(ref_tps, 1e-6),
                            spec_calls, total_accepted, total_drafted, acc_rate,
                            spec_exact ? "YES" : "NO");
                std::printf("  Hybrid generate : %6.1f ms | %6.1f tok/s (%.2fx) | bit-exact=%s\n",
                            st_code.decode_ms, gen_tps, gen_tps / std::max(ref_tps, 1e-6),
                            gen_exact ? "YES" : "NO");
                if (!spec_exact || !gen_exact) {
                    size_t first_diff = 0;
                    const auto& cmp = !spec_exact ? spec_ids : gen_ids;
                    while (first_diff < std::min(ref_ids.size(), cmp.size()) &&
                           ref_ids[first_diff] == cmp[first_diff]) {
                        ++first_diff;
                    }
                    std::fprintf(stderr,
                                 "ERROR: N-gram speculative decode parity mismatch at token %zu (ref=%d vs got=%d, sizes %zu vs %zu)!\n",
                                 first_diff,
                                 first_diff < ref_ids.size() ? ref_ids[first_diff] : -1,
                                 first_diff < cmp.size() ? cmp[first_diff] : -1,
                                 ref_ids.size(), cmp.size());
                    return 3;
                }
            }
        }

        // --------------------------------------------------------------------
        // 2. Continuous Batching Decode Scaling C = 1, 2, 4, 8, 16, 32 (BailingBatchEngine!)
        // --------------------------------------------------------------------
        {
            hm::ServerEngineConfig scfg;
            scfg.model_dir = model_dir;
            scfg.max_slots = 32;
            scfg.max_seq_len = 4096;
            scfg.kv_pool_pages = 512;
            scfg.prefill_chunk = 512;
            scfg.enable_prefix_cache = false;
            scfg.warmup = true;

            hm::BailingBatchEngine batch_eng;
            batch_eng.init(scfg);

            // Restart each sweep at the same context length. Reusing the
            // previous sweep's position would leave holes in new slots' KV.
            std::vector<int32_t> p64(64);
            std::iota(p64.begin(), p64.end(), 200);

            std::printf("------------------------------------------------------------------\n");
            std::printf("Continuous Batching Decode Scaling (past_len=68..99, C=1..32):\n");
            for (uint32_t C : {1u, 2u, 4u, 8u, 16u, 32u}) {
                std::vector<std::vector<uint32_t>> slot_pages(C, std::vector<uint32_t>(2));
                std::vector<hm::DecodeVerifySlotInput> in(C);
                for (uint32_t i = 0; i < C; ++i) {
                    batch_eng.reset_slot(i);
                    std::iota(slot_pages[i].begin(), slot_pages[i].end(), 2u * i);
                    hm::PrefillChunkRequest pr;
                    pr.slot_id = i;
                    pr.tokens = p64;
                    pr.kv_page_ids = slot_pages[i];
                    pr.need_last_logits = true;
                    in[i].slot_id = i;
                    in[i].kv_page_ids = slot_pages[i];
                    in[i].past_len = static_cast<uint32_t>(p64.size());
                    in[i].committed_token = batch_eng.prefill_slot(pr).last_argmax;
                }
                auto decode_step = [&] {
                    auto out = batch_eng.decode_verify_batch(in);
                    for (uint32_t i = 0; i < C; ++i) {
                        in[i].committed_token = out[i].target_argmax[0];
                        ++in[i].past_len;
                    }
                };
                for (int w = 0; w < 4; ++w) decode_step();
                constexpr int STEPS = 32;
                const auto t0 = std::chrono::steady_clock::now();
                for (int st = 0; st < STEPS; ++st) decode_step();
                const double ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t0).count();
                const double ms_step = ms / STEPS;
                const double agg_tps = 1000.0 * double(C) / ms_step;
                const double per_user_tps = 1000.0 / ms_step;
                std::printf("  C=%2u : %6.2f ms/step | %7.1f tok/s aggregate (%5.1f tok/s per user)\n",
                            C, ms_step, agg_tps, per_user_tps);
            }
            std::printf("==================================================================\n");
        }
    }
    return 0;
}
