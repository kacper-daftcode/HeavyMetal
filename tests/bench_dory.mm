#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "hm/chat_template.hpp"
#include "hm/dory_engine.hpp"
#include "hm/json.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void print_usage(const char* prog) {
    std::fprintf(stderr,
        "Usage: %s --model <hmq_dir> [options]\n"
        "\n"
        "Options:\n"
        "  --model <hmq_dir>          Path to Dory 2.0 HMQ checkpoint directory\n"
        "  --loops <1..4>             Loop budget K (default: 2)\n"
        "  --all-loops                Sweep K = 1, 2, 3, 4\n"
        "  --kv-mode <mode>           per_loop (default) | last_loop\n"
        "  --kv-quant <quant>         bf16 (default) | q8_0 | q8_0_g64\n"
        "  --wy-prefill <0|1>         1 = WY-NAX prefill (default), 0 = FP32 sequential oracle\n"
        "  --sparse-mlp <0|1>         1 = Lossless BF16 ReLU^2-sparse MLP down_proj (default), 0 = dense\n"
        "  --int8-prefill <0|1>       1 = Per-group-64 INT8 NAX prefill, 0 = Lossless BF16 NAX (default)\n"
        "  --speculate <0|1>          1 = Independent-cache loop_draft self-speculation (per_loop)\n"
        "  --draft-k <1..4>           Speculative draft length gamma (default: 3)\n"
        "  --bench-spec               Run math/code/reasoning loop_draft benchmark + greedy match check\n"
        "  --max-seq <N>              Max sequence length (default: 32768, up to 262144)\n"
        "  --prompt-len <N[,N2,...]>  Synthetic prefill length(s) (default: 256)\n"
        "  --gen-tokens <N>           Tokens to generate (default: 64)\n"
        "  --burst <N>                Decode burst size (default: 0 = benchmark both 1 and 8)\n"
        "  --prompt <text>            Run real chat prompt with Dory2 tokenizer & greedy generation\n"
        "  --think <0|1>              Enable <think> reasoning for --prompt (default: 0)\n"
        "  --dump-parity <csv>        Comma-separated token IDs to run for parity dump\n"
        "  --dump-dir <dir>           Output directory for --dump-parity FP32 .bin + manifest.json\n"
        "  --seq-decode               With --dump-parity, run token-by-token sequential decode\n"
        "  --dump-prefill-len <N>     With --dump-parity, prefill first N tokens then seq-decode rest (alias: --dump-mixed)\n"
        "  --dump-internals           With --dump-parity, also dump per-layer internal activations\n"
        "  --profile-layers           Profile cold-DRAM per-op breakdown (GDP/GQA/MLP/Adapter/Head)\n"
        "  --check-quality            Measure exact KL/cos/top1 parity for sparse MLP & INT8 prefill\n"
        "  --help                     Show this help\n",
        prog
    );
}

std::vector<uint32_t> parse_u32_csv(const std::string& s) {
    std::vector<uint32_t> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (tok.empty()) continue;
        out.push_back(static_cast<uint32_t>(std::stoul(tok)));
    }
    return out;
}

std::vector<int32_t> parse_i32_csv(const std::string& s) {
    std::vector<int32_t> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (tok.empty()) continue;
        out.push_back(static_cast<int32_t>(std::stol(tok)));
    }
    return out;
}

// Estimate active weight bytes read per M=1 decode step for effective GB/s reporting.
double estimate_decode_read_bytes(const hm::HmqManifest& m, uint32_t K) {
    double total = 0.0;
    for (const auto& t : m.tensors) {
        if (t.role == "embed") continue; // only 1 row (6 KiB) read per token
        uint64_t bytes = t.data_bytes + t.sb_bytes;
        // Parse layer index if present
        double mult = 1.0;
        if (t.name.starts_with("model.layers.")) {
            const size_t dot = t.name.find('.', 13);
            if (dot != std::string::npos) {
                const int l = std::stoi(t.name.substr(13, dot - 13));
                if (l >= 14 && l < 38) mult = static_cast<double>(K);
            }
            // LUTs only read 1 slot per execution
            if (t.role == "loop_lut") {
                const int64_t n_slots = t.shape.empty() ? 1 : t.shape[0];
                bytes = (n_slots > 0) ? (bytes / static_cast<uint64_t>(n_slots)) : bytes;
            }
        } else if (t.name == "model.state_update.proj.weight" ||
                   t.name == "model.state_update.proj.bias" ||
                   t.name == "model.state_update.base_alpha_raw") {
            mult = static_cast<double>(K);
        } else if (t.name == "model.loop_seam.entry_norm.weight") {
            mult = static_cast<double>(K > 0 ? K - 1 : 0);
        } else if (t.name == "model.loop_seam.lut") {
            bytes /= 10u;
            mult = static_cast<double>(K);
        }
        total += static_cast<double>(bytes) * mult;
    }
    // Add GDP state R/W: (12 + 11*K) * 786,432 B * 2 (read + write) + conv
    const double n_gdp = 12.0 + 11.0 * static_cast<double>(K);
    total += n_gdp * (static_cast<double>(hm::kDoryGdpStateBytes) * 2.0 +
                      static_cast<double>(hm::kDoryGdpConvStateBytes) * 2.0);
    return total;
}

} // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        std::filesystem::path model_dir;
        uint32_t loops = 2u;
        bool all_loops = false;
        hm::Dory2KvMode kv_mode = hm::Dory2KvMode::PerLoop;
        hm::DoryKvQuant kv_quant = hm::DoryKvQuant::BF16;
        bool wy_prefill = true;
        bool sparse_mlp = true;
        bool int8_prefill = false;
        bool speculate = false;
        uint32_t draft_k = 3u;
        bool bench_spec = false;
        uint32_t max_seq = 32768u;
        std::vector<uint32_t> prompt_lens = {256u};
        uint32_t gen_tokens = 64u;
        uint32_t burst_arg = 0u; // 0 -> measure both 1 and 8
        std::string user_prompt;
        bool has_prompt = false;
        bool enable_thinking = false;
        std::string dump_parity_csv;
        std::filesystem::path dump_dir;
        bool seq_decode = false;
        uint32_t dump_prefill_len = 0u;
        bool dump_internals = false;
        bool profile_layers = false;
        bool check_quality = false;

        try {
            for (int i = 1; i < argc; ++i) {
                const std::string arg = argv[i];
                auto need_val = [&](const char* flag) -> std::string {
                    if (i + 1 >= argc) {
                        throw std::invalid_argument(std::string("Missing value for ") + flag);
                    }
                    return argv[++i];
                };

                if (arg == "--help" || arg == "-h") {
                    print_usage(argv[0]);
                    return 0;
                } else if (arg == "--model") {
                    model_dir = need_val("--model");
                } else if (arg == "--loops") {
                    loops = static_cast<uint32_t>(std::stoul(need_val("--loops")));
                } else if (arg == "--all-loops") {
                    all_loops = true;
                } else if (arg == "--kv-mode") {
                    const std::string v = need_val("--kv-mode");
                    if (!hm::parse_dory2_kv_mode(v, kv_mode)) {
                        throw std::invalid_argument("Invalid --kv-mode: " + v);
                    }
                } else if (arg == "--kv-quant") {
                    const std::string v = need_val("--kv-quant");
                    if (!hm::parse_dory_kv_quant(v, kv_quant)) {
                        throw std::invalid_argument("Invalid --kv-quant: " + v);
                    }
                } else if (arg == "--wy-prefill") {
                    wy_prefill = (std::stoi(need_val("--wy-prefill")) != 0);
                } else if (arg == "--sparse-mlp") {
                    sparse_mlp = (std::stoi(need_val("--sparse-mlp")) != 0);
                } else if (arg == "--int8-prefill") {
                    int8_prefill = (std::stoi(need_val("--int8-prefill")) != 0);
                } else if (arg == "--speculate") {
                    speculate = (std::stoi(need_val("--speculate")) != 0);
                } else if (arg == "--draft-k") {
                    draft_k = static_cast<uint32_t>(std::stoul(need_val("--draft-k")));
                } else if (arg == "--bench-spec") {
                    bench_spec = true;
                } else if (arg == "--max-seq") {
                    max_seq = static_cast<uint32_t>(std::stoul(need_val("--max-seq")));
                } else if (arg == "--prompt-len") {
                    prompt_lens = parse_u32_csv(need_val("--prompt-len"));
                    if (prompt_lens.empty()) throw std::invalid_argument("Empty --prompt-len");
                } else if (arg == "--gen-tokens") {
                    gen_tokens = static_cast<uint32_t>(std::stoul(need_val("--gen-tokens")));
                } else if (arg == "--burst") {
                    burst_arg = static_cast<uint32_t>(std::stoul(need_val("--burst")));
                } else if (arg == "--prompt") {
                    user_prompt = need_val("--prompt");
                    has_prompt = true;
                } else if (arg == "--think") {
                    enable_thinking = (std::stoi(need_val("--think")) != 0);
                } else if (arg == "--dump-parity") {
                    dump_parity_csv = need_val("--dump-parity");
                } else if (arg == "--dump-dir") {
                    dump_dir = need_val("--dump-dir");
                } else if (arg == "--seq-decode") {
                    seq_decode = true;
                } else if (arg == "--dump-prefill-len" || arg == "--dump-mixed") {
                    dump_prefill_len = static_cast<uint32_t>(std::stoul(need_val(arg.c_str())));
                } else if (arg == "--dump-internals") {
                    dump_internals = true;
                } else if (arg == "--profile-layers") {
                    profile_layers = true;
                } else if (arg == "--check-quality") {
                    check_quality = true;
                } else if (!arg.empty() && arg[0] != '-' && model_dir.empty()) {
                    model_dir = arg;
                } else {
                    throw std::invalid_argument("Unknown option: " + arg);
                }
            }

            if (model_dir.empty()) {
                if (const char* env = std::getenv("HM_TEST_DORY2_DIR"); env && env[0] != '\0') {
                    model_dir = env;
                }
            }
            if (model_dir.empty() || !std::filesystem::exists(model_dir / "weights.hmq")) {
                print_usage(argv[0]);
                return 1;
            }

            std::vector<uint32_t> loop_sweep;
            if (all_loops) {
                loop_sweep = {1u, 2u, 3u, 4u};
            } else {
                loop_sweep = {loops};
            }
            uint32_t max_k_req = *std::max_element(loop_sweep.begin(), loop_sweep.end());
            uint32_t max_plen = *std::max_element(prompt_lens.begin(), prompt_lens.end());
            uint32_t eff_max_seq = std::max(max_seq, max_plen + gen_tokens + 64u);

            hm::Dory2EngineConfig cfg;
            cfg.model_dir = model_dir;
            cfg.max_loops = std::max(max_k_req, 4u);
            cfg.default_num_loops = loop_sweep.front();
            cfg.kv_mode = kv_mode;
            cfg.kv_quant = kv_quant;
            cfg.max_seq = eff_max_seq;
            cfg.max_slots = 1u;
            cfg.prefill_chunk = std::clamp(std::max(max_plen, 2048u), 64u, 2048u);
            cfg.use_wy_prefill = wy_prefill;
            cfg.enable_sparse_mlp_down = sparse_mlp;
            cfg.enable_int8_prefill = int8_prefill;
            cfg.enable_loop_draft = speculate;
            cfg.loop_draft_k = draft_k;
            cfg.load_tokenizer = true;

            hm::Dory2Engine engine;
            engine.load(cfg);

            // ----------------------------------------------------------------
            // Mode 1: Exact Parity Intermediate Dump
            // ----------------------------------------------------------------
            if (!dump_parity_csv.empty()) {
                if (dump_dir.empty()) {
                    throw std::invalid_argument("--dump-parity requires --dump-dir <dir>");
                }
                const auto toks = parse_i32_csv(dump_parity_csv);
                if (toks.empty()) {
                    throw std::invalid_argument("--dump-parity token list is empty");
                }
                for (uint32_t K : loop_sweep) {
                    const std::filesystem::path out_d =
                        (loop_sweep.size() > 1u) ? (dump_dir / ("K" + std::to_string(K))) : dump_dir;
                    const auto t0 = std::chrono::steady_clock::now();
                    engine.dump_intermediates(toks, K, out_d, seq_decode, dump_internals, 0u, dump_prefill_len);
                    const double ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0).count();
                    const std::string mode_str = (dump_prefill_len > 0u)
                        ? ("mixed(" + std::to_string(dump_prefill_len) + "+" +
                           std::to_string(toks.size() - dump_prefill_len) + ")")
                        : (seq_decode ? "seq_decode" : "prefill");
                    std::printf("[parity-dump] K=%u T=%zu mode=%s kv=%s/%s wy=%d -> %s (%.1f ms)\n",
                                K, toks.size(), mode_str.c_str(),
                                std::string(hm::dory2_kv_mode_name(kv_mode)).c_str(),
                                std::string(hm::dory_kv_quant_name(kv_quant)).c_str(),
                                wy_prefill ? 1 : 0,
                                out_d.c_str(), ms);
                }
                return 0;
            }

            engine.warmup(loop_sweep.front());

            // ----------------------------------------------------------------
            // Mode 1.4: Empirical Quality Gate Verification (Sparse MLP & INT8 Prefill)
            // ----------------------------------------------------------------
            if (check_quality) {
                auto eval_logits = [](const std::vector<float>& ref, const std::vector<float>& cand,
                                      double& out_kl, double& out_cos, float& out_max_diff, bool& out_top1) {
                    const size_t V = ref.size();
                    double ref_max = -1e30, cand_max = -1e30;
                    int ref_arg = 0, cand_arg = 0;
                    for (size_t i = 0; i < V; ++i) {
                        if (ref[i] > ref_max) { ref_max = ref[i]; ref_arg = int(i); }
                        if (cand[i] > cand_max) { cand_max = cand[i]; cand_arg = int(i); }
                    }
                    double ref_sum = 0.0, cand_sum = 0.0;
                    for (size_t i = 0; i < V; ++i) {
                        ref_sum += std::exp(double(ref[i]) - ref_max);
                        cand_sum += std::exp(double(cand[i]) - cand_max);
                    }
                    const double log_z_ref = std::log(ref_sum);
                    const double log_z_cand = std::log(cand_sum);
                    double kl = 0.0, dot = 0.0, nr = 0.0, nc = 0.0;
                    float md = 0.0f;
                    for (size_t i = 0; i < V; ++i) {
                        const double lp = (double(ref[i]) - ref_max) - log_z_ref;
                        const double lq = (double(cand[i]) - cand_max) - log_z_cand;
                        const double p = std::exp(lp);
                        kl += p * (lp - lq);
                        dot += double(ref[i]) * double(cand[i]);
                        nr += double(ref[i]) * double(ref[i]);
                        nc += double(cand[i]) * double(cand[i]);
                        md = std::max(md, std::fabs(ref[i] - cand[i]));
                    }
                    out_kl = kl;
                    out_cos = dot / std::max(std::sqrt(nr * nc), 1e-30);
                    out_max_diff = md;
                    out_top1 = (ref_arg == cand_arg);
                };

                // Build realistic 256-token prompt using Dory2 tokenizer
                std::string text =
                    "Explain the mathematical derivation of Gated DeltaProduct recurrent attention with Householder rank-3 updates, "
                    "compare its asymptotic complexity against standard Grouped Query Attention on 32K contexts, "
                    "and write clean C++20 code implementing a ring-buffered state rollback mechanism for speculative decoding. "
                    "Include exact error bounds for floating-point accumulation and discuss hardware cache line alignment on Apple Silicon GPUs. "
                    "Additionally, solve the system of linear equations: 3x + 7y - 2z = 19, 5x - 2y + 4z = 11, -x + 4y + 3z = 22. "
                    "Show every step clearly and verify the final solution by substitution into all three original equations.";
                std::vector<int32_t> toks = engine.has_tokenizer()
                    ? engine.tokenizer().encode(text, true)
                    : std::vector<int32_t>{};
                while (toks.size() < 256u) {
                    const size_t cur = toks.size();
                    if (cur == 0u) toks.push_back(1000);
                    else toks.push_back(toks[cur % std::min<size_t>(cur, 64u)]);
                }
                toks.resize(256u);

                std::printf("==========================================================================\n");
                std::printf("Quality Gate Verification: %s (prompt=%zu tok)\n",
                            model_dir.filename().c_str(), toks.size());
                std::printf("==========================================================================\n");
                bool all_quality_ok = true;
                for (uint32_t K : std::vector<uint32_t>{2u, 4u}) {
                    std::vector<float> logits_bf16(hm::kDoryVocabSize);
                    std::vector<float> logits_i8(hm::kDoryVocabSize);
                    std::vector<float> logits_dec_dense(hm::kDoryVocabSize);
                    std::vector<float> logits_dec_sparse(hm::kDoryVocabSize);
                    int32_t tok_bf16 = 0, tok_i8 = 0;

                    // 1. Prefill BF16 dynamic NAX vs INT8 dynamic NAX
                    engine.set_int8_prefill(false);
                    engine.set_sparse_mlp_down(false);
                    engine.reset_slot(0u);
                    engine.forward(toks.data(), uint32_t(toks.size()), logits_bf16.data(), nullptr, &tok_bf16, K, 0u);
                    // One decode step dense vs sparse from identical post-prefill state
                    auto snap = engine.snapshot_slot_state(0u);
                    engine.forward(&tok_bf16, 1u, logits_dec_dense.data(), nullptr, nullptr, K, 0u);

                    engine.rollback_slot_state(0u, snap);
                    engine.set_sparse_mlp_down(true);
                    engine.forward(&tok_bf16, 1u, logits_dec_sparse.data(), nullptr, nullptr, K, 0u);

                    engine.set_int8_prefill(true);
                    engine.reset_slot(0u);
                    engine.forward(toks.data(), uint32_t(toks.size()), logits_i8.data(), nullptr, &tok_i8, K, 0u);

                    double kl_sp = 0, cos_sp = 0, kl_i8 = 0, cos_i8 = 0;
                    float md_sp = 0, md_i8 = 0;
                    bool top1_sp = false, top1_i8 = false;
                    eval_logits(logits_dec_dense, logits_dec_sparse, kl_sp, cos_sp, md_sp, top1_sp);
                    eval_logits(logits_bf16, logits_i8, kl_i8, cos_i8, md_i8, top1_i8);

                    const bool ok_sp = std::isfinite(kl_sp) && std::isfinite(cos_sp) &&
                                       kl_sp <= 5e-4 && cos_sp >= 0.9999 && top1_sp;
                    const bool ok_i8 = std::isfinite(kl_i8) && std::isfinite(cos_i8) &&
                                       kl_i8 <= 5e-3 && cos_i8 >= 0.9990 && top1_i8;
                    if (!ok_sp || !ok_i8) all_quality_ok = false;

                    std::printf("  [%s] K=%u | Sparse MLP M=1 vs Dense : KL=%.6f | cos=%.6f | max_diff=%.4f | top1=%s\n",
                                ok_sp ? "PASS" : "FAIL", K, kl_sp, cos_sp, md_sp, top1_sp ? "MATCH" : "DIFF");
                    std::printf("  [%s] K=%u | INT8 Prefill vs BF16    : KL=%.6f | cos=%.6f | max_diff=%.4f | top1=%s\n",
                                ok_i8 ? "PASS" : "FAIL", K, kl_i8, cos_i8, md_i8, top1_i8 ? "MATCH" : "DIFF");
                }
                std::printf("==========================================================================\n");
                std::printf("[--check-quality] %s\n", all_quality_ok ? "ALL GATES PASSED" : "QUALITY GATE FAILED");
                return all_quality_ok ? 0 : 1;
            }

            // ----------------------------------------------------------------
            // Mode 1.45: End-to-End loop_draft Speculation Benchmark (Math / Code / Reasoning)
            // ----------------------------------------------------------------
            if (bench_spec) {
                if (!engine.has_tokenizer()) {
                    throw std::runtime_error("--bench-spec requires tokenizer.json");
                }
                if (kv_mode != hm::Dory2KvMode::PerLoop) {
                    throw std::invalid_argument("--bench-spec requires --kv-mode per_loop");
                }
                struct PromptCase {
                    const char* name;
                    const char* text;
                };
                const PromptCase cases[] = {
                    {"math",      "Solve step by step: Find all integer solutions to x^2 - 5x + 6 = 0 and compute the sum of their cubes."},
                    {"code",      "Write a complete C++20 function implementing binary search on a sorted std::vector<int> with boundary checks and unit tests."},
                    {"reasoning", "Compare depth-first search and breadth-first search on graphs, explaining time complexity, space complexity, and when to choose each."},
                };
                const std::vector<uint32_t> k_list = all_loops ? std::vector<uint32_t>{2u, 3u, 4u}
                                                               : std::vector<uint32_t>{std::max(loops, 2u)};
                std::printf("==============================================================================================\n");
                std::printf("Independent-Cache loop_draft Speculation Benchmark (%s, draft_k=%u, gen=%u tok)\n",
                            model_dir.filename().c_str(), draft_k, gen_tokens);
                std::printf("==============================================================================================\n");

                for (uint32_t K : k_list) {
                    double tot_base_ms = 0.0, tot_spec_ms = 0.0;
                    uint32_t tot_toks = 0u, tot_drafted = 0u, tot_accepted = 0u, tot_cycles = 0u, tot_match = 0u;

                    for (const auto& pc : cases) {
                        hm::ChatTemplateRequest creq;
                        creq.add_generation_prompt = true;
                        creq.enable_thinking = enable_thinking;
                        hm::JsonValue umsg = hm::JsonValue::object();
                        umsg.set("role", hm::JsonValue("user"));
                        umsg.set("content", hm::JsonValue(pc.text));
                        creq.messages.push_back(std::move(umsg));
                        const auto rendered = hm::Dory2ChatRenderer::render_tokens(engine.tokenizer(), creq);

                        // 1. Baseline non-speculative greedy (B=8 burst)
                        engine.set_loop_draft(false, draft_k);
                        hm::SamplingParams sp;
                        sp.temperature = 0.0f;
                        sp.max_tokens = gen_tokens;
                        sp.stop_token_ids = engine.tokenizer().eos_ids();
                        std::vector<int32_t> ref_ids;
                        const auto st_base = engine.generate(rendered.token_ids, sp, ref_ids, K, 8u, 0u, nullptr);

                        // 2. Speculative loop_draft (K_draft=1 -> K_target=K)
                        engine.set_loop_draft(true, draft_k);
                        engine.reset_slot(0u);
                        int32_t first_tok = 0;
                        engine.prefill_for_speculation(
                            rendered.token_ids.data(), static_cast<uint32_t>(rendered.token_ids.size()),
                            K, nullptr, &first_tok, 0u);

                        std::vector<int32_t> spec_ids;
                        uint32_t c_drafted = 0u, c_accepted = 0u, c_cycles = 0u;
                        const auto t0 = std::chrono::steady_clock::now();
                        bool stop_now = false;
                        for (int32_t e : sp.stop_token_ids) { if (first_tok == e) stop_now = true; }
                        if (!stop_now && gen_tokens > 0u) {
                            spec_ids.push_back(first_tok);
                            int32_t pending = first_tok;
                            while (spec_ids.size() < gen_tokens) {
                                const auto sr = engine.speculate_step_greedy(
                                    pending, K, draft_k, 0u, /*stop_on_eos=*/true, sp.stop_token_ids);
                                c_drafted += sr.num_drafted;
                                c_accepted += sr.num_accepted;
                                ++c_cycles;
                                for (int32_t t : sr.tokens) {
                                    if (spec_ids.size() >= gen_tokens) break;
                                    spec_ids.push_back(t);
                                    pending = t;
                                }
                                if (sr.hit_eos || sr.tokens.empty()) break;
                            }
                        }
                        const double spec_ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t0).count();

                        const size_t cmp_len = std::min(ref_ids.size(), spec_ids.size());
                        uint32_t exact_m = 0u;
                        for (size_t j = 0; j < cmp_len; ++j) {
                            if (ref_ids[j] == spec_ids[j]) ++exact_m;
                        }
                        const double base_tps = st_base.decode_tok_per_sec();
                        const double spec_tps = (spec_ms > 0.0) ? (1000.0 * double(spec_ids.size()) / spec_ms) : 0.0;
                        const double ea = (c_cycles > 0u) ? (double(c_accepted) / double(c_cycles)) : 0.0;
                        const double acc_pct = (c_drafted > 0u) ? (100.0 * double(c_accepted) / double(c_drafted)) : 0.0;
                        std::printf("  K=%u | %-9s | base=%5.1f tok/s | spec=%5.1f tok/s (%4.2fx) | E[A]=%.2f/%u (%4.1f%%) | match=%u/%zu\n",
                                    K, pc.name, base_tps, spec_tps, spec_tps / std::max(base_tps, 1e-6),
                                    ea, draft_k, acc_pct, exact_m, ref_ids.size());

                        tot_base_ms += st_base.decode_ms;
                        tot_spec_ms += spec_ms;
                        tot_toks += static_cast<uint32_t>(spec_ids.size());
                        tot_drafted += c_drafted;
                        tot_accepted += c_accepted;
                        tot_cycles += c_cycles;
                        tot_match += exact_m;
                    }
                    const double avg_base = (tot_base_ms > 0.0) ? (1000.0 * double(tot_toks) / tot_base_ms) : 0.0;
                    const double avg_spec = (tot_spec_ms > 0.0) ? (1000.0 * double(tot_toks) / tot_spec_ms) : 0.0;
                    const double avg_ea = (tot_cycles > 0u) ? (double(tot_accepted) / double(tot_cycles)) : 0.0;
                    std::printf("  ---> K=%u AVG  | base=%5.1f tok/s | spec=%5.1f tok/s (%4.2fx) | E[A]=%.2f/%u (%4.1f%%) | match=%u/%u\n",
                                K, avg_base, avg_spec, avg_spec / std::max(avg_base, 1e-6),
                                avg_ea, draft_k,
                                (tot_drafted > 0u) ? (100.0 * double(tot_accepted) / double(tot_drafted)) : 0.0,
                                tot_match, tot_toks);
                }
                std::printf("==============================================================================================\n");
                return 0;
            }

            // ----------------------------------------------------------------
            // Mode 1.5: Cold-DRAM Microkernel & Per-Op Layer Profiler
            // ----------------------------------------------------------------
            if (profile_layers) {
                id<MTLDevice> dev = (__bridge id<MTLDevice>)engine.metal_context().mtl_device_raw();
                id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)engine.metal_context().mtl_queue_raw();
                const auto& ldr = engine.loader();
                const auto& m = engine.manifest();
                const auto& kd = engine.kernel_dispatcher();

                id<MTLBuffer> x_buf = [dev newBufferWithLength:16384 * 2 options:MTLResourceStorageModeShared];
                id<MTLBuffer> y_buf = [dev newBufferWithLength:131072 * 4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> y_rot_buf = [dev newBufferWithLength:16384 * 2 options:MTLResourceStorageModeShared];
                id<MTLBuffer> aux_buf = [dev newBufferWithLength:16384 * 2 options:MTLResourceStorageModeShared];
                id<MTLBuffer> epi_buf = [dev newBufferWithLength:16384 * 2 options:MTLResourceStorageModeShared];
                id<MTLBuffer> sp_idx_buf = [dev newBufferWithLength:12288 * 4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> sp_val_buf = [dev newBufferWithLength:12288 * 4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> sp_nnz_buf = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
                std::memset(x_buf.contents, 0x3C, 16384 * 2);
                std::memset(aux_buf.contents, 0x3C, 16384 * 2);
                std::memset(epi_buf.contents, 0x3C, 16384 * 2);

                // Realistic 12.8% ReLU^2 active sparsity (nnz = 1569 / 12288) for sparse mlp.down_proj!
                constexpr uint32_t kProfNnz = 1569u;
                auto* sp_idx = static_cast<uint32_t*>(sp_idx_buf.contents);
                auto* sp_val = static_cast<float*>(sp_val_buf.contents);
                for (uint32_t i = 0; i < kProfNnz; ++i) {
                    sp_idx[i] = (i * 12288u) / kProfNnz;
                    sp_val[i] = 0.25f + 0.01f * float(i & 15u);
                }
                *static_cast<uint32_t*>(sp_nnz_buf.contents) = kProfNnz;

                // Separate Input/Output layers (0..13, 38..51) vs Recurrent layers (14..37) so mixed-dtype
                // models like 5b6b (affine6_g64 + rht128_lm5_g128 + affine6_g64_t_inline) report exact GB/s!
                std::vector<hm::LoadedTensor> mlp_up_io, mlp_up_rec, mlp_dn_io, mlp_dn_rec;
                std::vector<hm::LoadedTensor> gdp_v_io, gdp_v_rec, gdp_kqz_io, gdp_kqz_rec;
                std::vector<hm::LoadedTensor> gdp_vkqz_io, gdp_vkqz_rec, gdp_out_io, gdp_out_rec, gdp_ab;
                std::vector<hm::LoadedTensor> gqa_qkv_io, gqa_qkv_rec, gqa_o_io, gqa_o_rec;
                std::vector<hm::LoadedTensor> ad_dn_out, ad_dn_rec, ad_up_out, ad_up_rec;
                const auto& lt = m.dory2_config.layer_types;
                for (int l = 0; l < 52; ++l) {
                    const bool is_rec = (l >= 14 && l < 38);
                    const std::string p = "model.layers." + std::to_string(l) + ".";
                    if (lt[l] == "mlp") {
                        (is_rec ? mlp_up_rec : mlp_up_io).push_back(ldr.get_tensor(p + "mixer.up_proj.weight"));
                        (is_rec ? mlp_dn_rec : mlp_dn_io).push_back(ldr.get_tensor(p + "mixer.down_proj.weight"));
                    } else if (lt[l] == "linear_attention") {
                        if (m.find(p + "mixer.vkqz_proj.weight")) {
                            (is_rec ? gdp_vkqz_rec : gdp_vkqz_io).push_back(ldr.get_tensor(p + "mixer.vkqz_proj.weight"));
                        } else {
                            (is_rec ? gdp_v_rec : gdp_v_io).push_back(ldr.get_tensor(p + "mixer.v_proj.weight"));
                            (is_rec ? gdp_kqz_rec : gdp_kqz_io).push_back(ldr.get_tensor(p + "mixer.kqz_proj.weight"));
                        }
                        gdp_ab.push_back(ldr.get_tensor(p + "mixer.ab_proj.weight"));
                        (is_rec ? gdp_out_rec : gdp_out_io).push_back(ldr.get_tensor(p + "mixer.out_proj.weight"));
                    } else {
                        (is_rec ? gqa_qkv_rec : gqa_qkv_io).push_back(ldr.get_tensor(p + "mixer.qkv_proj.weight"));
                        (is_rec ? gqa_o_rec : gqa_o_io).push_back(ldr.get_tensor(p + "mixer.o_proj.weight"));
                    }
                    if (l >= 14) {
                        (is_rec ? ad_dn_rec : ad_dn_out).push_back(ldr.get_tensor(p + "loop_conditioning.down_proj.weight"));
                        (is_rec ? ad_up_rec : ad_up_out).push_back(ldr.get_tensor(p + "loop_conditioning.up_proj.weight"));
                    }
                }
                std::vector<hm::LoadedTensor> lm_head_v = {ldr.get_tensor("lm_head.weight")};

                auto bench_group = [&](const char* label, const std::vector<hm::LoadedTensor>& ws,
                                       uint32_t visits_k2, uint32_t visits_k4,
                                       bool out_f32, hm::DoryLinearEpilogue epi, int reps) {
                    if (ws.empty()) return;
                    uint64_t bytes_one = ws[0].entry->data_bytes + ws[0].entry->sb_bytes;
                    // Warmup 1 pass
                    {
                        id<MTLCommandBuffer> cb = [queue commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                        for (const auto& w : ws) {
                            hm::DoryLinearDesc d{};
                            d.x = hm::DoryBufferSlice::from(x_buf);
                            d.weight = &w;
                            d.y = hm::DoryBufferSlice::from(y_buf);
                            d.M = 1;
                            d.out_is_f32 = out_f32;
                            d.epilogue = epi;
                            d.epi_vec = hm::DoryBufferSlice::from(epi_buf);
                            d.aux_in = hm::DoryBufferSlice::from(aux_buf);
                            kd.encode_linear(enc, d);
                            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        }
                        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    }
                    double gpu_s = 0.0;
                    for (int r = 0; r < reps; ++r) {
                        id<MTLCommandBuffer> cb = [queue commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                        for (const auto& w : ws) {
                            hm::DoryLinearDesc d{};
                            d.x = hm::DoryBufferSlice::from(x_buf);
                            d.weight = &w;
                            d.y = hm::DoryBufferSlice::from(y_buf);
                            d.M = 1;
                            d.out_is_f32 = out_f32;
                            d.epilogue = epi;
                            d.epi_vec = hm::DoryBufferSlice::from(epi_buf);
                            d.aux_in = hm::DoryBufferSlice::from(aux_buf);
                            kd.encode_linear(enc, d);
                            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        }
                        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                        gpu_s += (cb.GPUEndTime - cb.GPUStartTime);
                    }
                    const double us_per_call = (gpu_s * 1e6) / (double(reps) * double(ws.size()));
                    const double gbs = (double(bytes_one) / 1e9) / (us_per_call / 1e6);
                    const double k2_ms = (us_per_call * double(visits_k2)) / 1000.0;
                    const double k4_ms = (us_per_call * double(visits_k4)) / 1000.0;
                    std::printf("  %-26s [%6lld x %5lld] (%-20s) | %6.1f us | %5.1f GB/s | K2=%5.2f ms | K4=%5.2f ms\n",
                                label, ws[0].entry->shape[0], ws[0].entry->shape[1],
                                std::string(hm::dtype_name(ws[0].entry->dtype)).c_str(),
                                us_per_call, gbs, k2_ms, k4_ms);
                };

                auto bench_sparse_inline = [&](const char* label, const std::vector<hm::LoadedTensor>& ws,
                                               uint32_t visits_k2, uint32_t visits_k4, int reps) {
                    if (ws.empty() || ws[0].entry->dtype != hm::DType::AFFINE6_G64_T_INLINE) return;
                    const uint64_t active_bytes = uint64_t(kProfNnz) * (3072ULL / 256ULL) * 208ULL;
                    {
                        id<MTLCommandBuffer> cb = [queue commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                        for (const auto& w : ws) {
                            hm::DorySparseDownInlineDesc sd{};
                            sd.active_idx = hm::DoryBufferSlice::from(sp_idx_buf);
                            sd.active_val = hm::DoryBufferSlice::from(sp_val_buf);
                            sd.nnz_buf = hm::DoryBufferSlice::from(sp_nnz_buf);
                            sd.weight = &w;
                            sd.y = hm::DoryBufferSlice::from(y_buf);
                            sd.epi_vec = hm::DoryBufferSlice::from(epi_buf);
                            sd.aux_in = hm::DoryBufferSlice::from(aux_buf);
                            sd.M = 1;
                            sd.epilogue = hm::DoryLinearEpilogue::GateResAdd;
                            kd.encode_mlp_down_sparse_a6_inline(enc, sd);
                            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        }
                        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    }
                    double gpu_s = 0.0;
                    for (int r = 0; r < reps; ++r) {
                        id<MTLCommandBuffer> cb = [queue commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                        for (const auto& w : ws) {
                            hm::DorySparseDownInlineDesc sd{};
                            sd.active_idx = hm::DoryBufferSlice::from(sp_idx_buf);
                            sd.active_val = hm::DoryBufferSlice::from(sp_val_buf);
                            sd.nnz_buf = hm::DoryBufferSlice::from(sp_nnz_buf);
                            sd.weight = &w;
                            sd.y = hm::DoryBufferSlice::from(y_buf);
                            sd.epi_vec = hm::DoryBufferSlice::from(epi_buf);
                            sd.aux_in = hm::DoryBufferSlice::from(aux_buf);
                            sd.M = 1;
                            sd.epilogue = hm::DoryLinearEpilogue::GateResAdd;
                            kd.encode_mlp_down_sparse_a6_inline(enc, sd);
                            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        }
                        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                        gpu_s += (cb.GPUEndTime - cb.GPUStartTime);
                    }
                    const double us_per_call = (gpu_s * 1e6) / (double(reps) * double(ws.size()));
                    const double gbs = (double(active_bytes) / 1e9) / (us_per_call / 1e6);
                    const double k2_ms = (us_per_call * double(visits_k2)) / 1000.0;
                    const double k4_ms = (us_per_call * double(visits_k4)) / 1000.0;
                    std::printf("  %-26s [%6lld x %5lld] (sparse@12.8%% nnz    ) | %6.1f us | %5.1f GB/s | K2=%5.2f ms | K4=%5.2f ms\n",
                                label, ws[0].entry->shape[0], ws[0].entry->shape[1],
                                us_per_call, gbs, k2_ms, k4_ms);
                };

                auto bench_ad_up_fused = [&](const char* label, const std::vector<hm::LoadedTensor>& ws,
                                             uint32_t visits_k2, uint32_t visits_k4, int reps) {
                    if (ws.empty() || ws[0].entry->dtype != hm::DType::RHT128_LM5_G128) return;
                    const uint64_t bytes_one = ws[0].entry->data_bytes + ws[0].entry->sb_bytes;
                    {
                        id<MTLCommandBuffer> cb = [queue commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                        for (const auto& w : ws) {
                            kd.encode_adapter_up_resadd_rht128_lm5_m1(
                                enc, hm::DoryBufferSlice::from(x_buf), w,
                                hm::DoryBufferSlice::from(aux_buf), hm::DoryBufferSlice::from(y_buf),
                                hm::DoryBufferSlice::from(y_rot_buf), 0x12345678u);
                            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        }
                        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    }
                    double gpu_s = 0.0;
                    for (int r = 0; r < reps; ++r) {
                        id<MTLCommandBuffer> cb = [queue commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                        for (const auto& w : ws) {
                            kd.encode_adapter_up_resadd_rht128_lm5_m1(
                                enc, hm::DoryBufferSlice::from(x_buf), w,
                                hm::DoryBufferSlice::from(aux_buf), hm::DoryBufferSlice::from(y_buf),
                                hm::DoryBufferSlice::from(y_rot_buf), 0x12345678u);
                            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        }
                        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                        gpu_s += (cb.GPUEndTime - cb.GPUStartTime);
                    }
                    const double us_per_call = (gpu_s * 1e6) / (double(reps) * double(ws.size()));
                    const double gbs = (double(bytes_one) / 1e9) / (us_per_call / 1e6);
                    const double k2_ms = (us_per_call * double(visits_k2)) / 1000.0;
                    const double k4_ms = (us_per_call * double(visits_k4)) / 1000.0;
                    std::printf("  %-26s [%6lld x %5lld] (fused 2xRHT+LM5     ) | %6.1f us | %5.1f GB/s | K2=%5.2f ms | K4=%5.2f ms\n",
                                label, ws[0].entry->shape[0], ws[0].entry->shape[1],
                                us_per_call, gbs, k2_ms, k4_ms);
                };

                std::vector<hm::LoadedTensor> mlp_dn_all = mlp_dn_io;
                mlp_dn_all.insert(mlp_dn_all.end(), mlp_dn_rec.begin(), mlp_dn_rec.end());

                std::printf("=================================================================================================================\n");
                std::printf("Cold-DRAM M=1 Microkernel Profile (%s, mode=%s) — Input/Out vs Recurrent Split\n",
                            model_dir.filename().c_str(),
                            std::string(hm::quant_mode_name(m.quant_mode)).c_str());
                std::printf("=================================================================================================================\n");
                bench_group("mlp.up_proj (In/Out)",    mlp_up_io,    13u, 13u, false, hm::DoryLinearEpilogue::Relu2, 4);
                bench_group("mlp.up_proj (Recurrent)", mlp_up_rec,   20u, 40u, false, hm::DoryLinearEpilogue::Relu2, 4);
                bench_sparse_inline("mlp.down_proj (Sparse)", mlp_dn_all, 33u, 53u, 8);
                bench_group("mlp.down_proj (Dense)",   mlp_dn_all,   33u, 53u, false, hm::DoryLinearEpilogue::GateResAdd, 2);
                bench_group("gdp.vkqz_proj (In/Out)",  gdp_vkqz_io,  12u, 12u, false, hm::DoryLinearEpilogue::None, 4);
                bench_group("gdp.vkqz_proj (Rec)",     gdp_vkqz_rec, 22u, 44u, false, hm::DoryLinearEpilogue::None, 4);
                bench_group("gdp.v_proj (In/Out)",     gdp_v_io,     12u, 12u, false, hm::DoryLinearEpilogue::None, 4);
                bench_group("gdp.v_proj (Rec)",        gdp_v_rec,    22u, 44u, false, hm::DoryLinearEpilogue::None, 4);
                bench_group("gdp.kqz_proj (In/Out)",   gdp_kqz_io,   12u, 12u, false, hm::DoryLinearEpilogue::None, 4);
                bench_group("gdp.kqz_proj (Rec)",      gdp_kqz_rec,  22u, 44u, false, hm::DoryLinearEpilogue::None, 4);
                bench_group("gdp.ab_proj (All)",       gdp_ab,       34u, 56u, false, hm::DoryLinearEpilogue::None, 8);
                bench_group("gdp.out_proj (In/Out)",   gdp_out_io,   12u, 12u, false, hm::DoryLinearEpilogue::GateResAdd, 4);
                bench_group("gdp.out_proj (Rec)",      gdp_out_rec,  22u, 44u, false, hm::DoryLinearEpilogue::GateResAdd, 4);
                bench_group("gqa.qkv_proj (In/Out)",   gqa_qkv_io,    3u,  3u, false, hm::DoryLinearEpilogue::None, 8);
                bench_group("gqa.qkv_proj (Rec)",      gqa_qkv_rec,   6u, 12u, false, hm::DoryLinearEpilogue::None, 8);
                bench_group("gqa.o_proj (In/Out)",     gqa_o_io,      3u,  3u, false, hm::DoryLinearEpilogue::GateResAdd, 8);
                bench_group("gqa.o_proj (Rec)",        gqa_o_rec,     6u, 12u, false, hm::DoryLinearEpilogue::GateResAdd, 8);
                bench_group("adapter.down (Out)",      ad_dn_out,    14u, 14u, false, hm::DoryLinearEpilogue::AdapterGateMul, 8);
                bench_group("adapter.down (Rec)",      ad_dn_rec,    48u, 96u, false, hm::DoryLinearEpilogue::AdapterGateMul, 8);
                bench_group("adapter.up (Out)",        ad_up_out,    14u, 14u, false, hm::DoryLinearEpilogue::ResAdd, 8);
                bench_group("adapter.up (Rec plain)",  ad_up_rec,    48u, 96u, false, hm::DoryLinearEpilogue::ResAdd, 8);
                bench_ad_up_fused("adapter.up (Rec fused)", ad_up_rec, 48u, 96u, 8);
                bench_group("lm_head",                 lm_head_v,     1u,  1u, true,  hm::DoryLinearEpilogue::None, 4);
                std::printf("=================================================================================================================\n");
                return 0;
            }

            std::printf("==========================================================================\n");
            std::printf("HeavyMetal Engine 7 — Dory 2.0 4B on %s\n",
                        engine.metal_context().device_info().name.c_str());
            std::printf("Model     : %s (quant=%s, %.2f GiB weights, load=%.2f ms)\n",
                        model_dir.filename().c_str(),
                        std::string(hm::quant_mode_name(engine.manifest().quant_mode)).c_str(),
                        static_cast<double>(engine.manifest().weights_file_bytes) / (1024.0 * 1024.0 * 1024.0),
                        engine.loader().last_load_ms());
            std::printf("Config    : kv_mode=%s, kv_quant=%s, wy_prefill=%d, max_seq=%u, planes=%u\n",
                        std::string(hm::dory2_kv_mode_name(kv_mode)).c_str(),
                        std::string(hm::dory_kv_quant_name(kv_quant)).c_str(),
                        wy_prefill ? 1 : 0,
                        cfg.max_seq,
                        engine.num_kv_planes());
            std::printf("==========================================================================\n");

            // ----------------------------------------------------------------
            // Mode 2: Real Chat Prompt Generation
            // ----------------------------------------------------------------
            if (has_prompt) {
                if (!engine.has_tokenizer()) {
                    throw std::runtime_error("Tokenizer not loaded from " + model_dir.string());
                }
                hm::ChatTemplateRequest creq;
                creq.add_generation_prompt = true;
                creq.enable_thinking = enable_thinking;
                hm::JsonValue umsg = hm::JsonValue::object();
                umsg.set("role", hm::JsonValue("user"));
                umsg.set("content", hm::JsonValue(user_prompt));
                creq.messages.push_back(std::move(umsg));

                const auto rendered = hm::Dory2ChatRenderer::render_tokens(engine.tokenizer(), creq);
                const uint32_t eff_burst = (burst_arg > 0u) ? burst_arg : 8u;

                hm::SamplingParams sp;
                sp.temperature = 0.0f;
                sp.max_tokens = gen_tokens;
                sp.stop_token_ids = engine.tokenizer().eos_ids();

                for (uint32_t K : loop_sweep) {
                    std::vector<int32_t> gen_ids;
                    const auto st = engine.generate(
                        rendered.token_ids, sp, gen_ids, K, eff_burst, 0u, nullptr
                    );
                    const std::string decoded = engine.tokenizer().decode(gen_ids, /*skip_special=*/true);
                    std::printf("\n[Prompt | K=%u | burst=%u | prompt=%u tok (%.1f ms, %.1f tok/s) | gen=%u tok (%.1f ms, %.1f tok/s)]\n",
                                K, eff_burst,
                                st.prompt_tokens, st.prefill_ms, st.prefill_tok_per_sec(),
                                st.generated_tokens, st.decode_ms, st.decode_tok_per_sec());
                    std::printf("Output:\n%s\n", decoded.c_str());
                }
                return 0;
            }

            // ----------------------------------------------------------------
            // Mode 3: Synthetic Prefill + Decode Benchmark Sweep
            // ----------------------------------------------------------------
            std::vector<uint32_t> bursts_to_run;
            if (burst_arg == 0u) {
                bursts_to_run = {1u, 8u};
            } else {
                bursts_to_run = {burst_arg};
            }

            for (uint32_t K : loop_sweep) {
                const double rd_bytes = estimate_decode_read_bytes(engine.manifest(), K);
                std::printf("\n--- Loop Budget K=%u (eff_depth=%u, est_decode_traffic=%.2f GB/tok) ---\n",
                            K, 28u + 24u * K, rd_bytes / 1e9);

                // Prefill sweep
                for (uint32_t plen : prompt_lens) {
                    std::vector<int32_t> ids(plen);
                    for (uint32_t i = 0; i < plen; ++i) ids[i] = 1000 + int32_t(i % 10000);
                    engine.reset_slot(0u);
                    int32_t first_tok = 0;
                    const auto t0 = std::chrono::steady_clock::now();
                    engine.forward(ids.data(), plen, nullptr, nullptr, &first_tok, K, 0u, nullptr);
                    const double ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0).count();
                    std::printf("  Prefill M=%5u : %8.2f ms | %8.1f tok/s\n",
                                plen, ms, 1000.0 * double(plen) / std::max(ms, 1e-6));
                }

                // Decode sweep (step-by-step & GPU burst, verifying exact parity when both run!)
                const uint32_t dec_ctx = prompt_lens.front();
                std::vector<int32_t> ctx_ids(dec_ctx);
                for (uint32_t i = 0; i < dec_ctx; ++i) ctx_ids[i] = 1000 + int32_t(i % 10000);

                std::vector<int32_t> ref_toks;
                for (uint32_t B : bursts_to_run) {
                    engine.reset_slot(0u);
                    int32_t tok = 0;
                    engine.forward(ctx_ids.data(), dec_ctx, nullptr, nullptr, &tok, K, 0u, nullptr);
                    // 2 warmup steps before timing
                    for (int w = 0; w < 2; ++w) {
                        engine.forward(&tok, 1u, nullptr, nullptr, &tok, K, 0u, nullptr);
                    }

                    std::vector<int32_t> out_toks(gen_tokens);
                    const auto t0 = std::chrono::steady_clock::now();
                    if (B == 1u) {
                        for (uint32_t s = 0; s < gen_tokens; ++s) {
                            engine.forward(&tok, 1u, nullptr, nullptr, &tok, K, 0u, nullptr);
                            out_toks[s] = tok;
                        }
                    } else {
                        uint32_t done = 0u;
                        while (done < gen_tokens) {
                            const uint32_t step = std::min(B, gen_tokens - done);
                            engine.decode_burst_greedy(tok, step, out_toks.data() + done, K, 0u, false);
                            tok = out_toks[done + step - 1u];
                            done += step;
                        }
                    }
                    const double ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0).count();
                    const double ms_tok = ms / std::max<uint32_t>(gen_tokens, 1u);
                    const double tps = 1000.0 / std::max(ms_tok, 1e-6);
                    const double bw_gbs = (rd_bytes / 1e9) / (ms_tok / 1000.0);

                    if (B == 1u) {
                        ref_toks = out_toks;
                        std::printf("  Decode  B=%2u    (ctx=%5u, %3u tok): %6.2f ms/tok | %6.1f tok/s | ~%5.1f GB/s eff\n",
                                    B, dec_ctx, gen_tokens, ms_tok, tps, bw_gbs);
                    } else if (!ref_toks.empty()) {
                        uint32_t matches = 0u;
                        for (uint32_t s = 0; s < gen_tokens; ++s) {
                            if (ref_toks[s] == out_toks[s]) ++matches;
                        }
                        std::printf("  Decode  B=%2u    (ctx=%5u, %3u tok): %6.2f ms/tok | %6.1f tok/s | ~%5.1f GB/s eff | parity=%u/%u\n",
                                    B, dec_ctx, gen_tokens, ms_tok, tps, bw_gbs, matches, gen_tokens);
                        if (matches != gen_tokens) {
                            std::fprintf(stderr, "ERROR: Burst B=%u parity mismatch (%u/%u) at K=%u!\n",
                                         B, matches, gen_tokens, K);
                            return 2;
                        }
                    } else {
                        std::printf("  Decode  B=%2u    (ctx=%5u, %3u tok): %6.2f ms/tok | %6.1f tok/s | ~%5.1f GB/s eff\n",
                                    B, dec_ctx, gen_tokens, ms_tok, tps, bw_gbs);
                    }
                }
            }
            std::printf("==========================================================================\n");
            return 0;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "ERROR: %s\n", e.what());
            return 1;
        }
    }
}
