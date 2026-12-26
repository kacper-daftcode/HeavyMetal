#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "hm/chat_template.hpp"
#include "hm/json.hpp"
#include "hm/nemochonk_engine.hpp"
#include "hm/pixtral_preprocess.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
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
        "  --model <hmq_dir>          Path to NemoChonk HMQ checkpoint directory\n"
        "  --kv <bf16|q8_0|trellis4b> KV cache format (default: q8_0)\n"
        "  --mtp-k <0..3>             MTP speculative depth (default: 0)\n"
        "  --max-seq <N>              Max sequence length (default: 32768)\n"
        "  --max-slots <C>            Concurrent slots (default: 1)\n"
        "  --prefill-chunk <N>        Prefill chunk size (default: 512)\n"
        "  --wy-prefill <0|1>         1 = WY-NAX GDP prefill (default), 0 = FP32 seq\n"
        "  --sparse-w2 <0|1>          1 = Sparse AFFINE6_G64_T_INLINE w2 (default), 0 = dense\n"
        "  --dsa-topk <N>             Override DSA top-k (default: 0 = 2048)\n"
        "  --gen-tokens <N>           Tokens to generate (default: 64)\n"
        "  --prompt <text>            Run real chat prompt with Mistral 5 v15 template\n"
        "  --effort <low|high|max>    Reasoning effort for --prompt (default: low)\n"
        "  --image <path>             Image file (PNG/JPEG/WebP) for multimodal --prompt\n"
        "  --temp <float>             Sampling temperature (default: 0.0 greedy)\n"
        "  --dump-debug <dir>         Dump parity tensors + manifest.json to <dir>\n"
        "  --tokens <csv>             Comma-separated token IDs for --dump-debug / --prompt-ids\n"
        "  --prefill-split <N>        Mixed prefill(N) + seq decode(T-N) in --dump-debug\n"
        "  --dump-vision-in <f32.bin> Raw float32 CHW [3,H,W] file for standalone Vision dump\n"
        "  --dump-vision-hw <H,W>     Dimensions for --dump-vision-in (default: 224,224)\n"
        "  --no-mtp                   Disable MTP loading/dumping\n"
        "  --verify-mtp-equiv         Verify exact K=0 vs K=1/2/3 greedy match (math/code/Polish)\n"
        "  --verify-state-ops         Verify anchor capture/restore, rollback atomicity, suffix scoring\n"
        "  --profile-m1               Print per-phase GPU M=1 decode profile breakdown\n"
        "  --bench-prefill <csv>      Benchmark cold prefill lengths (e.g. 1024,4096,16384)\n"
        "  --bench-batch <csv>        Benchmark continuous batched decode C (e.g. 1,4,8)\n"
        "  --bench-vision             Benchmark Pixtral 30L Vision at 224x224 and 448x448\n"
        "  --bench-all                Run complete M5 Max Gate 3 benchmark suite\n"
        "  --json-out <path>          Write JSON summary to <path>\n"
        "  --help                     Show this help\n",
        prog
    );
}

std::vector<int32_t> parse_i32_csv(const std::string& s) {
    std::vector<int32_t> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) out.push_back(static_cast<int32_t>(std::stol(tok)));
    }
    return out;
}

std::vector<uint32_t> parse_u32_csv(const std::string& s) {
    std::vector<uint32_t> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) out.push_back(static_cast<uint32_t>(std::stoul(tok)));
    }
    return out;
}

std::vector<float> read_f32_file(const std::filesystem::path& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) throw std::runtime_error("Cannot open float32 file: " + path.string());
    const std::streamsize bytes = ifs.tellg();
    if (bytes < 0 || (bytes % 4) != 0) {
        throw std::runtime_error("Invalid float32 binary size: " + path.string());
    }
    ifs.seekg(0, std::ios::beg);
    std::vector<float> data(static_cast<size_t>(bytes / 4));
    ifs.read(reinterpret_cast<char*>(data.data()), bytes);
    return data;
}

void write_f32_file(const std::filesystem::path& path, const float* data, size_t n) {
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) throw std::runtime_error("Cannot open output file: " + path.string());
    ofs.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(n * sizeof(float)));
}

hm::NemoChonkImageInput make_synthetic_image(uint32_t size) {
    std::vector<uint8_t> rgb(size * size * 3u, 245u);
    for (uint32_t y = 0; y < size; ++y) {
        for (uint32_t x = 0; x < size; ++x) {
            const float fx = float(x) / float(size);
            const float fy = float(y) / float(size);
            uint8_t* px = &rgb[(y * size + x) * 3u];
            if (fx >= 0.08f && fx <= 0.44f && fy >= 0.09f && fy <= 0.45f) {
                px[0] = 225; px[1] = 25; px[2] = 25;
            } else {
                const float dx = fx - 0.74f, dy = fy - 0.27f;
                if (dx * dx + dy * dy <= 0.18f * 0.18f) {
                    px[0] = 25; px[1] = 65; px[2] = 225;
                } else if (fy >= 0.54f && fy <= 0.91f &&
                           std::fabs(fx - 0.50f) <= (fy - 0.54f) * 0.60f) {
                    px[0] = 20; px[1] = 175; px[2] = 45;
                }
            }
        }
    }
    hm::PixtralImageConfig icfg;
    const auto prep = hm::pixtral_preprocess_rgb(rgb.data(), static_cast<int32_t>(size),
                                                 static_cast<int32_t>(size), icfg);
    return hm::NemoChonkImageInput::from_preprocessed(prep);
}

std::vector<int32_t> render_user_prompt(
    const hm::TekkenTokenizer& tok,
    const std::string& text,
    const std::string& effort = "low"
) {
    hm::ChatTemplateRequest req;
    req.add_generation_prompt = true;
    req.reasoning_effort = effort;
    hm::JsonValue msg = hm::JsonValue::object();
    msg.set("role", hm::JsonValue("user"));
    msg.set("content", hm::JsonValue(text));
    req.messages.push_back(std::move(msg));
    return hm::Mistral5ChatRenderer::render_tokens(tok, req).token_ids;
}

double gib(uint64_t bytes) noexcept {
    return static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0);
}

struct PromptCase {
    const char* name;
    const char* text;
};

constexpr PromptCase kBenchPrompts[] = {
    {"math",   "Compute 37 * 43 step by step and give the final integer answer."},
    {"python", "Write a concise Python function `is_palindrome(s: str) -> bool` ignoring case and non-alphanumeric characters."},
    {"polish", "Wyjaśnij w trzech krótkich zdaniach po polsku, czym jest kwantyzacja sieci neuronowych."},
};

} // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        std::filesystem::path model_dir;
        hm::NemoChonkKvQuant kv_quant = hm::NemoChonkKvQuant::Q8_0_G64;
        uint32_t mtp_k = 0u;
        uint32_t max_seq = 32768u;
        uint32_t max_slots = 1u;
        uint32_t prefill_chunk = 512u;
        bool wy_prefill = true;
        bool sparse_w2 = true;
        bool enable_mtp = true;
        uint32_t dsa_topk = 0u;
        uint32_t gen_tokens = 64u;
        std::string user_prompt;
        bool has_prompt = false;
        std::string effort = "low";
        std::filesystem::path image_path;
        float temp = 0.0f;

        std::filesystem::path dump_dir;
        std::string tokens_csv;
        uint32_t prefill_split = 0u;
        std::filesystem::path dump_vis_in;
        uint32_t dump_vis_h = 224u, dump_vis_w = 224u;

        bool verify_mtp_equiv = false;
        bool verify_state_ops = false;
        bool profile_m1 = false;
        std::vector<uint32_t> bench_prefill_lens;
        std::vector<uint32_t> bench_batch_sizes;
        bool bench_vision = false;
        bool bench_all = false;
        std::filesystem::path json_out;

        try {
            for (int i = 1; i < argc; ++i) {
                const std::string arg = argv[i];
                auto need = [&](const char* fl) -> std::string {
                    if (i + 1 >= argc) throw std::invalid_argument(std::string("Missing value for ") + fl);
                    return argv[++i];
                };
                if (arg == "--help" || arg == "-h") {
                    print_usage(argv[0]);
                    return 0;
                } else if (arg == "--model") {
                    model_dir = need("--model");
                } else if (arg == "--kv") {
                    const std::string v = need("--kv");
                    if (!hm::parse_nemochonk_kv_quant(v, kv_quant)) {
                        throw std::invalid_argument("Invalid --kv: " + v);
                    }
                } else if (arg == "--mtp-k") {
                    mtp_k = static_cast<uint32_t>(std::stoul(need("--mtp-k")));
                } else if (arg == "--max-seq") {
                    max_seq = static_cast<uint32_t>(std::stoul(need("--max-seq")));
                } else if (arg == "--max-slots") {
                    max_slots = static_cast<uint32_t>(std::stoul(need("--max-slots")));
                } else if (arg == "--prefill-chunk") {
                    prefill_chunk = static_cast<uint32_t>(std::stoul(need("--prefill-chunk")));
                } else if (arg == "--wy-prefill") {
                    wy_prefill = (std::stoi(need("--wy-prefill")) != 0);
                } else if (arg == "--sparse-w2") {
                    sparse_w2 = (std::stoi(need("--sparse-w2")) != 0);
                } else if (arg == "--dsa-topk") {
                    dsa_topk = static_cast<uint32_t>(std::stoul(need("--dsa-topk")));
                } else if (arg == "--gen-tokens") {
                    gen_tokens = static_cast<uint32_t>(std::stoul(need("--gen-tokens")));
                } else if (arg == "--prompt") {
                    user_prompt = need("--prompt");
                    has_prompt = true;
                } else if (arg == "--effort") {
                    effort = need("--effort");
                } else if (arg == "--image") {
                    image_path = need("--image");
                } else if (arg == "--temp") {
                    temp = std::stof(need("--temp"));
                } else if (arg == "--dump-debug") {
                    dump_dir = need("--dump-debug");
                } else if (arg == "--tokens") {
                    tokens_csv = need("--tokens");
                } else if (arg == "--prefill-split") {
                    prefill_split = static_cast<uint32_t>(std::stoul(need("--prefill-split")));
                } else if (arg == "--dump-vision-in") {
                    dump_vis_in = need("--dump-vision-in");
                } else if (arg == "--dump-vision-hw") {
                    const auto hw = parse_u32_csv(need("--dump-vision-hw"));
                    if (hw.size() != 2u) throw std::invalid_argument("--dump-vision-hw expects H,W");
                    dump_vis_h = hw[0];
                    dump_vis_w = hw[1];
                } else if (arg == "--no-mtp") {
                    enable_mtp = false;
                } else if (arg == "--verify-mtp-equiv") {
                    verify_mtp_equiv = true;
                } else if (arg == "--verify-state-ops") {
                    verify_state_ops = true;
                } else if (arg == "--profile-m1") {
                    profile_m1 = true;
                } else if (arg == "--bench-prefill") {
                    bench_prefill_lens = parse_u32_csv(need("--bench-prefill"));
                } else if (arg == "--bench-batch") {
                    bench_batch_sizes = parse_u32_csv(need("--bench-batch"));
                } else if (arg == "--bench-vision") {
                    bench_vision = true;
                } else if (arg == "--bench-all") {
                    bench_all = true;
                } else if (arg == "--json-out") {
                    json_out = need("--json-out");
                } else if (!arg.empty() && arg[0] != '-' && model_dir.empty()) {
                    model_dir = arg;
                } else {
                    throw std::invalid_argument("Unknown option: " + arg);
                }
            }

            if (model_dir.empty()) {
                if (const char* env = std::getenv("HM_NEMOCHONK_HMQ_DIR"); env && env[0] != '\0') {
                    model_dir = env;
                }
            }
            if (model_dir.empty() || !std::filesystem::exists(model_dir / "weights.hmq")) {
                print_usage(argv[0]);
                return 1;
            }

            if (bench_all) {
                max_slots = std::max(max_slots, 8u);
                max_seq = std::max(max_seq, 20480u);
                if (bench_prefill_lens.empty()) bench_prefill_lens = {1024u, 4096u, 16384u};
                if (bench_batch_sizes.empty()) bench_batch_sizes = {1u, 4u, 8u};
                bench_vision = true;
                verify_mtp_equiv = true;
                verify_state_ops = true;
                profile_m1 = true;
            }
            if (!bench_batch_sizes.empty()) {
                const uint32_t max_c = *std::max_element(bench_batch_sizes.begin(), bench_batch_sizes.end());
                max_slots = std::max(max_slots, max_c);
            }
            if (!bench_prefill_lens.empty()) {
                const uint32_t max_p = *std::max_element(bench_prefill_lens.begin(), bench_prefill_lens.end());
                max_seq = std::max(max_seq, max_p + 256u);
            }

            hm::NemoChonkEngineConfig cfg;
            cfg.model_dir = model_dir;
            cfg.kv_quant = kv_quant;
            cfg.max_seq = max_seq;
            cfg.max_slots = max_slots;
            cfg.prefill_chunk = prefill_chunk;
            cfg.use_wy_prefill = wy_prefill;
            cfg.enable_sparse_w2 = sparse_w2;
            cfg.enable_mtp = enable_mtp;
            cfg.mtp_draft_k = std::max(mtp_k, 3u);
            cfg.dsa_topk_override = dsa_topk;
            cfg.preload_vision = false;
            cfg.load_tokenizer = true;

            const auto t_load0 = std::chrono::steady_clock::now();
            hm::NemoChonkEngine engine;
            engine.load(cfg);
            const double load_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_load0).count();

            hm::JsonValue jrep = hm::JsonValue::object();
            jrep.set("model", hm::JsonValue(model_dir.filename().string()));
            jrep.set("quant_mode", hm::JsonValue(std::string(hm::quant_mode_name(engine.manifest().quant_mode))));
            jrep.set("kv_quant", hm::JsonValue(std::string(hm::nemochonk_kv_quant_name(kv_quant))));
            jrep.set("load_ms", hm::JsonValue(load_ms));

            // ----------------------------------------------------------------
            // Mode 1: Exact Parity Debug Dump (for verify_nemochonk_vs_pytorch.py)
            // ----------------------------------------------------------------
            if (!dump_dir.empty()) {
                std::vector<int32_t> toks = parse_i32_csv(tokens_csv);
                std::vector<hm::NemoChonkImageInput> imgs;
                if (!dump_vis_in.empty()) {
                    hm::NemoChonkImageInput vi;
                    vi.pixel_values_chw = read_f32_file(dump_vis_in);
                    vi.height = dump_vis_h;
                    vi.width = dump_vis_w;
                    imgs.push_back(std::move(vi));
                }
                if (!toks.empty()) {
                    const auto t0 = std::chrono::steady_clock::now();
                    // Only pass images into prefill if prompt actually contains [IMG] tokens!
                    bool has_img_toks = false;
                    for (int32_t id : toks) {
                        if (id == engine.nemochonk_config().vision_image_token_id) {
                            has_img_toks = true;
                            break;
                        }
                    }
                    engine.dump_debug(toks, dump_dir, prefill_split, enable_mtp,
                                      has_img_toks ? std::span<const hm::NemoChonkImageInput>(imgs)
                                                   : std::span<const hm::NemoChonkImageInput>{});
                    if (!imgs.empty() && !has_img_toks) {
                        // Standalone vision dump alongside text parity dump
                        double vms = 0.0;
                        const auto vembs = engine.encode_images(imgs, &vms);
                        std::vector<float> vf32(vembs[0].size());
                        for (size_t k = 0; k < vf32.size(); ++k) vf32[k] = hm::bf16_to_float(vembs[0][k]);
                        write_f32_file(dump_dir / "vision_output_embeds.bin", vf32.data(), vf32.size());
                        std::printf("[dump-debug] standalone Vision (%ux%u -> %zu tokens) in %.2f ms\n",
                                    dump_vis_h, dump_vis_w, vf32.size() / hm::kNcHiddenSize, vms);
                    }
                    const double ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0).count();
                    std::printf("[dump-debug] T=%zu split=%u kv=%s mtp=%d -> %s (%.1f ms)\n",
                                toks.size(), prefill_split,
                                std::string(hm::nemochonk_kv_quant_name(kv_quant)).c_str(),
                                enable_mtp ? 1 : 0, dump_dir.c_str(), ms);
                } else if (!imgs.empty()) {
                    std::filesystem::create_directories(dump_dir);
                    double vms = 0.0;
                    const auto vembs = engine.encode_images(imgs, &vms);
                    std::vector<float> vf32(vembs[0].size());
                    for (size_t k = 0; k < vf32.size(); ++k) vf32[k] = hm::bf16_to_float(vembs[0][k]);
                    write_f32_file(dump_dir / "vision_output_embeds.bin", vf32.data(), vf32.size());
                    std::printf("[dump-debug] Vision-only (%ux%u -> %zu tokens) -> %s (%.2f ms)\n",
                                dump_vis_h, dump_vis_w, vf32.size() / hm::kNcHiddenSize,
                                dump_dir.c_str(), vms);
                } else {
                    throw std::invalid_argument("--dump-debug requires --tokens and/or --dump-vision-in");
                }
                return 0;
            }

            // Warmup & report text-only memory footprint
            const uint64_t text_gpu_bytes = engine.gpu_total_bytes();
            const double wake_ms = engine.warmup();
            jrep.set("wake_ms", hm::JsonValue(wake_ms));
            jrep.set("gpu_text_only_gib", hm::JsonValue(gib(text_gpu_bytes)));
            jrep.set("gpu_weights_gib", hm::JsonValue(gib(engine.gpu_weight_bytes())));
            jrep.set("gpu_state_gib", hm::JsonValue(gib(engine.gpu_state_bytes())));
            jrep.set("gpu_scratch_gib", hm::JsonValue(gib(engine.gpu_scratch_bytes())));

            std::printf("=========================================================================================\n");
            std::printf("HeavyMetal Engine 8 — NemoChonk-Nano-95B-A7B (%s, mode=%s, kv=%s, slots=%u, max_seq=%u)\n",
                        model_dir.filename().c_str(),
                        std::string(hm::quant_mode_name(engine.manifest().quant_mode)).c_str(),
                        std::string(hm::nemochonk_kv_quant_name(kv_quant)).c_str(),
                        max_slots, max_seq);
            std::printf("  Load: %.1f ms | Wake (1-tok warmup): %.1f ms | GPU Text-Only: %.2f GiB "
                        "(weights=%.2f, state=%.2f, scratch=%.2f)\n",
                        load_ms, wake_ms, gib(text_gpu_bytes),
                        gib(engine.gpu_weight_bytes()), gib(engine.gpu_state_bytes()),
                        gib(engine.gpu_scratch_bytes()));
            std::printf("=========================================================================================\n");
            std::fflush(stdout);

            // ----------------------------------------------------------------
            // Mode 2: Interactive Prompt Generation (Text or Multimodal Image)
            // ----------------------------------------------------------------
            if (has_prompt || !tokens_csv.empty()) {
                std::vector<int32_t> prompt_ids;
                std::vector<hm::NemoChonkImageInput> imgs;

                if (!tokens_csv.empty()) {
                    prompt_ids = parse_i32_csv(tokens_csv);
                    if (!dump_vis_in.empty()) {
                        hm::NemoChonkImageInput vi;
                        vi.pixel_values_chw = read_f32_file(dump_vis_in);
                        vi.height = dump_vis_h;
                        vi.width = dump_vis_w;
                        imgs.push_back(std::move(vi));
                    } else if (!image_path.empty()) {
                        const auto pimg = hm::pixtral_preprocess_image_file(image_path);
                        imgs.push_back(hm::NemoChonkImageInput::from_preprocessed(pimg));
                    }
                } else {
                    hm::ChatTemplateRequest creq;
                    creq.add_generation_prompt = true;
                    creq.reasoning_effort = effort;
                    hm::JsonValue msg = hm::JsonValue::object();
                    msg.set("role", hm::JsonValue("user"));
                    if (!image_path.empty()) {
                        hm::JsonValue content = hm::JsonValue::array();
                        hm::JsonValue ic = hm::JsonValue::object();
                        ic.set("type", hm::JsonValue("image_url"));
                        hm::JsonValue iu = hm::JsonValue::object();
                        iu.set("url", hm::JsonValue("file://" + std::filesystem::absolute(image_path).string()));
                        ic.set("image_url", std::move(iu));
                        content.push_back(std::move(ic));
                        hm::JsonValue tc = hm::JsonValue::object();
                        tc.set("type", hm::JsonValue("text"));
                        tc.set("text", hm::JsonValue(user_prompt));
                        content.push_back(std::move(tc));
                        msg.set("content", std::move(content));
                    } else {
                        msg.set("content", hm::JsonValue(user_prompt));
                    }
                    creq.messages.push_back(std::move(msg));
                    const auto rendered = hm::Mistral5ChatRenderer::render_tokens(engine.tokenizer(), creq);
                    prompt_ids = rendered.token_ids;
                    for (const auto& pi : rendered.preprocessed_images) {
                        imgs.push_back(hm::NemoChonkImageInput::from_preprocessed(pi));
                    }
                }

                hm::SamplingParams sp;
                sp.temperature = temp;
                sp.max_tokens = gen_tokens;
                sp.stop_token_ids = engine.has_tokenizer() ? engine.tokenizer().eos_ids() : std::vector<int32_t>{2};

                std::vector<int32_t> gen_ids;
                const auto gres = engine.generate(
                    prompt_ids, sp, gen_ids, mtp_k, 0u, imgs,
                    [](int32_t, std::string_view piece) {
                        std::fwrite(piece.data(), 1, piece.size(), stdout);
                        std::fflush(stdout);
                    });
                std::printf("\n-----------------------------------------------------------------------------------------\n");
                std::printf("[gen] prompt=%u tok | gen=%u tok | vision=%.1f ms | prefill=%.1f ms (%.1f tok/s) | "
                            "decode=%.1f ms (%.1f tok/s)",
                            gres.stats.prompt_tokens, gres.stats.generated_tokens,
                            gres.stats.vision_ms, gres.stats.prefill_ms, gres.stats.prefill_tok_per_sec(),
                            gres.stats.decode_ms, gres.stats.decode_tok_per_sec());
                if (gres.mtp_draft_k > 0u) {
                    std::printf(" | MTP K=%u acc=%.1f%% (%.2f/%u)",
                                gres.mtp_draft_k, gres.mtp_acceptance_rate() * 100.0,
                                gres.mtp_mean_accepted_per_cycle(), gres.mtp_draft_k);
                }
                std::printf("\n");

                if (!json_out.empty()) {
                    hm::JsonValue jids = hm::JsonValue::array();
                    for (int32_t id : gen_ids) jids.push_back(hm::JsonValue(static_cast<int64_t>(id)));
                    jrep.set("generated_ids", std::move(jids));
                    if (engine.has_tokenizer()) {
                        jrep.set("generated_text", hm::JsonValue(engine.tokenizer().decode(gen_ids, true)));
                    }
                    jrep.set("decode_tok_per_sec", hm::JsonValue(gres.stats.decode_tok_per_sec()));
                    jrep.set("prefill_tok_per_sec", hm::JsonValue(gres.stats.prefill_tok_per_sec()));
                    jrep.set("vision_ms", hm::JsonValue(gres.stats.vision_ms));
                    jrep.set("mtp_acceptance_rate", hm::JsonValue(gres.mtp_acceptance_rate()));
                    std::ofstream ofs(json_out, std::ios::binary);
                    ofs << hm::dump_json_python(jrep) << "\n";
                }
                return 0;
            }

            // ----------------------------------------------------------------
            // Mode 3: Transactional State Ops Verification
            // ----------------------------------------------------------------
            if (verify_state_ops) {
                std::printf("\n[1] Transactional State Ops Verification (Anchor, Rollback, Suffix Scoring, Sparse Top-8)\n");
                const auto p_ids = render_user_prompt(engine.tokenizer(), kBenchPrompts[0].text, "low");
                const size_t split = p_ids.size() / 2;
                const uint32_t V = static_cast<uint32_t>(engine.nemochonk_config().vocab_size);

                // (a) Anchor save/restore exact logit parity
                engine.reset_slot(0u);
                engine.prefill_slot(0u, std::span<const int32_t>(p_ids.data(), split));
                const auto anchor = engine.capture_anchor(0u);
                const auto saved_pages = engine.slot_page_table(0u);

                std::vector<float> ref_logits(V);
                engine.prefill_slot(0u, std::span<const int32_t>(p_ids.data() + split, p_ids.size() - split),
                                    {}, ref_logits.data());

                // Corrupt slot 0, then restore anchor + page table and re-run suffix
                engine.reset_slot(0u);
                engine.restore_anchor_with_page_table(0u, anchor, saved_pages);
                std::vector<float> rest_logits(V);
                engine.prefill_slot(0u, std::span<const int32_t>(p_ids.data() + split, p_ids.size() - split),
                                    {}, rest_logits.data());

                float max_d = 0.0f;
                for (uint32_t i = 0; i < V; ++i) max_d = std::max(max_d, std::fabs(ref_logits[i] - rest_logits[i]));

                // (b) Transactional failure atomicity: bad magic must leave slot completely untouched!
                const uint32_t pre_seq = engine.slot_seq_len(0u);
                std::vector<uint8_t> bad_blob = anchor;
                bad_blob[0] ^= 0xFFu;
                bool threw = false;
                try {
                    engine.restore_anchor(0u, bad_blob);
                } catch (const std::exception&) {
                    threw = true;
                }
                const bool atomic_ok = threw && (engine.slot_seq_len(0u) == pre_seq);

                // (c) score_suffix_logits state invariance
                engine.restore_anchor_with_page_table(0u, anchor, saved_pages);
                std::vector<float> suffix_logits;
                engine.score_suffix_logits(
                    0u, std::span<const int32_t>(p_ids.data() + split, p_ids.size() - split), suffix_logits);
                const uint32_t suf_seq_after = engine.slot_seq_len(0u);
                const bool suf_seq_ok = (suf_seq_after == split);
                double dot_s = 0.0, nr_s = 0.0, ns_s = 0.0;
                float suf_diff = 0.0f;
                const size_t last_off = (p_ids.size() - split - 1u) * V;
                for (uint32_t i = 0; i < V; ++i) {
                    const double a = ref_logits[i];
                    const double b = suffix_logits[last_off + i];
                    dot_s += a * b; nr_s += a * a; ns_s += b * b;
                    suf_diff = std::max(suf_diff, std::fabs(float(a - b)));
                }
                const double suf_cos = dot_s / std::max(std::sqrt(nr_s * ns_s), 1e-30);

                // (d) Forced sparse dsa_topk_override=8 finiteness
                engine.reset_slot(0u);
                engine.set_dsa_topk_override(8u);
                std::vector<float> sp8_logits(V);
                engine.prefill_slot(0u, p_ids, {}, sp8_logits.data());
                engine.set_dsa_topk_override(dsa_topk);
                bool sp8_finite = true;
                for (float v : sp8_logits) {
                    if (!std::isfinite(v)) { sp8_finite = false; break; }
                }

                const bool state_ok = (max_d < 1e-4f) && atomic_ok && suf_seq_ok &&
                                      (suf_cos >= 0.9999) && (suf_diff < 5e-2f) && sp8_finite;
                std::printf("  [%s] anchor_max_diff=%.2e | atomic_fail=%s | score_suffix_cos=%.7f max_diff=%.2e (seq=%u/%zu) | sparse_topk8=%s\n",
                            state_ok ? "PASS" : "FAIL", max_d, atomic_ok ? "OK" : "FAIL",
                            suf_cos, suf_diff, suf_seq_after, split, sp8_finite ? "FINITE" : "NaN");
                jrep.set("state_ops_pass", hm::JsonValue(state_ok));
                if (!state_ok) return 2;
            }

            // ----------------------------------------------------------------
            // Mode 4: MTP K=0 vs K=1/2/3 Greedy Equivalence + Speedup Benchmark
            // ----------------------------------------------------------------
            if (verify_mtp_equiv) {
                std::printf("\n[2] M=1 Baseline vs MTP K=1/2/3 Greedy Equivalence & Throughput (gen=%u tok)\n",
                            gen_tokens);
                hm::JsonValue jmtp = hm::JsonValue::object();
                bool all_equiv = true;

                hm::SamplingParams sp;
                sp.temperature = 0.0f;
                sp.max_tokens = gen_tokens;
                sp.stop_token_ids = engine.tokenizer().eos_ids();

                for (const auto& pc : kBenchPrompts) {
                    const auto pids = render_user_prompt(engine.tokenizer(), pc.text, "low");
                    std::vector<int32_t> ref_ids;
                    const auto r0 = engine.generate(pids, sp, ref_ids, 0u, 0u);
                    std::printf("  %-6s | K=0 (M=1): %6.1f tok/s (%2zu tok, %.1f ms)\n",
                                pc.name, r0.stats.decode_tok_per_sec(), ref_ids.size(), r0.stats.decode_ms);

                    hm::JsonValue jcase = hm::JsonValue::object();
                    jcase.set("k0_tok_per_sec", hm::JsonValue(r0.stats.decode_tok_per_sec()));
                    jcase.set("k0_tokens", hm::JsonValue(static_cast<int64_t>(ref_ids.size())));

                    for (uint32_t k : {1u, 2u, 3u}) {
                        std::vector<int32_t> kids;
                        const auto rk = engine.generate(pids, sp, kids, k, 0u);
                        const bool exact = (kids == ref_ids);
                        size_t matched = 0;
                        const size_t ncmp = std::min(kids.size(), ref_ids.size());
                        for (size_t i = 0; i < ncmp; ++i) {
                            if (kids[i] == ref_ids[i]) ++matched;
                        }
                        if (!exact) all_equiv = false;
                        const double speedup = rk.stats.decode_tok_per_sec() / std::max(r0.stats.decode_tok_per_sec(), 1e-6);
                        std::printf("         | K=%u      : %6.1f tok/s (%4.2fx) | acc=%5.1f%% (%.2f/%u) | exact=%s (%zu/%zu)\n",
                                    k, rk.stats.decode_tok_per_sec(), speedup,
                                    rk.mtp_acceptance_rate() * 100.0, rk.mtp_mean_accepted_per_cycle(), k,
                                    exact ? "MATCH" : "DIFF", matched, ref_ids.size());
                        const std::string kp = "k" + std::to_string(k);
                        jcase.set(kp + "_tok_per_sec", hm::JsonValue(rk.stats.decode_tok_per_sec()));
                        jcase.set(kp + "_speedup", hm::JsonValue(speedup));
                        jcase.set(kp + "_acc_rate", hm::JsonValue(rk.mtp_acceptance_rate()));
                        jcase.set(kp + "_mean_acc", hm::JsonValue(rk.mtp_mean_accepted_per_cycle()));
                        jcase.set(kp + "_exact_match", hm::JsonValue(exact));
                    }
                    jmtp.set(pc.name, std::move(jcase));
                }
                jrep.set("mtp_bench", std::move(jmtp));
                jrep.set("mtp_all_exact_match", hm::JsonValue(all_equiv));
                std::printf("  ---> MTP K=0 vs K=1/2/3 Greedy Equivalence: %s\n",
                            all_equiv ? "100% TOKEN-FOR-TOKEN EXACT MATCH" : "MISMATCH DETECTED");
            }

            // ----------------------------------------------------------------
            // Mode 5: Continuous Batched Decode Benchmark (C = 1, 4, 8)
            // ----------------------------------------------------------------
            if (!bench_batch_sizes.empty()) {
                std::printf("\n[3] Continuous Batched Decode Benchmark (kv=%s, steps=%u)\n",
                            std::string(hm::nemochonk_kv_quant_name(kv_quant)).c_str(), gen_tokens);
                hm::JsonValue jbatch = hm::JsonValue::object();
                const auto seed_ids = render_user_prompt(engine.tokenizer(), kBenchPrompts[1].text, "low");

                for (uint32_t C : bench_batch_sizes) {
                    if (C > engine.config().max_slots) continue;
                    std::vector<uint32_t> sids(C);
                    std::vector<int32_t> cur_toks(C, 0);
                    for (uint32_t s = 0; s < C; ++s) {
                        sids[s] = s;
                        engine.reset_slot(s);
                        engine.prefill_slot(s, seed_ids, {}, nullptr, nullptr, &cur_toks[s]);
                    }
                    // Warm 2 steps
                    std::vector<int32_t> nxt_toks(C, 0);
                    for (int w = 0; w < 2; ++w) {
                        engine.decode_batch(sids, cur_toks, nullptr, nullptr, nxt_toks.data());
                        cur_toks.swap(nxt_toks);
                    }
                    const auto t0 = std::chrono::steady_clock::now();
                    for (uint32_t step = 0; step < gen_tokens; ++step) {
                        engine.decode_batch(sids, cur_toks, nullptr, nullptr, nxt_toks.data());
                        cur_toks.swap(nxt_toks);
                    }
                    const double ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0).count();
                    const double agg_tps = (1000.0 * double(C) * double(gen_tokens)) / std::max(ms, 1e-6);
                    const double slot_tps = agg_tps / double(C);
                    std::printf("  C=%2u | %7.1f agg tok/s | %6.1f tok/s/slot | %6.2f ms/step\n",
                                C, agg_tps, slot_tps, ms / double(gen_tokens));
                    hm::JsonValue jb = hm::JsonValue::object();
                    jb.set("agg_tok_per_sec", hm::JsonValue(agg_tps));
                    jb.set("per_slot_tok_per_sec", hm::JsonValue(slot_tps));
                    jb.set("ms_per_step", hm::JsonValue(ms / double(gen_tokens)));
                    jbatch.set("C" + std::to_string(C), std::move(jb));
                }
                jrep.set("batch_decode", std::move(jbatch));
            }

            // ----------------------------------------------------------------
            // Mode 6: Cold Prefill Benchmark (1K, 4K, 16K)
            // ----------------------------------------------------------------
            if (!bench_prefill_lens.empty()) {
                std::printf("\n[4] Cold Prefill Benchmark (kv=%s, chunk=%u, wy=%d)\n",
                            std::string(hm::nemochonk_kv_quant_name(kv_quant)).c_str(),
                            prefill_chunk, wy_prefill ? 1 : 0);
                hm::JsonValue jpre = hm::JsonValue::object();
                const auto base_toks = render_user_prompt(engine.tokenizer(), kBenchPrompts[1].text, "low");

                for (uint32_t L : bench_prefill_lens) {
                    if (L > engine.config().max_seq) continue;
                    std::vector<int32_t> toks(L);
                    for (uint32_t i = 0; i < L; ++i) {
                        toks[i] = base_toks[i % base_toks.size()];
                    }
                    engine.reset_slot(0u);
                    int32_t first_tok = 0;
                    const auto t0 = std::chrono::steady_clock::now();
                    engine.prefill_slot(0u, toks, {}, nullptr, nullptr, &first_tok);
                    const double ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0).count();
                    const double tps = (1000.0 * double(L)) / std::max(ms, 1e-6);
                    std::printf("  L=%5u | %7.1f tok/s | TTFT=%7.1f ms | next_tok=%d\n",
                                L, tps, ms, first_tok);
                    hm::JsonValue jp = hm::JsonValue::object();
                    jp.set("tok_per_sec", hm::JsonValue(tps));
                    jp.set("ttft_ms", hm::JsonValue(ms));
                    jpre.set("L" + std::to_string(L), std::move(jp));
                }
                jrep.set("cold_prefill", std::move(jpre));
            }

            // ----------------------------------------------------------------
            // Mode 7: Pixtral 30L Vision Benchmark (224x224 & 448x448) + Memory Delta
            // ----------------------------------------------------------------
            if (bench_vision && engine.has_vision_file()) {
                std::printf("\n[5] Pixtral 30L Vision Encoder Benchmark (lazy vision.hmq load)\n");
                const uint64_t before_vis_bytes = engine.gpu_total_bytes();
                const auto t_vl0 = std::chrono::steady_clock::now();
                engine.ensure_vision_loaded();
                const double vis_load_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t_vl0).count();
                const uint64_t after_vis_bytes = engine.gpu_total_bytes();
                std::printf("  Lazy load vision.hmq: %.1f ms | GPU RAM: %.2f GiB -> %.2f GiB (+%.2f GiB)\n",
                            vis_load_ms, gib(before_vis_bytes), gib(after_vis_bytes),
                            gib(after_vis_bytes - before_vis_bytes));

                hm::JsonValue jvis = hm::JsonValue::object();
                jvis.set("lazy_load_ms", hm::JsonValue(vis_load_ms));
                jvis.set("gpu_with_vision_gib", hm::JsonValue(gib(after_vis_bytes)));
                jvis.set("vision_delta_gib", hm::JsonValue(gib(after_vis_bytes - before_vis_bytes)));

                for (uint32_t sz : {224u, 448u}) {
                    const auto img = make_synthetic_image(sz);
                    // 1 warmup + 3 timed runs
                    (void)engine.encode_images(std::span<const hm::NemoChonkImageInput>(&img, 1));
                    double sum_ms = 0.0;
                    const int reps = 3;
                    for (int r = 0; r < reps; ++r) {
                        double ms = 0.0;
                        (void)engine.encode_images(std::span<const hm::NemoChonkImageInput>(&img, 1), &ms);
                        sum_ms += ms;
                    }
                    const double avg_ms = sum_ms / double(reps);
                    const uint32_t patches = (sz / 14u) * (sz / 14u);
                    std::printf("  %3ux%3u (%4u patches -> %3u merged tok) | %6.2f ms (%.0f patches/s)\n",
                                sz, sz, patches, img.merged_tokens(), avg_ms,
                                1000.0 * double(patches) / std::max(avg_ms, 1e-6));
                    jvis.set(std::to_string(sz) + "x" + std::to_string(sz) + "_ms", hm::JsonValue(avg_ms));
                }
                jrep.set("vision", std::move(jvis));
            }

            // ----------------------------------------------------------------
            // Mode 8: Per-Phase M=1 GPU Profile Breakdown
            // ----------------------------------------------------------------
            if (profile_m1) {
                std::printf("\n[6] Per-Phase M=1 Decode GPU Profile Breakdown (10-iter mean)\n");
                engine.reset_slot(0u);
                const auto prof = engine.profile_decode_m1(0u, 10u);
                const double tps = prof.total_ms > 0.0 ? (1000.0 / prof.total_ms) : 0.0;
                std::printf("  Total M=1 GPU    : %6.2f ms (%6.1f tok/s)\n", prof.total_ms, tps);
                std::printf("  GDP projections  : %6.2f ms (32 blocks)\n", prof.gdp_proj_ms);
                std::printf("  GDP recurrence   : %6.2f ms (32 blocks)\n", prof.gdp_recurrence_ms);
                std::printf("  DSA projections  : %6.2f ms ( 8 blocks)\n", prof.dsa_proj_ms);
                std::printf("  DenseFFN (4x)    : %6.2f ms (sparse=%d)\n", prof.dense_ffn_ms, sparse_w2 ? 1 : 0);
                std::printf("  MoE router+lat   : %6.2f ms (28 blocks)\n", prof.moe_router_latent_ms);
                std::printf("  MoE MXFP4 top-10 : %6.2f ms (28 blocks | w1=%.2f, w2=%.2f, nnz=%.0f/4096)\n",
                            prof.moe_mxfp4_ms, prof.moe_mxfp4_w1_ms, prof.moe_mxfp4_w2_ms, prof.moe_mxfp4_mean_nnz);
                std::printf("  MoE shared (28x) : %6.2f ms (sparse=%d | w1=%.2f, w2=%.2f, nnz=%.0f/4096)\n",
                            prof.moe_shared_ms, sparse_w2 ? 1 : 0, prof.moe_shared_w1_ms, prof.moe_shared_w2_ms,
                            prof.moe_shared_mean_nnz);
                std::printf("  lm_head + argmax : %6.2f ms\n", prof.lm_head_ms);
                std::printf("  Wide/norms/DSA   : %6.2f ms (residual)\n", prof.wide_norms_ms);

                hm::JsonValue jp = hm::JsonValue::object();
                jp.set("total_ms", hm::JsonValue(prof.total_ms));
                jp.set("tok_per_sec", hm::JsonValue(tps));
                jp.set("gdp_proj_ms", hm::JsonValue(prof.gdp_proj_ms));
                jp.set("gdp_recurrence_ms", hm::JsonValue(prof.gdp_recurrence_ms));
                jp.set("dsa_proj_ms", hm::JsonValue(prof.dsa_proj_ms));
                jp.set("dense_ffn_ms", hm::JsonValue(prof.dense_ffn_ms));
                jp.set("moe_router_latent_ms", hm::JsonValue(prof.moe_router_latent_ms));
                jp.set("moe_mxfp4_ms", hm::JsonValue(prof.moe_mxfp4_ms));
                jp.set("moe_shared_ms", hm::JsonValue(prof.moe_shared_ms));
                jp.set("lm_head_ms", hm::JsonValue(prof.lm_head_ms));
                jp.set("wide_norms_ms", hm::JsonValue(prof.wide_norms_ms));
                jrep.set("profile_m1", std::move(jp));
            }

            if (!json_out.empty()) {
                std::ofstream ofs(json_out, std::ios::binary);
                ofs << hm::dump_json_python(jrep) << "\n";
            }
            return 0;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "ERROR: %s\n", e.what());
            return 1;
        }
    }
}
