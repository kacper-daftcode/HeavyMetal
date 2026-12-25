#include "hm/cli_runners.hpp"

#include "hm/bailing_engine.hpp"
#include "hm/chat_template.hpp"
#include "hm/config.hpp"
#include "hm/dory_engine.hpp"
#include "hm/engine.hpp"
#include "hm/version.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace hm {
namespace {

void print_generate_usage(const char* argv0) {
    std::fprintf(stderr,
                 "HeavyMetal Native Inference CLI v%s (Apple Silicon Metal 4.1)\n"
                 "Usage: %s --model <hmq_dir> --prompt <text> [options]\n"
                 "Options:\n"
                 "  --model <hmq_dir|id>      HMQ model directory (or model ID from config.json)\n"
                 "  --metallib <path>         Override embedded Metal library\n"
                 "  --prompt <text>           Prompt text\n"
                 "  --max-tokens <N>          Max generated tokens (default: 128)\n"
                 "  --temp <T>                Sampling temperature (0 = greedy, default: 0)\n"
                 "  --top-p <P>               Nucleus top-p (default: 0.95)\n"
                 "  --top-k <K>               Top-k (default: 20)\n"
                 "  --max-seq <N>             KV cache max sequence length (default: 32768)\n"
                 "  --prefill-chunk <N>       Chunked prefill size (default: 512)\n"
                 "  --kv <trellis|bf16>       KV cache backend for Qwen4 (default: trellis 4-bit L=12)\n"
                 "  --loops <1..4>            Dory 2.0 recurrent loops (alias: --num-loops, default: 2)\n"
                 "  --max-loops <1..4>        Dory 2.0 max allocated loops (default: 4)\n"
                 "  --kv-mode <mode>          Dory 2.0 KV cache mode: per_loop | last_loop (default: per_loop)\n"
                 "  --kv-quant <dtype>        Dory 2.0 KV quant: bf16 | q8_0 (default: bf16)\n"
                 "  --medium-effort           Dory 2.0 efficient reasoning effort (with --chat)\n"
                 "  --fast-i8                 Use INT8 dynamic prefill\n"
                 "  --chat                    Render prompt via chat template (matches hm serve)\n"
                 "  --no-think                Disable thinking (reasoning_effort=off) when using --chat\n"
                 "  --image <path>            Attach an image (PNG/JPEG/WebP/HEIC); may be repeated\n"
                 "  --prefix-cache            Enable L1/L2 persistent prefix cache\n"
                 "  --cache-dir <dir>         L2 NVMe prefix cache directory\n"
                 "  --dump-logits <in> <out>  Binary eval mode: read int32 ids file, write float32 logits\n"
                 "  --version                 Print version and exit\n"
                 "  -h, --help                Show this help\n",
                 std::string(kVersion).c_str(), argv0);
}

std::vector<uint8_t> read_file_bytes(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) throw std::runtime_error("Cannot open image file: " + path);
    const std::streamsize sz = ifs.tellg();
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    if (sz > 0 && !ifs.read(reinterpret_cast<char*>(buf.data()), sz)) {
        throw std::runtime_error("Failed reading image file: " + path);
    }
    return buf;
}

std::filesystem::path resolve_model_arg(const std::string& arg) {
    std::filesystem::path p = expand_user_path(arg);
    std::error_code ec;
    if (!arg.empty() && std::filesystem::exists(p / "manifest.json", ec)) {
        return p;
    }
    // Look up by model ID in default config.json if present
    const auto cfg_path = default_config_path();
    if (std::filesystem::exists(cfg_path, ec)) {
        try {
            AppConfig app = load_app_config(cfg_path);
            for (const auto& m : app.models) {
                if (arg.empty() ? m.is_default : (m.id == arg || m.lite_id == arg)) {
                    return m.path;
                }
            }
            if (arg.empty() && !app.models.empty()) {
                return app.models[0].path;
            }
        } catch (...) {
        }
    }
    return p;
}

} // namespace

int run_generate_cli(int argc, char** argv, const char* prog_name) {
    EngineOptions opts;
    opts.use_trellis_kv = true;
    std::string model_arg;
    std::string prompt = "Explain in two sentences why Apple Silicon unified memory is great for MoE LLMs.";
    SamplingParams sp;
    sp.max_tokens = 128;
    bool explicit_top_k = false;
    bool chat_mode = false;
    bool no_think = false;
    bool medium_effort = false;
    uint32_t dory_num_loops = 2;
    uint32_t dory_max_loops = 4;
    bool explicit_max_loops = false;
    Dory2KvMode dory_kv_mode = Dory2KvMode::PerLoop;
    DoryKvQuant dory_kv_quant = DoryKvQuant::BF16;
    std::vector<std::string> image_paths;
    std::string dump_in, dump_out;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) model_arg = argv[++i];
        else if (a == "--metallib" && i + 1 < argc) opts.metallib_path = expand_user_path(argv[++i]);
        else if (a == "--prompt" && i + 1 < argc) prompt = argv[++i];
        else if (a == "--max-tokens" && i + 1 < argc) sp.max_tokens = static_cast<uint32_t>(std::atoi(argv[++i]));
        else if (a == "--temp" && i + 1 < argc) sp.temperature = std::stof(argv[++i]);
        else if (a == "--top-p" && i + 1 < argc) sp.top_p = std::stof(argv[++i]);
        else if (a == "--top-k" && i + 1 < argc) {
            sp.top_k = std::atoi(argv[++i]);
            explicit_top_k = true;
        }
        else if (a == "--max-seq" && i + 1 < argc) opts.max_seq_len = static_cast<uint32_t>(std::atoi(argv[++i]));
        else if (a == "--prefill-chunk" && i + 1 < argc) opts.prefill_chunk = static_cast<uint32_t>(std::atoi(argv[++i]));
        else if ((a == "--loops" || a == "--num-loops") && i + 1 < argc) {
            int k = std::atoi(argv[++i]);
            if (k < 1 || k > 4) {
                std::fprintf(stderr, "Invalid %s: %d (expected integer in [1, 4])\n", a.c_str(), k);
                return 2;
            }
            dory_num_loops = static_cast<uint32_t>(k);
        }
        else if (a == "--max-loops" && i + 1 < argc) {
            int k = std::atoi(argv[++i]);
            if (k < 1 || k > 4) {
                std::fprintf(stderr, "Invalid --max-loops: %d (expected integer in [1, 4])\n", k);
                return 2;
            }
            dory_max_loops = static_cast<uint32_t>(k);
            explicit_max_loops = true;
        }
        else if ((a == "--kv-mode" || a == "--kv-cache-mode") && i + 1 < argc) {
            std::string m = argv[++i];
            if (!parse_dory2_kv_mode(m, dory_kv_mode)) {
                std::fprintf(stderr, "Unknown %s: %s (expected per_loop or last_loop)\n", a.c_str(), m.c_str());
                return 2;
            }
        }
        else if (a == "--kv-quant" && i + 1 < argc) {
            std::string q = argv[++i];
            if (!parse_dory_kv_quant(q, dory_kv_quant)) {
                std::fprintf(stderr, "Unknown --kv-quant: %s (expected bf16 or q8_0)\n", q.c_str());
                return 2;
            }
        }
        else if (a == "--medium-effort") medium_effort = true;
        else if (a == "--kv" && i + 1 < argc) {
            std::string kv = argv[++i];
            if (kv == "trellis") opts.use_trellis_kv = true;
            else if (kv == "bf16") opts.use_trellis_kv = false;
            else {
                std::fprintf(stderr, "Unknown --kv mode: %s (expected trellis or bf16)\n", kv.c_str());
                return 2;
            }
        }
        else if (a == "--fast-i8") opts.fast_i8_prefill = true;
        else if (a == "--chat") chat_mode = true;
        else if (a == "--no-think") no_think = true;
        else if (a == "--image" && i + 1 < argc) image_paths.push_back(argv[++i]);
        else if (a == "--prefix-cache") opts.enable_prefix_cache = true;
        else if (a == "--cache-dir" && i + 1 < argc) {
            opts.enable_prefix_cache = true;
            opts.prefix_cache_cfg.cache_dir = expand_user_path(argv[++i]);
        }
        else if (a == "--dump-logits" && i + 2 < argc) {
            dump_in = argv[++i];
            dump_out = argv[++i];
        } else if (a == "--version") {
            std::printf("HeavyMetal %s\n", std::string(kVersion).c_str());
            return 0;
        } else if (a == "-h" || a == "--help") {
            print_generate_usage(prog_name);
            return 0;
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", a.c_str());
            print_generate_usage(prog_name);
            return 2;
        }
    }

    opts.model_dir = resolve_model_arg(model_arg);
    if (opts.model_dir.empty() || !std::filesystem::exists(opts.model_dir / "manifest.json")) {
        std::fprintf(stderr,
                     "[HeavyMetal] ERROR: Model directory not found (%s). Pass --model <hmq_dir|model_id> or run 'hm init'.\n",
                     opts.model_dir.empty() ? "<unset>" : opts.model_dir.c_str());
        return 2;
    }

    try {
        const HmqManifest manifest = HmqManifest::load_from_file(opts.model_dir / "manifest.json");
        switch (manifest.architecture()) {
            case ModelArchitecture::BailingMoeV3: {
                BailingEngine engine;
                engine.init(opts);
                std::fprintf(stderr, "[HeavyMetal] Loaded %s (bailing_moe_v3, %s, kv=mla-bf16-latent) in %.2f ms | GPU: %s\n",
                             opts.model_dir.filename().c_str(),
                             quant_mode_name(engine.manifest().quant_mode).data(),
                             engine.loader().last_load_ms(),
                             engine.metal_context().device_info().name.c_str());

                if (!dump_in.empty()) {
                    std::ifstream ifs(dump_in, std::ios::binary);
                    if (!ifs) throw std::runtime_error("Cannot open dump input: " + dump_in);
                    uint32_t R = 0, S = 0;
                    ifs.read(reinterpret_cast<char*>(&R), 4);
                    ifs.read(reinterpret_cast<char*>(&S), 4);
                    std::ofstream ofs(dump_out, std::ios::binary);
                    if (!ofs) throw std::runtime_error("Cannot open dump output: " + dump_out);
                    const size_t vocab = static_cast<size_t>(engine.manifest().bailing_config.vocab_size);
                    std::vector<int32_t> row_ids(S);
                    std::vector<float> row_logits(size_t(S) * vocab);
                    for (uint32_t r = 0; r < R; ++r) {
                        ifs.read(reinterpret_cast<char*>(row_ids.data()), S * 4);
                        engine.reset_state();
                        engine.forward(row_ids.data(), S, nullptr, row_logits.data());
                        ofs.write(reinterpret_cast<const char*>(row_logits.data()),
                                  static_cast<std::streamsize>(row_logits.size() * 4));
                        std::fprintf(stderr, "\r[HeavyMetal] Eval row %u / %u", r + 1, R);
                    }
                    std::fprintf(stderr, "\n[HeavyMetal] Logits dumped to %s\n", dump_out.c_str());
                    return 0;
                }

                if (!image_paths.empty()) {
                    throw std::runtime_error("Edge0-8B-A1B (bailing_moe_v3) is a text-only model; --image is unsupported");
                }

                std::vector<int32_t> ids;
                if (chat_mode) {
                    ChatTemplateRequest creq;
                    creq.add_generation_prompt = true;
                    if (no_think) creq.enable_thinking = false;
                    JsonValue user_msg = JsonValue::object();
                    user_msg.set("role", JsonValue("user"));
                    user_msg.set("content", JsonValue(prompt));
                    creq.messages.push_back(std::move(user_msg));
                    auto rendered = BailingChatRenderer::render_tokens(engine.tokenizer(), creq);
                    ids = std::move(rendered.token_ids);
                } else {
                    ids = engine.tokenizer().encode(prompt, true);
                }

                sp.stop_token_ids = {engine.tokenizer().eos_id(), engine.tokenizer().pad_id()};
                std::vector<int32_t> gen_ids;
                auto st = engine.generate(ids, sp, gen_ids, [](int32_t, std::string_view piece) {
                    std::fwrite(piece.data(), 1, piece.size(), stdout);
                    std::fflush(stdout);
                });
                std::printf("\n");
                std::fprintf(stderr,
                             "[HeavyMetal] PrefixCache: %u/%u tok (%.2f ms) | "
                             "Prefill: %u tok in %.1f ms (%.1f tok/s) | Decode: %u tok in %.1f ms (%.1f tok/s)\n",
                             st.cached_prefix_tokens, st.prompt_tokens, st.prefix_restore_ms,
                             st.prompt_tokens - st.cached_prefix_tokens, st.prefill_ms, st.prefill_tok_per_sec(),
                             st.generated_tokens, st.decode_ms, st.decode_tok_per_sec());
                engine.flush_cache();
                return 0;
            }
            case ModelArchitecture::Qwen4Moe: {
                Qwen4Engine engine;
                engine.init(opts);
                std::fprintf(stderr, "[HeavyMetal] Loaded %s (%s, kv=%s) in %.2f ms | GPU: %s\n",
                             opts.model_dir.filename().c_str(),
                             quant_mode_name(engine.manifest().quant_mode).data(),
                             opts.use_trellis_kv ? "trellis-4b" : "bf16",
                             engine.loader().last_load_ms(),
                             engine.metal_context().device_info().name.c_str());

                if (!dump_in.empty()) {
                    std::ifstream ifs(dump_in, std::ios::binary);
                    if (!ifs) throw std::runtime_error("Cannot open dump input: " + dump_in);
                    uint32_t R = 0, S = 0;
                    ifs.read(reinterpret_cast<char*>(&R), 4);
                    ifs.read(reinterpret_cast<char*>(&S), 4);
                    std::ofstream ofs(dump_out, std::ios::binary);
                    if (!ofs) throw std::runtime_error("Cannot open dump output: " + dump_out);
                    const size_t vocab = static_cast<size_t>(engine.manifest().config.vocab_size);
                    std::vector<int32_t> row_ids(S);
                    std::vector<float> row_logits(size_t(S) * vocab);
                    for (uint32_t r = 0; r < R; ++r) {
                        ifs.read(reinterpret_cast<char*>(row_ids.data()), S * 4);
                        engine.reset_state();
                        engine.forward(row_ids.data(), S, nullptr, row_logits.data());
                        ofs.write(reinterpret_cast<const char*>(row_logits.data()),
                                  static_cast<std::streamsize>(row_logits.size() * 4));
                        std::fprintf(stderr, "\r[HeavyMetal] Eval row %u / %u", r + 1, R);
                    }
                    std::fprintf(stderr, "\n[HeavyMetal] Logits dumped to %s\n", dump_out.c_str());
                    return 0;
                }

                std::vector<std::vector<uint8_t>> images;
                images.reserve(image_paths.size());
                for (const auto& p : image_paths) images.push_back(read_file_bytes(p));

                std::vector<int32_t> ids;
                if (chat_mode) {
                    ChatTemplateRequest creq;
                    creq.add_generation_prompt = true;
                    if (no_think) creq.enable_thinking = false;

                    JsonValue user_msg = JsonValue::object();
                    user_msg.set("role", JsonValue("user"));
                    if (images.empty()) {
                        user_msg.set("content", JsonValue(prompt));
                    } else {
                        JsonValue parts = JsonValue::array();
                        for (size_t i = 0; i < images.size(); ++i) {
                            JsonValue img_part = JsonValue::object();
                            img_part.set("type", JsonValue("image"));
                            parts.push_back(std::move(img_part));
                        }
                        JsonValue text_part = JsonValue::object();
                        text_part.set("type", JsonValue("text"));
                        text_part.set("text", JsonValue(prompt));
                        parts.push_back(std::move(text_part));
                        user_msg.set("content", std::move(parts));
                    }
                    creq.messages.push_back(std::move(user_msg));

                    auto rendered = Qwen4ChatRenderer::render_tokens(engine.tokenizer(), creq);
                    ids = std::move(rendered.token_ids);
                } else {
                    std::string full_prompt = prompt;
                    if (!images.empty() && full_prompt.find("<|image_pad|>") == std::string::npos) {
                        std::string media_prefix;
                        for (size_t i = 0; i < images.size(); ++i) {
                            media_prefix += "<|vision_start|><|image_pad|><|vision_end|>";
                        }
                        full_prompt = media_prefix + full_prompt;
                    }
                    ids = engine.tokenizer().encode(full_prompt, true);
                }

                std::vector<int32_t> gen_ids;
                auto st = engine.generate_multimodal(ids, images, sp, gen_ids, [](int32_t, std::string_view piece) {
                    std::fwrite(piece.data(), 1, piece.size(), stdout);
                    std::fflush(stdout);
                });
                std::printf("\n");
                std::fprintf(stderr,
                             "[HeavyMetal] Vision: %.1f ms | PrefixCache: %u/%u tok (%.2f ms) | "
                             "Prefill: %u tok in %.1f ms (%.1f tok/s) | Decode: %u tok in %.1f ms (%.1f tok/s)\n",
                             st.vision_ms,
                             st.cached_prefix_tokens, st.prompt_tokens, st.prefix_restore_ms,
                             st.prompt_tokens - st.cached_prefix_tokens, st.prefill_ms, st.prefill_tok_per_sec(),
                             st.generated_tokens, st.decode_ms, st.decode_tok_per_sec());
                if (engine.prefix_cache()) engine.prefix_cache()->flush();
                return 0;
            }
            case ModelArchitecture::Dory2: {
                if (explicit_max_loops && dory_num_loops > dory_max_loops) {
                    throw std::invalid_argument(
                        "--loops (" + std::to_string(dory_num_loops) +
                        ") exceeds --max-loops (" + std::to_string(dory_max_loops) + ")");
                }
                if (!explicit_max_loops && dory_num_loops > dory_max_loops) {
                    dory_max_loops = dory_num_loops;
                }
                if (!image_paths.empty()) {
                    throw std::runtime_error(
                        "Dory 2.0 (dory2) is a text-only model; --image is unsupported");
                }

                Dory2EngineConfig dcfg;
                dcfg.model_dir = opts.model_dir;
                dcfg.metallib_path = opts.metallib_path;
                dcfg.max_loops = dory_max_loops;
                dcfg.default_num_loops = dory_num_loops;
                dcfg.kv_mode = dory_kv_mode;
                dcfg.kv_quant = dory_kv_quant;
                dcfg.max_seq = std::clamp<uint32_t>(opts.max_seq_len, 256u, 262144u);
                dcfg.max_slots = 1u;
                dcfg.prefill_chunk = std::clamp<uint32_t>(opts.prefill_chunk, 64u, 4096u);
                dcfg.load_tokenizer = true;

                Dory2Engine engine;
                engine.load(dcfg);
                std::fprintf(stderr,
                             "[HeavyMetal] Loaded %s (dory2, %s, loops=%u/%u, kv=%s/%s) in %.2f ms | GPU: %s\n",
                             opts.model_dir.filename().c_str(),
                             quant_mode_name(engine.manifest().quant_mode).data(),
                             dcfg.default_num_loops,
                             dcfg.max_loops,
                             std::string(dory2_kv_mode_name(dcfg.kv_mode)).c_str(),
                             std::string(dory_kv_quant_name(dcfg.kv_quant)).c_str(),
                             engine.loader().last_load_ms(),
                             engine.metal_context().device_info().name.c_str());

                if (!dump_in.empty()) {
                    std::ifstream ifs(dump_in, std::ios::binary);
                    if (!ifs) throw std::runtime_error("Cannot open dump input: " + dump_in);
                    uint32_t R = 0, S = 0;
                    ifs.read(reinterpret_cast<char*>(&R), 4);
                    ifs.read(reinterpret_cast<char*>(&S), 4);
                    std::ofstream ofs(dump_out, std::ios::binary);
                    if (!ofs) throw std::runtime_error("Cannot open dump output: " + dump_out);
                    const size_t vocab = static_cast<size_t>(engine.dory2_config().vocab_size);
                    std::vector<int32_t> row_ids(S);
                    std::vector<float> row_logits(size_t(S) * vocab);
                    for (uint32_t r = 0; r < R; ++r) {
                        ifs.read(reinterpret_cast<char*>(row_ids.data()), S * 4);
                        engine.reset_slot(0u);
                        engine.forward(row_ids.data(), S, nullptr, row_logits.data(), nullptr,
                                       dcfg.default_num_loops, 0u, nullptr);
                        ofs.write(reinterpret_cast<const char*>(row_logits.data()),
                                  static_cast<std::streamsize>(row_logits.size() * 4));
                        std::fprintf(stderr, "\r[HeavyMetal] Eval row %u / %u", r + 1, R);
                    }
                    std::fprintf(stderr, "\n[HeavyMetal] Logits dumped to %s\n", dump_out.c_str());
                    return 0;
                }

                if (!engine.has_tokenizer()) {
                    throw std::runtime_error("Dory2 model directory is missing tokenizer.json");
                }

                std::vector<int32_t> ids;
                if (chat_mode) {
                    ChatTemplateRequest creq;
                    creq.add_generation_prompt = true;
                    if (no_think) creq.enable_thinking = false;
                    if (medium_effort) creq.medium_effort = true;
                    JsonValue user_msg = JsonValue::object();
                    user_msg.set("role", JsonValue("user"));
                    user_msg.set("content", JsonValue(prompt));
                    creq.messages.push_back(std::move(user_msg));
                    auto rendered = Dory2ChatRenderer::render_tokens(engine.tokenizer(), creq);
                    ids = std::move(rendered.token_ids);
                } else {
                    ids = engine.tokenizer().encode(prompt, true);
                }

                if (!explicit_top_k) {
                    sp.top_k = 0;
                }
                const auto& eids = engine.tokenizer().eos_ids();
                sp.stop_token_ids = eids.empty() ? std::vector<int32_t>{2, 11} : eids;

                std::vector<int32_t> gen_ids;
                auto st = engine.generate(
                    ids, sp, gen_ids, dcfg.default_num_loops, /*burst_len=*/8u, /*slot_id=*/0u,
                    [](int32_t, std::string_view piece) {
                        std::fwrite(piece.data(), 1, piece.size(), stdout);
                        std::fflush(stdout);
                    });
                std::printf("\n");
                std::fprintf(stderr,
                             "[HeavyMetal] Dory2 (loops=%u/%u) | "
                             "Prefill: %u tok in %.1f ms (%.1f tok/s) | Decode: %u tok in %.1f ms (%.1f tok/s)\n",
                             dcfg.default_num_loops, dcfg.max_loops,
                             st.prompt_tokens, st.prefill_ms, st.prefill_tok_per_sec(),
                             st.generated_tokens, st.decode_ms, st.decode_tok_per_sec());
                return 0;
            }
            case ModelArchitecture::Unknown:
                throw std::runtime_error("Unsupported model architecture in manifest: " + manifest.model_type);
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[HeavyMetal] ERROR: %s\n", e.what());
        return 1;
    }
}

} // namespace hm
