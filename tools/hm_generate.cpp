#include "hm/chat_template.hpp"
#include "hm/engine.hpp"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

static void print_usage(const char* argv0) {
    std::fprintf(stderr,
                 "HeavyMetal Native Inference CLI (Qwen4-35B-A3B on Apple M5 Max Metal 4.1)\n"
                 "Usage: %s --model <hmq_dir> --prompt <text> [options]\n"
                 "Options:\n"
                 "  --metallib <path>         Path to compiled Metal library (default: built-in)\n"
                 "  --max-tokens <N>          Max generated tokens (default: 128)\n"
                 "  --temp <T>                Sampling temperature (0 = greedy, default: 0)\n"
                 "  --top-p <P>               Nucleus top-p (default: 0.95)\n"
                 "  --top-k <K>               Top-k (default: 20)\n"
                 "  --max-seq <N>             KV cache max sequence length (default: 32768)\n"
                 "  --prefill-chunk <N>       Chunked prefill size (default: 512)\n"
                 "  --kv <trellis|bf16>       KV cache backend (default: trellis 4-bit L=12)\n"
                 "  --fast-i8                 Use ~85 TOPS INT8 dynamic prefill\n"
                 "  --chat                    Render prompt via Qwen4ChatRenderer (matches hm-serve)\n"
                 "  --no-think                Disable thinking (reasoning_effort=off) when using --chat\n"
                 "  --image <path>            Attach an image (PNG/JPEG/WebP/HEIC); may be repeated\n"
                 "  --prefix-cache            Enable L1/L2 persistent prefix cache\n"
                 "  --cache-dir <dir>         L2 NVMe prefix cache directory\n"
                 "  --dump-logits <in> <out>  Binary eval mode: read int32 ids file, write float32 logits\n",
                 argv0);
}

static std::vector<uint8_t> read_file_bytes(const std::string& path) {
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

int main(int argc, char** argv) {
    hm::EngineOptions opts;
    opts.model_dir = "/Users/kacper/dev/models/Qwen4-35B-A3B-HeavyMetal-6b8b";
    opts.use_trellis_kv = true;
    std::string prompt = "Explain in two sentences why Apple M5 Max unified memory is great for MoE LLMs.";
    hm::SamplingParams sp;
    sp.max_tokens = 128;
    bool chat_mode = false;
    bool no_think = false;
    std::vector<std::string> image_paths;
    std::string dump_in, dump_out;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) opts.model_dir = argv[++i];
        else if (a == "--metallib" && i + 1 < argc) opts.metallib_path = argv[++i];
        else if (a == "--prompt" && i + 1 < argc) prompt = argv[++i];
        else if (a == "--max-tokens" && i + 1 < argc) sp.max_tokens = static_cast<uint32_t>(std::atoi(argv[++i]));
        else if (a == "--temp" && i + 1 < argc) sp.temperature = std::stof(argv[++i]);
        else if (a == "--top-p" && i + 1 < argc) sp.top_p = std::stof(argv[++i]);
        else if (a == "--top-k" && i + 1 < argc) sp.top_k = std::atoi(argv[++i]);
        else if (a == "--max-seq" && i + 1 < argc) opts.max_seq_len = static_cast<uint32_t>(std::atoi(argv[++i]));
        else if (a == "--prefill-chunk" && i + 1 < argc) opts.prefill_chunk = static_cast<uint32_t>(std::atoi(argv[++i]));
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
            opts.prefix_cache_cfg.cache_dir = argv[++i];
        }
        else if (a == "--dump-logits" && i + 2 < argc) {
            dump_in = argv[++i];
            dump_out = argv[++i];
        } else if (a == "-h" || a == "--help") {
            print_usage(argv[0]);
            return 0;
        }
    }

    try {
        hm::Qwen4Engine engine;
        engine.init(opts);
        std::fprintf(stderr, "[HeavyMetal] Loaded %s (%s, kv=%s) in %.2f ms | GPU: %s\n",
                     opts.model_dir.filename().c_str(),
                     hm::quant_mode_name(engine.manifest().quant_mode).data(),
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
            hm::ChatTemplateRequest creq;
            creq.add_generation_prompt = true;
            if (no_think) {
                creq.enable_thinking = false;
            }

            hm::JsonValue user_msg = hm::JsonValue::object();
            user_msg.set("role", hm::JsonValue("user"));
            if (images.empty()) {
                user_msg.set("content", hm::JsonValue(prompt));
            } else {
                hm::JsonValue parts = hm::JsonValue::array();
                for (size_t i = 0; i < images.size(); ++i) {
                    hm::JsonValue img_part = hm::JsonValue::object();
                    img_part.set("type", hm::JsonValue("image"));
                    parts.push_back(std::move(img_part));
                }
                hm::JsonValue text_part = hm::JsonValue::object();
                text_part.set("type", hm::JsonValue("text"));
                text_part.set("text", hm::JsonValue(prompt));
                parts.push_back(std::move(text_part));
                user_msg.set("content", std::move(parts));
            }
            creq.messages.push_back(std::move(user_msg));

            auto rendered = hm::Qwen4ChatRenderer::render_tokens(engine.tokenizer(), creq);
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
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[HeavyMetal] ERROR: %s\n", e.what());
        return 1;
    }
}
