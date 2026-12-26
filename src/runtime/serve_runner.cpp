#include "hm/serve_runner.hpp"

#include "hm/config.hpp"
#include "hm/http_server.hpp"
#include "hm/logging.hpp"
#include "hm/metal_context.hpp"
#include "hm/model_manager.hpp"
#include "hm/version.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace hm {
namespace {

std::atomic<bool> g_stop_requested{false};

void handle_signal(int) {
    g_stop_requested.store(true, std::memory_order_release);
}

bool parse_uint64_strict(const char* s, uint64_t& out) noexcept {
    if (!s || s[0] == '\0' || s[0] == '-') return false;
    char* end = nullptr;
    unsigned long long v = std::strtoull(s, &end, 10);
    if (!end || *end != '\0') return false;
    out = static_cast<uint64_t>(v);
    return true;
}

void print_serve_usage(const char* prog) {
    std::fprintf(
        stderr,
        "HeavyMetal OpenAI-Compatible Inference Server v%s (Apple Silicon Metal 4.1)\n"
        "Usage: %s [options]\n"
        "\n"
        "Configuration & Models:\n"
        "  --config <path>            Load JSON config (default: ~/.config/heavymetal/config.json if present)\n"
        "  --model <hmq_dir>          Serve a single HMQ model directory (overrides config models)\n"
        "  --metallib <path>          Override embedded heavymetal.metallib\n"
        "  --model-id <name>          OpenAI model ID for --model (default: auto from architecture)\n"
        "  --lite-model-id <name>     Lite profile OpenAI model ID (default: <model-id>-lite)\n"
        "  --no-lite                  Disable dual Lite profile endpoint\n"
        "  --lite-shortlist <N>       Lite vocab shortlist (default: 98304; 0=full)\n"
        "  --lite-topk <K>            Lite active MoE experts 1..8 (default: 8)\n"
        "\n"
        "Server & Security:\n"
        "  --host <addr>              Bind address (127.0.0.1, localhost, 0.0.0.0, ::1, ::; default: 127.0.0.1)\n"
        "  --port <port>              TCP port 0..65535 (default: 8080)\n"
        "  --threads <N>              HTTP worker threads 1..256 (default: 32)\n"
        "  --api-key <token>          Require Authorization: Bearer <token> (or HM_API_KEY env)\n"
        "  --cors-origin <origin>     Allow CORS origin (repeatable; '*' or 'http://localhost:*'; default: none)\n"
        "  --no-strict-model          Allow requests with unregistered model names (route to default)\n"
        "  --allow-local-file-images  Allow local file:// and /path image URLs over HTTP (default: OFF)\n"
        "\n"
        "Engine, Memory & Prefix Cache:\n"
        "  --max-slots <C>            Max concurrent continuous-batching slots 1..32\n"
        "  --max-seq <N>              Max sequence length per slot (up to 1048576)\n"
        "  --prefill-chunk <N>        GPU prefill chunk size (default: 2048)\n"
        "  --kv-pages <P>             KV pool pages (64 tok/page)\n"
        "  --gdn-anchors <N>          Max L1 RAM recurrent state anchors\n"
        "  --mtp3 / --no-mtp3         Enable/disable Qwen4 MTP3 speculative decoding\n"
        "  --mtp-k <0..3>             NemoChonk native MTP speculative depth (default: 2)\n"
        "  --mtp-shortlist <N>        MTP3 draft vocab shortlist (0=full)\n"
        "  --fast-i8                  Enable INT8 dynamic prefill\n"
        "  --loops <1..4>             Dory 2.0 default recurrent loops (alias: --num-loops; default: 2)\n"
        "  --max-loops <1..4>         Dory 2.0 max allocated loops (default: 4)\n"
        "  --kv-mode <mode>           Dory 2.0 KV cache mode: per_loop | last_loop (alias: --kv-cache-mode)\n"
        "  --kv-quant <dtype>         KV quant: bf16 | q8_0 | trellis4b (NemoChonk)\n"
        "  --loop-draft / --no-loop-draft  Toggle experimental Dory 2.0 loop self-speculation (default: OFF)\n"
        "  --draft-loops <1..3>       Dory 2.0 loop_draft draft loop count (default: 1)\n"
        "  --loop-draft-k <1..3>      Dory 2.0 loop_draft draft tokens per verify (default: 3)\n"
        "  --effort-scales-loops      Dory 2.0 policy: map reasoning_effort -> num_loops when num_loops omitted\n"
        "  --cache-dir <dir>          L2 persistent NVMe prefix cache directory\n"
        "  --max-l2-gb <GB>           Max L2 NVMe cache budget in GiB\n"
        "  --no-prefix-cache          Disable L1/L2 prefix cache\n"
        "  --idle-timeout <sec>       Auto-unload GPU & model RAM after N idle seconds; 0 = never (default: 300)\n"
        "  --start-idle               Start listening with ~0 GB GPU RAM; load on first request\n"
        "  --no-start-idle            Eagerly load models on startup\n"
        "  --max-loaded-mem-gb <GB>   Max combined model RAM budget before LRU eviction (0=auto)\n"
        "  --no-warmup                Skip 1-token startup GPU warmup\n"
        "\n"
        "Logging & Misc:\n"
        "  --log-file <path>          Write rotated logs to file (in addition to stderr)\n"
        "  --log-level <lvl>          debug | info | warn | error (default: info)\n"
        "  --log-json                 Emit structured JSON log lines\n"
        "  --version                  Print HeavyMetal version and exit\n"
        "  -h, --help                 Show this help message\n",
        std::string(kVersion).c_str(), prog);
}

} // namespace

int run_serve_cli(int argc, char** argv, const char* prog_name) {
    std::filesystem::path config_path;
    bool explicit_config = false;
    bool has_single_model_flag = false;

    // Pre-scan for --help, --version, --config, --model
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "-h" || a == "--help") {
            print_serve_usage(prog_name);
            return 0;
        }
        if (a == "--version") {
            std::printf("HeavyMetal %s\n", std::string(kVersion).c_str());
            return 0;
        }
        if (a == "--config") {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for --config\n");
                return 2;
            }
            config_path = argv[++i];
            explicit_config = true;
        } else if (a == "--model") {
            has_single_model_flag = true;
        }
    }

    try {
        AppConfig app;
        app.models_dir = default_models_dir();
        app.cache_dir = default_cache_dir();

        // Load config file if explicitly passed, or if default config exists and user didn't pass --model
        const std::filesystem::path default_cfg = default_config_path();
        if (explicit_config) {
            app = load_app_config(config_path);
        } else if (!has_single_model_flag && std::filesystem::exists(default_cfg)) {
            app = load_app_config(default_cfg);
        } else {
            // Standalone --model CLI mode defaults to eager load unless --start-idle is passed
            app.start_idle = false;
        }

        // Apply environment overrides before CLI flags
        apply_env_overrides(app);

        // Single-model CLI override holder
        ModelEntryConfig cli_model;
        bool explicit_model_id = false;
        bool explicit_no_lite = false;
        bool explicit_lite_id = false;
        bool explicit_lite_shortlist = false;
        bool explicit_lite_topk = false;
        bool explicit_max_slots = false;
        bool explicit_max_seq = false;
        bool explicit_prefill_chunk = false;
        bool explicit_kv_pages = false;
        bool explicit_gdn_anchors = false;
        bool explicit_mtp3 = false;
        bool explicit_mtp_k = false;
        bool explicit_mtp_shortlist = false;
        bool explicit_fast_i8 = false;
        bool explicit_num_loops = false;
        bool explicit_max_loops = false;
        bool explicit_kv_mode = false;
        bool explicit_kv_quant = false;
        bool explicit_loop_draft = false;
        bool explicit_draft_loops = false;
        bool explicit_loop_draft_k = false;
        bool explicit_effort_scales_loops = false;
        bool explicit_cache_dir = false;
        bool explicit_max_l2 = false;
        bool explicit_no_prefix_cache = false;
        bool explicit_no_warmup = false;
        bool explicit_idle_timeout = false;
        bool explicit_start_idle = false;
        bool cli_cors_set = false;

        auto need_val = [&](const std::string& flag, int& idx) -> const char* {
            if (idx + 1 >= argc) {
                throw std::invalid_argument("Missing argument for " + flag);
            }
            return argv[++idx];
        };

        auto parse_u64 = [&](const std::string& flag, const char* s, uint64_t lo, uint64_t hi) -> uint64_t {
            uint64_t v = 0;
            if (!parse_uint64_strict(s, v) || v < lo || v > hi) {
                throw std::invalid_argument("Invalid value for " + flag + ": '" + std::string(s) +
                                            "' (expected integer in [" + std::to_string(lo) + ", " +
                                            std::to_string(hi) + "])");
            }
            return v;
        };

        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--config") {
                ++i; // already handled
            } else if (a == "--model") {
                cli_model.path = expand_user_path(need_val(a, i));
                has_single_model_flag = true;
            } else if (a == "--metallib") {
                app.metallib_path = expand_user_path(need_val(a, i));
            } else if (a == "--model-id") {
                cli_model.id = need_val(a, i);
                explicit_model_id = true;
            } else if (a == "--lite-model-id") {
                cli_model.lite_id = need_val(a, i);
                explicit_lite_id = true;
            } else if (a == "--no-lite") {
                cli_model.enable_lite = false;
                explicit_no_lite = true;
            } else if (a == "--lite-shortlist") {
                cli_model.lite_shortlist = static_cast<uint32_t>(parse_u64(a, need_val(a, i), 0, 1000000));
                explicit_lite_shortlist = true;
            } else if (a == "--lite-topk") {
                cli_model.lite_topk = static_cast<uint32_t>(parse_u64(a, need_val(a, i), 1, 8));
                explicit_lite_topk = true;
            } else if (a == "--host") {
                app.host = need_val(a, i);
            } else if (a == "--port") {
                app.port = static_cast<uint16_t>(parse_u64(a, need_val(a, i), 0, 65535));
            } else if (a == "--threads") {
                app.num_threads = static_cast<uint32_t>(parse_u64(a, need_val(a, i), 1, 256));
            } else if (a == "--api-key") {
                app.api_key = need_val(a, i);
            } else if (a == "--cors-origin") {
                if (!cli_cors_set) {
                    app.cors_origins.clear();
                    cli_cors_set = true;
                }
                app.cors_origins.emplace_back(need_val(a, i));
            } else if (a == "--no-strict-model") {
                app.strict_model_validation = false;
            } else if (a == "--allow-local-file-images") {
                app.allow_local_file_images = true;
            } else if (a == "--max-slots") {
                cli_model.max_slots = static_cast<uint32_t>(parse_u64(a, need_val(a, i), 1, 32));
                explicit_max_slots = true;
            } else if (a == "--max-seq") {
                cli_model.max_seq_len = static_cast<uint32_t>(parse_u64(a, need_val(a, i), 256, 1048576));
                explicit_max_seq = true;
            } else if (a == "--prefill-chunk") {
                cli_model.prefill_chunk = static_cast<uint32_t>(parse_u64(a, need_val(a, i), 64, 65536));
                explicit_prefill_chunk = true;
            } else if (a == "--kv-pages") {
                cli_model.kv_pool_pages = static_cast<uint32_t>(parse_u64(a, need_val(a, i), 16, 1048576));
                explicit_kv_pages = true;
            } else if (a == "--gdn-anchors") {
                cli_model.gdn_anchors = static_cast<uint32_t>(parse_u64(a, need_val(a, i), 1, 4096));
                explicit_gdn_anchors = true;
            } else if (a == "--mtp3") {
                cli_model.mtp3_enabled = true;
                explicit_mtp3 = true;
            } else if (a == "--no-mtp3") {
                cli_model.mtp3_enabled = false;
                explicit_mtp3 = true;
            } else if (a == "--mtp-k") {
                cli_model.mtp_k = static_cast<uint32_t>(parse_u64(a, need_val(a, i), 0, 3));
                cli_model.mtp3_enabled = (*cli_model.mtp_k > 0u);
                explicit_mtp_k = true;
            } else if (a == "--mtp-shortlist") {
                cli_model.mtp3_draft_vocab_shortlist = static_cast<uint32_t>(parse_u64(a, need_val(a, i), 0, 1000000));
                explicit_mtp_shortlist = true;
            } else if (a == "--fast-i8") {
                cli_model.fast_i8_prefill = true;
                explicit_fast_i8 = true;
            } else if (a == "--loops" || a == "--num-loops") {
                cli_model.num_loops = static_cast<uint32_t>(parse_u64(a, need_val(a, i), 1, 4));
                explicit_num_loops = true;
            } else if (a == "--max-loops") {
                cli_model.max_loops = static_cast<uint32_t>(parse_u64(a, need_val(a, i), 1, 4));
                explicit_max_loops = true;
            } else if (a == "--kv-mode" || a == "--kv-cache-mode") {
                std::string m = need_val(a, i);
                if (m == "per_loop" || m == "per-loop") {
                    cli_model.recurrent_kv_cache_mode = "per_loop";
                } else if (m == "last_loop" || m == "last-loop") {
                    cli_model.recurrent_kv_cache_mode = "last_loop";
                } else {
                    throw std::invalid_argument(
                        "Invalid " + a + ": '" + m + "' (expected per_loop or last_loop)");
                }
                explicit_kv_mode = true;
            } else if (a == "--kv-quant") {
                std::string q = need_val(a, i);
                if (q == "bf16" || q == "BF16") {
                    cli_model.kv_quant = "bf16";
                } else if (q == "q8_0" || q == "Q8_0" || q == "q8_0_g64" || q == "Q8_0_G64") {
                    cli_model.kv_quant = "q8_0";
                } else if (q == "trellis4b" || q == "TRELLIS4B" || q == "trellis_kv_4b" || q == "trellis") {
                    cli_model.kv_quant = "trellis4b";
                } else {
                    throw std::invalid_argument(
                        "Invalid --kv-quant: '" + q + "' (expected bf16, q8_0, or trellis4b)");
                }
                cli_model.has_kv_quant = true;
                explicit_kv_quant = true;
            } else if (a == "--loop-draft") {
                cli_model.loop_draft = true;
                explicit_loop_draft = true;
            } else if (a == "--no-loop-draft") {
                cli_model.loop_draft = false;
                explicit_loop_draft = true;
            } else if (a == "--draft-loops") {
                cli_model.draft_loops = static_cast<uint32_t>(parse_u64(a, need_val(a, i), 1, 3));
                explicit_draft_loops = true;
            } else if (a == "--loop-draft-k") {
                cli_model.loop_draft_k = static_cast<uint32_t>(parse_u64(a, need_val(a, i), 1, 3));
                explicit_loop_draft_k = true;
            } else if (a == "--effort-scales-loops") {
                cli_model.effort_scales_loops = true;
                explicit_effort_scales_loops = true;
            } else if (a == "--cache-dir") {
                const auto cdir = expand_user_path(need_val(a, i));
                app.cache_dir = cdir;
                cli_model.cache_dir = cdir;
                explicit_cache_dir = true;
            } else if (a == "--max-l2-gb") {
                const uint64_t gb = parse_u64(a, need_val(a, i), 0, 100000);
                app.max_l2_bytes = gb * 1024ULL * 1024 * 1024;
                cli_model.max_l2_bytes = app.max_l2_bytes;
                explicit_max_l2 = true;
            } else if (a == "--idle-timeout") {
                app.idle_timeout_sec = static_cast<uint32_t>(parse_u64(a, need_val(a, i), 0, 86400 * 365));
                cli_model.idle_timeout_sec = static_cast<int32_t>(app.idle_timeout_sec);
                explicit_idle_timeout = true;
            } else if (a == "--start-idle") {
                app.start_idle = true;
                cli_model.start_idle = true;
                explicit_start_idle = true;
            } else if (a == "--no-start-idle") {
                app.start_idle = false;
                cli_model.start_idle = false;
                explicit_start_idle = true;
            } else if (a == "--max-loaded-mem-gb") {
                const uint64_t gb = parse_u64(a, need_val(a, i), 0, 4096);
                app.max_loaded_memory_bytes = gb * 1024ULL * 1024 * 1024;
            } else if (a == "--no-prefix-cache") {
                app.enable_prefix_cache = false;
                cli_model.enable_prefix_cache = false;
                explicit_no_prefix_cache = true;
            } else if (a == "--no-warmup") {
                cli_model.warmup = false;
                explicit_no_warmup = true;
            } else if (a == "--log-file") {
                app.logging.log_file = expand_user_path(need_val(a, i));
            } else if (a == "--log-level") {
                const char* lv = need_val(a, i);
                LogLevel parsed{};
                if (!parse_log_level(lv, parsed)) {
                    throw std::invalid_argument("Invalid --log-level: '" + std::string(lv) +
                                                "' (expected debug, info, warn, or error)");
                }
                app.logging.min_level = parsed;
            } else if (a == "--log-json") {
                app.logging.json_format = true;
            } else {
                std::fprintf(stderr, "Unknown argument: %s\n\n", a.c_str());
                print_serve_usage(prog_name);
                return 2;
            }
        }

        validate_server_auth(app);

        // Configure global structured logger first so startup messages go to file & stderr.
        Logger::instance().configure(app.logging);

        if (has_single_model_flag) {
            if (explicit_max_loops && !explicit_num_loops && cli_model.num_loops > cli_model.max_loops) {
                cli_model.num_loops = cli_model.max_loops;
            }
            if (cli_model.num_loops > cli_model.max_loops) {
                throw std::invalid_argument(
                    "--loops (" + std::to_string(cli_model.num_loops) +
                    ") must be <= --max-loops (" + std::to_string(cli_model.max_loops) + ")");
            }
            // Auto-detect model_id if user didn't pass --model-id
            const auto dm = inspect_hmq_dir(cli_model.path);
            if (!explicit_model_id) {
                cli_model.id = dm.valid ? dm.id : "qwen4-35b-a3b";
            }
            cli_model.is_default = true;
            // Preserve backward-compatible default cache dirs if not explicitly set
            if (!explicit_cache_dir) {
                if (dm.valid && dm.model_type == "bailing_moe_v3") {
                    cli_model.cache_dir = default_cache_dir().parent_path() / "kv_l2_edge0_8b_q8";
                } else if (dm.valid && dm.model_type == "dory2") {
                    cli_model.cache_dir = default_cache_dir().parent_path() / "kv_l2_dory2_4b";
                } else if (dm.valid && dm.model_type == "nemochonk") {
                    cli_model.cache_dir = default_cache_dir().parent_path() / "kv_l2_nemochonk_nano_q8";
                } else {
                    cli_model.cache_dir = default_cache_dir();
                }
            }
            app.models.clear();
            app.models.push_back(std::move(cli_model));
        } else {
            // Apply any CLI model overrides onto configured models if specified
            for (auto& m : app.models) {
                if (explicit_no_lite) m.enable_lite = false;
                if (explicit_lite_id) m.lite_id = cli_model.lite_id;
                if (explicit_lite_shortlist) m.lite_shortlist = cli_model.lite_shortlist;
                if (explicit_lite_topk) m.lite_topk = cli_model.lite_topk;
                if (explicit_max_slots) m.max_slots = cli_model.max_slots;
                if (explicit_max_seq) m.max_seq_len = cli_model.max_seq_len;
                if (explicit_prefill_chunk) m.prefill_chunk = cli_model.prefill_chunk;
                if (explicit_kv_pages) m.kv_pool_pages = cli_model.kv_pool_pages;
                if (explicit_gdn_anchors) m.gdn_anchors = cli_model.gdn_anchors;
                if (explicit_mtp3) m.mtp3_enabled = cli_model.mtp3_enabled;
                if (explicit_mtp_k) {
                    m.mtp_k = cli_model.mtp_k;
                    m.mtp3_enabled = cli_model.mtp3_enabled;
                }
                if (explicit_mtp_shortlist) m.mtp3_draft_vocab_shortlist = cli_model.mtp3_draft_vocab_shortlist;
                if (explicit_fast_i8) m.fast_i8_prefill = true;
                if (explicit_max_loops) m.max_loops = cli_model.max_loops;
                if (explicit_num_loops) m.num_loops = cli_model.num_loops;
                if (explicit_max_loops && !explicit_num_loops && m.num_loops > m.max_loops) {
                    m.num_loops = m.max_loops;
                }
                if (m.num_loops > m.max_loops) {
                    throw std::invalid_argument(
                        "Model '" + m.id + "' num_loops (" + std::to_string(m.num_loops) +
                        ") exceeds max_loops (" + std::to_string(m.max_loops) + ")");
                }
                if (explicit_kv_mode) m.recurrent_kv_cache_mode = cli_model.recurrent_kv_cache_mode;
                if (explicit_kv_quant) {
                    m.kv_quant = cli_model.kv_quant;
                    m.has_kv_quant = true;
                }
                if (explicit_loop_draft) m.loop_draft = cli_model.loop_draft;
                if (explicit_draft_loops) m.draft_loops = cli_model.draft_loops;
                if (explicit_loop_draft_k) m.loop_draft_k = cli_model.loop_draft_k;
                if (explicit_effort_scales_loops) m.effort_scales_loops = true;
                if (explicit_max_l2) m.max_l2_bytes = cli_model.max_l2_bytes;
                if (explicit_no_prefix_cache) m.enable_prefix_cache = false;
                if (explicit_no_warmup) m.warmup = false;
                if (explicit_idle_timeout) m.idle_timeout_sec = cli_model.idle_timeout_sec;
                if (explicit_start_idle) m.start_idle = cli_model.start_idle;
            }
        }

        if (app.models.empty()) {
            throw std::invalid_argument(
                "No models configured. Run 'hm init --models-dir <dir>' to create " +
                default_config_path().string() + " or pass '--model <hmq_dir>'."
            );
        }

        const DeviceInfo dev = probe_metal_device();
        if (dev.name.empty()) {
            throw std::runtime_error(
                "No Metal GPU detected. HeavyMetal requires Apple Silicon (macOS 26+ Metal 4.1)."
            );
        }

        auto manager = std::make_shared<ModelManagerBackend>(app);

        HttpServerConfig hcfg;
        hcfg.host = app.host;
        hcfg.port = app.port;
        hcfg.num_threads = app.num_threads;
        hcfg.allow_local_file_images = app.allow_local_file_images;
        hcfg.api_key = app.api_key;
        hcfg.cors_allowed_origins = app.cors_origins;
        hcfg.strict_model_validation = app.strict_model_validation;
        hcfg.access_log = true;

        g_stop_requested.store(false, std::memory_order_release);
        std::signal(SIGINT, handle_signal);
        std::signal(SIGTERM, handle_signal);

        HttpServer server(manager, hcfg);
        server.start();

        const auto all_models = manager->model_ids();
        std::ostringstream mids;
        for (size_t i = 0; i < all_models.size(); ++i) {
            if (i > 0) mids << ", ";
            mids << all_models[i];
        }
        std::ostringstream banner;
        banner << "HeavyMetal v" << kVersion << " listening on http://" << hcfg.host << ":"
               << server.bound_port() << " | GPU=" << dev.name
               << " (macOS " << dev.macos_version << ")"
               << " | models=[" << mids.str() << "]"
               << " | auth=" << (hcfg.api_key.empty() ? "OFF" : "Bearer")
               << " | cors=" << (hcfg.cors_allowed_origins.empty() ? "OFF" : "ON");
        log_info("server", banner.str());

        while (!g_stop_requested.load(std::memory_order_acquire) && server.is_running()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }

        log_info("server", "Shutdown signal received — draining requests and flushing L2 NVMe Prefix Cache...");
        server.stop();
        manager->shutdown();
        log_info("server", "Clean shutdown complete.");
        Logger::instance().flush();
        return 0;
    } catch (const std::invalid_argument& e) {
        log_error("server", std::string("Invalid configuration: ") + e.what());
        return 2;
    } catch (const std::exception& e) {
        log_error("server", std::string("FATAL: ") + e.what());
        return 1;
    }
}

} // namespace hm
