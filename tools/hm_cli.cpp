#include "hm/cache_admin.hpp"
#include "hm/cli_runners.hpp"
#include "hm/config.hpp"
#include "hm/converter.hpp"
#include "hm/json.hpp"
#include "hm/loader.hpp"
#include "hm/metal_context.hpp"
#include "hm/model_pull.hpp"
#include "hm/power_monitor.hpp"
#include "hm/serve_runner.hpp"
#include "hm/service.hpp"
#include "hm/version.hpp"

#include <csignal>
#include <mach-o/dyld.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

std::filesystem::path resolve_self_binary() {
    uint32_t sz = 0;
    _NSGetExecutablePath(nullptr, &sz);
    std::vector<char> buf(sz + 1, '\0');
    if (sz > 0 && _NSGetExecutablePath(buf.data(), &sz) == 0) {
        std::error_code ec;
        auto canon = std::filesystem::weakly_canonical(std::filesystem::path(buf.data()), ec);
        return ec ? std::filesystem::path(buf.data()) : canon;
    }
    return {};
}

void print_main_usage(const char* argv0) {
    std::fprintf(
        stderr,
        "HeavyMetal v%s — Native Apple Silicon Metal 4.1 LLM Engine\n"
        "Usage: %s <command> [options]\n"
        "\n"
        "Commands:\n"
        "  serve [opts]        Run OpenAI + Anthropic + Jev (/v1/decide) HTTP/SSE server\n"
        "  service <action>    Manage macOS LaunchAgent (install|uninstall|start|stop|restart|status|logs)\n"
        "  init [opts]         Scan HMQ models and generate ~/.config/heavymetal/config.json\n"
        "  pull <src> [opts]   Pull & verify HMQ / MLX-4b / BF16 model (alias, org/repo, or local dir)\n"
        "  rm <model> [opts]   Unregister model from config.json (add --delete-files to delete weights)\n"
        "  cache <action>      Manage L2 NVMe prefix cache (stats|clear|prune)\n"
        "  top [opts]          Live ANSI terminal dashboard (GPU RAM, tok/s, cache hit %%, models)\n"
        "  bar                 Launch native macOS Menu Bar app (HeavyMetalBar.app)\n"
        "  doctor              Check GPU, Metal 4.1, Battery/Thermal, config, models, cache & service\n"
        "  list                List configured and discovered HMQ models\n"
        "  wake [model]        Pre-load model into RAM/GPU on the running service\n"
        "  unload [model]      Unload idle model(s) from RAM/GPU on the running service\n"
        "  run [opts]          Run one-shot CLI generation (same options as hm-generate)\n"
        "  convert [opts]      Convert BF16 / MLX-4b safetensors to HMQ v1/v2 (+ BLAKE3 checksums)\n"
        "  inspect <dir>       Inspect an HMQ dir (--verify-gpu, --verify-checksums)\n"
        "  version             Print HeavyMetal version\n",
        std::string(hm::kVersion).c_str(), argv0);
}

hm::AppConfig load_config_or_defaults(const std::filesystem::path& cfg_path, bool* out_loaded = nullptr) {
    hm::AppConfig app;
    app.models_dir = hm::default_models_dir();
    app.cache_dir = hm::default_cache_dir();
    std::error_code ec;
    if (std::filesystem::exists(cfg_path, ec)) {
        app = hm::load_app_config(cfg_path);
        if (out_loaded) *out_loaded = true;
    } else if (out_loaded) {
        *out_loaded = false;
    }
    hm::apply_env_overrides(app);
    return app;
}

int cmd_init(int argc, char** argv) {
    std::filesystem::path config_path = hm::default_config_path();
    std::vector<std::filesystem::path> scan_dirs;
    std::string host_override;
    int port_override = -1;
    bool force = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--models-dir" && i + 1 < argc) {
            scan_dirs.push_back(hm::expand_user_path(argv[++i]));
        } else if (a == "--config" && i + 1 < argc) {
            config_path = hm::expand_user_path(argv[++i]);
        } else if (a == "--host" && i + 1 < argc) {
            host_override = argv[++i];
        } else if (a == "--port" && i + 1 < argc) {
            port_override = std::atoi(argv[++i]);
        } else if (a == "--force" || a == "-f") {
            force = true;
        } else if (a == "-h" || a == "--help") {
            std::fprintf(stderr,
                         "Usage: hm init [--models-dir <dir>]... [--config <path>] [--host <addr>] [--port <N>] [--force]\n");
            return 0;
        } else {
            std::fprintf(stderr, "Unknown argument to 'hm init': %s\n", a.c_str());
            return 2;
        }
    }

    if (std::filesystem::exists(config_path) && !force) {
        std::fprintf(stderr, "Config already exists at %s (pass --force to overwrite)\n", config_path.c_str());
        return 1;
    }

    if (scan_dirs.empty()) {
        scan_dirs.push_back(hm::default_models_dir());
        if (const char* env_dir = std::getenv("HM_MODELS_DIR"); env_dir && env_dir[0] != '\0') {
            auto custom = hm::expand_user_path(env_dir);
            if (custom != scan_dirs.front() && std::filesystem::exists(custom)) {
                scan_dirs.push_back(std::move(custom));
            }
        }
    }

    const auto dev = hm::probe_metal_device();
    hm::AppConfig app = hm::generate_recommended_config(scan_dirs, dev.recommended_working_set_bytes);
    if (!host_override.empty()) app.host = host_override;
    if (port_override >= 0 && port_override <= 65535) app.port = static_cast<uint16_t>(port_override);

    hm::save_app_config(app, config_path);

    std::printf("Wrote HeavyMetal config: %s\n", config_path.c_str());
    std::printf("  GPU        : %s (WorkingSet=%.1f GiB, Budget=%.1f GiB)\n",
                dev.name.empty() ? "unknown" : dev.name.c_str(),
                static_cast<double>(dev.recommended_working_set_bytes) / (1024.0 * 1024.0 * 1024.0),
                static_cast<double>(app.max_loaded_memory_bytes) / (1024.0 * 1024.0 * 1024.0));
    std::printf("  Endpoint   : http://%s:%u (start_idle=%s, idle_timeout=%us)\n",
                app.host.c_str(), app.port, app.start_idle ? "true" : "false", app.idle_timeout_sec);
    std::printf("  Models (%zu):\n", app.models.size());
    for (const auto& m : app.models) {
        std::printf("    - %-20s%s -> %s\n",
                    m.id.c_str(), m.is_default ? " [default]" : "", m.path.c_str());
    }
    if (app.models.empty()) {
        std::printf("    (none found; re-run with --models-dir /path/to/hmq/models)\n");
    } else {
        std::printf("\nNext step: run 'hm service install' to start HeavyMetal as a macOS LaunchAgent.\n");
    }
    return 0;
}

int cmd_list(int argc, char** argv) {
    std::filesystem::path config_path = hm::default_config_path();
    std::vector<std::filesystem::path> scan_dirs;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--config" && i + 1 < argc) config_path = hm::expand_user_path(argv[++i]);
        else if (a == "--models-dir" && i + 1 < argc) scan_dirs.push_back(hm::expand_user_path(argv[++i]));
        else if (a == "-h" || a == "--help") {
            std::fprintf(stderr, "Usage: hm list [--config <path>] [--models-dir <dir>]\n");
            return 0;
        } else {
            std::fprintf(stderr, "Unknown argument to 'hm list': %s\n", a.c_str());
            return 2;
        }
    }

    bool loaded_cfg = false;
    hm::AppConfig app = load_config_or_defaults(config_path, &loaded_cfg);

    if (loaded_cfg && !app.models.empty()) {
        std::printf("Configured models (%s):\n", config_path.c_str());
        std::printf("  %-22s %-15s %-6s %-6s %8s  %s\n", "ID", "Arch", "Format", "Quant", "Disk GiB", "Path");
        std::printf("  %-22s %-15s %-6s %-6s %8s  %s\n",
                    "----------------------", "---------------", "------", "------", "--------", "----");
        for (const auto& m : app.models) {
            auto dm = hm::inspect_hmq_dir(m.path);
            std::printf("  %-22s %-15s v%-5u %-6s %8.2f  %s%s\n",
                        m.id.c_str(),
                        dm.valid ? dm.model_type.c_str() : "INVALID",
                        dm.format_version,
                        dm.valid ? dm.quant_mode.c_str() : "-",
                        static_cast<double>(dm.total_bytes) / (1024.0 * 1024.0 * 1024.0),
                        m.path.c_str(),
                        dm.valid ? "" : (" [" + dm.error + "]").c_str());
        }
    }

    if (scan_dirs.empty()) {
        scan_dirs.push_back(app.models_dir);
        for (const auto& d : app.extra_model_dirs) scan_dirs.push_back(d);
    }
    auto discovered = hm::discover_hmq_models(scan_dirs);
    if (!discovered.empty()) {
        std::printf("\nDiscovered HMQ checkpoints:\n");
        for (const auto& dm : discovered) {
            std::printf("  - %-18s (%s, HMQ v%u, %s, %.2f GiB) %s\n",
                        dm.id.c_str(), dm.model_type.c_str(), dm.format_version, dm.quant_mode.c_str(),
                        static_cast<double>(dm.total_bytes) / (1024.0 * 1024.0 * 1024.0),
                        dm.path.c_str());
        }
    } else if (!loaded_cfg) {
        std::printf("No configured or discovered HMQ models found. Run 'hm init --models-dir <dir>'.\n");
    }
    return 0;
}

int cmd_doctor(int argc, char** argv) {
    std::filesystem::path config_path = hm::default_config_path();
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--config" && i + 1 < argc) config_path = hm::expand_user_path(argv[++i]);
        else if (a == "-h" || a == "--help") {
            std::fprintf(stderr, "Usage: hm doctor [--config <path>]\n");
            return 0;
        } else {
            std::fprintf(stderr, "Unknown argument to 'hm doctor': %s\n", a.c_str());
            return 2;
        }
    }

    int warnings = 0;
    int errors = 0;
    std::printf("HeavyMetal Doctor v%s\n", std::string(hm::kVersion).c_str());
    std::printf("==================================================\n");

    const auto self_bin = resolve_self_binary();
    std::printf("[OK]   Binary      : %s\n", self_bin.c_str());

    const auto dev = hm::probe_metal_device();
    if (dev.name.empty()) {
        std::printf("[FAIL] GPU         : No Metal GPU detected\n");
        ++errors;
    } else {
        std::printf("[OK]   GPU         : %s (macOS %s, Unified=%s, Metal4=%s)\n",
                    dev.name.c_str(), dev.macos_version.c_str(),
                    dev.has_unified_memory ? "YES" : "NO",
                    dev.supports_metal4 ? "YES" : "unknown");
        std::printf("[OK]   Memory      : Physical=%.1f GiB | WorkingSet=%.1f GiB | MaxBuf=%.1f GiB | TG-SRAM=%llu B\n",
                    static_cast<double>(dev.physical_memory_bytes) / (1024.0 * 1024.0 * 1024.0),
                    static_cast<double>(dev.recommended_working_set_bytes) / (1024.0 * 1024.0 * 1024.0),
                    static_cast<double>(dev.max_buffer_length_bytes) / (1024.0 * 1024.0 * 1024.0),
                    static_cast<unsigned long long>(dev.max_threadgroup_memory_bytes));
    }

    // Verify Metal 4.1 shader library loads cleanly
    try {
        hm::MetalContext ctx;
        const auto& di = ctx.device_info();
        std::printf("[OK]   MetalLib    : loaded (%s)\n", di.metallib_source.c_str());
    } catch (const std::exception& e) {
        std::printf("[FAIL] MetalLib    : %s\n", e.what());
        ++errors;
    }

    // Power & Thermal status
    {
        hm::PowerMonitor pm;
        const auto pwr = pm.query_snapshot();
        std::printf("[OK]   Power       : %s", pwr.on_battery ? "Battery" : "AC");
        if (pwr.has_battery && pwr.battery_percent >= 0) {
            std::printf(" (%d%%)", pwr.battery_percent);
        }
        std::printf(" | Thermal=%s | LowPower=%s\n",
                    hm::thermal_state_name(pwr.thermal_state),
                    pwr.low_power_mode ? "ON" : "OFF");
    }

    // Config check
    bool has_cfg = false;
    hm::AppConfig app;
    try {
        app = load_config_or_defaults(config_path, &has_cfg);
        if (has_cfg) {
            std::printf("[OK]   Config      : %s (%zu model(s), http://%s:%u)\n",
                        config_path.c_str(), app.models.size(), app.host.c_str(), app.port);
        } else {
            std::printf("[WARN] Config      : not found at %s (run 'hm init')\n", config_path.c_str());
            ++warnings;
        }
    } catch (const std::exception& e) {
        std::printf("[FAIL] Config      : %s\n", e.what());
        ++errors;
    }

    // Validate configured models
    for (const auto& m : app.models) {
        auto dm = hm::inspect_hmq_dir(m.path);
        if (dm.valid) {
            std::printf("[OK]   Model       : %-18s (%s, HMQ v%u, %s, %.2f GiB)\n",
                        m.id.c_str(), dm.model_type.c_str(), dm.format_version, dm.quant_mode.c_str(),
                        static_cast<double>(dm.total_bytes) / (1024.0 * 1024.0 * 1024.0));
        } else {
            std::printf("[FAIL] Model       : %-18s -> %s (%s)\n",
                        m.id.c_str(), dm.error.c_str(), m.path.c_str());
            ++errors;
        }
    }

    // Service & live health
    const auto plist = hm::default_plist_path();
    const auto log_path = app.logging.log_file.empty() ? hm::default_log_file() : app.logging.log_file;
    const auto sst = hm::service_query_status(std::string(hm::kServiceLabel), plist, log_path);
    std::printf("[%s] Service     : state=%s%s (plist=%s)\n",
                sst.launchd_loaded ? "OK" : "INFO",
                sst.state.c_str(),
                sst.pid > 0 ? (" pid=" + std::to_string(sst.pid)).c_str() : "",
                sst.plist_exists ? "present" : "absent");

    auto hr = hm::http_local_request(app.host, app.port, "GET", "/health", {}, app.api_key, 2000);
    if (hr.connected && hr.status_code == 200) {
        std::printf("[OK]   Endpoint    : http://%s:%u/health -> 200 OK\n", app.host.c_str(), app.port);
    } else {
        std::printf("[INFO] Endpoint    : http://%s:%u not listening (%s)\n",
                    app.host.c_str(), app.port, hr.error.c_str());
    }

    std::printf("==================================================\n");
    std::printf("Summary: %d error(s), %d warning(s)\n", errors, warnings);
    return errors == 0 ? 0 : 1;
}

void print_live_health(const hm::AppConfig& app) {
    auto hr = hm::http_local_request(app.host, app.port, "GET", "/health", {}, app.api_key, 2500);
    if (!hr.connected) {
        std::printf("  HTTP       : unreachable on http://%s:%u (%s)\n",
                    app.host.c_str(), app.port, hr.error.c_str());
        return;
    }
    if (hr.status_code != 200) {
        std::printf("  HTTP       : status %d on http://%s:%u\n", hr.status_code, app.host.c_str(), app.port);
        return;
    }
    try {
        auto j = hm::JsonValue::parse(hr.body);
        const double gpu_gb = j.find("gpu_allocated_bytes")
                                  ? static_cast<double>(j.at("gpu_allocated_bytes").as_int()) / (1024.0 * 1024.0 * 1024.0)
                                  : 0.0;
        const double rss_gb = j.find("rss_bytes")
                                  ? static_cast<double>(j.at("rss_bytes").as_int()) / (1024.0 * 1024.0 * 1024.0)
                                  : 0.0;
        std::printf("  HTTP       : http://%s:%u (v%s, GPU=%.2f GiB, RSS=%.2f GiB)\n",
                    app.host.c_str(), app.port,
                    j.find("version") ? j.at("version").as_string().c_str() : "?",
                    gpu_gb, rss_gb);
        if (const auto* models = j.find("models"); models && models->is_array()) {
            std::printf("  Models:\n");
            for (const auto& mo : models->as_array()) {
                const bool loaded = mo.find("loaded") && mo.at("loaded").as_bool();
                const int64_t slots = mo.find("active_slots") ? mo.at("active_slots").as_int() : 0;
                const double idle_s = mo.find("idle_seconds") ? mo.at("idle_seconds").as_double() : 0.0;
                const int64_t timeout_s = mo.find("idle_timeout_sec") ? mo.at("idle_timeout_sec").as_int() : 0;
                std::printf("    - %-20s state=%-8s active_slots=%lld idle=%.0fs/%llds\n",
                            mo.at("id").as_string().c_str(),
                            loaded ? "LOADED" : "IDLE",
                            static_cast<long long>(slots),
                            idle_s, static_cast<long long>(timeout_s));
            }
        }
    } catch (...) {
        std::printf("  HTTP       : 200 OK (%s)\n", hr.body.c_str());
    }
}

int cmd_service(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr,
                     "Usage: hm service <install|uninstall|start|stop|restart|status|logs> [options]\n");
        return 2;
    }
    const std::string action = argv[1];
    std::filesystem::path config_path = hm::default_config_path();
    bool follow = false;
    int tail_lines = 50;

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--config" && i + 1 < argc) config_path = hm::expand_user_path(argv[++i]);
        else if (a == "-f" || a == "--follow") follow = true;
        else if ((a == "-n" || a == "--lines") && i + 1 < argc) tail_lines = std::max(1, std::atoi(argv[++i]));
        else if (a == "-h" || a == "--help") {
            std::fprintf(stderr,
                         "Usage: hm service <install|uninstall|start|stop|restart|status|logs> [--config <path>] [-f] [-n <N>]\n");
            return 0;
        } else {
            std::fprintf(stderr, "Unknown argument to 'hm service %s': %s\n", action.c_str(), a.c_str());
            return 2;
        }
    }

    const std::string label(hm::kServiceLabel);
    const auto plist = hm::default_plist_path();
    bool has_cfg = false;
    hm::AppConfig app = load_config_or_defaults(config_path, &has_cfg);
    const auto log_file = app.logging.log_file.empty() ? hm::default_log_file() : app.logging.log_file;
    std::string msg;

    if (action == "install") {
        if (!has_cfg) {
            std::fprintf(stderr, "Config file not found at %s. Run 'hm init --models-dir <dir>' first.\n",
                         config_path.c_str());
            return 1;
        }
        // Check launchd's environment when api_key_env is configured without a literal api_key
        // so installing does not put the daemon into a fail-closed KeepAlive crash loop.
        if (!app.api_key_env.empty()) {
            const auto raw_cfg = hm::load_app_config(config_path);
            const char* proc_env = std::getenv(app.api_key_env.c_str());
            const bool has_literal_key = !raw_cfg.api_key.empty() && (!proc_env || raw_cfg.api_key != proc_env);
            if (!has_literal_key) {
                const std::string launchd_val = hm::service_launchd_getenv(app.api_key_env);
                if (launchd_val.empty()) {
                    std::fprintf(stderr,
                                 "ERROR: Config specifies server.api_key_env='%s', which is not set in launchd.\n"
                                 "       Run: launchctl setenv %s <your-secret>  (before 'hm service install')\n",
                                 app.api_key_env.c_str(), app.api_key_env.c_str());
                    return 1;
                }
            }
        }
        hm::LaunchAgentSpec spec;
        spec.label = label;
        spec.binary_path = resolve_self_binary();
        spec.config_path = config_path;
        spec.log_dir = log_file.parent_path();
        if (const char* h = std::getenv("HOME")) spec.home_dir = h;

        if (!hm::service_install(spec, plist, msg)) {
            std::fprintf(stderr, "ERROR: %s\n", msg.c_str());
            return 1;
        }
        std::printf("%s\n", msg.c_str());

        // Wait briefly for HTTP listener to become ready
        for (int attempt = 0; attempt < 30; ++attempt) {
            auto hr = hm::http_local_request(app.host, app.port, "GET", "/health", {}, app.api_key, 500);
            if (hr.connected && hr.status_code == 200) {
                print_live_health(app);
                return 0;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        std::printf("Service bootstrapped (still starting — check 'hm service status' or 'hm service logs').\n");
        return 0;
    }

    if (action == "uninstall") {
        hm::service_uninstall(label, plist, msg);
        std::printf("%s\n", msg.c_str());
        return 0;
    }
    if (action == "start") {
        if (!hm::service_start(label, plist, msg)) {
            std::fprintf(stderr, "ERROR: %s\n", msg.c_str());
            return 1;
        }
        std::printf("%s\n", msg.c_str());
        return 0;
    }
    if (action == "stop") {
        if (!hm::service_stop(label, msg)) {
            std::fprintf(stderr, "ERROR: %s\n", msg.c_str());
            return 1;
        }
        std::printf("%s\n", msg.c_str());
        return 0;
    }
    if (action == "restart") {
        if (!hm::service_restart(label, plist, msg)) {
            std::fprintf(stderr, "ERROR: %s\n", msg.c_str());
            return 1;
        }
        std::printf("%s\n", msg.c_str());
        return 0;
    }
    if (action == "status") {
        auto st = hm::service_query_status(label, plist, log_file);
        std::printf("HeavyMetal LaunchAgent (%s):\n", label.c_str());
        std::printf("  State      : %s%s\n",
                    st.state.c_str(),
                    st.pid > 0 ? (" (pid " + std::to_string(st.pid) + ")").c_str() : "");
        std::printf("  Plist      : %s (%s)\n", st.plist_path.c_str(), st.plist_exists ? "exists" : "not installed");
        std::printf("  Log        : %s\n", st.log_path.c_str());
        print_live_health(app);
        return st.launchd_loaded ? 0 : 1;
    }
    if (action == "logs") {
        std::filesystem::path target_log = log_file;
        if (!std::filesystem::exists(target_log)) {
            auto alt = log_file.parent_path() / "launchd.log";
            if (std::filesystem::exists(alt)) target_log = alt;
        }
        if (!std::filesystem::exists(target_log)) {
            std::fprintf(stderr, "No log file found at %s\n", target_log.c_str());
            return 1;
        }
        std::string n_str = std::to_string(tail_lines);
        std::vector<char*> targv;
        std::string tail_exe = "/usr/bin/tail";
        std::string flag_n = "-n";
        std::string flag_f = "-F";
        std::string path_s = target_log.string();
        targv.push_back(tail_exe.data());
        targv.push_back(flag_n.data());
        targv.push_back(n_str.data());
        if (follow) targv.push_back(flag_f.data());
        targv.push_back(path_s.data());
        targv.push_back(nullptr);
        ::execv("/usr/bin/tail", targv.data());
        std::perror("execv(/usr/bin/tail)");
        return 1;
    }

    std::fprintf(stderr, "Unknown service action: %s\n", action.c_str());
    return 2;
}

int cmd_wake_or_unload(bool is_wake, int argc, char** argv) {
    std::filesystem::path config_path = hm::default_config_path();
    std::string model;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--config" && i + 1 < argc) config_path = hm::expand_user_path(argv[++i]);
        else if (a == "-h" || a == "--help") {
            std::fprintf(stderr, "Usage: hm %s [model_id] [--config <path>]\n", is_wake ? "wake" : "unload");
            return 0;
        } else if (!a.empty() && a[0] != '-') {
            model = a;
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", a.c_str());
            return 2;
        }
    }

    hm::AppConfig app = load_config_or_defaults(config_path);
    std::string body;
    if (!model.empty()) {
        hm::JsonValue jo = hm::JsonValue::object();
        jo.set("model", hm::JsonValue(model));
        body = jo.dump(0);
    }
    const std::string ep = is_wake ? "/v1/wake" : "/unload";
    auto hr = hm::http_local_request(app.host, app.port, "POST", ep, body, app.api_key, is_wake ? 60000 : 10000);
    if (!hr.connected) {
        std::fprintf(stderr, "ERROR: Cannot reach HeavyMetal on http://%s:%u (%s)\n",
                     app.host.c_str(), app.port, hr.error.c_str());
        return 1;
    }
    if (!hr.error.empty()) {
        std::fprintf(stderr, "ERROR: %s\n", hr.error.c_str());
        return 1;
    }
    std::printf("%s\n", hr.body.c_str());
    return (hr.status_code >= 200 && hr.status_code < 300) ? 0 : 1;
}

int cmd_inspect(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: hm inspect <hmq_model_dir> [--verify-gpu] [--verify-checksums] [--write-checksums]\n");
        return 2;
    }
    const std::string model_dir = hm::expand_user_path(argv[1]).string();
    bool verify_gpu = false;
    bool verify_checksums = false;
    bool write_checksums = false;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--verify-gpu") verify_gpu = true;
        else if (a == "--verify-checksums") verify_checksums = true;
        else if (a == "--write-checksums") write_checksums = true;
    }

    hm::MetalContext ctx;
    const auto& di = ctx.device_info();
    std::printf("[HeavyMetal] GPU: %s | Unified=%s | WorkingSet=%.2f GiB | MetalLib=%s\n",
                di.name.c_str(), di.has_unified_memory ? "YES" : "NO",
                static_cast<double>(di.recommended_working_set_bytes) / (1024.0 * 1024.0 * 1024.0),
                di.metallib_source.c_str());

    hm::HmqModelLoader loader;
    loader.load(ctx, model_dir, true);
    const auto& m = loader.manifest();
    std::printf("[HeavyMetal] Loaded %s (HMQ v%u, %s, group=%u, tensors=%zu) in %.2f ms\n",
                m.model_type.c_str(), m.format_version,
                hm::quant_mode_name(m.quant_mode).data(), m.group_size,
                m.tensors.size(), loader.last_load_ms());
    if (m.is_dory2()) {
        std::printf("  Dory2: layers=%d (%d in + %d rec x 1..%d + %d out) hidden=%d vocab=%d max_pos=%d abi=%u\n",
                    m.dory2_config.num_hidden_layers,
                    m.dory2_config.n_input_layers,
                    m.dory2_config.n_recurrent_layers,
                    m.dory2_config.loop_conditioning_max_loops,
                    m.dory2_config.n_output_layers,
                    m.dory2_config.hidden_size,
                    m.dory2_config.vocab_size,
                    m.dory2_config.max_position_embeddings,
                    m.converter_abi_version);
    } else if (m.is_nemochonk()) {
        const auto& nc = m.nemochonk_config;
        std::printf("  NemoChonk: blocks=%d (sublayers=%d) dim=%d vocab=%d experts=%d(top%d,lat=%d) "
                    "mtp=%d(d=%d) vision=%s(%.2f GiB) embed_mmap=%s abi=v%u\n",
                    nc.n_blocks, nc.n_sublayers, nc.dim, nc.vocab_size,
                    nc.moe_num_experts, nc.moe_num_experts_per_tok, nc.moe_expert_latent_dim,
                    nc.mtp_n_layers, nc.mtp_depth,
                    m.vision_file_bytes > 0 ? "YES" : "NO",
                    static_cast<double>(m.vision_file_bytes) / (1024.0 * 1024.0 * 1024.0),
                    m.embed_file_bytes > 0 ? "YES" : "NO",
                    m.converter_abi_version);
    }

    std::map<std::string, std::pair<size_t, uint64_t>> by_role;
    uint64_t total_payload = 0;
    for (const auto& t : m.tensors) {
        auto& acc = by_role[t.role];
        acc.first += 1;
        acc.second += t.data_bytes + t.sb_bytes + t.delta_bytes;
        total_payload += t.data_bytes + t.sb_bytes + t.delta_bytes;
    }
    for (const auto& [role, st] : by_role) {
        std::printf("  %-14s %6zu %10.3f GiB\n", role.c_str(), st.first,
                    static_cast<double>(st.second) / (1024.0 * 1024.0 * 1024.0));
    }
    std::printf("  %-14s %6zu %10.3f GiB\n", "TOTAL", m.tensors.size(),
                static_cast<double>(total_payload) / (1024.0 * 1024.0 * 1024.0));

    if (write_checksums) {
        hm::add_checksums_to_manifest(model_dir);
        std::printf("[HeavyMetal] Recorded BLAKE3 checksums in %s/manifest.json\n", model_dir.c_str());
    }

    if (verify_checksums) {
        auto rep = hm::verify_hmq_checksums(model_dir);
        if (rep.ok) {
            std::printf("[HeavyMetal] Checksums OK (%zu file(s) verified)\n", rep.verified_files);
        } else {
            for (const auto& err : rep.errors) {
                std::fprintf(stderr, "[HeavyMetal] CHECKSUM FAIL: %s\n", err.c_str());
            }
            return 1;
        }
    }

    if (verify_gpu) {
        std::vector<std::string> probes;
        switch (m.architecture()) {
            case hm::ModelArchitecture::BailingMoeV3:
                probes = {"model.word_embeddings.weight",
                          "model.layers.1.mlp.experts.gate_up_proj",
                          "lm_head.weight"};
                break;
            case hm::ModelArchitecture::Dory2:
                probes = {"model.layers.0.mixer.vkqz_proj.weight",
                          "model.layers.0.mixer.v_proj.weight",
                          "model.layers.0.mixer.kqz_proj.weight",
                          "model.layers.1.mixer.up_proj.weight",
                          "model.layers.1.mixer.down_proj.weight",
                          "model.layers.5.mixer.qkv_proj.weight",
                          "model.layers.14.mixer.vkqz_proj.weight",
                          "lm_head.weight"};
                break;
            case hm::ModelArchitecture::Qwen4Moe:
                probes = {"model.language_model.layers.0.mlp.experts.gate_up_proj",
                          "model.language_model.layers.0.linear_attn.in_proj_qkvz.weight",
                          "lm_head.weight"};
                break;
            case hm::ModelArchitecture::NemoChonk:
                probes = {"layers.0.gdp.wqkv_gate",
                          "layers.0.dense.w2",
                          "layers.3.dsa.qkv",
                          "layers.3.moe.experts_w1",
                          "layers.3.moe.experts_w2",
                          "layers.3.moe.shared_w2",
                          "mtp.linear",
                          "mtp.moe.experts_w1",
                          "mtp.moe.experts_w2",
                          "lm_head"};
                break;
            case hm::ModelArchitecture::Unknown:
                break;
        }
        size_t total_err = 0;
        size_t verified_cnt = 0;
        for (const auto& tn : probes) {
            const auto* te = m.find(tn);
            if (!te || !te->is_quantized()) continue;
            size_t err = loader.verify_tensor_gpu_vs_cpu(ctx, tn, 256);
            std::printf("  verify %-56s -> mismatches=%zu\n", tn.c_str(), err);
            total_err += err;
            ++verified_cnt;
        }
        if (verified_cnt == 0) {
            std::printf("  verify skipped (no quantized probe tensors in %s mode)\n",
                        hm::quant_mode_name(m.quant_mode).data());
        }
        return total_err == 0 ? 0 : 1;
    }
    return 0;
}

int cmd_convert(int argc, char** argv) {
    hm::ConvertOptions opts;
    bool repack_v2 = false;
    bool symlink_ple = true;
    int ple_4b_override = -1;
    int cpu_embed_override = -1;
    int no_mtp_override = -1;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--src" && i + 1 < argc) opts.src_dir = hm::expand_user_path(argv[++i]);
        else if (a == "--dst" && i + 1 < argc) opts.dst_dir = hm::expand_user_path(argv[++i]);
        else if (a == "--mode" && i + 1 < argc) {
            std::string m = argv[++i];
            if (!hm::parse_quant_mode(m, opts.mode)) {
                std::fprintf(stderr, "Invalid --mode: %s (expected 6b8b|8b|4b|3b|2b3b|bf16|6b8b_v6|5b6b)\n", m.c_str());
                return 2;
            }
        } else if (a == "--calib-dir" && i + 1 < argc) opts.calib_dir = hm::expand_user_path(argv[++i]);
        else if (a == "--allow-rtn") opts.allow_rtn = true;
        else if (a == "--head-bf16") opts.head_bf16 = true;
        else if (a == "--ple-4b") ple_4b_override = 1;
        else if (a == "--ple-bf16") ple_4b_override = 0;
        else if (a == "--cpu-embed") cpu_embed_override = 1;
        else if (a == "--gpu-embed") cpu_embed_override = 0;
        else if (a == "--no-mtp") no_mtp_override = 1;
        else if (a == "--with-mtp") no_mtp_override = 0;
        else if (a == "--no-vision") opts.no_vision = true;
        else if (a == "--no-lora") opts.include_lora = false;
        else if (a == "--skip-ple") opts.skip_ple = true;
        else if (a == "--repack-v2") repack_v2 = true;
        else if (a == "--copy-ple") symlink_ple = false;
        else if (a == "--threads" && i + 1 < argc) opts.num_threads = std::atoi(argv[++i]);
        else if (a == "-h" || a == "--help") {
            std::fprintf(stderr,
                         "Usage: hm convert --src <dir> --dst <dir> [--mode 6b8b|8b|4b|3b|2b3b|bf16|6b8b_v6|5b6b] "
                         "[--calib-dir <dir>] [--allow-rtn] "
                         "[--ple-4b|--ple-bf16] [--cpu-embed|--gpu-embed] [--no-mtp|--with-mtp] "
                         "[--no-vision] [--head-bf16] [--repack-v2] [--copy-ple] [--threads N]\n");
            return 0;
        } else {
            std::fprintf(stderr, "Unknown argument to 'hm convert': %s\n", a.c_str());
            return 2;
        }
    }
    const bool is_low_ram = (opts.mode == hm::QuantMode::Rht3b || opts.mode == hm::QuantMode::Rht2b3b);
    opts.ple_4b = (ple_4b_override >= 0) ? (ple_4b_override == 1) : is_low_ram;
    opts.cpu_embed = (cpu_embed_override >= 0) ? (cpu_embed_override == 1) : is_low_ram;
    opts.no_mtp = (no_mtp_override >= 0) ? (no_mtp_override == 1) : is_low_ram;
    if (opts.src_dir.empty() || opts.dst_dir.empty()) {
        std::fprintf(stderr, "Usage: hm convert --src <dir> --dst <dir> [options]\n");
        return 2;
    }
    if (repack_v2) {
        hm::RepackV2Options ropts;
        ropts.src_hmq_dir = opts.src_dir;
        ropts.dst_hmq_dir = opts.dst_dir;
        ropts.symlink_ple = symlink_ple;
        ropts.num_threads = opts.num_threads;
        hm::repack_hmq_v1_to_v2(ropts);
    } else {
        const std::string arch = hm::detect_source_model_type_from_dir(opts.src_dir);
        if (arch == "nemochonk") {
            if (cpu_embed_override < 0) opts.cpu_embed = true;
            hm::convert_nemochonk_to_hmq(opts);
        } else if (arch == "dory2") {
            hm::convert_dory2_to_hmq(opts);
        } else if (arch == "bailing_moe_v3") {
            hm::convert_bailing_checkpoint(opts);
        } else if (arch == "qwen4_moe") {
            hm::convert_qwen4_checkpoint(opts);
        } else {
            throw std::runtime_error("Unsupported source model architecture: " + arch);
        }
    }
    try {
        hm::add_checksums_to_manifest(opts.dst_dir);
        std::printf("[HeavyMetal] Recorded BLAKE3 checksums in %s/manifest.json\n", opts.dst_dir.c_str());
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[HeavyMetal] Warning: could not record BLAKE3 checksums: %s\n", e.what());
    }
    return 0;
}

int cmd_cache(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: hm cache <stats|clear|prune> [model_id] [--max-gb N] [--force] [--config <path>]\n");
        return 2;
    }
    const std::string action = argv[1];
    std::filesystem::path config_path = hm::default_config_path();
    std::string target_model;
    uint64_t max_bytes = 0;
    bool force = false;

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--config" && i + 1 < argc) config_path = hm::expand_user_path(argv[++i]);
        else if (a == "--max-gb" && i + 1 < argc) {
            double gb = std::strtod(argv[++i], nullptr);
            if (gb < 0.0) { std::fprintf(stderr, "Invalid --max-gb\n"); return 2; }
            max_bytes = static_cast<uint64_t>(gb * 1024.0 * 1024.0 * 1024.0);
        } else if (a == "--force" || a == "-f") force = true;
        else if (a == "-h" || a == "--help") {
            std::fprintf(stderr, "Usage: hm cache <stats|clear|prune> [model_id] [--max-gb N] [--force] [--config <path>]\n");
            return 0;
        } else if (!a.empty() && a[0] != '-') {
            target_model = a;
        } else {
            std::fprintf(stderr, "Unknown argument to 'hm cache %s': %s\n", action.c_str(), a.c_str());
            return 2;
        }
    }

    hm::AppConfig app = load_config_or_defaults(config_path);
    if (action == "stats" || action == "status") {
        std::printf("%s", hm::format_cache_stats_table(app).c_str());
        return 0;
    }

    const auto targets = hm::resolve_cache_targets(app);
    bool matched_any = false;
    int rc = 0;
    for (const auto& t : targets) {
        if (!target_model.empty() && t.model_id != target_model) continue;
        matched_any = true;
        if (action == "clear") {
            auto r = hm::clear_l2_cache_dir(t.cache_dir, force);
            std::printf("[%s] %s: %s (freed %s)\n",
                        r.ok ? "OK" : "FAIL", t.model_id.c_str(), r.message.c_str(),
                        hm::format_bytes_human(r.bytes_freed).c_str());
            if (!r.ok) rc = 1;
        } else if (action == "prune") {
            const uint64_t limit = (max_bytes > 0) ? max_bytes : t.max_l2_bytes;
            auto r = hm::prune_l2_cache_dir(t.cache_dir, limit, force);
            std::printf("[%s] %s: %s (removed %llu file(s), freed %s)\n",
                        r.ok ? "OK" : "FAIL", t.model_id.c_str(), r.message.c_str(),
                        static_cast<unsigned long long>(r.files_removed),
                        hm::format_bytes_human(r.bytes_freed).c_str());
            if (!r.ok) rc = 1;
        } else {
            std::fprintf(stderr, "Unknown cache action: %s (expected stats|clear|prune)\n", action.c_str());
            return 2;
        }
    }
    if (!matched_any) {
        std::fprintf(stderr, "Model '%s' not found in config.\n", target_model.c_str());
        return 1;
    }
    return rc;
}

std::atomic<bool> g_top_stop{false};
void handle_top_sig(int) { g_top_stop.store(true, std::memory_order_release); }

int cmd_top(int argc, char** argv) {
    std::filesystem::path config_path = hm::default_config_path();
    int interval_ms = 1000;
    bool once = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--config" && i + 1 < argc) config_path = hm::expand_user_path(argv[++i]);
        else if ((a == "--interval" || a == "-i") && i + 1 < argc) interval_ms = std::max(200, std::atoi(argv[++i]));
        else if (a == "--once" || a == "-1") once = true;
        else if (a == "-h" || a == "--help") {
            std::fprintf(stderr, "Usage: hm top [--interval <ms>] [--once] [--config <path>]\n");
            return 0;
        } else {
            std::fprintf(stderr, "Unknown argument to 'hm top': %s\n", a.c_str());
            return 2;
        }
    }

    hm::AppConfig app = load_config_or_defaults(config_path);
    g_top_stop.store(false, std::memory_order_release);
    std::signal(SIGINT, handle_top_sig);
    std::signal(SIGTERM, handle_top_sig);

    do {
        auto health = hm::http_local_request(app.host, app.port, "GET", "/health", {}, app.api_key, 1500);
        auto metrics = hm::http_local_request(app.host, app.port, "GET", "/metrics?format=json", {}, app.api_key, 1500);
        std::string frame = hm::render_top_frame(app, health, metrics);
        if (!once) {
            std::printf("\033[2J\033[H");
        }
        std::printf("%s", frame.c_str());
        std::fflush(stdout);
        if (once) break;
        for (int waited = 0; waited < interval_ms && !g_top_stop.load(std::memory_order_acquire); waited += 100) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
    } while (!g_top_stop.load(std::memory_order_acquire));

    return 0;
}

int cmd_pull(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr,
                     "Usage: hm pull <alias|org/repo|local_dir> [--id <model_id>] [--models-dir <dir>] "
                     "[--config <path>] [--lite-only] [--no-verify] [--no-register] [--hf-token <tok>]\n"
                     "\nBuilt-in aliases:\n");
        for (const auto& al : hm::builtin_model_aliases()) {
            std::fprintf(stderr, "  %-14s -> %s (%s)\n",
                         al.alias.c_str(), al.hf_repo.c_str(), al.description.c_str());
        }
        return 2;
    }
    hm::PullOptions opts;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--id" && i + 1 < argc) opts.alias_id = argv[++i];
        else if (a == "--models-dir" && i + 1 < argc) opts.models_dir = hm::expand_user_path(argv[++i]);
        else if (a == "--config" && i + 1 < argc) opts.config_path = hm::expand_user_path(argv[++i]);
        else if (a == "--lite-only") opts.lite_only = true;
        else if (a == "--no-verify") opts.verify_checksums = false;
        else if (a == "--no-register") opts.register_in_config = false;
        else if (a == "--hf-token" && i + 1 < argc) opts.hf_token = argv[++i];
        else if (a == "-h" || a == "--help") {
            std::fprintf(stderr,
                         "Usage: hm pull <alias|org/repo|local_dir> [--id <model_id>] [--models-dir <dir>] "
                         "[--config <path>] [--lite-only] [--no-verify] [--no-register] [--hf-token <tok>]\n");
            return 0;
        } else if (opts.source.empty() && !a.empty() && a[0] != '-') {
            opts.source = a;
        } else {
            std::fprintf(stderr, "Unknown argument to 'hm pull': %s\n", a.c_str());
            return 2;
        }
    }
    if (opts.source.empty()) {
        std::fprintf(stderr, "Missing model source for 'hm pull'\n");
        return 2;
    }
    auto res = hm::pull_model(opts);
    if (res.ok) {
        std::printf("[OK] %s\n", res.message.c_str());
        if (!res.installed_dir.empty()) {
            std::printf("  Model ID : %s\n  Path     : %s\n", res.model_id.c_str(), res.installed_dir.c_str());
        }
        return 0;
    }
    std::fprintf(stderr, "[ERROR] %s\n", res.message.c_str());
    return 1;
}

int cmd_rm(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: hm rm <model_id> [--config <path>] [--delete-files] [--force]\n");
        return 2;
    }
    std::filesystem::path config_path = hm::default_config_path();
    std::string target;
    bool delete_files = false;
    bool force = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--config" && i + 1 < argc) config_path = hm::expand_user_path(argv[++i]);
        else if (a == "--delete-files" || a == "--delete") delete_files = true;
        else if (a == "--force" || a == "-f") force = true;
        else if (a == "-h" || a == "--help") {
            std::fprintf(stderr, "Usage: hm rm <model_id> [--config <path>] [--delete-files] [--force]\n");
            return 0;
        } else if (target.empty() && !a.empty() && a[0] != '-') {
            target = a;
        } else {
            std::fprintf(stderr, "Unknown argument to 'hm rm': %s\n", a.c_str());
            return 2;
        }
    }
    if (target.empty()) {
        std::fprintf(stderr, "Missing model ID for 'hm rm'\n");
        return 2;
    }
    std::string msg;
    const bool ok = hm::remove_model(target, config_path, delete_files, force, msg);
    std::printf("%s\n", msg.c_str());
    return ok ? 0 : 1;
}

int cmd_bar() {
    const std::vector<std::filesystem::path> candidates = {
        hm::expand_user_path("~/Applications/HeavyMetalBar.app"),
        std::filesystem::path("/Applications/HeavyMetalBar.app"),
        resolve_self_binary().parent_path() / "HeavyMetalBar.app",
    };
    for (const auto& app : candidates) {
        std::error_code ec;
        if (std::filesystem::exists(app, ec)) {
            std::string app_s = app.string();
            std::string open_exe = "/usr/bin/open";
            char* oargv[] = {open_exe.data(), app_s.data(), nullptr};
            ::execv("/usr/bin/open", oargv);
            std::perror("execv(/usr/bin/open)");
            return 1;
        }
    }
    std::fprintf(stderr, "HeavyMetalBar.app not found in ~/Applications or /Applications.\n"
                         "Build it with: bash macos/HeavyMetalBar/build_app.sh ~/Applications/HeavyMetalBar.app\n");
    return 1;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        print_main_usage(argv[0]);
        return 2;
    }
    const std::string cmd = argv[1];
    if (cmd == "-h" || cmd == "--help" || cmd == "help") {
        print_main_usage(argv[0]);
        return 0;
    }
    if (cmd == "version" || cmd == "--version" || cmd == "-v") {
        std::printf("HeavyMetal %s\n", std::string(hm::kVersion).c_str());
        return 0;
    }

    try {
        if (cmd == "serve") {
            return hm::run_serve_cli(argc - 1, argv + 1, "hm serve");
        }
        if (cmd == "run" || cmd == "generate") {
            return hm::run_generate_cli(argc - 1, argv + 1, "hm run");
        }
        if (cmd == "init") {
            return cmd_init(argc - 1, argv + 1);
        }
        if (cmd == "list" || cmd == "ls") {
            return cmd_list(argc - 1, argv + 1);
        }
        if (cmd == "doctor") {
            return cmd_doctor(argc - 1, argv + 1);
        }
        if (cmd == "service") {
            return cmd_service(argc - 1, argv + 1);
        }
        if (cmd == "wake") {
            return cmd_wake_or_unload(true, argc - 1, argv + 1);
        }
        if (cmd == "unload") {
            return cmd_wake_or_unload(false, argc - 1, argv + 1);
        }
        if (cmd == "inspect") {
            return cmd_inspect(argc - 1, argv + 1);
        }
        if (cmd == "convert") {
            return cmd_convert(argc - 1, argv + 1);
        }
        if (cmd == "cache") {
            return cmd_cache(argc - 1, argv + 1);
        }
        if (cmd == "top") {
            return cmd_top(argc - 1, argv + 1);
        }
        if (cmd == "pull") {
            return cmd_pull(argc - 1, argv + 1);
        }
        if (cmd == "rm" || cmd == "remove") {
            return cmd_rm(argc - 1, argv + 1);
        }
        if (cmd == "bar" || cmd == "menubar") {
            return cmd_bar();
        }
        std::fprintf(stderr, "Unknown command: %s\n\n", cmd.c_str());
        print_main_usage(argv[0]);
        return 2;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[HeavyMetal] ERROR: %s\n", e.what());
        return 1;
    }
}
