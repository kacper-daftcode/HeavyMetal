#include "hm/http_server.hpp"
#include "hm/server_backend.hpp"

#include <atomic>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <thread>

namespace {
std::atomic<bool> g_stop_requested{false};
hm::HttpServer* g_server_ptr = nullptr;

void handle_signal(int) {
    g_stop_requested.store(true, std::memory_order_release);
}
} // namespace

static void print_usage(const char* argv0) {
    std::fprintf(stderr,
                 "HeavyMetal OpenAI-Compatible Inference Server (Qwen4-35B-A3B on Apple M5 Max Metal 4.1)\n"
                 "Usage: %s [options]\n"
                 "Options:\n"
                 "  --model <hmq_dir>       HMQ model directory (default: /Users/kacper/dev/models/Qwen4-35B-A3B-HeavyMetal-6b8b)\n"
                 "  --metallib <path>       Path to heavymetal.metallib (default: auto-detect)\n"
                 "  --model-id <name>       OpenAI model ID advertised on /v1/models (default: qwen4-35b-a3b)\n"
                 "  --host <addr>           Bind address (default: 127.0.0.1)\n"
                 "  --port <port>           TCP port (default: 8080)\n"
                 "  --max-slots <C>         Max concurrent continuous-batching slots 1..8 (default: 8)\n"
                 "  --max-seq <N>           Max sequence length per slot (default: 32768; up to 1048576)\n"
                 "  --kv-pages <P>          Trellis-KV L1 pool pages (64 tok/page; default: 2048 = 128K tok)\n"
                 "  --gdn-anchors <N>       Max L1 RAM GDN recurrent state anchors (~61 MiB each; default: 64)\n"
                 "  --mtp3 / --no-mtp3      Enable/disable native Qwen4 MTP3 (K=3) speculative decoding (default: ON)\n"
                 "  --fast-i8               Use ~85 TOPS INT8 dynamic prefill\n"
                 "  --cache-dir <dir>       L2 persistent NVMe prefix cache directory (default: ~/.cache/heavymetal/kv_l2)\n"
                 "  --max-l2-gb <GB>        Max L2 NVMe cache budget in GiB (default: 64)\n"
                 "  --no-prefix-cache       Disable L1/L2 prefix cache\n"
                 "  --no-warmup             Skip 1-token startup GPU warmup\n",
                 argv0);
}

int main(int argc, char** argv) {
    hm::ServerEngineConfig ecfg;
    hm::HttpServerConfig hcfg;
    hcfg.host = "127.0.0.1";
    hcfg.port = 8080;
    hcfg.num_threads = 16;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) ecfg.model_dir = argv[++i];
        else if (a == "--metallib" && i + 1 < argc) ecfg.metallib_path = argv[++i];
        else if (a == "--model-id" && i + 1 < argc) ecfg.model_id = argv[++i];
        else if (a == "--host" && i + 1 < argc) hcfg.host = argv[++i];
        else if (a == "--port" && i + 1 < argc) hcfg.port = static_cast<uint16_t>(std::atoi(argv[++i]));
        else if (a == "--max-slots" && i + 1 < argc) ecfg.max_slots = static_cast<uint32_t>(std::atoi(argv[++i]));
        else if (a == "--max-seq" && i + 1 < argc) ecfg.max_seq_len = static_cast<uint32_t>(std::atoi(argv[++i]));
        else if (a == "--kv-pages" && i + 1 < argc) ecfg.kv_pool_pages = static_cast<uint32_t>(std::atoi(argv[++i]));
        else if (a == "--gdn-anchors" && i + 1 < argc) ecfg.gdn_snapshot_budget = static_cast<uint32_t>(std::atoi(argv[++i]));
        else if (a == "--mtp3") ecfg.mtp3_enabled = true;
        else if (a == "--no-mtp3") ecfg.mtp3_enabled = false;
        else if (a == "--fast-i8") ecfg.fast_i8_prefill = true;
        else if (a == "--cache-dir" && i + 1 < argc) ecfg.cache_dir = argv[++i];
        else if (a == "--max-l2-gb" && i + 1 < argc) {
            ecfg.max_l2_bytes = static_cast<uint64_t>(std::atoll(argv[++i])) * 1024ULL * 1024ULL * 1024ULL;
        }
        else if (a == "--no-prefix-cache") ecfg.enable_prefix_cache = false;
        else if (a == "--no-warmup") ecfg.warmup = false;
        else if (a == "-h" || a == "--help") {
            print_usage(argv[0]);
            return 0;
        }
    }

    try {
        std::fprintf(stderr, "[HeavyMetal] Initializing engine from %s ...\n", ecfg.model_dir.c_str());
        auto backend = std::make_shared<hm::HeavyMetalHttpBackend>(ecfg);
        auto& eng = backend->engine();
        std::fprintf(stderr,
                     "[HeavyMetal] Ready! Model=%s (%s) | GPU=%s | Load=%.2f ms | Slots=%u | MaxSeq=%u | "
                     "TrellisKV=%u pages (%.2f GiB) | MTP3=%s | PrefixCache=%s\n",
                     ecfg.model_id.c_str(),
                     hm::quant_mode_name(eng.manifest().quant_mode).data(),
                     eng.metal_context().device_info().name.c_str(),
                     eng.loader().last_load_ms(),
                     eng.config().max_slots,
                     eng.config().max_seq_len,
                     eng.trellis_pool() ? eng.trellis_pool()->config().max_pages : eng.config().kv_pool_pages,
                     eng.prefix_cache()
                         ? (double(eng.prefix_cache()->config().max_l1_pages) *
                            double(eng.prefix_cache()->config().kv_page_bytes) / (1024.0 * 1024.0 * 1024.0))
                         : 0.0,
                     eng.config().mtp3_enabled ? "ON (K=3)" : "OFF",
                     eng.config().enable_prefix_cache ? "L1+L2 NVMe" : "OFF");

        hm::HttpServer server(backend, hcfg);
        g_server_ptr = &server;
        std::signal(SIGINT, handle_signal);
        std::signal(SIGTERM, handle_signal);

        server.start();
        std::fprintf(stderr,
                     "[HeavyMetal] Listening on http://%s:%u (OpenAI /v1/chat/completions, /v1/models, /metrics, /health)\n",
                     hcfg.host.c_str(), server.bound_port());

        while (!g_stop_requested.load(std::memory_order_acquire) && server.is_running()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }

        std::fprintf(stderr, "\n[HeavyMetal] Shutting down and flushing L2 NVMe Prefix Cache...\n");
        server.stop();
        backend->shutdown();
        std::fprintf(stderr, "[HeavyMetal] Clean shutdown complete.\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[HeavyMetal] FATAL: %s\n", e.what());
        return 1;
    }
}
