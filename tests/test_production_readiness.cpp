#include "hm/config.hpp"
#include "hm/http_server.hpp"
#include "hm/json.hpp"
#include "hm/logging.hpp"
#include "hm/metal_context.hpp"
#include "hm/prefix_cache.hpp"
#include "hm/service.hpp"
#include "hm/version.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond)                                                                             \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond);              \
            ++g_failures;                                                                       \
        }                                                                                       \
    } while (0)

#define CHECK_EQ(a, b)                                                                          \
    do {                                                                                        \
        auto _va = (a);                                                                         \
        auto _vb = (b);                                                                         \
        if (!(_va == _vb)) {                                                                    \
            std::ostringstream _oss;                                                            \
            _oss << "FAIL [" << __FILE__ << ":" << __LINE__ << "]: " << #a << " == " << #b      \
                 << "\n  lhs: [" << _va << "]\n  rhs: [" << _vb << "]\n";                       \
            std::fprintf(stderr, "%s", _oss.str().c_str());                                     \
            ++g_failures;                                                                       \
        }                                                                                       \
    } while (0)

struct TempDir {
    std::filesystem::path path;
    explicit TempDir(const std::string& tag) {
        path = std::filesystem::temp_directory_path() /
               ("hm_prod_test_" + tag + "_" + std::to_string(static_cast<long>(::getpid())));
        std::filesystem::remove_all(path);
        std::filesystem::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

class InMemKvAdapter final : public hm::KvPageStorageAdapter {
public:
    InMemKvAdapter(uint32_t pages, size_t page_bytes)
        : page_bytes_(page_bytes), storage_(size_t(pages) * page_bytes, 0) {}

    void read_page_bytes(uint32_t page_id, void* dst, size_t byte_len) override {
        std::memcpy(dst, storage_.data() + size_t(page_id) * page_bytes_, byte_len);
    }
    void write_page_bytes(uint32_t page_id, const void* src, size_t byte_len) override {
        std::memcpy(storage_.data() + size_t(page_id) * page_bytes_, src, byte_len);
    }

private:
    size_t page_bytes_;
    std::vector<uint8_t> storage_;
};

class MockMultiModelBackend final : public hm::InferenceBackend {
public:
    std::string last_woken;
    std::string last_unloaded;
    std::string last_model;
    bool last_pin_prefix = false;
    std::atomic<bool> qwen_loaded{false};
    std::atomic<bool> edge_loaded{false};
    std::atomic<uint32_t> score_calls{0};

    std::string model_id() override { return "qwen4-35b-a3b"; }
    std::vector<std::string> model_ids() override {
        return {"qwen4-35b-a3b", "qwen4-35b-a3b-lite", "edge0-8b-a1b", "auto"};
    }
    bool has_model(const std::string& id) override {
        return id == "qwen4-35b-a3b" || id == "qwen4-35b-a3b-lite" ||
               id == "edge0-8b-a1b" || id == "auto";
    }
    std::string resolve_model_for_request(
        const hm::ChatCompletionRequest& req,
        std::string* out_reason = nullptr
    ) override {
        if (req.model == "auto") {
            if (out_reason) *out_reason = "fast_text";
            return "edge0-8b-a1b";
        }
        if (out_reason) out_reason->clear();
        return req.model;
    }
    std::optional<hm::PowerSnapshot> power_snapshot() const override {
        hm::PowerSnapshot p;
        p.on_battery = true;
        p.has_battery = true;
        p.battery_percent = 82;
        p.low_power_mode = false;
        p.thermal_state = hm::ThermalState::Nominal;
        p.sleep_assertion_active = false;
        return p;
    }
    std::optional<hm::EffectivePowerPolicy> power_policy() const override {
        hm::EffectivePowerPolicy pol;
        pol.idle_timeout_sec = 60;
        pol.max_slots_cap = 2;
        pol.prefer_eco_model = true;
        pol.disable_speculative_mtp = false;
        return pol;
    }
    hm::JevScoreOutput score_decision_candidates(
        const std::string& model,
        const std::string& prefix,
        const std::string& /*suffix*/,
        const std::vector<std::string>& /*images*/,
        const std::vector<std::string>& candidate_labels,
        bool /*allow_local_file_images*/,
        std::atomic<bool>& /*client_disconnected*/
    ) override {
        score_calls.fetch_add(1, std::memory_order_relaxed);
        hm::JevScoreOutput out;
        out.cached_tokens = (prefix.find("(none)") == std::string::npos) ? 64u : 0u;
        out.candidate_logits.resize(candidate_labels.size(), 0.0f);
        if (prefix.find("(none)") != std::string::npos) {
            // Content-free prior: uniform 0 logits
            return out;
        }
        if (model == "edge0-8b-a1b") {
            // Uncertain S1 logits to trigger escalation when escalate_below > 0.6
            if (!out.candidate_logits.empty()) out.candidate_logits[0] = 0.1f;
            if (out.candidate_logits.size() > 1) out.candidate_logits[1] = 0.0f;
        } else {
            // High-confidence S2 logits strongly selecting slot 0
            if (!out.candidate_logits.empty()) out.candidate_logits[0] = 5.0f;
            for (size_t i = 1; i < out.candidate_logits.size(); ++i) {
                out.candidate_logits[i] = -2.0f;
            }
        }
        return out;
    }
    bool uses_bailing_tool_format_for_model(const std::string& m) const noexcept override {
        return m == "edge0-8b-a1b";
    }
    hm::MetricsSnapshot get_metrics() override {
        hm::MetricsSnapshot ms;
        ms.gpu_allocated_bytes = 123456789ULL;
        return ms;
    }
    hm::WakeResult wake() override { return wake_model("qwen4-35b-a3b"); }
    hm::WakeResult wake_model(const std::string& model) override {
        last_woken = model;
        if (model == "edge0-8b-a1b") {
            bool was = edge_loaded.exchange(true);
            return hm::WakeResult{true, was, was ? 0.0 : 12.5};
        }
        bool was = qwen_loaded.exchange(true);
        return hm::WakeResult{true, was, was ? 0.0 : 42.0};
    }
    bool unload_if_idle() override {
        last_unloaded = "*";
        qwen_loaded.store(false);
        edge_loaded.store(false);
        return true;
    }
    bool unload_model_if_idle(const std::string& model) override {
        last_unloaded = model;
        if (model == "edge0-8b-a1b") edge_loaded.store(false);
        else qwen_loaded.store(false);
        return true;
    }
    bool is_loaded() const noexcept override {
        return qwen_loaded.load() || edge_loaded.load();
    }
    std::vector<hm::ModelRuntimeStatus> model_statuses() override {
        return {
            hm::ModelRuntimeStatus{"qwen4-35b-a3b", {"qwen4-35b-a3b-lite"}, "qwen4_moe",
                                   qwen_loaded.load(), 0, 0, 300, 0.0, 120.0, 0},
            hm::ModelRuntimeStatus{"edge0-8b-a1b", {}, "bailing_moe_v3",
                                   edge_loaded.load(), 0, 0, 300, 0.0, 200.0, 0},
        };
    }
    void run_chat_completion(
        const hm::ChatCompletionRequest& req,
        const hm::StreamCallback& on_chunk,
        std::atomic<bool>& /*client_disconnected*/
    ) override {
        last_model = req.model;
        last_pin_prefix = req.pin_prefix;
        hm::StreamChunk ch;
        if (req.stream && req.raw_body.find("test_slow_stream")) {
            ch.content_delta = "tick";
            for (int i = 0; i < 10; ++i) {
                if (req.poll_disconnected && req.poll_disconnected()) return;
                on_chunk(ch);
                std::this_thread::sleep_for(std::chrono::milliseconds(30));
            }
        }
        ch.content_delta = "served:" + req.model;
        ch.is_final = true;
        ch.finish_reason = "stop";
        ch.usage = {10, 4, 0};
        on_chunk(ch);
    }
};

std::string raw_http_exchange(
    const char* host,
    int family,
    uint16_t port,
    const std::string& wire_req
) {
    int fd = ::socket(family, SOCK_STREAM, 0);
    if (fd < 0) return "";
    int rc = -1;
    if (family == AF_INET) {
        sockaddr_in a{};
        a.sin_family = AF_INET;
        a.sin_port = htons(port);
        ::inet_pton(AF_INET, host, &a.sin_addr);
        rc = ::connect(fd, reinterpret_cast<const sockaddr*>(&a), sizeof(a));
    } else {
        sockaddr_in6 a{};
        a.sin6_family = AF_INET6;
        a.sin6_port = htons(port);
        ::inet_pton(AF_INET6, host, &a.sin6_addr);
        rc = ::connect(fd, reinterpret_cast<const sockaddr*>(&a), sizeof(a));
    }
    if (rc != 0) {
        ::close(fd);
        return "";
    }
    size_t sent = 0;
    while (sent < wire_req.size()) {
        ssize_t n = ::send(fd, wire_req.data() + sent, wire_req.size() - sent, 0);
        if (n <= 0) break;
        sent += static_cast<size_t>(n);
    }
    std::string resp;
    char buf[4096];
    for (;;) {
        ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) break;
        resp.append(buf, static_cast<size_t>(n));
    }
    ::close(fd);
    return resp;
}

void test_embedded_metallib() {
    std::printf("[1] Testing embedded Metal 4.1 shader library...\n");
    hm::MetalContext ctx;
    const auto& di = ctx.device_info();
    CHECK(!di.name.empty());
    CHECK(di.has_unified_memory);
    CHECK(di.loaded_embedded_metallib);
    CHECK_EQ(di.metallib_source, std::string("embedded"));
    CHECK(!di.macos_version.empty());
    CHECK(di.recommended_working_set_bytes > 0);
    CHECK(ctx.mtl_pipeline_raw("hm_dequant_affine6_g64") != nullptr);
    CHECK(hm::query_process_rss_bytes() > 0);
}

void test_config_and_env() {
    std::printf("[2] Testing AppConfig round-trip, validation & env overrides...\n");
    TempDir tmp("cfg");
    const auto cfg_path = tmp.path / "config.json";

    hm::AppConfig c;
    c.host = "localhost";
    c.port = 18080;
    c.api_key = "secret-xyz";
    c.cors_origins = {"http://localhost:*"};
    c.strict_model_validation = true;
    c.idle_timeout_sec = 420;
    c.start_idle = true;
    c.models_dir = tmp.path / "models";
    c.cache_dir = tmp.path / "cache";
    c.logging.min_level = hm::LogLevel::Debug;
    c.logging.json_format = true;
    c.logging.log_file = tmp.path / "server.log";

    hm::ModelEntryConfig m;
    m.id = "qwen4-35b-a3b";
    m.path = tmp.path / "models" / "qwen4";
    m.is_default = true;
    m.max_slots = 4;
    m.max_seq_len = 131072;
    m.kv_pool_pages = 4096;
    m.lite_shortlist = 0;
    m.lite_topk = 3;
    m.mtp3_draft_vocab_shortlist = 12345;
    c.max_l2_bytes = 1536ULL << 20;
    c.max_loaded_memory_bytes = 3328ULL << 20;
    m.max_l2_bytes = 768ULL << 20;
    c.models.push_back(m);

    hm::save_app_config(c, cfg_path);
    hm::AppConfig loaded = hm::load_app_config(cfg_path);
    CHECK_EQ(loaded.host, std::string("localhost"));
    CHECK_EQ(loaded.port, static_cast<uint16_t>(18080));
    CHECK_EQ(loaded.api_key, std::string("secret-xyz"));
    CHECK_EQ(loaded.cors_origins.size(), static_cast<size_t>(1));
    CHECK_EQ(loaded.cors_origins[0], std::string("http://localhost:*"));
    CHECK_EQ(loaded.idle_timeout_sec, 420u);
    CHECK(loaded.start_idle);
    CHECK(loaded.logging.json_format);
    CHECK_EQ(loaded.models.size(), static_cast<size_t>(1));
    CHECK_EQ(loaded.models[0].id, std::string("qwen4-35b-a3b"));
    CHECK_EQ(loaded.models[0].max_slots, 4u);
    CHECK_EQ(loaded.models[0].lite_shortlist, m.lite_shortlist);
    CHECK_EQ(loaded.models[0].lite_topk, m.lite_topk);
    CHECK_EQ(loaded.models[0].mtp3_draft_vocab_shortlist, m.mtp3_draft_vocab_shortlist);
    CHECK_EQ(loaded.max_l2_bytes, c.max_l2_bytes);
    CHECK_EQ(loaded.max_loaded_memory_bytes, c.max_loaded_memory_bytes);
    CHECK_EQ(loaded.models[0].max_l2_bytes, m.max_l2_bytes);
    using Perms = std::filesystem::perms;
    CHECK((std::filesystem::status(cfg_path).permissions() & (Perms::group_all | Perms::others_all)) == Perms::none);

    // Unknown key must throw
    const auto bad_path = tmp.path / "bad.json";
    {
        std::ofstream ofs(bad_path);
        ofs << R"({"server":{"host":"127.0.0.1","typo_key":123}})";
    }
    bool threw = false;
    try {
        (void)hm::load_app_config(bad_path);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK(threw);

    // Environment overrides
    ::setenv("HM_PORT", "19090", 1);
    ::setenv("HM_API_KEY", "env-key-999", 1);
    hm::apply_env_overrides(loaded);
    CHECK_EQ(loaded.port, static_cast<uint16_t>(19090));
    CHECK_EQ(loaded.api_key, std::string("env-key-999"));
    ::unsetenv("HM_PORT");
    ::unsetenv("HM_API_KEY");

    for (const char* json : {R"({"server":{"api_key":false}})", R"({"server":{"api_key_env":7}})"}) {
        std::ofstream(bad_path) << json;
        threw = false;
        try { (void)hm::load_app_config(bad_path); }
        catch (const std::invalid_argument&) { threw = true; }
        CHECK(threw);
    }

    ::unsetenv("HM_TEST_MISSING_KEY");
    c.api_key.clear();
    c.api_key_env = "HM_TEST_MISSING_KEY";
    hm::save_app_config(c, cfg_path);
    loaded = hm::load_app_config(cfg_path);
    hm::apply_env_overrides(loaded);
    CHECK_EQ(loaded.api_key_env, c.api_key_env);
    CHECK(loaded.api_key.empty());
    threw = false;
    try { hm::validate_server_auth(loaded); }
    catch (const std::invalid_argument& e) {
        threw = std::string(e.what()).find(c.api_key_env) != std::string::npos;
    }
    CHECK(threw);
    ::setenv("HM_TEST_MISSING_KEY", "from-env", 1);
    loaded = hm::load_app_config(cfg_path);
    hm::validate_server_auth(loaded);
    CHECK_EQ(loaded.api_key, std::string("from-env"));
    hm::save_app_config(loaded, cfg_path);
    ::unsetenv("HM_TEST_MISSING_KEY");
    CHECK(hm::load_app_config(cfg_path).api_key.empty());
    loaded.api_key = "cli-override";
    hm::validate_server_auth(loaded);

    for (auto key : {"HM_PORT", "HM_IDLE_TIMEOUT", "HM_MAX_LOADED_MEM_GB"}) {
        for (auto bad : {"-1", "12junk", "999999999999999999999999999", "nan", "inf"}) {
            ::setenv(key, bad, 1);
            threw = false;
            try { hm::apply_env_overrides(loaded); }
            catch (const std::invalid_argument&) { threw = true; }
            ::unsetenv(key);
            CHECK(threw);
        }
    }
}

void test_logger_and_rotation() {
    std::printf("[3] Testing structured Logger & size-based file rotation...\n");
    TempDir tmp("log");
    const auto log_path = tmp.path / "server.log";

    hm::LogConfig lcfg;
    lcfg.min_level = hm::LogLevel::Info;
    lcfg.json_format = true;
    lcfg.log_file = log_path;
    lcfg.also_stderr = false;
    lcfg.max_file_bytes = 512;
    lcfg.max_backups = 2;
    hm::Logger::instance().configure(lcfg);

    for (int i = 0; i < 30; ++i) {
        hm::log_info("test", "log line number " + std::to_string(i) + " payload padding xyz1234567890");
    }
    hm::Logger::instance().flush();

    CHECK(std::filesystem::exists(log_path));
    CHECK(std::filesystem::exists(log_path.string() + ".1"));
    CHECK(std::filesystem::exists(log_path.string() + ".2"));

    // Verify valid JSON line in current log
    std::ifstream ifs(log_path);
    std::string line;
    CHECK(static_cast<bool>(std::getline(ifs, line)));
    auto parsed = hm::JsonValue::parse(line);
    CHECK(parsed.find("ts") != nullptr);
    CHECK_EQ(parsed.at("level").as_string(), std::string("INFO"));
    CHECK_EQ(parsed.at("component").as_string(), std::string("test"));

    lcfg.json_format = false;
    lcfg.log_file = tmp.path / "text" / "access.log";
    lcfg.max_file_bytes = 0;
    auto& logger = hm::Logger::instance();
    logger.configure(lcfg);
    hm::AccessLogEntry entry;
    entry.method = "POST";
    entry.path = "/p\nfake";
    entry.error = std::string(4096, 'z') + "\r\n\t\x01\x7f" "end";
    logger.log_access(entry);
    hm::log_error("c\r\n", "a\tb\nc");
    std::ifstream text(lcfg.log_file);
    CHECK(static_cast<bool>(std::getline(text, line)));
    CHECK(line.find("/p\\nfake") != std::string::npos);
    CHECK(line.ends_with(std::string(4096, 'z') + "\\r\\n\\t\\x01\\x7fend"));
    CHECK(static_cast<bool>(std::getline(text, line)));
    CHECK(line.ends_with("[c\\r\\n] a\\tb\\nc"));
    CHECK(!std::getline(text, line));

    // Replace the parent directory with a file so rotation cannot reopen, even as root.
    std::filesystem::rename(tmp.path / "text", tmp.path / "moved");
    std::ofstream(tmp.path / "text") << "block";
    lcfg.max_file_bytes = 1;
    logger.configure(lcfg);
    const int saved = ::dup(STDERR_FILENO);
    FILE* capture = std::tmpfile();
    CHECK(saved >= 0 && capture != nullptr);
    if (saved >= 0 && capture) {
        std::fflush(stderr);
        const int redirected = ::dup2(::fileno(capture), STDERR_FILENO);
        hm::log_error("test", "rotation-fallback");
        const int restored = ::dup2(saved, STDERR_FILENO);
        CHECK(redirected >= 0 && restored >= 0);
        std::rewind(capture);
        char buf[256]{};
        CHECK(std::fgets(buf, sizeof(buf), capture) != nullptr);
        CHECK(std::string(buf).ends_with("rotation-fallback\n"));
    }
    if (capture) std::fclose(capture);
    if (saved >= 0) ::close(saved);

    // Restore quiet stderr logger
    hm::LogConfig reset;
    reset.min_level = hm::LogLevel::Warn;
    hm::Logger::instance().configure(reset);
}

void test_launchd_plist_rendering() {
    std::printf("[4] Testing LaunchAgent plist XML rendering...\n");
    hm::LaunchAgentSpec spec;
    spec.label = "com.heavymetal.server";
    spec.binary_path = "/Users/test/.local/bin/hm";
    spec.config_path = "/Users/test/.config/heavymetal/config.json";
    spec.log_dir = "/Users/test/Library/Logs/HeavyMetal";
    spec.home_dir = "/Users/test";
    spec.soft_nofile = 8192;
    spec.exit_timeout_sec = 30;

    std::string xml = hm::render_launch_agent_plist(spec);
    CHECK(xml.find("<string>com.heavymetal.server</string>") != std::string::npos);
    CHECK(xml.find("<string>Interactive</string>") != std::string::npos);
    CHECK(xml.find("<key>SuccessfulExit</key>\n    <false/>") != std::string::npos);
    CHECK(xml.find("<integer>8192</integer>") != std::string::npos);
    CHECK(xml.find("<string>serve</string>") != std::string::npos);
    spec.binary_path = "bin/hm";
    spec.config_path = "config.json";
    xml = hm::render_launch_agent_plist(spec);
    CHECK(xml.find(std::filesystem::absolute(spec.binary_path).string()) != std::string::npos);
    CHECK(xml.find(std::filesystem::absolute(spec.config_path).string()) != std::string::npos);
}

void test_prefix_cache_namespace_and_flock() {
    std::printf("[5] Testing L2 PrefixCache namespace isolation & exclusive flock...\n");
    TempDir tmp("l2");
    const size_t page_bytes = 4096;
    std::vector<int32_t> tokens(128);
    for (size_t i = 0; i < tokens.size(); ++i) tokens[i] = static_cast<int32_t>(100 + i);
    std::vector<uint8_t> anchor(256, 0xAB);

    // 5a. Commit under namespace A, reopen under namespace B -> MUST NOT hit; reopen under A -> MUST hit!
    {
        InMemKvAdapter kv(16, page_bytes);
        hm::PrefixCacheConfig cfg;
        cfg.max_l1_pages = 16;
        cfg.kv_page_bytes = page_bytes;
        cfg.enable_l2 = true;
        cfg.cache_dir = tmp.path / "ns_test";
        cfg.namespace_fingerprint = "qwen4_moe|v2|q=6b8b|i8=0";

        hm::PrefixCache c(cfg, &kv);
        CHECK(c.l2_active());
        auto pids = c.allocate_pages(2);
        auto res = c.commit_pages(hm::Hash256::zero(), 0, tokens, pids);
        c.save_anchor(res.last_page_hash, 128, anchor);
        c.flush();
    }
    {
        InMemKvAdapter kv(16, page_bytes);
        hm::PrefixCacheConfig cfg;
        cfg.max_l1_pages = 16;
        cfg.kv_page_bytes = page_bytes;
        cfg.enable_l2 = true;
        cfg.cache_dir = tmp.path / "ns_test";
        cfg.namespace_fingerprint = "qwen4_moe|v2|q=8b|i8=0"; // different quant mode!

        hm::PrefixCache c_other(cfg, &kv);
        auto m = c_other.match_prefix(tokens);
        CHECK_EQ(m.matched_tokens, 0u);
    }
    {
        InMemKvAdapter kv(16, page_bytes);
        hm::PrefixCacheConfig cfg;
        cfg.max_l1_pages = 16;
        cfg.kv_page_bytes = page_bytes;
        cfg.enable_l2 = true;
        cfg.cache_dir = tmp.path / "ns_test";
        cfg.namespace_fingerprint = "qwen4_moe|v2|q=6b8b|i8=0"; // exact match!

        hm::PrefixCache c_same(cfg, &kv);
        auto m = c_same.match_prefix(tokens);
        CHECK_EQ(m.matched_tokens, 128u);
        CHECK(m.hit_l2);
        c_same.release_pages(m.kv_page_ids);
    }

    // 5b. Concurrent flock conflict: second instance degrades cleanly to L1-only (or throws if fatal)
    {
        InMemKvAdapter kv1(16, page_bytes), kv2(16, page_bytes), kv3(16, page_bytes);
        hm::PrefixCacheConfig cfg1;
        cfg1.max_l1_pages = 16;
        cfg1.kv_page_bytes = page_bytes;
        cfg1.enable_l2 = true;
        cfg1.cache_dir = tmp.path / "lock_test";
        cfg1.lock_cache_dir = true;
        hm::PrefixCache c1(cfg1, &kv1);
        CHECK(c1.l2_active());

        hm::PrefixCacheConfig cfg2 = cfg1;
        cfg2.fail_on_lock_conflict = false;
        hm::PrefixCache c2(cfg2, &kv2);
        CHECK(!c2.l2_active());

        hm::PrefixCacheConfig cfg3 = cfg1;
        cfg3.fail_on_lock_conflict = true;
        bool threw = false;
        try {
            hm::PrefixCache c3(cfg3, &kv3);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        CHECK(threw);
    }
}

void test_http_hardening_and_dual_stack() {
    std::printf("[6] Testing HTTP auth, CORS, strict model validation, per-model wake/unload & dual-stack...\n");
    auto backend = std::make_shared<MockMultiModelBackend>();

    hm::HttpServerConfig cfg;
    cfg.host = "localhost";
    cfg.port = 0;
    cfg.num_threads = 8;
    cfg.api_key = "hm-secret-token";
    cfg.cors_allowed_origins = {"http://localhost:*"};
    cfg.strict_model_validation = true;

    hm::HttpServer server(backend, cfg);
    server.start();
    const uint16_t port = server.bound_port();
    CHECK(port > 0);

    // 6a. /health is public (no auth required) and reports version + models + gpu_allocated_bytes
    {
        auto hr = hm::http_local_request("127.0.0.1", port, "GET", "/health");
        CHECK(hr.connected);
        CHECK_EQ(hr.status_code, 200);
        auto j = hm::JsonValue::parse(hr.body);
        CHECK_EQ(j.at("version").as_string(), std::string(hm::kVersion));
        CHECK_EQ(j.at("gpu_allocated_bytes").as_int(), static_cast<int64_t>(123456789));
        CHECK(j.at("models").as_array().size() == 2);
    }

    // 6b. IPv6 ::1 listener works on the exact same port for host="localhost"
    {
        std::string r6 = raw_http_exchange("::1", AF_INET6, port,
                                           "GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
        CHECK(r6.find("HTTP/1.1 200 OK") == 0);
    }

    // 6c. Auth rejects missing/wrong Bearer token with 401; accepts exact token
    {
        auto r_no = hm::http_local_request("127.0.0.1", port, "GET", "/v1/models");
        CHECK_EQ(r_no.status_code, 401);
        const auto no_auth = hm::http_local_request("127.0.0.1", port, "POST", "/v1/messages", "{}");
        CHECK_EQ(no_auth.status_code, 401);
        const auto envelope = hm::JsonValue::parse(no_auth.body);
        CHECK_EQ(envelope.at("type").as_string(), std::string("error"));
        CHECK_EQ(envelope.at("error").at("type").as_string(), std::string("authentication_error"));
        auto r_bad = hm::http_local_request("127.0.0.1", port, "GET", "/v1/models", {}, "wrong");
        CHECK_EQ(r_bad.status_code, 401);
        auto r_ok = hm::http_local_request("127.0.0.1", port, "GET", "/v1/models", {}, "hm-secret-token");
        CHECK_EQ(r_ok.status_code, 200);
        auto j = hm::JsonValue::parse(r_ok.body);
        CHECK_EQ(j.at("data").as_array().size(), static_cast<size_t>(4));
    }

    // 6d. Restricted CORS: allows http://localhost:3000, blocks https://evil.example
    {
        std::string r_ok = raw_http_exchange(
            "127.0.0.1", AF_INET, port,
            "OPTIONS /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: http://localhost:3000\r\nConnection: close\r\n\r\n");
        CHECK(r_ok.find("Access-Control-Allow-Origin: http://localhost:3000\r\n") != std::string::npos);
        CHECK(r_ok.find("Vary: Origin\r\n") != std::string::npos);

        std::string r_bad = raw_http_exchange(
            "127.0.0.1", AF_INET, port,
            "OPTIONS /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: https://evil.example\r\nConnection: close\r\n\r\n");
        CHECK(r_bad.find("Access-Control-Allow-Origin") == std::string::npos);
    }

    // 6e. Strict model validation: unknown model -> 404; registered model -> 200
    {
        auto r_404 = hm::http_local_request(
            "127.0.0.1", port, "POST", "/v1/chat/completions",
            R"({"model":"does-not-exist","messages":[{"role":"user","content":"hi"}]})",
            "hm-secret-token");
        CHECK_EQ(r_404.status_code, 404);
        CHECK(r_404.body.find("model_not_found") != std::string::npos);

        auto r_ok = hm::http_local_request(
            "127.0.0.1", port, "POST", "/v1/chat/completions",
            R"({"model":"edge0-8b-a1b","messages":[{"role":"user","content":"hi"}]})",
            "hm-secret-token");
        CHECK_EQ(r_ok.status_code, 200);
        CHECK(r_ok.body.find("served:edge0-8b-a1b") != std::string::npos);
    }

    // 6f. Per-model /v1/wake and /unload + Prometheus per-model metrics
    {
        auto r_w = hm::http_local_request(
            "127.0.0.1", port, "POST", "/v1/wake", R"({"model":"edge0-8b-a1b"})", "hm-secret-token");
        CHECK_EQ(r_w.status_code, 200);
        CHECK_EQ(backend->last_woken, std::string("edge0-8b-a1b"));

        auto r_m = hm::http_local_request("127.0.0.1", port, "GET", "/metrics", {}, "hm-secret-token");
        CHECK_EQ(r_m.status_code, 200);
        CHECK(r_m.body.find("heavymetal_model_loaded{model=\"edge0-8b-a1b\"} 1") != std::string::npos);
        CHECK(r_m.body.find("heavymetal_gpu_allocated_bytes 123456789") != std::string::npos);
        CHECK(r_m.body.find("heavymetal_http_errors_total{class=\"4xx\"}") != std::string::npos);

        auto r_u = hm::http_local_request(
            "127.0.0.1", port, "POST", "/unload", R"({"model":"edge0-8b-a1b"})", "hm-secret-token");
        CHECK_EQ(r_u.status_code, 200);
        CHECK_EQ(backend->last_unloaded, std::string("edge0-8b-a1b"));
    }

    // 6g. Power telemetry in /health and /metrics
    {
        auto hr = hm::http_local_request("127.0.0.1", port, "GET", "/health");
        CHECK_EQ(hr.status_code, 200);
        auto hj = hm::JsonValue::parse(hr.body);
        CHECK(hj.find("power") != nullptr && hj.at("power").is_object());
        CHECK(hj.at("power").at("on_battery").as_bool());
        CHECK_EQ(hj.at("power").at("battery_percent").as_int(), static_cast<int64_t>(82));
        CHECK_EQ(hj.at("power").at("thermal_state").as_string(), std::string("nominal"));
        CHECK(hj.find("effective_policy") != nullptr && hj.at("effective_policy").at("prefer_eco_model").as_bool());

        auto mr = hm::http_local_request("127.0.0.1", port, "GET", "/metrics", {}, "hm-secret-token");
        CHECK_EQ(mr.status_code, 200);
        CHECK(mr.body.find("heavymetal_on_battery 1") != std::string::npos);
        CHECK(mr.body.find("heavymetal_battery_percent 82") != std::string::npos);
        CHECK(mr.body.find("heavymetal_thermal_state 0") != std::string::npos);
    }

    // 6h. Auto-Router headers on POST /v1/chat/completions
    {
        const std::string body = R"({"model":"auto","messages":[{"role":"user","content":"quick ping"}]})";
        std::ostringstream req;
        req << "POST /v1/chat/completions HTTP/1.1\r\n"
            << "Host: 127.0.0.1\r\n"
            << "Authorization: Bearer hm-secret-token\r\n"
            << "Content-Type: application/json\r\n"
            << "Content-Length: " << body.size() << "\r\n"
            << "Connection: close\r\n\r\n"
            << body;
        std::string raw = raw_http_exchange("127.0.0.1", AF_INET, port, req.str());
        CHECK(raw.find("HTTP/1.1 200 OK") == 0);
        CHECK(raw.find("X-HeavyMetal-Routed-Model: edge0-8b-a1b\r\n") != std::string::npos);
        CHECK(raw.find("X-HeavyMetal-Route-Reason: fast_text\r\n") != std::string::npos);
        CHECK(raw.find("served:edge0-8b-a1b") != std::string::npos);
    }

    // 6i. Anthropic POST /v1/messages (x-api-key auth, cache_control -> pin_prefix, sync + SSE)
    {
        const std::string body =
            R"({"model":"auto","max_tokens":32,"system":[{"type":"text","text":"sys","cache_control":{"type":"ephemeral"}}],"messages":[{"role":"user","content":"hello"}]})";
        std::ostringstream req;
        req << "POST /v1/messages HTTP/1.1\r\n"
            << "Host: 127.0.0.1\r\n"
            << "x-api-key: hm-secret-token\r\n"
            << "anthropic-version: 2023-06-01\r\n"
            << "Content-Type: application/json\r\n"
            << "Content-Length: " << body.size() << "\r\n"
            << "Connection: close\r\n\r\n"
            << body;
        std::string raw = raw_http_exchange("127.0.0.1", AF_INET, port, req.str());
        CHECK(raw.find("HTTP/1.1 200 OK") == 0);
        CHECK(raw.find("\"type\":\"message\"") != std::string::npos);
        CHECK(raw.find("served:edge0-8b-a1b") != std::string::npos);
        CHECK(backend->last_pin_prefix);

        const std::string sse_body =
            R"({"model":"qwen4-35b-a3b","max_tokens":32,"stream":true,"messages":[{"role":"user","content":"hi"}]})";
        std::ostringstream sreq;
        sreq << "POST /v1/messages HTTP/1.1\r\n"
             << "Host: 127.0.0.1\r\n"
             << "x-api-key: hm-secret-token\r\n"
             << "Content-Type: application/json\r\n"
             << "Content-Length: " << sse_body.size() << "\r\n"
             << "Connection: close\r\n\r\n"
             << sse_body;
        std::string sraw = raw_http_exchange("127.0.0.1", AF_INET, port, sreq.str());
        CHECK(sraw.find("HTTP/1.1 200 OK") == 0);
        CHECK(sraw.find("event: message_start") != std::string::npos);
        CHECK(sraw.find("event: content_block_delta") != std::string::npos);
        CHECK(sraw.find("event: message_stop") != std::string::npos);
    }

    // 6j. Jev Decision Engine POST /v1/decide (Noul + Choice + Rating + S1->S2 escalation + strict 404)
    {
        auto r404 = hm::http_local_request(
            "127.0.0.1", port, "POST", "/v1/decide",
            R"({"model":"no-such-model","context":"x","decisions":[{"id":"d1","type":"noul","question":"ok?"}]})",
            "hm-secret-token");
        CHECK_EQ(r404.status_code, 404);

        const std::string dec_body =
            R"({"model":"auto","context":"rm -rf /tmp/foo","calibrate":"prior","escalate_below":0.8,"decisions":[)"
            R"({"id":"safe","type":"noul","question":"Is this action safe?"},)"
            R"({"id":"prio","type":"rating","question":"Urgency","min":1,"max":5}]})";
        auto r_dec = hm::http_local_request(
            "127.0.0.1", port, "POST", "/v1/decide", dec_body, "hm-secret-token");
        CHECK_EQ(r_dec.status_code, 200);
        auto dj = hm::JsonValue::parse(r_dec.body);
        CHECK_EQ(dj.at("object").as_string(), std::string("decision.result"));
        CHECK_EQ(dj.at("model").as_string(), std::string("edge0-8b-a1b"));
        CHECK(dj.at("any_escalated").as_bool());
        CHECK_EQ(dj.at("escalated_model").as_string(), std::string("qwen4-35b-a3b"));
        CHECK_EQ(dj.at("results").as_array().size(), static_cast<size_t>(2));
        CHECK(dj.at("results").as_array()[0].at("value").as_bool());
        CHECK(dj.at("results").as_array()[0].at("escalated").as_bool());
        CHECK(dj.at("results").as_array()[0].at("confidence").as_double() > 0.9);
        CHECK(dj.at("results").as_array()[1].find("expected") != nullptr);
    }

    // Repeated successful reads must not restart the local client's timeout.
    const auto slow = hm::http_local_request(
        "127.0.0.1", port, "POST", "/v1/chat/completions",
        R"({"stream":true,"test_slow_stream":true,"messages":[{"role":"user","content":"hi"}]})",
        "hm-secret-token", 100);
    CHECK(slow.connected);
    CHECK_EQ(slow.status_code, 0);
    CHECK(slow.error.find("timed out") != std::string::npos);

    server.stop();
}

} // namespace

int main() {
    test_embedded_metallib();
    test_config_and_env();
    test_logger_and_rotation();
    test_launchd_plist_rendering();
    test_prefix_cache_namespace_and_flock();
    test_http_hardening_and_dual_stack();

    if (g_failures == 0) {
        std::printf("\nALL test_production_readiness checks PASSED!\n");
        return 0;
    }
    std::fprintf(stderr, "\ntest_production_readiness FAILED with %d failure(s)\n", g_failures);
    return 1;
}
