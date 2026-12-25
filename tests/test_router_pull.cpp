#include "hm/auto_router.hpp"
#include "hm/blake3.hpp"
#include "hm/config.hpp"
#include "hm/hmq_format.hpp"
#include "hm/json.hpp"
#include "hm/model_pull.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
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
               ("hm_router_pull_test_" + tag + "_" + std::to_string(static_cast<long>(::getpid())));
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
        std::filesystem::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

struct EnvOverrideGuard {
    std::string key;
    bool had_prev = false;
    std::string prev_val;

    EnvOverrideGuard(std::string k, const std::string& val) : key(std::move(k)) {
        if (const char* old = std::getenv(key.c_str())) {
            had_prev = true;
            prev_val = old;
        }
        ::setenv(key.c_str(), val.c_str(), 1);
    }
    ~EnvOverrideGuard() {
        if (had_prev) {
            ::setenv(key.c_str(), prev_val.c_str(), 1);
        } else {
            ::unsetenv(key.c_str());
        }
    }
};

void write_bytes_file(const std::filesystem::path& p, const std::vector<uint8_t>& data) {
    if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path());
    std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
    CHECK(ofs.good());
    if (!data.empty()) {
        ofs.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
    }
    ofs.flush();
    CHECK(ofs.good());
}

void write_text_file(const std::filesystem::path& p, const std::string& text) {
    if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path());
    std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
    CHECK(ofs.good());
    ofs << text;
    ofs.flush();
    CHECK(ofs.good());
}

std::string read_file_bytes_as_string(const std::filesystem::path& p) {
    std::ifstream ifs(p, std::ios::binary);
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

hm::ChatCompletionRequest make_text_request(
    const std::string& prompt,
    std::optional<std::string> reasoning_effort = std::nullopt,
    bool force_empty_think = false
) {
    hm::ChatCompletionRequest req;
    req.model = "auto";
    hm::JsonValue msg = hm::JsonValue::object();
    msg.set("role", hm::JsonValue("user"));
    msg.set("content", hm::JsonValue(prompt));
    req.messages.push_back(std::move(msg));
    req.reasoning_effort = reasoning_effort;
    req.force_empty_think = force_empty_think;
    return req;
}

std::vector<hm::AutoRouterModelInfo> make_standard_fleet(
    bool qwen_loaded = false,
    bool edge_loaded = false,
    bool lite_loaded = false
) {
    return {
        hm::AutoRouterModelInfo{
            "qwen4-35b-a3b",
            "qwen4_moe",
            false,
            true,
            1048576u,
            qwen_loaded,
            0u,
            26ULL * 1024 * 1024 * 1024
        },
        hm::AutoRouterModelInfo{
            "qwen4-35b-a3b-lite",
            "qwen4_moe",
            true,
            true,
            1048576u,
            lite_loaded,
            0u,
            20ULL * 1024 * 1024 * 1024
        },
        hm::AutoRouterModelInfo{
            "edge0-8b-a1b",
            "bailing_moe_v3",
            false,
            false,
            131072u,
            edge_loaded,
            0u,
            5ULL * 1024 * 1024 * 1024
        },
    };
}

// Create a minimal valid HMQ v2 directory (with 16 KiB aligned files and manifest.json).
void create_synthetic_hmq_v2_dir(
    const std::filesystem::path& dir,
    bool with_checksums = true,
    const std::string& custom_key_val = ""
) {
    std::filesystem::create_directories(dir);
    std::vector<uint8_t> base_bytes(hm::kPageSize, 0xA5);
    std::vector<uint8_t> delta_bytes(hm::kPageSize, 0x5A);
    std::vector<uint8_t> ple_bytes(hm::kPageSize, 0x3C);

    hm::HmqFileHeader bhdr{};
    std::memcpy(bhdr.magic, hm::kHmqMagicV2, sizeof(bhdr.magic));
    bhdr.version = hm::kHmqFormatVersionV2;
    bhdr.group_size = hm::kGroupSize;
    bhdr.quant_mode = static_cast<uint32_t>(hm::QuantMode::Affine6b8b);
    bhdr.tensor_align = static_cast<uint32_t>(hm::kTensorAlign);
    bhdr.tensor_count = 0;
    bhdr.payload_bytes = base_bytes.size();
    std::memcpy(base_bytes.data(), &bhdr, sizeof(bhdr));

    hm::HmqFileHeader dhdr = bhdr;
    dhdr.payload_bytes = delta_bytes.size();
    std::memcpy(delta_bytes.data(), &dhdr, sizeof(dhdr));

    write_bytes_file(dir / "weights_base.hmq", base_bytes);
    write_bytes_file(dir / "weights_delta.hmq", delta_bytes);
    write_bytes_file(dir / "ple.bin", ple_bytes);
    write_text_file(dir / "config.json", R"({"model_type":"qwen4_moe"})");
    write_text_file(dir / "tokenizer_config.json", R"({"tokenizer_class":"Qwen4Tokenizer"})");

    hm::HmqManifest m;
    m.format_version = hm::kHmqFormatVersionV2;
    m.model_type = "qwen4_moe";
    m.quant_mode = hm::QuantMode::Affine6b8b;
    m.group_size = hm::kGroupSize;
    m.weights_file_bytes = base_bytes.size();
    m.delta_file_bytes = delta_bytes.size();
    m.ple_file_bytes = ple_bytes.size();
    m.save_to_file(dir / "manifest.json");

    if (!custom_key_val.empty()) {
        hm::JsonValue root = hm::JsonValue::parse(read_file_bytes_as_string(dir / "manifest.json"));
        root.set("custom_note", hm::JsonValue(custom_key_val));
        write_text_file(dir / "manifest.json", root.dump(2) + "\n");
    }
    if (with_checksums) {
        hm::add_checksums_to_manifest(dir);
    }
}

// Create a minimal valid 0-layer MLX-4b BailingMoeV3 safetensors checkpoint
// that `convert_checkpoint()` converts into a real HMQ v1 checkpoint in milliseconds.
void create_synthetic_bailing_mlx4_dir(const std::filesystem::path& dir) {
    std::filesystem::create_directories(dir);
    // hidden_size = 64 (1 affine4 group of 64), vocab_size = 4, num_hidden_layers = 0
    write_text_file(dir / "config.json", R"({
  "architectures": ["BailingMoeV3ForCausalLM"],
  "model_type": "bailing_moe_v3",
  "num_hidden_layers": 0,
  "hidden_size": 64,
  "vocab_size": 4
})");
    write_text_file(dir / "tokenizer.json", R"({"version":"1.0"})");
    write_text_file(dir / "tokenizer_config.json", R"({"model_max_length":131072})");

    // Tensor payload layout:
    //   model.word_embeddings.weight : U32  [4, 8] -> 128 B
    //   model.word_embeddings.scales : BF16 [4, 1] -> 8 B
    //   model.word_embeddings.biases : BF16 [4, 1] -> 8 B
    //   model.norm.weight            : BF16 [64]   -> 128 B
    //   lm_head.weight               : U32  [4, 8] -> 128 B
    //   lm_head.scales               : BF16 [4, 1] -> 8 B
    //   lm_head.biases               : BF16 [4, 1] -> 8 B
    struct TensorSpec {
        const char* name;
        const char* dtype;
        std::vector<int64_t> shape;
        size_t nbytes;
    };
    const std::vector<TensorSpec> specs = {
        {"model.word_embeddings.weight", "U32", {4, 8}, 128},
        {"model.word_embeddings.scales", "BF16", {4, 1}, 8},
        {"model.word_embeddings.biases", "BF16", {4, 1}, 8},
        {"model.norm.weight", "BF16", {64}, 128},
        {"lm_head.weight", "U32", {4, 8}, 128},
        {"lm_head.scales", "BF16", {4, 1}, 8},
        {"lm_head.biases", "BF16", {4, 1}, 8},
    };

    hm::JsonValue hdr = hm::JsonValue::object();
    size_t offset = 0;
    for (const auto& s : specs) {
        hm::JsonValue to = hm::JsonValue::object();
        to.set("dtype", hm::JsonValue(s.dtype));
        hm::JsonValue sh = hm::JsonValue::array();
        for (int64_t d : s.shape) sh.push_back(hm::JsonValue(d));
        to.set("shape", std::move(sh));
        hm::JsonValue offs = hm::JsonValue::array();
        offs.push_back(hm::JsonValue(static_cast<int64_t>(offset)));
        offs.push_back(hm::JsonValue(static_cast<int64_t>(offset + s.nbytes)));
        to.set("data_offsets", std::move(offs));
        hdr.set(s.name, std::move(to));
        offset += s.nbytes;
    }

    const std::string hdr_json = hdr.dump(0);
    const uint64_t hdr_len = hdr_json.size();
    std::vector<uint8_t> st_bytes(8 + hdr_len + offset, 0);
    std::memcpy(st_bytes.data(), &hdr_len, 8);
    std::memcpy(st_bytes.data() + 8, hdr_json.data(), hdr_len);
    for (size_t i = 0; i < offset; ++i) {
        st_bytes[8 + hdr_len + i] = static_cast<uint8_t>((i * 31u + 7u) & 0xFFu);
    }
    write_bytes_file(dir / "model.safetensors", st_bytes);
}

// Lightweight ephemeral localhost HTTP/1.1 server mimicking Hugging Face Hub API
// for testing real `posix_spawn("/usr/bin/curl", ...)` downloads end-to-end.
class MockHfServer {
public:
    MockHfServer() = default;
    ~MockHfServer() { stop(); }

    void add_route(const std::string& path, std::string body, std::string content_type = "application/octet-stream") {
        std::lock_guard<std::mutex> lk(mu_);
        routes_[path] = {std::move(body), std::move(content_type)};
    }

    uint16_t start() {
        listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
        CHECK(listen_fd_ >= 0);
        int one = 1;
        ::setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        addr.sin_port = 0;
        CHECK(::bind(listen_fd_, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) == 0);
        CHECK(::listen(listen_fd_, 32) == 0);

        socklen_t len = sizeof(addr);
        CHECK(::getsockname(listen_fd_, reinterpret_cast<sockaddr*>(&addr), &len) == 0);
        port_ = ntohs(addr.sin_port);

        running_.store(true, std::memory_order_release);
        thread_ = std::thread([this]() { serve_loop(); });
        return port_;
    }

    void stop() {
        if (!running_.exchange(false, std::memory_order_acq_rel)) return;
        if (listen_fd_ >= 0) {
            ::shutdown(listen_fd_, SHUT_RDWR);
            ::close(listen_fd_);
            listen_fd_ = -1;
        }
        if (thread_.joinable()) thread_.join();
    }

    std::vector<std::string> requested_paths() const {
        std::lock_guard<std::mutex> lk(mu_);
        return requested_paths_;
    }

    std::vector<std::string> auth_headers() const {
        std::lock_guard<std::mutex> lk(mu_);
        return auth_headers_;
    }

    void clear_logs() {
        std::lock_guard<std::mutex> lk(mu_);
        requested_paths_.clear();
        auth_headers_.clear();
    }

private:
    struct Route {
        std::string body;
        std::string content_type;
    };

    void serve_loop() {
        while (running_.load(std::memory_order_acquire)) {
            pollfd pfd{};
            pfd.fd = listen_fd_;
            pfd.events = POLLIN;
            int rc = ::poll(&pfd, 1, 50);
            if (rc <= 0) continue;

            sockaddr_in peer{};
            socklen_t plen = sizeof(peer);
            int cfd = ::accept(listen_fd_, reinterpret_cast<sockaddr*>(&peer), &plen);
            if (cfd < 0) continue;
            handle_client(cfd);
            ::close(cfd);
        }
    }

    void handle_client(int cfd) {
        std::string req;
        char buf[4096];
        while (req.find("\r\n\r\n") == std::string::npos) {
            ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
            if (n <= 0) break;
            req.append(buf, static_cast<size_t>(n));
            if (req.size() > 65536) break;
        }

        const size_t line_end = req.find("\r\n");
        if (line_end == std::string::npos) return;
        const std::string req_line = req.substr(0, line_end);
        const size_t sp1 = req_line.find(' ');
        const size_t sp2 = (sp1 != std::string::npos) ? req_line.find(' ', sp1 + 1) : std::string::npos;
        if (sp1 == std::string::npos || sp2 == std::string::npos) return;
        const std::string target = req_line.substr(sp1 + 1, sp2 - sp1 - 1);

        // Extract Authorization header if present (case-insensitive header name).
        std::string auth_val;
        {
            std::istringstream iss(req.substr(line_end + 2));
            std::string hline;
            while (std::getline(iss, hline)) {
                if (!hline.empty() && hline.back() == '\r') hline.pop_back();
                if (hline.empty()) break;
                const size_t colon = hline.find(':');
                if (colon == std::string::npos) continue;
                std::string k = hline.substr(0, colon);
                for (char& c : k) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
                if (k == "authorization") {
                    auth_val = hline.substr(colon + 1);
                    while (!auth_val.empty() && auth_val.front() == ' ') auth_val.erase(auth_val.begin());
                }
            }
        }

        Route found;
        bool has_route = false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            requested_paths_.push_back(target);
            if (!auth_val.empty()) auth_headers_.push_back(auth_val);
            auto it = routes_.find(target);
            if (it != routes_.end()) {
                found = it->second;
                has_route = true;
            }
        }

        std::ostringstream resp;
        if (has_route) {
            resp << "HTTP/1.1 200 OK\r\n"
                 << "Content-Type: " << found.content_type << "\r\n"
                 << "Content-Length: " << found.body.size() << "\r\n"
                 << "Connection: close\r\n\r\n"
                 << found.body;
        } else {
            const std::string body = R"({"error":"not found"})";
            resp << "HTTP/1.1 404 Not Found\r\n"
                 << "Content-Type: application/json\r\n"
                 << "Content-Length: " << body.size() << "\r\n"
                 << "Connection: close\r\n\r\n"
                 << body;
        }
        const std::string wire = resp.str();
        size_t sent = 0;
        while (sent < wire.size()) {
            ssize_t n = ::send(cfd, wire.data() + sent, wire.size() - sent, 0);
            if (n <= 0) break;
            sent += static_cast<size_t>(n);
        }
    }

    int listen_fd_ = -1;
    uint16_t port_ = 0;
    std::atomic<bool> running_{false};
    std::thread thread_;
    mutable std::mutex mu_;
    std::map<std::string, Route> routes_;
    std::vector<std::string> requested_paths_;
    std::vector<std::string> auth_headers_;
};

// ============================================================================
// Test 1: Auto-Router Signal Extraction
// ============================================================================
void test_router_signal_extraction() {
    std::printf("[1] Testing Auto-Router signal extraction...\n");

    CHECK(hm::is_auto_model_name("auto"));
    CHECK(hm::is_auto_model_name("AUTO"));
    CHECK(hm::is_auto_model_name("heavymetal/auto"));
    CHECK(!hm::is_auto_model_name("qwen4-35b-a3b"));
    CHECK(!hm::is_auto_model_name(""));

    // Smoke test cached macOS battery detector (never throws / crashes).
    (void)hm::detect_macos_on_battery();

    // Plain short prompt
    {
        auto req = make_text_request("What is the capital of Poland?");
        auto sig = hm::extract_router_signals(req, /*on_battery=*/false, /*prefer_eco=*/false);
        CHECK(!sig.has_images);
        CHECK(!sig.has_tools);
        CHECK_EQ(sig.tool_count, static_cast<size_t>(0));
        CHECK_EQ(sig.total_chars, std::string("What is the capital of Poland?").size());
        CHECK(sig.estimated_prompt_tokens > 0 && sig.estimated_prompt_tokens < 100);
        CHECK(!sig.has_code);
        CHECK_EQ(sig.reasoning_effort, std::string("high"));
        CHECK(!sig.force_empty_think);
    }

    // Multimodal image_url with large base64 payload (must NOT inflate total_chars!)
    {
        hm::ChatCompletionRequest req;
        hm::JsonValue msg = hm::JsonValue::object();
        msg.set("role", hm::JsonValue("user"));
        hm::JsonValue parts = hm::JsonValue::array();

        hm::JsonValue txt = hm::JsonValue::object();
        txt.set("type", hm::JsonValue("text"));
        txt.set("text", hm::JsonValue("Describe this image."));
        parts.push_back(std::move(txt));

        hm::JsonValue img = hm::JsonValue::object();
        img.set("type", hm::JsonValue("image_url"));
        hm::JsonValue iu = hm::JsonValue::object();
        iu.set("url", hm::JsonValue("data:image/png;base64," + std::string(200000, 'A')));
        img.set("image_url", std::move(iu));
        parts.push_back(std::move(img));

        msg.set("content", std::move(parts));
        req.messages.push_back(std::move(msg));

        auto sig = hm::extract_router_signals(req);
        CHECK(sig.has_images);
        CHECK_EQ(sig.total_chars, std::string("Describe this image.").size());
        CHECK(sig.estimated_prompt_tokens >= 256 && sig.estimated_prompt_tokens < 500);
    }

    // "type": "image" block detection
    {
        hm::ChatCompletionRequest req;
        hm::JsonValue msg = hm::JsonValue::object();
        msg.set("role", hm::JsonValue("user"));
        hm::JsonValue parts = hm::JsonValue::array();
        hm::JsonValue img = hm::JsonValue::object();
        img.set("type", hm::JsonValue("image"));
        img.set("image", hm::JsonValue("/tmp/sample.png"));
        parts.push_back(std::move(img));
        msg.set("content", std::move(parts));
        req.messages.push_back(std::move(msg));

        auto sig = hm::extract_router_signals(req);
        CHECK(sig.has_images);
    }

    // Code block detection vs normal prose
    {
        auto code_req = make_text_request("Fix this bug:\n```cpp\nint add(int a, int b) { return a + b; }\n```");
        auto code_sig = hm::extract_router_signals(code_req);
        CHECK(code_sig.has_code);

        auto py_req = make_text_request("Optimize def parse_rows(items): in my script");
        CHECK(hm::extract_router_signals(py_req).has_code);

        auto prose_req = make_text_request("Explain what a mathematical function is in plain English.");
        CHECK(!hm::extract_router_signals(prose_req).has_code);
    }

    // Tools + reasoning controls + max_thinking_tokens=0 + raw_body.prefer_eco
    {
        auto req = make_text_request("Call weather API");
        hm::JsonValue tool = hm::JsonValue::object();
        tool.set("type", hm::JsonValue("function"));
        hm::JsonValue fn = hm::JsonValue::object();
        fn.set("name", hm::JsonValue("get_weather"));
        tool.set("function", std::move(fn));
        req.tools.push_back(tool);
        req.tools.push_back(tool);
        req.enable_thinking = false;
        req.max_thinking_tokens = 0u;
        req.raw_body = hm::JsonValue::object();
        req.raw_body.set("prefer_eco", hm::JsonValue(true));

        auto sig = hm::extract_router_signals(req, /*on_battery=*/true, /*prefer_eco=*/false);
        CHECK(sig.has_tools);
        CHECK_EQ(sig.tool_count, static_cast<size_t>(2));
        CHECK_EQ(sig.reasoning_effort, std::string("off"));
        CHECK(sig.force_empty_think);
        CHECK(sig.on_battery);
        CHECK(sig.prefer_eco);
    }
}

// ============================================================================
// Test 2: Auto-Router Deterministic Rules (Rules 1-6)
// ============================================================================
void test_router_decision_rules() {
    std::printf("[2] Testing Auto-Router deterministic decision rules...\n");

    const auto fleet_cold = make_standard_fleet(false, false, false);
    const auto fleet_edge_warm = make_standard_fleet(false, true, false);
    const auto fleet_qwen_warm = make_standard_fleet(true, false, false);

    // Rule 1: Vision MUST pick vision-capable model (Full by default, Lite if prefer_eco)
    {
        hm::AutoRouterSignals sig;
        sig.has_images = true;
        sig.estimated_prompt_tokens = 300;
        sig.reasoning_effort = "off";

        auto d_full = hm::select_auto_model(sig, fleet_edge_warm);
        CHECK_EQ(d_full.model_id, std::string("qwen4-35b-a3b"));
        CHECK(d_full.reason.find("vision") != std::string::npos);

        sig.prefer_eco = true;
        auto d_eco = hm::select_auto_model(sig, fleet_edge_warm);
        CHECK_EQ(d_eco.model_id, std::string("qwen4-35b-a3b-lite"));
        CHECK(d_eco.reason.find("vision") != std::string::npos);
    }

    // Rule 2: Long context (> 32768 tokens) -> pick model with largest max_seq_len (Qwen4 1M)
    {
        hm::AutoRouterSignals sig;
        sig.estimated_prompt_tokens = 50000;
        sig.reasoning_effort = "low";

        auto d = hm::select_auto_model(sig, fleet_edge_warm);
        CHECK_EQ(d.model_id, std::string("qwen4-35b-a3b"));
        CHECK(d.reason.find("long_context") != std::string::npos);

        sig.prefer_eco = true;
        auto d_eco = hm::select_auto_model(sig, fleet_edge_warm);
        CHECK_EQ(d_eco.model_id, std::string("qwen4-35b-a3b-lite"));
    }

    // Rule 3: Deep reasoning (xhigh, or high with code/tools) -> Full (or Lite if prefer_eco on battery)
    {
        hm::AutoRouterSignals sig;
        sig.estimated_prompt_tokens = 120;
        sig.reasoning_effort = "xhigh";

        // Even if edge0 is warm, xhigh goes to Qwen4 Full
        auto d_xhigh = hm::select_auto_model(sig, fleet_edge_warm);
        CHECK_EQ(d_xhigh.model_id, std::string("qwen4-35b-a3b"));
        CHECK(d_xhigh.reason.find("deep_reasoning") != std::string::npos);

        // On battery + prefer_eco -> Lite
        sig.on_battery = true;
        sig.prefer_eco = true;
        auto d_xhigh_eco = hm::select_auto_model(sig, fleet_edge_warm);
        CHECK_EQ(d_xhigh_eco.model_id, std::string("qwen4-35b-a3b-lite"));
    }
    {
        hm::AutoRouterSignals sig;
        sig.estimated_prompt_tokens = 400;
        sig.reasoning_effort = "high";
        sig.has_code = true;

        auto d_code = hm::select_auto_model(sig, fleet_cold);
        CHECK_EQ(d_code.model_id, std::string("qwen4-35b-a3b"));

        sig.on_battery = true;
        sig.prefer_eco = true;
        auto d_code_eco = hm::select_auto_model(sig, fleet_cold);
        CHECK_EQ(d_code_eco.model_id, std::string("qwen4-35b-a3b-lite"));
    }
    {
        hm::AutoRouterSignals sig;
        sig.estimated_prompt_tokens = 350;
        sig.reasoning_effort = "high";
        sig.has_tools = true;
        sig.tool_count = 3;

        auto d_tools = hm::select_auto_model(sig, fleet_cold);
        CHECK_EQ(d_tools.model_id, std::string("qwen4-35b-a3b"));
    }

    // Rule 4: Short/fast/eco/non-thinking/simple prompts -> edge0, fallback to -lite, then default
    {
        // Simple short non-code prompt with default high effort
        auto req = make_text_request("Hello! Give me a haiku about mountains.");
        auto sig = hm::extract_router_signals(req);
        auto d = hm::select_auto_model(sig, fleet_cold);
        CHECK_EQ(d.model_id, std::string("edge0-8b-a1b"));

        // Short prompt with reasoning off (even with code)
        auto code_off = make_text_request("```py\nprint(1+1)\n```", std::string("off"));
        auto d_off = hm::select_auto_model(hm::extract_router_signals(code_off), fleet_cold);
        CHECK_EQ(d_off.model_id, std::string("edge0-8b-a1b"));

        // Short prompt with force_empty_think
        auto skip_think = make_text_request("```cpp\nstd::vector<int> v;\n```", std::string("high"), true);
        auto d_skip = hm::select_auto_model(hm::extract_router_signals(skip_think), fleet_cold);
        CHECK_EQ(d_skip.model_id, std::string("edge0-8b-a1b"));

        // Fallback chain when edge0 is NOT registered -> picks qwen4-35b-a3b-lite
        std::vector<hm::AutoRouterModelInfo> qwen_only_with_lite = {fleet_cold[0], fleet_cold[1]};
        auto d_lite_fb = hm::select_auto_model(sig, qwen_only_with_lite);
        CHECK_EQ(d_lite_fb.model_id, std::string("qwen4-35b-a3b-lite"));
    }

    // Rule 5: Warm-model affinity for medium non-vision, non-xhigh prompts
    {
        hm::AutoRouterSignals sig;
        sig.estimated_prompt_tokens = 4000;
        sig.reasoning_effort = "high";
        sig.has_code = false;
        sig.has_tools = false;

        // Edge0 is warm, Qwen4 is cold -> stay on warm Edge0 to avoid cold wake
        auto d_warm = hm::select_auto_model(sig, fleet_edge_warm);
        CHECK_EQ(d_warm.model_id, std::string("edge0-8b-a1b"));
        CHECK(d_warm.reason.find("warm_affinity") != std::string::npos);

        // Both cold -> Qwen4 Full handles medium high-effort prompt
        auto d_cold = hm::select_auto_model(sig, fleet_cold);
        CHECK_EQ(d_cold.model_id, std::string("qwen4-35b-a3b"));

        // Qwen4 already warm -> use Qwen4 Full directly
        auto d_qwarm = hm::select_auto_model(sig, fleet_qwen_warm);
        CHECK_EQ(d_qwarm.model_id, std::string("qwen4-35b-a3b"));

        // Determinism check
        auto d_warm2 = hm::select_auto_model(sig, fleet_edge_warm);
        CHECK_EQ(d_warm.model_id, d_warm2.model_id);
        CHECK_EQ(d_warm.reason, d_warm2.reason);
    }

    // Rule 6: Graceful fallback for single registered model & empty model list
    {
        std::vector<hm::AutoRouterModelInfo> only_edge = {fleet_cold[2]};
        hm::AutoRouterSignals vision_sig;
        vision_sig.has_images = true;
        auto d_one = hm::select_auto_model(vision_sig, only_edge);
        CHECK_EQ(d_one.model_id, std::string("edge0-8b-a1b"));

        std::vector<hm::AutoRouterModelInfo> none;
        auto d_empty = hm::select_auto_model(vision_sig, none);
        CHECK(d_empty.model_id.empty());
    }
}

// ============================================================================
// Test 3: Streaming BLAKE3 File Checksums & Manifest Verification
// ============================================================================
void test_blake3_and_manifest_checksums() {
    std::printf("[3] Testing streaming 4 MiB BLAKE3 checksums and manifest integrity...\n");
    TempDir tmp("b3");

    // Empty file matches official BLAKE3 test vector
    {
        const auto empty_f = tmp.path / "empty.bin";
        write_bytes_file(empty_f, {});
        CHECK_EQ(
            hm::compute_file_blake3_hex(empty_f),
            std::string("af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262")
        );
    }

    // Multi-chunk file (> 4 MiB: 5 MiB + 123 bytes) matches one-shot hm::blake3()
    {
        const size_t n = 5u * 1024u * 1024u + 123u;
        std::vector<uint8_t> data(n);
        for (size_t i = 0; i < n; ++i) {
            data[i] = static_cast<uint8_t>((i * 131u + 17u) & 0xFFu);
        }
        const auto big_f = tmp.path / "multi_chunk.bin";
        write_bytes_file(big_f, data);
        const std::string expected = hm::blake3(data.data(), data.size()).to_hex();
        const std::string actual = hm::compute_file_blake3_hex(big_f);
        CHECK_EQ(actual, expected);
    }

    // add_checksums_to_manifest preserves existing keys & verify_hmq_checksums validates all files
    const auto hmq_dir = tmp.path / "qwen4_v2";
    create_synthetic_hmq_v2_dir(hmq_dir, /*with_checksums=*/true, "preserve-this-key");
    {
        hm::JsonValue root = hm::JsonValue::parse(read_file_bytes_as_string(hmq_dir / "manifest.json"));
        CHECK(root.find("custom_note") != nullptr);
        CHECK_EQ(root.at("custom_note").as_string(), std::string("preserve-this-key"));
        CHECK(root.find("checksums") != nullptr);
        const auto& cs = root.at("checksums");
        CHECK(cs.find("weights_base.hmq") != nullptr);
        CHECK(cs.find("weights_delta.hmq") != nullptr);
        CHECK(cs.find("ple.bin") != nullptr);
        CHECK_EQ(cs.at("weights_base.hmq").at("bytes").as_int(), static_cast<int64_t>(hm::kPageSize));

        auto rep = hm::verify_hmq_checksums(hmq_dir);
        CHECK(rep.ok);
        CHECK_EQ(rep.verified_files, static_cast<size_t>(3));
        CHECK(rep.errors.empty());
    }

    // 1-bit corruption (same file size!) MUST be caught by BLAKE3 verification
    {
        std::string raw = read_file_bytes_as_string(hmq_dir / "weights_base.hmq");
        raw[1024] ^= 0x01;
        std::vector<uint8_t> corrupted(raw.begin(), raw.end());
        write_bytes_file(hmq_dir / "weights_base.hmq", corrupted);

        auto rep = hm::verify_hmq_checksums(hmq_dir);
        CHECK(!rep.ok);
        CHECK(!rep.errors.empty());
        CHECK(rep.errors[0].find("BLAKE3 mismatch") != std::string::npos);

        // Restore valid bit
        corrupted[1024] ^= 0x01;
        write_bytes_file(hmq_dir / "weights_base.hmq", corrupted);
        CHECK(hm::verify_hmq_checksums(hmq_dir).ok);
    }

    // Missing weights_delta.hmq fails standard verify, succeeds with allow_missing_delta=true
    {
        std::filesystem::remove(hmq_dir / "weights_delta.hmq");
        auto rep_strict = hm::verify_hmq_checksums(hmq_dir);
        CHECK(!rep_strict.ok);
        auto rep_lite = hm::verify_hmq_checksums(hmq_dir, /*allow_missing_delta=*/true);
        CHECK(rep_lite.ok);
        CHECK_EQ(rep_lite.verified_files, static_cast<size_t>(2));
    }

    // Fallback check when manifest.json has NO checksums section yet
    {
        const auto no_cs_dir = tmp.path / "qwen4_no_cs";
        create_synthetic_hmq_v2_dir(no_cs_dir, /*with_checksums=*/false);
        auto rep = hm::verify_hmq_checksums(no_cs_dir);
        CHECK(rep.ok);
        CHECK_EQ(rep.verified_files, static_cast<size_t>(3));
    }

    // Path traversal inside checksums must be rejected
    {
        const auto evil_dir = tmp.path / "evil_cs";
        create_synthetic_hmq_v2_dir(evil_dir, /*with_checksums=*/false);
        hm::JsonValue root = hm::JsonValue::parse(read_file_bytes_as_string(evil_dir / "manifest.json"));
        hm::JsonValue cs = hm::JsonValue::object();
        hm::JsonValue ent = hm::JsonValue::object();
        ent.set("blake3", hm::JsonValue(std::string(64, '0')));
        ent.set("bytes", hm::JsonValue(0));
        cs.set("../etc/passwd", std::move(ent));
        root.set("checksums", std::move(cs));
        write_text_file(evil_dir / "manifest.json", root.dump(2));

        auto rep = hm::verify_hmq_checksums(evil_dir);
        CHECK(!rep.ok);
        CHECK(!rep.errors.empty());
    }
}

// ============================================================================
// Test 4: Local Pull (HMQ v2 Full, HMQ v2 --lite-only, MLX-4b Convert) & Aliases
// ============================================================================
void test_local_pull_and_aliases() {
    std::printf("[4] Testing built-in aliases & local pull (HMQ v2, --lite-only, MLX-4b convert)...\n");

    // Built-in aliases
    {
        CHECK(!hm::builtin_model_aliases().empty());
        auto e = hm::resolve_builtin_alias("edge0");
        CHECK(e.has_value());
        CHECK_EQ(e->default_model_id, std::string("edge0-8b-a1b"));

        auto ql = hm::resolve_builtin_alias("QWEN4-LITE");
        CHECK(ql.has_value());
        CHECK(ql->default_lite_only);

        auto q3 = hm::resolve_builtin_alias("qwen4-3b");
        CHECK(q3.has_value());
        CHECK_EQ(q3->hf_repo, std::string("thepiratelab/Qwen4-35B-A3B-HMQ-3b"));
        CHECK_EQ(q3->default_model_id, std::string("qwen4-35b-a3b-3b"));
        CHECK(!q3->default_lite_only);

        auto q3_full = hm::resolve_builtin_alias("qwen4-35b-a3b-3b");
        CHECK(q3_full.has_value());
        CHECK_EQ(q3_full->hf_repo, std::string("thepiratelab/Qwen4-35B-A3B-HMQ-3b"));

        auto d2 = hm::resolve_builtin_alias("dory2");
        CHECK(d2.has_value());
        CHECK_EQ(d2->hf_repo, std::string("thepiratelab/Dory2.0-4B-HMQ"));
        CHECK_EQ(d2->default_model_id, std::string("dory2-4b"));
        CHECK(!d2->default_lite_only);

        auto d2_full = hm::resolve_builtin_alias("DORY2-4B");
        CHECK(d2_full.has_value());
        CHECK_EQ(d2_full->hf_repo, std::string("thepiratelab/Dory2.0-4B-HMQ"));

        auto d2_5b = hm::resolve_builtin_alias("dory2-5b6b");
        CHECK(d2_5b.has_value());
        CHECK_EQ(d2_5b->hf_repo, std::string("thepiratelab/Dory2.0-4B-HMQ"));

        CHECK(!hm::resolve_builtin_alias("nonexistent-alias").has_value());
    }

    TempDir tmp("local_pull");
    const auto models_dir = tmp.path / "models";
    const auto cfg_path = tmp.path / "config.json";

    // 4a. Local HMQ v2 full import
    const auto src_v2 = tmp.path / "src_qwen4_v2";
    create_synthetic_hmq_v2_dir(src_v2, /*with_checksums=*/true);
    {
        hm::PullOptions opts;
        opts.source = src_v2.string();
        opts.alias_id = "qwen4-35b-a3b";
        opts.models_dir = models_dir;
        opts.config_path = cfg_path;
        opts.lite_only = false;
        opts.verify_checksums = true;
        opts.register_in_config = true;

        auto res = hm::pull_model(opts);
        CHECK(res.ok);
        CHECK_EQ(res.model_id, std::string("qwen4-35b-a3b"));
        CHECK(std::filesystem::exists(res.installed_dir / "weights_base.hmq"));
        CHECK(std::filesystem::exists(res.installed_dir / "weights_delta.hmq"));
        CHECK(std::filesystem::exists(res.installed_dir / "ple.bin"));
        CHECK(hm::verify_hmq_checksums(res.installed_dir).ok);
        CHECK(hm::inspect_hmq_dir(res.installed_dir).valid);
    }

    // 4b. Local HMQ v2 --lite-only import (must skip weights_delta.hmq and remain valid!)
    {
        hm::PullOptions opts;
        opts.source = src_v2.string();
        opts.alias_id = "qwen4-35b-a3b-lite";
        opts.models_dir = models_dir;
        opts.config_path = cfg_path;
        opts.lite_only = true;
        opts.verify_checksums = true;
        opts.register_in_config = true;

        auto res = hm::pull_model(opts);
        CHECK(res.ok);
        CHECK_EQ(res.model_id, std::string("qwen4-35b-a3b-lite"));
        CHECK(std::filesystem::exists(res.installed_dir / "weights_base.hmq"));
        CHECK(!std::filesystem::exists(res.installed_dir / "weights_delta.hmq"));
        CHECK(std::filesystem::exists(res.installed_dir / "ple.bin"));
        CHECK(hm::verify_hmq_checksums(res.installed_dir).ok);
        CHECK(hm::inspect_hmq_dir(res.installed_dir).valid);
    }

    // 4c. Local MLX-4b BailingMoeV3 safetensors import -> convert_checkpoint() -> BLAKE3 checksums
    const auto src_mlx = tmp.path / "src_edge0_mlx4";
    create_synthetic_bailing_mlx4_dir(src_mlx);
    {
        hm::PullOptions opts;
        opts.source = src_mlx.string();
        opts.models_dir = models_dir;
        opts.config_path = cfg_path;
        opts.verify_checksums = true;
        opts.register_in_config = true;

        auto res = hm::pull_model(opts);
        CHECK(res.ok);
        CHECK_EQ(res.model_id, std::string("edge0-8b-a1b"));
        CHECK(std::filesystem::exists(res.installed_dir / "weights.hmq"));
        CHECK(std::filesystem::exists(res.installed_dir / "manifest.json"));
        CHECK(hm::verify_hmq_checksums(res.installed_dir).ok);
        auto dm = hm::inspect_hmq_dir(res.installed_dir);
        CHECK(dm.valid);
        CHECK_EQ(dm.model_type, std::string("bailing_moe_v3"));
    }

    // Verify all 3 models registered cleanly in config.json
    {
        auto cfg = hm::load_app_config(cfg_path);
        CHECK_EQ(cfg.models.size(), static_cast<size_t>(3));
        CHECK_EQ(cfg.models[0].id, std::string("qwen4-35b-a3b"));
        CHECK(cfg.models[0].is_default);
        CHECK_EQ(cfg.models[1].id, std::string("qwen4-35b-a3b-lite"));
        CHECK_EQ(cfg.models[2].id, std::string("edge0-8b-a1b"));
    }

    // 4d. Corrupted local HMQ source must fail verification and NOT pollute models_dir
    {
        const auto bad_src = tmp.path / "bad_hmq";
        create_synthetic_hmq_v2_dir(bad_src, /*with_checksums=*/true);
        std::string raw = read_file_bytes_as_string(bad_src / "weights_base.hmq");
        raw[512] ^= 0xFF;
        write_bytes_file(bad_src / "weights_base.hmq", std::vector<uint8_t>(raw.begin(), raw.end()));

        hm::PullOptions opts;
        opts.source = bad_src.string();
        opts.alias_id = "should-not-install";
        opts.models_dir = models_dir;
        opts.config_path = cfg_path;
        opts.verify_checksums = true;
        opts.register_in_config = true;

        auto res = hm::pull_model(opts);
        CHECK(!res.ok);
        CHECK(!std::filesystem::exists(models_dir / "should-not-install"));
    }
}

// ============================================================================
// Test 5: End-to-End Remote HF Pull via real posix_spawn("/usr/bin/curl")
// ============================================================================
void test_remote_hf_pull_with_mock_server() {
    std::printf("[5] Testing remote HF pull via real /usr/bin/curl (HMQ v2, --lite-only, MLX-4b, auth)...\n");
    TempDir tmp("remote_pull");
    const auto models_dir = tmp.path / "models";
    const auto cfg_path = tmp.path / "config.json";

    // Build HMQ v2 fixture files to serve over HTTP
    const auto hmq_fixture = tmp.path / "fixture_v2";
    create_synthetic_hmq_v2_dir(hmq_fixture, /*with_checksums=*/true);

    // Build MLX-4b fixture files to serve over HTTP
    const auto mlx_fixture = tmp.path / "fixture_mlx";
    create_synthetic_bailing_mlx4_dir(mlx_fixture);

    MockHfServer srv;

    auto register_repo = [&](const std::string& repo, const std::filesystem::path& dir,
                             const std::vector<std::string>& files) {
        hm::JsonValue tree = hm::JsonValue::array();
        for (const auto& fn : files) {
            const std::string bytes = read_file_bytes_as_string(dir / fn);
            hm::JsonValue item = hm::JsonValue::object();
            item.set("type", hm::JsonValue("file"));
            item.set("path", hm::JsonValue(fn));
            item.set("size", hm::JsonValue(static_cast<int64_t>(bytes.size())));
            tree.push_back(std::move(item));
            srv.add_route("/" + repo + "/resolve/main/" + fn, bytes);
        }
        srv.add_route("/api/models/" + repo + "/tree/main", tree.dump(0), "application/json");
    };

    register_repo("testorg/qwen4-hmq-v2", hmq_fixture, {
        "manifest.json", "weights_base.hmq", "weights_delta.hmq", "ple.bin",
        "config.json", "tokenizer_config.json"
    });
    register_repo("testorg/edge0-mlx4", mlx_fixture, {
        "config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"
    });

    const uint16_t port = srv.start();
    EnvOverrideGuard ep_guard("HM_HF_ENDPOINT", "http://127.0.0.1:" + std::to_string(port));

    // 5a. Remote HMQ v2 --lite-only pull (MUST NOT request weights_delta.hmq; MUST send Bearer token)
    {
        srv.clear_logs();
        hm::PullOptions opts;
        opts.source = "testorg/qwen4-hmq-v2";
        opts.alias_id = "remote-qwen4-lite";
        opts.models_dir = models_dir;
        opts.config_path = cfg_path;
        opts.lite_only = true;
        opts.verify_checksums = true;
        opts.register_in_config = true;
        opts.hf_token = "hf_test_secret_token_123";

        auto res = hm::pull_model(opts);
        CHECK(res.ok);
        CHECK(std::filesystem::exists(res.installed_dir / "weights_base.hmq"));
        CHECK(!std::filesystem::exists(res.installed_dir / "weights_delta.hmq"));
        CHECK(hm::verify_hmq_checksums(res.installed_dir).ok);
        CHECK(hm::inspect_hmq_dir(res.installed_dir).valid);

        const auto paths = srv.requested_paths();
        bool requested_delta = false;
        bool requested_base = false;
        for (const auto& p : paths) {
            if (p.find("weights_delta.hmq") != std::string::npos) requested_delta = true;
            if (p.find("weights_base.hmq") != std::string::npos) requested_base = true;
        }
        CHECK(requested_base);
        CHECK(!requested_delta);

        const auto auths = srv.auth_headers();
        CHECK(!auths.empty());
        CHECK_EQ(auths[0], std::string("Bearer hf_test_secret_token_123"));
    }

    // 5b. Remote HMQ v2 full pull
    {
        srv.clear_logs();
        hm::PullOptions opts;
        opts.source = "testorg/qwen4-hmq-v2";
        opts.alias_id = "remote-qwen4-full";
        opts.models_dir = models_dir;
        opts.config_path = cfg_path;
        opts.lite_only = false;
        opts.verify_checksums = true;
        opts.register_in_config = true;

        auto res = hm::pull_model(opts);
        CHECK(res.ok);
        CHECK(std::filesystem::exists(res.installed_dir / "weights_base.hmq"));
        CHECK(std::filesystem::exists(res.installed_dir / "weights_delta.hmq"));
        CHECK(hm::verify_hmq_checksums(res.installed_dir).ok);
    }

    // 5c. Remote MLX-4b repo -> download temp safetensors -> convert_checkpoint() -> BLAKE3 -> cleanup raw
    {
        srv.clear_logs();
        hm::PullOptions opts;
        opts.source = "testorg/edge0-mlx4";
        opts.models_dir = models_dir;
        opts.config_path = cfg_path;
        opts.verify_checksums = true;
        opts.register_in_config = true;

        auto res = hm::pull_model(opts);
        CHECK(res.ok);
        CHECK_EQ(res.model_id, std::string("edge0-8b-a1b"));
        CHECK(std::filesystem::exists(res.installed_dir / "weights.hmq"));
        CHECK(!std::filesystem::exists(res.installed_dir / "model.safetensors"));
        CHECK(hm::verify_hmq_checksums(res.installed_dir).ok);

        // Ensure no leftover .hm_pull_raw_* temp dirs remain in models_dir
        for (const auto& ent : std::filesystem::directory_iterator(models_dir)) {
            const std::string fn = ent.path().filename().string();
            CHECK(fn.rfind(".hm_pull_", 0) != 0);
        }
    }

    // 5d. Remote corrupted file fails BLAKE3 verification cleanly
    {
        std::string bad_base = read_file_bytes_as_string(hmq_fixture / "weights_base.hmq");
        bad_base[256] ^= 0x80;
        srv.add_route("/testorg/qwen4-hmq-v2/resolve/main/weights_base.hmq", bad_base);

        hm::PullOptions opts;
        opts.source = "testorg/qwen4-hmq-v2";
        opts.alias_id = "remote-corrupt";
        opts.models_dir = models_dir;
        opts.config_path = cfg_path;
        opts.verify_checksums = true;
        opts.register_in_config = true;

        auto res = hm::pull_model(opts);
        CHECK(!res.ok);
        CHECK(res.message.find("BLAKE3") != std::string::npos);
        CHECK(!std::filesystem::exists(models_dir / "remote-corrupt"));
    }

    srv.stop();
}

// ============================================================================
// Test 6: Safe Model Removal (`remove_model`)
// ============================================================================
void test_remove_model_safety() {
    std::printf("[6] Testing remove_model unregister, deletion, and outside-models_dir safety...\n");
    TempDir tmp("rm");
    const auto models_dir = tmp.path / "models";
    const auto sibling_prefix_dir = tmp.path / "models_outside" / "trap";
    const auto external_dir = tmp.path / "external_store" / "qwen4_ext";
    const auto cfg_path = tmp.path / "config.json";

    const auto m1_dir = models_dir / "m1";
    const auto m2_dir = models_dir / "m2";
    const auto symlink_dir = models_dir / "sym_escape";
    create_synthetic_hmq_v2_dir(m1_dir, false);
    create_synthetic_hmq_v2_dir(m2_dir, false);
    create_synthetic_hmq_v2_dir(external_dir, false);
    create_synthetic_hmq_v2_dir(sibling_prefix_dir, false);
    std::filesystem::create_directory_symlink(external_dir, symlink_dir);

    // Verify component-wise containment helper directly
    CHECK(hm::is_path_strictly_inside(m1_dir, models_dir));
    CHECK(!hm::is_path_strictly_inside(models_dir, models_dir));
    CHECK(!hm::is_path_strictly_inside(external_dir, models_dir));
    CHECK(!hm::is_path_strictly_inside(sibling_prefix_dir, models_dir));
    CHECK(!hm::is_path_strictly_inside(symlink_dir, models_dir));

    hm::AppConfig cfg;
    cfg.models_dir = models_dir;
    cfg.cache_dir = tmp.path / "cache";
    {
        hm::ModelEntryConfig e1;
        e1.id = "m1";
        e1.path = m1_dir;
        e1.is_default = true;
        cfg.models.push_back(e1);

        hm::ModelEntryConfig e2;
        e2.id = "m2";
        e2.path = m2_dir;
        cfg.models.push_back(e2);

        hm::ModelEntryConfig e3;
        e3.id = "ext";
        e3.path = external_dir;
        cfg.models.push_back(e3);

        hm::ModelEntryConfig e4;
        e4.id = "prefix_trap";
        e4.path = sibling_prefix_dir;
        cfg.models.push_back(e4);

        hm::ModelEntryConfig e5;
        e5.id = "sym_trap";
        e5.path = symlink_dir;
        cfg.models.push_back(e5);
    }
    hm::save_app_config(cfg, cfg_path);

    // 6a. Unregister m1 without deleting files; m2 promoted to default
    std::string msg;
    CHECK(hm::remove_model("m1", cfg_path, /*delete_files=*/false, msg));
    CHECK(std::filesystem::exists(m1_dir));
    {
        auto loaded = hm::load_app_config(cfg_path);
        CHECK_EQ(loaded.models.size(), static_cast<size_t>(4));
        CHECK_EQ(loaded.models[0].id, std::string("m2"));
        CHECK(loaded.models[0].is_default);
    }

    // 6b. Delete m2 inside models_dir -> removes both config entry and directory
    CHECK(hm::remove_model("m2", cfg_path, /*delete_files=*/true, msg));
    CHECK(!std::filesystem::exists(m2_dir));

    // 6c. Refuse to delete external_dir, prefix-colliding dir, and symlink escape
    CHECK(!hm::remove_model("ext", cfg_path, /*delete_files=*/true, msg));
    CHECK(std::filesystem::exists(external_dir));

    CHECK(!hm::remove_model("prefix_trap", cfg_path, /*delete_files=*/true, msg));
    CHECK(std::filesystem::exists(sibling_prefix_dir));

    CHECK(!hm::remove_model("sym_trap", cfg_path, /*delete_files=*/true, msg));
    CHECK(std::filesystem::exists(external_dir));

    // 6d. Explicit confirmation overload deletes external directory when confirmed
    CHECK(hm::remove_model("ext", cfg_path, /*delete_files=*/true, /*allow_outside_models_dir=*/true, msg));
    CHECK(!std::filesystem::exists(external_dir));

    // 6e. Non-existent model fails gracefully
    CHECK(!hm::remove_model("does-not-exist", cfg_path, false, msg));
}

} // namespace

int main() {
    test_router_signal_extraction();
    test_router_decision_rules();
    test_blake3_and_manifest_checksums();
    test_local_pull_and_aliases();
    test_remote_hf_pull_with_mock_server();
    test_remove_model_safety();

    if (g_failures == 0) {
        std::printf("\nALL ROUTER & PULL TESTS PASSED (0 failures)\n");
        return 0;
    }
    std::fprintf(stderr, "\nTESTS FAILED: %d failure(s)\n", g_failures);
    return 1;
}
